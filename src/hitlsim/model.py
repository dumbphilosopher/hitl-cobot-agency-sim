"""SimPy discrete-event simulation of a collaborative welding/assembly cell."""
from __future__ import annotations

import numpy as np
import pandas as pd
import simpy

from .config import DEFAULT_CELL_SUBTASKS, Params, Regime, SubtaskSpec
from .dynamics import (
    accumulate_fatigue,
    clip,
    compute_agency_score,
    compute_nasa_tlx,
    recover_fatigue,
    sample_ai_confidence,
    update_trust,
)


def simulate_shift(
    regime: Regime | str,
    p: Params | None = None,
    subtasks: tuple[SubtaskSpec, ...] = DEFAULT_CELL_SUBTASKS,
    record_trace: bool = False,
    **overrides,
) -> dict | tuple[dict, pd.DataFrame]:
    """Simulate a single shift in the collaborative welding/assembly station.

    Parameters
    ----------
    regime : Regime or str
        One of ``algorithm_led``, ``advisory_shared``, or ``worker_configured``.
    p : Params, optional
        Shift configuration parameters.
    subtasks : tuple[SubtaskSpec, ...]
        Ordered sub-operations executed per workpiece inside the rotary fixture.
    record_trace : bool, default False
        If True, returns ``(summary_dict, trace_dataframe)`` sampled per completed part.
    **overrides
        Keyword overrides applied to ``p``.
    """
    base_p = p or Params()
    p = base_p.with_updates(**overrides) if overrides else base_p
    regime = Regime(regime)
    rng = np.random.default_rng(p.seed)

    env = simpy.Environment()
    fixture = simpy.Resource(env, capacity=1)
    op = simpy.Resource(env, capacity=1)
    cobot = simpy.Resource(env, capacity=1)

    state = {
        "fatigue": 0.04,
        "trust": p.trust0,
        "threshold": p.delegation_threshold,
        "clean_delegated_streak": 0,
        "threshold_adjustments": 0,
        "parts_done": 0,
        "good_parts": 0,
        "escaped_defects": 0,
        "caught_defects": 0,
        "rework_min": 0.0,
        "rework_events": [],
        "delegable_ops": 0,
        "cobot_ops": 0,
        "human_routed_cobot_ops": 0,
        "overrides": 0,
        "override_latencies_s": [],
        "intervention_latencies_s": [],
        "microbreaks": 0,
        "physical_work_min": 0.0,
        "cognitive_work_min": 0.0,
        "fatigue_samples": [],
        "trust_samples": [],
    }
    trace_rows: list[dict] = []

    def lognormal_dur(mean_val: float, cv: float = 0.16) -> float:
        sigma2 = np.log(1.0 + cv * cv)
        mu = np.log(max(mean_val, 1e-3)) - 0.5 * sigma2
        return float(rng.lognormal(mu, np.sqrt(sigma2)))

    def op_work(duration: float, phys_load: float, cog_load: float, stress_mult: float = 1.0):
        duration = max(duration, 0.0)
        state["physical_work_min"] += duration * phys_load
        state["cognitive_work_min"] += duration * cog_load
        intensity = (0.55 * phys_load + 0.45 * cog_load) * stress_mult
        state["fatigue"] = accumulate_fatigue(state["fatigue"], duration, intensity, p.fatigue_rate)
        yield env.timeout(duration)

    def op_rest(duration: float, effectiveness: float = 1.0):
        duration = max(duration, 0.0)
        state["fatigue"] = recover_fatigue(state["fatigue"], duration, p.recovery_rate, effectiveness)
        yield env.timeout(duration)

    def manual_duration(spec: SubtaskSpec, paced: bool = False) -> float:
        slowdown = 1.0 + p.fatigue_slowdown * state["fatigue"]
        speed = p.paced_speedup if paced else 1.0
        return lognormal_dur(spec.manual_mean_min * p.op_speed_factor * slowdown * speed)

    def manual_defect_prob(complexity: float, rushed: bool = False) -> float:
        fatigue_mult = 1.0 + p.fatigue_error_mult * (state["fatigue"] ** 1.35)
        rush_mult = 1.38 if rushed else 1.0
        return clip(p.op_base_error * (0.65 + 0.80 * complexity) * fatigue_mult * rush_mult, 0.002, 0.45)

    def process_part(part_idx: int):
        with fixture.request() as fix_req:
            yield fix_req
            if env.now >= p.shift_minutes:
                return

            latent_defects = 0
            delegated_defect_on_part = False
            delegated_used_on_part = False

            for spec in subtasks:
                if env.now >= p.shift_minutes:
                    return

                complexity = clip(spec.base_complexity + float(rng.normal(0.0, 0.15)), 0.05, 0.95)
                is_rep = bool(rng.random() < clip(spec.repetitive_prob * p.repetitive_scale, 0.05, 0.98))

                # Inline Final Quality Inspection Subtask
                if spec.name == "qc_inspect":
                    paced = regime is Regime.ALGORITHM
                    stress = p.pacing_stress_mult if paced else 1.0
                    with op.request() as r:
                        yield r
                        dur = manual_duration(spec, paced=paced)
                        yield env.process(op_work(dur, spec.physical_load, spec.cognitive_load, stress))

                        if latent_defects > 0:
                            rushed_qc_penalty = 0.80 if paced else 1.0
                            # Unattended cobot welds can hide subsurface lack-of-fusion from visual post-weld QC
                            unattended_subsurface_factor = (
                                0.62 if (regime is Regime.WORKER and delegated_defect_on_part) else 1.0
                            )
                            p_detect_qc = clip(
                                p.detect_skill
                                * (1.0 - 0.48 * state["fatigue"])
                                * rushed_qc_penalty
                                * unattended_subsurface_factor,
                                0.15,
                                0.98,
                            )
                            if rng.random() < p_detect_qc:
                                state["caught_defects"] += 1
                                rework_dur = lognormal_dur(p.rework_time_min * (1.0 + 0.20 * state["fatigue"]))
                                state["rework_min"] += rework_dur
                                state["rework_events"].append(rework_dur)
                                yield env.process(op_work(rework_dur, 0.75, 0.65, stress))
                                # Post-rework residual escape risk is small
                                latent_defects = 1 if rng.random() < 0.04 else 0

                                if delegated_defect_on_part:
                                    state["trust"] = update_trust(state["trust"], False, p.explanation_clarity, p)
                                    if regime is Regime.WORKER and p.adaptive_threshold:
                                        state["threshold"] = clip(state["threshold"] + 0.025, 0.45, 0.93)
                                        state["threshold_adjustments"] += 1
                                        state["clean_delegated_streak"] = 0
                    continue

                # Non-delegable manual assembly/loading subtask
                if not spec.delegable:
                    paced = regime is Regime.ALGORITHM
                    stress = p.pacing_stress_mult if paced else 1.0
                    with op.request() as r:
                        yield r
                        dur = manual_duration(spec, paced=paced)
                        yield env.process(op_work(dur, spec.physical_load, spec.cognitive_load, stress))
                    if rng.random() < manual_defect_prob(complexity, rushed=paced):
                        latent_defects += 1
                    continue

                # Delegable welding subtask (tack_weld, seam_weld)
                state["delegable_ops"] += 1
                ai_err = clip(
                    p.ai_base_error * (0.45 + 1.15 * complexity) * (0.52 if is_rep else 1.58),
                    0.005,
                    0.55,
                )
                ai_wrong = bool(rng.random() < ai_err)
                conf = sample_ai_confidence(rng, ai_err, ai_wrong, p.ai_conf_noise)
                cobot_dur = lognormal_dur(spec.cobot_mean_min, cv=0.08)

                if regime is Regime.ALGORITHM:
                    # Rigid algorithmic allocation & takt pacing; operator has no override control
                    ack_min = lognormal_dur(0.04, cv=0.20)
                    state["intervention_latencies_s"].append(ack_min * 60.0)
                    if conf >= 0.52:
                        state["cobot_ops"] += 1
                        with op.request() as r, cobot.request() as cr:
                            yield r & cr
                            yield env.process(op_work(ack_min, 0.15, 0.40, p.pacing_stress_mult))
                            # Operator waits under rigid takt tension (no ergonomic recovery)
                            yield env.process(op_work(cobot_dur, 0.15, 0.35, p.pacing_stress_mult))
                        if ai_wrong:
                            latent_defects += 1
                            delegated_defect_on_part = True
                        else:
                            state["trust"] = update_trust(
                                state["trust"], True, p.explanation_clarity * 0.5, p, weight=0.4
                            )
                    else:
                        with op.request() as r:
                            yield r
                            dur = manual_duration(spec, paced=True)
                            yield env.process(
                                op_work(ack_min + dur, spec.physical_load, spec.cognitive_load, p.pacing_stress_mult)
                            )
                        if rng.random() < manual_defect_prob(complexity, rushed=True):
                            latent_defects += 1

                elif regime is Regime.ADVISORY:
                    # Shared control: AI proposes trajectory + confidence + seam explanation
                    with op.request() as r:
                        yield r
                        rev_dur = lognormal_dur(p.review_time_min * (1.0 + 0.22 * state["fatigue"]))
                        yield env.process(op_work(rev_dur, 0.15, 0.72, stress_mult=1.0))

                        inline_detect = clip(
                            p.detect_skill * (1.0 - 0.40 * state["fatigue"]) * (0.65 + 0.35 * p.explanation_clarity),
                            0.15,
                            0.96,
                        )
                        spotted_flaw = ai_wrong and (rng.random() < inline_detect)
                        distrust_drive = 0.62 * (1.0 - conf) + 0.35 * (1.0 - state["trust"])
                        p_override = 0.88 if spotted_flaw else clip(distrust_drive - 0.04, 0.04, 0.85)

                        if rng.random() < p_override:
                            state["overrides"] += 1
                            ovr_dur = lognormal_dur(p.override_time_min * (1.0 + 0.20 * state["fatigue"]))
                            total_lat_s = (rev_dur + ovr_dur) * 60.0
                            state["override_latencies_s"].append(total_lat_s)
                            state["intervention_latencies_s"].append(total_lat_s)
                            yield env.process(op_work(ovr_dur, 0.35, 0.70, stress_mult=1.0))

                            man_dur = manual_duration(spec, paced=False)
                            yield env.process(op_work(man_dur, spec.physical_load, spec.cognitive_load, 1.0))
                            if rng.random() < manual_defect_prob(complexity, rushed=False):
                                latent_defects += 1
                            if spotted_flaw:
                                state["trust"] = update_trust(
                                    state["trust"], False, p.explanation_clarity, p, weight=0.65
                                )
                        else:
                            state["cobot_ops"] += 1
                            state["human_routed_cobot_ops"] += 1
                            state["intervention_latencies_s"].append(rev_dur * 60.0)
                            with cobot.request() as cr:
                                yield cr
                                # Operator closely supervises arc puddle during shared execution
                                yield env.process(op_work(cobot_dur, 0.12, 0.48, stress_mult=0.85))
                            if ai_wrong:
                                # Live arc-pool monitoring during shared control catches subsurface/bead drift early
                                if rng.random() < 0.76 * inline_detect:
                                    state["caught_defects"] += 1
                                    rw_dur = lognormal_dur(p.rework_time_min * 0.85)
                                    state["rework_min"] += rw_dur
                                    state["rework_events"].append(rw_dur)
                                    yield env.process(op_work(rw_dur, 0.70, 0.60, 1.0))
                                    state["trust"] = update_trust(state["trust"], False, p.explanation_clarity, p)
                                else:
                                    latent_defects += 1
                                    delegated_defect_on_part = True
                            else:
                                state["trust"] = update_trust(state["trust"], True, p.explanation_clarity, p)

                else:  # Regime.WORKER (High Agency: Worker-Configured Delegation)
                    auto_delegate = is_rep and (conf >= state["threshold"])
                    check_min = lognormal_dur(0.03 if abs(conf - state["threshold"]) > 0.08 else 0.08)
                    state["intervention_latencies_s"].append(check_min * 60.0)

                    if auto_delegate:
                        state["cobot_ops"] += 1
                        state["human_routed_cobot_ops"] += 1
                        delegated_used_on_part = True
                        with op.request() as r:
                            yield r
                            yield env.process(op_work(check_min, 0.10, 0.35, 0.85))
                        with cobot.request() as cr:
                            yield cr
                            # While cobot executes repetitive seam, unpaced worker gets posture/mental recovery
                            yield env.process(op_rest(cobot_dur, effectiveness=0.68))
                        if ai_wrong:
                            latent_defects += 1
                            delegated_defect_on_part = True
                        else:
                            state["trust"] = update_trust(state["trust"], True, p.explanation_clarity, p, weight=0.6)
                    else:
                        with op.request() as r:
                            yield r
                            yield env.process(op_work(check_min, 0.12, 0.40, 0.90))
                            man_dur = manual_duration(spec, paced=False)
                            yield env.process(op_work(man_dur, spec.physical_load, spec.cognitive_load, 0.95))
                        if rng.random() < manual_defect_prob(complexity, rushed=False):
                            latent_defects += 1

            # Complete workpiece accounting
            if env.now <= p.shift_minutes:
                state["parts_done"] += 1
                if latent_defects > 0:
                    state["escaped_defects"] += 1
                else:
                    state["good_parts"] += 1
                    if regime is Regime.WORKER and delegated_used_on_part and not delegated_defect_on_part:
                        state["clean_delegated_streak"] += 1
                        if p.adaptive_threshold and state["clean_delegated_streak"] >= 6:
                            target_floor = max(0.48, p.delegation_threshold - 0.04)
                            if state["threshold"] > target_floor:
                                state["threshold"] = clip(state["threshold"] - 0.010, target_floor, 0.93)
                                state["threshold_adjustments"] += 1
                            state["clean_delegated_streak"] = 0

                state["fatigue_samples"].append(state["fatigue"])
                state["trust_samples"].append(state["trust"])
                if record_trace:
                    done = state["parts_done"]
                    trace_rows.append(
                        {
                            "regime": regime.value,
                            "seed": p.seed,
                            "part_idx": done,
                            "time_min": float(env.now),
                            "time_hr": float(env.now / 60.0),
                            "fatigue": float(state["fatigue"]),
                            "trust": float(state["trust"]),
                            "threshold": float(state["threshold"]),
                            "cum_good_parts": int(state["good_parts"]),
                            "cum_escaped_defects": int(state["escaped_defects"]),
                            "rolling_error_rate": float(state["escaped_defects"] / done),
                        }
                    )

    def shift_driver():
        # Worker-configured regime begins with brief cell rule configuration & test-coupon check
        if regime is Regime.WORKER and p.setup_calibration_min > 0:
            with fixture.request() as fr, op.request() as r:
                yield fr & r
                yield env.process(op_work(p.setup_calibration_min, 0.25, 0.60, stress_mult=0.80))

        for part_idx in range(p.max_parts):
            if env.now >= p.shift_minutes:
                break
            # Unpaced operators can take brief self-regulated posture micro-breaks when fatigued
            if regime is not Regime.ALGORITHM and state["fatigue"] > p.microbreak_trigger:
                pause_prob = 0.55 if regime is Regime.WORKER else 0.35
                if rng.random() < pause_prob:
                    state["microbreaks"] += 1
                    pause_dur = p.microbreak_max_min * (0.4 + 0.6 * state["fatigue"])
                    with op.request() as r:
                        yield r
                        yield env.process(op_rest(pause_dur, effectiveness=1.0))

            yield env.timeout(p.part_arrival_gap_min)
            if env.now >= p.shift_minutes:
                break
            yield env.process(process_part(part_idx))

    env.process(shift_driver())
    env.run(until=p.shift_minutes)

    hours = p.shift_minutes / 60.0
    done = max(state["parts_done"], 1)
    d_ops = max(state["delegable_ops"], 1)
    mean_fat = float(np.mean(state["fatigue_samples"])) if state["fatigue_samples"] else state["fatigue"]
    mean_tr = float(np.mean(state["trust_samples"])) if state["trust_samples"] else state["trust"]
    escaped_rate = state["escaped_defects"] / done
    caught_rate = state["caught_defects"] / done
    override_share = state["overrides"] / d_ops
    cobot_share = state["cobot_ops"] / d_ops

    tlx = compute_nasa_tlx(
        regime=regime,
        shift_minutes=p.shift_minutes,
        physical_work_min=state["physical_work_min"],
        cognitive_work_min=state["cognitive_work_min"],
        rework_min=state["rework_min"],
        mean_fatigue=mean_fat,
        final_fatigue=state["fatigue"],
        escaped_rate=escaped_rate,
        caught_rate=caught_rate,
        override_share=override_share,
        cobot_share=cobot_share,
        rng=rng,
    )
    agency = compute_agency_score(
        regime=regime,
        delegable_ops=state["delegable_ops"],
        human_routed_ops=state["human_routed_cobot_ops"],
        overrides=state["overrides"],
        threshold_adjustments=state["threshold_adjustments"],
        microbreaks_taken=state["microbreaks"],
        parts_done=done,
        rng=rng,
    )

    summary = {
        "regime": regime.value,
        "seed": p.seed,
        "tasks_done": int(state["parts_done"]),
        "good_parts": int(state["good_parts"]),
        "throughput_per_hr": float(state["parts_done"] / hours),
        "good_parts_per_hr": float(state["good_parts"] / hours),
        "escaped_defects": int(state["escaped_defects"]),
        "error_rate": float(escaped_rate),
        "caught_defects": int(state["caught_defects"]),
        "caught_defect_rate": float(caught_rate),
        "rework_minutes": float(state["rework_min"]),
        "mean_recovery_min": float(np.mean(state["rework_events"])) if state["rework_events"] else 0.0,
        "intervention_latency_s": (
            float(np.mean(state["intervention_latencies_s"])) if state["intervention_latencies_s"] else 0.0
        ),
        "mean_override_latency_s": (
            float(np.mean(state["override_latencies_s"])) if state["override_latencies_s"] else np.nan
        ),
        "override_rate": float(override_share),
        "delegation_rate": float(cobot_share),
        "threshold_adjustments": int(state["threshold_adjustments"]),
        "microbreaks": int(state["microbreaks"]),
        "mean_fatigue": mean_fat,
        "final_fatigue": float(state["fatigue"]),
        "mean_trust": mean_tr,
        "final_trust": float(state["trust"]),
        "agency_score": float(agency),
        **tlx,
    }
    if record_trace:
        return summary, pd.DataFrame(trace_rows)
    return summary
