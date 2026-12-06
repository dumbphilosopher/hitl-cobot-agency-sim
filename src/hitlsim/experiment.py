"""Experimental design: Williams balanced 3x3 crossover, parameter sweeps, and mixed-methods logs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Params, Regime
from .dynamics import clip
from .model import simulate_shift

# Complete set of 6 sequences balancing period (0,1,2) and first-order carryover for 3 treatments
WILLIAMS_SEQUENCES: tuple[tuple[str, str, str], ...] = (
    (Regime.ALGORITHM.value, Regime.ADVISORY.value, Regime.WORKER.value),
    (Regime.ADVISORY.value, Regime.WORKER.value, Regime.ALGORITHM.value),
    (Regime.WORKER.value, Regime.ALGORITHM.value, Regime.ADVISORY.value),
    (Regime.ALGORITHM.value, Regime.WORKER.value, Regime.ADVISORY.value),
    (Regime.WORKER.value, Regime.ADVISORY.value, Regime.ALGORITHM.value),
    (Regime.ADVISORY.value, Regime.ALGORITHM.value, Regime.WORKER.value),
)


def _simulate_psychometrics_and_themes(
    row: dict,
    rng: np.random.Generator,
) -> dict:
    """Generate post-shift validated survey scores and structured qualitative thematic codes.

    Models convergent mixed-methods instruments typically administered in TU/e
    Human-Technology Interaction / shop-floor field protocols:
      - Work Design Questionnaire (WDQ) Autonomy subscale (Morgeson & Humphrey, 2006): 1-7 Likert
      - Trust in Automated Systems scale (Jian et al., 2000): 1-7 Likert
      - Thematic interview code & representative operator vignette
    """
    wdq_autonomy = clip(1.0 + 6.0 * row["agency_score"] + float(rng.normal(0.0, 0.38)), 1.0, 7.0)
    jian_trust = clip(1.0 + 6.0 * row["final_trust"] + float(rng.normal(0.0, 0.42)), 1.0, 7.0)

    reg = row["regime"]
    if reg == Regime.ALGORITHM.value:
        if row["final_fatigue"] > 0.675:
            theme = "pacing_exhaustion"
            note = "Line takt left no breathing room between brackets; caught myself missing undercut late in shift."
        elif row["error_rate"] > 0.088:
            theme = "inability_to_intervene"
            note = "Saw seam-tracker drift on warped flange but controller locked out manual torch override."
        else:
            theme = "deskilling_frustration"
            note = "Felt reduced to a fixture loader feeding the robot rather than a certified welder."
    elif reg == Regime.ADVISORY.value:
        if row["override_rate"] > 0.215:
            theme = "frequent_trajectory_correction"
            note = "Confidence overlay flagged tight corners well, though overriding repeated false paths slowed rhythm."
        elif row["tlx_mental"] > 59.0:
            theme = "vigilance_load"
            note = "Approving every seam trajectory kept weld quality high but required constant screen-to-arc focus."
        else:
            theme = "collaborative_quality_assurance"
            note = "Shared seam preview helped catch porosity setups early without losing weld consistency."
    else:
        if row["threshold_adjustments"] >= 5:
            theme = "active_threshold_tuning"
            note = "Tightened cobot delegation threshold after a spatter rework; settled into a smooth split."
        elif row["delegation_rate"] > 0.705:
            theme = "craft_focus_and_relief"
            note = "Delegating long repetitive straight seams freed my shoulders and let me focus on tricky fit-ups."
        else:
            theme = "selective_manual_mastery"
            note = "Kept thin-gauge joints manual and let cobot run standard brackets at my own pace."

    return {
        "survey_wdq_autonomy_1_7": round(float(wdq_autonomy), 2),
        "survey_jian_trust_1_7": round(float(jian_trust), 2),
        "qual_theme": theme,
        "qual_operator_note": note,
    }


def run_study(
    n_operators: int = 30,
    shifts_per_condition: int = 2,
    base: Params | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Execute a Williams-balanced within-subject crossover study across operators.

    Every operator experiences all 3 agency regimes across periods 0, 1, 2 in one
    of the 6 balanced Williams Latin Square sequences, enabling explicit estimation
    of period (learning/order) and first-order carryover effects alongside random
    operator intercepts.
    """
    base = base or Params()
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    for op_id in range(n_operators):
        # Latent individual differences (skill, ergonomic fatigue susceptibility, baseline trust)
        experience_yrs = float(np.clip(rng.gamma(shape=3.2, scale=2.2), 0.5, 22.0))
        skill_z = float(rng.normal(0.0, 1.0)) + 0.12 * (experience_yrs - 6.5) / 3.5
        fatigue_susc = float(np.clip(rng.lognormal(mean=0.0, sigma=0.18), 0.65, 1.55))
        trust_propensity = float(np.clip(base.trust0 + rng.normal(0.0, 0.08), 0.35, 0.85))

        seq = WILLIAMS_SEQUENCES[op_id % len(WILLIAMS_SEQUENCES)]
        seq_label = "->".join(s.split("_")[0][:4] for s in seq)

        for period_idx, reg in enumerate(seq):
            prev_reg = "none" if period_idx == 0 else seq[period_idx - 1]
            # Mild carryover: coming directly off high-stress algorithm_led slightly elevates starting fatigue/skepticism
            carry_trust_shift = -0.04 if prev_reg == Regime.ALGORITHM.value else 0.0
            # Mild period learning effect: 1.5% faster manual handling per completed period
            period_speed_bonus = 1.0 - 0.015 * period_idx

            for rep in range(shifts_per_condition):
                shift_seed = int(rng.integers(1, 1_000_000_000))
                p = base.with_updates(
                    seed=shift_seed,
                    op_base_error=float(np.clip(base.op_base_error * (1.0 - 0.16 * skill_z), 0.008, 0.09)),
                    op_speed_factor=float(np.clip(base.op_speed_factor * (1.0 - 0.07 * skill_z) * period_speed_bonus, 0.75, 1.30)),
                    detect_skill=float(np.clip(base.detect_skill + 0.04 * skill_z, 0.55, 0.96)),
                    fatigue_rate=base.fatigue_rate * fatigue_susc,
                    trust0=float(np.clip(trust_propensity + carry_trust_shift, 0.25, 0.90)),
                )
                res = simulate_shift(reg, p)
                res.update(
                    operator=op_id,
                    sequence=seq_label,
                    period=period_idx,
                    order_pos=period_idx,  # kept for clean backward compatibility
                    prev_regime=prev_reg,
                    rep=rep,
                    experience_yrs=round(experience_yrs, 2),
                    skill=round(skill_z, 3),
                    fatigue_susceptibility=round(fatigue_susc, 3),
                )
                res.update(_simulate_psychometrics_and_themes(res, rng))
                rows.append(res)

    return pd.DataFrame(rows)


def collect_shift_traces(
    n_runs_per_regime: int = 12,
    base: Params | None = None,
    seed: int = 101,
) -> pd.DataFrame:
    """Collect intra-shift time-series trajectories binned into 30-minute intervals."""
    base = base or Params()
    rng = np.random.default_rng(seed)
    all_traces: list[pd.DataFrame] = []

    for reg in Regime:
        for run_idx in range(n_runs_per_regime):
            s = int(rng.integers(1, 1_000_000_000))
            _, tr = simulate_shift(reg, base.with_updates(seed=s), record_trace=True)
            tr["run_idx"] = run_idx
            tr["time_bin_hr"] = (np.floor(tr["time_min"] / 30.0) * 0.5 + 0.5).clip(upper=base.shift_minutes / 60.0)
            all_traces.append(tr)

    raw = pd.concat(all_traces, ignore_index=True)
    return raw


def threshold_sweep(
    thresholds: np.ndarray | list[float] = tuple(np.round(np.linspace(0.45, 0.93, 13), 3)),
    n_seeds: int = 16,
    base: Params | None = None,
) -> pd.DataFrame:
    """Sweep worker delegation confidence threshold to trace the continuous Pareto frontier."""
    base = base or Params()
    rows: list[dict] = []
    for th in thresholds:
        for s in range(n_seeds):
            p = base.with_updates(
                delegation_threshold=float(th),
                adaptive_threshold=False,  # hold threshold fixed to map structural policy curve
                seed=5000 + s,
            )
            r = simulate_shift(Regime.WORKER, p)
            r["threshold"] = float(th)
            rows.append(r)

    df = pd.DataFrame(rows)
    agg = df.groupby("threshold", as_index=False).mean(numeric_only=True)
    agg["regime"] = [f"worker_thr={t:.2f}" for t in agg["threshold"]]
    return agg
