"""SimPy discrete-event model of one operator + cobot over one shift."""
import numpy as np
import simpy
from .config import Params, Regime


def _clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def simulate_shift(regime: Regime, p: Params = None, **overrides) -> dict:
    """Simulate one shift and return KPI dict."""
    p = p or Params()
    if overrides:
        p = Params(**{**p.__dict__, **overrides})
    regime = Regime(regime)
    rng = np.random.default_rng(p.seed)
    env = simpy.Environment()
    op = simpy.Resource(env, capacity=1)      # the human operator
    cobot = simpy.Resource(env, capacity=1)   # the robot

    s = dict(fatigue=0.0, trust=p.trust0, done=0, escaped=0, caught=0, human_dec=0,
             total_dec=0, override_lat=[], recovery=[], busy=0.0, idle_since=0.0,
             delegated=0, overrides=0, finish=0.0, workload_acc=0.0)

    def work(minutes, load):
        """Operator works; fatigue rises with load, slows operator."""
        s["busy"] += minutes
        s["workload_acc"] += minutes * load
        s["fatigue"] = _clip(s["fatigue"] + p.fatigue_rate * minutes * load)
        yield env.timeout(minutes)

    def rest(minutes):
        s["fatigue"] = _clip(s["fatigue"] - p.recovery_rate * minutes)
        yield env.timeout(minutes)

    def slow():  # fatigue slows manual work up to +40%
        return 1 + 0.4 * s["fatigue"]

    def manual_time():
        return rng.lognormal(np.log(p.mean_manual_time) - 0.02, 0.25) * slow()

    def task(i):
        complexity = rng.beta(2, 2)
        repetitive = rng.random() < p.p_repetitive
        ai_err = _clip(p.ai_base_error * (0.4 + 1.2 * complexity) * (0.5 if repetitive else 1.3), 0, 0.5)
        ai_wrong = rng.random() < ai_err
        conf = _clip(1 - 2.5 * ai_err + rng.normal(0, p.ai_conf_noise) - (0.15 if ai_wrong else 0))
        op_err = _clip(p.op_base_error * (1 + 1.5 * s["fatigue"]) * (0.6 + 0.8 * complexity))
        detect = _clip(p.detect_skill * (1 - 0.6 * s["fatigue"]))

        def defect(escaped_prob):
            if rng.random() < escaped_prob:
                s["escaped"] += 1
                s["trust"] = _clip(s["trust"] - p.trust_loss * 0.5)
                return True
            return False

        if regime is Regime.ALGORITHM:
            # AI dictates pace and action; operator executes with no authority to deviate
            s["total_dec"] += 1
            with op.request() as r:
                yield r
                yield env.process(work(max(p.pace_time, 0.5), p.pacing_stress))
            if ai_wrong or rng.random() < op_err:
                # caught only by downstream QC (assume 50%), recovered with rework
                if rng.random() < 0.5:
                    s["caught"] += 1; s["recovery"].append(p.rework_time * 1.5)
                    yield env.timeout(0)
                else:
                    s["escaped"] += 1
        elif regime is Regime.ADVISORY:
            s["total_dec"] += 1; s["human_dec"] += 1
            with op.request() as r:
                yield r
                t0 = env.now
                yield env.process(work(p.review_time * (1 + 0.5 * s["fatigue"]), p.review_load))
                # operator overrides when unconvinced; trust & confidence drive acceptance
                p_override = _clip(0.5 * (1 - conf) + 0.4 * (1 - s["trust"]) + (0.25 if ai_wrong and rng.random() < detect else 0))
                if rng.random() < p_override:
                    s["overrides"] += 1
                    yield env.process(work(p.override_time * slow(), 1.0))
                    s["override_lat"].append(env.now - t0)
                    yield env.process(work(manual_time(), 1.0))
                    if rng.random() < op_err:
                        defect(0.5)
                    if not ai_wrong:
                        s["trust"] = _clip(s["trust"] - p.trust_loss * 0.3)  # needless override
                else:
                    with cobot.request() as cr:
                        yield cr
                        yield env.timeout(p.cobot_time)
                    if ai_wrong:
                        if rng.random() < detect:
                            s["caught"] += 1; s["recovery"].append(p.rework_time)
                            yield env.process(work(p.rework_time, 1.0))
                            s["trust"] = _clip(s["trust"] - p.trust_loss)
                        else:
                            defect(1.0)
                    else:
                        s["trust"] = _clip(s["trust"] + p.trust_gain)
        else:  # WORKER-configured: delegate repetitive tasks above worker's threshold
            s["total_dec"] += 1; s["human_dec"] += 1
            if repetitive and conf >= p.threshold:
                s["delegated"] += 1
                with cobot.request() as cr:
                    yield cr
                    yield env.timeout(p.cobot_time)
                if ai_wrong:
                    # unattended -> sampled spot-check 
                    if rng.random() < detect * 0.5:
                        s["caught"] += 1; s["recovery"].append(p.rework_time)
                        with op.request() as r:
                            yield r
                            yield env.process(work(p.rework_time, 1.0))
                    else:
                        defect(1.0)
                else:
                    s["trust"] = _clip(s["trust"] + p.trust_gain * 0.5)
            else:
                with op.request() as r:
                    yield r
                    yield env.process(work(manual_time(), 1.0))
                if rng.random() < op_err:
                    if rng.random() < 0.6:
                        s["caught"] += 1; s["recovery"].append(p.rework_time * 0.6)
                    else:
                        s["escaped"] += 1
        s["done"] += 1
        s["finish"] = env.now

    def generator():
        if regime is Regime.WORKER:
            with op.request() as r:
                yield r
                yield env.process(work(p.setup_minutes, 0.8))
        for i in range(p.n_tasks):
            # worker takes a micro-break proportional to fatigue (idle gap) except when paced
            if regime is not Regime.ALGORITHM and s["fatigue"] > 0.3:
                yield env.process(rest(0.3 * s["fatigue"]))
            if env.now >= p.shift_minutes:
                break
            env.process(task(i))
            # tasks released at the pace the operator can follow
            yield env.timeout(0.01)
            yield env.process(_wait_for_slot())

    def _wait_for_slot():
        # release next task once operator queue is empty (single-piece flow)
        while len(op.queue) > 0 or op.count > 0:
            yield env.timeout(0.05)

    env.process(generator())
    env.run(until=p.shift_minutes)

    hours = p.shift_minutes / 60
    done = max(s["done"], 1)
    workload = 100 * _clip(s["workload_acc"] / p.shift_minutes * 0.9 + 0.5 * s["fatigue"])
    agency = {Regime.ALGORITHM: 0.1, Regime.ADVISORY: None, Regime.WORKER: None}[regime]
    if regime is Regime.ADVISORY:
        agency = 0.35 + 0.4 * (s["overrides"] / done) + 0.25 * s["trust"] * 0 + 0.1
    elif regime is Regime.WORKER:
        agency = 0.7 + 0.3 * (1 - s["delegated"] / done) * 0.0 + 0.2
    return dict(
        regime=regime.value, seed=p.seed, tasks_done=s["done"],
        throughput_per_hr=s["done"] / hours,
        escaped_defects=s["escaped"], error_rate=s["escaped"] / done,
        caught_defects=s["caught"],
        mean_recovery_min=float(np.mean(s["recovery"])) if s["recovery"] else 0.0,
        mean_override_latency=float(np.mean(s["override_lat"])) if s["override_lat"] else np.nan,
        override_rate=s["overrides"] / done, delegation_rate=s["delegated"] / done,
        final_fatigue=s["fatigue"], final_trust=s["trust"],
        workload_tlx=workload, agency_score=_clip(agency),
    )
