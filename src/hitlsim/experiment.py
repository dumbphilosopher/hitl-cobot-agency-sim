"""Experimental design: between-factor regime x within-subject operator random effect."""
import numpy as np
import pandas as pd
from .config import Params, Regime
from .model import simulate_shift


def run_study(n_operators=30, shifts_per_operator=3, base: Params = None, seed=42) -> pd.DataFrame:
    """Within-subject (crossover) design: every operator experiences all regimes, order randomized.
    Operators differ in skill/fatigue susceptibility (random intercepts) -> mixed-effects model."""
    base = base or Params()
    rng = np.random.default_rng(seed)
    rows = []
    for op_id in range(n_operators):
        skill = rng.normal(0, 1)
        susceptibility = float(np.clip(rng.normal(1, 0.25), 0.5, 1.6))
        order = list(rng.permutation([r.value for r in Regime]))
        for pos, reg in enumerate(order):
            for rep in range(shifts_per_operator):
                p = Params(**{**base.__dict__,
                              "seed": int(rng.integers(1e9)),
                              "op_base_error": max(0.005, base.op_base_error * (1 - 0.15 * skill)),
                              "mean_manual_time": base.mean_manual_time * (1 - 0.06 * skill),
                              "fatigue_rate": base.fatigue_rate * susceptibility})
                r = simulate_shift(reg, p)
                r.update(operator=op_id, skill=skill, order_pos=pos, rep=rep)
                rows.append(r)
    return pd.DataFrame(rows)


def threshold_sweep(thresholds=np.linspace(0.4, 0.95, 12), n=15, base: Params = None) -> pd.DataFrame:
    base = base or Params()
    rows = []
    for th in thresholds:
        for s in range(n):
            r = simulate_shift(Regime.WORKER, base, threshold=float(th), seed=1000 + s)
            r["threshold"] = th
            rows.append(r)
    return pd.DataFrame(rows).groupby("threshold").mean(numeric_only=True).reset_index()
