"""Comprehensive unit, statistical, and behavioral invariance tests for hitlsim."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hitlsim import DEFAULT_CELL_SUBTASKS, Params, Regime, simulate_shift
from hitlsim.analysis import (
    crossover_power_curve,
    mixed_methods_joint_display,
    mixed_model,
    mixed_model_diagnostics,
    paired_posthoc,
    pareto_front,
    repeated_measures_anova,
    topsis_rank,
)
from hitlsim.dynamics import accumulate_fatigue, recover_fatigue, update_trust
from hitlsim.experiment import WILLIAMS_SEQUENCES, collect_shift_traces, run_study, threshold_sweep


def test_all_regimes_invariants():
    for reg in Regime:
        out = simulate_shift(reg, Params(seed=11))
        assert out["tasks_done"] > 50
        assert 0 <= out["good_parts"] <= out["tasks_done"]
        assert out["good_parts"] + out["escaped_defects"] == out["tasks_done"]
        assert 0.0 <= out["final_fatigue"] <= 1.0
        assert 0.05 <= out["final_trust"] <= 0.98
        assert 5.0 <= out["workload_tlx"] <= 96.0
        assert 0.05 <= out["agency_score"] <= 0.98


def test_deterministic_reproducibility():
    for reg in Regime:
        a = simulate_shift(reg, Params(seed=77))
        b = simulate_shift(reg, Params(seed=77))
        assert a == b


def test_rework_consumes_positive_station_time():
    out = simulate_shift(Regime.ALGORITHM, Params(seed=5, ai_base_error=0.18))
    assert out["caught_defects"] > 0
    assert out["rework_minutes"] > 0.0
    assert out["mean_recovery_min"] > 0.5


def test_agency_and_workload_directional_ordering():
    seeds = range(10)
    alg = pd.DataFrame([simulate_shift(Regime.ALGORITHM, Params(seed=s)) for s in seeds])
    adv = pd.DataFrame([simulate_shift(Regime.ADVISORY, Params(seed=s)) for s in seeds])
    wrk = pd.DataFrame([simulate_shift(Regime.WORKER, Params(seed=s)) for s in seeds])

    # Agency strictly increases: algorithm_led < advisory_shared < worker_configured
    assert alg["agency_score"].mean() < adv["agency_score"].mean() < wrk["agency_score"].mean()
    # Non-zero variance on agency_score and workload_tlx in all regimes (no clipping saturation)
    for df_r in (alg, adv, wrk):
        assert df_r["agency_score"].std() > 0.001
        assert df_r["workload_tlx"].std() > 0.1
        assert df_r["workload_tlx"].max() < 96.0
    # Worker-configured reduces NASA-TLX workload & fatigue relative to rigid algorithmic pacing
    assert wrk["workload_tlx"].mean() < alg["workload_tlx"].mean()
    assert wrk["final_fatigue"].mean() < alg["final_fatigue"].mean()
    # Shared control achieves lower escaped error rate than unreviewed algorithmic pacing
    assert adv["error_rate"].mean() < alg["error_rate"].mean()


def test_fatigue_and_trust_dynamics_monotonicity():
    f1 = accumulate_fatigue(0.2, duration_min=10.0, intensity=1.0, rate=0.005)
    assert 0.2 < f1 < 1.0
    f2 = recover_fatigue(f1, duration_min=10.0, recovery_rate=0.01)
    assert 0.0 <= f2 < f1

    p = Params()
    t_up = update_trust(0.5, cobot_succeeded=True, explanation_clarity=0.8, p=p)
    t_dn = update_trust(0.5, cobot_succeeded=False, explanation_clarity=0.8, p=p)
    assert t_up > 0.5 > t_dn
    # Negativity bias: single failure drop exceeds single success gain from neutral trust
    assert (0.5 - t_dn) > (t_up - 0.5)


def test_trace_recording():
    summary, trace = simulate_shift(Regime.WORKER, Params(seed=9, shift_minutes=120.0), record_trace=True)
    assert len(trace) == summary["tasks_done"]
    assert {"time_min", "fatigue", "trust", "threshold", "rolling_error_rate"}.issubset(trace.columns)
    assert trace["time_min"].is_monotonic_increasing


def test_williams_crossover_balance():
    assert len(WILLIAMS_SEQUENCES) == 6
    df = run_study(n_operators=12, shifts_per_condition=1, seed=12)
    assert len(df) == 12 * 3
    # Every regime appears an equal number of times in period 0, 1, and 2
    ct = pd.crosstab(df["period"], df["regime"])
    assert (ct.to_numpy() == 4).all()


def test_statistical_pipeline_outputs():
    df = run_study(n_operators=12, shifts_per_condition=2, seed=21)
    rm = repeated_measures_anova(df, "workload_tlx")
    assert rm["F Value"].iloc[0] > 10.0
    assert 0.5 <= rm["GG_eps"].iloc[0] <= 1.0
    assert 0.0 < rm["eta_p2"].iloc[0] <= 1.0

    ph = paired_posthoc(df, "workload_tlx")
    assert len(ph) == 3
    assert (ph["p_holm"] <= 1.0).all()

    fit = mixed_model(df, "good_parts_per_hr")
    diag = mixed_model_diagnostics(fit)
    assert 0.0 <= diag["icc_operator"] <= 1.0
    assert 0.0 < diag["r2_marginal"] <= diag["r2_conditional"] <= 1.0

    with pytest.raises(ValueError):
        # Single-regime metric (mean_override_latency_s is NaN outside advisory_shared) must raise clean ValueError
        repeated_measures_anova(df, "mean_override_latency_s")


def test_power_pareto_topsis_and_mixed_methods():
    needed, curves = crossover_power_curve(effect_sizes=(0.15, 0.25, 0.40))
    assert needed[0.15] > needed[0.25] > needed[0.40]
    assert curves.shape[1] == 3

    d = pd.DataFrame(
        {
            "regime": ["a", "b", "c"],
            "good_parts_per_hr": [20.0, 22.0, 19.0],
            "agency_score": [0.5, 0.8, 0.4],
            "workload_tlx": [50.0, 42.0, 60.0],
            "error_rate": [0.03, 0.02, 0.05],
        }
    )
    pf = pareto_front(d)
    assert list(pf["regime"]) == ["b"]

    ranked = topsis_rank(d)
    assert ranked.iloc[0]["regime"] == "b"

    study_df = run_study(n_operators=6, shifts_per_condition=1, seed=3)
    jd, val = mixed_methods_joint_display(study_df)
    assert len(jd) == 3
    assert val["r_agency_wdq"] > 0.7


def test_threshold_sweep_and_traces():
    sw = threshold_sweep(thresholds=[0.50, 0.75, 0.90], n_seeds=4)
    assert len(sw) == 3
    # Higher threshold means stricter cobot gating -> lower delegation rate
    assert sw.loc[sw["threshold"] == 0.90, "delegation_rate"].iloc[0] < sw.loc[sw["threshold"] == 0.50, "delegation_rate"].iloc[0]

    tr = collect_shift_traces(n_runs_per_regime=2, base=Params(shift_minutes=120.0))
    assert set(tr["regime"].unique()) == {r.value for r in Regime}
