import numpy as np
from hitlsim import Params, Regime, simulate_shift
from hitlsim.analysis import pareto_front
import pandas as pd


def test_all_regimes_run():
    for r in Regime:
        out = simulate_shift(r, Params(seed=1))
        assert out["tasks_done"] > 0
        assert 0 <= out["final_fatigue"] <= 1 and 0 <= out["final_trust"] <= 1


def test_reproducible():
    a = simulate_shift(Regime.ADVISORY, Params(seed=3))
    b = simulate_shift(Regime.ADVISORY, Params(seed=3))
    assert a["throughput_per_hr"] == b["throughput_per_hr"]


def test_pareto():
    d = pd.DataFrame(dict(throughput_per_hr=[1, 2], agency_score=[1, 2], workload_tlx=[5, 4], error_rate=[.1, .05]))
    assert len(pareto_front(d)) == 1
