"""Reproducibly generate benchmark CSV datasets in data/ and publication plots in results/."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")

from hitlsim.config import Params
from hitlsim.experiment import collect_shift_traces, run_study, threshold_sweep
from hitlsim.plotting import (
    plot_nasa_tlx_profile,
    plot_pareto_frontier,
    plot_power_curves,
    plot_regime_kpis,
    plot_shift_trajectories,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    res_dir = root / "results"
    data_dir.mkdir(exist_ok=True)
    res_dir.mkdir(exist_ok=True)

    base = Params(seed=42)
    df = run_study(n_operators=30, shifts_per_condition=2, base=base, seed=42)
    traces = collect_shift_traces(n_runs_per_regime=16, base=base, seed=101)
    sweep = threshold_sweep(n_seeds=18, base=base)

    df.to_csv(data_dir / "crossover_study_30ops.csv", index=False)
    traces.to_csv(data_dir / "shift_traces_sample.csv", index=False)
    sweep.to_csv(data_dir / "threshold_pareto_sweep.csv", index=False)

    plot_regime_kpis(df, res_dir / "regime_kpis.png")
    plot_shift_trajectories(traces, res_dir / "shift_dynamics.png")
    plot_pareto_frontier(df, sweep, res_dir / "pareto_frontier.png")
    plot_nasa_tlx_profile(df, res_dir / "nasa_tlx_subscales.png")
    plot_power_curves(res_dir / "power_analysis.png")
    print("Generated datasets in data/ and 5 figures in results/.")


if __name__ == "__main__":
    main()
