"""Publication-quality Matplotlib figures for README and study protocol notebook."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import crossover_power_curve, operator_means, pareto_front

ORDER = ["algorithm_led", "advisory_shared", "worker_configured"]
SHORT_LABELS = ["Algorithm-Led\n(Low Agency)", "Advisory / Shared\n(Medium Agency)", "Worker-Configured\n(High Agency)"]
PALETTE = {
    "algorithm_led": "#d95f02",
    "advisory_shared": "#7570b3",
    "worker_configured": "#1b9e77",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
        }
    )


def plot_regime_kpis(df: pd.DataFrame, out_path: str | Path | None = None) -> plt.Figure:
    """Four-panel operator-mean boxplot + strip comparison across regimes."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8))
    specs = [
        ("good_parts_per_hr", "Net Good Throughput (parts / hr)"),
        ("error_rate", "Escaped Weld Defect Rate"),
        ("workload_tlx", "Composite Workload (NASA-TLX, 0–100)"),
        ("agency_score", "Realized Worker Agency Index (0–1)"),
    ]
    rng = np.random.default_rng(7)

    for ax, (metric, title) in zip(axes.ravel(), specs):
        op_df = operator_means(df, metric)
        groups = [op_df.loc[op_df["regime"] == r, metric].to_numpy() for r in ORDER]
        bp = ax.boxplot(
            groups,
            positions=[0, 1, 2],
            widths=0.42,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "linewidth": 1.6},
        )
        for patch, r in zip(bp["boxes"], ORDER):
            patch.set_facecolor(PALETTE[r])
            patch.set_alpha(0.35)
            patch.set_edgecolor(PALETTE[r])
            patch.set_linewidth(1.4)

        for idx, (r, vals) in enumerate(zip(ORDER, groups)):
            jitter = rng.uniform(-0.11, 0.11, size=len(vals))
            ax.scatter(
                np.full_like(vals, idx, dtype=float) + jitter,
                vals,
                s=22,
                color=PALETTE[r],
                alpha=0.80,
                edgecolors="white",
                linewidths=0.4,
                zorder=3,
            )
        ax.set_xticks([0, 1, 2], SHORT_LABELS)
        ax.set_title(title)

    fig.suptitle("Williams Crossover Study (N = 30 Operators): Primary Performance & Human-Factors KPIs", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
    return fig


def plot_shift_trajectories(traces_df: pd.DataFrame, out_path: str | Path | None = None) -> plt.Figure:
    """Three-panel 8-hour intra-shift trajectories with 95% confidence bands."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    panels = [
        ("fatigue", "Operator Fatigue F(t)"),
        ("trust", "Dynamic Trust in Cobot τ(t)"),
        ("rolling_error_rate", "Cumulative Escaped Defect Rate"),
    ]

    for ax, (col, title) in zip(axes, panels):
        grp = traces_df.groupby(["regime", "time_bin_hr"])[col].agg(["mean", "sem"]).reset_index()
        for r, label in zip(ORDER, ["Algorithm-Led", "Advisory / Shared", "Worker-Configured"]):
            sub = grp[grp["regime"] == r].sort_values("time_bin_hr")
            x = sub["time_bin_hr"].to_numpy()
            y = sub["mean"].to_numpy()
            ci = 1.96 * sub["sem"].fillna(0.0).to_numpy()
            ax.plot(x, y, marker="o", markersize=4, linewidth=2.0, color=PALETTE[r], label=label)
            ax.fill_between(x, y - ci, y + ci, color=PALETTE[r], alpha=0.18)
        ax.set_xlabel("Shift Elapsed Time (hours)")
        ax.set_title(title)

    axes[0].legend(frameon=True, fontsize=8.5, loc="upper left")
    fig.suptitle("Intra-Shift Operator & Quality Trajectories Across an 8-Hour Welding Shift", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
    return fig


def plot_pareto_frontier(
    df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Two-panel Pareto frontier across discrete regimes and delegation threshold θ."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    reg_means = df.groupby("regime", as_index=False)[
        ["good_parts_per_hr", "error_rate", "workload_tlx", "agency_score"]
    ].mean()

    # Panel A: Good Parts/hr vs Agency Score
    sw = sweep_df.sort_values("threshold")
    sc = ax1.plot(
        sw["good_parts_per_hr"],
        sw["agency_score"],
        linestyle="--",
        color="#1b9e77",
        alpha=0.65,
        label="Worker θ sweep [0.45–0.93]",
    )
    pts = ax1.scatter(
        sw["good_parts_per_hr"],
        sw["agency_score"],
        c=sw["threshold"],
        cmap="viridis",
        s=48,
        zorder=3,
    )
    cbar = fig.colorbar(pts, ax=ax1, pad=0.02)
    cbar.set_label("Delegation Threshold θ")

    for _, row in reg_means.iterrows():
        r = row["regime"]
        ax1.scatter(
            row["good_parts_per_hr"],
            row["agency_score"],
            s=155,
            color=PALETTE[r],
            edgecolors="black",
            linewidths=1.2,
            marker="D",
            zorder=5,
            label=r.replace("_", " ").title(),
        )
    ax1.set_xlabel("Net Good Throughput (parts / hr)  [Maximize →]")
    ax1.set_ylabel("Worker Agency Index (0–1)  [Maximize ↑]")
    ax1.set_title("Productivity vs. Worker Agency")
    ax1.legend(fontsize=8, loc="lower left")

    # Panel B: Workload vs Error Rate (%) with Pareto dominance highlight
    comb = pd.concat(
        [
            reg_means.assign(source="Regime Baseline"),
            sw[["regime", "good_parts_per_hr", "error_rate", "workload_tlx", "agency_score"]].assign(source="Threshold θ Sweep"),
        ],
        ignore_index=True,
    )
    pf = pareto_front(comb)
    comb["is_pareto"] = comb.index.isin(pf.index)

    ax2.plot(sw["workload_tlx"], 100.0 * sw["error_rate"], linestyle="--", color="#1b9e77", alpha=0.55)
    for is_p, label, marker, alpha in [(False, "Dominated Policy", "o", 0.45), (True, "4D Pareto-Optimal", "*", 0.95)]:
        sub = comb[comb["is_pareto"] == is_p]
        ax2.scatter(
            sub["workload_tlx"],
            100.0 * sub["error_rate"],
            s=130 if is_p else 55,
            marker=marker,
            color="#e7298a" if is_p else "#666666",
            alpha=alpha,
            label=label,
            zorder=4 if is_p else 2,
        )
    for _, row in reg_means.iterrows():
        r = row["regime"]
        ax2.annotate(
            r.split("_")[0].title(),
            (row["workload_tlx"], 100.0 * row["error_rate"]),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE[r],
        )
    ax2.set_xlabel("Composite NASA-TLX Workload  [← Minimize]")
    ax2.set_ylabel("Escaped Defect Rate (%)  [↓ Minimize]")
    ax2.set_title("Operator Strain vs. Escaped Defects")
    ax2.legend(fontsize=8.5, loc="upper left")

    fig.suptitle("Multi-Objective Sociotechnical Pareto Trade-Off Analysis", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
    return fig


def plot_nasa_tlx_profile(df: pd.DataFrame, out_path: str | Path | None = None) -> plt.Figure:
    """Grouped bar chart of the 6 NASA-TLX subscales across agency regimes."""
    _apply_style()
    cols = ["tlx_mental", "tlx_physical", "tlx_temporal", "tlx_performance", "tlx_effort", "tlx_frustration"]
    names = ["Mental\nDemand", "Physical\nDemand", "Temporal\nDemand", "Performance\nPressure", "Overall\nEffort", "Frustration\nLevel"]

    fig, ax = plt.subplots(figsize=(9.8, 4.4))
    x = np.arange(len(cols))
    width = 0.25

    for idx, (r, label) in enumerate(zip(ORDER, ["Algorithm-Led", "Advisory / Shared", "Worker-Configured"])):
        sub = df[df["regime"] == r][cols]
        means = sub.mean().to_numpy()
        sems = 1.96 * sub.sem().to_numpy()
        ax.bar(
            x + (idx - 1) * width,
            means,
            width=width,
            yerr=sems,
            capsize=3,
            color=PALETTE[r],
            alpha=0.85,
            label=label,
        )

    ax.set_xticks(x, names)
    ax.set_ylabel("Subscale Score (0–100)")
    ax.set_ylim(0, 95)
    ax.set_title("Decomposed NASA-TLX Operator Workload Profile Across AI Assistance Regimes")
    ax.legend(frameon=True)
    fig.tight_layout()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
    return fig


def plot_power_curves(out_path: str | Path | None = None, within_corr: float = 0.45) -> plt.Figure:
    """Crossover repeated-measures power curves across sample sizes N."""
    _apply_style()
    needed, curve_df = crossover_power_curve(within_corr=within_corr)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    colors = ["#7570b3", "#1b9e77", "#d95f02"]

    for col, c, (f_val, n_req) in zip(curve_df.columns, colors, needed.items()):
        ax.plot(
            curve_df.index,
            curve_df[col],
            marker="o",
            markersize=3.8,
            linewidth=2.0,
            color=c,
            label=f"{col} (80% power at N={n_req})",
        )
    ax.axhline(0.80, linestyle="--", color="#333333", linewidth=1.1, label="80% Target Power (1 - β)")
    ax.set_xlabel("Sample Size N (Operators in Balanced 3×3 Crossover)")
    ax.set_ylabel("Statistical Power (1 - β)")
    ax.set_ylim(0.05, 1.02)
    ax.set_title(f"A-Priori Repeated-Measures Crossover Power Analysis (α = 0.05, ρ = {within_corr:.2f})")
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
    return fig
