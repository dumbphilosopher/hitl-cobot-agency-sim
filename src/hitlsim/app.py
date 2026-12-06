"""Interactive Stakeholder Dashboard for HITL Collaborative Cell Trade-off Analysis.

Launch with:
    streamlit run src/hitlsim/app.py
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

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
from hitlsim.config import REGIME_LABELS, Params
from hitlsim.experiment import collect_shift_traces, run_study, threshold_sweep

COLOR_MAP = {
    "algorithm_led": "#d95f02",
    "advisory_shared": "#7570b3",
    "worker_configured": "#1b9e77",
}

CROSS_REGIME_METRICS = [
    "good_parts_per_hr",
    "throughput_per_hr",
    "error_rate",
    "caught_defect_rate",
    "rework_minutes",
    "intervention_latency_s",
    "workload_tlx",
    "agency_score",
    "final_fatigue",
    "final_trust",
    "delegation_rate",
]

TLX_COLS = [
    "tlx_mental",
    "tlx_physical",
    "tlx_temporal",
    "tlx_performance",
    "tlx_effort",
    "tlx_frustration",
]


@st.cache_data(show_spinner="Running Williams crossover simulation...")
def cached_study(params_dict: dict, n_ops: int, shifts_per_cond: int) -> pd.DataFrame:
    return run_study(n_operators=n_ops, shifts_per_condition=shifts_per_cond, base=Params(**params_dict))


@st.cache_data(show_spinner="Simulating 8-hour intra-shift trajectories...")
def cached_traces(params_dict: dict) -> pd.DataFrame:
    return collect_shift_traces(n_runs_per_regime=10, base=Params(**params_dict))


@st.cache_data(show_spinner="Sweeping worker delegation confidence thresholds...")
def cached_sweep(params_dict: dict) -> pd.DataFrame:
    return threshold_sweep(n_seeds=12, base=Params(**params_dict))


def main() -> None:
    st.set_page_config(page_title="HITL Cobot Agency Simulator", layout="wide")
    st.title("Human-in-the-Loop Collaborative Cell: Agency vs. Productivity Explorer")
    st.caption(
        "Discrete-event & human-factors simulation of an automotive MIG/MAG welding & assembly cell "
        "across Algorithm-Led, Advisory/Shared Control, and Worker-Configured AI assistance regimes."
    )

    with st.sidebar:
        st.header("Cell & Study Parameters")
        with st.form("scenario_form"):
            shift_hr = st.slider("Shift duration (hours)", 2.0, 10.0, 8.0, 1.0)
            ai_err = st.slider("AI baseline seam-tracking error", 0.02, 0.18, 0.075, 0.005)
            expl = st.slider("AI explanation clarity", 0.20, 1.00, 0.75, 0.05)
            rep_scale = st.slider("Repetitive task mix multiplier", 0.60, 1.30, 1.00, 0.05)
            thr = st.slider("Worker initial delegation threshold θ", 0.45, 0.92, 0.72, 0.02)
            fat_rate = st.slider("Operator fatigue rate (×10⁻³ / min)", 1.5, 6.5, 3.6, 0.3)
            n_ops = st.slider("Operators in crossover study (multiples of 6)", 12, 48, 24, 6)
            st.form_submit_button("Apply & Simulate", type="primary")

    base = Params(
        shift_minutes=shift_hr * 60.0,
        ai_base_error=ai_err,
        explanation_clarity=expl,
        repetitive_scale=rep_scale,
        delegation_threshold=thr,
        fatigue_rate=fat_rate * 1e-3,
    )
    p_dict = base.__dict__
    df = cached_study(p_dict, n_ops, 2)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Regime KPIs & Workload",
            "2. Intra-Shift Dynamics",
            "3. Pareto & Stakeholder TOPSIS",
            "4. Inferential Statistics",
            "5. Study Power & Mixed-Methods",
        ]
    )

    with tab1:
        means = df.groupby("regime")[CROSS_REGIME_METRICS].mean()
        c1, c2, c3 = st.columns(3)
        for col_ui, reg in zip((c1, c2, c3), ["algorithm_led", "advisory_shared", "worker_configured"]):
            row = means.loc[reg]
            with col_ui:
                st.subheader(REGIME_LABELS[reg])
                st.metric("Good Parts / hr", f"{row['good_parts_per_hr']:.2f}")
                st.metric("Escaped Defect Rate", f"{100 * row['error_rate']:.2f}%")
                st.metric("NASA-TLX Workload", f"{row['workload_tlx']:.1f} / 100")
                st.metric("Worker Agency Index", f"{row['agency_score']:.2f}")

        col_a, col_b = st.columns([1.15, 1.0])
        with col_a:
            sel_metric = st.selectbox("Inspect distribution across operators", CROSS_REGIME_METRICS, index=0)
            fig_box = px.violin(
                df,
                x="regime",
                y=sel_metric,
                color="regime",
                box=True,
                points="all",
                color_discrete_map=COLOR_MAP,
                title=f"Crossover Distribution: {sel_metric}",
            )
            st.plotly_chart(fig_box, width="stretch")

        with col_b:
            tlx_long = (
                df.groupby("regime")[TLX_COLS]
                .mean()
                .reset_index()
                .melt(id_vars="regime", var_name="subscale", value_name="score")
            )
            tlx_long["subscale"] = tlx_long["subscale"].str.replace("tlx_", "").str.title()
            fig_tlx = px.bar(
                tlx_long,
                x="subscale",
                y="score",
                color="regime",
                barmode="group",
                color_discrete_map=COLOR_MAP,
                title="NASA-TLX Multi-Subscale Profile (0–100)",
            )
            st.plotly_chart(fig_tlx, width="stretch")

        st.subheader("Regime Summary Table (Operator-Shift Means)")
        st.dataframe(means.round(4), width="stretch")

    with tab2:
        traces = cached_traces(p_dict)
        binned = (
            traces.groupby(["regime", "time_bin_hr"], as_index=False)[
                ["fatigue", "trust", "rolling_error_rate"]
            ]
            .agg(["mean", "sem"])
            .reset_index()
        )
        binned.columns = [
            "_".join(c).strip("_") if isinstance(c, tuple) else c for c in binned.columns
        ]

        c_left, c_right = st.columns(2)
        with c_left:
            fig_fat = px.line(
                binned,
                x="time_bin_hr",
                y="fatigue_mean",
                error_y="fatigue_sem",
                color="regime",
                color_discrete_map=COLOR_MAP,
                markers=True,
                labels={"time_bin_hr": "Shift Elapsed Time (hours)", "fatigue_mean": "Operator Fatigue F(t)"},
                title="Operator Fatigue Accumulation Over Shift",
            )
            st.plotly_chart(fig_fat, width="stretch")

        with c_right:
            fig_tr = px.line(
                binned,
                x="time_bin_hr",
                y="trust_mean",
                error_y="trust_sem",
                color="regime",
                color_discrete_map=COLOR_MAP,
                markers=True,
                labels={"time_bin_hr": "Shift Elapsed Time (hours)", "trust_mean": "Dynamic Trust τ(t)"},
                title="Operator Trust Calibration Over Shift",
            )
            st.plotly_chart(fig_tr, width="stretch")

        fig_err = px.line(
            binned,
            x="time_bin_hr",
            y="rolling_error_rate_mean",
            error_y="rolling_error_rate_sem",
            color="regime",
            color_discrete_map=COLOR_MAP,
            markers=True,
            labels={
                "time_bin_hr": "Shift Elapsed Time (hours)",
                "rolling_error_rate_mean": "Cumulative Escaped Defect Rate",
            },
            title="Cumulative Escaped Defect Rate Trajectory",
        )
        st.plotly_chart(fig_err, width="stretch")

    with tab3:
        agg_reg = df.groupby("regime", as_index=False)[CROSS_REGIME_METRICS].mean()
        agg_reg["policy_family"] = agg_reg["regime"]
        sweep = cached_sweep(p_dict)
        sweep["policy_family"] = "worker_threshold_sweep"

        common_cols = ["regime", "policy_family", "good_parts_per_hr", "error_rate", "workload_tlx", "agency_score"]
        candidates = pd.concat([agg_reg[common_cols], sweep[common_cols]], ignore_index=True)
        pf = pareto_front(candidates)
        candidates["pareto_optimal"] = candidates.index.isin(pf.index)

        p1, p2 = st.columns(2)
        with p1:
            fig_p1 = px.scatter(
                candidates,
                x="good_parts_per_hr",
                y="agency_score",
                size="workload_tlx",
                color="pareto_optimal",
                symbol="policy_family",
                hover_name="regime",
                hover_data={"error_rate": ":.4f", "workload_tlx": ":.1f"},
                title="Productivity vs. Worker Agency (Bubble Size = NASA-TLX)",
            )
            st.plotly_chart(fig_p1, width="stretch")

        with p2:
            fig_p2 = px.scatter(
                candidates,
                x="workload_tlx",
                y="error_rate",
                size="good_parts_per_hr",
                color="pareto_optimal",
                symbol="policy_family",
                hover_name="regime",
                title="Workload vs. Escaped Defect Rate (Lower-Left = Better)",
            )
            st.plotly_chart(fig_p2, width="stretch")

        st.subheader("Stakeholder Multi-Criteria Ranking (TOPSIS)")
        w1, w2, w3, w4 = st.columns(4)
        wt_prod = w1.slider("Weight: Net Productivity", 0.0, 1.0, 0.30, 0.05)
        wt_qual = w2.slider("Weight: Quality (Low Defects)", 0.0, 1.0, 0.25, 0.05)
        wt_well = w3.slider("Weight: Low Workload (TLX)", 0.0, 1.0, 0.20, 0.05)
        wt_ag = w4.slider("Weight: Worker Agency", 0.0, 1.0, 0.25, 0.05)

        ranked = topsis_rank(
            agg_reg,
            weights={
                "good_parts_per_hr": max(wt_prod, 0.01),
                "error_rate": max(wt_qual, 0.01),
                "workload_tlx": max(wt_well, 0.01),
                "agency_score": max(wt_ag, 0.01),
            },
        )
        st.dataframe(
            ranked[["rank", "regime", "topsis_score", "good_parts_per_hr", "error_rate", "workload_tlx", "agency_score"]],
            width="stretch",
        )

    with tab4:
        stat_metric = st.selectbox("Outcome variable for hypothesis testing", CROSS_REGIME_METRICS, index=0)
        st.subheader("Within-Subject Repeated-Measures ANOVA (with Greenhouse-Geisser Correction)")
        rm_tab = repeated_measures_anova(df, stat_metric)
        st.dataframe(rm_tab.round(5), width="stretch")

        st.subheader("Paired Post-Hoc Contrasts (Holm-Bonferroni Adjusted & Cohen's d_z)")
        ph_tab = paired_posthoc(df, stat_metric)
        st.dataframe(ph_tab.round(5), width="stretch")

        st.subheader("Linear Mixed-Effects Model (Random Operator Intercept + Period & Carryover Controls)")
        lmm_fit = mixed_model(df, stat_metric)
        diag = mixed_model_diagnostics(lmm_fit)
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Operator ICC", f"{diag['icc_operator']:.3f}")
        d2.metric("Marginal R² (Fixed)", f"{diag['r2_marginal']:.3f}")
        d3.metric("Conditional R² (Total)", f"{diag['r2_conditional']:.3f}")
        d4.metric("Shapiro-Wilk p (Resids)", f"{diag['shapiro_p']:.3f}")
        st.code(str(lmm_fit.summary()), language="text")

    with tab5:
        st.subheader("A-Priori Crossover Sample-Size & Statistical Power")
        rho = st.slider("Assumed within-operator correlation ρ", 0.10, 0.80, 0.45, 0.05)
        needed, curves = crossover_power_curve(within_corr=rho)
        st.write(
            "Minimum operators required for **80% power** (α = 0.05, 3-regime repeated-measures crossover):",
            {f"Cohen's f = {k:.2f}": f"N = {v} operators" for k, v in needed.items()},
        )
        fig_pwr = go.Figure()
        for col in curves.columns:
            fig_pwr.add_trace(go.Scatter(x=curves.index, y=curves[col], mode="lines+markers", name=col))
        fig_pwr.add_hline(y=0.80, line_dash="dash", line_color="gray", annotation_text="80% Target Power")
        fig_pwr.update_layout(
            title=f"Crossover RM-ANOVA Power Curve (ρ = {rho:.2f})",
            xaxis_title="Number of Operators (N)",
            yaxis_title="Statistical Power (1 - β)",
        )
        st.plotly_chart(fig_pwr, width="stretch")

        st.subheader("Mixed-Methods Convergent Joint Display")
        jd, val = mixed_methods_joint_display(df)
        st.caption(
            f"Convergent validity checks: Behavioral Agency vs. WDQ Autonomy r = {val['r_agency_wdq']:.2f} "
            f"(p < 0.001); Dynamic Trust vs. Jian Trust Scale r = {val['r_trust_jian']:.2f} (p < 0.001)."
        )
        st.dataframe(jd, width="stretch")


if __name__ == "__main__":
    main()
