"""Streamlit dashboard: streamlit run src/hitlsim/app.py"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from hitlsim.config import Params, Regime
from hitlsim.experiment import run_study, threshold_sweep
from hitlsim.analysis import oneway_anova, mixed_model, pareto_front, power_curve

st.set_page_config(page_title="HITL Cobot Agency Sim", layout="wide")
st.title("Worker agency vs. productivity in a collaborative cell")

with st.sidebar:
    st.header("Scenario")
    ai_err = st.slider("AI base error", 0.01, 0.20, 0.06, 0.01)
    p_rep = st.slider("Repetitive task share", 0.1, 0.9, 0.55, 0.05)
    thr = st.slider("Worker delegation threshold", 0.4, 0.95, 0.75, 0.05)
    n_ops = st.slider("Operators", 6, 60, 20)
    fat = st.slider("Fatigue rate (x1e-4/min)", 4, 20, 9)
    go = st.button("Run study", type="primary")

base = Params(ai_base_error=ai_err, p_repetitive=p_rep, threshold=thr, fatigue_rate=fat * 1e-4)


@st.cache_data(show_spinner="Simulating...")
def _run(params_dict, n):
    return run_study(n_operators=n, shifts_per_operator=2, base=Params(**params_dict))


df = _run(base.__dict__, n_ops)
metrics = ["throughput_per_hr", "error_rate", "workload_tlx", "agency_score", "final_trust", "final_fatigue"]
tab1, tab2, tab3, tab4 = st.tabs(["Regime comparison", "Pareto trade-offs", "Statistics", "Power & threshold"])

with tab1:
    m = st.selectbox("Metric", metrics)
    st.plotly_chart(px.box(df, x="regime", y=m, color="regime", points="all"), use_container_width=True)
    st.dataframe(df.groupby("regime")[metrics].mean().round(3))

with tab2:
    agg = df.groupby("regime")[metrics].mean().reset_index()
    sweep = threshold_sweep(base=base, n=8)
    sweep["regime"] = "worker thr=" + sweep["threshold"].round(2).astype(str)
    cand = pd.concat([agg, sweep[agg.columns]], ignore_index=True)
    cand["pareto"] = cand.index.isin(pareto_front(cand).index)
    st.plotly_chart(px.scatter(cand, x="throughput_per_hr", y="agency_score", size="workload_tlx",
                    color="pareto", hover_name="regime", title="Throughput vs agency (size = workload)"),
                    use_container_width=True)
    st.plotly_chart(px.scatter(cand, x="workload_tlx", y="error_rate", color="pareto", hover_name="regime"),
                    use_container_width=True)

with tab3:
    m = st.selectbox("Outcome", metrics, key="stat")
    st.subheader("One-way ANOVA (operator means)")
    st.dataframe(oneway_anova(df, m))
    st.subheader("Mixed model (random intercept: operator)")
    st.text(str(mixed_model(df, m).summary()))

with tab4:
    needed, curves = power_curve()
    st.write({f"f={k}": f"N≈{int(np.ceil(v))}" for k, v in needed.items()})
    st.line_chart(curves)
    st.plotly_chart(px.line(threshold_sweep(base=base, n=8), x="threshold",
                    y=["throughput_per_hr", "workload_tlx", "agency_score"]), use_container_width=True)
