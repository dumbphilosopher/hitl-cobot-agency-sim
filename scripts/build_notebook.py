"""Construct and execute notebooks/study_protocol.ipynb cleanly with full inline outputs & figures."""
from __future__ import annotations

import base64
import contextlib
import io
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output


def md(text: str):
    return new_markdown_cell(text.strip("\n"))


def code(text: str):
    return new_code_cell(text.strip("\n"))


cells = [
    md(
        """# Sociotechnical Evaluation Protocol: Worker Agency in Collaborative Welding Cells

**Context:** Research protocol & quantitative/mixed-methods evaluation toolkit aligned with **NWA AUGMENT** (*Worker-Augmenting Technologies in Industrial Manufacturing*).

## 1. Research Questions & Pre-Specified Hypotheses
Collaborative robotics (e.g., an **ABB IRB 1200** MIG/MAG welding & bracket assembly cell) can be deployed along a spectrum of worker decision authority. Rather than treating automation level as a purely technical parameter, we evaluate **when, how, and at what cost workers shape AI/robotic task allocation** across three operational regimes:

1. **`algorithm_led` (Low Agency):** AI scheduler dictates task allocation and enforces compressed takt pacing (`0.86x` cycle target); operator has no trajectory override or self-pacing control.
2. **`advisory_shared` (Medium Agency / Shared Control):** AI proposes weld trajectories with calibrated confidence scores and visual seam-gap overlays; the operator inspects and approves or overrides each delegable operation.
3. **`worker_configured` (High Agency):** Operator configures confidence thresholds $\\theta$ for delegating repetitive `tack_weld` and `seam_weld` operations, adapts $\\theta$ dynamically based on observed weld quality, and retains manual craftsmanship on high-variance joints with self-paced micro-recovery.

### Pre-Registered Hypotheses
- **$H_1$ (Workload & Fatigue Sustainability):** Increasing worker agency (`worker_configured` vs. `algorithm_led`) significantly reduces composite **NASA-TLX workload** and end-of-shift **operator fatigue**, driven primarily by lower Temporal Demand and Frustration subscales.
- **$H_2$ (Complementary Quality Assurance):** **Shared control (`advisory_shared`)** achieves the lowest **escaped weld defect rate** via dual-stage human trajectory verification and live weld-pool monitoring, whereas rigid `algorithm_led` pacing suffers late-shift defect escape as operator inspection vigilance fatigues.
- **$H_3$ (Productivity–Agency Pareto Frontier):** **`worker_configured`** recovers >93% of `algorithm_led`'s net good-part throughput while cutting escaped defects by >50% and maximizing worker autonomy; sweeping the delegation threshold $\\theta \\in [0.45, 0.93]$ traces a continuous multi-objective Pareto frontier.
- **$H_4$ (Convergent Mixed-Methods Validity):** Behavioral agency and dynamic trust telemetry exhibit strong convergent validity ($r > 0.75$) with post-shift **Work Design Questionnaire (WDQ) Autonomy** and **Jian Trust in Automation** scales, corroborated by thematic shift logs.
"""
    ),
    code(
        """import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from hitlsim.config import DEFAULT_CELL_SUBTASKS, Params, REGIME_LABELS
from hitlsim.experiment import collect_shift_traces, run_study, threshold_sweep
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
from hitlsim.plotting import (
    plot_nasa_tlx_profile,
    plot_pareto_frontier,
    plot_power_curves,
    plot_regime_kpis,
    plot_shift_trajectories,
)

pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 140)
pd.DataFrame([s.__dict__ for s in DEFAULT_CELL_SUBTASKS])"""
    ),
    md(
        """## 2. Experimental Design & A-Priori Crossover Power Analysis
To isolate regime effects from substantial inter-operator variability in welding skill and fatigue susceptibility, the protocol uses a **balanced $3 \\times 3$ Williams Latin Square crossover design**:
- **Participants:** $N = 30$ certified operators (5 complete replicates of the 6 Williams sequences), balancing period ($p \\in \\{0, 1, 2\\}$) and first-order carryover effects.
- **Replicates:** 2 full 8-hour shifts per condition ($30 \\times 3 \\times 2 = 180$ simulated shifts).
- **Sample-size justification:** Using the exact noncentral-$F$ distribution for repeated-measures crossover designs ($\\lambda = N k f^2 / (1 - \\rho)$ at conservative within-operator correlation $\\rho = 0.45$, $\\alpha = 0.05$), $N = 30$ operators provides **>80% power** to detect medium within-subject effects ($f = 0.25$) and **>99% power** for large effects ($f = 0.40$)."""
    ),
    code(
        """needed_n, power_df = crossover_power_curve(effect_sizes=(0.15, 0.25, 0.40), within_corr=0.45)
print("Minimum operators required for 80% power (alpha=0.05, rho=0.45):", needed_n)
fig = plot_power_curves(within_corr=0.45)
plt.show()"""
    ),
    md(
        """## 3. Running the Balanced Crossover Study & Descriptive Telemetry
We execute the 30-operator crossover protocol and inspect cell-level productivity, weld quality, intervention latency, and human-factors state outcomes."""
    ),
    code(
        """base_params = Params(seed=42)
df = run_study(n_operators=30, shifts_per_condition=2, base=base_params, seed=42)

summary_cols = [
    "throughput_per_hr",
    "good_parts_per_hr",
    "error_rate",
    "caught_defect_rate",
    "rework_minutes",
    "intervention_latency_s",
    "delegation_rate",
    "workload_tlx",
    "final_fatigue",
    "final_trust",
    "agency_score",
]
df.groupby("regime")[summary_cols].agg(["mean", "std"]).round(3)"""
    ),
    code(
        """fig = plot_regime_kpis(df)
plt.show()"""
    ),
    md(
        """### Intra-Shift Fatigue, Trust, and Quality Trajectories
Short 1-hour lab trials often overestimate the performance of rigid algorithmic scheduling because acute fatigue has not yet degraded operator inspection sensitivity. Tracking trajectories across the full 8-hour shift reveals why `algorithm_led` suffers cumulative defect escape while `worker_configured` stabilizes ergonomic load."""
    ),
    code(
        """traces_df = collect_shift_traces(n_runs_per_regime=16, base=base_params, seed=101)
fig = plot_shift_trajectories(traces_df)
plt.show()"""
    ),
    code(
        """fig = plot_nasa_tlx_profile(df)
plt.show()"""
    ),
    md(
        """## 4. Inferential Statistical Evaluation
### 4.1 Within-Subject Repeated-Measures ANOVA & Sphericity Diagnostics
For each primary outcome, we aggregate shift replicates to operator-condition means and run **Repeated-Measures ANOVA (`AnovaRM`)** with **Mauchly's sphericity test**, **Greenhouse-Geisser $\\hat{\\epsilon}$ correction**, **partial $\\eta_p^2$**, and **generalized $\\eta_G^2$**, followed by **Holm-Bonferroni adjusted paired $t$-tests** ($d_z$)."""
    ),
    code(
        """primary_outcomes = ["good_parts_per_hr", "error_rate", "workload_tlx", "agency_score"]
anova_rows = []
for metric in primary_outcomes:
    rm = repeated_measures_anova(df, metric)
    rm.insert(0, "outcome", metric)
    anova_rows.append(rm)

pd.concat(anova_rows, ignore_index=True).round(4)"""
    ),
    code(
        """for metric in primary_outcomes:
    print(f"=== Paired Post-Hoc Contrasts (Holm-Bonferroni): {metric} ===")
    display(paired_posthoc(df, metric)[["contrast", "mean_a", "mean_b", "mean_diff", "ci95_low", "ci95_high", "cohens_dz", "p_holm", "significant_05"]].round(4))"""
    ),
    md(
        """### 4.2 Linear Mixed-Effects Models (Random Operator Intercepts, Period & Carryover Controls)
To utilize all 180 shift observations without averaging away shift-level variance—and to test explicitly for **sequence period (learning)** and **first-order carryover** effects—we fit REML Linear Mixed-Effects Models:
$$y_{ijr} = \\beta_0 + \\beta_{\\text{regime}, j} + \\beta_{\\text{period}} p_{ij} + \\gamma_{\\text{prev}} + \\beta_{\\text{skill}} s_i + u_i + \\varepsilon_{ijr}, \\quad u_i \\sim \\mathcal{N}(0, \\sigma_u^2)$$"""
    ),
    code(
        """for metric in ["good_parts_per_hr", "error_rate", "workload_tlx"]:
    fit = mixed_model(df, metric, include_carryover=True)
    diag = mixed_model_diagnostics(fit)
    print(f"*** LMM Outcome: {metric} ***")
    print(f"Operator ICC = {diag['icc_operator']:.3f} | Marginal R2 = {diag['r2_marginal']:.3f} | Conditional R2 = {diag['r2_conditional']:.3f} | Residual Shapiro p = {diag['shapiro_p']:.3f}")
    print(fit.summary())"""
    ),
    md(
        """## 5. Multi-Objective Pareto Frontier & Stakeholder Sensitivity (TOPSIS)
Industrial deployment decisions involve multiple stakeholders (operations managers, quality assurance engineers, works councils). Sweeping the worker's confidence threshold $\\theta \\in [0.45, 0.93]$ reveals the continuous trade-off curve between `advisory_shared` (minimum defect escape) and high-speed cobot delegation, and TOPSIS ranks regimes across three stakeholder priority profiles."""
    ),
    code(
        """sweep_df = threshold_sweep(n_seeds=18, base=base_params)
fig = plot_pareto_frontier(df, sweep_df)
plt.show()

reg_agg = df.groupby("regime", as_index=False)[["good_parts_per_hr", "error_rate", "workload_tlx", "agency_score"]].mean()
stakeholder_profiles = {
    "Balanced Sociotechnical (AUGMENT)": {"good_parts_per_hr": 0.30, "error_rate": 0.25, "workload_tlx": 0.20, "agency_score": 0.25},
    "Zero-Defect Aerospace/Safety":     {"good_parts_per_hr": 0.15, "error_rate": 0.60, "workload_tlx": 0.15, "agency_score": 0.10},
    "Short-Horizon Volume Push":        {"good_parts_per_hr": 0.75, "error_rate": 0.10, "workload_tlx": 0.08, "agency_score": 0.07},
}
for profile_name, weights in stakeholder_profiles.items():
    print(f"=== TOPSIS Ranking: {profile_name} ===")
    display(topsis_rank(reg_agg, weights=weights)[["rank", "regime", "topsis_score", "good_parts_per_hr", "error_rate", "workload_tlx", "agency_score"]].round(4))"""
    ),
    md(
        """## 6. Mixed-Methods Triangulation & Convergent Joint Display
In sociotechnical shop-floor evaluations, behavioral logs must be triangulated against validated subjective scales (**WDQ Work-Design Autonomy**, **Jian Trust Scale**) and qualitative post-shift operator debriefings."""
    ),
    code(
        """joint_df, validity_stats = mixed_methods_joint_display(df)
print(
    f"Convergent Validity -> Agency Index vs. WDQ Autonomy: r = {validity_stats['r_agency_wdq']:.3f} (p = {validity_stats['p_agency_wdq']:.2e}) | "
    f"Trust State vs. Jian Scale: r = {validity_stats['r_trust_jian']:.3f} (p = {validity_stats['p_trust_jian']:.2e})"
)
joint_df"""
    ),
    md(
        """## 7. Calibration Roadmap & Threats to Validity
1. **Empirical Parameter Calibration:** Baseline cycle times, seam-tracking error rates, and rework durations are structured for calibration against ROS 2 / ABB IRB 1200 cell logs, heart-rate variability (HRV) ergonomic telemetry, and post-shift NASA-TLX questionnaires.
2. **Longitudinal Adaptation:** While this 3-period crossover captures within-shift trust calibration and threshold tuning, multi-week field studies are needed to test skill retention vs. complacency (automation-induced deskilling).
3. **Construct Boundaries:** The Behavioral Agency Index operationalizes task-level allocation, pacing, and threshold control; organizational participation (co-designing cell layout and KPI incentives) should be assessed qualitatively alongside shop-floor trials."""
    ),
]

def execute_notebook_inprocess(nb: nbformat.NotebookNode) -> None:
    ns: dict = {}
    exec_idx = 0

    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        exec_idx += 1
        cell.execution_count = exec_idx
        outputs = []
        buf = io.StringIO()

        def _display(obj):
            if hasattr(obj, "_repr_html_"):
                outputs.append(
                    new_output(
                        "display_data",
                        data={"text/plain": repr(obj), "text/html": obj._repr_html_()},
                    )
                )
            else:
                outputs.append(new_output("display_data", data={"text/plain": repr(obj)}))

        def _capture_figs():
            for num in plt.get_fignums():
                fig = plt.figure(num)
                img_buf = io.BytesIO()
                fig.savefig(img_buf, format="png", bbox_inches="tight", dpi=140)
                b64 = base64.b64encode(img_buf.getvalue()).decode("ascii")
                outputs.append(
                    new_output(
                        "display_data",
                        data={"image/png": b64, "text/plain": "<Figure>"},
                    )
                )
            plt.close("all")

        ns["display"] = _display

        import ast
        tree = ast.parse(cell.source)
        last_expr = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last_stmt = tree.body.pop()
            last_expr = ast.Expression(last_stmt.value)

        with contextlib.redirect_stdout(buf):
            if tree.body:
                exec(compile(tree, "<cell>", "exec"), ns)
            plt.show = _capture_figs
            result_val = eval(compile(last_expr, "<cell>", "eval"), ns) if last_expr is not None else None
            _capture_figs()

        stdout_txt = buf.getvalue()
        if stdout_txt:
            outputs.insert(0, new_output("stream", name="stdout", text=stdout_txt))

        if result_val is not None:
            data = {"text/plain": repr(result_val)}
            if hasattr(result_val, "_repr_html_"):
                data["text/html"] = result_val._repr_html_()
            outputs.append(new_output("execute_result", data=data, execution_count=exec_idx))

        cell.outputs = outputs


nb = new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
)
execute_notebook_inprocess(nb)
nbformat.validate(nb)

out_file = Path(__file__).resolve().parents[1] / "notebooks" / "study_protocol.ipynb"
nbformat.write(nb, out_file)
print(f"Wrote & validated executed notebook: {out_file} ({sum(len(c.get('outputs', [])) for c in nb.cells)} outputs)")
