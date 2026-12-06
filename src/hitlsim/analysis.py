"""Statistical evaluation: RM-ANOVA with sphericity, Holm paired post-hocs, LMM, power, Pareto & TOPSIS."""
from __future__ import annotations

from itertools import combinations
import math
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multitest import multipletests


def operator_means(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Aggregate shift replicates to one mean observation per (operator, regime)."""
    clean = df.dropna(subset=[metric])
    return clean.groupby(["operator", "regime"], as_index=False)[metric].mean()


def sphericity_greenhouse_geisser(wide_matrix: np.ndarray) -> dict[str, float]:
    """Compute Mauchly's W and Greenhouse-Geisser epsilon for k >= 3 repeated measures."""
    n, k = wide_matrix.shape
    if k < 3 or n <= k:
        return {"mauchly_W": 1.0, "mauchly_p": 1.0, "gg_epsilon": 1.0}

    S = np.cov(wide_matrix, rowvar=False, ddof=1)
    # Orthonormal contrast matrix C of shape (k-1, k)
    helmert = np.zeros((k - 1, k))
    for i in range(k - 1):
        helmert[i, : i + 1] = 1.0
        helmert[i, i + 1] = -(i + 1)
        helmert[i] /= np.linalg.norm(helmert[i])

    CSC = helmert @ S @ helmert.T  # (k-1) x (k-1)
    trace_csc = float(np.trace(CSC))
    if trace_csc <= 1e-15:
        return {"mauchly_W": 1.0, "mauchly_p": 1.0, "gg_epsilon": 1.0}

    gg_eps = (trace_csc ** 2) / ((k - 1) * float(np.sum(CSC ** 2)))
    gg_eps = float(np.clip(gg_eps, 1.0 / (k - 1), 1.0))

    det_csc = max(float(np.linalg.det(CSC)), 1e-30)
    denom = (trace_csc / (k - 1)) ** (k - 1)
    W = float(np.clip(det_csc / max(denom, 1e-30), 1e-12, 1.0))

    # Bartlett-type chi-square approximation for Mauchly's W
    d_factor = 1.0 - (2 * (k - 1) ** 2 + (k - 1) + 2) / (6.0 * (k - 1) * (n - 1))
    df_chi = int((k * (k - 1)) // 2 - 1)
    chi_sq = -(n - 1) * d_factor * math.log(W)
    p_mauchly = float(1.0 - stats.chi2.cdf(max(chi_sq, 0.0), df=df_chi))
    return {"mauchly_W": W, "mauchly_p": p_mauchly, "gg_epsilon": gg_eps}


def repeated_measures_anova(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Within-subject Repeated-Measures ANOVA with Greenhouse-Geisser correction & effect sizes."""
    d = operator_means(df, metric)
    wide = d.pivot(index="operator", columns="regime", values=metric).dropna()
    k = wide.shape[1]
    n = wide.shape[0]
    if k < 2 or n < 3:
        raise ValueError(f"Metric '{metric}' has insufficient complete within-operator regimes (n={n}, k={k}).")

    balanced = wide.reset_index().melt(id_vars="operator", var_name="regime", value_name=metric)
    rm = AnovaRM(balanced, depvar=metric, subject="operator", within=["regime"]).fit()
    tab = rm.anova_table.copy()

    # Exact sums of squares decomposition for partial & generalized eta-squared
    mat = wide.to_numpy(dtype=float)
    grand_mean = mat.mean()
    subj_means = mat.mean(axis=1, keepdims=True)
    cond_means = mat.mean(axis=0, keepdims=True)

    ss_treat = float(n * np.sum((cond_means - grand_mean) ** 2))
    ss_subj = float(k * np.sum((subj_means - grand_mean) ** 2))
    ss_total = float(np.sum((mat - grand_mean) ** 2))
    ss_error = max(ss_total - ss_treat - ss_subj, 1e-12)

    eta_p2 = ss_treat / (ss_treat + ss_error)
    eta_g2 = ss_treat / (ss_treat + ss_subj + ss_error)

    sph = sphericity_greenhouse_geisser(mat)
    f_val = float(tab["F Value"].iloc[0])
    df1_gg = sph["gg_epsilon"] * float(tab["Num DF"].iloc[0])
    df2_gg = sph["gg_epsilon"] * float(tab["Den DF"].iloc[0])
    p_gg = float(1.0 - stats.f.cdf(f_val, df1_gg, df2_gg))

    tab["p_GG"] = [p_gg]
    tab["GG_eps"] = [sph["gg_epsilon"]]
    tab["Mauchly_W"] = [sph["mauchly_W"]]
    tab["Mauchly_p"] = [sph["mauchly_p"]]
    tab["eta_p2"] = [eta_p2]
    tab["eta_g2"] = [eta_g2]
    return tab


# Backward-compatible alias
oneway_anova = repeated_measures_anova


def paired_posthoc(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Paired within-operator t-tests with Holm-Bonferroni correction and Cohen's d_z."""
    d = operator_means(df, metric)
    wide = d.pivot(index="operator", columns="regime", values=metric).dropna()
    cols = list(wide.columns)
    if len(cols) < 2:
        raise ValueError(f"Metric '{metric}' requires at least 2 regimes with valid observations.")

    rows = []
    raw_p = []
    for a, b in combinations(cols, 2):
        diff = (wide[a] - wide[b]).to_numpy(dtype=float)
        n = len(diff)
        mean_diff = float(np.mean(diff))
        sd_diff = float(np.std(diff, ddof=1))
        se_diff = sd_diff / math.sqrt(n)
        t_stat, p_val = stats.ttest_rel(wide[a], wide[b])
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        dz = mean_diff / max(sd_diff, 1e-12)
        raw_p.append(float(p_val))
        rows.append(
            {
                "contrast": f"{a} - {b}",
                "mean_a": float(wide[a].mean()),
                "mean_b": float(wide[b].mean()),
                "mean_diff": mean_diff,
                "ci95_low": mean_diff - t_crit * se_diff,
                "ci95_high": mean_diff + t_crit * se_diff,
                "t_stat": float(t_stat),
                "p_raw": float(p_val),
                "cohens_dz": dz,
            }
        )

    reject, p_holm, _, _ = multipletests(raw_p, alpha=0.05, method="holm")
    out = pd.DataFrame(rows)
    out["p_holm"] = p_holm
    out["significant_05"] = reject
    return out


def mixed_model(df: pd.DataFrame, metric: str, include_carryover: bool = True):
    """Linear Mixed-Effects Model with random operator intercepts and crossover controls."""
    d = df.dropna(subset=[metric]).copy()
    if d["regime"].nunique() < 2:
        raise ValueError(f"Metric '{metric}' is only observed in a single regime; mixed model not applicable.")

    ref = "algorithm_led" if "algorithm_led" in set(d["regime"]) else sorted(d["regime"].unique())[0]
    terms = [f"C(regime, Treatment('{ref}'))"]
    if "period" in d.columns:
        terms.append("period")
    elif "order_pos" in d.columns:
        terms.append("order_pos")
    if include_carryover and "prev_regime" in d.columns and d["prev_regime"].nunique() > 1:
        # Indicator for coming off high-strain algorithmic pacing (identifiable alongside period)
        d["carry_from_algo"] = (d["prev_regime"] == "algorithm_led").astype(int)
        terms.append("carry_from_algo")
    if "experience_yrs" in d.columns:
        terms.append("experience_yrs")

    formula = f"{metric} ~ " + " + ".join(terms)
    return smf.mixedlm(formula, d, groups=d["operator"]).fit(reml=True, method="lbfgs")


def mixed_model_diagnostics(fit) -> dict[str, float]:
    """Compute ICC, Nakagawa marginal/conditional R^2, and Shapiro-Wilk residual check."""
    var_u = float(np.asarray(fit.cov_re).ravel()[0]) if fit.cov_re is not None else 0.0
    var_e = float(fit.scale)
    fe_pred = np.asarray(fit.model.exog @ fit.fe_params, dtype=float)
    var_f = float(np.var(fe_pred, ddof=1))
    denom = max(var_f + var_u + var_e, 1e-12)

    icc = var_u / max(var_u + var_e, 1e-12)
    r2_marginal = var_f / denom
    r2_conditional = (var_f + var_u) / denom

    resids = np.asarray(fit.resid, dtype=float)
    sample = resids[:5000]
    shapiro_w, shapiro_p = stats.shapiro(sample)
    return {
        "icc_operator": icc,
        "r2_marginal": r2_marginal,
        "r2_conditional": r2_conditional,
        "shapiro_W": float(shapiro_w),
        "shapiro_p": float(shapiro_p),
    }


def crossover_power_curve(
    effect_sizes: tuple[float, ...] = (0.15, 0.25, 0.40),
    within_corr: float = 0.45,
    k_groups: int = 3,
    alpha: float = 0.05,
    max_n: int = 60,
) -> tuple[dict[float, int], pd.DataFrame]:
    """Exact within-subject crossover RM-ANOVA power vs. operator sample size N.

    Uses noncentral F distribution with noncentrality lambda = N * k * f^2 / (1 - rho),
    df1 = k - 1, df2 = (N - 1) * (k - 1).
    """
    ns = np.arange(6, max_n + 1, 2)
    df1 = k_groups - 1
    curves: dict[str, list[float]] = {}
    needed: dict[float, int] = {}

    for f in effect_sizes:
        powers: list[float] = []
        min_n_80 = max_n
        found = False
        for n in ns:
            df2 = (int(n) - 1) * (k_groups - 1)
            f_crit = float(stats.f.ppf(1.0 - alpha, df1, df2))
            nc = (float(n) * k_groups * (f ** 2)) / max(1.0 - within_corr, 1e-6)
            pwr = float(1.0 - stats.ncf.cdf(f_crit, df1, df2, nc))
            powers.append(pwr)
            if not found and pwr >= 0.80:
                min_n_80 = int(n)
                found = True
        needed[f] = min_n_80
        curves[f"Cohen f={f:.2f}"] = powers

    curve_df = pd.DataFrame(curves, index=pd.Index(ns, name="n_operators"))
    return needed, curve_df


power_curve = crossover_power_curve


def pareto_front(
    df: pd.DataFrame,
    maximize: tuple[str, ...] = ("good_parts_per_hr", "agency_score"),
    minimize: tuple[str, ...] = ("workload_tlx", "error_rate"),
) -> pd.DataFrame:
    """Return non-dominated rows across multi-objective productivity, quality, and human criteria."""
    max_cols = [c if c in df.columns else "throughput_per_hr" for c in maximize]
    vals = np.column_stack([df[c].to_numpy(dtype=float) for c in max_cols] + [-df[c].to_numpy(dtype=float) for c in minimize])
    keep = np.ones(len(df), dtype=bool)
    for i, v in enumerate(vals):
        dominated = np.any(np.all(vals >= v, axis=1) & np.any(vals > v, axis=1))
        keep[i] = not dominated
    return df.loc[keep].copy()


def topsis_rank(
    df: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Multi-Criteria TOPSIS closeness ranking for stakeholder trade-off exploration.

    Positive weights indicate 'maximize'; negative keys are handled explicitly via polarity map.
    """
    weights = weights or {
        "good_parts_per_hr": 0.30,
        "error_rate": 0.25,
        "workload_tlx": 0.20,
        "agency_score": 0.25,
    }
    benefit_polarity = {
        "good_parts_per_hr": True,
        "throughput_per_hr": True,
        "agency_score": True,
        "final_trust": True,
        "error_rate": False,
        "workload_tlx": False,
        "final_fatigue": False,
    }
    cols = [c for c in weights if c in df.columns]
    w = np.array([weights[c] for c in cols], dtype=float)
    w = w / max(w.sum(), 1e-12)

    X = df[cols].to_numpy(dtype=float)
    norms = np.linalg.norm(X, axis=0)
    norms = np.where(norms < 1e-12, 1.0, norms)
    V = (X / norms) * w

    ideal_best = np.zeros(len(cols))
    ideal_worst = np.zeros(len(cols))
    for j, c in enumerate(cols):
        if benefit_polarity.get(c, True):
            ideal_best[j] = V[:, j].max()
            ideal_worst[j] = V[:, j].min()
        else:
            ideal_best[j] = V[:, j].min()
            ideal_worst[j] = V[:, j].max()

    d_best = np.linalg.norm(V - ideal_best, axis=1)
    d_worst = np.linalg.norm(V - ideal_worst, axis=1)
    score = d_worst / np.maximum(d_best + d_worst, 1e-12)

    out = df.copy()
    out["topsis_score"] = np.round(score, 4)
    out = out.sort_values("topsis_score", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def mixed_methods_joint_display(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Construct a convergent mixed-methods joint display linking telemetry, scales, and themes."""
    rows = []
    for reg, grp in df.groupby("regime"):
        top_theme = grp["qual_theme"].value_counts().index[0]
        top_pct = 100.0 * grp["qual_theme"].value_counts(normalize=True).iloc[0]
        sample_quote = grp.loc[grp["qual_theme"] == top_theme, "qual_operator_note"].iloc[0]
        rows.append(
            {
                "regime": reg,
                "good_parts_per_hr": round(float(grp["good_parts_per_hr"].mean()), 2),
                "error_rate_pct": round(100.0 * float(grp["error_rate"].mean()), 2),
                "nasa_tlx": round(float(grp["workload_tlx"].mean()), 1),
                "agency_index": round(float(grp["agency_score"].mean()), 3),
                "wdq_autonomy_1_7": round(float(grp["survey_wdq_autonomy_1_7"].mean()), 2),
                "jian_trust_1_7": round(float(grp["survey_jian_trust_1_7"].mean()), 2),
                "dominant_qual_theme": f"{top_theme} ({top_pct:.0f}%)",
                "exemplar_vignette": sample_quote,
            }
        )

    r_autonomy, p_autonomy = stats.pearsonr(df["agency_score"], df["survey_wdq_autonomy_1_7"])
    r_trust, p_trust = stats.pearsonr(df["final_trust"], df["survey_jian_trust_1_7"])
    validity = {
        "r_agency_wdq": float(r_autonomy),
        "p_agency_wdq": float(p_autonomy),
        "r_trust_jian": float(r_trust),
        "p_trust_jian": float(p_trust),
    }
    return pd.DataFrame(rows), validity
