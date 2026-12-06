"""Statistical analysis: ANOVA, mixed-effects models, power analysis, Pareto front."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.power import FTestAnovaPower
from statsmodels.stats.multicomp import pairwise_tukeyhsd


def operator_means(df, metric):
    return df.groupby(["operator", "regime"], as_index=False)[metric].mean()


def oneway_anova(df, metric):
    d = operator_means(df, metric)
    m = smf.ols(f"{metric} ~ C(regime)", d).fit()
    return anova_lm(m, typ=2)


def mixed_model(df, metric):
    """Random intercept per operator; fixed effects: regime, operator skill, order position."""
    d = df.dropna(subset=[metric])
    return smf.mixedlm(f"{metric} ~ C(regime) + skill + order_pos", d, groups=d["operator"]).fit(reml=True)


def tukey(df, metric):
    d = operator_means(df, metric).dropna()
    return pairwise_tukeyhsd(d[metric], d["regime"])


def eta_squared(anova_table):
    ss = anova_table["sum_sq"]
    return ss.iloc[0] / ss.sum()


def power_curve(effect_sizes=(0.1, 0.25, 0.4), k_groups=3, alpha=0.05, max_n=120):
    """Total N needed for Cohen's f effect sizes (small/medium/large) at power .8, plus power vs N."""
    pw = FTestAnovaPower()
    needed = {f: pw.solve_power(effect_size=f, alpha=alpha, power=0.8, k_groups=k_groups) for f in effect_sizes}
    ns = np.arange(6, max_n, 3)
    curves = {f: [pw.power(effect_size=f, nobs=n, alpha=alpha, k_groups=k_groups) for n in ns] for f in effect_sizes}
    return needed, pd.DataFrame(curves, index=ns)


def pareto_front(df, maximize=("throughput_per_hr", "agency_score"), minimize=("workload_tlx", "error_rate")):
    """Non-dominated rows (df must hold one row per candidate configuration)."""
    vals = np.column_stack([df[c] for c in maximize] + [-df[c] for c in minimize])
    keep = []
    for i, v in enumerate(vals):
        dominated = np.any(np.all(vals >= v, axis=1) & np.any(vals > v, axis=1))
        keep.append(not dominated)
    return df[np.array(keep)]
