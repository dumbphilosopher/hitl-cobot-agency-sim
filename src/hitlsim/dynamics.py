"""Human-factors dynamics: fatigue, trust calibration, NASA-TLX, and worker agency."""
from __future__ import annotations

import math
import numpy as np

from .config import Params, Regime


def clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))


def accumulate_fatigue(fatigue: float, duration_min: float, intensity: float, rate: float) -> float:
    """Konz / Jaber-Givi exponential fatigue accumulation bounded smoothly in [0, 1).

    F(t + dt) = 1 - (1 - F(t)) * exp(-rate * intensity * dt)
    """
    if duration_min <= 0.0 or intensity <= 0.0:
        return clip(fatigue)
    decay = math.exp(-rate * intensity * duration_min)
    return clip(1.0 - (1.0 - clip(fatigue)) * decay)


def recover_fatigue(fatigue: float, duration_min: float, recovery_rate: float, effectiveness: float = 1.0) -> float:
    """Exponential muscular & cognitive recovery during micro-breaks or light supervision.

    F(t + dt) = F(t) * exp(-recovery_rate * effectiveness * dt)
    """
    if duration_min <= 0.0 or effectiveness <= 0.0:
        return clip(fatigue)
    return clip(clip(fatigue) * math.exp(-recovery_rate * effectiveness * duration_min))


def update_trust(
    trust: float,
    cobot_succeeded: bool,
    explanation_clarity: float,
    p: Params,
    weight: float = 1.0,
) -> float:
    """Asymmetric dynamic trust update (Lee & See, 2004; Yang et al., 2017).

    Successes pull trust asymptotically toward high confidence; failures trigger
    a sharper drop (negativity bias), buffered modestly by transparent AI explanations.
    """
    trust = clip(trust)
    if cobot_succeeded:
        delta = p.trust_gain * weight * (0.85 + 0.30 * explanation_clarity) * (1.0 - trust)
        return clip(trust + delta, 0.05, 0.98)
    buffer = 1.0 - 0.25 * clip(explanation_clarity)
    delta = p.trust_loss * weight * buffer * (0.35 + 0.65 * trust)
    return clip(trust - delta, 0.05, 0.98)


def sample_ai_confidence(
    rng: np.random.Generator,
    ai_err_prob: float,
    ai_failed: bool,
    conf_noise: float,
) -> float:
    """Generate calibrated-plus-noise AI trajectory confidence score in [0.05, 0.99]."""
    base_conf = 0.94 - 1.85 * ai_err_prob - (0.14 if ai_failed else 0.0)
    noisy = base_conf + float(rng.normal(0.0, conf_noise))
    return clip(noisy, 0.05, 0.99)


def compute_nasa_tlx(
    regime: Regime,
    shift_minutes: float,
    physical_work_min: float,
    cognitive_work_min: float,
    rework_min: float,
    mean_fatigue: float,
    final_fatigue: float,
    escaped_rate: float,
    caught_rate: float,
    override_share: float,
    cobot_share: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Compute 6 NASA-TLX subscales (0-100) and unweighted Raw-TLX composite (Hart, 2006)."""
    phys_ratio = clip(physical_work_min / max(shift_minutes, 1.0))
    cog_ratio = clip(cognitive_work_min / max(shift_minutes, 1.0))
    rework_ratio = clip(rework_min / max(shift_minutes, 1.0))

    regime_temporal_base = {
        Regime.ALGORITHM: 76.0,
        Regime.ADVISORY: 48.0,
        Regime.WORKER: 34.0,
    }[regime]
    regime_frust_base = {
        Regime.ALGORITHM: 64.0,
        Regime.ADVISORY: 36.0,
        Regime.WORKER: 24.0,
    }[regime]

    mental = 24.0 + 52.0 * cog_ratio + 16.0 * override_share + 14.0 * mean_fatigue
    physical = 16.0 + 62.0 * phys_ratio + 22.0 * final_fatigue - 10.0 * cobot_share
    temporal = regime_temporal_base + 18.0 * rework_ratio + 12.0 * mean_fatigue
    performance = 22.0 + 340.0 * escaped_rate + 140.0 * caught_rate + 14.0 * final_fatigue
    effort = 22.0 + 38.0 * phys_ratio + 28.0 * cog_ratio + 22.0 * mean_fatigue
    frustration = (
        regime_frust_base
        + 180.0 * escaped_rate
        + 24.0 * final_fatigue
        + 12.0 * override_share
    )

    # Small measurement jitter representing natural subjective reporting variability
    subscales = {}
    for key, val in (
        ("tlx_mental", mental),
        ("tlx_physical", physical),
        ("tlx_temporal", temporal),
        ("tlx_performance", performance),
        ("tlx_effort", effort),
        ("tlx_frustration", frustration),
    ):
        subscales[key] = clip(val + float(rng.normal(0.0, 1.8)), 5.0, 96.0)

    subscales["workload_tlx"] = float(np.mean(list(subscales.values())))
    return subscales


def compute_agency_score(
    regime: Regime,
    delegable_ops: int,
    human_routed_ops: int,
    overrides: int,
    threshold_adjustments: int,
    microbreaks_taken: int,
    parts_done: int,
    rng: np.random.Generator,
) -> float:
    """Compute realized Behavioral & Structural Worker Agency Index in [0, 1].

    Combines Morgeson & Humphrey (2006) work-design autonomy dimensions:
      1. Decision-making & allocation authority (45%)
      2. Work-scheduling / self-pacing autonomy (30%)
      3. Method / AI-configuration control (25%)
    """
    d_ops = max(delegable_ops, 1)
    parts = max(parts_done, 1)

    if regime is Regime.ALGORITHM:
        # Operator has minimal scheduling/routing control; slight variance from manual craft execution
        manual_share = 1.0 - (human_routed_ops / d_ops)
        decision_auth = 0.08 + 0.10 * clip(manual_share)
        pacing_auth = 0.06
        config_ctrl = 0.04
    elif regime is Regime.ADVISORY:
        # Operator approves/overrides every AI proposal and sets natural inspection cadence
        override_ratio = clip(overrides / d_ops)
        decision_auth = 0.52 + 0.28 * clip(override_ratio / 0.45)
        pacing_auth = 0.46 + 0.20 * clip(microbreaks_taken / (parts * 0.25))
        config_ctrl = 0.30 + 0.15 * override_ratio
    else:
        # Operator configures delegation thresholds, adapts rules mid-shift, and self-paces
        cobot_delegated_ratio = clip(human_routed_ops / d_ops)
        # Balanced selective delegation (neither 0% nor blind 100%) reflects active agency
        selectivity = 1.0 - abs(cobot_delegated_ratio - 0.65)
        adapt_intensity = clip(threshold_adjustments / 12.0)
        decision_auth = 0.78 + 0.16 * clip(selectivity)
        pacing_auth = 0.76 + 0.18 * clip(microbreaks_taken / (parts * 0.20))
        config_ctrl = 0.74 + 0.20 * adapt_intensity

    raw = 0.45 * decision_auth + 0.30 * pacing_auth + 0.25 * config_ctrl
    return clip(raw + float(rng.normal(0.0, 0.015)), 0.05, 0.98)
