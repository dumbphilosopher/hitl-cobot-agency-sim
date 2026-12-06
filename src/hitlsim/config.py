"""Configuration and domain parameters for the HITL collaborative welding/assembly cell."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum


class Regime(str, Enum):
    """Three levels of worker agency in collaborative manufacturing task allocation."""

    ALGORITHM = "algorithm_led"       # Low agency: AI schedules & enforces rigid takt pacing
    ADVISORY = "advisory_shared"      # Medium agency: Shared control with confidence & explanation
    WORKER = "worker_configured"      # High agency: Worker sets delegation thresholds & self-paces


REGIME_LABELS: dict[str, str] = {
    Regime.ALGORITHM.value: "Algorithm-Led (Low Agency)",
    Regime.ADVISORY.value: "Advisory / Shared Control (Medium Agency)",
    Regime.WORKER.value: "Worker-Configured (High Agency)",
}


@dataclass(frozen=True)
class SubtaskSpec:
    """Specification of a manufacturing sub-operation within a single part cycle.

    Inspired by an automotive tubular chassis / bracket welding cell (e.g., ABB IRB 1200 +
    rotary fixture table): each workpiece undergoes fixture alignment, tack welding,
    continuous MIG/MAG seam welding, and inline quality verification.
    """

    name: str
    manual_mean_min: float      # Mean manual execution duration (minutes, rested)
    cobot_mean_min: float       # Mean cobot execution duration (minutes)
    base_complexity: float      # Nominal geometric/process complexity in [0, 1]
    repetitive_prob: float      # Probability that the operation is standard/repetitive on a given part
    physical_load: float        # Physical ergonomic intensity in [0, 1]
    cognitive_load: float       # Cognitive/visual precision intensity in [0, 1]
    delegable: bool             # Whether cobot hardware can execute this operation


DEFAULT_CELL_SUBTASKS: tuple[SubtaskSpec, ...] = (
    SubtaskSpec(
        name="fixture_load",
        manual_mean_min=0.55,
        cobot_mean_min=0.65,
        base_complexity=0.55,
        repetitive_prob=0.35,
        physical_load=0.70,
        cognitive_load=0.45,
        delegable=False,  # Operator loads and clamps irregular stamped sub-components
    ),
    SubtaskSpec(
        name="tack_weld",
        manual_mean_min=0.65,
        cobot_mean_min=0.45,
        base_complexity=0.45,
        repetitive_prob=0.65,
        physical_load=0.60,
        cognitive_load=0.55,
        delegable=True,
    ),
    SubtaskSpec(
        name="seam_weld",
        manual_mean_min=1.15,
        cobot_mean_min=0.75,
        base_complexity=0.38,
        repetitive_prob=0.80,
        physical_load=0.85,
        cognitive_load=0.50,
        delegable=True,
    ),
    SubtaskSpec(
        name="qc_inspect",
        manual_mean_min=0.30,
        cobot_mean_min=0.25,
        base_complexity=0.35,
        repetitive_prob=0.70,
        physical_load=0.25,
        cognitive_load=0.65,
        delegable=False,  # Operator performs visual seam check & part unload
    ),
)


@dataclass(frozen=True)
class Params:
    """Simulation parameters for an 8-hour collaborative welding/assembly shift."""

    shift_minutes: float = 480.0
    max_parts: int = 350

    # Workpiece / process mix modifiers
    repetitive_scale: float = 1.0       # Multiplier on subtask repetitive probabilities
    part_arrival_gap_min: float = 0.05  # Conveyor indexing time between workpieces (min)

    # AI perception & trajectory planner characteristics
    ai_base_error: float = 0.075        # Baseline cobot weld-path / seam-tracking defect prob
    ai_conf_noise: float = 0.10         # Calibration noise (std) on AI confidence estimate
    explanation_clarity: float = 0.75   # Clarity of seam-vision overlay & rationale in [0, 1]

    # Human operator baseline characteristics
    op_base_error: float = 0.032        # Baseline manual weld defect probability (rested)
    op_speed_factor: float = 1.0        # Individual manual speed multiplier (<1 faster, >1 slower)
    detect_skill: float = 0.82          # Probability rested operator spots an AI trajectory/weld flaw
    review_time_min: float = 0.18       # Time to inspect AI trajectory recommendation & approve (min)
    override_time_min: float = 0.38     # Time to reject AI trajectory & reprogram/switch to manual (min)
    rework_time_min: float = 1.85       # Time to grind out & re-weld a caught defect in-station (min)

    # Regime 1 (Algorithm-led): rigid takt pacing
    paced_speedup: float = 0.86         # Forced cycle compression factor (<1 speeds up, raises error/stress)
    pacing_stress_mult: float = 1.65    # Temporal stress multiplier on fatigue accumulation

    # Regime 3 (Worker-configured): worker-chosen delegation policy
    delegation_threshold: float = 0.72  # Initial AI confidence threshold for auto-delegating subtasks
    adaptive_threshold: bool = True     # Worker nudges threshold up/down based on observed cobot quality
    setup_calibration_min: float = 4.5  # Start-of-shift time for worker to configure cobot rules (min)
    microbreak_trigger: float = 0.32    # Fatigue level above which unpaced operator takes brief recovery
    microbreak_max_min: float = 0.35    # Max micro-recovery pause between parts (min)

    # Human-factors dynamics (Konz/Jaber exponential fatigue & Lee-See dynamic trust)
    fatigue_rate: float = 0.0036        # Exponential fatigue accumulation rate per weighted work-minute
    recovery_rate: float = 0.0110       # Exponential recovery rate per rest/parallel-monitoring minute
    fatigue_slowdown: float = 0.32      # Max manual cycle-time penalty at full fatigue (+32%)
    fatigue_error_mult: float = 2.10    # Manual defect multiplier at high fatigue
    trust0: float = 0.62                # Initial operator trust in cobot at shift start
    trust_gain: float = 0.028           # Trust increment on successful cobot execution
    trust_loss: float = 0.135           # Negativity-biased trust drop on observed cobot defect

    # Random seed
    seed: int = 42

    def with_updates(self, **kwargs) -> "Params":
        data = asdict(self)
        data.update(kwargs)
        return Params(**data)
