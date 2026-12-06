"""Parameters for the collaborative assembly/welding cell simulation."""
from dataclasses import dataclass, field
from enum import Enum


class Regime(str, Enum):
    ALGORITHM = "algorithm_led"      # low agency
    ADVISORY = "advisory_shared"     # medium agency
    WORKER = "worker_configured"     # high agency


@dataclass
class Params:
    shift_minutes: float = 480.0
    n_tasks: int = 400
    # task mix
    p_repetitive: float = 0.55          # share of tasks that are repetitive (delegable)
    mean_manual_time: float = 2.2       # min, operator doing a task manually (lognormal mean)
    cobot_time: float = 1.6             # min, cobot executing a task
    # AI quality
    ai_base_error: float = 0.06         # error prob for AI at complexity 0.5
    ai_conf_noise: float = 0.12         # noise on reported confidence (calibration quality)
    # operator
    op_base_error: float = 0.04
    detect_skill: float = 0.80          # prob. to catch an AI error when reviewing (rested)
    review_time: float = 0.25           # min to approve a recommendation
    override_time: float = 0.60         # min extra to override and correct
    rework_time: float = 3.0            # min to repair an escaped/caught defect
    # regime 1: rigid pacing
    pace_time: float = 1.9              # min per task imposed by the algorithm
    # regime 3: worker-configured
    threshold: float = 0.75             # confidence threshold for auto-delegation
    setup_minutes: float = 6.0          # one-off configuration cost
    # operator dynamics
    fatigue_rate: float = 0.0009        # fatigue gain per busy minute (baseline load)
    recovery_rate: float = 0.0004       # fatigue recovery per idle minute
    pacing_stress: float = 1.8          # fatigue multiplier under rigid pacing
    review_load: float = 0.7            # fatigue multiplier for review work
    trust_gain: float = 0.02
    trust_loss: float = 0.12
    trust0: float = 0.5
    seed: int = 0
