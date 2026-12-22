"""Engine-agnostic biometric evaluation framework (verification, identification, plots)."""

from src.evaluation.identification import (
    ClosedSetMetrics,
    OpenSetMetrics,
    compute_closed_set_metrics,
    compute_open_set_metrics,
)
from src.evaluation.protocols import evaluate_score_matrix_protocol
from src.evaluation.verification import (
    DistributionSummary,
    VerificationMetrics,
    calibrate_eer_threshold,
    compute_eer,
    compute_tar_at_far,
    evaluate_verification,
    sweep_far_frr,
)

__all__ = [
    "ClosedSetMetrics",
    "DistributionSummary",
    "OpenSetMetrics",
    "VerificationMetrics",
    "calibrate_eer_threshold",
    "compute_closed_set_metrics",
    "compute_eer",
    "compute_open_set_metrics",
    "compute_tar_at_far",
    "evaluate_score_matrix_protocol",
    "evaluate_verification",
    "sweep_far_frr",
]
