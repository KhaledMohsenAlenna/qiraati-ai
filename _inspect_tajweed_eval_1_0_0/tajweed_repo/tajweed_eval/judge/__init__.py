"""judge/ (Stage 3): quality gating, per-rule scorers, stratum-aware conformal thresholds (shift-robust for
children), adaptive updates from reviewer feedback, and root-cause attribution."""
from .attribution import attribute
from .conformal import MondrianConformal, ShiftRadius, Thresholds, estimate_radius, g_fn, g_inv
from .gating import BLOCKING, gate_reason
from .judge import MODES, Judge, JudgeConfig
from .scorers import Scorer, family, feature_vector
from .tempo_fit import apply_tier2_scale, fit_tier2_scale
from .verdict import ACCEPT, NOT_JUDGED, REJECT, SUPPRESSED, UNCERTAIN

__all__ = ["MODES", "ACCEPT", "BLOCKING", "Judge", "JudgeConfig", "MondrianConformal", "NOT_JUDGED", "REJECT", "SUPPRESSED",
           "Scorer", "ShiftRadius", "Thresholds", "UNCERTAIN", "apply_tier2_scale", "attribute", "estimate_radius",
           "family", "feature_vector", "fit_tier2_scale", "g_fn", "g_inv", "gate_reason"]
