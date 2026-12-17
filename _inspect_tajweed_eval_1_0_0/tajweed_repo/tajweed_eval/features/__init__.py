"""features/: per-measure extractors, joint scoring for overlapping SlotGroups, quality flags before scoring."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FeatureRecord:
    slot_id: str
    values: dict
    quality_flags: frozenset = field(default=frozenset())

    @property
    def usable(self) -> bool:
        """False when a quality flag routes the slot to `uncertain` before any threshold."""
        return not self.quality_flags


from .extract import ClipContext, extract_features, joint_scores, span_in_layer  # noqa: E402
from .hypotheses import apply_edits, slot_edits  # noqa: E402

__all__ = ["ClipContext", "FeatureRecord", "apply_edits", "extract_features", "joint_scores", "slot_edits",
           "span_in_layer"]
