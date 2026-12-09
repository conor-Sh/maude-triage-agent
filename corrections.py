"""Deterministic source-vs-model correction detection for the demo.

The submitter's ``event_type`` is the source label. The model's extracted
assessment is compared with what that label implies. This is a pure function
over already-computed demo data: it never calls a model and it feeds the demo's
"what the model corrected" callout and report-selector badges.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

URGENT = "Urgent_Vigilance_Escalation"
CLINICAL_SAFETY = "Clinical_Safety"
# A Malfunction label implies a device-side cause. These are the model-side
# categories that still agree with that device-malfunction framing.
MALFUNCTION_ROOT_CAUSES = {
    "Hardware_Software_Defect",
    "Consumable_Batch_Issue",
    "INSUFFICIENT_DATA",
}

_REASON_TEXT = {
    "clinical_harm": "the model found clinical harm",
    "routing": "routed to Clinical Safety",
    "harm_missed": "the model found no clinical harm",
    "urgency_under": "rated it below Urgent",
}


def _humanize(value: str | None) -> str:
    return (value or "an unstated cause").replace("_", " ")


@dataclass(frozen=True)
class Correction:
    """The parts of a model assessment that disagree with the source label."""

    source_event_type: str
    reasons: tuple[str, ...]
    root_cause: str | None = None

    @property
    def is_correction(self) -> bool:
        return bool(self.reasons)

    def summary(self) -> str:
        """One plain-language sentence naming what the model changed."""
        if not self.reasons:
            return ""
        source = self.source_event_type or "an unlabelled event"
        phrases = [
            (
                f"reassigned the root cause to {_humanize(self.root_cause)}"
                if reason == "root_cause"
                else _REASON_TEXT[reason]
            )
            for reason in self.reasons
        ]
        return f"Filed as {source} - {join_phrases(phrases)}."


def join_phrases(phrases: list[str]) -> str:
    if len(phrases) == 1:
        return phrases[0]
    if len(phrases) == 2:
        return f"{phrases[0]} and {phrases[1]}"
    return ", ".join(phrases[:-1]) + f", and {phrases[-1]}"


def detect_correction(
    source_event_type: str | None,
    extraction: Mapping[str, Any],
    model_urgency: str | None,
) -> Correction:
    """Return the corrections implied by one source label and model assessment.

    ``model_urgency`` must be the model's own urgency, before any deterministic
    safety override or abstention changes it, so a guardrail escalation is never
    reported as a model correction.

    ``Malfunction`` is the label most often wrong in the cached set: it implies
    no clinical harm and a device-side cause. Any harm, clinical-safety routing,
    or non-device-side root cause (for example a user-setup error) is therefore a
    model correction. The source has no urgency field, so a higher model urgency
    alone does not count as a correction. ``Injury`` and ``Death`` imply harm and
    urgency, so only an under-triage of those labels counts.
    """
    source = (source_event_type or "").strip()
    harm = bool(extraction.get("clinical_harm_detected"))
    root_cause = extraction.get("root_cause_category")
    routed_to = extraction.get("routed_to")
    urgent = model_urgency == URGENT

    reasons: list[str] = []
    root_cause_reassigned: str | None = None
    if source == "Malfunction":
        if harm:
            reasons.append("clinical_harm")
        if routed_to == CLINICAL_SAFETY:
            reasons.append("routing")
        if root_cause and root_cause not in MALFUNCTION_ROOT_CAUSES:
            reasons.append("root_cause")
            root_cause_reassigned = root_cause
    elif source in {"Injury", "Death"}:
        if not harm:
            reasons.append("harm_missed")
        if not urgent:
            reasons.append("urgency_under")

    return Correction(
        source_event_type=source,
        reasons=tuple(reasons),
        root_cause=root_cause_reassigned,
    )
