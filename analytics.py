"""Deterministic analytics for processed triage results.

The Streamlit Analytics tab and the tests both use these pure functions. No
numbers are typed into the UI: every count, rate, and cross-tab is derived from
the structured extraction and guardrail output.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

GUARDRAIL_STATUSES = [
    "passed",
    "safety_override",
    "abstention",
    "hallucination_warning",
]

URGENCY_ORDER = [
    "Routine_Log",
    "QA_Investigation",
    "Urgent_Vigilance_Escalation",
]

# Underscore pairs that read better joined by a slash than by a space.
_SLASH_PAIRS = {
    "Hardware_Software": "Hardware/software",
    "Consumable_Batch": "Consumable/batch",
    "User_Setup": "User/setup",
    "Clinical_Biological": "Clinical/biological",
}

# Codes whose readable form is not a mechanical transform of the raw value.
_LABEL_OVERRIDES = {
    "abstention": "Insufficient data",
    "hallucination_warning": "Ungrounded quote",
}

_ACRONYMS = {"QA", "PII", "ICD"}


def humanize(value: Any) -> str:
    """Render a raw code as readable words with no underscores or raw codes.

    For example ``Urgent_Vigilance_Escalation`` becomes ``Urgent vigilance
    escalation``, ``INSUFFICIENT_DATA`` becomes ``Insufficient data``, and
    ``hallucination_warning`` becomes ``Ungrounded quote``.
    """
    text = str(value or "").strip()
    if not text:
        return ""
    if text in _LABEL_OVERRIDES:
        return _LABEL_OVERRIDES[text]
    for raw, readable in _SLASH_PAIRS.items():
        text = text.replace(raw, readable)
    words = text.replace("_", " ").split()
    rendered: list[str] = []
    for index, word in enumerate(words):
        if word.upper() in _ACRONYMS:
            rendered.append(word.upper())
        elif index == 0 or "/" in word:
            rendered.append(word[:1].upper() + word[1:].lower())
        else:
            rendered.append(word.lower())
    return " ".join(rendered)


def guardrail_status(flags: Iterable[str] | None) -> str:
    """Collapse guardrail flags into one display status with precedence."""
    flag_set = set(flags or [])
    if "HALLUCINATION_WARNING" in flag_set:
        return "hallucination_warning"
    if "INSUFFICIENT_DATA_ABSTENTION" in flag_set:
        return "abstention"
    if "SAFETY_OVERRIDE_TRIGGERED" in flag_set:
        return "safety_override"
    return "passed"


def payload_to_row(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalise one pipeline payload into a flat analytics row."""
    guardrail = payload["guardrails"]
    display = guardrail.display_extraction
    return {
        "report_key": payload.get("report_key"),
        "root_cause_category": display.get("root_cause_category"),
        "failure_mode": display.get("failure_mode") or "unknown",
        "routed_to": display.get("routed_to"),
        "recommended_urgency": guardrail.final_urgency,
        "clinical_harm_detected": bool(display.get("clinical_harm_detected")),
        "guardrail_status": guardrail_status(guardrail.flags),
        "flags": list(guardrail.flags),
    }


def summarise_rows(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate flat analytics rows into counts, rates, and a cross-tab."""
    row_list = list(rows)
    total = len(row_list)

    def counts(field: str) -> dict[str, int]:
        counter = Counter(str(row.get(field) or "unknown") for row in row_list)
        return dict(counter.most_common())

    failure_mode_counts = counts("failure_mode")
    root_cause_counts = counts("root_cause_category")
    owner_counts = counts("routed_to")
    urgency_counts = counts("recommended_urgency")

    guardrail_counts = {status: 0 for status in GUARDRAIL_STATUSES}
    for row in row_list:
        status = row.get("guardrail_status") or "passed"
        guardrail_counts[status] = guardrail_counts.get(status, 0) + 1

    def count_rows_with_any_flag(*flag_names: str) -> int:
        wanted = set(flag_names)
        return sum(1 for row in row_list if wanted.intersection(row.get("flags") or []))

    any_safety_override_flag_count = count_rows_with_any_flag("SAFETY_OVERRIDE_TRIGGERED")
    any_abstention_flag_count = count_rows_with_any_flag("INSUFFICIENT_DATA_ABSTENTION")
    any_ungrounded_flag_count = count_rows_with_any_flag(
        "HALLUCINATION_WARNING", "UNGROUNDED_RISK_SIGNAL"
    )

    harm_count = sum(1 for row in row_list if row.get("clinical_harm_detected"))
    harm_rate = harm_count / total if total else 0.0

    owners = sorted(owner_counts)
    urgencies = [urgency for urgency in URGENCY_ORDER if urgency in urgency_counts]
    urgencies += sorted(set(urgency_counts) - set(urgencies))
    crosstab: dict[str, dict[str, int]] = {
        owner: {urgency: 0 for urgency in urgencies} for owner in owners
    }
    for row in row_list:
        owner = str(row.get("routed_to") or "unknown")
        urgency = str(row.get("recommended_urgency") or "unknown")
        crosstab.setdefault(owner, {urgency: 0 for urgency in urgencies})
        if urgency not in crosstab[owner]:
            crosstab[owner][urgency] = 0
        crosstab[owner][urgency] += 1

    return {
        "total_reports": total,
        "failure_mode_counts": failure_mode_counts,
        "root_cause_counts": root_cause_counts,
        "owner_counts": owner_counts,
        "urgency_counts": urgency_counts,
        "guardrail_status_counts": guardrail_counts,
        "any_safety_override_flag_count": any_safety_override_flag_count,
        "any_abstention_flag_count": any_abstention_flag_count,
        "any_ungrounded_flag_count": any_ungrounded_flag_count,
        "clinical_harm_count": harm_count,
        "clinical_harm_rate": round(harm_rate, 4),
        "urgency_owner_crosstab": crosstab,
    }


def summarise_payloads(payloads: Iterable[dict[str, Any]]) -> dict[str, Any]:
    return summarise_rows(payload_to_row(payload) for payload in payloads)
