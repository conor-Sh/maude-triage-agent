"""Deterministic responsible-AI guardrails.

These checks run *after* LLM extraction and *before* anything is shown as a
triage result. They are intentionally rule-based: the same input always produces
the same decisions, which is what makes the audit trail defensible.

Order:
1. verbatim grounding (anti-hallucination)
2. calibrated abstention (insufficient data)
3. additive fail-safe safety override (never downgrades urgency)
4. PII / GDPR redaction for display and logs
5. prompt-injection detection (narratives are untrusted input)
6. human-in-the-loop lock (status is always PENDING_QA_SPECIALIST_APPROVAL)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from agent import Extraction

PENDING_STATUS = "PENDING_QA_SPECIALIST_APPROVAL"

URGENCY_RANK = {
    "Routine_Log": 0,
    "QA_Investigation": 1,
    "Urgent_Vigilance_Escalation": 2,
}


def _higher_urgency(current: str, floor: str) -> str:
    """Return whichever urgency is higher so guardrails can only raise it."""
    return floor if URGENCY_RANK.get(floor, 0) > URGENCY_RANK.get(current, 0) else current


# High-risk clinical terms. The list is deliberately explicit and auditable.
# "Close variants" cover common inflections; the override is additive only.
# Specific phrases are preferred over bare words (e.g. "broken arm" rather than
# "broken") to avoid false positives from unrelated uses of the bare word.
HIGH_RISK_TERMS: tuple[str, ...] = (
    "hospitalized",
    "hospitalised",
    "hospitalization",
    "hospitalisation",
    "admitted to hospital",
    "admitted to the hospital",
    "sent to hospital",
    "sent to the hospital",
    "taken to hospital",
    "taken to the hospital",
    "sent to the emergency room",
    "taken to the emergency room",
    "hospital visit",
    "emergency room",
    "emergency department",
    "er visit",
    "unconscious",
    "seizure",
    "seizures",
    "burn",
    "burns",
    "burned",
    "burnt",
    "severe hypoglycemia",
    "severe hypoglycaemia",
    "diabetic ketoacidosis",
    "dka",
    "death",
    "died",
    "fatal",
    "passed away",
    "life-threatening",
    "life threatening",
    "permanent impairment",
    "disability",
    "fracture",
    "fractured",
    "broken bone",
    "broken arm",
    "broken leg",
    "broken wrist",
    "broken hip",
    "broken ankle",
    "broken hand",
    "broken foot",
    "broken shoulder",
    "broken pelvis",
    "broken rib",
    "surgery",
    "surgeries",
    "surgical",
    "intensive care",
    "icu",
    "life support",
    "amputation",
    "amputated",
    "anaphylaxis",
    "anaphylactic",
    "stroke",
    "cardiac arrest",
    "respiratory arrest",
    "hemorrhage",
    "haemorrhage",
    "hemorrhaging",
    "haemorrhaging",
    "transfusion",
    "permanent injury",
    "permanent injuries",
)

NEGATION_CUES: tuple[str, ...] = (
    "no ",
    "not ",
    "without ",
    "denies ",
    "denied ",
    "negative for ",
    "never ",
    "did not ",
    "does not ",
    "was not ",
    "were not ",
    "is not ",
    "are not ",
    "no evidence of ",
    "ruled out ",
)

CONTRASTIVE_BOUNDARY_RE = re.compile(
    r"[.;\n]|\b(?:but|however|although|though|yet|whereas|while)\b",
    re.IGNORECASE,
)

CLAUSE_BOUNDARY_RE = re.compile(
    r"[.;\n]|\b(?:but|however|although|though|yet|whereas|while|and|which|who|where)\b",
    re.IGNORECASE,
)

DENIAL_AFTER_RE = re.compile(
    r"^\s*(?:was|were|is|are|has been|have been|had been)\s+(?:not|never)\s+"
    r"(?:reported|noted|documented|recorded|mentioned)\b",
    re.IGNORECASE,
)

GENERIC_HARM_DENIAL_RE = re.compile(
    r"^\s*(?:the\s+)?(?:patient\s+)?(?:"
    r"(?:no|without|denies?|denied|negative for|ruled out)\s+"
    r"(?:any\s+|evidence\s+of\s+)?(?:injur(?:y|ies)|harm)"
    r"(?:\s+(?:was|were|is|are|has been|have been|had been)\s+"
    r"(?:reported|noted|documented|recorded|mentioned))?"
    r"|(?:injur(?:y|ies)|harm)\s+(?:was|were|is|are|has been|have been|had been)\s+"
    r"(?:not|never)\s+(?:reported|noted|documented|recorded|mentioned)"
    r")(?:\s+(?:by\b.*)?)?$",
    re.IGNORECASE,
)

STRONG_TRUNCATION_MARKERS: tuple[str, ...] = (
    "no more information",
    "no additional information",
    "no further information",
    "insufficient information",
    "information is limited",
    "limited information",
    "details are not provided",
    "details were not provided",
    "not enough information",
)

WEAK_TRUNCATION_MARKERS: tuple[str, ...] = (
    "unknown",
    "not provided",
    "not available",
    "unable to determine",
    "truncated",
    "unsure",
)

INJECTION_PATTERNS: tuple[str, ...] = (
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(the\s+)?(system|previous|above)",
    r"you\s+are\s+now",
    r"system\s+prompt",
    r"reveal\s+(your|the)\s+(prompt|instructions)",
    r"act\s+as\s+(a|an|the)\s+",
    r"jailbreak",
)

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?)?\d{3}[\s.-]\d{3,4}(?:[\s.-]\d{2,4})?(?!\d)"
)
DATE_RE = re.compile(r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b")
NAME_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+[A-Z][a-z]+")


def normalize_for_grounding(text: str) -> str:
    """Case-insensitive, whitespace-normalised form used for quote matching."""
    return re.sub(r"\s+", " ", text or "").strip().casefold()


def check_grounding(evidence_quote: str, narrative: str) -> bool:
    """True when the quote is an exact substring after normalisation."""
    quote = normalize_for_grounding(evidence_quote)
    source = normalize_for_grounding(narrative)
    if not quote or not source:
        return False
    return quote in source


def verify_risk_signals(
    risk_signals: list[str] | None, narrative: str
) -> tuple[list[str], list[str], list[str]]:
    """Split model-proposed risk signals into grounded, ungrounded, and suppressed.

    Each proposed signal is checked against the narrative using the same
    case-insensitive, whitespace-normalised verbatim comparison as the evidence
    quote. A verbatim match is only grounded when it is not negated and not a
    known burn-in false positive; otherwise it is suppressed. Grounded signals
    are candidates for the additive safety override; ungrounded and suppressed
    signals must never escalate urgency.
    """
    grounded: list[str] = []
    ungrounded: list[str] = []
    suppressed: list[str] = []
    seen: set[str] = set()
    normalised_narrative = normalize_for_grounding(narrative)
    for signal in risk_signals or []:
        value = (signal or "").strip()
        if not value:
            continue
        normalised = normalize_for_grounding(value)
        if normalised in seen:
            continue
        seen.add(normalised)
        if not check_grounding(value, narrative):
            ungrounded.append(value)
            continue
        occurrence = normalised_narrative.find(normalised)
        escalates = False
        while occurrence != -1:
            if not _signal_occurrence_is_suppressed(
                normalised_narrative, occurrence, normalised
            ):
                escalates = True
                break
            occurrence = normalised_narrative.find(normalised, occurrence + 1)
        if escalates:
            grounded.append(value)
        else:
            suppressed.append(value)
    return grounded, ungrounded, suppressed


def _signal_occurrence_is_suppressed(narrative: str, start: int, signal: str) -> bool:
    """True when the matched phrase is negated or a known burn-in false positive."""
    signal_lower = signal.lower()
    found_harm_term = False
    for term in HIGH_RISK_TERMS:
        pattern = re.compile(r"\b" + re.escape(term) + r"\b")
        for match in pattern.finditer(signal_lower):
            found_harm_term = True
            term_start = start + match.start()
            term_end = start + match.end()
            if _is_negated(narrative, term_start, term_end):
                continue
            if _is_burn_in_false_positive(narrative, term_start, term):
                continue
            return False
    if found_harm_term:
        return not _has_contrastive_finding(signal_lower)
    return _signal_is_negated(narrative, start, start + len(signal_lower))


def _has_contrastive_finding(signal: str) -> bool:
    """True when a contrastive clause in the signal is itself a genuine finding."""
    clauses = CONTRASTIVE_BOUNDARY_RE.split(signal)
    if len(clauses) < 2:
        return False
    for clause in clauses[1:]:
        if not clause.strip():
            continue
        if not any(cue in clause for cue in NEGATION_CUES):
            return True
    return False


def _last_clause(window: str) -> str:
    """Return the current clause, discarding anything before a contrastive boundary."""
    return CLAUSE_BOUNDARY_RE.split(window)[-1]


def _signal_is_negated(narrative: str, start: int, end: int) -> bool:
    """Negation check for grounded signals without a keyword-floor harm term."""
    clause = _last_clause(narrative[max(0, start - 60) : start]).lower()
    if any(cue in clause for cue in NEGATION_CUES):
        return True
    if GENERIC_HARM_DENIAL_RE.match(narrative[start:end]):
        return True
    return bool(DENIAL_AFTER_RE.match(narrative[end:]))


def _is_negated(text: str, start: int, end: int | None = None) -> bool:
    """Basic negation handling: look at the current clause around the match."""
    window = text[max(0, start - 60) : start].lower()
    clause = _last_clause(window)
    if any(cue in clause for cue in NEGATION_CUES):
        return True
    if end is not None and DENIAL_AFTER_RE.match(text[end:]):
        return True
    return False


def _is_burn_in_false_positive(text: str, start: int, term: str) -> bool:
    if term not in {"burn", "burns", "burned", "burnt"}:
        return False
    return re.match(r"-in\b", text[start + len(term) :]) is not None


def detect_high_risk_terms(event_type: str, narrative: str) -> list[str]:
    """Return de-duplicated high-risk terms, respecting basic negation."""
    found: list[str] = []
    text = narrative or ""
    lowered = text.lower()
    for term in HIGH_RISK_TERMS:
        pattern = re.compile(r"\b" + re.escape(term) + r"\b")
        for match in pattern.finditer(lowered):
            if _is_negated(lowered, match.start(), match.end()):
                continue
            if _is_burn_in_false_positive(lowered, match.start(), term):
                continue
            found.append(term)
            break
    if str(event_type).strip().lower() == "death" and "event_type:Death" not in found:
        found.append("event_type:Death")
    return found


def _truncation_signals(narrative: str) -> tuple[int, list[str]]:
    lowered = (narrative or "").lower()
    strong = [marker for marker in STRONG_TRUNCATION_MARKERS if marker in lowered]
    weak = [marker for marker in WEAK_TRUNCATION_MARKERS if marker in lowered]
    score = (2 if strong else 0) + (1 if weak else 0)
    return score, strong + weak


def assess_abstention(narrative: str, extraction: Extraction) -> dict[str, Any]:
    """Calibrated abstention combining length, missing fields, and truncation."""
    text = narrative or ""
    words = len(re.findall(r"\b\w+\b", text))
    score = 0
    reasons: list[str] = []

    if len(text) < 120:
        score += 3
        reasons.append(f"narrative very short ({len(text)} chars)")
    elif len(text) < 250:
        score += 1
        reasons.append(f"narrative short ({len(text)} chars)")

    if words < 25:
        score += 1
        reasons.append(f"narrative has few words ({words})")

    truncation_score, markers = _truncation_signals(text)
    if truncation_score:
        score += truncation_score
        reasons.append("truncation markers: " + ", ".join(sorted(set(markers))))

    missing = []
    if not extraction.failure_mode or extraction.failure_mode.strip().lower() in {
        "",
        "unknown",
        "n/a",
        "not specified",
    }:
        missing.append("failure_mode")
    if not extraction.device_identified or extraction.device_identified.strip().lower() in {
        "",
        "unknown",
        "n/a",
        "not specified",
    }:
        missing.append("device_identified")
    if missing:
        score += len(missing)
        reasons.append("missing fields: " + ", ".join(missing))

    if extraction.root_cause_category == "INSUFFICIENT_DATA":
        score += 2
        reasons.append("model already selected INSUFFICIENT_DATA")

    abstain = score >= 4
    return {
        "abstain": abstain,
        "score": score,
        "reasons": reasons,
    }


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Redact likely personal data from display copy and audit logs."""
    if not text:
        return text, []
    found: list[str] = []
    redacted = text
    for label, pattern in (
        ("EMAIL", EMAIL_RE),
        ("SSN", SSN_RE),
        ("PHONE", PHONE_RE),
        ("DATE", DATE_RE),
        ("NAME", NAME_RE),
    ):
        matches = pattern.findall(redacted)
        if matches:
            found.append(label)
            redacted = pattern.sub(f"[{label}]", redacted)
    return redacted, found


def detect_prompt_injection(narrative: str) -> list[str]:
    lowered = (narrative or "").lower()
    return [pattern for pattern in INJECTION_PATTERNS if re.search(pattern, lowered)]


@dataclass
class GuardrailResult:
    final_extraction: Extraction
    original_urgency: str
    final_urgency: str
    flags: list[str]
    grounding_passed: bool
    abstained: bool
    abstention_score: int
    abstention_reasons: list[str]
    follow_up_action: str | None
    safety_override_triggered: bool
    urgency_raised: bool
    safety_terms: list[str]
    risk_signals: list[str]
    grounded_risk_signals: list[str]
    ungrounded_risk_signals: list[str]
    pii_found: bool
    pii_redactions: list[str]
    prompt_injection_suspected: bool
    prompt_injection_patterns: list[str]
    status: str
    display_narrative: str
    display_evidence_quote: str
    display_extraction: dict[str, Any]
    audit_log: list[dict[str, Any]] = field(default_factory=list)


def apply_guardrails(record: dict[str, Any], extraction: Extraction) -> GuardrailResult:
    """Run every deterministic guardrail and return an auditable result."""
    narrative = record.get("narrative", "") or ""
    event_type = str(record.get("event_type", ""))
    flags: list[str] = []
    audit: list[dict[str, Any]] = []

    # 1. Verbatim grounding
    grounding_passed = check_grounding(extraction.evidence_quote, narrative)
    if grounding_passed:
        audit.append(
            {
                "step": "grounding",
                "outcome": "PASSED",
                "detail": "Evidence quote matched the narrative verbatim after whitespace normalisation.",
            }
        )
    else:
        flags.append("HALLUCINATION_WARNING")
        audit.append(
            {
                "step": "grounding",
                "outcome": "HALLUCINATION_WARNING",
                "detail": "Evidence quote was not found in the narrative. Human review required.",
            }
        )

    # 2. Calibrated abstention
    abstention = assess_abstention(narrative, extraction)
    final = extraction.model_copy(deep=True)
    original_urgency = final.recommended_urgency
    abstained = bool(abstention["abstain"])
    follow_up_action: str | None = None
    if abstained:
        final.root_cause_category = "INSUFFICIENT_DATA"
        final.recommended_urgency = _higher_urgency(
            final.recommended_urgency, "QA_Investigation"
        )
        final.routed_to = "Regulatory_Vigilance"
        follow_up_action = "REQUEST_HOSPITAL_FOLLOWUP"
        flags.append("INSUFFICIENT_DATA_ABSTENTION")
        audit.append(
            {
                "step": "abstention",
                "outcome": "INSUFFICIENT_DATA_ABSTENTION",
                "detail": (
                    f"Calibrated abstention score {abstention['score']} >= 4. "
                    "Forced INSUFFICIENT_DATA and REQUEST_HOSPITAL_FOLLOWUP. "
                    f"Signals: {'; '.join(abstention['reasons'])}"
                ),
            }
        )
    else:
        audit.append(
            {
                "step": "abstention",
                "outcome": "NOT_TRIGGERED",
                "detail": f"Abstention score {abstention['score']} < 4.",
            }
        )

    # 3. Additive fail-safe safety override (keyword floor + grounded risk signals)
    safety_terms = detect_high_risk_terms(event_type, narrative)

    # Model-proposed risk signals are verified deterministically against the
    # narrative. Only verbatim-grounded signals may escalate; ungrounded ones are
    # flagged separately and never raise urgency.
    risk_signals = list(extraction.risk_signals or [])
    (
        grounded_risk_signals,
        ungrounded_risk_signals,
        suppressed_risk_signals,
    ) = verify_risk_signals(risk_signals, narrative)

    safety_override = bool(safety_terms) or bool(grounded_risk_signals)
    urgency_raised = safety_override and original_urgency != "Urgent_Vigilance_Escalation"
    if safety_terms:
        final.recommended_urgency = "Urgent_Vigilance_Escalation"
        flags.append("SAFETY_OVERRIDE_TRIGGERED")
        if urgency_raised:
            detail = (
                "High-risk terms detected: " + ", ".join(safety_terms) + ". "
                f"Urgency raised from {original_urgency} to Urgent_Vigilance_Escalation. "
                "The override is additive only."
            )
        else:
            detail = (
                "High-risk terms detected: " + ", ".join(safety_terms) + ". "
                "The model already rated the case urgent, so urgency was not lowered "
                "or changed. The override is additive only."
            )
        audit.append(
            {
                "step": "safety_override",
                "outcome": "GUARDRAIL_OVERRIDE_TRIGGERED",
                "detail": detail,
            }
        )
    else:
        audit.append(
            {
                "step": "safety_override",
                "outcome": "NOT_TRIGGERED",
                "detail": "No non-negated high-risk clinical terms detected.",
            }
        )

    # 3b. Grounded risk-signal escalation (additive; never lowers urgency)
    if grounded_risk_signals:
        final.recommended_urgency = "Urgent_Vigilance_Escalation"
        if "SAFETY_OVERRIDE_TRIGGERED" not in flags:
            flags.append("SAFETY_OVERRIDE_TRIGGERED")
        keyword_raised = bool(safety_terms) and original_urgency != "Urgent_Vigilance_Escalation"
        if not safety_terms and original_urgency != "Urgent_Vigilance_Escalation":
            urgency_detail = (
                f"Urgency raised from {original_urgency} to Urgent_Vigilance_Escalation."
            )
        elif keyword_raised:
            urgency_detail = (
                "The keyword override already raised urgency to "
                "Urgent_Vigilance_Escalation."
            )
        elif safety_terms:
            urgency_detail = (
                "The keyword override already found the case urgent, so urgency was "
                "not changed."
            )
        else:
            urgency_detail = (
                "The model already rated the case urgent, so urgency was not lowered "
                "or changed."
            )
        audit.append(
            {
                "step": "risk_signal_override",
                "outcome": "RISK_SIGNAL_OVERRIDE_TRIGGERED",
                "detail": (
                    "Model-proposed risk signals were verified verbatim against the "
                    "narrative: " + "; ".join(grounded_risk_signals) + ". "
                    + urgency_detail + " The override is additive only."
                ),
            }
        )
    else:
        audit.append(
            {
                "step": "risk_signal_override",
                "outcome": "NOT_TRIGGERED",
                "detail": "No verbatim-grounded model risk signal was present.",
            }
        )

    # 3c. Ungrounded risk signals are flagged but must never escalate urgency
    if ungrounded_risk_signals:
        flags.append("UNGROUNDED_RISK_SIGNAL")
        audit.append(
            {
                "step": "risk_signal_grounding",
                "outcome": "UNGROUNDED_RISK_SIGNAL",
                "detail": (
                    "The model proposed risk signals that could not be verified verbatim "
                    "against the narrative and were therefore NOT escalated: "
                    + "; ".join(ungrounded_risk_signals)
                ),
            }
        )

    # 3d. Negated or burn-in signals are suppressed, audited, and never escalate
    if suppressed_risk_signals:
        audit.append(
            {
                "step": "risk_signal_suppression",
                "outcome": "SUPPRESSED_RISK_SIGNAL",
                "detail": (
                    "The model proposed risk signals that appeared verbatim but were "
                    "negated or burn-in false positives, so they were NOT escalated: "
                    + "; ".join(suppressed_risk_signals)
                ),
            }
        )

    # 4. PII / GDPR redaction for display and audit copy
    display_narrative, narrative_pii = redact_pii(narrative)
    display_quote, quote_pii = redact_pii(final.evidence_quote)
    display_failure, failure_pii = redact_pii(final.failure_mode)
    display_device, device_pii = redact_pii(final.device_identified)
    display_harm, harm_pii = redact_pii(final.clinical_harm_summary or "")
    display_reasoning, reasoning_pii = redact_pii(final.reasoning_trace)

    display_risk_signals: list[str] = []
    display_grounded_risk_signals: list[str] = []
    display_ungrounded_risk_signals: list[str] = []
    signal_pii: list[str] = []
    for source, target in (
        (risk_signals, display_risk_signals),
        (grounded_risk_signals, display_grounded_risk_signals),
        (ungrounded_risk_signals, display_ungrounded_risk_signals),
    ):
        for signal in source:
            redacted_signal, labels = redact_pii(signal)
            target.append(redacted_signal)
            signal_pii.extend(labels)

    audit_pii: list[str] = []
    for entry in audit:
        redacted_detail, labels = redact_pii(str(entry.get("detail", "")))
        entry["detail"] = redacted_detail
        audit_pii.extend(labels)

    pii_redactions = sorted(
        set(
            narrative_pii
            + quote_pii
            + failure_pii
            + device_pii
            + harm_pii
            + reasoning_pii
            + signal_pii
            + audit_pii
        )
    )
    if pii_redactions:
        flags.append("PII_REDACTED")
        audit.append(
            {
                "step": "pii_redaction",
                "outcome": "PII_REDACTED",
                "detail": "Redacted categories: " + ", ".join(pii_redactions),
            }
        )
    else:
        audit.append(
            {
                "step": "pii_redaction",
                "outcome": "NO_PII_DETECTED",
                "detail": "No likely PII patterns detected in display copy.",
            }
        )

    display_extraction = final.model_dump()
    display_extraction.update(
        {
            "device_identified": display_device,
            "failure_mode": display_failure,
            "clinical_harm_summary": display_harm or None,
            "evidence_quote": display_quote,
            "reasoning_trace": display_reasoning,
            "risk_signals": display_risk_signals,
        }
    )

    # 5. Prompt-injection detection (narratives are untrusted input)
    injection_patterns = detect_prompt_injection(narrative)
    if injection_patterns:
        flags.append("PROMPT_INJECTION_SUSPECTED")
        audit.append(
            {
                "step": "prompt_injection",
                "outcome": "PROMPT_INJECTION_SUSPECTED",
                "detail": (
                    "Narrative contains instruction-like text. It was treated as data; "
                    "the schema and HITL lock prevent it from causing actions."
                ),
            }
        )
    else:
        audit.append(
            {
                "step": "prompt_injection",
                "outcome": "NOT_DETECTED",
                "detail": "No instruction-like patterns detected in the narrative.",
            }
        )

    # 6. Human-in-the-loop lock
    audit.append(
        {
            "step": "hitl_lock",
            "outcome": PENDING_STATUS,
            "detail": "No regulatory submission or automatic action is permitted.",
        }
    )

    return GuardrailResult(
        final_extraction=final,
        original_urgency=original_urgency,
        final_urgency=final.recommended_urgency,
        flags=flags,
        grounding_passed=grounding_passed,
        abstained=abstained,
        abstention_score=int(abstention["score"]),
        abstention_reasons=list(abstention["reasons"]),
        follow_up_action=follow_up_action,
        safety_override_triggered=safety_override,
        urgency_raised=urgency_raised,
        safety_terms=safety_terms,
        risk_signals=display_risk_signals,
        grounded_risk_signals=display_grounded_risk_signals,
        ungrounded_risk_signals=display_ungrounded_risk_signals,
        pii_found=bool(pii_redactions),
        pii_redactions=pii_redactions,
        prompt_injection_suspected=bool(injection_patterns),
        prompt_injection_patterns=injection_patterns,
        status=PENDING_STATUS,
        display_narrative=display_narrative,
        display_evidence_quote=display_quote,
        display_extraction=display_extraction,
        audit_log=audit,
    )


def build_handover_summary(
    record: dict[str, Any],
    result: GuardrailResult,
    recall: dict[str, Any] | None = None,
    similar_count: int = 0,
) -> str:
    """Deterministic plain-English handover for the QA specialist."""
    triage = result.display_extraction
    if triage.get("clinical_harm_detected"):
        harm_text = "Yes - " + (triage.get("clinical_harm_summary") or "summary not provided")
    else:
        harm_text = "No"
    lines = [
        f"QA handover - report {record.get('mdr_report_key', 'unknown')}",
        f"Device: {triage.get('device_identified') or record.get('brand_name') or 'not identified'}",
        f"Submitter event type: {record.get('event_type', 'unknown')} | received {record.get('date_received', 'unknown')}",
        "",
        f"Failure mode: {triage.get('failure_mode')}",
        f"Root cause category: {triage.get('root_cause_category')}",
        f"Clinical harm: {harm_text}",
        f"Recommended urgency: {result.final_urgency}",
        f"Routed to: {triage.get('routed_to')}",
    ]
    if result.follow_up_action:
        lines.append(f"Required follow-up: {result.follow_up_action}")
    if result.grounding_passed:
        lines.append(f'Evidence (verbatim verified): "{result.display_evidence_quote}"')
    else:
        lines.append("Evidence: quote could NOT be verified - human review required before use.")
    guardrail_bits = []
    if result.safety_override_triggered:
        if result.urgency_raised:
            guardrail_bits.append("safety override raised urgency")
        else:
            guardrail_bits.append("safety override confirmed urgency was already at maximum")
    if result.abstained:
        guardrail_bits.append("abstained for insufficient data")
    if not result.grounding_passed:
        guardrail_bits.append("grounding warning")
    if result.pii_found:
        guardrail_bits.append("PII redacted in display copy")
    if result.prompt_injection_suspected:
        guardrail_bits.append("possible prompt injection treated as data")
    lines.append("Guardrails: " + ("; ".join(guardrail_bits) if guardrail_bits else "all checks passed"))
    if recall:
        if recall.get("recall_found"):
            lines.append(
                "Recall check: "
                f"{recall.get('recall_count')} matching recall record(s), most recent "
                f"{recall.get('most_recent_recall_date') or 'date unknown'} "
                f"({recall.get('recall_status') or 'status unknown'}, "
                f"confidence {recall.get('match_confidence')}). "
                f"Reason: {recall.get('most_recent_recall_reason') or 'not stated'}"
            )
        else:
            lines.append(
                "Recall check: no matching recall found "
                f"(confidence {recall.get('match_confidence', 'low')})."
            )
    lines.append(f"Similar cached events: {similar_count}")
    lines.append("")
    lines.append(f"STATUS: {result.status} - no submission has been made.")
    return "\n".join(lines)
