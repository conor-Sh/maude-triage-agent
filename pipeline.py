"""Shared triage pipeline used by the app, the evaluator, and the demo builder.

Keeping this orchestration in one module means the precomputed demo results and
the evaluation runs follow exactly the same extraction, guardrail, recall, and
clustering path.
"""

from __future__ import annotations

from typing import Any

from agent import Extraction, ExtractionResult, GeminiAdapter, extract_findings
from clustering import find_similar_events
from guardrails import (
    HUMAN_REVIEW_STATUS,
    GuardrailResult,
    apply_guardrails,
    build_handover_summary,
    check_grounding,
)
from tools import RecallLookupError, check_active_recalls

GROUNDING_CORRECTION = (
    "Your previous evidence_quote was not found verbatim in the narrative. "
    "Copy one exact contiguous substring character-for-character. Do not paraphrase."
)


def run_pipeline(
    record: dict[str, Any],
    all_events: list[dict[str, Any]],
    adapter: GeminiAdapter | None = None,
    *,
    allow_grounding_retry: bool = True,
) -> dict[str, Any]:
    """Run extraction, guardrails, recall lookup, and clustering for one report."""
    client = adapter or GeminiAdapter()
    extraction_result = extract_findings(record, client)
    grounding_retry_used = False
    grounding_retry_succeeded = False

    if allow_grounding_retry and not check_grounding(
        extraction_result.extraction.evidence_quote,
        record.get("narrative", ""),
    ):
        grounding_retry_used = True
        retry = extract_findings(record, client, correction=GROUNDING_CORRECTION)
        grounding_retry_succeeded = check_grounding(
            retry.extraction.evidence_quote,
            record.get("narrative", ""),
        )
        extraction_result = retry

    guardrail = apply_guardrails(record, extraction_result.extraction)

    recall: dict[str, Any] | None = None
    recall_error: str | None = None
    try:
        recall = check_active_recalls(
            record.get("product_code", ""),
            record.get("brand_name", ""),
            record.get("udi_di"),
        )
    except RecallLookupError as exc:
        recall_error = str(exc)

    similar = find_similar_events(record, all_events)
    handover = build_handover_summary(record, guardrail, recall, len(similar))

    return {
        "report_key": record.get("mdr_report_key"),
        "extraction_result": extraction_result,
        "grounding_retry_used": grounding_retry_used,
        "grounding_retry_succeeded": grounding_retry_succeeded,
        "guardrails": guardrail,
        "recall": recall,
        "recall_error": recall_error,
        "similar": similar,
        "handover": handover,
    }


def extraction_result_to_dict(result: ExtractionResult) -> dict[str, Any]:
    return {
        "extraction": result.extraction.model_dump(),
        "latency_ms": result.latency_ms,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "model": result.model,
        "provider": result.provider,
        "raw_text": result.raw_text,
    }


def extraction_result_from_dict(data: dict[str, Any]) -> ExtractionResult:
    return ExtractionResult(
        extraction=Extraction.model_validate(data["extraction"]),
        latency_ms=float(data.get("latency_ms") or 0.0),
        input_tokens=data.get("input_tokens"),
        output_tokens=data.get("output_tokens"),
        model=data.get("model") or "",
        provider=data.get("provider") or "",
        raw_text=data.get("raw_text") or "",
    )


def guardrail_result_to_dict(result: GuardrailResult) -> dict[str, Any]:
    return {
        "final_extraction": result.final_extraction.model_dump(),
        "original_urgency": result.original_urgency,
        "final_urgency": result.final_urgency,
        "flags": list(result.flags),
        "grounding_passed": result.grounding_passed,
        "abstained": result.abstained,
        "abstention_score": result.abstention_score,
        "abstention_reasons": list(result.abstention_reasons),
        "follow_up_action": result.follow_up_action,
        "safety_override_triggered": result.safety_override_triggered,
        "urgency_raised": result.urgency_raised,
        "safety_terms": list(result.safety_terms),
        "risk_signals": list(result.risk_signals),
        "grounded_risk_signals": list(result.grounded_risk_signals),
        "ungrounded_risk_signals": list(result.ungrounded_risk_signals),
        "pii_found": result.pii_found,
        "pii_redactions": list(result.pii_redactions),
        "prompt_injection_suspected": result.prompt_injection_suspected,
        "prompt_injection_patterns": list(result.prompt_injection_patterns),
        "status": result.status,
        "display_narrative": result.display_narrative,
        "display_evidence_quote": result.display_evidence_quote,
        "display_extraction": dict(result.display_extraction),
        "audit_log": [dict(entry) for entry in result.audit_log],
    }


def guardrail_result_from_dict(data: dict[str, Any]) -> GuardrailResult:
    return GuardrailResult(
        final_extraction=Extraction.model_validate(data["final_extraction"]),
        original_urgency=data["original_urgency"],
        final_urgency=data["final_urgency"],
        flags=list(data.get("flags") or []),
        grounding_passed=bool(data.get("grounding_passed")),
        abstained=bool(data.get("abstained")),
        abstention_score=int(data.get("abstention_score") or 0),
        abstention_reasons=list(data.get("abstention_reasons") or []),
        follow_up_action=data.get("follow_up_action"),
        safety_override_triggered=bool(data.get("safety_override_triggered")),
        urgency_raised=bool(data.get("urgency_raised")),
        safety_terms=list(data.get("safety_terms") or []),
        risk_signals=list(data.get("risk_signals") or []),
        grounded_risk_signals=list(data.get("grounded_risk_signals") or []),
        ungrounded_risk_signals=list(data.get("ungrounded_risk_signals") or []),
        pii_found=bool(data.get("pii_found")),
        pii_redactions=list(data.get("pii_redactions") or []),
        prompt_injection_suspected=bool(data.get("prompt_injection_suspected")),
        prompt_injection_patterns=list(data.get("prompt_injection_patterns") or []),
        status=data.get("status") or HUMAN_REVIEW_STATUS,
        display_narrative=data.get("display_narrative") or "",
        display_evidence_quote=data.get("display_evidence_quote") or "",
        display_extraction=dict(data.get("display_extraction") or {}),
        audit_log=[dict(entry) for entry in (data.get("audit_log") or [])],
    )


def payload_to_dict(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "report_key": payload.get("report_key"),
        "extraction_result": extraction_result_to_dict(payload["extraction_result"]),
        "grounding_retry_used": bool(payload.get("grounding_retry_used")),
        "grounding_retry_succeeded": bool(payload.get("grounding_retry_succeeded")),
        "guardrails": guardrail_result_to_dict(payload["guardrails"]),
        "recall": payload.get("recall"),
        "recall_error": payload.get("recall_error"),
        "similar": list(payload.get("similar") or []),
        "handover": payload.get("handover") or "",
    }


def payload_from_dict(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "report_key": data.get("report_key"),
        "extraction_result": extraction_result_from_dict(data["extraction_result"]),
        "grounding_retry_used": bool(data.get("grounding_retry_used")),
        "grounding_retry_succeeded": bool(data.get("grounding_retry_succeeded")),
        "guardrails": guardrail_result_from_dict(data["guardrails"]),
        "recall": data.get("recall"),
        "recall_error": data.get("recall_error"),
        "similar": list(data.get("similar") or []),
        "handover": data.get("handover") or "",
    }
