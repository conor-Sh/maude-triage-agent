"""Deterministic tests for source-vs-model correction detection.

These lock the demo's key claim: the model can correct a submitter's event_type
label, and the detector finds those cases from the committed snapshot rather
than a hand-typed per-report list.
"""

from __future__ import annotations

import json
from pathlib import Path

from corrections import detect_correction

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "data" / "demo_results.json"
EVENTS = ROOT / "data" / "sample_events.json"


def _fixtures() -> tuple[dict[str, dict], dict[str, str]]:
    results = json.loads(DEMO.read_text(encoding="utf-8"))["results"]
    events = json.loads(EVENTS.read_text(encoding="utf-8"))["events"]
    event_types = {str(event["mdr_report_key"]): str(event.get("event_type", "")) for event in events}
    return results, event_types


def _correction(report_key: str):
    results, event_types = _fixtures()
    result = results[report_key]
    guardrail = result["guardrails"]
    return detect_correction(
        event_types[report_key],
        result["extraction_result"]["extraction"],
        guardrail["original_urgency"],
    )


def test_teligen_harm_correction_is_detected():
    correction = _correction("10021422")
    assert correction.is_correction
    assert correction.source_event_type == "Malfunction"
    assert correction.reasons == ("clinical_harm", "routing")
    assert correction.summary().startswith("Filed as Malfunction")


def test_cadd_handling_error_correction_is_detected():
    correction = _correction("10007263")
    assert correction.is_correction
    assert correction.reasons == ("clinical_harm", "routing", "root_cause")


def test_urgency_alone_is_not_a_model_correction():
    correction = _correction("10000114")
    assert correction.source_event_type == "Malfunction"
    assert not correction.is_correction
    assert correction.reasons == ()
    assert correction.summary() == ""


def test_safety_only_urgency_escalation_is_not_a_model_correction():
    correction = _correction("10001384")
    assert correction.source_event_type == "Malfunction"
    assert not correction.is_correction
    assert correction.reasons == ()


def test_agreeing_malfunction_is_not_flagged():
    correction = _correction("10000077")
    assert correction.source_event_type == "Malfunction"
    assert not correction.is_correction
    assert correction.reasons == ()
    assert correction.summary() == ""


def test_agreeing_injury_is_not_flagged():
    correction = _correction("10001395")
    assert correction.source_event_type == "Injury"
    assert not correction.is_correction


def test_root_cause_label_uses_the_actual_category():
    correction = detect_correction(
        "Malfunction",
        {
            "clinical_harm_detected": False,
            "root_cause_category": "Clinical_Biological_Reaction",
            "routed_to": "QA_Engineering",
        },
        "Routine_Log",
    )
    assert correction.reasons == ("root_cause",)
    summary = correction.summary()
    assert "reassigned the root cause to Clinical Biological Reaction" in summary
    assert "User Setup Error" not in summary


def test_detector_is_deterministic():
    assert _correction("10021422") == _correction("10021422")
