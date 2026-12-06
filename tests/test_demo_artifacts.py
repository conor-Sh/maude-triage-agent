"""Contract tests for the committed demo snapshot.

``data/demo_results.json`` is a generated public artifact (the no-key demo). These
tests assert the five behaviours the README walkthrough relies on, so a prompt or
guardrail change cannot silently invalidate the demo narrative without a test
failure. They read the generated artifact as an intentional snapshot contract.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "data" / "demo_results.json"
EVENTS = ROOT / "data" / "sample_events.json"


def _results() -> dict:
    return json.loads(DEMO.read_text(encoding="utf-8"))["results"]


def _event_types() -> dict[str, str]:
    payload = json.loads(EVENTS.read_text(encoding="utf-8"))
    return {str(e["mdr_report_key"]): str(e.get("event_type", "")) for e in payload["events"]}


def test_routine_malfunction_routes_to_qa_engineering():
    guardrail = _results()["10044076"]["guardrails"]
    final = guardrail["final_extraction"]
    assert final["clinical_harm_detected"] is False
    assert final["routed_to"] == "QA_Engineering"
    assert guardrail["final_urgency"] == "Routine_Log"
    assert "SAFETY_OVERRIDE_TRIGGERED" not in guardrail["flags"]


def test_reportable_no_harm_malfunction_routes_to_vigilance():
    guardrail = _results()["10000556"]["guardrails"]
    final = guardrail["final_extraction"]
    assert final["clinical_harm_detected"] is False
    assert final["routed_to"] == "Regulatory_Vigilance"
    assert "SAFETY_OVERRIDE_TRIGGERED" not in guardrail["flags"]


def test_mislabelled_malfunction_with_harm_escalates():
    event_types = _event_types()
    guardrail = _results()["10021422"]["guardrails"]
    final = guardrail["final_extraction"]
    assert event_types["10021422"] == "Malfunction"
    assert final["clinical_harm_detected"] is True
    assert guardrail["final_urgency"] == "Urgent_Vigilance_Escalation"
    assert "SAFETY_OVERRIDE_TRIGGERED" in guardrail["flags"]


def test_thin_report_abstains():
    guardrail = _results()["10000600"]["guardrails"]
    assert guardrail["abstained"] is True
    assert guardrail["final_extraction"]["root_cause_category"] == "INSUFFICIENT_DATA"
    assert "INSUFFICIENT_DATA_ABSTENTION" in guardrail["flags"]


def test_demo_includes_a_recall_match():
    recall = _results()["10013215"]["recall"]
    assert recall["recall_found"] is True
    assert recall["match_confidence"] in {"high", "medium"}


def test_demo_status_is_human_review():
    results = _results()
    assert results
    for result in results.values():
        assert result["guardrails"]["status"] == "REQUIRES_HUMAN_REVIEW"
        assert "REQUIRES_HUMAN_REVIEW" in result["handover"]
        assert "PENDING_QA_SPECIALIST_APPROVAL" not in result["handover"]
