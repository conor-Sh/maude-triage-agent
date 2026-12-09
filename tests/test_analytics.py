"""Unit tests for deterministic analytics aggregation."""

from __future__ import annotations

from types import SimpleNamespace

from analytics import guardrail_status, humanize, payload_to_row, summarise_rows


def row(**overrides):
    data = {
        "report_key": "R1",
        "root_cause_category": "Hardware_Software_Defect",
        "failure_mode": "Occlusion alarm",
        "routed_to": "QA_Engineering",
        "recommended_urgency": "QA_Investigation",
        "clinical_harm_detected": False,
        "guardrail_status": "passed",
        "flags": [],
    }
    data.update(overrides)
    return data


class TestGuardrailStatus:
    def test_passed_when_no_flags(self):
        assert guardrail_status([]) == "passed"

    def test_safety_override(self):
        assert guardrail_status(["SAFETY_OVERRIDE_TRIGGERED"]) == "safety_override"

    def test_abstention(self):
        assert guardrail_status(["INSUFFICIENT_DATA_ABSTENTION"]) == "abstention"

    def test_hallucination_takes_precedence(self):
        assert (
            guardrail_status(
                ["SAFETY_OVERRIDE_TRIGGERED", "HALLUCINATION_WARNING", "INSUFFICIENT_DATA_ABSTENTION"]
            )
            == "hallucination_warning"
        )


class TestHumanize:
    def test_readable_words_for_codes(self):
        assert humanize("Urgent_Vigilance_Escalation") == "Urgent vigilance escalation"
        assert humanize("QA_Investigation") == "QA investigation"
        assert humanize("Routine_Log") == "Routine log"
        assert humanize("QA_Engineering") == "QA engineering"
        assert humanize("Regulatory_Vigilance") == "Regulatory vigilance"
        assert humanize("Clinical_Safety") == "Clinical safety"
        assert humanize("INSUFFICIENT_DATA") == "Insufficient data"
        assert humanize("Hardware_Software_Defect") == "Hardware/software defect"
        assert humanize("Consumable_Batch_Issue") == "Consumable/batch issue"
        assert humanize("User_Setup_Error") == "User/setup error"
        assert humanize("Clinical_Biological_Reaction") == "Clinical/biological reaction"

    def test_readable_words_for_statuses(self):
        assert humanize("safety_override") == "Safety override"
        assert humanize("abstention") == "Insufficient data"
        assert humanize("hallucination_warning") == "Ungrounded quote"
        assert humanize("passed") == "Passed"

    def test_blank_value(self):
        assert humanize(None) == ""
        assert humanize("") == ""


class TestPayloadToRow:
    def test_uses_redacted_display_fields_not_raw_extraction(self):
        guardrail = SimpleNamespace(
            display_extraction={
                "root_cause_category": "Hardware_Software_Defect",
                "failure_mode": "Occlusion [PHONE]",
                "routed_to": "QA_Engineering",
                "clinical_harm_detected": True,
            },
            final_extraction=SimpleNamespace(
                root_cause_category="Hardware_Software_Defect",
                failure_mode="Occlusion 555-123-4567",
                routed_to="QA_Engineering",
                clinical_harm_detected=True,
            ),
            final_urgency="Urgent_Vigilance_Escalation",
            flags=["PII_REDACTED"],
        )
        row = payload_to_row({"report_key": "R1", "guardrails": guardrail})
        assert "555-123-4567" not in row["failure_mode"]
        assert row["clinical_harm_detected"] is True
        assert row["recommended_urgency"] == "Urgent_Vigilance_Escalation"


class TestSummary:
    def test_counts_and_harm_rate(self):
        rows = [
            row(report_key="R1", clinical_harm_detected=False),
            row(
                report_key="R2",
                root_cause_category="Consumable_Batch_Issue",
                failure_mode="Leaking reservoir",
                routed_to="Regulatory_Vigilance",
                recommended_urgency="Urgent_Vigilance_Escalation",
                clinical_harm_detected=True,
                guardrail_status="safety_override",
                flags=["SAFETY_OVERRIDE_TRIGGERED"],
            ),
            row(
                report_key="R3",
                root_cause_category="INSUFFICIENT_DATA",
                failure_mode="unknown",
                routed_to="Regulatory_Vigilance",
                recommended_urgency="QA_Investigation",
                clinical_harm_detected=True,
                guardrail_status="abstention",
                flags=["INSUFFICIENT_DATA_ABSTENTION"],
            ),
        ]
        summary = summarise_rows(rows)
        assert summary["total_reports"] == 3
        assert summary["failure_mode_counts"]["Occlusion alarm"] == 1
        assert summary["root_cause_counts"]["Hardware_Software_Defect"] == 1
        assert summary["owner_counts"]["QA_Engineering"] == 1
        assert summary["owner_counts"]["Regulatory_Vigilance"] == 2
        assert summary["urgency_counts"]["QA_Investigation"] == 2
        assert summary["guardrail_status_counts"]["passed"] == 1
        assert summary["guardrail_status_counts"]["safety_override"] == 1
        assert summary["guardrail_status_counts"]["abstention"] == 1
        assert summary["guardrail_status_counts"]["hallucination_warning"] == 0
        assert summary["clinical_harm_count"] == 2
        assert summary["clinical_harm_rate"] == round(2 / 3, 4)
        assert summary["urgency_owner_crosstab"]["Regulatory_Vigilance"]["QA_Investigation"] == 1
        assert (
            summary["urgency_owner_crosstab"]["Regulatory_Vigilance"][
                "Urgent_Vigilance_Escalation"
            ]
            == 1
        )

    def test_empty_rows(self):
        summary = summarise_rows([])
        assert summary["total_reports"] == 0
        assert summary["clinical_harm_rate"] == 0.0
        assert summary["guardrail_status_counts"] == {
            "passed": 0,
            "safety_override": 0,
            "abstention": 0,
            "hallucination_warning": 0,
        }

    def test_any_flag_counts_include_reports_beyond_primary_status(self):
        rows = [
            row(report_key="R1", guardrail_status="passed", flags=[]),
            row(
                report_key="R2",
                guardrail_status="abstention",
                flags=["INSUFFICIENT_DATA_ABSTENTION", "SAFETY_OVERRIDE_TRIGGERED"],
            ),
            row(
                report_key="R3",
                guardrail_status="hallucination_warning",
                flags=["HALLUCINATION_WARNING", "SAFETY_OVERRIDE_TRIGGERED"],
            ),
            row(
                report_key="R4",
                guardrail_status="passed",
                flags=["UNGROUNDED_RISK_SIGNAL"],
            ),
            row(
                report_key="R5",
                guardrail_status="safety_override",
                flags=["SAFETY_OVERRIDE_TRIGGERED"],
            ),
        ]
        summary = summarise_rows(rows)
        assert summary["guardrail_status_counts"]["abstention"] == 1
        assert summary["guardrail_status_counts"]["safety_override"] == 1
        assert summary["any_safety_override_flag_count"] == 3
        assert summary["any_abstention_flag_count"] == 1
        assert summary["any_ungrounded_flag_count"] == 2
