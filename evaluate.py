"""Batch evaluation harness for the cached MAUDE sample.

Run:
    python evaluate.py

Writes ``data/eval_results.json``. The Streamlit Evaluation tab reads that file
directly, so every number shown in the UI comes from this run rather than from
hand-typed values.

The hand-labelled set in ``data/hand_labels.json`` is deliberately small and is
a demonstration aid, not a validated clinical benchmark.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - optional dependency
    pass

from agent import GeminiAdapter, LLMExtractionError
from data_loader import load_sample_events
from guardrails import apply_guardrails, check_grounding
from tools import RecallLookupError, check_active_recalls

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "data" / "eval_results.json"
LABELS_PATH = ROOT / "data" / "hand_labels.json"
URGENCY_COLUMNS = ["Routine_Log", "QA_Investigation", "Urgent_Vigilance_Escalation"]


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _estimate_tokens(text: str) -> int:
    return max(1, len(text or "") // 4)


def _cost_rates() -> tuple[float, float]:
    input_rate = float(os.getenv("GEMINI_INPUT_COST_PER_MILLION", "0.10"))
    output_rate = float(os.getenv("GEMINI_OUTPUT_COST_PER_MILLION", "0.40"))
    return input_rate, output_rate


def load_labels(path: Path = LABELS_PATH) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("labels") or {}


def _harm_confusion(rows: list[dict[str, Any]]) -> dict[str, int]:
    tp = fp = fn = tn = 0
    for row in rows:
        if row.get("actual_harm") is None or row.get("predicted_harm") is None:
            continue
        predicted = bool(row["predicted_harm"])
        actual = bool(row["actual_harm"])
        if predicted and actual:
            tp += 1
        elif predicted and not actual:
            fp += 1
        elif not predicted and actual:
            fn += 1
        else:
            tn += 1
    return {"true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn}


def _accuracy(rows: list[dict[str, Any]], field: str) -> tuple[float, int]:
    values = [row[field] for row in rows if row.get(field) is not None]
    if not values:
        return 0.0, 0
    return sum(1 for value in values if value) / len(values), len(values)


def evaluate(*, limit: int | None = None, sleep: float = 0.2) -> dict[str, Any]:
    events = load_sample_events()
    if limit:
        events = events[:limit]
    if not events:
        raise RuntimeError("No cached events found. Run `python data_loader.py` first.")

    labels = load_labels()
    adapter = GeminiAdapter()
    input_rate, output_rate = _cost_rates()
    per_report: list[dict[str, Any]] = []
    total_input_tokens = 0
    total_output_tokens = 0
    total_cost = 0.0

    for index, record in enumerate(events, start=1):
        key = str(record.get("mdr_report_key"))
        label = labels.get(key, {})
        print(f"[{index}/{len(events)}] {key} {record.get('brand_name', '')[:40]}", flush=True)
        try:
            result = adapter.extract(record)
        except LLMExtractionError as exc:
            # One retry is enough to ride out a transient provider hiccup.
            print(f"  retrying after error: {exc}", flush=True)
            time.sleep(1.0)
            try:
                result = adapter.extract(record)
            except LLMExtractionError as retry_exc:
                per_report.append(
                    {
                        "report_key": key,
                        "event_type": record.get("event_type"),
                        "brand": record.get("brand_name"),
                        "error": str(retry_exc),
                    }
                )
                continue

        attempts = 1
        total_latency = result.latency_ms
        input_tokens = result.input_tokens or (
            _estimate_tokens(record.get("narrative", "")) + 600
        )
        output_tokens = result.output_tokens or _estimate_tokens(result.raw_text)
        grounding_retry_used = False
        grounding_retry_succeeded = False
        if not check_grounding(result.extraction.evidence_quote, record.get("narrative", "")):
            grounding_retry_used = True
            try:
                retry_result = adapter.extract(
                    record,
                    correction=(
                        "Your previous evidence_quote was not found verbatim in the narrative. "
                        "Copy one exact contiguous substring character-for-character. Do not paraphrase."
                    ),
                )
            except LLMExtractionError as exc:
                print(f"  grounding retry failed: {exc}", flush=True)
            else:
                attempts += 1
                total_latency += retry_result.latency_ms
                input_tokens += retry_result.input_tokens or (
                    _estimate_tokens(record.get("narrative", "")) + 600
                )
                output_tokens += retry_result.output_tokens or _estimate_tokens(retry_result.raw_text)
                result = retry_result
                grounding_retry_succeeded = check_grounding(
                    result.extraction.evidence_quote, record.get("narrative", "")
                )

        guardrail = apply_guardrails(record, result.extraction)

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

        cost = (input_tokens / 1_000_000) * input_rate + (output_tokens / 1_000_000) * output_rate
        total_input_tokens += input_tokens
        total_output_tokens += output_tokens
        total_cost += cost

        predicted_harm = guardrail.final_extraction.clinical_harm_detected
        actual_harm = label.get("clinical_harm_detected")
        per_report.append(
            {
                "report_key": key,
                "event_type": record.get("event_type"),
                "brand": record.get("brand_name"),
                "edge_cases": record.get("edge_cases") or [],
                "predicted_harm": predicted_harm,
                "actual_harm": actual_harm,
                "harm_match": (
                    None if actual_harm is None else bool(predicted_harm) == bool(actual_harm)
                ),
                "failure_mode": guardrail.display_extraction.get("failure_mode", ""),
                "root_cause": guardrail.display_extraction.get("root_cause_category", ""),
                "routed_to": guardrail.display_extraction.get("routed_to", ""),
                "actual_root_cause": label.get("root_cause_category"),
                "actual_routed_to": label.get("routed_to"),
                "root_cause_match": (
                    None
                    if label.get("root_cause_category") is None
                    else guardrail.display_extraction.get("root_cause_category")
                    == label.get("root_cause_category")
                ),
                "routing_match": (
                    None
                    if label.get("routed_to") is None
                    else guardrail.display_extraction.get("routed_to") == label.get("routed_to")
                ),
                "recall_found": None if recall is None else recall.get("recall_found"),
                "recall_confidence": None if recall is None else recall.get("match_confidence"),
                "recall_match_expected": label.get("recall_match_expected"),
                "recall_match_correct": (
                    None
                    if recall is None or label.get("recall_match_expected") is None
                    else bool(recall.get("recall_found"))
                    == bool(label.get("recall_match_expected"))
                ),
                "recall_error": recall_error,
                "final_urgency": guardrail.final_urgency,
                "grounding_passed": guardrail.grounding_passed,
                "safety_override": guardrail.safety_override_triggered,
                "urgency_raised": guardrail.urgency_raised,
                "grounded_risk_signals": list(guardrail.grounded_risk_signals),
                "ungrounded_risk_signals": list(guardrail.ungrounded_risk_signals),
                "risk_signal_escalated": bool(guardrail.grounded_risk_signals)
                and guardrail.urgency_raised,
                "abstained": guardrail.abstained,
                "grounding_retry": grounding_retry_used,
                "grounding_retry_succeeded": grounding_retry_succeeded,
                "attempts": attempts,
                "latency_ms": total_latency,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "estimated_cost_usd": round(cost, 6),
                "flags": "; ".join(guardrail.flags),
            }
        )
        if sleep:
            time.sleep(sleep)

    successful = [row for row in per_report if not row.get("error")]
    count = len(successful)
    harm = _harm_confusion(successful)
    tp, fp, fn, tn = (
        harm["true_positive"],
        harm["false_positive"],
        harm["false_negative"],
        harm["true_negative"],
    )
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    grounding_passes = sum(1 for row in successful if row["grounding_passed"])
    safety_override_count = sum(1 for row in successful if row["safety_override"])
    safety_override_urgency_raised_count = sum(
        1 for row in successful if row.get("urgency_raised")
    )
    abstention_count = sum(1 for row in successful if row["abstained"])
    correct_abstention_count = sum(
        1
        for row in successful
        if row["abstained"] and "abstention_candidate" in (row.get("edge_cases") or [])
    )
    expected_override_rows = [
        row for row in successful if "safety_override_expected" in (row.get("edge_cases") or [])
    ]
    caught_expected = sum(1 for row in expected_override_rows if row["safety_override"])
    root_cause_accuracy, root_cause_labelled = _accuracy(successful, "root_cause_match")
    routing_accuracy, routing_labelled = _accuracy(successful, "routing_match")
    recall_match_accuracy, recall_match_labelled = _accuracy(successful, "recall_match_correct")
    recall_found_count = sum(1 for row in successful if row.get("recall_found"))
    grounded_risk_signal_rows = sum(
        1 for row in successful if row.get("grounded_risk_signals")
    )
    grounded_risk_signal_count = sum(
        len(row.get("grounded_risk_signals") or []) for row in successful
    )
    ungrounded_risk_signal_rows = sum(
        1 for row in successful if row.get("ungrounded_risk_signals")
    )
    ungrounded_risk_signal_count = sum(
        len(row.get("ungrounded_risk_signals") or []) for row in successful
    )
    average_latency = (
        sum(row["latency_ms"] for row in successful) / count if count else 0.0
    )

    confusion: dict[str, dict[str, int]] = {}
    for row in successful:
        event_type = str(row.get("event_type") or "Unknown")
        confusion.setdefault(event_type, {urgency: 0 for urgency in URGENCY_COLUMNS})
        urgency = row.get("final_urgency")
        if urgency not in confusion[event_type]:
            confusion[event_type][urgency] = 0
        confusion[event_type][urgency] += 1

    label_note = (
        "Hand labels are a small demonstration set created by the prototype author "
        "from the cached narratives, not a clinician-validated benchmark."
    )
    cost_note = (
        "Token cost is an estimate using configurable rates "
        f"(${input_rate:.2f}/M input, ${output_rate:.2f}/M output). "
        "It is not a provider invoice. Override the rates with "
        "GEMINI_INPUT_COST_PER_MILLION and GEMINI_OUTPUT_COST_PER_MILLION."
    )

    return {
        "metadata": {
            "generated_at": _now_iso(),
            "report_count": len(events),
            "successful_count": count,
            "error_count": len(per_report) - count,
            "model": adapter.model,
            "provider": adapter.provider,
            "input_cost_per_million_usd": input_rate,
            "output_cost_per_million_usd": output_rate,
            "cost_note": cost_note,
            "label_note": label_note,
        },
        "metrics": {
            "grounding_pass_rate": round(grounding_passes / count, 4) if count else 0.0,
            "grounding_failure_count": count - grounding_passes,
            "clinical_harm_precision": round(precision, 4),
            "clinical_harm_recall": round(recall, 4),
            "clinical_harm_confusion": harm,
            "root_cause_accuracy": round(root_cause_accuracy, 4),
            "root_cause_labelled_count": root_cause_labelled,
            "routing_accuracy": round(routing_accuracy, 4),
            "routing_labelled_count": routing_labelled,
            "recall_match_accuracy": round(recall_match_accuracy, 4),
            "recall_match_labelled_count": recall_match_labelled,
            "recall_found_count": recall_found_count,
            "safety_override_count": safety_override_count,
            "safety_override_urgency_raised_count": safety_override_urgency_raised_count,
            "safety_override_expected_count": len(expected_override_rows),
            "safety_override_caught_expected_count": caught_expected,
            "abstention_count": abstention_count,
            "correct_abstention_count": correct_abstention_count,
            "grounded_risk_signal_report_count": grounded_risk_signal_rows,
            "grounded_risk_signal_count": grounded_risk_signal_count,
            "ungrounded_risk_signal_report_count": ungrounded_risk_signal_rows,
            "ungrounded_risk_signal_count": ungrounded_risk_signal_count,
            "average_latency_ms": round(average_latency, 1),
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "estimated_total_cost_usd": round(total_cost, 6),
        },
        "urgency_confusion": confusion,
        "per_report": per_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the cached MAUDE triage set.")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N reports.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSON path.")
    parser.add_argument("--model", default=None, help="Override the Gemini model.")
    parser.add_argument("--sleep", type=float, default=0.2, help="Seconds between LLM calls.")
    args = parser.parse_args()

    if args.model:
        os.environ["GEMINI_MODEL"] = args.model

    results = evaluate(limit=args.limit, sleep=args.sleep)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    metrics = results["metrics"]
    print(f"\nWrote {args.output}")
    print(
        "Grounding pass rate: "
        f"{metrics['grounding_pass_rate']:.0%} | "
        f"harm precision: {metrics['clinical_harm_precision']:.0%} | "
        f"harm recall: {metrics['clinical_harm_recall']:.0%} | "
        f"root-cause acc: {metrics['root_cause_accuracy']:.0%} | "
        f"routing acc: {metrics['routing_accuracy']:.0%} | "
        f"recall-match acc: {metrics['recall_match_accuracy']:.0%} | "
        f"overrides: {metrics['safety_override_count']} | "
        f"grounded signals: {metrics['grounded_risk_signal_count']} | "
        f"ungrounded signals: {metrics['ungrounded_risk_signal_count']} | "
        f"correct abstentions: {metrics['correct_abstention_count']} | "
        f"avg latency: {metrics['average_latency_ms']:.0f} ms | "
        f"est. cost: ${metrics['estimated_total_cost_usd']:.4f}"
    )


if __name__ == "__main__":
    main()
