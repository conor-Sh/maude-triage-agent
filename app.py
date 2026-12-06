"""Streamlit demo for the MAUDE triage agent.

Run with:
    streamlit run app.py

The app is a demo: it serves precomputed results from
``data/demo_results.json`` so it works with no API keys and no quota. Nothing is
submitted anywhere. The live pipeline modules remain in the repository as the
evidence behind the snapshot, but the UI never calls a model.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

import streamlit as st

from analytics import payload_to_row, summarise_payloads
from corrections import Correction, detect_correction
from data_loader import load_sample_events
from guardrails import GuardrailResult
from pipeline import payload_from_dict

ROOT = Path(__file__).resolve().parent
EVAL_PATH = ROOT / "data" / "eval_results.json"
DEMO_PATH = ROOT / "data" / "demo_results.json"
DEMO_REVIEW_LABEL = "Demo output - a person should review before any action."
DEFAULT_REPORT_KEY = "10021422"

st.set_page_config(
    page_title="MAUDE Triage Agent",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .block-container {
        padding-top: 1.2rem;
        padding-bottom: 1rem;
      }
      h3 { margin-top: 0; margin-bottom: 0.3rem; }
      .narrative-box {
        border: 1px solid #d9dee7;
        border-radius: 0.6rem;
        padding: 0.8rem;
        background: #fbfcfe;
        max-height: 290px;
        overflow-y: auto;
        font-size: 0.84rem;
        line-height: 1.45;
      }
      mark {
        background: #ffe08a;
        padding: 0.05rem 0.15rem;
        border-radius: 0.2rem;
      }
      .demo-pill {
        display: inline-block;
        padding: 0.16rem 0.5rem;
        border-radius: 999px;
        background: #eef2ff;
        color: #27337a;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.01em;
      }
      .pii-badge {
        display: inline-block;
        padding: 0.12rem 0.45rem;
        border-radius: 999px;
        background: #eef7ee;
        color: #25603a;
        font-size: 0.7rem;
        font-weight: 600;
      }
      .muted { color: #5b6475; font-size: 0.82rem; }
      .meta-row {
        display: flex;
        gap: 0.5rem;
        font-size: 0.8rem;
        padding: 0.1rem 0;
        border-bottom: 1px solid #eef1f6;
        min-width: 0;
      }
      .meta-label {
        color: #5b6475;
        min-width: 6.4rem;
        font-weight: 600;
      }
      .meta-value {
        color: #1f2937;
        min-width: 0;
        overflow-wrap: anywhere;
      }
      .section-title {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #2f5d8a;
        font-weight: 700;
        margin: 0.1rem 0 0.35rem;
      }
      .field-grid {
        display: grid;
        grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
        gap: 0.45rem 1rem;
        margin: 0.2rem 0 0.55rem;
      }
      .field-label {
        color: #5b6475;
        font-size: 0.66rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 700;
      }
      .field-value {
        color: #1f2937;
        font-size: 0.84rem;
        line-height: 1.28;
        overflow-wrap: anywhere;
      }
      .quote-box {
        border-left: 3px solid #d7e3f1;
        padding: 0.15rem 0 0.15rem 0.6rem;
        margin: 0.15rem 0 0.5rem;
        font-size: 0.82rem;
        line-height: 1.35;
        color: #334155;
      }
      .check-list {
        margin: 0.1rem 0 0;
        padding-left: 1.1rem;
        font-size: 0.82rem;
        line-height: 1.35;
      }
      .check-list li { margin: 0.12rem 0; }
      .prov-grid {
        display: grid;
        grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
        gap: 0.5rem;
        margin: 0.15rem 0 0.55rem;
      }
      .prov-grid.with-safety {
        grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) minmax(0, 0.82fr);
      }
      .prov-card {
        border: 1px solid #d9dee7;
        border-radius: 0.5rem;
        padding: 0.45rem 0.6rem;
        background: #ffffff;
        min-width: 0;
      }
      .prov-card.source { border-top: 3px solid #6b7a90; }
      .prov-card.model { border-top: 3px solid #3b6fa8; }
      .prov-card.safety { border-top: 3px solid #c2410c; background: #fff7ed; }
      .prov-head {
        display: flex;
        align-items: center;
        gap: 0.4rem;
        flex-wrap: wrap;
        margin-bottom: 0.32rem;
      }
      .prov-title {
        font-size: 0.66rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #5b6475;
        font-weight: 700;
      }
      .prov-tag {
        display: inline-block;
        padding: 0.08rem 0.4rem;
        border-radius: 999px;
        font-size: 0.62rem;
        font-weight: 800;
        letter-spacing: 0.02em;
      }
      .prov-tag.source { background: #eef1f6; color: #44506a; }
      .prov-tag.model { background: #e8f0fb; color: #1f4f86; }
      .prov-tag.safety { background: #ffedd5; color: #9a3412; }
      .prov-rows { display: grid; gap: 0.18rem; }
      .prov-row {
        display: flex;
        gap: 0.4rem;
        min-width: 0;
        font-size: 0.76rem;
        line-height: 1.25;
      }
      .prov-label {
        color: #5b6475;
        min-width: 5.4rem;
        font-weight: 600;
        flex: 0 0 auto;
      }
      .prov-value {
        color: #1f2937;
        min-width: 0;
        overflow-wrap: anywhere;
      }
      .correction-box {
        border: 1px solid #f0b47a;
        border-left: 5px solid #d97706;
        background: #fffbeb;
        border-radius: 0.5rem;
        padding: 0.55rem 0.7rem;
        margin: 0.1rem 0 0.55rem;
        min-width: 0;
      }
      .correction-head {
        display: flex;
        align-items: center;
        gap: 0.45rem;
        flex-wrap: wrap;
        margin-bottom: 0.2rem;
      }
      .correction-tag {
        display: inline-block;
        padding: 0.1rem 0.45rem;
        border-radius: 999px;
        background: #b45309;
        color: #ffffff;
        font-size: 0.64rem;
        font-weight: 800;
        letter-spacing: 0.03em;
        text-transform: uppercase;
      }
      .correction-title {
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #92400e;
        font-weight: 700;
      }
      .correction-line {
        font-size: 0.9rem;
        font-weight: 600;
        color: #7c2d12;
        line-height: 1.3;
        min-width: 0;
        overflow-wrap: anywhere;
      }
      .correction-quote {
        border-left: 2px solid #e5b98a;
        padding-left: 0.5rem;
        margin-top: 0.3rem;
        color: #78350f;
        font-size: 0.76rem;
        line-height: 1.3;
        overflow-wrap: anywhere;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_sample_events() -> list[dict[str, Any]]:
    return load_sample_events()


@st.cache_data(show_spinner=False)
def get_demo_results() -> dict[str, dict[str, Any]]:
    if not DEMO_PATH.exists():
        return {}
    try:
        payload = json.loads(DEMO_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return payload.get("results") or {}


def humanize(value: str | None) -> str:
    """Turn an internal enum value like Urgent_Vigilance_Escalation into words."""
    return (value or "—").replace("_", " ")


def _normalised_with_map(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    mapping: list[int] = []
    previous_space = False
    for index, char in enumerate(text):
        if char.isspace():
            if not previous_space:
                chars.append(" ")
                mapping.append(index)
            previous_space = True
        else:
            chars.append(char.lower())
            mapping.append(index)
            previous_space = False
    return "".join(chars), mapping


def highlight_quote(text: str, quote: str) -> str:
    """Escape text and wrap the first matching quote in <mark>."""
    if not quote:
        return html.escape(text).replace("\n", "<br>")
    normalised_text, mapping = _normalised_with_map(text)
    normalised_quote = re.sub(r"\s+", " ", quote).strip().lower()
    position = normalised_text.find(normalised_quote) if normalised_quote else -1
    if position < 0:
        return html.escape(text).replace("\n", "<br>")
    start = mapping[position]
    end = mapping[position + len(normalised_quote) - 1] + 1
    before = html.escape(text[:start])
    marked = html.escape(text[start:end])
    after = html.escape(text[end:])
    return (before + "<mark>" + marked + "</mark>" + after).replace("\n", "<br>")


def _join_phrases(phrases: list[str]) -> str:
    if len(phrases) == 1:
        return phrases[0]
    if len(phrases) == 2:
        return f"{phrases[0]} and {phrases[1]}"
    return ", ".join(phrases[:-1]) + f", and {phrases[-1]}"


def matched_phrases(guardrail: GuardrailResult) -> list[str]:
    """Plain-language names for the terms that triggered the safety check."""
    phrases: list[str] = []
    seen: set[str] = set()
    terms = guardrail.safety_terms or guardrail.grounded_risk_signals
    for term in terms:
        if term == "event_type:Death":
            continue
        phrase = f"'{term}'"
        if phrase not in seen:
            seen.add(phrase)
            phrases.append(phrase)
    return phrases


def guardrail_banner(guardrail: GuardrailResult) -> None:
    if "HALLUCINATION_WARNING" in guardrail.flags:
        st.error(
            "The evidence quote could not be found in the narrative. Treat this "
            "summary as unverified and check the source before any action."
        )
        return

    phrases = matched_phrases(guardrail)
    if guardrail.safety_override_triggered:
        if guardrail.urgency_raised:
            message = "Flagged urgent - the safety check raised the urgency."
        else:
            message = "Flagged urgent - the model already rated this urgent and the safety check agrees."
        if phrases:
            message += " The report mentions " + _join_phrases(phrases) + "."
        if "event_type:Death" in guardrail.safety_terms:
            message += " The submitter marked this as a death."
        if guardrail.abstained:
            message += " The report is also too thin to classify confidently."
        st.warning(message)
    elif guardrail.abstained:
        st.warning(
            "Not enough information to classify confidently - a person should review this report."
        )
    else:
        st.success(
            "No urgent safety terms matched. A person should still review this classification."
        )


def reviewer_checklist(payload: dict[str, Any]) -> list[str]:
    """Derive a short review checklist from the classification fields."""
    guardrail = payload["guardrails"]
    triage = guardrail.display_extraction
    recall = payload.get("recall")

    safety_items: list[str] = []
    if guardrail.safety_override_triggered:
        if guardrail.urgency_raised:
            safety_items.append("Treat as urgent; the safety check raised the urgency.")
        else:
            safety_items.append(
                "Treat as urgent; the model and the safety check agree on the urgency."
            )
    if guardrail.follow_up_action:
        safety_items.append("Request hospital follow-up for the missing details.")

    items: list[str] = ["Check the highlighted quote against the narrative."]
    if guardrail.abstained:
        items.append("Gather the missing details before classifying; the report is too thin.")
    if triage.get("clinical_harm_detected"):
        items.append("Confirm the reported harm and patient outcome.")
    else:
        items.append("Confirm that no clinical harm was missed.")

    if recall and recall.get("recall_found"):
        items.append(
            "Check whether the recall match "
            f"({recall.get('recall_count')} records, {recall.get('match_confidence')} confidence) "
            "applies to this batch or lot."
        )
    elif recall:
        items.append("Confirm that no recall match is expected for this device.")

    if triage.get("routed_to"):
        items.append(f"Route to {humanize(triage.get('routed_to'))} and record the decision.")
    return safety_items + items[: max(5 - len(safety_items), 0)]


def correction_for(record: dict[str, Any], payload: dict[str, Any]) -> Correction:
    """Compare the source event_type with the post-guardrail model assessment."""
    guardrail = payload["guardrails"]
    return detect_correction(
        record.get("event_type"),
        guardrail.display_extraction,
        guardrail.final_urgency,
        guardrail.abstained,
    )


def _prov_row(label: str, value: Any) -> str:
    return (
        f'<div class="prov-row"><span class="prov-label">{html.escape(label)}</span>'
        f'<span class="prov-value">{html.escape(str(value or "—"))}</span></div>'
    )


def _prov_card(kind: str, tag: str, title: str, rows: list[tuple[str, Any]]) -> str:
    body = "".join(_prov_row(label, value) for label, value in rows)
    return (
        f'<div class="prov-card {kind}">'
        f'<div class="prov-head"><span class="prov-tag {kind}">{html.escape(tag)}</span>'
        f'<span class="prov-title">{html.escape(title)}</span></div>'
        f'<div class="prov-rows">{body}</div></div>'
    )


def render_provenance(record: dict[str, Any], payload: dict[str, Any]) -> None:
    """Show what came from the report, what the model extracted, and any rule."""
    guardrail = payload["guardrails"]
    triage = guardrail.display_extraction

    source_rows = [
        ("Report", record.get("mdr_report_key")),
        ("Brand", record.get("brand_name")),
        ("Event type", record.get("event_type")),
        ("Received", record.get("date_received")),
        ("Manufacturer", record.get("manufacturer")),
        ("Product code", record.get("product_code")),
    ]
    model_rows = [
        ("Device", triage.get("device_identified")),
        ("Failure mode", triage.get("failure_mode")),
        ("Root cause", humanize(triage.get("root_cause_category"))),
        ("Clinical harm", "Yes" if triage.get("clinical_harm_detected") else "No"),
        ("Urgency", humanize(guardrail.final_urgency)),
        ("Owning team", humanize(triage.get("routed_to"))),
    ]

    safety_rows: list[tuple[str, Any]] = []
    if guardrail.safety_override_triggered:
        if guardrail.urgency_raised:
            safety_rows.append(("Safety override", "Fired - raised the urgency"))
        else:
            safety_rows.append(("Safety override", "Fired - model already urgent"))
    if guardrail.abstained:
        safety_rows.append(("Abstention", "Report too thin to classify"))

    cards = [
        _prov_card("source", "From report", "Submitter record", source_rows),
        _prov_card("model", "Model", "Extracted assessment", model_rows),
    ]
    if safety_rows:
        cards.append(_prov_card("safety", "Safety rule", "Deterministic check", safety_rows))

    grid_class = "prov-grid with-safety" if safety_rows else "prov-grid"
    st.markdown(f'<div class="{grid_class}">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_correction(record: dict[str, Any], payload: dict[str, Any]) -> None:
    """Show a prominent, evidence-anchored callout when the model corrects the label."""
    correction = correction_for(record, payload)
    if not correction.is_correction:
        return
    quote = payload["guardrails"].display_evidence_quote
    st.markdown(
        '<div class="correction-box">'
        '<div class="correction-head"><span class="correction-tag">Correction</span>'
        '<span class="correction-title">What the model corrected</span></div>'
        f'<div class="correction-line">{html.escape(correction.summary())}</div>'
        f'<div class="correction-quote">&ldquo;{html.escape(quote)}&rdquo;</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def notable_corrections(
    corrections: dict[str, Correction],
    records: dict[str, dict[str, Any]],
    payloads: dict[str, dict[str, Any]],
    limit: int = 3,
) -> list[str]:
    """Rank the strongest, most concrete, most recent correction cases."""

    def has_decisive_root_cause(key: str) -> bool:
        triage = payloads[key]["guardrails"].display_extraction
        root_cause = triage.get("root_cause_category")
        return bool(root_cause) and root_cause != "INSUFFICIENT_DATA"

    ranked = [
        (key, correction)
        for key, correction in corrections.items()
        if correction.is_correction
    ]
    ranked.sort(key=lambda item: item[0])
    ranked.sort(
        key=lambda item: str(records.get(item[0], {}).get("date_received") or ""),
        reverse=True,
    )
    ranked.sort(key=lambda item: has_decisive_root_cause(item[0]), reverse=True)
    ranked.sort(key=lambda item: len(item[1].reasons), reverse=True)
    return [key for key, _ in ranked[:limit]]


def render_classification_card(payload: dict[str, Any]) -> None:
    guardrail = payload["guardrails"]
    with st.container(border=True):
        st.markdown("#### Evidence and review")
        st.markdown(
            '<div class="field-label">Verbatim evidence quote</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="quote-box">{html.escape(guardrail.display_evidence_quote)}</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="section-title">What a reviewer should check</div>',
            unsafe_allow_html=True,
        )
        items = "".join(f"<li>{html.escape(item)}</li>" for item in reviewer_checklist(payload))
        st.markdown(f'<ul class="check-list">{items}</ul>', unsafe_allow_html=True)


def render_recall(
    recall: dict[str, Any] | None, error: str | None, similar_count: int
) -> None:
    st.markdown(
        '<div class="section-title">Recall cross-reference · '
        f"{similar_count} similar cached events</div>",
        unsafe_allow_html=True,
    )
    if error:
        st.error(f"Recall lookup unavailable: {error}")
        return
    if not recall:
        st.caption("Recall check not run.")
        return
    if recall.get("recall_found"):
        st.markdown(
            f"**{recall.get('recall_count')} matching recall records** "
            f"({recall.get('match_confidence')} confidence, {recall.get('match_basis')})."
        )
        st.caption(
            f"Most recent: {recall.get('most_recent_recall_date') or 'date unknown'} · "
            f"{recall.get('recall_status') or 'status unknown'}"
        )
        with st.expander("Recall reason"):
            st.write(recall.get("most_recent_recall_reason") or "Not stated.")
    else:
        st.markdown("**No matching recall found.**")
        st.caption("An honest no-match, not a clean bill of health.")


def render_result(record: dict[str, Any], payload: dict[str, Any]) -> None:
    guardrail = payload["guardrails"]
    render_provenance(record, payload)
    render_correction(record, payload)
    guardrail_banner(guardrail)

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown('<div class="section-title">Narrative</div>', unsafe_allow_html=True)
        highlighted = highlight_quote(
            guardrail.display_narrative, guardrail.display_evidence_quote
        )
        st.markdown(f'<div class="narrative-box">{highlighted}</div>', unsafe_allow_html=True)
        if guardrail.pii_found:
            st.markdown(
                f'<span class="pii-badge">PII redacted</span> '
                f'<span class="muted">({", ".join(guardrail.pii_redactions)})</span>',
                unsafe_allow_html=True,
            )

        with st.expander("Triage handover (copy-ready)"):
            st.text_area(
                "Triage handover",
                payload["handover"],
                height=260,
                label_visibility="collapsed",
            )
        with st.expander("Raw JSON, guardrail audit log, and provenance"):
            st.json(
                {
                    "report_key": record.get("mdr_report_key"),
                    "source": record.get("source"),
                    "display_extraction": guardrail.display_extraction,
                    "guardrail_flags": guardrail.flags,
                    "guardrail_status": guardrail.status,
                    "risk_signals": {
                        "model_proposed": guardrail.risk_signals,
                        "verbatim_grounded": guardrail.grounded_risk_signals,
                        "ungrounded_flagged": guardrail.ungrounded_risk_signals,
                    },
                    "grounding_retry": {
                        "used": payload["grounding_retry_used"],
                        "succeeded": payload["grounding_retry_succeeded"],
                    },
                    "recall": payload["recall"],
                    "similar_events": payload["similar"],
                    "llm": {
                        "provider": payload["extraction_result"].provider,
                        "model": payload["extraction_result"].model,
                        "latency_ms": payload["extraction_result"].latency_ms,
                        "input_tokens": payload["extraction_result"].input_tokens,
                        "output_tokens": payload["extraction_result"].output_tokens,
                    },
                    "audit_log": guardrail.audit_log,
                }
            )

    with right:
        render_classification_card(payload)
        render_recall(payload["recall"], payload["recall_error"], len(payload["similar"]))


def render_analytics(demo_payloads: dict[str, Any]) -> None:
    st.markdown("## Analytics")
    if not demo_payloads:
        st.info(
            "No precomputed results are available. Generate them with "
            "`python build_demo_results.py`."
        )
        return

    summary = summarise_payloads(demo_payloads.values())
    total = summary["total_reports"]
    guardrail_counts = summary["guardrail_status_counts"]
    st.caption(
        f"Computed from {total} precomputed demo reports. No number on this tab is hand-typed."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Processed reports", total)
    col2.metric("Clinical-harm rate", f"{summary['clinical_harm_rate']:.0%}")
    col3.metric("Safety override (primary status)", guardrail_counts.get("safety_override", 0))
    col4.metric("Abstentions", guardrail_counts.get("abstention", 0))
    flag_col, _ = st.columns([1, 3])
    flag_col.metric("Any safety override flag", summary["any_safety_override_flag_count"])
    st.caption(
        "Guardrail status is a mutually exclusive primary status, so a report can carry multiple "
        "flags but is counted once. The Evaluation tab's safety-override catch count counts any "
        "report with the override flag and may therefore be higher."
    )

    st.markdown("### Failure modes")
    st.caption(
        "Each demo report's extracted failure mode, with routing, harm, and guardrail outcome."
    )
    rows = [payload_to_row(payload) for payload in demo_payloads.values()]
    mode_rows = [
        {
            "report": row["report_key"],
            "failure_mode": row["failure_mode"],
            "owner": row["routed_to"],
            "urgency": row["recommended_urgency"],
            "harm": "yes" if row["clinical_harm_detected"] else "no",
            "guardrail": row["guardrail_status"],
        }
        for row in rows
    ]
    st.dataframe(mode_rows, width="stretch", hide_index=True)

    left, right = st.columns(2)
    with left:
        st.markdown("### Root cause category")
        st.bar_chart({"count": summary["root_cause_counts"]}, horizontal=True)
        st.markdown("### Failure mode")
        st.bar_chart({"count": summary["failure_mode_counts"]}, horizontal=True)
        st.markdown("### Owner")
        st.bar_chart({"count": summary["owner_counts"]}, horizontal=True)
    with right:
        st.markdown("### Urgency")
        st.bar_chart({"count": summary["urgency_counts"]}, horizontal=True)
        st.markdown("### Guardrail status")
        st.bar_chart({"count": guardrail_counts}, horizontal=True)

    st.markdown("### Urgency × owner")
    crosstab = summary["urgency_owner_crosstab"]
    if crosstab:
        rows = [{"owner": owner, **counts} for owner, counts in crosstab.items()]
        st.dataframe(rows, width="stretch", hide_index=True)
    else:
        st.caption("No cross-tab data.")


def render_evaluation() -> None:
    st.markdown("## Evaluation")
    st.caption("These numbers are generated by `evaluate.py`; they are never hand-typed.")
    if not EVAL_PATH.exists():
        st.info("No evaluation results yet. Run `python evaluate.py`, then reload this tab.")
        return
    try:
        results = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        st.error(f"Could not read {EVAL_PATH.name}: {exc}")
        return

    metadata = results.get("metadata", {})
    metrics = results.get("metrics", {})
    st.caption(
        f"Generated {metadata.get('generated_at', 'unknown')} · "
        f"{metadata.get('report_count', 0)} cached reports · "
        f"model {metadata.get('model', 'unknown')} · "
        f"provider {metadata.get('provider', 'unknown')}"
    )

    row1 = st.columns(4)
    row1[0].metric("Grounding pass rate", f"{metrics.get('grounding_pass_rate', 0):.0%}")
    row1[1].metric("Clinical-harm precision", f"{metrics.get('clinical_harm_precision', 0):.0%}")
    row1[2].metric("Clinical-harm recall", f"{metrics.get('clinical_harm_recall', 0):.0%}")
    row1[3].metric("Avg latency", f"{metrics.get('average_latency_ms', 0):.0f} ms")

    row2 = st.columns(4)
    row2[0].metric("Safety overrides (net fired)", metrics.get("safety_override_count", 0))
    row2[1].metric(
        "Urgency actually raised",
        metrics.get("safety_override_urgency_raised_count", 0),
    )
    row2[2].metric("Correct abstentions", metrics.get("correct_abstention_count", 0))
    row2[3].metric("Est. total token cost", f"${metrics.get('estimated_total_cost_usd', 0):.4f}")
    st.caption(
        f"Grounding failures: {metrics.get('grounding_failure_count', 0)} · "
        f"safety-override cases caught: {metrics.get('safety_override_caught_expected_count', 0)}"
        f"/{metrics.get('safety_override_expected_count', 0)} expected · "
        f"abstentions: {metrics.get('abstention_count', 0)}"
    )

    row3 = st.columns(4)
    row3[0].metric("Root-cause accuracy", f"{metrics.get('root_cause_accuracy', 0):.0%}")
    row3[1].metric("Routing accuracy", f"{metrics.get('routing_accuracy', 0):.0%}")
    row3[2].metric("Recall-match accuracy", f"{metrics.get('recall_match_accuracy', 0):.0%}")
    row3[3].metric("Reports with a recall match", metrics.get("recall_found_count", 0))
    st.caption(
        f"Labelled for root cause: {metrics.get('root_cause_labelled_count', 0)} · "
        f"routing: {metrics.get('routing_labelled_count', 0)} · "
        f"recall expectation: {metrics.get('recall_match_labelled_count', 0)}. "
        "Accuracy compares the post-guardrail result against the illustrative hand labels."
    )

    st.markdown("### Urgency confusion vs submitter event_type")
    confusion = results.get("urgency_confusion") or {}
    if confusion:
        rows = []
        for event_type, counts in confusion.items():
            rows.append({"event_type": event_type, **counts})
        st.dataframe(rows, width="stretch", hide_index=True)
    else:
        st.caption("No confusion matrix recorded.")

    st.markdown("### Per-report results")
    per_report = results.get("per_report") or []
    if per_report:
        st.dataframe(per_report, width="stretch", hide_index=True)
    else:
        st.caption("No per-report rows recorded.")

    with st.expander("Cost and methodology notes"):
        st.write(metadata.get("cost_note", "No cost note recorded."))
        st.write(metadata.get("label_note", "No label note recorded."))


def render_about() -> None:
    st.markdown("## About this demo")
    st.markdown(
        """
        **A demo that proves the classification ability.** This page shows precomputed
        output from the triage pipeline for real MAUDE reports. It is not a production
        system: the app makes no model calls, needs no API key, and never submits
        anything. A person should review every result before any action.

        **What it does.** Each report moves through device failure → root cause →
        owning team → recall cross-reference → similar events → urgency and harm →
        human handover. The deterministic safety layer grounds every claim in a
        verbatim quote, abstains on thin reports, and raises urgency when high-risk
        terms appear.

        **What came from the report vs the model.** Every triage view opens with a
        compact comparison. The source card is tagged **From report** and shows the
        submitter's event type, brand, date received, manufacturer, and product code.
        The model card is tagged **Model** and shows the extracted device, failure
        mode, root cause, clinical-harm judgement, urgency, and owning team. If a
        deterministic rule fires, a third case is tagged **Safety rule** and shows the
        override or abstention. A reader can therefore tell what came from the source
        and what the model added.

        **What the model corrected.** When the model's assessment disagrees with the
        submitter's event type, an evidence-anchored **Correction** callout says what
        changed in plain language. For example, report `10021422` is filed as
        `Malfunction`, but the model finds a hospitalisation, escalates to `Urgent`,
        and routes to `Clinical_Safety`. Report `10007263` is also filed as
        `Malfunction`; its narrative describes a 4.3-instead-of-4.1 handling error and
        a hospitalisation, and the model finds harm, sets `User_Setup_Error`, escalates
        to `Urgent`, and routes to `Clinical_Safety`. The detection is deterministic
        over the committed data (`corrections.py`), never a hand-typed per-report list,
        and the report selector marks every correction case.

        **The snapshot.** `data/demo_results.json` contains the full pipeline output
        for the 19 cached public reports. It is generated by `build_demo_results.py`
        and committed, so the same results appear on any laptop with no network. The
        underlying pipeline modules (`agent.py`, `pipeline.py`, `guardrails.py`,
        `evaluate.py`) are kept in the repository as evidence; the UI never runs a
        live LLM path.

        **Data and privacy.** The reports are real public openFDA MAUDE records, with
        a small curated cache. Display copy and audit logs pass through deterministic
        PII redaction for emails, phone numbers, SSNs, precise dates, and titled
        names. Redaction is pattern-based, not full named-entity recognition.

        **Why US MAUDE for an Irish distributor?** MAUDE is a real, public,
        high-quality proxy for the free-text incident narratives that HPRA (Ireland),
        MHRA (UK), and EUDAMED workflows also depend on. The pipeline is
        data-source-agnostic: device identification, failure mode, clinical outcome,
        and seriousness map cleanly to EU vigilance concepts.

        **Responsible AI posture.** Verbatim grounding, calibrated abstention, a
        deterministic fail-safe safety override, PII redaction, prompt-injection
        awareness, and a hard human-review lock. The output is decision support with
        human oversight, never an automatic regulatory decision.

        **Limitations.** The safety override is a net, not a clinician: it can miss
        paraphrased harm and can be fooled by negations or false positives. PII
        detection is pattern-based. The evaluation set is small and hand-labelled for
        demonstration, not a regulatory validation.
        """
    )


def main() -> None:
    sample_events = get_sample_events()
    demo_serialized = get_demo_results()

    if "demo_payloads" not in st.session_state:
        st.session_state.demo_payloads = {
            key: payload_from_dict(value) for key, value in demo_serialized.items()
        }
    if "selected_key" not in st.session_state:
        st.session_state.selected_key = None

    keys = [event.get("mdr_report_key") for event in sample_events]
    by_key = {event.get("mdr_report_key"): event for event in sample_events}
    corrections = {
        key: correction_for(event, st.session_state.demo_payloads[key])
        for key, event in by_key.items()
        if key in st.session_state.demo_payloads
    }

    def report_label(key: str) -> str:
        event = by_key[key]
        label = (
            f"{key} · {event.get('brand_name', 'unknown')[:34]} · "
            f"{event.get('event_type', '')}"
        )
        correction = corrections.get(key)
        if correction and correction.is_correction:
            label += " · Correction"
        return label

    header_left, header_right = st.columns([2, 1], vertical_alignment="bottom")
    with header_left:
        st.markdown("### MAUDE Triage Agent")
        st.markdown(
            f'<span class="demo-pill">{html.escape(DEMO_REVIEW_LABEL)}</span> '
            '<span class="muted">Precomputed triage of real openFDA reports; '
            "no live model call, nothing submitted.</span>",
            unsafe_allow_html=True,
        )
    with header_right:
        if sample_events:
            if st.session_state.selected_key not in keys:
                st.session_state.selected_key = (
                    DEFAULT_REPORT_KEY if DEFAULT_REPORT_KEY in keys else keys[0]
                )
            st.session_state.selected_key = st.selectbox(
                "Choose a cached report",
                options=keys,
                index=keys.index(st.session_state.selected_key),
                format_func=report_label,
            )
        else:
            st.error("No cached reports found. Run `python data_loader.py` to build the cache.")
            st.session_state.selected_key = None

    notable = notable_corrections(
        corrections, by_key, st.session_state.demo_payloads
    )
    if notable:
        labels = " · ".join(
            f"{key} ({by_key[key].get('brand_name', 'unknown')[:24]})" for key in notable
        )
        st.caption(
            f"Notable corrections: {labels}. Every correction case is marked in the "
            "report selector; the callout above the narrative shows what the model changed."
        )

    if not demo_serialized:
        st.warning(
            "`data/demo_results.json` is missing. Run `python build_demo_results.py` "
            "to generate the demo."
        )

    triage_tab, analytics_tab, evaluation_tab, about_tab = st.tabs(
        ["Triage", "Analytics", "Evaluation", "About"]
    )

    with triage_tab:
        selected_key = st.session_state.selected_key
        if not selected_key:
            st.info("Select a report to begin.")
        else:
            record = by_key[selected_key]
            payload = st.session_state.demo_payloads.get(selected_key)
            if payload:
                render_result(record, payload)
            else:
                st.info(
                    "This report has no precomputed demo result. Generate the snapshot with "
                    "`python build_demo_results.py`."
                )

    with analytics_tab:
        render_analytics(st.session_state.demo_payloads)

    with evaluation_tab:
        render_evaluation()

    with about_tab:
        render_about()


if __name__ == "__main__":
    main()
