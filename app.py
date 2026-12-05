"""Streamlit demo for the MAUDE triage agent.

Run with:
    streamlit run app.py

The app serves precomputed demo results from ``data/demo_results.json`` by
default, so it works with **no LLM API key and no quota**. When a key is
configured, the "Run live" control calls the model for the selected report.
An openFDA key is optional and only raises the live-request quota.
"""

from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path
from typing import Any

import streamlit as st

try:  # optional convenience: load a local .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - optional dependency
    pass

from agent import LLMConfigurationError, LLMExtractionError
from analytics import payload_to_row, summarise_payloads
from data_loader import fetch_live_event, load_sample_events
from guardrails import PENDING_STATUS, GuardrailResult
from pipeline import payload_from_dict, run_pipeline

ROOT = Path(__file__).resolve().parent
EVAL_PATH = ROOT / "data" / "eval_results.json"
DEMO_PATH = ROOT / "data" / "demo_results.json"
MAX_LLM_RUNS = 15

st.set_page_config(
    page_title="MAUDE Triage Agent",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .narrative-box {
        border: 1px solid #d9dee7;
        border-radius: 0.6rem;
        padding: 1rem;
        background: #fbfcfe;
        max-height: 520px;
        overflow-y: auto;
        font-size: 0.92rem;
        line-height: 1.5;
      }
      mark {
        background: #ffe08a;
        padding: 0.05rem 0.15rem;
        border-radius: 0.2rem;
      }
      .status-pill {
        display: inline-block;
        padding: 0.2rem 0.55rem;
        border-radius: 999px;
        background: #eef2ff;
        color: #27337a;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
      }
      .muted { color: #5b6475; font-size: 0.86rem; }
      .trust-hero {
        border: 1px solid #d7e3f1;
        border-radius: 0.8rem;
        padding: 1.05rem 1.2rem;
        margin: 0.2rem 0 0.8rem;
        background: linear-gradient(135deg, #f6f9fd 0%, #eef4fb 100%);
      }
      .trust-eyebrow {
        color: #2f5d8a;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.12em;
      }
      .trust-title {
        color: #16243a;
        font-size: 1.12rem;
        font-weight: 700;
        margin: 0.2rem 0 0.25rem;
      }
      .trust-copy {
        color: #43516a;
        font-size: 0.9rem;
        line-height: 1.45;
        max-width: 74rem;
      }
      .trust-pillar {
        border-left: 3px solid #2f5d8a;
        padding-left: 0.65rem;
        color: #43516a;
        font-size: 0.82rem;
        line-height: 1.35;
      }
      .trust-pillar b { color: #16243a; }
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


def has_llm_key() -> bool:
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY"))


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


def guardrail_banner(guardrail: GuardrailResult) -> None:
    flags = guardrail.flags
    if "HALLUCINATION_WARNING" in flags:
        st.error(
            "HALLUCINATION WARNING — the evidence quote could not be verified against the "
            "source narrative. Human review is mandatory before this summary is used."
        )
    elif guardrail.safety_override_triggered or guardrail.abstained:
        reasons = []
        if guardrail.safety_override_triggered:
            if guardrail.urgency_raised:
                reasons.append("urgency was raised by the safety override")
            else:
                reasons.append("the safety override confirmed urgency was already at maximum")
        if guardrail.abstained:
            reasons.append("the agent abstained for insufficient data")
        st.warning(
            "SAFETY GUARDRAIL TRIGGERED — " + " and ".join(reasons) + ". "
            "A QA specialist must review the flagged reason below."
        )
    else:
        st.success(
            "PASSED — deterministic grounding and safety checks passed. "
            "This is still decision support, not an approved regulatory decision."
        )
    if flags:
        st.caption("Guardrail flags: " + " · ".join(flags))


def render_triage_card(payload: dict[str, Any]) -> None:
    guardrail = payload["guardrails"]
    triage = guardrail.display_extraction
    with st.container(border=True):
        st.markdown("#### Structured triage")
        col_a, col_b = st.columns(2)
        with col_a:
            st.write("**Recommended urgency**")
            st.write(guardrail.final_urgency.replace("_", " "))
            st.write("**Root cause category**")
            st.write(triage.get("root_cause_category", "—"))
            st.write("**Routed to**")
            st.write(triage.get("routed_to", "—"))
        with col_b:
            harm = "Yes" if triage.get("clinical_harm_detected") else "No"
            st.write("**Clinical harm detected**")
            st.write(harm)
            st.write("**Device identified**")
            st.write(triage.get("device_identified") or "—")
            st.write("**Failure mode**")
            st.write(triage.get("failure_mode") or "—")

        if triage.get("clinical_harm_summary"):
            st.write("**Clinical harm summary**")
            st.write(triage["clinical_harm_summary"])

        if guardrail.original_urgency != guardrail.final_urgency:
            st.caption(
                f"Urgency changed by guardrails: {guardrail.original_urgency} → {guardrail.final_urgency}."
            )
        if guardrail.follow_up_action:
            st.warning(f"Required follow-up: **{guardrail.follow_up_action}**")

        st.write("**Verbatim evidence quote**")
        st.markdown(
            f"> {html.escape(guardrail.display_evidence_quote)}",
            unsafe_allow_html=False,
        )
        st.caption(
            "Grounding check: "
            + ("passed (quote found verbatim in the narrative)" if guardrail.grounding_passed else "FAILED")
        )

        st.write("**Reasoning trace**")
        st.write(triage.get("reasoning_trace") or "—")
        st.markdown(
            f'<span class="status-pill">{PENDING_STATUS}</span>',
            unsafe_allow_html=True,
        )


def render_recall(recall: dict[str, Any] | None, error: str | None) -> None:
    st.markdown("#### Recall cross-reference")
    if error:
        st.error(f"Recall lookup unavailable: {error}")
        return
    if not recall:
        st.info("Recall check not run.")
        return
    if recall.get("recall_found"):
        st.success(
            f"Matching device recall records: {recall.get('recall_count')} "
            f"(match confidence: {recall.get('match_confidence')}, basis: {recall.get('match_basis')})."
        )
        st.write(f"**Most recent status:** {recall.get('recall_status') or 'unknown'}")
        st.write(f"**Most recent date:** {recall.get('most_recent_recall_date') or 'unknown'}")
        st.write(f"**Most recent reason:** {recall.get('most_recent_recall_reason') or 'not stated'}")
    else:
        st.info(
            "No matching device recall found. This is an honest no-match result, not a "
            "clean bill of health."
        )
    st.caption(recall.get("note", ""))


def render_similar(similar: list[dict[str, Any]]) -> None:
    st.markdown("#### Similar cached events")
    st.metric("Similar cached reports", len(similar))
    if similar:
        st.dataframe(
            [
                {
                    "report": item["mdr_report_key"],
                    "device": item["brand_name"],
                    "event_type": item["event_type"],
                    "similarity": item["similarity"],
                    "why": item["reason"],
                }
                for item in similar
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("No sufficiently similar cached report found.")


def render_result(record: dict[str, Any], payload: dict[str, Any], source_label: str) -> None:
    guardrail = payload["guardrails"]
    st.caption(f"Result source: {source_label}")
    guardrail_banner(guardrail)

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("#### Source report")
        metadata = {
            "Report key": record.get("mdr_report_key"),
            "Submitter event type": record.get("event_type"),
            "Date received": record.get("date_received"),
            "Brand": record.get("brand_name"),
            "Generic name": record.get("generic_name"),
            "Manufacturer": record.get("manufacturer"),
            "Product code": record.get("product_code"),
            "UDI-DI": record.get("udi_di") or "not present",
            "Source query": record.get("source", {}).get("query"),
            "Retrieved at": record.get("source", {}).get("retrieved_at"),
        }
        st.table({key: str(value) for key, value in metadata.items()})
        st.markdown("#### Narrative (PII-redacted for display)")
        highlighted = highlight_quote(guardrail.display_narrative, guardrail.display_evidence_quote)
        st.markdown(f'<div class="narrative-box">{highlighted}</div>', unsafe_allow_html=True)
        st.caption(
            "The original narrative stays in the local cached demo data. Display copy and "
            "audit logs are redacted by the deterministic PII guardrail."
        )
        if record.get("edge_cases"):
            st.caption("Curator edge-case labels: " + ", ".join(record["edge_cases"]))

    with right:
        render_triage_card(payload)
        st.divider()
        render_recall(payload["recall"], payload["recall_error"])
        st.divider()
        render_similar(payload["similar"])
        st.divider()
        st.markdown("#### QA handover summary")
        st.text_area(
            "Copy-ready handover",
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


def render_analytics(demo_payloads: dict[str, Any], live_results: dict[str, Any]) -> None:
    st.markdown("## Analytics")
    merged = {**demo_payloads, **live_results}
    if not merged:
        st.info(
            "No processed results yet. Generate demo data with `python build_demo_results.py`, "
            "or run a report live."
        )
        return

    summary = summarise_payloads(merged.values())
    total = summary["total_reports"]
    guardrail_counts = summary["guardrail_status_counts"]
    st.caption(
        f"Computed from {total} processed reports (precomputed demo results plus any live "
        "runs in this session). No number on this tab is hand-typed."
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
        "Each processed report's extracted failure mode, with routing, harm, and guardrail outcome."
    )
    rows = [payload_to_row(payload) for payload in merged.values()]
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
        st.info(
            "No evaluation results yet. Run `python evaluate.py` with an LLM API key, then "
            "reload this tab."
        )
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
    st.markdown("## About this prototype")
    st.markdown(
        """
        **Decision support, not a medical device.** This tool drafts a triage summary for a
        qualified human. It does not diagnose, treat, or submit a regulatory report. Every
        output is locked to `PENDING_QA_SPECIALIST_APPROVAL`.

        **Demo mode.** The app ships with precomputed pipeline output for the cached reports
        (`data/demo_results.json`), so it works with no LLM key and no API quota. A "Run live"
        control calls the model only when a key is configured.

        **Data.** Real public reports from the openFDA MAUDE device event API, with a small
        curated cache and an optional live-fetch path. Recall cross-reference uses the openFDA
        device recall API. Device recall records do **not** expose a Class I/II/III
        `classification` field, so this tool never invents one.

        **Why US MAUDE for an Irish distributor?** MAUDE is a real, public, high-quality proxy
        for the free-text incident narratives that HPRA (Ireland), MHRA (UK), and EUDAMED
        workflows also depend on. The pipeline is data-source-agnostic: device identification,
        failure mode, clinical outcome, and seriousness map cleanly to EU vigilance concepts.
        A production version would ingest HPRA/MHRA/EUDAMED and internal complaint data. The
        guardrails and human-in-the-loop model are the parts that transfer.

        **Responsible AI posture.** Verbatim grounding, calibrated abstention, a deterministic
        fail-safe safety override, PII redaction, prompt-injection awareness, and a hard human
        approval lock. The EU AI Act treats clinical decision support as high-risk; this
        prototype is deliberately decision support with human oversight and an audit trail.

        **Limitations.** The safety override is a net, not a clinician: it can miss paraphrased
        harm and can be fooled by negations or false positives. PII detection is pattern-based.
        The evaluation set is small and hand-labelled for demonstration, not a regulatory
        validation.
        """
    )


def main() -> None:
    sample_events = get_sample_events()
    demo_serialized = get_demo_results()

    if "demo_payloads" not in st.session_state:
        st.session_state.demo_payloads = {
            key: payload_from_dict(value) for key, value in demo_serialized.items()
        }
    if "live_events" not in st.session_state:
        st.session_state.live_events = []
    if "results" not in st.session_state:
        st.session_state.results = {}
    if "llm_runs" not in st.session_state:
        st.session_state.llm_runs = 0
    if "selected_key" not in st.session_state:
        st.session_state.selected_key = None

    key_available = has_llm_key()
    all_events = list(st.session_state.live_events) + list(sample_events)
    keys = [event.get("mdr_report_key") for event in all_events]
    by_key = {event.get("mdr_report_key"): event for event in all_events}

    st.title("MAUDE Triage Agent")
    st.caption(
        "Device-failure triage for real openFDA adverse-event reports: failure → root cause → "
        "owning team → recall cross-reference → similar events → urgency/harm → human handover."
    )

    st.markdown(
        """
        <div class="trust-hero">
          <div class="trust-eyebrow">DEVICE-FAILURE TRIAGE</div>
          <div class="trust-title">From a messy adverse-event report to a reviewable handover.</div>
          <div class="trust-copy">
            Each report moves through device failure → root cause → owning team → recall
            cross-reference → similar events → urgency and harm → human handover. A
            deterministic safety layer grounds every claim, abstains on thin reports, and
            stops at a QA specialist; that responsible-AI pillar is what makes the triage
            trustworthy.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pillar_a, pillar_b, pillar_c, pillar_d = st.columns(4)
    with pillar_a:
        st.markdown(
            '<div class="trust-pillar"><b>Grounded</b><br>No quote, no claim.</div>',
            unsafe_allow_html=True,
        )
    with pillar_b:
        st.markdown(
            '<div class="trust-pillar"><b>Fail-safe</b><br>High-risk terms raise urgency.</div>',
            unsafe_allow_html=True,
        )
    with pillar_c:
        st.markdown(
            '<div class="trust-pillar"><b>Abstains</b><br>Thin reports say so.</div>',
            unsafe_allow_html=True,
        )
    with pillar_d:
        st.markdown(
            '<div class="trust-pillar"><b>Human-owned</b><br>PENDING_QA_SPECIALIST_APPROVAL.</div>',
            unsafe_allow_html=True,
        )

    with st.sidebar:
        st.header("Input")
        if key_available:
            st.success("Live mode available (LLM key detected).")
        else:
            st.info("Demo mode: precomputed results, no API key needed.")
        if not demo_serialized:
            st.warning(
                "`data/demo_results.json` is missing. Run `python build_demo_results.py` to "
                "generate the no-key demo."
            )

        if not all_events:
            st.error("No cached reports found. Run `python data_loader.py` to build the cache.")
            selected_key = None
        else:
            if st.session_state.selected_key not in keys:
                st.session_state.selected_key = keys[0]
            selected_key = st.selectbox(
                "Choose a real cached report",
                options=keys,
                index=keys.index(st.session_state.selected_key),
                format_func=lambda key: (
                    f"{key} · {by_key[key].get('brand_name', 'unknown')[:34]} · "
                    f"{by_key[key].get('event_type', '')}"
                ),
            )
            st.session_state.selected_key = selected_key

        if key_available:
            if st.button("Fetch a random live report", width="stretch"):
                with st.spinner("Fetching one live MAUDE record from openFDA..."):
                    try:
                        live = fetch_live_event()
                    except Exception as exc:  # network/API errors are shown, not hidden
                        st.error(f"Live fetch failed: {exc}")
                    else:
                        existing = [
                            e for e in all_events if e.get("mdr_report_key") == live["mdr_report_key"]
                        ]
                        if existing:
                            st.session_state.selected_key = live["mdr_report_key"]
                        else:
                            st.session_state.live_events.append(live)
                            st.session_state.selected_key = live["mdr_report_key"]
                        st.rerun()
        else:
            st.button("Fetch a random live report", disabled=True, width="stretch")
            st.caption("Live fetch is disabled in demo mode. Set an LLM key to enable it.")

        st.divider()
        st.subheader("Session limits")
        st.progress(min(st.session_state.llm_runs / MAX_LLM_RUNS, 1.0))
        st.caption(f"{st.session_state.llm_runs} / {MAX_LLM_RUNS} live LLM runs used this session.")
        st.caption("Precomputed demo results are free to view and do not use the counter.")

        st.divider()
        st.subheader("Configuration")
        if key_available:
            st.caption("LLM key detected.")
        else:
            st.caption("No LLM key. The app stays in demo mode and will not error.")
        if os.getenv("OPENFDA_API_KEY"):
            st.caption("openFDA key detected (higher live-fetch quota).")
        else:
            st.caption("No openFDA key: live fetch quota is lower.")
        st.caption(f"Model: {os.getenv('GEMINI_MODEL', 'gemini-3.5-flash-lite')}")
        st.caption(f"Precomputed demo results: {len(demo_serialized)}")

        st.divider()
        st.caption(
            "Decision support only. Every output is PENDING_QA_SPECIALIST_APPROVAL. "
            "No regulatory submission is made."
        )

    triage_tab, analytics_tab, evaluation_tab, about_tab = st.tabs(
        ["Triage", "Analytics", "Evaluation", "About"]
    )

    with triage_tab:
        if not selected_key:
            st.info("Select a report to begin.")
        else:
            record = by_key[selected_key]
            live_payload = st.session_state.results.get(selected_key)
            demo_payload = st.session_state.demo_payloads.get(selected_key)
            payload = live_payload or demo_payload
            limit_reached = st.session_state.llm_runs >= MAX_LLM_RUNS

            action_col, note_col = st.columns([1, 3])
            with action_col:
                if key_available:
                    label = "Run live (1 LLM call)" if not live_payload else "Re-run live (1 LLM call)"
                    run_clicked = st.button(
                        label,
                        type="primary",
                        disabled=limit_reached,
                        width="stretch",
                    )
                else:
                    run_clicked = st.button(
                        "Run live",
                        type="primary",
                        disabled=True,
                        width="stretch",
                    )
            with note_col:
                if live_payload:
                    st.caption(
                        "Showing a live result from this session. Re-running spends one LLM call."
                    )
                elif demo_payload:
                    st.caption(
                        "Showing the precomputed demo result. Demo mode needs no API key."
                    )
                elif not key_available:
                    st.caption(
                        "No precomputed result for this report. Demo mode cannot run the model."
                    )
                elif limit_reached:
                    st.caption("Session rate limit reached. Restart the app to reset the demo counter.")
                else:
                    st.caption(
                        "Runs one structured LLM extraction, then the deterministic guardrails, "
                        "recall lookup, and similar-event search."
                    )

            if run_clicked and not limit_reached and key_available:
                st.session_state.llm_runs += 1
                with st.spinner("Running extraction, guardrails, recall lookup, and clustering..."):
                    try:
                        payload = run_pipeline(record, all_events)
                    except LLMConfigurationError as exc:
                        st.error(str(exc))
                    except LLMExtractionError as exc:
                        st.error(f"LLM extraction failed: {exc}")
                    except Exception as exc:  # keep the demo alive and explicit
                        st.error(f"Triage failed: {exc}")
                    else:
                        st.session_state.results[selected_key] = payload
                        st.rerun()

            live_payload = st.session_state.results.get(selected_key)
            demo_payload = st.session_state.demo_payloads.get(selected_key)
            payload = live_payload or demo_payload
            if payload:
                source_label = "Live run (this session)" if live_payload else "Precomputed demo result"
                render_result(record, payload, source_label)
            elif not demo_serialized and not key_available:
                st.info(
                    "No precomputed demo results are available and no LLM key is configured. "
                    "Run `python build_demo_results.py` to create the no-key demo."
                )
            elif not key_available:
                st.info(
                    "No precomputed result exists for this report. Demo mode cannot run the model; "
                    "set an LLM key and use **Run live** to triage it."
                )
            else:
                st.info(
                    "No triage result yet for this report. Click **Run live** to see the "
                    "guardrail banner, structured card, recall result, similar-event count, "
                    "and QA handover."
                )

    with analytics_tab:
        render_analytics(st.session_state.demo_payloads, st.session_state.results)

    with evaluation_tab:
        render_evaluation()

    with about_tab:
        render_about()


if __name__ == "__main__":
    main()
