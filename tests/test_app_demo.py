"""Contract tests for the demo-only Streamlit app.

These lock the presentation decisions that make the app an honest demo: no live
controls, plain-language safety banner, and no production-looking status text.
"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


def _run_app(report_key: str | None = None) -> AppTest:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    app.run()
    if report_key is not None:
        app.selectbox[0].set_value(report_key)
        app.run()
    return app


def _all_text(app: AppTest) -> str:
    values: list[str] = []
    for attribute in (
        "markdown",
        "caption",
        "warning",
        "success",
        "error",
        "info",
        "text_area",
    ):
        for element in getattr(app, attribute):
            values.append(str(getattr(element, "value", "")))
    return "\n".join(values)


def test_app_has_no_live_run_controls():
    app = _run_app()
    assert not app.exception
    assert app.button == []
    assert "Run live" not in _all_text(app)
    assert "Fetch a random live report" not in _all_text(app)


def test_app_never_shows_the_old_production_status():
    app = _run_app("10")
    assert not app.exception
    text = _all_text(app)
    assert "PENDING_QA_SPECIALIST_APPROVAL" not in text
    assert "already at maximum" not in text


def test_banner_names_the_matched_phrases():
    app = _run_app("10")
    warnings = " ".join(item.value for item in app.warning)
    assert "'sent to hospital'" in warnings
    assert "'broken arm'" in warnings


def test_no_urgent_terms_uses_plain_language():
    app = _run_app("10044076")
    successes = " ".join(item.value for item in app.success)
    assert "No urgent safety terms matched" in successes


def test_safety_checklist_items_survive_the_display_cap():
    thin = _all_text(_run_app("10000600"))
    assert "Request hospital follow-up for the missing details." in thin

    override = _all_text(_run_app("10001395"))
    assert "Treat as urgent" in override
    assert "Request hospital follow-up for the missing details." in override


def test_demo_opens_on_a_correction_case():
    app = _run_app()
    assert not app.exception
    assert app.selectbox[0].value == "10021422"
    text = _all_text(app)
    assert "From report" in text
    assert "Model" in text
    assert "Safety rule" in text
    assert "What the model corrected" in text
    assert "Filed as Malfunction" in text


def test_selector_marks_correction_cases():
    app = _run_app()
    labels = {label.split(" · ")[0]: label for label in app.selectbox[0].options}
    assert labels["10021422"].endswith("Correction")
    assert labels["10007263"].endswith("Correction")
    assert not labels["10000114"].endswith("Correction")
    assert not labels["10000077"].endswith("Correction")


def test_second_featured_correction_renders_its_reasoning():
    app = _run_app("10007263")
    assert not app.exception
    text = _all_text(app)
    assert "What the model corrected" in text
    assert "reassigned the root cause to User Setup Error" in text


def test_provenance_is_visible_without_a_safety_rule():
    app = _run_app("10000077")
    provenance = "\n".join(
        str(element.value)
        for element in app.markdown
        if '<div class="prov-grid' in str(element.value)
    )
    assert "From report" in provenance
    assert "Model" in provenance
    assert "Safety rule" not in provenance
    correction = [
        element
        for element in app.markdown
        if '<div class="correction-box"' in str(element.value)
    ]
    assert correction == []


def test_count_charts_do_not_truncate_category_labels():
    import app

    chart = app._count_bar_chart(
        {"Hardware_Software_Defect": 3, "Regulatory_Vigilance": 2}, "tableau10"
    )
    axis = chart.to_dict()["encoding"]["y"]["axis"]
    assert axis["labelLimit"] >= 200
    assert axis["labelOverlap"] is False


def _provenance_card(app: AppTest, kind: str) -> str:
    provenance = next(
        str(element.value)
        for element in app.markdown
        if '<div class="prov-grid' in str(element.value)
    )
    marker = f'<div class="prov-card {kind}">'
    start = provenance.index(marker)
    rest = provenance[start:]
    next_card = rest.find('<div class="prov-card ', len(marker))
    return rest if next_card < 0 else rest[:next_card]


def test_model_card_shows_model_routing_not_the_abstention_reroute():
    app = _run_app("10001395")
    assert not app.exception
    model_card = _provenance_card(app, "model")
    assert "Owning team" in model_card
    assert "Clinical Safety" in model_card
    assert "Regulatory Vigilance" not in model_card


def test_safety_card_shows_abstention_resulting_urgency():
    app = _run_app("10000600")
    assert not app.exception
    safety_card = _provenance_card(app, "safety")
    assert "Abstention" in safety_card
    assert "QA Investigation" in safety_card


def test_safety_card_omits_abstention_reroute_when_route_is_unchanged():
    app = _run_app("10000600")
    assert not app.exception
    safety_card = _provenance_card(app, "safety")
    assert "Abstention reroute" not in safety_card


def test_safety_card_shows_abstention_reroute_when_route_changes():
    app = _run_app("10001395")
    assert not app.exception
    safety_card = _provenance_card(app, "safety")
    assert "Abstention reroute" in safety_card
    assert "Regulatory Vigilance" in safety_card


def test_safety_card_shows_override_resulting_urgency():
    app = _run_app("10001384")
    assert not app.exception
    safety_card = _provenance_card(app, "safety")
    assert "Safety override" in safety_card
    assert "Urgent Vigilance Escalation" in safety_card
