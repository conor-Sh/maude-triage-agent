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
