"""Smoke tests for the RubricGuard UI.

Covers render_report, the JSON/CSV exports, fix ordering, demo mode (no API
key) and the main check flow. parse and pipeline are replaced with fakes
so these tests do not depend on teammates' LLM code.
"""

from __future__ import annotations

import csv
import inspect
import io
import sys
import types
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from schemas import Report  # noqa: E402
from ui_components import (  # noqa: E402
    CSV_COLUMNS,
    coverage,
    report_to_csv,
    report_to_json,
    sort_fixes,
)

APP_PATH = str(REPO_ROOT / "app.py")
API_KEY_VARS = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"]


def make_report() -> Report:
    """Fixture report: mixed priorities, statuses and verification states.

    Listed out of rubric order on purpose so sorting is actually tested.
    """
    from schemas import Criterion, Report, Rubric, Verdict

    criteria = [
        Criterion(id="c1", text="States the problem clearly", category="content", priority="must"),
        Criterion(id="c2", text="Uses the required headings", category="format", priority="should"),
        Criterion(id="c3", text="Adds unit tests", category="technical", priority="nice"),
        Criterion(id="c4", text="Handles empty input", category="technical", priority="must"),
        Criterion(id="c5", text="Submits by the deadline", category="submission", priority="should"),
        Criterion(id="c6", text="Cites at least three sources", category="content", priority="must"),
        Criterion(id="c7", text="Includes a conclusion", category="content", priority="should"),
    ]
    verdicts = [
        Verdict(criterion_id="c1", status="met", evidence="The problem is X.",
                evidence_verified=True, reason="Clearly stated.", fix=None),
        Verdict(criterion_id="c2", status="partial", evidence="## Intro",
                evidence_verified=False, reason="Only one heading.", fix="Add Method and Results."),
        Verdict(criterion_id="c3", status="missing", evidence=None,
                evidence_verified=False, reason="No tests found.", fix="Add pytest tests."),
        Verdict(criterion_id="c4", status="partial", evidence="if not x: return",
                evidence_verified=True, reason="Only one branch.", fix="Handle the None case."),
        Verdict(criterion_id="c5", status="met", evidence="Submitted 2026-01-10.",
                evidence_verified=False, reason="Date is present.", fix=None),
        Verdict(criterion_id="c6", status="missing", evidence=None,
                evidence_verified=False, reason="No citations.", fix="Add three citations."),
    ]
    rubric = Rubric(title="Sample assignment", criteria=criteria)
    # c7 has no verdict, so it is treated as missing by the UI.
    return Report(rubric=rubric, verdicts=verdicts, met=2, partial=2, missing=3)


def _clear_api_keys(monkeypatch) -> None:
    for name in API_KEY_VARS:
        monkeypatch.delenv(name, raising=False)


def _all_error_text(at: AppTest) -> list[str]:
    return [e.value for e in at.error]


def _all_text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [e.value for e in at.error] + [i.value for i in at.info]
    parts += [w.value for w in at.warning] + [s.value for s in at.success]
    return "\n".join(str(p) for p in parts)


# ---------------------------------------------------------------- pure helpers

def test_coverage_formula_matches_contract():
    report = make_report()
    # (met 2 + 0.5 * partial 2) / total 7
    assert coverage(report) == pytest.approx(3 / 7)


def test_fixes_sorted_by_priority_then_missing_before_partial():
    ids = [criterion.id for criterion, _ in sort_fixes(make_report())]
    # must: c6 missing, c4 partial; should: c7 missing (no verdict), c2 partial; nice: c3 missing
    assert ids == ["c6", "c4", "c7", "c2", "c3"]


def test_fixes_exclude_met_items():
    fixes = sort_fixes(make_report())
    assert all(verdict.status != "met" for _, verdict in fixes)


def test_json_export_round_trips_into_report():
    report = make_report()
    parsed = Report.model_validate_json(report_to_json(report))
    assert parsed == report


def test_csv_has_one_row_per_criterion_and_required_columns():
    report = make_report()
    rows = list(csv.DictReader(io.StringIO(report_to_csv(report))))
    assert len(rows) == len(report.rubric.criteria)
    assert list(rows[0].keys()) == CSV_COLUMNS
    for required in ["status", "evidence", "reason", "fix"]:
        assert required in CSV_COLUMNS
    by_id = {row["criterion_id"]: row for row in rows}
    assert by_id["c5"]["evidence_verified"] == "False"
    assert by_id["c3"]["status"] == "missing"
    assert by_id["c3"]["fix"] == "Add pytest tests."
    assert by_id["c7"]["status"] == "missing"  # no verdict -> missing


# ------------------------------------------------------------ render_report

def _script_render_report() -> str:
    header = (
        f"import sys\nsys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from schemas import Criterion, Report, Rubric, Verdict\n"
        "from ui_components import render_report\n"
    )
    return header + inspect.getsource(make_report) + "\nrender_report(make_report())\n"


def test_render_report_renders_without_crashing():
    at = AppTest.from_string(_script_render_report()).run()
    assert not at.exception
    assert len(at.metric) == 3
    assert [m.label for m in at.metric] == ["Met", "Partial", "Missing"]
    assert len(at.expander) == len(make_report().rubric.criteria)


def test_render_report_flags_unverified_evidence():
    at = AppTest.from_string(_script_render_report()).run()
    assert not at.exception
    warnings = [w.value for w in at.warning]
    # c2 (partial), c5 (met) and c6 (missing) are not verified
    assert sum("NOT verified" in w for w in warnings) >= 2
    assert any("⚠ unverified" in e.label for e in at.expander)


# ------------------------------------------------------- demo / sample mode

def test_demo_mode_without_api_key_and_no_sample(tmp_path, monkeypatch):
    _clear_api_keys(monkeypatch)
    monkeypatch.chdir(tmp_path)  # no samples/ here
    at = AppTest.from_file(APP_PATH).run()
    at.button(key="demo_button").click().run()
    assert not at.exception
    assert "not available yet" in _all_text(at)


def test_demo_mode_loads_sample_without_api_key(tmp_path, monkeypatch):
    _clear_api_keys(monkeypatch)
    samples = tmp_path / "samples"
    samples.mkdir()
    (samples / "cached_report.json").write_text(report_to_json(make_report()), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    at = AppTest.from_file(APP_PATH).run()
    at.button(key="demo_button").click().run()
    assert not at.exception
    assert len(at.metric) == 3
    assert "demo" in _all_text(at).lower()


def test_demo_mode_bad_sample_shows_friendly_error(tmp_path, monkeypatch):
    _clear_api_keys(monkeypatch)
    samples = tmp_path / "samples"
    samples.mkdir()
    (samples / "cached_report.json").write_text("{not json", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    at = AppTest.from_file(APP_PATH).run()
    at.button(key="demo_button").click().run()
    assert not at.exception
    assert any("could not be read" in e for e in _all_error_text(at))
    assert "Traceback" not in _all_text(at)


# --------------------------------------------------------- check flow

def _install_fakes(monkeypatch, run_impl, extract_impl=None):
    """Replace parse and pipeline with fakes so no real LLM code runs."""
    parse_mod = types.ModuleType("parse")
    parse_mod.extract_text = extract_impl or (lambda f: "file text")
    pipeline_mod = types.ModuleType("pipeline")
    pipeline_mod.run = run_impl
    monkeypatch.setitem(sys.modules, "parse", parse_mod)
    monkeypatch.setitem(sys.modules, "pipeline", pipeline_mod)


def _set_pasted(at: AppTest, brief: str, submission: str) -> None:
    at.radio(key="brief_mode").set_value("Paste text")
    at.radio(key="submission_mode").set_value("Paste text")
    at.run()
    at.text_area(key="brief_text").set_value(brief)
    at.text_area(key="submission_text").set_value(submission)


def test_empty_inputs_show_validation_and_skip_pipeline(monkeypatch):
    _clear_api_keys(monkeypatch)
    calls = []
    _install_fakes(monkeypatch, lambda b, s: calls.append((b, s)) or make_report())

    at = AppTest.from_file(APP_PATH).run()
    at.button(key="check_button").click().run()
    assert not at.exception
    errors = _all_error_text(at)
    assert any("assignment brief" in e for e in errors)
    assert any("student submission" in e for e in errors)
    assert calls == []


def test_successful_check_renders_report(monkeypatch):
    _clear_api_keys(monkeypatch)
    calls = []

    def fake_run(brief, submission):
        calls.append((brief, submission))
        return make_report()

    _install_fakes(monkeypatch, fake_run)

    at = AppTest.from_file(APP_PATH).run()
    _set_pasted(at, "  Brief text  ", "Submission text")
    at.button(key="check_button").click().run()
    assert not at.exception
    assert calls == [("Brief text", "Submission text")]
    assert len(at.metric) == 3


def test_pipeline_failure_is_friendly_and_leaks_nothing(monkeypatch):
    _clear_api_keys(monkeypatch)

    def boom(brief, submission):
        raise RuntimeError("auth failed for key sk-SECRET-123")

    _install_fakes(monkeypatch, boom)

    at = AppTest.from_file(APP_PATH).run()
    _set_pasted(at, "brief", "submission")
    at.button(key="check_button").click().run()
    assert not at.exception
    errors = _all_error_text(at)
    assert any("Something went wrong" in e for e in errors)
    combined = _all_text(at)
    assert "sk-SECRET" not in combined
    assert "Traceback" not in combined


def test_pasted_text_skips_extraction_and_uploads_use_parse(monkeypatch):
    import app as app_module

    calls = []

    def fake_extract(file):
        calls.append(file)
        return "extracted"

    parse_mod = types.ModuleType("parse")
    parse_mod.extract_text = fake_extract

    assert app_module._to_text("  pasted  ", parse_mod) == "pasted"
    assert calls == []  # pasted text never goes through parse

    upload = object()
    assert app_module._to_text(upload, parse_mod) == "extracted"
    assert calls == [upload]
