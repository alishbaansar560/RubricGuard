"""Smoke tests for the RubricGuard UI.

Covers render_report, the JSON/CSV exports, fix ordering, demo mode (no API
key) and the main check flow. parse and pipeline are replaced with fakes
so these tests do not depend on teammates' LLM code.
"""

from __future__ import annotations
from typing import Optional
import csv
import inspect
import io
import re
import sys
import types
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import app as app_module  # noqa: E402
from schemas import Report, Verdict  # noqa: E402
from ui_components import (  # noqa: E402
    CSV_COLUMNS,
    category_summary,
    coverage,
    is_unverified_evidence,
    report_to_csv,
    report_to_json,
    report_to_markdown,
    sort_fixes,
)

APP_PATH = str(REPO_ROOT / "app.py")

API_KEY_VARS = [
    "GROQ_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
]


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
        Verdict(criterion_id="c7", status="missing", evidence=None,
                evidence_verified=False, reason="No conclusion found.",
                fix="Add a conclusion."),
    ]
    rubric = Rubric(title="Sample assignment", criteria=criteria)
    # c7 has no verdict, so it is treated as missing by the UI.
    return Report(rubric=rubric, verdicts=verdicts, met=2, partial=2, missing=3)


def _clear_api_keys(monkeypatch) -> None:
    for name in API_KEY_VARS:
        monkeypatch.delenv(name, raising=False)


def _all_error_text(at: AppTest) -> list[str]:
    return [e.value for e in at.error]


def _top_unverified_banners(at: AppTest) -> list[str]:
    """Texts of the top-level unverified banner (our HTML warning banner)."""
    return [
        m.value for m in at.markdown
        if "rg-banner-warning" in m.value and "unverified evidence" in m.value
    ]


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
    texts = [m.value for m in at.markdown]
    # c2 (partial) and c5 (met) have unverified quotes; c6 has no quote at all.
    assert sum("Evidence NOT verified" in t for t in texts) == 2
    assert any("⚠ unverified" in e.label for e in at.expander)


def _script_for(report: Report) -> str:
    """Render an arbitrary report, embedded as JSON, in a fresh AppTest script."""
    header = (
        f"import sys\nsys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from schemas import Report\n"
        "from ui_components import render_report\n"
    )
    return header + f"render_report(Report.model_validate_json({report_to_json(report)!r}))\n"


def _all_verified(report: Report) -> Report:
    """Copy of a report where every quote is marked verified."""
    verdicts = [v.model_copy(update={"evidence_verified": True}) for v in report.verdicts]
    return report.model_copy(update={"verdicts": verdicts})


def _id_of(expander) -> str:
    """Criterion id from an expander label such as '❌ c3 · [NICE] Adds unit tests'."""
    match = re.search(r"\b(c\d+) · ", expander.label)
    assert match, f"no criterion id in label {expander.label!r}"
    return match.group(1)


def _expander_for(at: AppTest, criterion_id: str):
    matches = [e for e in at.expander if _id_of(e) == criterion_id]
    assert len(matches) == 1, f"expected one expander for {criterion_id}"
    return matches[0]


def test_top_level_unverified_banner_counts_met_and_partial_only():
    at = AppTest.from_string(_script_for(make_report())).run()
    assert not at.exception
    banners = _top_unverified_banners(at)
    # c2 (partial) and c5 (met) are unverified; c3/c6/c7 are missing and must not count.
    assert len(banners) == 1
    assert "2 requirements have unverified evidence" in banners[0]
    assert 'class="rg-banner rg-banner-warning"' in banners[0]


def test_no_top_level_banner_when_all_quotes_verified():
    at = AppTest.from_string(_script_for(_all_verified(make_report()))).run()
    assert not at.exception
    assert not _top_unverified_banners(at)
    assert not any("⚠ unverified" in e.label for e in at.expander)


def test_missing_verdict_without_evidence_has_no_unverified_warning():
    at = AppTest.from_string(_script_for(make_report())).run()
    c3 = _expander_for(at, "c3")  # missing, evidence=None
    assert "unverified" not in c3.label
    assert c3.proto.expanded is False


def test_unverified_met_and_partial_are_auto_expanded():
    at = AppTest.from_string(_script_for(make_report())).run()
    c2 = _expander_for(at, "c2")  # partial, unverified
    c5 = _expander_for(at, "c5")  # met, unverified
    c1 = _expander_for(at, "c1")  # met, verified
    assert "unverified evidence" in c2.label and c2.proto.expanded is True
    assert "unverified evidence" in c5.label and c5.proto.expanded is True
    assert c1.proto.expanded is False


def test_expander_labels_carry_priority_tags():
    at = AppTest.from_string(_script_for(make_report())).run()
    assert "[MUST]" in _expander_for(at, "c1").label
    assert "[SHOULD]" in _expander_for(at, "c2").label
    assert "[NICE]" in _expander_for(at, "c3").label


def test_prioritized_fixes_are_numbered_with_semantic_pills():
    at = AppTest.from_string(_script_for(make_report())).run()
    rows = [m.value for m in at.markdown if 'class="rg-fix' in m.value]
    assert len(rows) == 5
    # Sorted order from sort_fixes: c6 (must missing), c4 (must partial), c7, c2, c3.
    titles = [re.search(r'rg-fix-title">([^<]*)<', row).group(1) for row in rows]
    assert titles == [
        "Cites at least three sources",
        "Handles empty input",
        "Includes a conclusion",
        "Uses the required headings",
        "Adds unit tests",
    ]
    assert 'rg-pill-must">MUST<' in rows[0]
    assert 'rg-pill-missing">Missing<' in rows[0]
    assert 'rg-pill-partial">Partial<' in rows[1]
    assert 'rg-pill-nice">NICE<' in rows[4]
    assert 'rg-fix-num">1.<' in rows[0] and 'rg-fix-num">5.<' in rows[4]
    # Each row has its checkbox inline, so there is one per fix.
    assert len(at.checkbox) == 5
    # Streamlit's coloured-background markdown badges are gone.
    assert not any(":red-background[" in m.value or ":orange-background[" in m.value for m in at.markdown)


def test_requirement_filter_narrows_the_list():
    at = AppTest.from_string(_script_for(make_report())).run()
    assert len(at.expander) == 7
    at.radio(key="requirement_filter").set_value("Missing").run()
    assert sorted(_id_of(e) for e in at.expander) == ["c3", "c6", "c7"]
    at.radio(key="requirement_filter").set_value("Unverified").run()
    assert len(at.expander) == 2
    at.radio(key="requirement_filter").set_value("Met").run()
    assert len(at.expander) == 2


def test_empty_filter_result_shows_caption():
    at = AppTest.from_string(_script_for(_all_verified(make_report()))).run()
    at.radio(key="requirement_filter").set_value("Unverified").run()
    assert len(at.expander) == 0
    assert any("No requirements match" in c.value for c in at.caption)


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


def test_demo_banner_is_info_and_clear_report_dismisses_it(tmp_path, monkeypatch):
    _clear_api_keys(monkeypatch)
    samples = tmp_path / "samples"
    samples.mkdir()
    (samples / "cached_report.json").write_text(report_to_json(make_report()), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    at = AppTest.from_file(APP_PATH).run()
    at.button(key="demo_button").click().run()
    assert any("Viewing cached demo report — no API key needed." in m.value for m in at.markdown)
    assert len(at.metric) == 3

    at.button(key="clear_report_button").click().run()
    assert not at.exception
    assert len(at.metric) == 0
    assert not any("demo report" in m.value for m in at.markdown)


def test_clear_report_button_absent_without_report(tmp_path, monkeypatch):
    _clear_api_keys(monkeypatch)
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(APP_PATH).run()
    assert not any(b.key == "clear_report_button" for b in at.button)


def test_failed_validation_clears_stale_demo_report(tmp_path, monkeypatch):
    _clear_api_keys(monkeypatch)
    samples = tmp_path / "samples"
    samples.mkdir()
    (samples / "cached_report.json").write_text(report_to_json(make_report()), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, lambda b, s: make_report())

    at = AppTest.from_file(APP_PATH).run()
    at.button(key="demo_button").click().run()
    assert len(at.metric) == 3

    # Empty inputs: validation fails, so the demo report must not linger.
    at.button(key="check_button").click().run()
    assert not at.exception
    assert any("assignment brief" in e for e in _all_error_text(at))
    assert len(at.metric) == 0
    assert not any("demo report" in m.value for m in at.markdown)


def test_pipeline_error_clears_stale_demo_report(tmp_path, monkeypatch):
    _clear_api_keys(monkeypatch)
    samples = tmp_path / "samples"
    samples.mkdir()
    (samples / "cached_report.json").write_text(report_to_json(make_report()), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    def boom(brief, submission):
        raise RuntimeError("network down")

    _install_fakes(monkeypatch, boom)

    at = AppTest.from_file(APP_PATH).run()
    at.button(key="demo_button").click().run()
    _set_pasted(at, "brief", "submission")
    at.button(key="check_button").click().run()
    assert not at.exception
    assert any("Something went wrong" in e for e in _all_error_text(at))
    assert len(at.metric) == 0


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


# ------------------------------------------------------ theme and header

def _css_text(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown if "<style>" in m.value)


def test_default_theme_is_light():
    at = AppTest.from_file(APP_PATH).run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "Light"
    css = _css_text(at)
    assert "--rg-bg: #FFFFFF" in css
    assert "--rg-primary: #2563EB" in css
    assert "prefers-color-scheme" not in css


def test_switching_theme_to_dark_and_system():
    at = AppTest.from_file(APP_PATH).run()

    at.button(key="theme_dark").click().run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "Dark"
    dark_css = _css_text(at)
    assert "--rg-bg: #0F172A" in dark_css
    assert "--rg-bg: #FFFFFF" not in dark_css

    at.button(key="theme_system").click().run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "System"
    system_css = _css_text(at)
    # Light variables are the default; Dark applies inside prefers-color-scheme.
    assert "--rg-bg: #FFFFFF" in system_css
    assert "@media (prefers-color-scheme: dark)" in system_css
    assert system_css.index("prefers-color-scheme") < system_css.index("--rg-bg: #0F172A")


def test_theme_css_hides_deploy_button_and_styles_primary_button():
    css = app_module._theme_css("Light")
    assert "stAppDeployButton" in css and "display: none" in css
    assert ".st-key-check_button button" in css
    assert "max-width: 980px" in css


def test_header_shows_title_subtitle_and_coverage_pill():
    at = AppTest.from_file(APP_PATH).run()
    text = _all_text(at)
    assert "RubricGuard" in text
    assert "Requirement coverage — not a final grade" in text
    assert at.session_state["theme_mode"] == "Light"


# ------------------------------------------------- inputs and explainer

def test_upload_helper_caption_is_shown_by_default():
    at = AppTest.from_file(APP_PATH).run()
    expected = (
        "Supported: .pdf (text-based only), .txt, .md, .py — "
        "for scanned PDFs, switch to Paste text."
    )
    assert any(c.value == expected for c in at.caption)


def test_verification_explainer_is_collapsed_and_present():
    at = AppTest.from_file(APP_PATH).run()
    explainer = [e for e in at.expander if e.label == "How RubricGuard verifies quotes"]
    assert len(explainer) == 1
    assert explainer[0].proto.expanded is False


def test_text_stats_wording():
    assert app_module.text_stats("") == "0 words · 0 characters"
    assert app_module.text_stats("one two three") == "3 words · 13 characters"
    assert app_module.text_stats("x") == "1 word · 1 character"


def test_paste_mode_shows_live_word_and_character_counts(monkeypatch):
    _clear_api_keys(monkeypatch)
    _install_fakes(monkeypatch, lambda b, s: make_report())

    at = AppTest.from_file(APP_PATH).run()
    at.radio(key="brief_mode").set_value("Paste text").run()
    at.radio(key="submission_mode").set_value("Paste text").run()
    at.text_area(key="brief_text").set_value("one two three").run()
    assert not at.exception
    assert any(c.value == "3 words · 13 characters" for c in at.caption)
    assert any(c.value == "0 words · 0 characters" for c in at.caption)


# ------------------------------------------------- unverified logic
def _verdict(status: str, evidence: Optional[str], verified: bool) -> Verdict:

    return Verdict(
        criterion_id="x", status=status, evidence=evidence,
        evidence_verified=verified, reason="r", fix=None,
    )


def test_is_unverified_evidence_cases():
    # Unverified met and partial verdicts count.
    assert is_unverified_evidence(_verdict("met", "quote", False)) is True
    assert is_unverified_evidence(_verdict("partial", "quote", False)) is True

    # The schema clears quotes on missing verdicts, so build this state
    # directly: a downgraded missing verdict that still carries a quote.
    downgraded = _verdict("missing", None, False).model_copy(
        update={"evidence": "quoted text"}
    )
    assert is_unverified_evidence(downgraded) is True

    # Normal missing verdicts, with no quote or a blank one, do not count.
    assert is_unverified_evidence(_verdict("missing", None, False)) is False
    assert is_unverified_evidence(_verdict("missing", "   ", False)) is False

    # Verified quotes never count.
    assert is_unverified_evidence(_verdict("met", "quote", True)) is False


def test_filter_options_show_exact_counts():
    at = AppTest.from_string(_script_for(make_report())).run()
    options = list(at.radio(key="requirement_filter").options)
    assert options == ["All (7)", "Missing (3)", "Partial (2)", "Met (2)", "Unverified (2)"]


def test_expand_all_toggle_opens_every_requirement():
    at = AppTest.from_string(_script_for(make_report())).run()
    assert _expander_for(at, "c3").proto.expanded is False
    at.toggle(key="expand_all_requirements").set_value(True).run()
    assert len(at.expander) == 7
    assert all(e.proto.expanded for e in at.expander)


def test_metric_cards_show_sublabels_and_coverage_bar():
    at = AppTest.from_string(_script_for(make_report())).run()
    captions = [c.value for c in at.caption]
    assert "2 of 7 met" in captions
    assert "2 of 7 partial" in captions
    assert "3 of 7 missing" in captions
    assert any("Requirement coverage: 43%" in p.proto.text for p in at.get("progress"))


# ------------------------------------------------- category summary

def test_category_summary_counts():
    summary = category_summary(make_report())
    # content: c1 met, c6 missing, c7 has no verdict (missing) -> 1 of 3
    # format: c2 partial -> 0 of 1; technical: c3 missing, c4 partial -> 0 of 2
    # submission: c5 met -> 1 of 1
    assert summary == {
        "content": (1, 3),
        "format": (0, 1),
        "technical": (0, 2),
        "submission": (1, 1),
    }


def test_category_strip_is_rendered():
    at = AppTest.from_string(_script_for(make_report())).run()
    strips = [m.value for m in at.markdown if "met" in m.value and "**Content:**" in m.value]
    assert len(strips) == 1
    assert "**Content:** 1/3 met" in strips[0]
    assert "**Format:** 0/1 met" in strips[0]


# ------------------------------------------------- markdown checklist

def test_report_to_markdown_format_and_checklist_items():
    md = report_to_markdown(make_report())
    lines = md.splitlines()
    assert lines[0] == "# RubricGuard checklist: Sample assignment"
    assert "Requirement coverage, not a final grade." in md
    assert "- Met: 2 of 7" in md
    assert "- Partial: 2 of 7" in md
    assert "- Missing: 3 of 7" in md
    assert "- Requirement coverage: 43%" in md
    checklist = [line for line in lines if line.startswith("- [ ] ")]
    assert len(checklist) == 5
    # Same order as the prioritized fixes on screen.
    assert checklist[0].startswith("- [ ] [MUST] Cites at least three sources")
    assert checklist[1].startswith("- [ ] [MUST] Handles empty input")
    assert "Add three citations." in checklist[0]
    assert "| c3 | NICE | Technical | Missing | No | Adds unit tests |" in md
    assert md.endswith("\n")


def test_report_to_markdown_with_nothing_outstanding_and_escaped_cells():
    from schemas import Criterion, Rubric

    criterion = Criterion(id="z1", text="Has A | B", category="format", priority="should")
    report = Report(
        rubric=Rubric(title="Checklist", criteria=[criterion]).model_copy(update={"title": "  "}),
        verdicts=[_verdict("met", "ok", True).model_copy(update={"criterion_id": "z1"})],
        met=1, partial=0, missing=0,
    )
    md = report_to_markdown(report)
    assert "# RubricGuard checklist: Requirement coverage" in md
    assert "Nothing outstanding: every requirement is fully met." in md
    assert "- [ ]" not in md
    assert "Has A \\| B" in md


# ------------------------------------------- interactive fix checklist

def _progress_texts(at: AppTest) -> list[str]:
    return [p.proto.text for p in at.get("progress")]


def _run_pasted_check(monkeypatch) -> AppTest:
    _clear_api_keys(monkeypatch)
    _install_fakes(monkeypatch, lambda b, s: make_report())
    at = AppTest.from_file(APP_PATH).run()
    _set_pasted(at, "brief", "submission")
    at.button(key="check_button").click().run()
    assert not at.exception
    return at


def test_fix_checklist_tracks_state_and_progress(monkeypatch):
    at = _run_pasted_check(monkeypatch)
    assert len(at.checkbox) == 5
    assert all(cb.value is False for cb in at.checkbox)
    assert any("0 of 5 fixes addressed" in t for t in _progress_texts(at))

    at.checkbox[0].check().run()
    assert at.checkbox[0].value is True
    assert any("1 of 5 fixes addressed" in t for t in _progress_texts(at))

    at.checkbox[1].check().run()
    assert any("2 of 5 fixes addressed" in t for t in _progress_texts(at))

    at.checkbox[0].uncheck().run()
    assert any("1 of 5 fixes addressed" in t for t in _progress_texts(at))


def test_clear_report_resets_fix_checkboxes(monkeypatch):
    at = _run_pasted_check(monkeypatch)
    at.checkbox[0].check().run()
    assert at.checkbox[0].value is True

    at.button(key="clear_report_button").click().run()
    assert not at.exception
    assert len(at.checkbox) == 0
    assert not [k for k in at.session_state if str(k).startswith("fix_")]

    # Running the same check again starts with every fix unchecked.
    at.button(key="check_button").click().run()
    assert len(at.checkbox) == 5
    assert all(cb.value is False for cb in at.checkbox)


def test_download_checklist_button_sits_beside_json_and_csv(monkeypatch):
    at = _run_pasted_check(monkeypatch)
    labels = [b.proto.label for b in at.get("download_button")]
    assert labels == ["Download JSON", "Download CSV", "Download Checklist (.md)"]


def test_brand_title_is_explicit_html_block():
    at = AppTest.from_file(APP_PATH).run()
    assert any('<div class="rg-brand-title">RubricGuard</div>' in m.value for m in at.markdown)


def test_theme_pills_are_buttons_and_active_pill_is_royal_blue():
    at = AppTest.from_file(APP_PATH).run()
    labels = [b.proto.label for b in at.button if b.key in ("theme_light", "theme_dark", "theme_system")]
    assert labels == ["☀️ Light", "🌙 Dark", "💻 System"]

    css = _css_text(at)
    assert ".st-key-theme_light button { background-color: var(--rg-primary) !important;" in css

    at.button(key="theme_system").click().run()
    css = _css_text(at)
    assert ".st-key-theme_system button { background-color: var(--rg-primary) !important;" in css
    assert ".st-key-theme_light button { background-color: var(--rg-primary)" not in css


def test_native_alerts_have_explicit_colours_in_both_themes():
    light = app_module._theme_css("Light")
    dark = app_module._theme_css("Dark")
    for kind in ("Error", "Warning", "Info", "Success"):
        assert f'[data-testid="stAlertContent{kind}"]' in light
    assert "--rg-error-bg: #FEF2F2" in light
    assert "--rg-error-text: #FECACA" in dark
    # The alert box and its text are set explicitly, not left to Streamlit.
    assert '[data-testid="stAlertContainer"] p' in light


def test_top_unverified_banner_is_html_not_native_warning():
    at = AppTest.from_string(_script_for(make_report())).run()
    assert not at.exception
    assert len(at.warning) == 0
    assert len(_top_unverified_banners(at)) == 1


def test_mobile_rules_are_scoped_inside_640px_media_query():
    css = app_module._theme_css("Light")
    marker = "@media (max-width: 640px)"
    assert css.count(marker) == 1
    before, mobile = css.split(marker, 1)
    # Desktop rules stay outside the media query.
    assert "max-width: 980px" in before
    assert "max-width: 980px" not in mobile
    assert '[data-testid="stHeader"] { display: none' not in before
    # Mobile rules cover the switcher, metric row, fix rows and padding.
    assert '[data-testid="stHeader"] { display: none !important; }' in mobile
    assert "st-key-rg_header" in mobile
    assert 'content: "☀️"' in mobile and 'content: "💻"' in mobile
    assert "font-size: 0 !important" in mobile
    assert 'has(.st-key-metric_met)' in mobile
    assert '[class*="st-key-fixrow_"]' in mobile
    assert "padding-top: 1.25rem !important" in mobile


def test_export_buttons_have_download_icons_and_keep_their_labels(monkeypatch):
    at = _run_pasted_check(monkeypatch)
    buttons = at.get("download_button")
    assert [b.proto.label for b in buttons] == [
        "Download JSON", "Download CSV", "Download Checklist (.md)",
    ]
    assert all(b.proto.icon == ":material/download:" for b in buttons)


def test_mobile_export_grid_and_right_aligned_theme_row_are_scoped():
    css = app_module._theme_css("Light")
    before, mobile = css.split("@media (max-width: 640px)", 1)
    # Desktop has no export grid or right-aligned theme row rules.
    assert "st-key-export_row" not in before
    assert "justify-content: flex-end" not in before
    # Mobile 2 + 1 grid: the first two columns share a row, the third is full width.
    assert '[data-testid="stColumn"]:nth-child(3)' in mobile
    assert "calc(50% - 0.25rem)" in mobile
    assert "st-key-export_row" in mobile
    # The theme row is right-aligned with space above it, so the divider stays clear.
    assert "justify-content: flex-end !important" in mobile
    assert "margin-top: 0.6rem !important" in mobile


def test_theme_buttons_have_short_help_text():
    at = AppTest.from_file(APP_PATH).run()
    helps = {b.key: b.proto.help for b in at.button if b.key and b.key.startswith("theme_")}
    assert helps == {"theme_light": "Light theme", "theme_dark": "Dark theme", "theme_system": "System theme"}


def test_color_scheme_is_set_for_light_and_dark():
    light = app_module._theme_css("Light")
    dark = app_module._theme_css("Dark")
    assert "color-scheme: light" in light and "color-scheme: dark" not in light
    assert "color-scheme: dark" in dark
    assert ":root, .stApp" in light


def test_banner_html_escapes_text_and_uses_kind_class():
    from ui_components import banner_html

    html_out = banner_html("warning", "<b>x</b> & y")
    assert html_out == '<div class="rg-banner rg-banner-warning">&lt;b&gt;x&lt;/b&gt; &amp; y</div>'


def test_fix_checkbox_strikes_its_row_when_checked(monkeypatch):
    at = _run_pasted_check(monkeypatch)
    row = lambda: [m.value for m in at.markdown if 'class="rg-fix' in m.value][0]
    assert "rg-fix-done" not in row()

    at.checkbox[0].check().run()
    assert 'class="rg-fix rg-fix-done"' in row()
    assert sum('class="rg-fix rg-fix-done"' in m.value for m in at.markdown) == 1

    at.checkbox[0].uncheck().run()
    assert "rg-fix-done" not in row()


def test_control_css_targets_checked_states_and_no_broad_progress_rule():
    light = app_module._theme_css("Light")
    # Radio pills, checkboxes and the toggle key off :has(input:checked).
    assert 'label[data-testid="stRadioOption"]:has(input:checked)' in light
    assert '[data-testid="stRadio"] [role="radiogroup"]' in light
    assert '[data-testid="stCheckbox"]:not(:has([role="switch"])):has(input:checked)' in light
    assert '[data-testid="stCheckbox"]:has([role="switch"]):has(input:checked)' in light
    # Toggle OFF track is visible in Light mode.
    assert "--rg-toggle-off: #CBD5E1" in light
    assert "--rg-toggle-off: #475569" in app_module._theme_css("Dark")
    # Progress: track on stProgressBarTrack, fill on its child, never on the frame.
    assert '[data-testid="stProgressBarTrack"] {' in light
    assert '[data-testid="stProgress"] [data-testid="stProgressBarTrack"] > div' in light
    assert '[role="progressbar"] > div { background-color: var(--rg-primary)' not in light
    # Light-mode text area colours.
    assert "--rg-placeholder: #64748B" in light
    assert "--rg-input-bg: #FFFFFF" in light


def test_expander_body_drops_repeated_status_lines():
    at = AppTest.from_string(_script_for(make_report())).run()
    texts = [m.value for m in at.markdown]
    assert not any(t.startswith("**Status:**") or "**Priority:**" in t for t in texts)
    assert not any("**Category:**" in t for t in texts)
    # The semantic pills and the reason are still shown.
    assert any('rg-pill-unverified">⚠ Unverified evidence<' in t for t in texts)
    assert any(t.startswith("**Reason:**") for t in texts)


def _install_fake_llm(monkeypatch):
    """Inject a fake llm module that exposes LLMError, as llm.py will."""
    class LLMError(Exception):
        pass

    llm_mod = types.ModuleType("llm")
    llm_mod.LLMError = LLMError
    monkeypatch.setitem(sys.modules, "llm", llm_mod)
    return LLMError


def test_llm_error_message_is_shown_verbatim(monkeypatch):
    _clear_api_keys(monkeypatch)
    LLMError = _install_fake_llm(monkeypatch)
    message = "GROQ_API_KEY is missing. Please set it in your environment."

    def raise_llm_error(brief, submission):
        raise LLMError(message)

    _install_fakes(monkeypatch, raise_llm_error)
    at = AppTest.from_file(APP_PATH).run()
    _set_pasted(at, "brief", "submission")
    at.button(key="check_button").click().run()

    assert not at.exception
    errors = _all_error_text(at)
    assert any(message in e for e in errors)
    assert not any("Something went wrong" in e for e in errors)
    assert "Traceback" not in _all_text(at)


def test_runtime_error_still_shows_generic_message_with_llm_module(monkeypatch):
    _clear_api_keys(monkeypatch)
    _install_fake_llm(monkeypatch)

    def boom(brief, submission):
        raise RuntimeError("connection reset by peer, key sk-LEAK-999")

    _install_fakes(monkeypatch, boom)
    at = AppTest.from_file(APP_PATH).run()
    _set_pasted(at, "brief", "submission")
    at.button(key="check_button").click().run()

    assert not at.exception
    errors = _all_error_text(at)
    assert any("Something went wrong while checking" in e for e in errors)
    assert "sk-LEAK-999" not in _all_text(at)


def test_requirement_and_evidence_markdown_is_escaped_for_display_only():
    import json as json_mod

    from schemas import Criterion, Rubric, Verdict

    text = '__name__ == "__main__" uses *args and **kwargs'
    quote = 'if __name__ == "__main__": run($x$)'
    report = Report(
        rubric=Rubric(
            title="Escape check",
            criteria=[Criterion(id="m1", text=text, category="technical", priority="must")],
        ),
        verdicts=[Verdict(criterion_id="m1", status="partial", evidence=quote,
                          evidence_verified=True, reason="Partly there.", fix=None)],
        met=0, partial=1, missing=0,
    )

    at = AppTest.from_string(_script_for(report)).run()
    assert not at.exception

    # Expander label: Markdown characters are escaped, so nothing turns bold.
    label = at.expander[0].label
    assert r'\_\_name\_\_ == "\_\_main\_\_"' in label
    assert r'\*args and \*\*kwargs' in label

    # Evidence blockquote is escaped too.
    quote_md = [m.value for m in at.markdown if m.value.startswith("> ")][0]
    assert r'\_\_name\_\_' in quote_md and r'\$x\$' in quote_md

    # Fix row is raw HTML: the literal text shows, with no tags and no backslashes.
    row = [m.value for m in at.markdown if 'class="rg-fix' in m.value][0]
    assert '__name__ == &quot;__main__&quot; uses *args and **kwargs' in row
    assert "<strong>" not in row and "\\_" not in row

    # The Markdown checklist is escaped for viewers; JSON and CSV keep raw text.
    assert r'\_\_name\_\_' in report_to_markdown(report)
    assert json_mod.loads(report_to_json(report))["rubric"]["criteria"][0]["text"] == text
    rows = list(csv.DictReader(io.StringIO(report_to_csv(report))))
    assert rows[0]["requirement"] == text
    assert rows[0]["evidence"] == quote
