"""Streamlit rendering helpers for RubricGuard reports.

This module only presents results. It contains no prompts, LLM calls or
evidence-matching logic; those live in the pipeline modules.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import re
from collections.abc import Callable

import streamlit as st

from schemas import Criterion, Report, Rubric, Verdict

PRIORITY_RANK = {"must": 0, "should": 1, "nice": 2}
STATUS_RANK = {"missing": 0, "partial": 1}
STATUS_ICON = {"met": "✅", "partial": "🟡", "missing": "❌"}

# Colour per priority: MUST is red, SHOULD orange, NICE blue.
PRIORITY_STYLE = {
    "must": ("red", "MUST"),
    "should": ("orange", "SHOULD"),
    "nice": ("blue", "NICE"),
}
# Colour per status: Missing red, Partial orange, Met green.
STATUS_COLOUR = {"missing": "red", "partial": "orange", "met": "green"}

CATEGORIES = ("content", "format", "technical", "submission")

FILTER_OPTIONS = ["All", "Missing", "Partial", "Met", "Unverified"]
FILTER_KEY = "requirement_filter"
EXPAND_ALL_KEY = "expand_all_requirements"
# Fix checkboxes are keyed as FIX_KEY_PREFIX + report digest + "_" + number.
FIX_KEY_PREFIX = "fix_"
NO_FIX_TEXT = "Address this requirement in the submission."
DOWNLOAD_ICON = ":material/download:"

CSV_COLUMNS = [
    "criterion_id",
    "requirement",
    "priority",
    "category",
    "status",
    "evidence_verified",
    "evidence",
    "reason",
    "fix",
]


def _pairs(report: Report) -> list[tuple[Criterion, Verdict]]:
    """Pair every criterion with its verdict, in rubric order.

    A criterion without a verdict is treated as missing so that it still
    appears in the table, the CSV and the fix list.
    """
    by_id = {v.criterion_id: v for v in report.verdicts}
    pairs: list[tuple[Criterion, Verdict]] = []
    for criterion in report.rubric.criteria:
        verdict = by_id.get(criterion.id)
        if verdict is None:
            verdict = Verdict(
                criterion_id=criterion.id,
                status="missing",
                evidence=None,
                evidence_verified=False,
                reason="No verdict was returned for this requirement.",
                fix=None,
            )
        pairs.append((criterion, verdict))
    return pairs


def sort_fixes(report: Report) -> list[tuple[Criterion, Verdict]]:
    """Return partial and missing items, ordered by priority then status.

    Order: must before should before nice; within a priority, missing before
    partial. Ties keep rubric order.
    """
    items = [
        (index, criterion, verdict)
        for index, (criterion, verdict) in enumerate(_pairs(report))
        if verdict.status in STATUS_RANK
    ]
    items.sort(
        key=lambda item: (
            PRIORITY_RANK[item[1].priority],
            STATUS_RANK[item[2].status],
            item[0],
        )
    )
    return [(criterion, verdict) for _, criterion, verdict in items]


def coverage(report: Report) -> float:
    """Coverage in [0, 1]: (met + 0.5 * partial) / total requirements."""
    total = len(report.rubric.criteria)
    if total == 0:
        return 0.0
    score = (report.met + 0.5 * report.partial) / total
    return min(max(score, 0.0), 1.0)


def is_unverified_evidence(verdict: Verdict) -> bool:
    """True when a verdict's quote could not be verified and it was downgraded.

    - A met or partial verdict whose quote was not found verbatim is unverified.
    - A missing verdict is unverified only if it still carries a non-blank quote
      (the downgrade case). A normal missing verdict with no evidence is not.
    """
    if verdict.evidence_verified:
        return False
    if verdict.status != "missing":
        return True
    return bool(verdict.evidence and verdict.evidence.strip())


def count_unverified(report: Report) -> int:
    """How many verdicts have unverified evidence."""
    return sum(1 for _, verdict in _pairs(report) if is_unverified_evidence(verdict))


def category_summary(report: Report) -> dict[str, tuple[int, int]]:
    """Per category, a (met, total) pair counted from the rubric and verdicts.

    Every category in CATEGORIES is present, with (0, 0) when it has no criteria.
    """
    summary = {category: (0, 0) for category in CATEGORIES}
    for criterion, verdict in _pairs(report):
        met, total = summary.get(criterion.category, (0, 0))
        summary[criterion.category] = (
            met + (1 if verdict.status == "met" else 0),
            total + 1,
        )
    return summary


def report_to_json(report: Report) -> str:
    """Serialise the report so it validates back into a Report."""
    return report.model_dump_json(indent=2)


def report_to_csv(report: Report) -> str:
    """One CSV row per criterion."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for criterion, verdict in _pairs(report):
        writer.writerow(
            {
                "criterion_id": criterion.id,
                "requirement": criterion.text,
                "priority": criterion.priority,
                "category": criterion.category,
                "status": verdict.status,
                "evidence_verified": verdict.evidence_verified,
                "evidence": verdict.evidence or "",
                "reason": verdict.reason,
                "fix": verdict.fix or "",
            }
        )
    return buffer.getvalue()


def _one_line(text: str) -> str:
    """Collapse whitespace so text fits on one Markdown line."""
    return " ".join(text.split())


# ASCII punctuation that Markdown or Streamlit can read as syntax. A backslash
# before one of these renders the character itself. "|" is left out on purpose:
# table cells escape it separately in _md_cell.
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!~$<>&])")


def _escape_markdown(text: str) -> str:
    """Escape text so Markdown shows it literally: __x__ stays underscores, not bold."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


def _md_cell(text: str) -> str:
    """Make text safe inside a Markdown table cell."""
    return _escape_markdown(_one_line(text)).replace("|", "\\|")


def _fix_text(verdict: Verdict) -> str:
    return _one_line(verdict.fix or NO_FIX_TEXT)


def report_to_markdown(report: Report) -> str:
    """A Markdown checklist: title, coverage stats, fixes and a requirement summary."""
    total = len(report.rubric.criteria)
    lines = [
        f"# RubricGuard checklist: {_one_line(_rubric_heading(report.rubric))}",
        "",
        "Requirement coverage, not a final grade.",
        "",
        "## Coverage",
        "",
        f"- Met: {report.met} of {total}",
        f"- Partial: {report.partial} of {total}",
        f"- Missing: {report.missing} of {total}",
        f"- Requirement coverage: {round(coverage(report) * 100)}%",
        f"- Unverified evidence (downgraded): {count_unverified(report)}",
        "",
        "## Prioritized fixes",
        "",
    ]
    fixes = sort_fixes(report)
    if fixes:
        for criterion, verdict in fixes:
            lines.append(
                f"- [ ] [{PRIORITY_STYLE[criterion.priority][1]}] {_escape_markdown(_one_line(criterion.text))} "
                f"({verdict.status.capitalize()}, {criterion.id}): {_fix_text(verdict)}"
            )
    else:
        lines.append("Nothing outstanding: every requirement is fully met.")

    lines += [
        "",
        "## Requirement summary",
        "",
        "| ID | Priority | Category | Status | Evidence verified | Requirement |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for criterion, verdict in _pairs(report):
        lines.append(
            "| "
            + " | ".join(
                [
                    _md_cell(criterion.id),
                    PRIORITY_STYLE[criterion.priority][1],
                    criterion.category.capitalize(),
                    verdict.status.capitalize(),
                    "Yes" if verdict.evidence_verified else "No",
                    _md_cell(criterion.text),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def pill_html(css_class: str, text: str) -> str:
    """A semantic pill. Styled by the app's CSS variables in both themes."""
    return f'<span class="rg-pill {css_class}">{html.escape(text)}</span>'


def _priority_pill(priority: str) -> str:
    _, text = PRIORITY_STYLE.get(priority, ("gray", priority.upper()))
    return pill_html(f"rg-pill-{priority}", text)


def _status_pill(status: str) -> str:
    return pill_html(f"rg-pill-{status}", status.capitalize())


def _category_pill(category: str) -> str:
    return pill_html("rg-pill-cat", category.capitalize())


def banner_html(kind: str, text: str) -> str:
    """A high-contrast callout. kind is one of info, success or warning."""
    return f'<div class="rg-banner rg-banner-{kind}">{html.escape(text)}</div>'


def _filter_counts(pairs: list[tuple[Criterion, Verdict]]) -> dict[str, int]:
    counts = {option: 0 for option in FILTER_OPTIONS}
    counts["All"] = len(pairs)
    for _, verdict in pairs:
        counts[verdict.status.capitalize()] += 1
        if is_unverified_evidence(verdict):
            counts["Unverified"] += 1
    return counts


def _matches_filter(verdict: Verdict, choice: str) -> bool:
    if choice == "All":
        return True
    if choice == "Unverified":
        return is_unverified_evidence(verdict)
    return verdict.status == choice.lower()


def _render_verification(verdict: Verdict) -> None:
    """Show the evidence quote and its verification state."""
    if verdict.evidence:
        st.markdown("> " + _escape_markdown(verdict.evidence).replace("\n", "\n> "))

    if verdict.evidence_verified and verdict.evidence:
        st.markdown(
            banner_html("success", "✓ Evidence verified: the quote appears in the submission."),
            unsafe_allow_html=True,
        )
    elif is_unverified_evidence(verdict):
        st.markdown(
            banner_html(
                "warning",
                "⚠ Evidence NOT verified: the quoted text could not be found "
                "verbatim in the submission. Treat this verdict with caution.",
            ),
            unsafe_allow_html=True,
        )
    elif not verdict.evidence:
        st.caption("No supporting evidence was found for this requirement.")


def _render_criterion(criterion: Criterion, verdict: Verdict, expand_all: bool) -> None:
    unverified = is_unverified_evidence(verdict)
    icon = STATUS_ICON.get(verdict.status, "❔")
    _, priority_text = PRIORITY_STYLE.get(criterion.priority, ("gray", criterion.priority.upper()))
    badge = "  ⚠ unverified evidence" if unverified else ""
    label = (
        f"{icon} {criterion.id} · [{priority_text}] {_escape_markdown(criterion.text)} · "
        f"{criterion.category.capitalize()}{badge}"
    )

    # Unverified verdicts open by default so they cannot be missed.
    with st.expander(label, expanded=expand_all or unverified):
        pills = [
            _priority_pill(criterion.priority),
            _status_pill(verdict.status),
            _category_pill(criterion.category),
        ]
        if unverified:
            pills.append(pill_html("rg-pill-unverified", "⚠ Unverified evidence"))
        st.markdown(" ".join(pills), unsafe_allow_html=True)
        st.markdown(f"**Reason:** {verdict.reason}")
        _render_verification(verdict)
        if verdict.fix:
            st.markdown(f"**Suggested fix:** {verdict.fix}")


def _render_unverified_banner(report: Report) -> None:
    count = count_unverified(report)
    if count == 0:
        return
    noun = "requirement has" if count == 1 else "requirements have"
    # Our own theme-aware banner, not st.warning, so Light and Dark stay readable.
    st.markdown(
        banner_html(
            "warning",
            f"⚠️ {count} {noun} unverified evidence. The quoted text was not found "
            "verbatim in the submission, so Python verification downgraded "
            f"{'it' if count == 1 else 'them'}. Check the items marked "
            "\"unverified\" below before relying on this report.",
        ),
        unsafe_allow_html=True,
    )


def _render_category_strip(report: Report) -> None:
    parts = [
        f"**{category.capitalize()}:** {met}/{total} met"
        for category, (met, total) in category_summary(report).items()
        if total
    ]
    if parts:
        st.markdown(" · ".join(parts))


def _render_requirements(report: Report) -> None:
    st.subheader("Requirements", anchor=False)
    pairs = _pairs(report)
    counts = _filter_counts(pairs)
    filter_col, expand_col = st.columns([4, 1], vertical_alignment="center")
    with filter_col:
        choice = st.radio(
            "Show requirements",
            FILTER_OPTIONS,
            horizontal=True,
            key=FILTER_KEY,
            format_func=lambda option: f"{option} ({counts[option]})",
            label_visibility="collapsed",
        )
    with expand_col:
        expand_all = st.toggle("Expand all", key=EXPAND_ALL_KEY)

    shown = [(c, v) for c, v in pairs if _matches_filter(v, choice)]
    if not shown:
        st.caption(f"No requirements match the '{choice}' filter.")
        return
    for criterion, verdict in shown:
        _render_criterion(criterion, verdict, expand_all)


def fix_state_prefix(report: Report) -> str:
    """Checkbox key prefix for one report, so each report keeps its own fix state."""
    digest = hashlib.sha256(report_to_json(report).encode("utf-8")).hexdigest()[:12]
    return f"{FIX_KEY_PREFIX}{digest}_"


def _render_fixes(report: Report) -> None:
    st.subheader("Prioritized Fixes", anchor=False)
    fixes = sort_fixes(report)
    if not fixes:
        st.success("Nothing outstanding: every requirement is fully met.")
        return

    prefix = fix_state_prefix(report)
    keys = [f"{prefix}{number}" for number in range(1, len(fixes) + 1)]
    # Read the saved state before the rows draw, so the counter is current.
    done = sum(1 for key in keys if st.session_state.get(key, False))
    total = len(keys)
    st.progress(done / total, text=f"{done} of {total} fixes addressed")

    for number, ((criterion, verdict), key) in enumerate(zip(fixes, keys), start=1):
        checked = bool(st.session_state.get(key, False))
        # The keyed container is a CSS hook so mobile rules touch only fix rows.
        with st.container(key=f"fixrow_{key}"):
            check_col, body_col = st.columns([1, 14], vertical_alignment="top")
            with check_col:
                st.checkbox(f"Fix {number} addressed", key=key, label_visibility="collapsed")
            with body_col:
                st.markdown(_fix_row_html(number, criterion, verdict, checked), unsafe_allow_html=True)


def _fix_row_html(number: int, criterion: Criterion, verdict: Verdict, checked: bool) -> str:
    """One fix row: number, pills, requirement and suggested fix on single lines."""
    done_class = " rg-fix-done" if checked else ""
    pills = _priority_pill(criterion.priority) + _status_pill(verdict.status)
    return (
        f'<div class="rg-fix{done_class}">'
        f'<span class="rg-fix-num">{number}.</span> {pills}'
        f'<div class="rg-fix-title">{html.escape(_one_line(criterion.text))}</div>'
        f'<div class="rg-fix-text">{html.escape(_fix_text(verdict))}</div>'
        "</div>"
    )


def _render_exports(report: Report) -> None:
    st.subheader("Export", anchor=False)
    # The keyed container is a CSS hook for the mobile 2 + 1 export grid.
    with st.container(key="export_row"):
        col_json, col_csv, col_md = st.columns(3)
        with col_json:
            st.download_button(
                label="Download JSON",
                data=report_to_json(report),
                file_name="rubricguard_report.json",
                mime="application/json",
                key="download_report_json",
                width="stretch",
                icon=DOWNLOAD_ICON,
            )
        with col_csv:
            st.download_button(
                label="Download CSV",
                data=report_to_csv(report),
                file_name="rubricguard_report.csv",
                mime="text/csv",
                key="download_report_csv",
                width="stretch",
                icon=DOWNLOAD_ICON,
            )
        with col_md:
            st.download_button(
                label="Download Checklist (.md)",
                data=report_to_markdown(report),
                file_name="rubricguard_checklist.md",
                mime="text/markdown",
                key="download_report_markdown",
                width="stretch",
                icon=DOWNLOAD_ICON,
            )


def _rubric_heading(rubric: Rubric) -> str:
    return rubric.title.strip() or "Requirement coverage"


def render_report(report: Report, on_clear: Callable[[], None] | None = None) -> None:
    """Render a full RubricGuard report: scorecard, requirements, fixes, exports.

    When on_clear is given, a "Clear report" button is shown inline with the
    report title and calls on_clear when pressed.
    """
    total = len(report.rubric.criteria)

    title_col, action_col = st.columns([4, 1], vertical_alignment="center")
    with title_col:
        st.subheader(_rubric_heading(report.rubric), anchor=False)
    with action_col:
        if on_clear is not None:
            st.button(
                "Clear report",
                key="clear_report_button",
                on_click=on_clear,
                width="stretch",
            )

    cards = [
        ("met", "Met", report.met, "met"),
        ("partial", "Partial", report.partial, "partial"),
        ("missing", "Missing", report.missing, "missing"),
    ]
    for column, (card_key, label, value, word) in zip(st.columns(3), cards):
        with column:
            with st.container(border=True, key=f"metric_{card_key}"):
                st.metric(label, value)
                st.caption(f"{value} of {total} {word}")

    percent = round(coverage(report) * 100)
    st.progress(percent, text=f"Requirement coverage: {percent}%")
    _render_unverified_banner(report)
    _render_category_strip(report)
    st.caption(
        "Coverage = (met + ½ × partial) ÷ total requirements. "
        "This measures requirement coverage, not a final grade."
    )

    _render_requirements(report)
    _render_fixes(report)
    _render_exports(report)
