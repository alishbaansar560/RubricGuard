"""Streamlit rendering helpers for RubricGuard reports.

This module only presents results. It contains no prompts, LLM calls or
evidence-matching logic; those live in the pipeline modules.
"""

from __future__ import annotations

import csv
import io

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

FILTER_OPTIONS = ["All", "Missing", "Partial", "Met", "Unverified"]
FILTER_KEY = "requirement_filter"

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


def needs_verification_warning(verdict: Verdict) -> bool:
    """True for a met or partial verdict whose quote was not found verbatim.

    Missing verdicts never count: they have no claimed quote to verify.
    """
    return verdict.status in ("met", "partial") and not verdict.evidence_verified


def count_unverified(report: Report) -> int:
    """How many verdicts need the unverified-evidence warning."""
    return sum(1 for _, verdict in _pairs(report) if needs_verification_warning(verdict))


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


def _priority_tag(priority: str) -> str:
    """Coloured badge text for a priority, for markdown."""
    colour, text = PRIORITY_STYLE.get(priority, ("gray", priority.upper()))
    return f":{colour}-background[{text}]"


def _status_tag(status: str) -> str:
    """Coloured badge text for a status, for markdown."""
    colour = STATUS_COLOUR.get(status, "gray")
    return f":{colour}-background[{status.capitalize()}]"


def _matches_filter(verdict: Verdict, choice: str) -> bool:
    if choice == "All":
        return True
    if choice == "Unverified":
        return needs_verification_warning(verdict)
    return verdict.status == choice.lower()


def _render_verification(verdict: Verdict) -> None:
    """Show the evidence quote and its verification state."""
    if verdict.status == "missing":
        if verdict.evidence:
            st.markdown("> " + verdict.evidence.replace("\n", "\n> "))
        st.caption("No supporting evidence was found for this requirement.")
        return

    if verdict.evidence:
        st.markdown("> " + verdict.evidence.replace("\n", "\n> "))

    if verdict.evidence_verified:
        st.success("Evidence verified: the quote appears in the submission.")
    else:
        st.warning(
            "⚠ Evidence NOT verified: the quoted text could not be found "
            "verbatim in the submission. Treat this verdict with caution."
        )


def _render_criterion(criterion: Criterion, verdict: Verdict) -> None:
    icon = STATUS_ICON.get(verdict.status, "❔")
    needs_warning = needs_verification_warning(verdict)
    badge = "  ⚠ unverified evidence" if needs_warning else ""
    _, priority_text = PRIORITY_STYLE.get(criterion.priority, ("gray", criterion.priority.upper()))
    label = f"{icon} {criterion.id} · [{priority_text}] {criterion.text}{badge}"

    # Unverified met/partial verdicts open by default so they cannot be missed.
    with st.expander(label, expanded=needs_warning):
        st.markdown(
            f"**Status:** {verdict.status.capitalize()}  \n"
            f"**Priority:** {priority_text}  \n"
            f"**Category:** {criterion.category}"
        )
        st.markdown(f"**Reason:** {verdict.reason}")
        _render_verification(verdict)
        if verdict.fix:
            st.markdown(f"**Suggested fix:** {verdict.fix}")


def _render_unverified_banner(report: Report) -> None:
    count = count_unverified(report)
    if count == 0:
        return
    noun = "requirement has" if count == 1 else "requirements have"
    st.warning(
        f"{count} {noun} unverified evidence. The quoted text was not found "
        "verbatim in the submission, so Python verification downgraded "
        f"{'it' if count == 1 else 'them'}. Check the items marked "
        "\"unverified\" below before relying on this report.",
        icon="⚠️",
    )


def _render_requirements(report: Report) -> None:
    st.subheader("Requirements", anchor=False)
    choice = st.radio(
        "Show requirements",
        FILTER_OPTIONS,
        horizontal=True,
        key=FILTER_KEY,
    )
    shown = [(c, v) for c, v in _pairs(report) if _matches_filter(v, choice)]
    if not shown:
        st.caption(f"No requirements match the '{choice}' filter.")
        return
    for criterion, verdict in shown:
        _render_criterion(criterion, verdict)


def _render_fixes(report: Report) -> None:
    st.subheader("Prioritized Fixes", anchor=False)
    fixes = sort_fixes(report)
    if not fixes:
        st.success("Nothing outstanding: every requirement is fully met.")
        return
    items = []
    for number, (criterion, verdict) in enumerate(fixes, start=1):
        fix_text = verdict.fix or "Address this requirement in the submission."
        items.append(
            f"{number}. {_priority_tag(criterion.priority)} "
            f"{_status_tag(verdict.status)} **{criterion.text}**  \n"
            f"   {fix_text}"
        )
    st.markdown("\n\n".join(items))


def _render_exports(report: Report) -> None:
    st.subheader("Export", anchor=False)
    col_json, col_csv = st.columns(2)
    with col_json:
        st.download_button(
            label="Download JSON",
            data=report_to_json(report),
            file_name="rubricguard_report.json",
            mime="application/json",
            key="download_report_json",
            width="stretch",
        )
    with col_csv:
        st.download_button(
            label="Download CSV",
            data=report_to_csv(report),
            file_name="rubricguard_report.csv",
            mime="text/csv",
            key="download_report_csv",
            width="stretch",
        )


def _rubric_heading(rubric: Rubric) -> str:
    return rubric.title.strip() or "Requirement coverage"


def render_report(report: Report) -> None:
    """Render a full RubricGuard report: metrics, per-criterion details, fixes, exports."""
    st.subheader(_rubric_heading(report.rubric), anchor=False)

    met_col, partial_col, missing_col = st.columns(3)
    met_col.metric("Met", report.met, border=True)
    partial_col.metric("Partial", report.partial, border=True)
    missing_col.metric("Missing", report.missing, border=True)

    percent = round(coverage(report) * 100)
    st.progress(percent, text=f"Requirement coverage: {percent}%")
    _render_unverified_banner(report)
    st.caption(
        "Coverage = (met + ½ × partial) ÷ total requirements. "
        "This measures requirement coverage, not a final grade."
    )

    _render_requirements(report)
    _render_fixes(report)
    _render_exports(report)
