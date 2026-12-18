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
    needs_warning = verdict.status in ("met", "partial") and not verdict.evidence_verified
    badge = "  ⚠ unverified" if needs_warning else ""
    label = f"{icon} {criterion.id} · {criterion.text}{badge}"

    with st.expander(label):
        st.markdown(
            f"**Status:** {verdict.status.capitalize()}  \n"
            f"**Priority:** {criterion.priority}  \n"
            f"**Category:** {criterion.category}"
        )
        st.markdown(f"**Reason:** {verdict.reason}")
        _render_verification(verdict)
        if verdict.fix:
            st.markdown(f"**Suggested fix:** {verdict.fix}")


def _render_fixes(report: Report) -> None:
    st.subheader("Prioritized Fixes")
    fixes = sort_fixes(report)
    if not fixes:
        st.success("Nothing outstanding: every requirement is fully met.")
        return
    for criterion, verdict in fixes:
        status_text = verdict.status.capitalize()
        fix_text = verdict.fix or "Address this requirement in the submission."
        st.markdown(
            f"- **[{criterion.priority.upper()}] {status_text}:** "
            f"{criterion.text}  \n  {fix_text}"
        )


def _render_exports(report: Report) -> None:
    st.subheader("Export")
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
    st.subheader(_rubric_heading(report.rubric))

    met_col, partial_col, missing_col = st.columns(3)
    met_col.metric("Met", report.met)
    partial_col.metric("Partial", report.partial)
    missing_col.metric("Missing", report.missing)

    percent = round(coverage(report) * 100)
    st.progress(percent, text=f"Requirement coverage: {percent}%")
    st.caption(
        "Coverage = (met + ½ × partial) ÷ total requirements. "
        "This measures requirement coverage, not a final grade."
    )

    st.subheader("Requirements")
    for criterion, verdict in _pairs(report):
        _render_criterion(criterion, verdict)

    _render_fixes(report)
    _render_exports(report)
