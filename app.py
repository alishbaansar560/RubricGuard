"""RubricGuard Streamlit app.

Orchestrates input collection, parse.extract_text() for uploaded files and
pipeline.run() for the check. Rendering lives in ui_components.py. This file
holds no prompts, LLM calls or evidence-matching logic.

Run from the project root:  streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from schemas import Report
from ui_components import render_report

SAMPLE_PATH = Path("samples/cached_report.json")
UPLOAD_TYPES = ["pdf", "txt", "md", "py"]
INPUT_MODES = ["Upload file", "Paste text"]
REPORT_KEY = "report"
SOURCE_KEY = "report_source"


def _has_content(value: Any) -> bool:
    """True when an uploaded file or non-blank pasted text was provided."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


def _input_section(title: str, key: str) -> Any:
    """Render one input block with an upload/paste toggle.

    Returns an UploadedFile, a string, or None.
    """
    st.subheader(title, anchor=False)
    mode = st.radio(
        "Input method",
        INPUT_MODES,
        horizontal=True,
        key=f"{key}_mode",
    )
    if mode == "Upload file":
        uploaded = st.file_uploader(
            f"Upload the {title.lower()} (.pdf, .txt, .md, .py)",
            type=UPLOAD_TYPES,
            key=f"{key}_file",
        )
        st.caption("Text-based PDFs only — if your PDF is scanned, switch to Paste text.")
        return uploaded
    return st.text_area(
        f"Paste the {title.lower()} text",
        key=f"{key}_text",
        height=220,
        placeholder=f"Paste the {title.lower()} here...",
    )


def _to_text(value: Any, parse_module: Any) -> str:
    """Convert pasted text or an uploaded file into plain text."""
    if isinstance(value, str):
        return value.strip()
    return parse_module.extract_text(value)


def _clear_report() -> None:
    """Dismiss whatever report is shown, live or demo."""
    st.session_state.pop(REPORT_KEY, None)
    st.session_state.pop(SOURCE_KEY, None)


def _run_check(brief: Any, submission: Any) -> None:
    """Validate inputs, then run extraction and the check, storing the report."""
    # Clear first, so a failed validation or error never leaves a stale report
    # (including a demo report) on screen.
    _clear_report()

    problems = []
    if not _has_content(brief):
        problems.append("Add an assignment brief: upload a file or paste its text.")
    if not _has_content(submission):
        problems.append("Add a student submission: upload a file or paste its text.")
    if problems:
        for problem in problems:
            st.error(problem)
        return

    try:
        import parse
        import pipeline
    except ImportError:
        st.error(
            "The checking engine is not available in this build yet. "
            "Try the demo instead."
        )
        return

    with st.status("Starting check...", expanded=True) as status:
        try:
            uploads_present = not isinstance(brief, str) or not isinstance(submission, str)
            if uploads_present:
                status.update(label="Reading uploaded files...")
            brief_text = _to_text(brief, parse)
            submission_text = _to_text(submission, parse)

            status.update(label="Extracting rubric criteria and checking submission...")
            report = pipeline.run(brief_text, submission_text)
        except ValueError as exc:
            # parse and pipeline raise readable ValueError messages by contract.
            status.update(label="Could not check these inputs", state="error")
            st.error(str(exc))
            return
        except Exception:
            # Keep raw tracebacks and any API details out of the UI.
            status.update(label="Check failed", state="error")
            st.error(
                "Something went wrong while checking. Please try again, "
                "or use the demo."
            )
            return
        status.update(label="Done", state="complete", expanded=False)

    st.session_state[REPORT_KEY] = report
    st.session_state[SOURCE_KEY] = "live"


def _load_demo() -> None:
    """Load the cached sample report. Needs no API key and never calls the pipeline."""
    _clear_report()

    if not SAMPLE_PATH.is_file():
        st.info(
            "The demo sample is not available yet. "
            "Run a check with your own files instead."
        )
        return
    try:
        # utf-8-sig tolerates a byte-order mark, which Windows PowerShell adds.
        report = Report.model_validate_json(SAMPLE_PATH.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        st.error("The demo sample could not be read. Run a live check instead.")
        return

    st.session_state[REPORT_KEY] = report
    st.session_state[SOURCE_KEY] = "demo"


def main() -> None:
    st.set_page_config(page_title="RubricGuard", layout="centered")

    st.title("RubricGuard", anchor=False)
    st.markdown(
        "Check how well a student submission covers the requirements in an "
        "assignment brief. This shows **requirement coverage, not a final grade**."
    )

    brief_col, submission_col = st.columns(2, gap="large")
    with brief_col:
        brief = _input_section("Assignment Brief", key="brief")
    with submission_col:
        submission = _input_section("Student Submission", key="submission")

    check_col, demo_col = st.columns(2)
    with check_col:
        if st.button(
            "Check my submission",
            type="primary",
            width="stretch",
            key="check_button",
        ):
            _run_check(brief, submission)
    with demo_col:
        if st.button("Load sample / demo", width="stretch", key="demo_button"):
            _load_demo()

    report = st.session_state.get(REPORT_KEY)
    if report is not None:
        if st.session_state.get(SOURCE_KEY) == "demo":
            st.info("Viewing cached demo report — no API key needed.")
        st.button(
            "Clear report",
            key="clear_report_button",
            on_click=_clear_report,
        )
        render_report(report)


if __name__ == "__main__":
    main()
