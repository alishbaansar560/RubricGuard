"""pipeline.py  (owner: Member 2)

Core business logic of RubricGuard.

Public functions (agreed contracts):
    extract_rubric(brief_text: str) -> Rubric
    evaluate(rubric: Rubric, submission_text: str) -> list[Verdict]
    verify_evidence(verdicts: list[Verdict], submission_text: str) -> list[Verdict]
    run(brief_text: str, submission_text: str) -> Report

Key trust rule: the LLM proposes a status and a quote, but ONLY this module
(Python) decides whether the quote really exists in the submission and sets
``evidence_verified``. Unsupported verdicts are downgraded one level.

This module contains no Streamlit code and no prompt text.
"""

from __future__ import annotations

import logging
import re
import unicodedata

from evaluation_prompt import EVALUATION_SYSTEM_PROMPT, build_evaluation_user_prompt
from extraction_prompt import EXTRACTION_SYSTEM_PROMPT, build_extraction_user_prompt
from llm import call_llm
from schemas import Criterion, Report, Rubric, Verdict, VerdictList

try:  # RapidFuzz is optional: without it only exact normalised matching is used.
    from rapidfuzz import fuzz
except ImportError:  # pragma: no cover
    fuzz = None

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Settings (all in one place so they are easy to tune)
# --------------------------------------------------------------------------
MIN_CRITERIA = 5
MAX_CRITERIA = 12

MAX_CHUNK_CHARS = 20000      # submissions longer than this are split
CHUNK_OVERLAP = 1000         # characters shared between neighbouring chunks

FUZZY_THRESHOLD = 90         # RapidFuzz partial_ratio needed for a fuzzy match
FUZZY_MIN_QUOTE_CHARS = 30   # fuzzy matching is only allowed for longer quotes
MIN_QUOTE_CHARS = 15         # shorter quotes are rejected as too generic
MIN_QUOTE_WORDS = 3
MIN_SHORT_QUOTE_CHARS = 25

GENERIC_QUOTES = {
    "the", "this", "introduction", "conclusion", "references", "summary",
    "the following", "as shown", "in this report", "in this assignment",
    "see above", "see below", "n/a", "none", "yes", "no",
}

DEFAULT_FIX = (
    "Add or expand content in your submission that clearly addresses this "
    "requirement."
)
DOWNGRADE_NOTE = (
    "[Downgraded automatically: the quoted evidence could not be found in "
    "the submitted text.]"
)

_STATUS_RANK = {"missing": 0, "partial": 1, "met": 2}
_PRIORITY_RANK = {"must": 0, "should": 1, "nice": 2}

# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def _require_text(text: str | None, label: str) -> None:
    if text is None or not text.strip():
        raise ValueError(
            f"The {label} is empty. Please upload a file or paste some text "
            "before running the check."
        )

_CHAR_MAP = str.maketrans(
    {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-", "\u00a0": " ",
    }
)

def _normalise(text: str) -> str:
    """Normalise text for comparison: Unicode-fold, unify quotes/dashes,
    case-fold and collapse all whitespace to single spaces."""
    text = unicodedata.normalize("NFKC", text).translate(_CHAR_MAP)
    return re.sub(r"\s+", " ", text.casefold()).strip()

def _quote_is_acceptable(norm_quote: str) -> bool:
    """Reject empty, very short or generic quotes."""
    if len(norm_quote) < MIN_QUOTE_CHARS:
        return False
    if len(norm_quote.split()) < MIN_QUOTE_WORDS and len(norm_quote) < MIN_SHORT_QUOTE_CHARS:
        return False
    return norm_quote.strip(" .,:;!?") not in GENERIC_QUOTES

def _quote_in_submission(quote: str, norm_submission: str) -> bool:
    """True if the quote appears in the submission (exact after
    normalisation, or a high-threshold fuzzy match for longer quotes)."""
    norm_quote = _normalise(quote)
    if not _quote_is_acceptable(norm_quote):
        return False
    if norm_quote in norm_submission:
        return True
    if fuzz is not None and len(norm_quote) >= FUZZY_MIN_QUOTE_CHARS:
        return fuzz.partial_ratio(norm_quote, norm_submission) >= FUZZY_THRESHOLD
    return False

# --------------------------------------------------------------------------
# 1. Rubric extraction
# --------------------------------------------------------------------------
def _limit_criteria(criteria: list[Criterion]) -> list[Criterion]:
    """Keep at most MAX_CRITERIA, preferring higher priority, keeping order."""
    if len(criteria) <= MAX_CRITERIA:
        return list(criteria)
    ranked = sorted(criteria, key=lambda c: _PRIORITY_RANK.get(c.priority, 3))
    keep = {id(c) for c in ranked[:MAX_CRITERIA]}
    return [c for c in criteria if id(c) in keep]

def _ensure_unique_ids(criteria: list[Criterion]) -> list[Criterion]:
    """Strip IDs; if any is empty or duplicated, renumber all as C1..Cn."""
    ids = [c.id.strip() for c in criteria]
    if all(ids) and len(set(ids)) == len(ids):
        return [c.model_copy(update={"id": i}) for c, i in zip(criteria, ids)]
    return [c.model_copy(update={"id": f"C{n}"}) for n, c in enumerate(criteria, 1)]

def extract_rubric(brief_text: str) -> Rubric:
    """Turn the assignment brief into a validated Rubric (5-12 criteria)."""
    _require_text(brief_text, "assignment brief")

    user = build_extraction_user_prompt(brief_text)
    rubric = call_llm(EXTRACTION_SYSTEM_PROMPT, user, Rubric)

    if len(rubric.criteria) < MIN_CRITERIA:
        reminder = (
            f"\n\nReminder: return between {MIN_CRITERIA} and {MAX_CRITERIA} "
            "testable criteria, covering every explicit requirement in the "
            "brief (sections, word counts, formats, filenames, citations, "
            "required tools). Do not invent requirements."
        )
        try:
            retry = call_llm(EXTRACTION_SYSTEM_PROMPT, user + reminder, Rubric)
            if len(retry.criteria) > len(rubric.criteria):
                rubric = retry
        except Exception:  # keep the first result if the retry fails
            logger.warning("Rubric retry failed; keeping first result.", exc_info=True)

    criteria = _ensure_unique_ids(_limit_criteria(rubric.criteria))
    if not criteria:
        raise ValueError(
            "No checkable requirements could be found in the assignment "
            "brief. Please check that the brief contains the task "
            "instructions, or paste the text directly."
        )
    if len(criteria) < MIN_CRITERIA:
        logger.warning("Rubric has only %d criteria (minimum is %d).", len(criteria), MIN_CRITERIA)

    return rubric.model_copy(update={"criteria": criteria})

# --------------------------------------------------------------------------
# 2. Evaluation
# --------------------------------------------------------------------------
def _split_into_chunks(text: str) -> list[str]:
    """Split a long submission into overlapping chunks, preferring to cut at
    a line break. Short submissions are returned as a single chunk."""
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + MAX_CHUNK_CHARS, len(text))
        if end < len(text):
            cut = text.rfind("\n", start + int(MAX_CHUNK_CHARS * 0.8), end)
            if cut != -1:
                end = cut
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks

def _missing_verdict(criterion_id: str) -> Verdict:
    return Verdict(
        criterion_id=criterion_id,
        status="missing",
        evidence=None,
        evidence_verified=False,
        reason=(
            "No usable verdict was returned for this requirement, so it is "
            "treated as missing."
        ),
        fix=DEFAULT_FIX,
    )

def _align_verdicts(rubric: Rubric, verdicts: list[Verdict]) -> list[Verdict]:
    """Guarantee exactly one verdict per criterion, in rubric order.

    - verdicts with unknown IDs are dropped
    - duplicates keep the first occurrence
    - criteria without a verdict receive a 'missing' verdict
    - evidence_verified is always reset to False (only verify_evidence sets it)
    """
    wanted = {c.id.strip().lower(): c.id for c in rubric.criteria}
    found: dict[str, Verdict] = {}
    for v in verdicts:
        key = v.criterion_id.strip().lower()
        if key in wanted and wanted[key] not in found:
            found[wanted[key]] = v.model_copy(
                update={"criterion_id": wanted[key], "evidence_verified": False}
            )
    return [found.get(c.id) or _missing_verdict(c.id) for c in rubric.criteria]

def _ids_match(rubric: Rubric, verdicts: list[Verdict]) -> bool:
    return sorted(v.criterion_id.strip().lower() for v in verdicts) == sorted(
        c.id.strip().lower() for c in rubric.criteria
    )

def _evaluate_chunk(rubric: Rubric, chunk: str, chunk_info) -> list[Verdict]:
    user = build_evaluation_user_prompt(rubric, chunk, chunk_info)
    result = call_llm(EVALUATION_SYSTEM_PROMPT, user, VerdictList)

    if not _ids_match(rubric, result.verdicts):  # one corrective retry
        ids = ", ".join(c.id for c in rubric.criteria)
        retry_user = (
            user
            + f"\n\nCorrection: return exactly one verdict for each of these "
            f"IDs and no others: {ids}."
        )
        try:
            result = call_llm(EVALUATION_SYSTEM_PROMPT, retry_user, VerdictList)
        except Exception:
            logger.warning("Evaluation retry failed; aligning first result.", exc_info=True)

    return _align_verdicts(rubric, result.verdicts)

def _merge_chunk_verdicts(rubric: Rubric, per_chunk: list[list[Verdict]]) -> list[Verdict]:
    """For each criterion keep the strongest verdict seen across chunks
    (met > partial > missing). Ties keep the earliest chunk."""
    merged = []
    for idx, criterion in enumerate(rubric.criteria):
        best = per_chunk[0][idx]
        for chunk_verdicts in per_chunk[1:]:
            candidate = chunk_verdicts[idx]
            if _STATUS_RANK[candidate.status] > _STATUS_RANK[best.status]:
                best = candidate
        merged.append(best)
    return merged

def evaluate(rubric: Rubric, submission_text: str) -> list[Verdict]:
    """Ask the model for one verdict per criterion (not yet verified)."""
    _require_text(submission_text, "student submission")

    chunks = _split_into_chunks(submission_text)
    per_chunk = []
    for i, chunk in enumerate(chunks, start=1):
        info = (i, len(chunks)) if len(chunks) > 1 else None
        per_chunk.append(_evaluate_chunk(rubric, chunk, info))

    return per_chunk[0] if len(per_chunk) == 1 else _merge_chunk_verdicts(rubric, per_chunk)

# --------------------------------------------------------------------------
# 3. Evidence verification (the key trust rule)
# --------------------------------------------------------------------------
def _verify_one(v: Verdict, norm_submission: str) -> Verdict:
    # missing: never keep a quote
    if v.status == "missing":
        return v.model_copy(
            update={"evidence": None, "evidence_verified": False, "fix": v.fix or DEFAULT_FIX}
        )

    quote = (v.evidence or "").strip()

    if quote and _quote_in_submission(quote, norm_submission):
        return v.model_copy(
            update={
                "evidence": quote,
                "evidence_verified": True,
                "fix": None if v.status == "met" else (v.fix or DEFAULT_FIX),
            }
        )

    # Evidence could not be verified: downgrade exactly one level.
    new_status = "partial" if v.status == "met" else "missing"
    return v.model_copy(
        update={
            "status": new_status,
            # a downgraded-to-partial verdict keeps its (unverified) quote so the
            # UI can flag it; a downgraded-to-missing verdict keeps no quote
            "evidence": (quote or None) if new_status == "partial" else None,
            "evidence_verified": False,
            "reason": f"{v.reason.rstrip()} {DOWNGRADE_NOTE}".strip(),
            "fix": v.fix or DEFAULT_FIX,
        }
    )

def verify_evidence(verdicts: list[Verdict], submission_text: str) -> list[Verdict]:
    """Check every quote against the ORIGINAL submission, set
    evidence_verified, and downgrade unsupported verdicts."""
    norm_submission = _normalise(submission_text or "")
    return [_verify_one(v, norm_submission) for v in verdicts]

def _apply_word_count_checks(
    rubric: Rubric,
    verdicts: list[Verdict],
    submission_text: str,
) -> list[Verdict]:
    """Use Python, not the LLM, to evaluate explicit word-count limits."""

    word_count = len(re.findall(
        r"\b[\w]+(?:['’-][\w]+)*\b",
        submission_text
    ))

    updated = []

    for criterion, verdict in zip(rubric.criteria, verdicts):
        requirement = criterion.text.lower()

        under_match = re.search(
            r"\b(?:under|less than|fewer than|below|at most|"
            r"no more than|maximum(?: of)?)\s*([\d,]+)\s*words?\b",
            requirement
        )

        minimum_match = re.search(
            r"\b(?:at least|minimum(?: of)?|no fewer than|"
            r"not less than)\s*([\d,]+)\s*words?\b",
            requirement
        )

        if under_match:
            limit = int(under_match.group(1).replace(",", ""))
            passed = word_count < limit
        elif minimum_match:
            limit = int(minimum_match.group(1).replace(",", ""))
            passed = word_count >= limit
        else:
            updated.append(verdict)
            continue

        status = "met" if passed else "missing"

        reason = (
            f"Python counted {word_count} words. "
            f"Requirement: {criterion.text}. "
            + ("The word-count requirement is satisfied."
               if passed else "The word-count requirement is not satisfied.")
        )

        updated.append(
            verdict.model_copy(
                update={
                    "status": status,
                    "reason": reason,
                    "fix": None if passed else (
                        verdict.fix or
                        f"Adjust the submission to meet the {criterion.text} requirement."
                    ),
                }
            )
        )

    return updated

# --------------------------------------------------------------------------
# 4. Report assembly and the full run
# --------------------------------------------------------------------------
def _build_report(rubric: Rubric, verdicts: list[Verdict]) -> Report:
    report = Report(
        rubric=rubric,
        verdicts=verdicts,
        met=sum(v.status == "met" for v in verdicts),
        partial=sum(v.status == "partial" for v in verdicts),
        missing=sum(v.status == "missing" for v in verdicts),
    )
    _check_invariants(report)
    return report

def _check_invariants(report: Report) -> None:
    criterion_ids = [c.id for c in report.rubric.criteria]
    verdict_ids = [v.criterion_id for v in report.verdicts]
    if sorted(criterion_ids) != sorted(verdict_ids):
        raise ValueError("Internal check failed: verdicts do not match the criteria.")
    if report.met + report.partial + report.missing != len(criterion_ids):
        raise ValueError("Internal check failed: status counts do not add up.")

def run(brief_text: str, submission_text: str) -> Report:
    """Full pipeline: brief -> rubric -> verdicts -> verified verdicts -> Report.

    Raises ValueError with a student-readable message for empty input.
    Provider errors raised by llm.call_llm are allowed to propagate so the
    UI can show them as friendly messages.
    """
    _require_text(brief_text, "assignment brief")
    _require_text(submission_text, "student submission")

    rubric = extract_rubric(brief_text)
    verdicts = evaluate(rubric, submission_text)
    verdicts = verify_evidence(verdicts, submission_text)
    verdicts = _apply_word_count_checks(
        rubric, verdicts, submission_text
    )
    return _build_report(rubric, verdicts)
