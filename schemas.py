"""Shared Pydantic data models for RubricGuard. Requires Pydantic v2."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CriterionCategory = Literal["content", "format", "technical", "submission"]
Priority = Literal["must", "should", "nice"]
VerdictStatus = Literal["met", "partial", "missing"]


class StrictModel(BaseModel):
    """Base model that rejects unexpected fields and strips surrounding whitespace."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Criterion(StrictModel):
    """One testable requirement extracted from an assignment brief."""
    id: str = Field(min_length=1, description="Unique criterion ID, for example C1.")
    text: str = Field(min_length=1, description="One testable requirement.")
    category: CriterionCategory
    priority: Priority = "must"


class Rubric(StrictModel):
    """Complete checklist generated from the assignment brief."""
    title: str = Field(min_length=1)
    criteria: list[Criterion] = Field(min_length=1, max_length=40)

    @model_validator(mode="after")
    def criterion_ids_must_be_unique(self) -> "Rubric":
        ids = [criterion.id for criterion in self.criteria]
        if len(ids) != len(set(ids)):
            raise ValueError("Criterion IDs must be unique.")
        return self


class Verdict(StrictModel):
    """Evaluation result for one criterion."""
    criterion_id: str = Field(min_length=1)
    status: VerdictStatus
    evidence: str | None = None
    evidence_verified: bool = False
    reason: str = Field(min_length=1)
    fix: str | None = None

    @field_validator("status", mode="before")
    @classmethod
    def _lower_status(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("evidence", "fix", mode="before")
    @classmethod
    def _blank_to_none(cls, value):
        if isinstance(value, str) and value.strip().lower() in ("", "n/a", "na", "none", "null"):
            return None
        return value

    @model_validator(mode="after")
    def normalise_by_status(self) -> "Verdict":
        if self.status == "missing":
            self.evidence = None
        if self.status == "met":
            self.fix = None
        return self


class VerdictList(StrictModel):
    """Collection of criterion verdicts returned by the evaluator."""
    verdicts: list[Verdict]


class Report(StrictModel):
    """Final report consumed by the Streamlit UI and export functions."""
    rubric: Rubric
    verdicts: list[Verdict]
    met: int = Field(ge=0)
    partial: int = Field(ge=0)
    missing: int = Field(ge=0)

    @model_validator(mode="after")
    def report_counts_and_verdicts_must_match(self) -> "Report":
        criteria_ids = [criterion.id for criterion in self.rubric.criteria]
        verdict_ids = [verdict.criterion_id for verdict in self.verdicts]
        if len(verdict_ids) != len(set(verdict_ids)):
            raise ValueError("Each criterion must have exactly one verdict; duplicate verdict IDs found.")
        if set(verdict_ids) != set(criteria_ids):
            raise ValueError("Verdict IDs must match rubric criterion IDs exactly.")
        if self.met + self.partial + self.missing != len(self.rubric.criteria):
            raise ValueError("Report status counts must add up to the number of rubric criteria.")
        actual = {
            "met": sum(v.status == "met" for v in self.verdicts),
            "partial": sum(v.status == "partial" for v in self.verdicts),
            "missing": sum(v.status == "missing" for v in self.verdicts),
        }
        expected = {"met": self.met, "partial": self.partial, "missing": self.missing}
        if actual != expected:
            raise ValueError("Report counts do not match the verdict statuses.")
        return self
