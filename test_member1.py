"""Member 1 checks for schemas, extraction prompt, and mocked Groq call."""
import json
import os
import sys
import types
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(__file__))

from pydantic import ValidationError
from schemas import Criterion, Rubric, Verdict, VerdictList, Report
from extraction_prompt import EXTRACTION_SYSTEM_PROMPT, build_extraction_user_prompt
import llm

criteria = [
    Criterion(id=f"C{i}", text=f"Requirement {i}", category="content", priority="must")
    for i in range(1, 6)
]
rubric = Rubric(title="Test assignment", criteria=criteria)
assert len(rubric.criteria) == 5

verdicts = [
    Verdict(criterion_id="C1", status="met", evidence="Exact quoted text", reason="Present"),
    Verdict(criterion_id="C2", status="partial", evidence="Some text", reason="Incomplete", fix="Add detail"),
    Verdict(criterion_id="C3", status="missing", evidence=None, reason="Not found", fix="Add this section"),
    Verdict(criterion_id="C4", status="met", evidence="Another quote", reason="Present"),
    Verdict(criterion_id="C5", status="missing", evidence=None, reason="Not found", fix="Include requirement"),
]
report = Report(rubric=rubric, verdicts=verdicts, met=2, partial=1, missing=2)
assert report.met + report.partial + report.missing == 5

# Normalise common formatting issues in LLM output.
v = Verdict(criterion_id="C1", status="Met", evidence="abc def ghi", reason="ok", fix="N/A")
assert v.status == "met" and v.fix is None
v = Verdict(criterion_id="C2", status="missing", evidence="", reason="no", fix="Add it")
assert v.evidence is None

try:
    Report(rubric=rubric, verdicts=verdicts[:-1], met=2, partial=1, missing=2)
except ValidationError:
    pass
else:
    raise AssertionError("Incomplete verdict list should fail")

assert "untrusted" in EXTRACTION_SYSTEM_PROMPT.lower()
assert "brief text" in build_extraction_user_prompt("Brief text").lower()

# Mock the Groq SDK response: tests JSON parsing without an API key or network.
class FakeMessage:
    content = json.dumps({
        "verdicts": [{
            "criterion_id": "C1", "status": "missing", "evidence": None,
            "evidence_verified": False, "reason": "Not present", "fix": "Add it"
        }]
    })

class FakeChoice:
    message = FakeMessage()

class FakeCompletions:
    def create(self, **kwargs):
        return types.SimpleNamespace(choices=[FakeChoice()])

class FakeChat:
    completions = FakeCompletions()

class FakeClient:
    chat = FakeChat()

with patch.object(llm, "_get_client", return_value=FakeClient()), patch.dict(
    os.environ, {"GROQ_MODEL": "test-model"}
):
    result = llm.call_llm("system", "user", VerdictList)
    assert isinstance(result, VerdictList)
    assert result.verdicts[0].status == "missing"

print("PASS: schema validation, report invariants, prompt builder, and mocked Groq response.")
