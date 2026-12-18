# Expected results for the sample pairs

Each pair has deliberately planted gaps. After running a pair through RubricGuard, the report
should flag every gap listed below. Other criteria should normally come back as met.
AI output can vary slightly between runs, so judge by the planted gaps, not exact wording.

## 1. University report - `report_brief.pdf` / `report_submission.pdf`

| Planted gap | Brief requirement | Expected status |
|---|---|---|
| No References section | At least five references | missing |
| Word count below minimum (about 250 words vs 800 required) | At least 800 words | missing |
| No Conclusion | Conclusion with findings and one recommendation | missing |

Should be met: title/author/ID, Introduction, two or more technologies, real-world example (Walmart), challenges section.

## 2. Python lab - `lab_brief.txt` / `lab_submission.py`

| Planted gap | Brief requirement | Expected status |
|---|---|---|
| No input validation (float() crashes on text; 0-100 never checked) | Validate all input | missing |
| Missing docstrings (only `main()` has one) | Every function has a docstring | partial (or missing) |
| README not addressed | Submit a README.md explaining how to run | missing |

Should be met: `calculate_average`, `letter_grade`, loop until "done", `main()` plus `__main__` guard, prints average and grade.

## 3. Freelance copy - `freelance_brief.txt` / `freelance_submission.txt`

| Planted gap | Brief requirement | Expected status |
|---|---|---|
| No call-to-action (no order/call prompt or phone number) | Clear call-to-action with 0300-555-0142 | missing |
| Tone not followed (formal, corporate, third person, jargon) | Warm, friendly, "we", no corporate jargon | missing or partial |

Should be met: headline under 10 words, three services, opening hours, location, under 300 words.

## JSON files

- `mock_report.json` - Python lab pair. For UI development. Includes one verdict with
  `evidence_verified: false` (a downgraded verdict) so the UI can show unverified evidence.
- `cached_report.json` - University report pair. Demo fallback when no API is available.
  Every quote is verified against the submission text.

Both files validate with `Report.model_validate_json(...)`.
