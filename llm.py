"""Groq-backed structured LLM interface for RubricGuard.

Set GROQ_API_KEY in the environment (or Streamlit secrets) before calling.
The API key is never logged or included in user-facing exceptions.
"""
from __future__ import annotations

import json
import os
from typing import TypeVar

from pydantic import BaseModel, ValidationError

try:
    from groq import Groq
except ImportError:  # Gives a clear message when dependencies are not installed.
    Groq = None  # type: ignore[assignment,misc]


T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "llama-3.3-70b-versatile"


class LLMError(RuntimeError):
    """Safe, user-readable error raised for configuration or provider failures."""


def _get_client():
    """Create a Groq client from the environment without exposing the secret."""
    if Groq is None:
        raise LLMError("Groq package is not installed. Run: pip install groq")
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise LLMError(
            "Groq API key is not configured. Add GROQ_API_KEY to your environment "
            "or Streamlit secrets."
        )
    return Groq(api_key=api_key)


def _request_json(client, model: str, system: str, user: str, schema: type[T]) -> T:
    """Ask Groq for JSON and validate it against the requested Pydantic model."""
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    response = client.chat.completions.create(
        model=model,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    f"{system}\n\n"
                    "Return only one valid JSON object matching this JSON schema. "
                    "Do not add Markdown fences or commentary:\n"
                    f"{schema_json}"
                ),
            },
            {"role": "user", "content": user},
        ],
    )
    content = response.choices[0].message.content
    if not content or not content.strip():
        raise ValueError("The model returned an empty response.")
    return schema.model_validate_json(content)


def call_llm(system: str, user: str, schema: type[T]) -> T:
    """Call Groq and return a validated Pydantic object.

    Invalid structured output is retried once. Provider/network failures are
    converted into safe, readable LLMError messages.
    """
    if not isinstance(system, str) or not system.strip():
        raise ValueError("system prompt must be a non-empty string.")
    if not isinstance(user, str) or not user.strip():
        raise ValueError("user prompt must be a non-empty string.")
    if not isinstance(schema, type) or not issubclass(schema, BaseModel):
        raise TypeError("schema must be a Pydantic BaseModel class.")

    client = _get_client()
    model = os.getenv("GROQ_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

    for attempt in range(2):
        try:
            retry_instruction = (
                "\n\nYour previous response did not validate. Correct the JSON and "
                "return a complete valid object matching the schema."
                if attempt == 1
                else ""
            )
            return _request_json(
                client, model, system, user + retry_instruction, schema
            )
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            if attempt == 0:
                continue
            raise LLMError(
                "Groq returned structured data that could not be validated after "
                "one retry. Please try again or check the prompt."
            ) from exc
        except Exception as exc:
            # Avoid passing provider exception text through: it may contain request details.
            status_code = getattr(exc, "status_code", None)
            if status_code == 401:
                message = "Groq authentication failed. Check the GROQ_API_KEY secret."
            elif status_code == 429:
                message = "Groq rate limit reached. Wait a little and try again."
            elif status_code in (500, 502, 503, 504):
                message = "Groq is temporarily unavailable. Please try again shortly."
            else:
                message = "Could not reach Groq. Check your connection and provider settings."
            raise LLMError(message) from exc

    raise LLMError("Unable to obtain a valid response from Groq.")  # Defensive fallback.
