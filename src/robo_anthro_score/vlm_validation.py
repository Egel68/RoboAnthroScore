"""Strict parsing and validation for the VLM's 18-criterion JSON response."""
from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .vlm_client import VLMResponse
from .vlm_rubric import CRITERION_CODES

MAX_VALIDATION_ATTEMPTS = 3


class VLMResponseValidationError(ValueError):
    """The model response does not match the exact criteria contract."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise VLMResponseValidationError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_nonstandard_constant(value: str) -> None:
    raise VLMResponseValidationError(f"non-standard JSON constant: {value}")


def _evidence_matches_language(text: str, language: str) -> bool:
    """Require Latin/Cyrillic evidence and reject accidental third-script text."""
    latin = 0
    cyrillic = 0
    unsupported_script = 0
    for character in text:
        if not character.isalpha():
            continue
        name = unicodedata.name(character, "")
        if "LATIN" in name:
            latin += 1
        elif "CYRILLIC" in name:
            cyrillic += 1
        else:
            unsupported_script += 1
    expected, other = (cyrillic, latin) if language == "ru" else (latin, cyrillic)
    return expected > other and expected > 0 and unsupported_script == 0


def parse_criteria(content: str, language: str) -> dict[str, dict[str, int | str | None]]:
    """Parse a complete response, check evidence script, and return canonical key order."""
    if language not in {"ru", "en"}:
        raise VLMResponseValidationError("language must be 'ru' or 'en'")
    if not isinstance(content, str):
        raise VLMResponseValidationError("response content must be a JSON string")
    try:
        data = json.loads(
            content,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_nonstandard_constant,
        )
    except json.JSONDecodeError as exc:
        raise VLMResponseValidationError(f"invalid JSON: {exc.msg}") from exc

    if type(data) is not dict:
        raise VLMResponseValidationError("response must be a JSON object")
    actual_keys = set(data)
    expected_keys = set(CRITERION_CODES)
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing criteria: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected criteria: {', '.join(unexpected)}")
        raise VLMResponseValidationError("; ".join(details))

    validated: dict[str, dict[str, int | str | None]] = {}
    for code in CRITERION_CODES:
        item = data[code]
        if type(item) is not dict:
            raise VLMResponseValidationError(f"{code} must be an object")
        fields = set(item)
        if fields != {"score", "evidence"}:
            missing_fields = sorted({"score", "evidence"} - fields)
            unexpected_fields = sorted(fields - {"score", "evidence"})
            details = []
            if missing_fields:
                details.append(f"missing fields: {', '.join(missing_fields)}")
            if unexpected_fields:
                details.append(f"unexpected fields: {', '.join(unexpected_fields)}")
            raise VLMResponseValidationError(f"{code}: " + "; ".join(details))

        score = item["score"]
        if score is not None and (type(score) is not int or not 0 <= score <= 7):
            raise VLMResponseValidationError(f"{code}.score must be an integer from 0 to 7 or null")
        evidence = item["evidence"]
        if not isinstance(evidence, str) or not evidence.strip():
            raise VLMResponseValidationError(f"{code}.evidence must be a non-empty string")
        evidence = evidence.strip()
        if not _evidence_matches_language(evidence, language):
            raise VLMResponseValidationError(f"{code}.evidence does not appear to be in {language}")
        validated[code] = {"score": score, "evidence": evidence}
    return validated


class ExtractionClient(Protocol):
    def extract(
        self,
        photo_path: str | Path,
        language: str = "ru",
        retry_feedback: bool = False,
    ) -> VLMResponse: ...


@dataclass(frozen=True, slots=True)
class ValidatedVLMResult:
    criteria: dict[str, dict[str, int | str | None]]
    response: VLMResponse
    attempts: int

    def metadata(self) -> dict[str, str | int]:
        return {**self.response.metadata(), "validation_attempts": self.attempts}


def extract_validated(
    client: ExtractionClient,
    photo_path: str | Path,
    language: str = "ru",
    max_attempts: int = MAX_VALIDATION_ATTEMPTS,
) -> ValidatedVLMResult:
    """Retry invalid model JSON a bounded number of times; never return partial criteria."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    for attempt in range(1, max_attempts + 1):
        response = client.extract(photo_path, language=language, retry_feedback=attempt > 1)
        try:
            criteria = parse_criteria(response.content, language=language)
        except VLMResponseValidationError as exc:
            if attempt == max_attempts:
                raise VLMResponseValidationError(
                    f"VLM returned an invalid criteria object after {max_attempts} attempts: {exc}"
                ) from exc
            continue
        return ValidatedVLMResult(criteria=criteria, response=response, attempts=attempt)
    raise AssertionError("unreachable")
