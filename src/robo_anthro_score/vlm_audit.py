"""Strict provenance and source-separation checks for calibration annotations."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Final

from .vlm_rubric import CRITERION_CODES

AI_AUDIT_REFERENCE_TYPE: Final = "independent_ai_audit"
EXPERT_SURVEY_REFERENCE_TYPE: Final = "expert_survey"
AUDIT_SCHEMA_VERSION: Final = "1.0"
AUDIT_PHOTO_IDS: Final = tuple(f"robot_{index}" for index in range(1, 8))
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PHOTO_ID = re.compile(r"^robot_[1-7]$")
_ANNOTATION_FIELDS = frozenset({
    "reference_type",
    "photo_id",
    "photo_sha256",
    "evaluator",
    "rubric_version",
    "prompt_version",
    "created_at",
    "criteria",
})


class AuditSchemaError(ValueError):
    """An AI audit annotation is incomplete, invalid, or mixed with another source."""


def _nonempty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AuditSchemaError(f"{field} must be a non-empty string")
    return value.strip()


def validate_ai_audit_annotation(annotation: Any) -> dict[str, Any]:
    """Validate one AI-only image annotation with complete per-image provenance."""
    if type(annotation) is not dict:
        raise AuditSchemaError("AI audit annotation must be an object")
    if set(annotation) != _ANNOTATION_FIELDS:
        missing = sorted(_ANNOTATION_FIELDS - set(annotation))
        extra = sorted(set(annotation) - _ANNOTATION_FIELDS)
        raise AuditSchemaError(f"annotation fields mismatch (missing={missing}, extra={extra})")
    if annotation["reference_type"] != AI_AUDIT_REFERENCE_TYPE:
        raise AuditSchemaError(
            f"reference_type must be {AI_AUDIT_REFERENCE_TYPE!r}; expert labels belong in a separate source"
        )
    photo_id = _nonempty_string(annotation["photo_id"], "photo_id")
    if not _PHOTO_ID.fullmatch(photo_id):
        raise AuditSchemaError("photo_id must be one of robot_1 through robot_7")
    photo_sha256 = _nonempty_string(annotation["photo_sha256"], "photo_sha256")
    if not _SHA256.fullmatch(photo_sha256):
        raise AuditSchemaError("photo_sha256 must be a lowercase 64-character SHA-256 hex digest")

    evaluator = annotation["evaluator"]
    if type(evaluator) is not dict or set(evaluator) != {"kind", "id"}:
        raise AuditSchemaError("evaluator must contain exactly kind and id")
    if evaluator["kind"] != "ai_model":
        raise AuditSchemaError("independent_ai_audit evaluator.kind must be 'ai_model'")
    _nonempty_string(evaluator["id"], "evaluator.id")
    _nonempty_string(annotation["rubric_version"], "rubric_version")
    _nonempty_string(annotation["prompt_version"], "prompt_version")

    created_at = _nonempty_string(annotation["created_at"], "created_at")
    try:
        timestamp = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise AuditSchemaError("created_at must be an ISO-8601 timestamp") from exc
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise AuditSchemaError("created_at must include a timezone offset")

    criteria = annotation["criteria"]
    if type(criteria) is not dict or set(criteria) != set(CRITERION_CODES):
        raise AuditSchemaError("criteria must contain exactly the 18 expected criterion codes")
    for code in CRITERION_CODES:
        item = criteria[code]
        if type(item) is not dict or set(item) != {"score", "evidence"}:
            raise AuditSchemaError(f"{code} must contain exactly score and evidence")
        score = item["score"]
        if score is not None and (type(score) is not int or not 0 <= score <= 7):
            raise AuditSchemaError(f"{code}.score must be an integer from 0 to 7 or null")
        _nonempty_string(item["evidence"], f"{code}.evidence")
    return annotation


def validate_ai_audit_document(document: Any) -> dict[str, Any]:
    """Validate a complete seven-photo audit; its strict shape excludes expert labels."""
    if type(document) is not dict or set(document) != {"schema_version", "annotations"}:
        raise AuditSchemaError(
            "AI audit document must contain only schema_version and annotations; keep expert references separate"
        )
    if document["schema_version"] != AUDIT_SCHEMA_VERSION:
        raise AuditSchemaError(f"schema_version must be {AUDIT_SCHEMA_VERSION!r}")
    annotations = document["annotations"]
    if type(annotations) is not list or len(annotations) != len(AUDIT_PHOTO_IDS):
        raise AuditSchemaError("annotations must contain exactly seven image records")
    for annotation in annotations:
        validate_ai_audit_annotation(annotation)
    photo_ids = [annotation["photo_id"] for annotation in annotations]
    if len(set(photo_ids)) != len(photo_ids):
        raise AuditSchemaError("each photo_id may appear only once")
    if set(photo_ids) != set(AUDIT_PHOTO_IDS):
        raise AuditSchemaError("audit must cover exactly robot_1 through robot_7")
    return document


def require_expert_survey_source(reference_types: Any) -> None:
    """Reject AI audits or mixed reference sources at the training boundary."""
    if isinstance(reference_types, str):
        observed = {reference_types}
    else:
        try:
            observed = {value for value in reference_types if value is not None}
        except TypeError as exc:
            raise AuditSchemaError("reference_type values must be iterable strings") from exc
    if observed != {EXPERT_SURVEY_REFERENCE_TYPE}:
        raise AuditSchemaError(
            "regression training accepts expert_survey records only; independent AI audits and "
            "expert medians are evaluation references, not training rows"
        )
