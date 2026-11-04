from copy import deepcopy

import pandas as pd
import pytest

from robo_anthro_score.data import TARGET_NAME
from robo_anthro_score.regression import REGRESSION_FEATURE_SETS, _validated_frame
from robo_anthro_score.vlm_audit import (
    AI_AUDIT_REFERENCE_TYPE,
    AUDIT_PHOTO_IDS,
    AUDIT_SCHEMA_VERSION,
    EXPERT_SURVEY_REFERENCE_TYPE,
    AuditSchemaError,
    validate_ai_audit_annotation,
    validate_ai_audit_document,
)
from robo_anthro_score.vlm_rubric import CRITERION_CODES, RUBRIC_VERSION


def _annotation(photo_id):
    return {
        "reference_type": AI_AUDIT_REFERENCE_TYPE,
        "photo_id": photo_id,
        "photo_sha256": "a" * 64,
        "evaluator": {"kind": "ai_model", "id": "independent-auditor-v1"},
        "rubric_version": RUBRIC_VERSION,
        "prompt_version": "independent-ai-audit-v1",
        "created_at": "2026-11-03T14:00:00+03:00",
        "criteria": {
            code: {
                "score": None if code == "F02" else index % 8,
                "evidence": f"Visible cue for {code} is assessed from this image.",
            }
            for index, code in enumerate(CRITERION_CODES)
        },
    }


def _document():
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "annotations": [_annotation(photo_id) for photo_id in AUDIT_PHOTO_IDS],
    }


def _training_frame(reference_types):
    rows = []
    for index, reference_type in enumerate(reference_types):
        rows.append({
            "reference_type": reference_type,
            "respondent_group": f"respondent-{index}",
            "robot": "robot_1",
            TARGET_NAME: 42.0,
            **{feature: float(index % 8) for feature in REGRESSION_FEATURE_SETS["criteria"]},
        })
    return rows


def test_ai_audit_annotations_have_required_per_photo_provenance_and_18_scores():
    document = _document()

    validated = validate_ai_audit_document(document)

    assert validated is document
    assert len(document["annotations"]) == 7
    for annotation in document["annotations"]:
        checked = validate_ai_audit_annotation(annotation)
        assert checked["reference_type"] == "independent_ai_audit"
        assert len(checked["photo_sha256"]) == 64
        assert checked["evaluator"]["kind"] == "ai_model"
        assert checked["rubric_version"] == RUBRIC_VERSION
        assert checked["prompt_version"]
        assert checked["created_at"].endswith("+03:00")
        assert tuple(checked["criteria"]) == CRITERION_CODES
        assert checked["criteria"]["F02"]["score"] is None


@pytest.mark.parametrize(
    "mutate",
    [
        lambda annotation: annotation.update({"reference_type": "expert_median"}),
        lambda annotation: annotation.update({"photo_sha256": "not-a-hash"}),
        lambda annotation: annotation.update({"photo_id": "robot_8"}),
        lambda annotation: annotation.update({"prompt_version": "  "}),
        lambda annotation: annotation.update({"created_at": "2026-11-03T14:00:00"}),
        lambda annotation: annotation["evaluator"].update({"kind": "human_expert"}),
        lambda annotation: annotation["criteria"].update({"X99": {"score": 1, "evidence": "unexpected"}}),
        lambda annotation: annotation["criteria"]["P01"].update({"score": True}),
        lambda annotation: annotation["criteria"]["P01"].update({"evidence": " "}),
    ],
)
def test_invalid_provenance_and_criterion_values_are_rejected(mutate):
    annotation = deepcopy(_annotation("robot_1"))
    mutate(annotation)

    with pytest.raises(AuditSchemaError):
        validate_ai_audit_annotation(annotation)


def test_ai_audit_document_rejects_expert_medians_or_mixed_reference_sources():
    document = _document()
    document["expert_medians"] = {"robot_1": {"P01": 4}}
    with pytest.raises(AuditSchemaError, match="keep expert references separate"):
        validate_ai_audit_document(document)

    mixed = _document()
    mixed["annotations"][0]["reference_type"] = "expert_median"
    with pytest.raises(AuditSchemaError, match="expert labels belong in a separate source"):
        validate_ai_audit_document(mixed)


def test_ai_audit_and_expert_median_sources_are_rejected_as_regression_training_rows():
    ai_audit = _training_frame([AI_AUDIT_REFERENCE_TYPE])
    mixed_sources = _training_frame([EXPERT_SURVEY_REFERENCE_TYPE, AI_AUDIT_REFERENCE_TYPE])
    expert_medians = _training_frame(["expert_median"])

    for rows in (ai_audit, mixed_sources, expert_medians):
        with pytest.raises(AuditSchemaError, match="expert_survey records only"):
            _validated_frame(pd.DataFrame(rows), "criteria")


def test_expert_survey_source_is_accepted_as_the_training_source():
    frame = pd.DataFrame(_training_frame([EXPERT_SURVEY_REFERENCE_TYPE]))

    validated = _validated_frame(frame, "criteria")

    assert len(validated) == 1
    assert set(validated["reference_type"]) == {EXPERT_SURVEY_REFERENCE_TYPE}
