import json

import pytest

from robo_anthro_score.vlm_client import VLMResponse
from robo_anthro_score.vlm_rubric import CRITERION_CODES
from robo_anthro_score.vlm_validation import (
    VLMResponseValidationError,
    extract_validated,
    parse_criteria,
)


def _valid_criteria(language="en"):
    evidence = (lambda code: f"Видимая деталь дизайна критерия {code}.") if language == "ru" else (
        lambda code: f"Visible design detail for {code}."
    )
    return {
        code: {"score": index % 8, "evidence": evidence(code)}
        for index, code in enumerate(CRITERION_CODES)
    }


def test_parse_accepts_exact_18_criteria_and_explanatory_null_in_canonical_order():
    payload = _valid_criteria()
    payload["F02"] = {"score": None, "evidence": "The eye region is not visible in this crop."}
    reversed_payload = dict(reversed(list(payload.items())))

    result = parse_criteria(json.dumps(reversed_payload), language="en")

    assert tuple(result) == CRITERION_CODES
    assert len(result) == 18
    assert result["F02"] == {"score": None, "evidence": "The eye region is not visible in this crop."}
    assert result["D02"]["score"] in range(8)


def test_parse_enforces_selected_evidence_language():
    russian_payload = _valid_criteria(language="ru")
    assert len(parse_criteria(json.dumps(russian_payload), language="ru")) == 18
    with pytest.raises(VLMResponseValidationError, match=r"P01\.evidence.*en"):
        parse_criteria(json.dumps(russian_payload), language="en")


def test_parse_rejects_unrequested_third_script_in_evidence():
    payload = _valid_criteria(language="ru")
    payload["E02"]["evidence"] = "Видимая деталь: 既有开放性."

    with pytest.raises(VLMResponseValidationError, match=r"E02\.evidence.*ru"):
        parse_criteria(json.dumps(payload), language="ru")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda data: data.pop("P05"), "missing criteria: P05"),
        (lambda data: data.update({"X99": {"score": 1, "evidence": "unexpected"}}),
         "unexpected criteria: X99"),
        (lambda data: data["P01"].update({"extra": "not allowed"}), "P01: unexpected fields: extra"),
        (lambda data: data["P01"].update({"score": 8}), "P01.score"),
        (lambda data: data["P01"].update({"score": "4"}), "P01.score"),
        (lambda data: data["P01"].update({"score": True}), "P01.score"),
        (lambda data: data["P01"].update({"evidence": "  "}), "P01.evidence"),
        (lambda data: data["P01"].update({"evidence": 4}), "P01.evidence"),
    ],
)
def test_parse_rejects_invalid_criterion_objects(mutate, message):
    payload = _valid_criteria()
    mutate(payload)

    with pytest.raises(VLMResponseValidationError, match=message):
        parse_criteria(json.dumps(payload), language="en")


def test_parse_rejects_malformed_and_duplicate_json():
    with pytest.raises(VLMResponseValidationError, match="invalid JSON"):
        parse_criteria("{not-json", language="en")
    with pytest.raises(VLMResponseValidationError, match="duplicate JSON field: P01"):
        parse_criteria('{"P01": {}, "P01": {}}', language="en")


class _SequenceClient:
    def __init__(self, contents):
        self.contents = iter(contents)
        self.calls = []

    def extract(self, photo_path, language="ru", retry_feedback=False):
        self.calls.append((photo_path, language, retry_feedback))
        return VLMResponse(
            content=next(self.contents),
            model="fake-vlm",
            language=language,
        )


def test_extract_validated_retries_once_and_returns_only_complete_result():
    client = _SequenceClient(["not-json", json.dumps(_valid_criteria())])

    result = extract_validated(client, "robot.png", language="en", max_attempts=2)

    assert len(result.criteria) == 18
    assert result.attempts == 2
    assert client.calls == [
        ("robot.png", "en", False),
        ("robot.png", "en", True),
    ]
    assert result.metadata()["rubric_status"] == "provisional"
    assert result.metadata()["validation_attempts"] == 2


def test_extract_validated_never_returns_partial_result_after_retry_limit():
    client = _SequenceClient(["{}", "{}"])

    with pytest.raises(VLMResponseValidationError, match="after 2 attempts"):
        extract_validated(client, "robot.png", max_attempts=2)

    assert len(client.calls) == 2
    assert client.calls[-1][2] is True


def test_extract_validated_requires_positive_attempt_limit():
    with pytest.raises(ValueError, match="at least 1"):
        extract_validated(_SequenceClient([]), "robot.png", max_attempts=0)
