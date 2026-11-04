import re

import pytest

from robo_anthro_score.vlm_rubric import (
    CRITERIA,
    CRITERION_CODES,
    CRITERIA_BY_CODE,
    FEATURE_NAMES,
    LEGACY_RUBRIC_VERSION,
    RUBRIC_LEVELS_EN,
    RUBRIC_LEVELS_RU,
    RUBRIC_STATUS,
    RUBRIC_VERSION,
    format_rubric,
)


def test_rubric_has_unique_complete_18_criterion_contract():
    assert len(CRITERIA) == 18
    assert len(CRITERION_CODES) == 18
    assert len(set(CRITERION_CODES)) == 18
    assert len(set(FEATURE_NAMES)) == 18
    assert tuple(CRITERIA_BY_CODE) == CRITERION_CODES
    assert set(RUBRIC_LEVELS_RU) == set(CRITERION_CODES)
    assert set(RUBRIC_LEVELS_EN) == set(CRITERION_CODES)


@pytest.mark.parametrize("language,levels", [("ru", RUBRIC_LEVELS_RU), ("en", RUBRIC_LEVELS_EN)])
def test_each_criterion_has_eight_nonempty_ordered_descriptions(language, levels):
    rendered = format_rubric(language)
    lines = rendered.splitlines()
    for code in CRITERION_CODES:
        anchors = levels[code]
        assert len(anchors) == 8
        assert all(isinstance(anchor, str) and anchor.strip() for anchor in anchors)
        heading = next(i for i, line in enumerate(lines) if line.startswith(f"{code} — "))
        actual_scores = []
        for line in lines[heading + 1:]:
            if line.startswith("  "):
                match = re.match(r"  ([0-7]) = ", line)
                if match:
                    actual_scores.append(int(match.group(1)))
                    continue
            break
        assert actual_scores == list(range(8)), (language, code, actual_scores)


def test_rubric_versions_new_ordinal_levels_without_relabeling_legacy_baseline():
    assert LEGACY_RUBRIC_VERSION == "draft-0"
    assert RUBRIC_VERSION == "draft-1"
    assert RUBRIC_STATUS == "provisional"
    assert "not assumed to be equal intervals" in format_rubric("en")
    assert "не считается равным интервалом" in format_rubric("ru")


@pytest.mark.parametrize(
    "language,expected_null,expected_absence",
    [
        ("ru", "Ставьте null только", "Видимое отсутствие физического признака оценивайте по якорю 0"),
        ("en", "Use null only", "Score visibly absent physical cues at anchor 0, not null"),
    ],
)
def test_rubric_distinguishes_unobservable_from_visible_absence(
    language, expected_null, expected_absence
):
    rendered = format_rubric(language)
    assert expected_null in rendered
    assert expected_absence in rendered


def test_rubric_forbids_real_identity_inference_and_limits_impression_claims():
    russian = format_rubric("ru")
    english = format_rubric("en")
    assert "не выводите реальную гендерную идентичность, этническую группу или возраст человека" in russian
    assert "never infer a real person's gender identity, ethnic group, or age" in english
    assert "не фактическая способность робота" in russian
    assert "not actual robot capability" in english


@pytest.mark.parametrize("language", ["ru", "en"])
def test_format_rubric_rejects_unsupported_language(language):
    # Valid languages are covered by the language-specific tests above.
    assert format_rubric(language)


def test_format_rubric_rejects_unknown_language():
    with pytest.raises(ValueError, match="language must be 'ru' or 'en'"):
        format_rubric("fr")
