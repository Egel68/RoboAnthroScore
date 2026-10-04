import numpy as np
import pandas as pd

from robo_anthro_score.data import ROBOTS, TARGET_NAME, predictor_columns
from robo_anthro_score.modeling import evaluate_model, make_group_folds, run_analyses, summarize_confusion


def sample_frame(n=30):
    rows = []
    for i in range(n):
        target = [10, 50, 80][i % 3]
        for robot in ROBOTS[:2]:
            rows.append({"respondent_group": f"group_{i}", "robot": robot, TARGET_NAME: target,
                         "gender": "Жен.", "age": 25 + i % 10, "confidence": np.nan,
                         **{f: float((i + j) % 7) for j, f in enumerate([
                             "body_proportions", "posture", "limbs", "body_covering", "clothing",
                             "skull_architecture", "eyes_gaze", "facial_expression", "skin_texture",
                             "hair", "gender_presentation", "ethnic_definition", "age_presentation",
                             "impression_attractiveness", "impression_openness", "impression_warmth",
                             "impression_competence", "impression_safety"])}})
    return pd.DataFrame(rows)


def test_predictors_exclude_identifiers_and_target():
    for variant in ["appearance", "extended"]:
        columns = predictor_columns(variant)
        assert "respondent_id" not in columns
        assert "respondent_group" not in columns
        assert "name" not in columns
        assert TARGET_NAME not in columns


def test_group_folds_separate_respondents():
    frame = sample_frame()
    frame["target_class"] = np.tile(["low", "medium", "high"], 20)
    folds, support = make_group_folds(frame, n_splits=4, seed=17)
    assert support["n_splits"] == 4
    for train, test in folds:
        assert not set(frame.iloc[train].respondent_group) & set(frame.iloc[test].respondent_group)


def test_evaluation_reproducible_and_reports_metrics():
    frame = sample_frame()
    first = evaluate_model(frame, "appearance", n_splits=3, seed=8)
    second = evaluate_model(frame, "appearance", n_splits=3, seed=8)
    assert first["confusion_matrix"] == second["confusion_matrix"]
    assert first["metrics"] == second["metrics"]
    assert first["status"] == "supported"
    assert set(first["per_class"]) == {"low", "medium", "high"}
    assert all(f["status"] == "evaluated" for f in first["folds"])


def test_confusion_metrics_match_hand_computed_fixture():
    result = summarize_confusion([[2, 1, 0], [0, 1, 1], [0, 0, 2]])
    assert result["low"] == {"precision": 1.0, "recall": 2 / 3, "f1": 0.8, "support": 3}
    assert result["medium"]["precision"] == 0.5
    assert result["medium"]["recall"] == 0.5
    assert result["high"]["f1"] == 0.8


def test_insufficient_class_group_support_flagged():
    frame = sample_frame(6)
    frame[TARGET_NAME] = 10
    result = evaluate_model(frame, "appearance", n_splits=5)
    assert result["status"] == "insufficient_support"
    assert result["reason"]


def test_target_class_presence_in_each_test_fold_is_checked():
    frame = sample_frame(30)
    frame[TARGET_NAME] = [80 if i < 3 else 10 if i < 24 else 50 for i in range(30) for _ in range(2)]
    result = evaluate_model(frame, "appearance", n_splits=5, seed=4)
    assert result["status"] == "insufficient_support"
    assert "тестовых фолдах" in result["reason"]


def test_pooled_models_share_identical_group_folds():
    results = run_analyses(sample_frame(18), n_splits=3, seed=19)
    pooled = [r for r in results if r["label"].startswith("pooled_")]
    signatures = [[fold["test_groups"] for fold in result["folds"]] for result in pooled]
    assert len(pooled) == 4
    assert all(s == signatures[0] for s in signatures)
    assert all(result["importance"] for result in pooled)
