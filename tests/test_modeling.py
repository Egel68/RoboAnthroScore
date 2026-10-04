import numpy as np
import pandas as pd

from robo_anthro_score.data import ROBOTS, TARGET_NAME, predictor_columns
from robo_anthro_score.modeling import (SHAP_BACKGROUND_ROWS, SHAP_GROUPS_PER_FOLD,
                                        _aggregate_shap_for_outputs, _sample_group_rows,
                                        evaluate_model, make_group_folds, run_analyses, summarize_confusion)
from robo_anthro_score.calibration import calibration_summary, risk_for_probabilities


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


def test_shap_sampling_is_bounded_deterministic_and_group_aware():
    groups = pd.Series([f"g{i}" for i in range(20) for _ in range(2)])
    frame = pd.DataFrame({"x": np.arange(len(groups))})
    background_a, n_background = _sample_group_rows(frame, groups, SHAP_BACKGROUND_ROWS, 37)
    background_b, _ = _sample_group_rows(frame, groups, SHAP_BACKGROUND_ROWS, 37)
    explain_a, n_explain = _sample_group_rows(frame, groups, SHAP_GROUPS_PER_FOLD, 91)
    explain_b, _ = _sample_group_rows(frame, groups, SHAP_GROUPS_PER_FOLD, 91)
    assert background_a.equals(background_b)
    assert explain_a.equals(explain_b)
    assert n_background <= SHAP_BACKGROUND_ROWS and n_explain == SHAP_GROUPS_PER_FOLD
    assert len(background_a) == n_background and len(explain_a) == n_explain


def test_shap_probability_outputs_are_class_specific_and_aggregated():
    background = pd.DataFrame({"x": [0.0, 1.0], "z": [1.0, 0.0]})
    explain = pd.DataFrame({"x": [0.25, 0.75], "z": [0.75, 0.25]})
    predict = lambda values: np.column_stack((1 - values[:, 0], values[:, 0] * 0.6, values[:, 0] * 0.4))
    first = _aggregate_shap_for_outputs(predict, background, explain, "base_probability", 17, 1, 2,
                                        max_evals=5)
    second = _aggregate_shap_for_outputs(predict, background, explain, "base_probability", 17, 1, 2,
                                         max_evals=5)
    stable_fields = ("feature", "output_type", "class", "mean_abs_shap", "n_explanations",
                     "n_background_rows", "n_background_groups", "fold")
    assert [{key: row[key] for key in stable_fields} for row in first] == [
        {key: row[key] for key in stable_fields} for row in second]
    assert {row["class"] for row in first} == {"low", "medium", "high"}
    assert {row["output_type"] for row in first} == {"base_probability"}
    assert all(row["mean_abs_shap"] >= 0 for row in first)
    assert all("respondent" not in row and "values" not in row for row in first)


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
    assert first["shap_status"] == "supported"
    assert all(fold["shap_status"] == "supported" for fold in first["shap_fold_status"])
    assert {fold["shap_background_groups"] for fold in first["shap_fold_status"]} == {SHAP_BACKGROUND_ROWS}
    assert {fold["shap_explanation_groups"] for fold in first["shap_fold_status"]} == {SHAP_GROUPS_PER_FOLD}
    assert {item["output_type"] for item in first["shap_importance"]} == {
        "base_probability", "calibrated_probability"}
    assert {item["class"] for item in first["shap_importance"]} == {"low", "medium", "high"}
    assert all(item["fold_count"] == 3 for item in first["shap_importance"])
    assert all(item["fold_count"] == 3 for item in first["importance"])
    assert first["calibration"]["class_order"] == ["low", "medium", "high"]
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


def test_calibration_metrics_and_cluster_bootstrap_are_reproducible():
    y = np.array(["low", "medium", "high"] * 12)
    groups = np.repeat([f"g{i}" for i in range(12)], 3)
    probabilities = np.tile(np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]), (12, 1))
    first = calibration_summary(y, probabilities, groups, seed=71, bootstrap_samples=80)
    second = calibration_summary(y, probabilities, groups, seed=71, bootstrap_samples=80)
    assert np.isclose(first["brier_score"], 0.06)
    assert first["log_loss"] > 0
    assert np.isclose(first["top_label_ece_equal_width_5_bins"], 0.2)
    assert first["metric_ci95"] == second["metric_ci95"]
    assert set(first["metric_ci95"]) == {"brier_score", "log_loss", "top_label_ece_equal_width_5_bins"}
    assert first["accuracy_ci95"] == second["accuracy_ci95"]
    assert first["reliability_bins"][0]["status"] == "supported"
    assert first["reliability_bins"][0]["n_groups"] == 12
    assert first["reliability_bins"][0]["accuracy_ci95"] is not None


def test_group_bootstrap_intervals_vary_with_seed_for_heterogeneous_clusters():
    y = np.array(["low", "medium", "high"] * 10)
    groups = np.repeat([f"g{i}" for i in range(10)], 3)
    probabilities = np.tile(np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]), (10, 1))
    probabilities[::6] = [0.1, 0.8, 0.1]
    first = calibration_summary(y, probabilities, groups, seed=17, bootstrap_samples=50)
    second = calibration_summary(y, probabilities, groups, seed=17, bootstrap_samples=50)
    third = calibration_summary(y, probabilities, groups, seed=99, bootstrap_samples=50)
    assert first["metric_ci95"] == second["metric_ci95"]
    assert first["metric_ci95"] != third["metric_ci95"]


def test_calibration_metrics_match_perfect_endpoint_probabilities():
    y = np.array(["low", "medium", "high"] * 10)
    groups = np.repeat([f"g{i}" for i in range(30)], 1)
    probabilities = np.eye(3)[[0, 1, 2] * 10].astype(float)
    summary = calibration_summary(y, probabilities, groups, seed=11, bootstrap_samples=40)
    assert np.isclose(summary["brier_score"], 0.0)
    assert np.isclose(summary["log_loss"], 0.0)
    assert np.isclose(summary["top_label_ece_equal_width_5_bins"], 0.0)
    assert summary["reliability_bins"] == [{
        "lower": 0.8, "upper": 1.0, "n_predictions": 30, "n_groups": 30,
        "mean_confidence": 1.0, "accuracy": 1.0, "error_rate": 0.0,
        "accuracy_ci95": [1.0, 1.0], "status": "supported"}]


def test_inner_group_folds_reduce_for_rare_class_and_fail_explicitly_when_unsupported():
    from robo_anthro_score.modeling import _inner_oof_probabilities

    frame = sample_frame(30).reset_index(drop=True)
    group_labels = np.repeat(["low"] * 14 + ["medium"] * 14 + ["high"] * 2, 2)
    y = pd.Series(group_labels)
    groups = frame["respondent_group"].astype(str)
    X = frame[predictor_columns("appearance")]
    first = _inner_oof_probabilities(X, y, groups, 5, 41)
    second = _inner_oof_probabilities(X, y, groups, 5, 41)
    assert first[0] is not None, first[2]
    assert first[1] == 2  # The rare class limits inner folds deterministically.
    assert first[1] == second[1]
    assert first[2] == second[2] is None
    np.testing.assert_allclose(first[0], second[0])
    assert len(first[3]) == first[1]
    assert np.isfinite(first[0]).all()

    unsupported_y = y.copy()
    unsupported_y.loc[groups == "group_28"] = "low"
    unsupported = _inner_oof_probabilities(X, unsupported_y, groups, 5, 41)
    assert unsupported[0] is None
    assert unsupported[2]
    assert unsupported[3] == []


def test_single_prediction_risk_requires_reliability_group_support():
    probabilities = [0.1, 0.8, 0.1]
    insufficient = risk_for_probabilities(probabilities, {"reliability_bins": []})
    assert insufficient["predicted_class"] == "medium"
    assert insufficient["risk_status"] == "insufficient_support"
    assert insufficient["empirical_error_rate"] is None
    assert insufficient["empirical_error_ci95"] is None
    summary = {"reliability_bins": [{"lower": 0.8, "upper": 1.0, "status": "supported",
                                     "error_rate": 0.1, "accuracy_ci95": [0.8, 1.0],
                                     "n_predictions": 30, "n_groups": 12}]}
    supported = risk_for_probabilities(probabilities, summary)
    assert np.isclose(supported["model_error_risk"], 0.2)
    assert supported["empirical_error_rate"] == 0.1
    np.testing.assert_allclose(supported["empirical_error_ci95"], [0.0, 0.2])
    assert supported["reliability_bin_groups"] == 12


def test_nested_calibrated_oof_has_no_group_leakage_and_repeats():
    frame = sample_frame(60)
    first = evaluate_model(frame, "appearance", n_splits=3, seed=14)
    second = evaluate_model(frame, "appearance", n_splits=3, seed=14)
    assert first["calibration_status"] == "supported"
    assert first["calibration"] == second["calibration"]
    assert all(fold["train_groups"] > 0 and fold["test_groups"] > 0 and fold["inner_folds"] >= 2
               for fold in first["calibration"]["folds"])
    assert "group_0" not in str(first)


def test_pooled_models_share_identical_group_folds():
    results = run_analyses(sample_frame(18), n_splits=3, seed=19)
    pooled = [r for r in results if r["label"].startswith("pooled_")]
    signatures = [[fold["test_groups"] for fold in result["folds"]] for result in pooled]
    assert len(pooled) == 4
    assert all(s == signatures[0] for s in signatures)
    assert all(result["importance"] for result in pooled)
