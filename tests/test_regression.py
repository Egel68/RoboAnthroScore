import numpy as np
import pandas as pd
import pytest

from robo_anthro_score.data import ROBOTS, TARGET_NAME
from robo_anthro_score.regression import (
    REGRESSION_FEATURE_SETS,
    MissingScoreLimitError,
    compare_regressors,
    evaluate_regression,
    explain_percentage,
    make_regression_pipeline,
    predict_percentage,
    robot_target_summary,
    krippendorff_alpha_interval,
    select_consensus_aligned_respondents,
    _validated_frame,
    _validation_folds,
)
from robo_anthro_score.vlm_rubric import CRITERIA, CRITERION_CODES


def _sample_regression_frame(n_groups=24):
    rows = []
    features = REGRESSION_FEATURE_SETS["criteria"]
    for group_index in range(n_groups):
        for robot_index, robot in enumerate(ROBOTS[:3]):
            values = {
                feature: float((group_index * (feature_index + 1) + robot_index) % 8)
                for feature_index, feature in enumerate(features)
            }
            if group_index % 7 == 0:
                values[features[0]] = np.nan
            rows.append({
                "respondent_group": f"group_{group_index}",
                "robot": robot,
                TARGET_NAME: float((group_index * 11 + robot_index * 9) % 101),
                **values,
            })
    return pd.DataFrame(rows)


def test_numeric_regression_compares_models_feature_sets_and_validation_schemes():
    frame = _sample_regression_frame()

    results = compare_regressors(frame, n_splits=4, seed=17)

    assert len(results) == 8
    assert {result["model"] for result in results} == {"ridge", "gradient_boosting"}
    assert {result["feature_set"] for result in results} == {"appearance", "criteria"}
    assert {result["feature_count"] for result in results} == {13, 18}
    assert {result["scheme"] for result in results} == {"expert_group", "leave_one_robot_out"}
    assert all(result["n"] == len(frame) for result in results)
    assert all(result["metrics"]["mae"] >= 0 for result in results)
    assert all(result["metrics"]["r2"] is not None for result in results)
    assert all(result["baseline_metrics"]["mae"] >= 0 for result in results)
    assert all(len(result["folds"]) == result["n_folds"] for result in results)
    assert all("group_" not in str(result) for result in results)


def test_baselines_are_training_only_for_known_and_unseen_robots():
    frame = _sample_regression_frame()
    grouped = evaluate_regression(
        frame, model_name="ridge", feature_set="criteria", scheme="expert_group", n_splits=4
    )
    unseen = evaluate_regression(
        frame, model_name="ridge", feature_set="criteria", scheme="leave_one_robot_out"
    )

    assert grouped["baseline"] == "robot_mean_from_training_fold"
    assert unseen["baseline"] == "training_mean_for_unseen_robot"
    assert {fold["fold"] for fold in unseen["folds"]} == set(ROBOTS[:3])
    assert sum(fold["n_test"] for fold in unseen["folds"]) == len(frame)


def test_robot_summary_contains_only_aggregated_target_statistics():
    summary = robot_target_summary(_sample_regression_frame())

    assert len(summary) == 3
    assert all(row["n"] == 24 for row in summary)
    assert all(set(row) == {"robot", "n", "mean", "std"} for row in summary)
    assert "respondent_group" not in str(summary)


def test_invalid_regression_schema_and_settings_are_rejected():
    frame = _sample_regression_frame()
    with pytest.raises(ValueError, match="Missing regression columns"):
        evaluate_regression(
            frame.drop(columns=[REGRESSION_FEATURE_SETS["criteria"][0]]),
            model_name="ridge",
            feature_set="criteria",
            scheme="expert_group",
        )
    with pytest.raises(ValueError, match="unknown regressor"):
        make_regression_pipeline("unknown")
    with pytest.raises(ValueError, match="n_splits"):
        evaluate_regression(
            frame, model_name="ridge", feature_set="appearance", scheme="expert_group", n_splits=1
        )


def test_interval_krippendorff_alpha_handles_perfect_agreement_and_no_variation():
    assert krippendorff_alpha_interval(np.array([[0.0, 10.0], [0.0, 10.0], [0.0, 10.0]])) == 1.0
    assert krippendorff_alpha_interval(np.ones((3, 2))) is None


def _subset_selection_frame(n_groups=12):
    rows = []
    profile = np.array([10, 20, 30, 40, 50, 60, 70], dtype=float)
    for group_index in range(n_groups):
        aligned = profile if group_index < n_groups * 2 // 3 else profile[::-1]
        for robot_index, robot in enumerate(ROBOTS):
            score = aligned[robot_index] + ((group_index * (robot_index + 3)) % 5 - 2)
            rows.append({
                "respondent_group": f"group_{group_index + 1}",
                "robot": robot,
                TARGET_NAME: float(score),
            })
    return pd.DataFrame(rows)


def test_consensus_aligned_subset_is_deterministic_and_aggregate_only():
    frame = _subset_selection_frame()
    selected, info = select_consensus_aligned_respondents(frame, n_respondents=5)
    shuffled, shuffled_info = select_consensus_aligned_respondents(
        frame.sample(frac=1, random_state=83), n_respondents=5
    )

    assert selected["respondent_group"].nunique() == 5
    assert len(selected) == 5 * len(ROBOTS)
    assert set(selected["respondent_group"]) == set(shuffled["respondent_group"])
    assert info == shuffled_info
    assert info["n_records"] == 35
    assert info["full_interval_krippendorff_alpha"] is not None
    assert info["subset_interval_krippendorff_alpha"] is not None
    assert info["selection_uses_target_A"] is True
    assert "group_" not in str(info)


@pytest.mark.parametrize("model_name", ["ridge", "gradient_boosting"])
def test_evidence_text_does_not_change_numeric_regression(model_name):
    frame = _sample_regression_frame()
    frame["evidence"] = [f"description {index}" for index in range(len(frame))]
    changed = frame.copy()
    changed["evidence"] = [f"completely different {index % 5}" for index in range(len(frame))]

    first = evaluate_regression(
        frame, model_name=model_name, feature_set="criteria", scheme="expert_group", n_splits=4, seed=29
    )
    second = evaluate_regression(
        changed, model_name=model_name, feature_set="criteria", scheme="expert_group", n_splits=4, seed=29
    )

    assert "evidence" not in set().union(*map(set, REGRESSION_FEATURE_SETS.values()))
    assert first["metrics"] == second["metrics"]
    assert first["baseline_metrics"] == second["baseline_metrics"]


def test_appearance_and_criteria_ablation_use_identical_group_folds():
    frame = _sample_regression_frame()
    appearance_frame = _validated_frame(frame, "appearance")
    criteria_frame = _validated_frame(frame, "criteria")
    appearance_folds, _ = _validation_folds(appearance_frame, "expert_group", n_splits=4, seed=39)
    criteria_folds, _ = _validation_folds(criteria_frame, "expert_group", n_splits=4, seed=39)

    appearance_test_groups = [
        tuple(sorted(appearance_frame.iloc[test_idx]["respondent_group"].unique()))
        for _, _, test_idx in appearance_folds
    ]
    criteria_test_groups = [
        tuple(sorted(criteria_frame.iloc[test_idx]["respondent_group"].unique()))
        for _, _, test_idx in criteria_folds
    ]
    assert appearance_test_groups == criteria_test_groups


def _criteria_payload(n_missing=0, evidence_prefix="visible detail"):
    missing = set(CRITERION_CODES[:n_missing])
    return {
        criterion.code: {
            "score": None if criterion.code in missing else 3,
            "evidence": f"{evidence_prefix} {criterion.code}",
        }
        for criterion in CRITERIA
    }


class _PredictionSpy:
    def __init__(self, feature_set="criteria", prediction=42.0):
        self.feature_names_in_ = np.asarray(REGRESSION_FEATURE_SETS[feature_set], dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        self.prediction = prediction
        self.calls = 0
        self.last_input = None

    def predict(self, frame):
        self.calls += 1
        self.last_input = frame.copy()
        return np.asarray([self.prediction])


@pytest.mark.parametrize(
    ("missing_count", "expected_reliability"),
    [(0, "standard"), (1, "reduced"), (3, "reduced")],
)
def test_prediction_reports_missing_count_and_reduced_reliability(missing_count, expected_reliability):
    model = _PredictionSpy()

    result = predict_percentage(model, _criteria_payload(missing_count))

    assert result["raw_prediction"] == 42.0
    assert result["missing_count"] == missing_count
    assert result["missing_criteria"] == list(CRITERION_CODES[:missing_count])
    assert result["reliability_status"] == expected_reliability
    assert result["imputation_method"] == ("training_median" if missing_count else None)
    assert model.calls == 1


def test_four_missing_scores_refuses_before_prediction():
    model = _PredictionSpy()

    with pytest.raises(MissingScoreLimitError, match="4 of 18 criterion scores") as exc_info:
        predict_percentage(model, _criteria_payload(4))

    assert exc_info.value.missing_codes == tuple(CRITERION_CODES[:4])
    assert model.calls == 0


def test_missing_vlm_score_is_imputed_with_training_median_not_zero():
    frame = _sample_regression_frame()
    features = list(REGRESSION_FEATURE_SETS["criteria"])
    model = make_regression_pipeline("ridge", seed=47)
    model.fit(frame[features], frame[TARGET_NAME])
    criterion = CRITERIA[0]
    feature_index = features.index(criterion.feature_name)
    training_median = model.named_steps["imputer"].statistics_[feature_index]

    result = predict_percentage(model, _criteria_payload(1))
    input_frame = pd.DataFrame([[np.nan if index == feature_index else 3.0 for index in range(18)]],
                               columns=features)
    transformed = model.named_steps["imputer"].transform(input_frame)

    assert training_median == np.nanmedian(frame[criterion.feature_name].to_numpy(dtype=float))
    assert training_median != 0
    assert transformed[0, feature_index] == training_median
    assert result["imputation_method"] == "training_median"
    assert result["reliability_status"] == "reduced"


@pytest.mark.parametrize(
    ("raw_prediction", "expected_percentage", "expected_clamped"),
    [(-2.5, 0.0, True), (0.0, 0.0, False), (48.25, 48.25, False),
     (100.0, 100.0, False), (103.5, 100.0, True)],
)
def test_prediction_is_clamped_to_percentage_range(raw_prediction, expected_percentage, expected_clamped):
    model = _PredictionSpy(prediction=raw_prediction)

    result = predict_percentage(model, _criteria_payload())

    assert result["raw_prediction"] == raw_prediction
    assert result["percentage"] == expected_percentage
    assert result["clamped"] is expected_clamped


def test_shap_baseline_plus_18_contributions_reconstructs_raw_prediction():
    frame = _sample_regression_frame()
    features = REGRESSION_FEATURE_SETS["criteria"]
    model = make_regression_pipeline("ridge", seed=71)
    model.fit(frame.loc[:, features], frame[TARGET_NAME])

    result = explain_percentage(model, _criteria_payload(n_missing=2))
    shap_result = result["shap"]

    assert tuple(shap_result["contributions"]) == CRITERION_CODES
    assert len(shap_result["contributions"]) == 18
    assert shap_result["baseline_value"] + sum(shap_result["contributions"].values()) == pytest.approx(
        result["raw_prediction"], abs=1e-8
    )
    assert shap_result["reconstructed_raw_prediction"] == pytest.approx(result["raw_prediction"], abs=1e-8)
    assert shap_result["additivity_residual"] == pytest.approx(0.0, abs=1e-8)
    assert shap_result["interpretation"] == "associational contribution, not a causal effect"
