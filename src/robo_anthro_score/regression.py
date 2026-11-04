"""Numeric percentage-regression evaluation with grouped, leakage-safe validation."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import APPEARANCE_NAMES, IMPRESSION_NAMES, ROBOTS, TARGET_NAME
from .vlm_rubric import CRITERIA, CRITERION_CODES
from .vlm_audit import require_expert_survey_source

DEFAULT_REGRESSION_SEED = 20261004
REGRESSION_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "appearance": APPEARANCE_NAMES,
    "criteria": APPEARANCE_NAMES + IMPRESSION_NAMES,
}
REGRESSOR_NAMES = ("ridge", "gradient_boosting")
CRITERION_CODE_TO_FEATURE = {criterion.code: criterion.feature_name for criterion in CRITERIA}


def make_regression_pipeline(model_name: str, seed: int = DEFAULT_REGRESSION_SEED) -> Pipeline:
    """Create a numeric-only pipeline; imputation is fitted within each training fold."""
    if model_name == "ridge":
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=1.0)),
        ]
    elif model_name == "gradient_boosting":
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", GradientBoostingRegressor(random_state=seed)),
        ]
    else:
        raise ValueError(f"unknown regressor: {model_name}")
    return Pipeline(steps)


class MissingScoreLimitError(ValueError):
    """The VLM returned more null criterion scores than prediction permits."""

    def __init__(self, missing_codes: list[str], limit: int):
        self.missing_codes = tuple(missing_codes)
        self.limit = limit
        super().__init__(
            f"Prediction withheld: {len(missing_codes)} of 18 criterion scores are missing "
            f"(limit {limit}); missing criteria: {', '.join(missing_codes)}"
        )


def predict_percentage(
    model: Any,
    criteria: dict[str, dict[str, Any]],
    *,
    feature_set: str = "criteria",
    max_missing: int = 3,
) -> dict[str, Any]:
    """Predict from validated VLM scores; nulls are imputed by the fitted train median."""
    if feature_set not in REGRESSION_FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {tuple(REGRESSION_FEATURE_SETS)}")
    if not isinstance(max_missing, int) or isinstance(max_missing, bool) or not 0 <= max_missing <= 18:
        raise ValueError("max_missing must be an integer from 0 to 18")
    if type(criteria) is not dict or set(criteria) != set(CRITERION_CODES):
        raise ValueError("criteria must contain exactly the 18 expected criterion codes")

    feature_scores: dict[str, float] = {}
    missing_codes: list[str] = []
    for code in CRITERION_CODES:
        item = criteria[code]
        if type(item) is not dict or set(item) != {"score", "evidence"}:
            raise ValueError(f"{code} must contain exactly score and evidence")
        score = item["score"]
        if score is None:
            missing_codes.append(code)
            feature_scores[CRITERION_CODE_TO_FEATURE[code]] = np.nan
        elif type(score) is int and 0 <= score <= 7:
            feature_scores[CRITERION_CODE_TO_FEATURE[code]] = float(score)
        else:
            raise ValueError(f"{code}.score must be an integer from 0 to 7 or null")
    if len(missing_codes) > max_missing:
        raise MissingScoreLimitError(missing_codes, max_missing)

    features = REGRESSION_FEATURE_SETS[feature_set]
    observed_features = getattr(model, "feature_names_in_", None)
    if observed_features is not None and tuple(str(name) for name in observed_features) != features:
        raise ValueError("fitted regressor feature order does not match the requested feature_set")
    observed_count = getattr(model, "n_features_in_", None)
    if observed_count is not None and int(observed_count) != len(features):
        raise ValueError("fitted regressor feature count does not match the requested feature_set")
    input_frame = pd.DataFrame([[feature_scores[name] for name in features]], columns=features)
    predicted = np.asarray(model.predict(input_frame), dtype=float).reshape(-1)
    if predicted.size != 1 or not np.isfinite(predicted[0]):
        raise ValueError("regressor did not return one finite percentage prediction")
    raw_prediction = float(predicted[0])
    percentage = min(100.0, max(0.0, raw_prediction))
    return {
        "raw_prediction": raw_prediction,
        "percentage": percentage,
        "clamped": percentage != raw_prediction,
        "missing_count": len(missing_codes),
        "missing_criteria": missing_codes,
        "reliability_status": "reduced" if missing_codes else "standard",
        "imputation_method": "training_median" if missing_codes else None,
    }


def explain_percentage(
    model: Any,
    criteria: dict[str, dict[str, Any]],
    *,
    max_missing: int = 3,
) -> dict[str, Any]:
    """Return an exact interventional linear-SHAP decomposition for the 18-score Ridge model.

    SHAP values are computed in the fitted pipeline's standardized feature space with
    a zero (training-mean) background. This is an additive association explanation,
    not a causal effect.
    """
    prediction = predict_percentage(model, criteria, feature_set="criteria", max_missing=max_missing)
    steps = getattr(model, "named_steps", {})
    regressor = steps.get("regressor") if isinstance(steps, dict) else None
    if not isinstance(regressor, Ridge) or "scaler" not in steps:
        raise ValueError("SHAP explanation requires the selected 18-feature Ridge pipeline")

    features = REGRESSION_FEATURE_SETS["criteria"]
    feature_scores = {
        CRITERION_CODE_TO_FEATURE[code]: (
            np.nan if criteria[code]["score"] is None else float(criteria[code]["score"])
        )
        for code in CRITERION_CODES
    }
    input_frame = pd.DataFrame([[feature_scores[name] for name in features]], columns=features)
    transformed = model[:-1].transform(input_frame)
    if np.asarray(transformed).shape != (1, len(features)):
        raise ValueError("fitted pipeline did not preserve the 18-feature explanation schema")

    import shap

    masker = shap.maskers.Independent(np.zeros((1, len(features)), dtype=float))
    explanation = shap.LinearExplainer(regressor, masker)(transformed)
    base_value = float(np.asarray(explanation.base_values, dtype=float).reshape(-1)[0])
    shap_values = np.asarray(explanation.values, dtype=float).reshape(-1)
    if shap_values.size != len(features) or not np.isfinite(shap_values).all():
        raise ValueError("SHAP returned an invalid contribution vector")
    reconstructed = base_value + float(shap_values.sum())
    residual = reconstructed - prediction["raw_prediction"]
    if not np.isclose(reconstructed, prediction["raw_prediction"], atol=1e-8, rtol=1e-8):
        raise ValueError(f"SHAP additivity check failed (residual {residual})")

    feature_index = {feature: index for index, feature in enumerate(features)}
    contributions = {
        code: float(shap_values[feature_index[CRITERION_CODE_TO_FEATURE[code]]])
        for code in CRITERION_CODES
    }
    return {
        **prediction,
        "shap": {
            "method": "LinearExplainer/interventional; zero baseline in standardized feature space",
            "baseline_value": base_value,
            "contributions": contributions,
            "reconstructed_raw_prediction": reconstructed,
            "additivity_residual": residual,
            "interpretation": "associational contribution, not a causal effect",
        },
    }


def _validated_frame(frame: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    if "reference_type" in frame.columns:
        require_expert_survey_source(frame["reference_type"])
    if feature_set not in REGRESSION_FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {tuple(REGRESSION_FEATURE_SETS)}")
    required = {"respondent_group", "robot", TARGET_NAME, *REGRESSION_FEATURE_SETS[feature_set]}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing regression columns: {missing}")
    data = frame.copy()
    data[TARGET_NAME] = pd.to_numeric(data[TARGET_NAME], errors="coerce")
    valid_target = data[TARGET_NAME].between(0, 100, inclusive="both")
    data = data.loc[valid_target & data["respondent_group"].notna() & data["robot"].notna()].copy()
    if data.empty:
        raise ValueError("No records have a valid percentage target and respondent/robot group")
    data["respondent_group"] = data["respondent_group"].astype(str)
    data["robot"] = data["robot"].astype(str)
    for feature in REGRESSION_FEATURE_SETS[feature_set]:
        data[feature] = pd.to_numeric(data[feature], errors="coerce")
    return data.reset_index(drop=True)


def fit_regression_model(
    frame: pd.DataFrame,
    *,
    model_name: str = "ridge",
    feature_set: str = "criteria",
    seed: int = DEFAULT_REGRESSION_SEED,
) -> Pipeline:
    """Fit a production pipeline on the provided complete training dataset."""
    data = _validated_frame(frame, feature_set)
    features = REGRESSION_FEATURE_SETS[feature_set]
    model = make_regression_pipeline(model_name, seed=seed)
    model.fit(data.loc[:, features], data[TARGET_NAME].to_numpy(dtype=float))
    return model


def _validation_folds(
    frame: pd.DataFrame,
    scheme: str,
    n_splits: int,
    seed: int,
) -> tuple[list[tuple[str, np.ndarray, np.ndarray]], str]:
    indices = np.arange(len(frame))
    if scheme == "expert_group":
        groups = frame["respondent_group"].astype(str)
        group_count = int(groups.nunique())
        folds_count = min(n_splits, group_count)
        if folds_count < 2:
            raise ValueError("expert_group validation requires at least two respondent groups")
        splitter = GroupKFold(n_splits=folds_count, shuffle=True, random_state=seed)
        folds = [
            (f"fold_{fold_number}", train_idx, test_idx)
            for fold_number, (train_idx, test_idx) in enumerate(
                splitter.split(indices, groups=groups), start=1
            )
        ]
        return folds, "robot_mean_from_training_fold"

    if scheme == "leave_one_robot_out":
        robots = [robot for robot in ROBOTS if robot in set(frame["robot"])]
        if len(robots) < 2:
            raise ValueError("leave_one_robot_out validation requires at least two robots")
        folds = []
        for robot in robots:
            test_idx = np.flatnonzero(frame["robot"].to_numpy() == robot)
            train_idx = np.flatnonzero(frame["robot"].to_numpy() != robot)
            if len(train_idx) and len(test_idx):
                folds.append((robot, train_idx, test_idx))
        return folds, "training_mean_for_unseen_robot"

    raise ValueError("scheme must be 'expert_group' or 'leave_one_robot_out'")


def _metrics(truth: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    r2 = float(r2_score(truth, predicted)) if len(truth) > 1 and np.var(truth) > 0 else None
    return {"mae": float(mean_absolute_error(truth, predicted)), "r2": r2}


def evaluate_regression(
    frame: pd.DataFrame,
    *,
    model_name: str,
    feature_set: str,
    scheme: str,
    n_splits: int = 5,
    seed: int = DEFAULT_REGRESSION_SEED,
) -> dict[str, Any]:
    """Evaluate one model and a training-only baseline; never expose row-level predictions."""
    if model_name not in REGRESSOR_NAMES:
        raise ValueError(f"model_name must be one of {REGRESSOR_NAMES}")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    data = _validated_frame(frame, feature_set)
    folds, baseline_name = _validation_folds(data, scheme, n_splits, seed)
    features = list(REGRESSION_FEATURE_SETS[feature_set])
    model_truth: list[float] = []
    model_predictions: list[float] = []
    baseline_predictions: list[float] = []
    fold_results: list[dict[str, Any]] = []

    for fold_label, train_idx, test_idx in folds:
        train = data.iloc[train_idx]
        test = data.iloc[test_idx]
        if scheme == "expert_group":
            train_groups = set(train["respondent_group"])
            test_groups = set(test["respondent_group"])
            if train_groups & test_groups:
                raise RuntimeError("respondent groups overlap between train and test folds")

        pipeline = make_regression_pipeline(model_name, seed=seed)
        pipeline.fit(train[features], train[TARGET_NAME])
        predicted = np.asarray(pipeline.predict(test[features]), dtype=float)
        truth = test[TARGET_NAME].to_numpy(dtype=float)

        train_mean = float(train[TARGET_NAME].mean())
        if scheme == "expert_group":
            robot_means = train.groupby("robot")[TARGET_NAME].mean().to_dict()
            baseline = np.asarray([robot_means.get(robot, train_mean) for robot in test["robot"]], dtype=float)
        else:
            baseline = np.full(len(test), train_mean, dtype=float)

        model_truth.extend(truth.tolist())
        model_predictions.extend(predicted.tolist())
        baseline_predictions.extend(baseline.tolist())
        fold_results.append({
            "fold": fold_label,
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "n_train_groups": int(train["respondent_group"].nunique()),
            "n_test_groups": int(test["respondent_group"].nunique()),
            "mae": _metrics(truth, predicted)["mae"],
            "r2": _metrics(truth, predicted)["r2"],
            "baseline_mae": _metrics(truth, baseline)["mae"],
            "baseline_r2": _metrics(truth, baseline)["r2"],
        })

    y_true = np.asarray(model_truth, dtype=float)
    y_pred = np.asarray(model_predictions, dtype=float)
    y_baseline = np.asarray(baseline_predictions, dtype=float)
    return {
        "model": model_name,
        "feature_set": feature_set,
        "feature_count": len(features),
        "scheme": scheme,
        "baseline": baseline_name,
        "n": int(len(data)),
        "respondent_groups": int(data["respondent_group"].nunique()),
        "robots": {robot: int((data["robot"] == robot).sum()) for robot in ROBOTS if robot in set(data["robot"])},
        "n_folds": len(folds),
        "seed": int(seed),
        "parameters": ({"alpha": 1.0} if model_name == "ridge" else
                       {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3}),
        "metrics": _metrics(y_true, y_pred),
        "baseline_metrics": _metrics(y_true, y_baseline),
        "folds": fold_results,
    }


def compare_regressors(
    frame: pd.DataFrame,
    *,
    n_splits: int = 5,
    seed: int = DEFAULT_REGRESSION_SEED,
) -> list[dict[str, Any]]:
    """Run both numeric model families on 13 and 18 criteria under both CV schemes."""
    return [
        evaluate_regression(
            frame,
            model_name=model_name,
            feature_set=feature_set,
            scheme=scheme,
            n_splits=n_splits,
            seed=seed,
        )
        for scheme in ("expert_group", "leave_one_robot_out")
        for feature_set in REGRESSION_FEATURE_SETS
        for model_name in REGRESSOR_NAMES
    ]


def robot_target_summary(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Return aggregate target counts and means by robot without identifiers."""
    if not {"robot", TARGET_NAME}.issubset(frame.columns):
        raise ValueError("robot and target columns are required")
    data = frame.copy()
    data[TARGET_NAME] = pd.to_numeric(data[TARGET_NAME], errors="coerce")
    data = data.loc[data[TARGET_NAME].between(0, 100, inclusive="both")]
    summary = []
    for robot in ROBOTS:
        subset = data.loc[data["robot"] == robot, TARGET_NAME]
        if len(subset):
            summary.append({
                "robot": robot,
                "n": int(len(subset)),
                "mean": float(subset.mean()),
                "std": float(subset.std(ddof=1)) if len(subset) > 1 else 0.0,
            })
    return summary


def krippendorff_alpha_interval(ratings: np.ndarray | pd.DataFrame) -> float | None:
    """Compute interval Krippendorff alpha for a raters-by-units matrix."""
    values = np.asarray(ratings, dtype=float)
    if values.ndim != 2:
        raise ValueError("ratings must be a two-dimensional raters-by-units matrix")
    pooled = values[np.isfinite(values)]
    if len(pooled) < 2:
        return None

    def ordered_squared_distance_sum(sample: np.ndarray) -> float:
        count = len(sample)
        total = float(np.sum(sample))
        squares = float(np.dot(sample, sample))
        return max(0.0, 2.0 * (count * squares - total * total))

    observed_sum = 0.0
    observed_pairs = 0
    for unit in range(values.shape[1]):
        observations = values[:, unit]
        observations = observations[np.isfinite(observations)]
        count = len(observations)
        if count > 1:
            observed_sum += ordered_squared_distance_sum(observations)
            observed_pairs += count * (count - 1)
    expected_pairs = len(pooled) * (len(pooled) - 1)
    if observed_pairs == 0 or expected_pairs == 0:
        return None
    observed_disagreement = observed_sum / observed_pairs
    expected_disagreement = ordered_squared_distance_sum(pooled) / expected_pairs
    if expected_disagreement == 0:
        return None
    return float(1.0 - observed_disagreement / expected_disagreement)


def _spearman_rho(left: np.ndarray, right: np.ndarray) -> float:
    """Calculate Spearman rho with average ranks and no extra runtime dependency."""
    valid = np.isfinite(left) & np.isfinite(right)
    left_values = left[valid]
    right_values = right[valid]
    if len(left_values) < 2 or np.ptp(left_values) == 0 or np.ptp(right_values) == 0:
        return float("nan")
    left_ranks = pd.Series(left_values).rank(method="average").to_numpy(dtype=float)
    right_ranks = pd.Series(right_values).rank(method="average").to_numpy(dtype=float)
    return float(np.corrcoef(left_ranks, right_ranks)[0, 1])


def _stable_group_key(group: str) -> tuple[int, int | str]:
    prefix = "group_"
    if group.startswith(prefix) and group[len(prefix):].isdecimal():
        return (0, int(group[len(prefix):]))
    return (1, group)


def select_consensus_aligned_respondents(
    frame: pd.DataFrame,
    *,
    n_respondents: int = 53,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select top respondents by LOO Spearman alignment with other-rater robot medians.

    This is a transparent exploratory substitute for the undocumented historical
    53-person filter. Selection uses target A values, so its evaluation is not an
    independent estimate of performance on an unselected population.
    """
    required = {"respondent_group", "robot", TARGET_NAME}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing subset-selection columns: {missing}")
    data = frame.copy()
    data[TARGET_NAME] = pd.to_numeric(data[TARGET_NAME], errors="coerce")
    valid = (
        data[TARGET_NAME].between(0, 100, inclusive="both")
        & data["respondent_group"].notna()
        & data["robot"].isin(ROBOTS)
    )
    data = data.loc[valid].copy()
    data["respondent_group"] = data["respondent_group"].astype(str)
    if data.duplicated(["respondent_group", "robot"]).any():
        raise ValueError("Each respondent must have at most one target A score per robot")
    matrix = data.pivot(index="respondent_group", columns="robot", values=TARGET_NAME)
    matrix = matrix.reindex(columns=ROBOTS)
    if matrix.empty or matrix.isna().any().any():
        raise ValueError("Subset selection requires a complete target A profile for every respondent and robot")
    if not isinstance(n_respondents, int) or isinstance(n_respondents, bool):
        raise ValueError("n_respondents must be an integer")
    if n_respondents < 2 or n_respondents > len(matrix):
        raise ValueError("n_respondents must be between 2 and the number of available respondent groups")

    rho_by_group: dict[str, float] = {}
    for group in matrix.index:
        reference = matrix.drop(index=group).median(axis=0).to_numpy(dtype=float)
        rho = _spearman_rho(matrix.loc[group].to_numpy(dtype=float), reference)
        rho_by_group[str(group)] = rho if np.isfinite(rho) else float("-inf")
    selected_groups = sorted(
        rho_by_group,
        key=lambda group: (-rho_by_group[group], _stable_group_key(group)),
    )[:n_respondents]
    selected = data.loc[data["respondent_group"].isin(selected_groups)].copy()
    selected_matrix = matrix.loc[selected_groups]
    selected_rhos = np.asarray([rho_by_group[group] for group in selected_groups], dtype=float)
    if np.isfinite(selected_rhos).all():
        rho_min = float(np.min(selected_rhos))
        rho_median = float(np.median(selected_rhos))
    else:
        rho_min = None
        rho_median = None

    selection_info = {
        "rule": (
            "top_n_by_spearman_between_each_respondent_target_A_profile_and_the_median_"
            "target_A_profile_of_all_other_respondents"
        ),
        "tie_break": "natural order of synthetic respondent_group token",
        "n_respondents": int(selected_matrix.shape[0]),
        "n_records": int(len(selected)),
        "selected_rho_min": rho_min,
        "selected_rho_median": rho_median,
        "full_interval_krippendorff_alpha": krippendorff_alpha_interval(matrix),
        "subset_interval_krippendorff_alpha": krippendorff_alpha_interval(selected_matrix),
        "selection_uses_target_A": True,
        "evaluation_status": "exploratory_selection_on_outcome",
    }
    return selected.reset_index(drop=True), selection_info
