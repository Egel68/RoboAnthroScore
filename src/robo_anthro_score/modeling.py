"""Grouped cross-validation, metrics, and held-out interpretation."""
from __future__ import annotations

from collections import Counter
import time
import tracemalloc
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import shap

from .data import ROBOTS, TARGET_NAME, predictor_columns, prepare_targets
from .calibration import calibration_summary

CLASS_NAMES = ("low", "medium", "high")
SHAP_BACKGROUND_ROWS = 8
SHAP_MAX_EVALS = 2 * len(predictor_columns("extended")) + 1
SHAP_GROUPS_PER_FOLD = 4
SEED = 20261004


class SigmoidProbabilityCalibrator:
    """Multiclass sigmoid map fitted on grouped out-of-fold base probabilities."""

    def __init__(self, seed: int = SEED):
        self.model = LogisticRegression(class_weight=None, max_iter=2000, random_state=seed)

    def fit(self, probabilities: np.ndarray, labels: pd.Series) -> "SigmoidProbabilityCalibrator":
        logits = np.log(np.clip(probabilities, 1e-7, 1.0))
        self.model.fit(logits, labels)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, probabilities: np.ndarray) -> np.ndarray:
        logits = np.log(np.clip(probabilities, 1e-7, 1.0))
        observed = self.model.predict_proba(logits)
        result = np.full((len(logits), len(CLASS_NAMES)), 1e-9, dtype=float)
        for index, label in enumerate(self.classes_):
            result[:, CLASS_NAMES.index(str(label))] = observed[:, index]
        result /= result.sum(axis=1, keepdims=True)
        return result


class CalibratedMember:
    def __init__(self, base: Pipeline, calibrator: SigmoidProbabilityCalibrator):
        self.base = base
        self.calibrator = calibrator

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator.predict_proba(_class_probability_matrix(self.base, X))


class CalibratedPipeline:
    def __init__(self, members: list[CalibratedMember], features: list[str],
                 reliability: dict[str, Any], metadata: dict[str, Any]):
        self.members = members
        self.features = features
        self.reliability = reliability
        self.metadata = metadata

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        X = frame[self.features]
        return np.mean([member.predict_proba(X) for member in self.members], axis=0)

    def predict_raw_proba(self, frame: pd.DataFrame) -> np.ndarray:
        X = frame[self.features]
        return np.mean([_class_probability_matrix(member.base, X) for member in self.members], axis=0)

    def predict(self, frame: pd.DataFrame) -> list[dict[str, Any]]:
        from .calibration import risk_for_probabilities
        return [risk_for_probabilities(p, self.reliability) for p in self.predict_proba(frame)]


def _class_probability_matrix(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    observed = model.predict_proba(X)
    result = np.zeros((len(X), len(CLASS_NAMES)), dtype=float)
    for index, label in enumerate(model.named_steps["classifier"].classes_):
        result[:, CLASS_NAMES.index(str(label))] = observed[:, index]
    return result


def _sample_group_rows(frame: pd.DataFrame, groups: pd.Series, max_groups: int, seed: int
                       ) -> tuple[pd.DataFrame, int]:
    """Sample at most one deterministic observation per respondent group."""
    group_values = groups.astype(str).reset_index(drop=True)
    unique_groups = np.asarray(sorted(group_values.unique()))
    rng = np.random.default_rng(seed)
    if len(unique_groups) > max_groups:
        selected_groups = np.sort(rng.choice(unique_groups, size=max_groups, replace=False))
    else:
        selected_groups = unique_groups
    selected_indices = []
    for group in selected_groups:
        candidates = np.flatnonzero(group_values.to_numpy() == group)
        selected_indices.append(int(rng.choice(candidates)))
    return frame.iloc[selected_indices].reset_index(drop=True), int(len(selected_groups))


def _summarize_shap_folds(fold_rows: list[dict[str, Any]], expected_fold_count: int) -> list[dict[str, Any]]:
    """Summarize complete fold-level SHAP coverage without retaining row explanations."""
    if not fold_rows:
        return []
    frame = pd.DataFrame(fold_rows)
    summaries = []
    keys = ["feature", "output_type", "class"]
    for key, subset in frame.groupby(keys, sort=True):
        if subset["fold"].nunique() != expected_fold_count:
            continue
        values = subset["mean_abs_shap"].astype(float).to_numpy()
        summaries.append({"feature": key[0], "output_type": key[1], "class": key[2],
                          "mean_abs_shap": float(np.mean(values)),
                          "fold_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                          "fold_count": int(len(values)),
                          "n_explanations": int(subset["n_explanations"].sum()),
                          "n_background_rows": int(subset["n_background_rows"].sum()),
                          "n_background_groups": int(subset["n_background_groups"].sum()),
                          "mean_elapsed_seconds_per_fold": float(subset["elapsed_seconds"].mean()),
                          "peak_memory_mb": float(subset["peak_memory_mb"].max())})
    return summaries


def _aggregate_shap_for_outputs(predict_fn, background: pd.DataFrame, explain: pd.DataFrame,
                                output_type: str, seed: int, fold: int, background_groups: int,
                                *, max_evals: int = SHAP_MAX_EVALS
                                ) -> list[dict[str, Any]]:
    """Return mean absolute probability SHAP per input feature and class."""
    if explain.empty or background.empty:
        return []
    def predict_typed(values):
        frame = pd.DataFrame(values, columns=explain.columns)
        for column in frame.columns:
            try:
                frame[column] = frame[column].astype(background[column].dtype)
            except (TypeError, ValueError):
                pass
        return predict_fn(frame.to_numpy())

    max_evals = max(max_evals, 2 * explain.shape[1] + 1)
    explainer = shap.PermutationExplainer(
        predict_typed, shap.maskers.Independent(background.to_numpy()),
        feature_names=list(explain.columns), seed=seed)
    tracemalloc.start()
    started = time.perf_counter()
    explanation = explainer(explain.to_numpy(), max_evals=max_evals, silent=True)
    elapsed_seconds = time.perf_counter() - started
    _, peak_memory_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    values = np.asarray(explanation.values, dtype=float)
    if values.ndim == 2:
        values = values[:, :, None]
    if values.shape[:2] != (len(explain), explain.shape[1]):
        raise ValueError(f"Unexpected SHAP dimensions: {values.shape}")
    class_names = list(CLASS_NAMES)
    if values.shape[2] != len(class_names):
        class_names = [f"output_{index}" for index in range(values.shape[2])]
    rows = []
    for class_index, class_name in enumerate(class_names):
        importance = np.mean(np.abs(values[:, :, class_index]), axis=0)
        for feature, mean_abs in zip(explain.columns, importance):
            rows.append({"feature": str(feature), "output_type": output_type,
                         "class": class_name, "mean_abs_shap": float(mean_abs),
                         "n_explanations": int(len(explain)),
                         "n_background_rows": int(len(background)),
                         "n_background_groups": int(background_groups), "fold": int(fold),
                         "elapsed_seconds": float(elapsed_seconds),
                         "peak_memory_mb": float(peak_memory_bytes / (1024 * 1024))})
    return rows


def _inner_oof_probabilities(X: pd.DataFrame, y: pd.Series, groups: pd.Series,
                             n_splits: int, seed: int) -> tuple[np.ndarray | None, int, str | None, list[Pipeline]]:
    class_group_counts = {cls: int(groups.loc[y == cls].nunique()) for cls in CLASS_NAMES}
    min_groups = min(class_group_counts.values(), default=0)
    if min_groups < 2:
        return None, 0, "Недостаточно независимых групп класса для внутренней калибровки.", []
    max_inner = min(n_splits, min_groups, int(groups.nunique()))
    for n_inner in range(max_inner, 1, -1):
        splitter = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed)
        candidate_folds = list(splitter.split(X, y, groups))
        if any(set(y.iloc[train_idx].unique()) != set(CLASS_NAMES)
               or set(y.iloc[validation_idx].unique()) != set(CLASS_NAMES)
               for train_idx, validation_idx in candidate_folds):
            continue
        output = np.full((len(y), len(CLASS_NAMES)), np.nan, dtype=float)
        fitted_models = []
        valid = True
        for train_idx, validation_idx in candidate_folds:
            if set(groups.iloc[train_idx]) & set(groups.iloc[validation_idx]):
                valid = False
                break
            model = _pipeline(X.iloc[train_idx])
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            fitted_models.append(model)
            output[validation_idx] = _class_probability_matrix(model, X.iloc[validation_idx])
        if valid and np.isfinite(output).all():
            return output, n_inner, None, fitted_models
    return None, max_inner, "Недостаточно поддержки для внутренних grouped folds с полным набором классов.", []


def fit_calibrated_pipeline(frame: pd.DataFrame, feature_set: str, include_robot: bool = False,
                            n_splits: int = 5, seed: int = SEED, label: str = "") -> CalibratedPipeline:
    data = frame.copy()
    data["target_class"] = prepare_targets(data)
    data = data.loc[data["target_class"].notna()].reset_index(drop=True)
    y = data["target_class"].astype(str)
    groups = data["respondent_group"].astype(str)
    columns = predictor_columns(feature_set, include_robot=include_robot)
    X = data[columns]
    oof, n_inner, reason, ensemble_models = _inner_oof_probabilities(X, y, groups, n_splits, seed)
    if oof is None:
        raise ValueError(reason or "Недостаточно поддержки для калибровки")
    outer_folds, outer_support = make_group_folds(data.assign(target_class=y), n_splits, seed)
    if not outer_support["supported"]:
        raise ValueError(outer_support["reason"] or "Недостаточно поддержки для оценки калибровки")
    evaluated_oof, _, _, reason, _ = _nested_calibrated_oof(
        X, y, groups, outer_folds, n_splits, seed, compute_shap=False)
    if evaluated_oof is None:
        raise ValueError(reason or "Недостаточно поддержки для независимой оценки калибровки")
    members = []
    splitter = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    for member_index, (member_train, member_calibration) in enumerate(splitter.split(X, y, groups)):
        member_base = _pipeline(X.iloc[member_train])
        member_base.fit(X.iloc[member_train], y.iloc[member_train])
        member_calibrator = SigmoidProbabilityCalibrator(seed + member_index).fit(
            oof[member_calibration], y.iloc[member_calibration])
        members.append(CalibratedMember(member_base, member_calibrator))
    reliability = calibration_summary(y.to_numpy(), evaluated_oof, groups.to_numpy(), seed=seed)
    return CalibratedPipeline(members, columns, reliability,
                              {"label": label, "feature_set": feature_set,
                               "robot_identity": include_robot, "seed": seed,
                               "n_inner_folds": n_inner, "n_outer_folds": len(outer_folds),
                               "n_groups": int(groups.nunique()), "classes": list(CLASS_NAMES),
                               "calibration_method": "sigmoid"})


def _nested_calibrated_oof(X: pd.DataFrame, y: pd.Series, groups: pd.Series,
                           outer_folds: list[tuple[np.ndarray, np.ndarray]],
                           n_splits: int, seed: int, compute_shap: bool = False
                           ) -> tuple[np.ndarray | None, np.ndarray | None, list[dict[str, Any]], str | None, list[dict[str, Any]]]:
    probabilities = np.full((len(y), len(CLASS_NAMES)), np.nan, dtype=float)
    raw_probabilities = np.full((len(y), len(CLASS_NAMES)), np.nan, dtype=float)
    fold_info: list[dict[str, Any]] = []
    shap_fold_values: list[dict[str, Any]] = []
    for fold_number, (train_idx, test_idx) in enumerate(outer_folds, start=1):
        train_groups, test_groups = set(groups.iloc[train_idx]), set(groups.iloc[test_idx])
        if train_groups & test_groups:
            return None, None, fold_info, "Утечка respondent group между outer train/test.", shap_fold_values
        train_x, train_y = X.iloc[train_idx], y.iloc[train_idx]
        train_group_series = groups.iloc[train_idx].reset_index(drop=True)
        train_y = train_y.reset_index(drop=True)
        oof_train, inner_splits, reason, _inner_models = _inner_oof_probabilities(
            train_x.reset_index(drop=True), train_y, train_group_series, n_splits, seed + fold_number)
        if oof_train is None:
            return None, None, fold_info, f"Фолд {fold_number}: {reason}", shap_fold_values
        ensemble_probabilities = []
        ensemble_raw = []
        inner_splitter = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True,
                                              random_state=seed + fold_number)
        for member_index, (member_train, member_calibration) in enumerate(
                inner_splitter.split(train_x.reset_index(drop=True), train_y, train_group_series)):
            member_base = _inner_models[member_index]
            member_calibrator = SigmoidProbabilityCalibrator(seed + fold_number * 100 + member_index).fit(
                oof_train[member_calibration], train_y.iloc[member_calibration])
            member_raw = _class_probability_matrix(member_base, X.iloc[test_idx])
            ensemble_raw.append(member_raw)
            ensemble_probabilities.append(member_calibrator.predict_proba(member_raw))
        raw_probabilities[test_idx] = np.mean(ensemble_raw, axis=0)
        probabilities[test_idx] = np.mean(ensemble_probabilities, axis=0)
        fold_info.append({"fold": fold_number, "train_groups": len(train_groups),
                          "test_groups": len(test_groups), "inner_folds": inner_splits,
                          "groups_disjoint": True})

        if not compute_shap:
            continue
        if not train_groups or not test_groups or not set(CLASS_NAMES).issubset(set(train_y.unique())):
            fold_info[-1]["shap_status"] = "insufficient_support"
            fold_info[-1]["shap_reason"] = "Outer fold lacks training classes or held-out groups."
            continue
        train_groups_reset = groups.iloc[train_idx].reset_index(drop=True)
        test_groups_reset = groups.iloc[test_idx].reset_index(drop=True)
        background, n_background_groups = _sample_group_rows(
            train_x, train_groups_reset, SHAP_BACKGROUND_ROWS, seed + fold_number * 1000)
        explain, _ = _sample_group_rows(
            X.iloc[test_idx], test_groups_reset, SHAP_GROUPS_PER_FOLD, seed + fold_number * 2000)
        try:
            base_predict = lambda values: np.mean(
                [_class_probability_matrix(member, pd.DataFrame(values, columns=X.columns))
                 for member in _inner_models], axis=0)
            fold_calibrators = [
                SigmoidProbabilityCalibrator(seed + fold_number * 100 + member_index).fit(
                    oof_train[member_calibration], train_y.iloc[member_calibration])
                for member_index, (_, member_calibration) in enumerate(
                    inner_splitter.split(train_x.reset_index(drop=True), train_y, train_group_series))]
            calibrated_predict = lambda values: np.mean(
                [calibrator.predict_proba(_class_probability_matrix(member, pd.DataFrame(values, columns=X.columns)))
                 for member, calibrator in zip(_inner_models, fold_calibrators)], axis=0)
            for output_type, predict_fn in (("base_probability", base_predict),
                                            ("calibrated_probability", calibrated_predict)):
                fold_rows = _aggregate_shap_for_outputs(
                    predict_fn, background, explain, output_type,
                    seed + fold_number, fold_number, n_background_groups)
                if fold_rows and not np.allclose(predict_fn(explain.to_numpy()).sum(axis=1), 1.0,
                                                 atol=1e-8):
                    raise ValueError(f"{output_type} SHAP function does not return class probabilities")
                shap_fold_values.extend(fold_rows)
        except Exception as exc:
            fold_info[-1]["shap_status"] = "failed"
            fold_info[-1]["shap_reason"] = type(exc).__name__
            shap_fold_values = [row for row in shap_fold_values if row["fold"] != fold_number]
        else:
            fold_info[-1]["shap_status"] = "supported"
            fold_info[-1]["shap_background_groups"] = n_background_groups
            fold_info[-1]["shap_explanation_groups"] = int(len(explain))
    if not np.isfinite(probabilities).all() or not np.isfinite(raw_probabilities).all():
        return None, None, fold_info, "Не получены вероятности для каждого внешнего тестового примера.", shap_fold_values
    return probabilities, raw_probabilities, fold_info, None, shap_fold_values


# End-to-end calibration uses respondent-grouped OOF predictions only.

SEED = 20261004



def make_group_folds(frame: pd.DataFrame, n_splits: int = 5, seed: int = SEED):
    groups = frame["respondent_group"].astype(str)
    n_groups = int(groups.nunique())
    if n_groups < 2:
        return [], {"supported": False, "reason": "Меньше двух групп респондентов.", "n_splits": 0}
    k = min(n_splits, n_groups)
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    indices = np.arange(len(frame))
    folds = list(splitter.split(indices, frame["target_class"], groups=groups))
    per_class_groups = {cls: int(frame.loc[frame["target_class"] == cls, "respondent_group"].nunique()) for cls in CLASS_NAMES}
    supported = all(per_class_groups[cls] >= k for cls in CLASS_NAMES) and all((frame["target_class"] == cls).sum() >= k for cls in CLASS_NAMES)
    reason = None if supported else "Недостаточно независимых групп или примеров хотя бы одного класса для выбранного числа фолдов."
    return folds, {"supported": supported, "reason": reason, "n_splits": k, "class_groups": per_class_groups}


def summarize_confusion(confusion: list[list[int]] | np.ndarray, support: dict[str, int] | None = None) -> dict[str, dict[str, float | int]]:
    """Compute per-class precision/recall/F1 from a labeled confusion matrix."""
    matrix = np.asarray(confusion, dtype=int)
    support = support or {cls: int(matrix[i, :].sum()) for i, cls in enumerate(CLASS_NAMES)}
    result = {}
    for i, cls in enumerate(CLASS_NAMES):
        tp = int(matrix[i, i]); fp = int(matrix[:, i].sum() - tp); fn = int(matrix[i, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        result[cls] = {"precision": precision, "recall": recall,
                       "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                       "support": int(support.get(cls, 0))}
    return result


def _pipeline(X: pd.DataFrame) -> Pipeline:
    numeric = [c for c in X.columns if c not in {"gender", "robot"} and not X[c].isna().all()]
    categorical = [c for c in X.columns if c in {"gender", "robot"} and not X[c].isna().all()]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))
    preprocessor = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("preprocess", preprocessor),
                     ("classifier", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED))])


def _importance(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(X_test) == 0 or y_test.nunique() < 1:
        return [], []
    result = permutation_importance(model, X_test, y_test, scoring="f1_macro", n_repeats=8, random_state=seed, n_jobs=1)
    permutation = [{"feature": str(col), "importance_mean": float(mean), "importance_std": float(std)}
                   for col, mean, std in zip(X_test.columns, result.importances_mean, result.importances_std)]
    names = model.named_steps["preprocess"].get_feature_names_out()
    coefs = model.named_steps["classifier"].coef_
    coef = []
    for idx, name in enumerate(names):
        vals = coefs[:, idx]
        coef.append({"feature": str(name), "coefficient_mean": float(np.mean(vals)),
                     "coefficient_abs_mean": float(np.mean(np.abs(vals)))})
    return permutation, coef


def evaluate_model(frame: pd.DataFrame, feature_set: str, include_robot: bool = False,
                   n_splits: int = 5, seed: int = SEED, label: str = "",
                   folds: list[tuple[np.ndarray, np.ndarray]] | None = None) -> dict[str, Any]:
    """Оценивает модель по групповым фолдам без прямых идентификаторов."""
    data = frame.copy()
    data["target_class"] = prepare_targets(data)
    data = data.loc[data["target_class"].notna()].reset_index(drop=True)
    data["target_class"] = data["target_class"].astype(str)
    columns = predictor_columns(feature_set, include_robot=include_robot)
    missing = [c for c in columns if c not in data.columns]
    if missing:
        raise ValueError(f"Missing predictor columns: {missing}")
    generated_folds, support = make_group_folds(data, n_splits=n_splits, seed=seed)
    folds = generated_folds if folds is None else folds
    if folds and not support["supported"]:
        support = {**support, "reason": support["reason"]}
    support_counts = {cls: int((data["target_class"] == cls).sum()) for cls in CLASS_NAMES}
    if not folds:
        return {"label": label, "feature_set": feature_set, "robot_identity": include_robot,
                "status": "insufficient_support", "reason": support["reason"], "n": len(data),
                "class_support": support_counts, "folds": [], "importance": [], "coefficients": [],
                "confusion_matrix": [[0] * 3 for _ in range(3)]}
    X, y = data[columns], data["target_class"]
    groups = data["respondent_group"].astype(str)
    calibration_reason: str | None = None
    fold_results = []
    confusion = np.zeros((3, 3), dtype=int)
    fold_importance: list[dict[str, Any]] = []
    fold_coefficients: list[dict[str, Any]] = []
    majority_scores = []
    nested_probabilities, raw_nested_probabilities, calibration_folds, calibration_reason, shap_fold_values = _nested_calibrated_oof(
        X, y, groups.reset_index(drop=True), folds, n_splits, seed, compute_shap=True)
    calibration = None
    if nested_probabilities is not None and raw_nested_probabilities is not None:
        calibration = calibration_summary(y.to_numpy(), nested_probabilities, groups.to_numpy(), seed=seed)
        raw_calibration = calibration_summary(y.to_numpy(), raw_nested_probabilities, groups.to_numpy(), seed=seed)
        calibration["uncalibrated_baseline"] = {key: raw_calibration[key] for key in
                                                  ("brier_score", "log_loss", "top_label_ece_equal_width_5_bins")}
        calibration["raw_reliability_bins"] = raw_calibration["reliability_bins"]
        calibration["class_order"] = list(CLASS_NAMES)
        calibration["folds"] = [{key: value for key, value in fold.items()
                                   if not key.startswith("_")} for fold in calibration_folds]
    for fold_num, (train_idx, test_idx) in enumerate(folds, start=1):
        train_groups = set(groups.iloc[train_idx]); test_groups = set(groups.iloc[test_idx])
        if train_groups & test_groups:
            raise RuntimeError("Утечка групп респондентов между обучением и проверкой")
        train_y = y.iloc[train_idx]
        if train_y.nunique() < 2:
            fold_results.append({"fold": fold_num, "status": "insufficient_training_classes", "macro_f1": None, "balanced_accuracy": None})
            continue
        model = _pipeline(X.iloc[train_idx])
        model.fit(X.iloc[train_idx], train_y)
        pred = model.predict(X.iloc[test_idx])
        truth = y.iloc[test_idx]
        f1 = float(f1_score(truth, pred, labels=CLASS_NAMES, average="macro", zero_division=0))
        bal = float(balanced_accuracy_score(truth, pred))
        fold_results.append({"fold": fold_num, "status": "evaluated", "macro_f1": f1, "balanced_accuracy": bal,
                             "train_groups": len(train_groups), "test_groups": len(test_groups)})
        confusion += confusion_matrix(truth, pred, labels=CLASS_NAMES)
        majority = Counter(train_y).most_common(1)[0][0]
        majority_scores.append(float(f1_score(truth, [majority] * len(truth), labels=CLASS_NAMES, average="macro", zero_division=0)))
        perm, coef = _importance(model, X.iloc[test_idx], truth, seed + fold_num)
        fold_importance.extend({"fold": fold_num, **item} for item in perm)
        fold_coefficients.extend({"fold": fold_num, **item} for item in coef)
    evaluated = [f for f in fold_results if f["status"] == "evaluated"]
    metrics = {}
    for metric in ("macro_f1", "balanced_accuracy"):
        vals = [float(f[metric]) for f in evaluated]
        metrics[metric] = {"mean": float(np.mean(vals)) if vals else None,
                           "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if vals else None),
                           "fold_values": vals}
    per_class = summarize_confusion(confusion, support_counts)
    importance_by_feature: dict[str, list[float]] = {}
    ranks_by_feature: dict[str, list[int]] = {}
    for fold_num in sorted({item["fold"] for item in fold_importance}):
        fold_values = [item for item in fold_importance if item["fold"] == fold_num]
        fold_values.sort(key=lambda item: item["importance_mean"], reverse=True)
        for rank, item in enumerate(fold_values, start=1):
            importance_by_feature.setdefault(item["feature"], []).append(item["importance_mean"])
            ranks_by_feature.setdefault(item["feature"], []).append(rank)
    importance = []
    for feature, vals in importance_by_feature.items():
        rank_values = ranks_by_feature[feature]
        rank_std = float(np.std(rank_values, ddof=1)) if len(rank_values) > 1 else 0.0
        importance.append({"feature": feature, "importance_mean": float(np.mean(vals)),
                           "importance_std_across_folds": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                           "rank_std_across_folds": rank_std, "fold_count": len(vals),
                           "unstable_rank": rank_std >= max(1.5, len(columns) * 0.15)})
    importance.sort(key=lambda item: item["importance_mean"], reverse=True)
    coef_by_feature: dict[str, list[float]] = {}
    for item in fold_coefficients:
        coef_by_feature.setdefault(item["feature"], []).append(item["coefficient_abs_mean"])
    coefficients = [{"feature": key, "coefficient_abs_mean": float(np.mean(vals)),
                     "fold_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
                    for key, vals in coef_by_feature.items()]
    coefficients.sort(key=lambda item: item["coefficient_abs_mean"], reverse=True)
    requested_classes = set(CLASS_NAMES)
    absent_by_fold = {fold_num: sorted(requested_classes - set(y.iloc[test_idx].unique()))
                      for fold_num, (_, test_idx) in enumerate(folds, start=1)}
    absent_by_fold = {fold: classes for fold, classes in absent_by_fold.items() if classes}
    support_reason = support["reason"] if not support["supported"] else None
    if absent_by_fold:
        detail = "; ".join(f"фолд {fold}: {', '.join(classes)}" for fold, classes in absent_by_fold.items())
        support_reason = (support_reason + " " if support_reason else "") + f"В тестовых фолдах отсутствуют классы: {detail}."
    is_supported = support["supported"] and len(evaluated) == len(folds) and not absent_by_fold
    if calibration is None:
        calibration_reason = calibration_reason or "Недостаточно поддержки для групповой калибровки."
    shap_summary = _summarize_shap_folds(shap_fold_values, expected_fold_count=len(folds))
    shap_status = "supported" if shap_summary else "insufficient_support"
    failed_shap_reasons = [fold.get("shap_reason") for fold in calibration_folds if fold.get("shap_reason")]
    shap_reason = None if shap_summary else (failed_shap_reasons[0] if failed_shap_reasons else
                                              ("SHAP explanation unavailable or unsupported in outer folds."
                                               if calibration is not None else calibration_reason))
    return {"label": label, "feature_set": feature_set, "robot_identity": include_robot,
            "calibration_status": "supported" if calibration is not None else "insufficient_support",
            "calibration_reason": calibration_reason, "calibration": calibration,
            "status": "supported" if is_supported and calibration is not None else "insufficient_support",
            "reason": support_reason, "n": len(data), "class_support": support_counts,
            "class_group_support": support["class_groups"], "n_splits": support["n_splits"],
            "metrics": metrics, "per_class": per_class, "confusion_matrix": confusion.tolist(),
            "folds": fold_results, "majority_macro_f1_mean": float(np.mean(majority_scores)) if majority_scores else None,
            "importance": importance, "importance_fold_values": fold_importance,
            "coefficients": coefficients, "shap_status": shap_status, "shap_reason": shap_reason,
            "shap_config": {"method": "PermutationExplainer probability output", "background_groups_per_fold": SHAP_BACKGROUND_ROWS,
                            "explanation_groups_per_fold": SHAP_GROUPS_PER_FOLD, "max_evals": SHAP_MAX_EVALS,
                            "background_policy": "training groups only; at most one row per respondent",
                             "seed_policy": "derived deterministically from analysis seed and fold"},
            "shap_importance": shap_summary,
            "shap_fold_status": [{key: value for key, value in fold.items()
                                  if key in {"fold", "shap_status", "shap_reason", "shap_background_groups", "shap_explanation_groups"}}
                                 for fold in calibration_folds],
            "interpretation_note": "Permutation importance, SHAP values, and coefficients describe predictive associations/model behavior, not causal effects; correlated predictors can share or obscure importance."}


def run_analyses(frame: pd.DataFrame, n_splits: int = 5, seed: int = SEED) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for robot in ROBOTS:
        subset = frame.loc[frame["robot"] == robot]
        for feature_set in ("appearance", "extended"):
            results.append(evaluate_model(subset, feature_set, n_splits=n_splits, seed=seed,
                                          label=f"{robot}_{feature_set}"))
    pooled = frame.copy()
    pooled["target_class"] = prepare_targets(pooled)
    pooled = pooled.loc[pooled["target_class"].notna()].reset_index(drop=True)
    shared_folds, _ = make_group_folds(pooled, n_splits=n_splits, seed=seed)
    for feature_set in ("appearance", "extended"):
        for include_robot in (False, True):
            results.append(evaluate_model(pooled, feature_set, include_robot=include_robot,
                                          n_splits=n_splits, seed=seed, folds=shared_folds,
                                          label=f"pooled_{feature_set}_robot_{'yes' if include_robot else 'no'}"))
    return results
