"""Grouped cross-validation, metrics, and held-out interpretation."""
from __future__ import annotations

from collections import Counter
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

from .data import ROBOTS, TARGET_NAME, predictor_columns, prepare_targets

CLASS_NAMES = ("low", "medium", "high")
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
    fold_results = []
    confusion = np.zeros((3, 3), dtype=int)
    fold_importance: list[dict[str, Any]] = []
    fold_coefficients: list[dict[str, Any]] = []
    majority_scores = []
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
    return {"label": label, "feature_set": feature_set, "robot_identity": include_robot,
            "status": "supported" if is_supported else "insufficient_support",
            "reason": support_reason, "n": len(data), "class_support": support_counts,
            "class_group_support": support["class_groups"], "n_splits": support["n_splits"],
            "metrics": metrics, "per_class": per_class, "confusion_matrix": confusion.tolist(),
            "folds": fold_results, "majority_macro_f1_mean": float(np.mean(majority_scores)) if majority_scores else None,
            "importance": importance, "importance_fold_values": fold_importance,
            "coefficients": coefficients,
            "interpretation_note": "Permutation importance and coefficients are predictive associations, not causal effects; correlated predictors can share or obscure importance."}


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
