"""Probability calibration metrics and group-aware uncertainty estimates."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import log_loss

CLASS_NAMES = ("low", "medium", "high")

BIN_EDGES = tuple(np.linspace(0.0, 1.0, 6))
MIN_RELIABILITY_GROUPS = 10


def calibration_summary(y_true: list[str] | np.ndarray, probabilities: np.ndarray,
                        groups: list[str] | np.ndarray, *, seed: int = 20261004,
                        bootstrap_samples: int = 300) -> dict[str, Any]:
    """Summarize multiclass calibration and top-label reliability by confidence bin."""
    y = np.asarray(y_true, dtype=str)
    p = np.asarray(probabilities, dtype=float)
    g = np.asarray(groups, dtype=str)
    if p.shape != (len(y), len(CLASS_NAMES)) or len(g) != len(y):
        raise ValueError("Calibration labels, probabilities, and groups have incompatible shapes")
    if len(y) == 0 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Calibration requires finite non-negative probabilities and labels")
    row_sums = p.sum(axis=1)
    if (row_sums <= 0).any():
        raise ValueError("Every probability row must have positive sum")
    p = p / row_sums[:, None]
    # Match estimator outputs to the fixed public class order.
    class_indices = {name: index for index, name in enumerate(CLASS_NAMES)}
    y_indices = np.asarray([class_indices[label] for label in y], dtype=int)
    one_hot = np.eye(len(CLASS_NAMES))[y_indices]
    prediction = p.argmax(axis=1)
    confidence = p.max(axis=1)
    correct = (prediction == y_indices).astype(float)
    brier = float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))
    loss = float(log_loss(y_indices, p, labels=np.arange(len(CLASS_NAMES))))
    edges = np.asarray(BIN_EDGES)
    bin_ids = np.minimum(np.digitize(confidence, edges[1:-1], right=False), len(edges) - 2)
    bins = []
    ece = 0.0
    for bin_index in range(len(edges) - 1):
        mask = bin_ids == bin_index
        if not mask.any():
            continue
        group_count = int(np.unique(g[mask]).size)
        avg_confidence = float(confidence[mask].mean())
        accuracy = float(correct[mask].mean())
        ece += float(mask.mean()) * abs(avg_confidence - accuracy)
        lower = _bootstrap_accuracy_interval(correct[mask], g[mask], seed + bin_index,
                                             bootstrap_samples) if group_count >= MIN_RELIABILITY_GROUPS else None
        bins.append({"lower": float(edges[bin_index]), "upper": float(edges[bin_index + 1]),
                     "n_predictions": int(mask.sum()), "n_groups": group_count,
                     "mean_confidence": avg_confidence, "accuracy": accuracy,
                     "error_rate": 1.0 - accuracy, "accuracy_ci95": lower,
                     "status": "supported" if group_count >= MIN_RELIABILITY_GROUPS else "insufficient_support"})
    global_interval = _bootstrap_accuracy_interval(correct, g, seed, bootstrap_samples)
    metric_intervals = _bootstrap_calibration_intervals(y_indices, p, g, seed + 911, bootstrap_samples)
    return {"method": "sigmoid", "brier_score": brier, "log_loss": loss,
            "metric_ci95": metric_intervals,
            "top_label_ece_equal_width_5_bins": float(ece), "bin_edges": edges.tolist(),
            "accuracy": float(correct.mean()), "error_rate": float(1.0 - correct.mean()),
            "accuracy_ci95": global_interval, "error_rate_ci95": [1.0 - global_interval[1], 1.0 - global_interval[0]],
            "n_predictions": int(len(y)), "n_groups": int(np.unique(g).size),
            "min_groups_per_reliability_bin": MIN_RELIABILITY_GROUPS, "reliability_bins": bins,
            "interpretation": "Estimated agreement with the expert target class, not objective truth."}


def _calibration_scores(y_indices: np.ndarray, probabilities: np.ndarray) -> tuple[float, float, float]:
    one_hot = np.eye(len(CLASS_NAMES))[y_indices]
    brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    loss = float(log_loss(y_indices, probabilities, labels=np.arange(len(CLASS_NAMES))))
    confidence = probabilities.max(axis=1)
    correct = (probabilities.argmax(axis=1) == y_indices).astype(float)
    edges = np.asarray(BIN_EDGES)
    bin_ids = np.minimum(np.digitize(confidence, edges[1:-1], right=False), len(edges) - 2)
    ece = 0.0
    for bin_index in range(len(edges) - 1):
        mask = bin_ids == bin_index
        if mask.any():
            ece += float(mask.mean()) * abs(float(confidence[mask].mean()) - float(correct[mask].mean()))
    return brier, loss, float(ece)


def _bootstrap_calibration_intervals(y_indices: np.ndarray, probabilities: np.ndarray,
                                      groups: np.ndarray, seed: int, samples: int) -> dict[str, list[float]]:
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2 or samples < 1:
        point = _calibration_scores(y_indices, probabilities)
        values = np.tile(point, (2, 1))
    else:
        members = {group: np.flatnonzero(groups == group) for group in unique_groups}
        rng = np.random.default_rng(seed)
        values = np.empty((samples, 3), dtype=float)
        for index in range(samples):
            selected = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            rows = np.concatenate([members[group] for group in selected])
            values[index] = _calibration_scores(y_indices[rows], probabilities[rows])
    intervals = np.quantile(values, [0.025, 0.975], axis=0)
    return {name: [float(intervals[0, i]), float(intervals[1, i])]
            for i, name in enumerate(("brier_score", "log_loss", "top_label_ece_equal_width_5_bins"))}


def _bootstrap_accuracy_interval(correct: np.ndarray, groups: np.ndarray, seed: int,
                                 samples: int) -> list[float]:
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2 or samples < 1:
        value = float(correct.mean()) if len(correct) else 0.0
        return [value, value]
    members = {group: np.flatnonzero(groups == group) for group in unique_groups}
    rng = np.random.default_rng(seed)
    values = np.empty(samples, dtype=float)
    for index in range(samples):
        selected = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        rows = np.concatenate([members[group] for group in selected])
        values[index] = correct[rows].mean()
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def risk_for_probabilities(probabilities: list[float] | np.ndarray,
                           reliability: dict[str, Any]) -> dict[str, Any]:
    p = np.asarray(probabilities, dtype=float).copy()
    if p.shape != (len(CLASS_NAMES),) or not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
        raise ValueError("Expected three finite class probabilities")
    p /= p.sum()
    predicted = int(p.argmax())
    confidence = float(p[predicted])
    bins = reliability.get("reliability_bins", [])
    for bin_info in bins:
        upper_ok = confidence < bin_info["upper"] or bin_info["upper"] == 1.0
        if bin_info["lower"] <= confidence and upper_ok and bin_info["status"] == "supported":
            return {"predicted_class": CLASS_NAMES[predicted],
                    "class_probabilities": {name: float(p[i]) for i, name in enumerate(CLASS_NAMES)},
                    "model_error_risk": float(1.0 - confidence),
                    "empirical_error_rate": bin_info["error_rate"],
                    "empirical_error_ci95": [1.0 - bin_info["accuracy_ci95"][1],
                                              1.0 - bin_info["accuracy_ci95"][0]],
                    "reliability_bin_support": bin_info["n_predictions"],
                    "reliability_bin_groups": bin_info["n_groups"],
                    "risk_status": "supported"}
    return {"predicted_class": CLASS_NAMES[predicted],
            "class_probabilities": {name: float(p[i]) for i, name in enumerate(CLASS_NAMES)},
            "model_error_risk": float(1.0 - confidence), "empirical_error_rate": None,
            "empirical_error_ci95": None, "reliability_bin_support": 0,
            "reliability_bin_groups": 0, "risk_status": "insufficient_support"}


# Shared label definition is kept separate to avoid circular imports.
