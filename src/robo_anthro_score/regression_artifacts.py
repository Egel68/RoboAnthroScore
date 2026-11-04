"""Persistence for the trusted, locally trained numeric percentage regressor."""
from __future__ import annotations

import json
import math
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import joblib
import sklearn
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from .data import TARGET_NAME
from .regression import REGRESSION_FEATURE_SETS

REGRESSION_ARTIFACT_FORMAT_VERSION = 1
REGRESSION_MODEL_VERSION = "ridge-18-v1"
_VALIDATION_SCHEMES = ("expert_group", "leave_one_robot_out")
_METRIC_NAMES = ("mae", "r2", "baseline_mae", "baseline_r2")


class RegressionArtifactError(ValueError):
    """The local regression artifact is incomplete or incompatible."""


def _project_version() -> str:
    try:
        return version("robo-anthro-score")
    except PackageNotFoundError:
        return "0.1.0"


def _expected_features() -> tuple[str, ...]:
    return REGRESSION_FEATURE_SETS["criteria"]


def _validate_pipeline(model: Any) -> None:
    if not isinstance(model, Pipeline):
        raise RegressionArtifactError("Artifact does not contain a fitted sklearn Pipeline")
    features = _expected_features()
    observed = getattr(model, "feature_names_in_", None)
    if observed is None or tuple(str(name) for name in observed) != features:
        raise RegressionArtifactError("Feature schema/order in fitted model is incompatible")
    if getattr(model, "n_features_in_", None) != len(features):
        raise RegressionArtifactError("Fitted model feature count is incompatible")
    steps = model.named_steps
    imputer = steps.get("imputer")
    if imputer is None or getattr(imputer, "strategy", None) != "median":
        raise RegressionArtifactError("Artifact does not use the required median imputer")
    if not hasattr(imputer, "statistics_") or len(imputer.statistics_) != len(features):
        raise RegressionArtifactError("Artifact is not a fitted 18-feature median-imputation pipeline")
    if "scaler" not in steps or not isinstance(steps.get("regressor"), Ridge):
        raise RegressionArtifactError("Artifact is not the selected 18-criterion Ridge pipeline")


def _validated_metrics(metrics: dict[str, Any]) -> dict[str, dict[str, float]]:
    if type(metrics) is not dict:
        raise RegressionArtifactError("Metrics must be a JSON-compatible object")
    normalized: dict[str, dict[str, float]] = {}
    for scheme in _VALIDATION_SCHEMES:
        values = metrics.get(scheme)
        if type(values) is not dict:
            raise RegressionArtifactError(f"Metrics for {scheme} are required")
        normalized_values: dict[str, float] = {}
        for name in _METRIC_NAMES:
            value = values.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RegressionArtifactError(f"Metric {scheme}.{name} must be numeric")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise RegressionArtifactError(f"Metric {scheme}.{name} must be finite")
            normalized_values[name] = numeric
        normalized[scheme] = normalized_values
    return normalized


def save_regression_model(
    model: Pipeline,
    path: str | Path,
    *,
    seed: int,
    metrics: dict[str, Any],
    training_records: int,
) -> tuple[Path, Path]:
    """Save Ridge state with schema/version/validation metadata; use trusted paths only."""
    _validate_pipeline(model)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise RegressionArtifactError("seed must be an integer")
    if not isinstance(training_records, int) or isinstance(training_records, bool) or training_records < 1:
        raise RegressionArtifactError("training_records must be a positive integer")
    checked_metrics = _validated_metrics(metrics)
    target = Path(path)
    metadata_path = target.with_suffix(target.suffix + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format_version": REGRESSION_ARTIFACT_FORMAT_VERSION,
        "artifact_type": "numeric_percentage_regressor",
        "model_version": REGRESSION_MODEL_VERSION,
        "project_version": _project_version(),
        "scikit_learn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "model_name": "ridge",
        "feature_set": "criteria",
        "features": list(_expected_features()),
        "target": TARGET_NAME,
        "seed": seed,
        "training_records": training_records,
        "metrics": checked_metrics,
    }
    metadata_text = json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    # Joblib/pickle deserialization can execute code: only load artifacts from trusted local paths.
    joblib.dump(model, target)
    metadata_path.write_text(metadata_text + "\n", encoding="utf-8")
    return target, metadata_path


def load_regression_model(path: str | Path) -> tuple[Pipeline, dict[str, Any]]:
    """Load a compatible local artifact after checking metadata and fitted feature order."""
    target = Path(path)
    metadata_path = target.with_suffix(target.suffix + ".json")
    if not target.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("Regression artifact or its metadata JSON was not found")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RegressionArtifactError("Regression artifact metadata is invalid") from exc
    if type(metadata) is not dict:
        raise RegressionArtifactError("Regression artifact metadata must be an object")
    if metadata.get("format_version") != REGRESSION_ARTIFACT_FORMAT_VERSION:
        raise RegressionArtifactError("Unsupported regression artifact format version")
    if metadata.get("model_version") != REGRESSION_MODEL_VERSION:
        raise RegressionArtifactError("Regression model version is incompatible")
    if metadata.get("project_version") != _project_version():
        raise RegressionArtifactError("Regression artifact project version is incompatible")
    if metadata.get("scikit_learn_version") != sklearn.__version__:
        raise RegressionArtifactError("Regression artifact scikit-learn version is incompatible")
    if metadata.get("joblib_version") != joblib.__version__:
        raise RegressionArtifactError("Regression artifact joblib version is incompatible")
    if (metadata.get("artifact_type") != "numeric_percentage_regressor"
            or metadata.get("model_name") != "ridge"
            or metadata.get("feature_set") != "criteria"
            or metadata.get("target") != TARGET_NAME):
        raise RegressionArtifactError("Regression artifact type or target is incompatible")
    if metadata.get("features") != list(_expected_features()):
        raise RegressionArtifactError("Regression artifact feature schema/order is incompatible")
    if not isinstance(metadata.get("seed"), int) or isinstance(metadata.get("seed"), bool):
        raise RegressionArtifactError("Regression artifact seed is missing or invalid")
    if (not isinstance(metadata.get("training_records"), int)
            or isinstance(metadata.get("training_records"), bool)
            or metadata["training_records"] < 1):
        raise RegressionArtifactError("Regression artifact training record count is invalid")
    _validated_metrics(metadata.get("metrics"))

    # Never load a joblib file from an untrusted source.
    try:
        model = joblib.load(target)
    except Exception as exc:
        raise RegressionArtifactError("Could not load trusted local regression artifact") from exc
    _validate_pipeline(model)
    return model, metadata
