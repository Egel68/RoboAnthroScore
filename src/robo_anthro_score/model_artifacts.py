"""Local persistence for fitted calibrated estimators (trusted files only)."""
from __future__ import annotations

import json
import pickle
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import sklearn

from .data import predictor_columns
from .modeling import CLASS_NAMES, CalibratedPipeline

ARTIFACT_FORMAT_VERSION = 1


def save_calibrated_model(model: CalibratedPipeline, path: str | Path) -> tuple[Path, Path]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Deliberately serialize only fitted estimator state + calibration summary/configuration.
    with target.open("wb") as stream:
        pickle.dump({"format_version": ARTIFACT_FORMAT_VERSION, "model": model}, stream,
                    protocol=pickle.HIGHEST_PROTOCOL)
    metadata = {"format_version": ARTIFACT_FORMAT_VERSION,
                "project_version": _project_version(), "scikit_learn_version": sklearn.__version__,
                "label": model.metadata["label"], "feature_set": model.metadata["feature_set"],
                "robot_identity": model.metadata["robot_identity"], "seed": model.metadata["seed"],
                "classes": list(CLASS_NAMES), "features": list(model.features),
                "calibration_method": model.metadata["calibration_method"],
                "calibration_status": "supported", "n_groups": model.metadata["n_groups"],
                "members": len(model.members)}
    metadata_path = target.with_suffix(target.suffix + ".json")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return target, metadata_path


def load_calibrated_model(path: str | Path) -> CalibratedPipeline:
    target = Path(path)
    metadata_path = target.with_suffix(target.suffix + ".json")
    if not target.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("Не найден model artifact или его metadata JSON")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Metadata model artifact повреждена") from exc
    if metadata.get("format_version") != ARTIFACT_FORMAT_VERSION:
        raise ValueError("Неподдерживаемая версия model artifact")
    if metadata.get("calibration_status") != "supported" or metadata.get("classes") != list(CLASS_NAMES):
        raise ValueError("Model artifact не имеет совместимой поддержанной калибровки")
    if metadata.get("project_version") != _project_version():
        raise ValueError("Версия проекта model artifact несовместима с текущей установкой")
    if metadata.get("scikit_learn_version") != sklearn.__version__:
        raise ValueError("Версия scikit-learn model artifact не совпадает с текущей установкой")
    expected_features = predictor_columns(metadata.get("feature_set", ""),
                                          include_robot=metadata.get("robot_identity") is True)
    if metadata.get("features") != expected_features:
        raise ValueError("Feature schema model artifact не соответствует feature_set/robot identity")
    # Pickle can execute arbitrary code. Never load artifacts from untrusted sources.
    try:
        with target.open("rb") as stream:
            bundle: dict[str, Any] = pickle.load(stream)
    except Exception as exc:
        raise ValueError("Не удалось загрузить доверенный model artifact") from exc
    if bundle.get("format_version") != ARTIFACT_FORMAT_VERSION:
        raise ValueError("Версия бинарного model artifact не совпадает с metadata")
    if not isinstance(bundle, dict):
        raise ValueError("Неверная структура бинарного model artifact")
    model = bundle.get("model")
    if not isinstance(model, CalibratedPipeline):
        raise ValueError("Файл не содержит RoboAnthroScore CalibratedPipeline")
    if (list(model.features) != metadata.get("features")
            or model.metadata.get("label") != metadata.get("label")
            or len(model.members) != metadata.get("members")):
        raise ValueError("Schema модели или ensemble не совпадает с metadata")
    if not model.members or any(not hasattr(member, "base") or not hasattr(member, "calibrator")
                                for member in model.members):
        raise ValueError("Model artifact содержит пустой или несовместимый ensemble")
    return model


def _project_version() -> str:
    try:
        return version("robo-anthro-score")
    except PackageNotFoundError:
        return "0.1.0"
