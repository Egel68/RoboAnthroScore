import json

import pandas as pd
import pytest

from robo_anthro_score.data import ROBOTS, TARGET_NAME
from robo_anthro_score.regression import REGRESSION_FEATURE_SETS, fit_regression_model, predict_percentage
from robo_anthro_score.regression_artifacts import (
    REGRESSION_MODEL_VERSION,
    RegressionArtifactError,
    load_regression_model,
    save_regression_model,
)
from robo_anthro_score.vlm_rubric import CRITERIA


def _training_frame(n_groups=16):
    rows = []
    features = REGRESSION_FEATURE_SETS["criteria"]
    for group_index in range(n_groups):
        for robot_index, robot in enumerate(ROBOTS):
            row = {
                "respondent_group": f"group_{group_index + 1}",
                "robot": robot,
                TARGET_NAME: float((group_index * 7 + robot_index * 13) % 101),
            }
            row.update({
                feature: float((group_index * (feature_index + 2) + robot_index) % 8)
                for feature_index, feature in enumerate(features)
            })
            rows.append(row)
    return pd.DataFrame(rows)


def _metrics():
    return {
        "expert_group": {
            "mae": 13.95, "r2": 0.629, "baseline_mae": 21.38, "baseline_r2": 0.330,
        },
        "leave_one_robot_out": {
            "mae": 13.84, "r2": 0.629, "baseline_mae": 29.43, "baseline_r2": -0.127,
        },
    }


def _criteria_payload(evidence_prefix="visible cue"):
    return {
        criterion.code: {"score": 3, "evidence": f"{evidence_prefix} {criterion.code}"}
        for criterion in CRITERIA
    }


def test_regression_artifact_roundtrip_and_metadata_schema(tmp_path):
    frame = _training_frame()
    model = fit_regression_model(frame, model_name="ridge", feature_set="criteria", seed=20261004)
    path, metadata_path = save_regression_model(
        model, tmp_path / "primary-ridge.joblib", seed=20261004,
        metrics=_metrics(), training_records=len(frame),
    )
    metadata_text = metadata_path.read_text(encoding="utf-8")
    metadata = json.loads(metadata_text)
    loaded, loaded_metadata = load_regression_model(path)

    first = predict_percentage(model, _criteria_payload())
    second = predict_percentage(loaded, _criteria_payload("different evidence"))
    assert first == second
    assert metadata["model_version"] == REGRESSION_MODEL_VERSION
    assert metadata["features"] == list(REGRESSION_FEATURE_SETS["criteria"])
    assert metadata["seed"] == 20261004
    assert metadata["training_records"] == len(frame)
    assert metadata["metrics"] == _metrics()
    assert loaded_metadata == metadata
    assert "group_" not in metadata_text
    assert "respondent_group" not in metadata_text
    assert "source_excel_row" not in metadata_text
    assert "group_" not in repr(loaded)


def test_regression_artifact_rejects_feature_order_mismatch(tmp_path):
    frame = _training_frame()
    model = fit_regression_model(frame, model_name="ridge", feature_set="criteria")
    path, metadata_path = save_regression_model(
        model, tmp_path / "primary-ridge.joblib", seed=20261004,
        metrics=_metrics(), training_records=len(frame),
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["features"] = list(reversed(metadata["features"]))
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(RegressionArtifactError, match="feature schema/order"):
        load_regression_model(path)


def test_regression_artifact_rejects_wrong_fitted_feature_schema(tmp_path):
    frame = _training_frame()
    appearance_model = fit_regression_model(frame, model_name="ridge", feature_set="appearance")

    with pytest.raises(RegressionArtifactError, match="Feature schema/order"):
        save_regression_model(
            appearance_model, tmp_path / "wrong-schema.joblib", seed=20261004,
            metrics=_metrics(), training_records=len(frame),
        )
