import json

import numpy as np
import pandas as pd
import pytest

from robo_anthro_score.cli import main
from robo_anthro_score.data import APPEARANCE_NAMES, ROBOTS, TARGET_NAME
from robo_anthro_score.model_artifacts import save_calibrated_model
from robo_anthro_score.modeling import fit_calibrated_pipeline


def _training_frame():
    rows = []
    for i in range(45):
        for robot in ROBOTS[:2]:
            rows.append({"respondent_group": f"r{i}", "robot": robot,
                         TARGET_NAME: [10, 50, 80][i % 3], "gender": "X", "age": 20 + i % 20,
                         "confidence": np.nan, **{feature: float((i * (j + 1)) % 11)
                                                   for j, feature in enumerate(APPEARANCE_NAMES)}})
    return pd.DataFrame(rows)


def _artifact(tmp_path):
    artifact = fit_calibrated_pipeline(_training_frame(), "appearance", n_splits=3, seed=22, label="pooled")
    return save_calibrated_model(artifact, tmp_path / "model.joblib")[0]


def test_cli_predict_json_outputs_class_probabilities_and_error_risk(tmp_path, monkeypatch, capsys):
    artifact_path = _artifact(tmp_path)
    payload = {name: float(index) for index, name in enumerate(APPEARANCE_NAMES)}
    input_path = tmp_path / "object.json"
    input_path.write_text(json.dumps(payload))
    monkeypatch.setattr("sys.argv", ["robo-anthro", "--predict", str(input_path),
                                     "--model-artifact", str(artifact_path)])
    assert main() == 0
    output = json.loads(capsys.readouterr().out)
    result = output["predictions"][0]
    assert set(result["class_probabilities"]) == {"low", "medium", "high"}
    assert "model_error_risk" in result
    assert output["model"]["seed"] == 22
    assert len(output["predictions"]) == 1


def test_cli_predict_rejects_feature_set_robot_and_identity_mismatch(tmp_path, monkeypatch):
    artifact_path = _artifact(tmp_path)
    payload = {name: float(index) for index, name in enumerate(APPEARANCE_NAMES)}
    input_path = tmp_path / "object.json"
    input_path.write_text(json.dumps(payload))
    cases = [(["--feature-set", "extended"], "--feature-set"),
             (["--robot", "robot_2"], "--robot"),
             (["--include-robot"], "robot identity")]
    for options, expected in cases:
        monkeypatch.setattr("sys.argv", ["robo-anthro", "--predict", str(input_path),
                                         "--model-artifact", str(artifact_path), *options])
        with pytest.raises(SystemExit, match=expected):
            main()


def test_cli_rejects_mutually_exclusive_robot_identity_switches():
    from robo_anthro_score.cli import build_parser
    with pytest.raises(SystemExit) as exc_info:
        build_parser().parse_args(["--include-robot", "--exclude-robot"])
    assert exc_info.value.code == 2


def test_cli_predict_rejects_invalid_types_in_any_record(tmp_path, monkeypatch):
    artifact_path = _artifact(tmp_path)
    valid = {name: float(index) for index, name in enumerate(APPEARANCE_NAMES)}
    invalid = {**valid, "posture": "very high"}
    input_path = tmp_path / "objects.json"
    input_path.write_text(json.dumps([valid, invalid]))
    monkeypatch.setattr("sys.argv", ["robo-anthro", "--predict", str(input_path),
                                     "--model-artifact", str(artifact_path)])
    with pytest.raises(SystemExit, match="Запись 2: числовые признаки"):
        main()


def test_cli_predict_rejects_missing_features(tmp_path, monkeypatch):
    artifact_path = _artifact(tmp_path)
    input_path = tmp_path / "object.json"
    input_path.write_text(json.dumps({"posture": 2}))
    monkeypatch.setattr("sys.argv", ["robo-anthro", "--predict", str(input_path),
                                     "--model-artifact", str(artifact_path)])
    with pytest.raises(SystemExit, match="не хватает признаков"):
        main()


def test_cli_rejects_fit_artifact_with_quality_only(monkeypatch):
    monkeypatch.setattr("sys.argv", ["robo-anthro", "private.xlsx", "--quality-only", "--fit-artifact"])
    with pytest.raises(SystemExit, match="несовместим"):
        main()
