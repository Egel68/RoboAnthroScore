import numpy as np
import pandas as pd
import pytest

from robo_anthro_score.data import ROBOTS, TARGET_NAME
from robo_anthro_score.model_artifacts import load_calibrated_model, save_calibrated_model
from robo_anthro_score.modeling import fit_calibrated_pipeline


def _frame(n=45):
    rows = []
    for i in range(n):
        target = [10, 50, 80][i % 3]
        for robot in ROBOTS[:2]:
            rows.append({"respondent_group": f"respondent-{i}", "robot": robot,
                         TARGET_NAME: target, "gender": "Жен.", "age": 20 + i % 30,
                         "confidence": np.nan, **{f"feature_{j}": float((i * (j + 1)) % 13)
                                                   for j in range(13)}})
    from robo_anthro_score.data import APPEARANCE_NAMES
    for row in rows:
        for index, name in enumerate(APPEARANCE_NAMES):
            row[name] = row.pop(f"feature_{index}")
    return pd.DataFrame(rows)


def test_model_artifact_roundtrip_and_privacy(tmp_path):
    frame = _frame()
    model = fit_calibrated_pipeline(frame, "appearance", n_splits=3, seed=51, label="pooled")
    path, metadata_path = save_calibrated_model(model, tmp_path / "model.joblib")
    text = metadata_path.read_text()
    assert "respondent-" not in text
    assert "source_excel_row" not in text
    import pickle
    with path.open("rb") as stream:
        artifact_text = pickle.load(stream)
    assert "respondent-" not in repr(artifact_text)
    assert "group_" not in repr(artifact_text)
    loaded = load_calibrated_model(path)
    predictions = loaded.predict(frame.iloc[:2])
    assert len(predictions) == 2
    pd.testing.assert_frame_equal(pd.DataFrame(model.predict(frame.iloc[:2])),
                                 pd.DataFrame(predictions), check_exact=True)
    assert set(predictions[0]["class_probabilities"]) == {"low", "medium", "high"}


def test_model_artifact_rejects_incompatible_version_and_feature_metadata(tmp_path):
    frame = _frame()
    model = fit_calibrated_pipeline(frame, "appearance", n_splits=3, seed=51, label="pooled")
    path, metadata_path = save_calibrated_model(model, tmp_path / "model.joblib")
    original = metadata_path.read_text()
    import json
    metadata = json.loads(original)
    metadata["scikit_learn_version"] = "0.0.0"
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="scikit-learn"):
        load_calibrated_model(path)
    metadata_path.write_text(original.replace('"feature_set": "appearance"', '"feature_set": "extended"'))
    with pytest.raises(ValueError, match="Feature schema"):
        load_calibrated_model(path)


def test_model_artifact_rejects_incompatible_metadata(tmp_path):
    frame = _frame()
    model = fit_calibrated_pipeline(frame, "appearance", n_splits=3, seed=51, label="pooled")
    path, metadata_path = save_calibrated_model(model, tmp_path / "model.joblib")
    metadata = metadata_path.read_text().replace('"format_version": 1', '"format_version": 999')
    metadata_path.write_text(metadata)
    with pytest.raises(ValueError, match="версия"):
        load_calibrated_model(path)
