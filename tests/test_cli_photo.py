import json

import pandas as pd
import pytest
from PIL import Image

from robo_anthro_score import cli, photo_analysis
from robo_anthro_score.data import ROBOTS, TARGET_NAME
from robo_anthro_score.regression import REGRESSION_FEATURE_SETS, make_regression_pipeline
from robo_anthro_score.vlm_client import VLMResponse
from robo_anthro_score.vlm_rubric import CRITERIA, CRITERION_CODES
from robo_anthro_score.vlm_validation import ValidatedVLMResult


def _training_frame():
    features = REGRESSION_FEATURE_SETS["criteria"]
    rows = []
    for group_index in range(16):
        for robot_index, robot in enumerate(ROBOTS):
            rows.append({
                "respondent_group": f"group_{group_index}",
                "robot": robot,
                TARGET_NAME: float((group_index * 7 + robot_index * 13) % 101),
                **{
                    feature: float((group_index * (index + 2) + robot_index) % 8)
                    for index, feature in enumerate(features)
                },
            })
    return pd.DataFrame(rows)


def _metadata():
    return {
        "model_version": "ridge-18-v1",
        "model_name": "ridge",
        "feature_set": "criteria",
        "seed": 20261004,
        "metrics": {
            "expert_group": {"mae": 14.2, "r2": 0.61, "baseline_mae": 20.0, "baseline_r2": 0.3},
            "leave_one_robot_out": {"mae": 13.8, "r2": 0.62, "baseline_mae": 29.4, "baseline_r2": -0.1},
        },
    }


def _criteria():
    return {
        criterion.code: {"score": 3, "evidence": f"На фото виден признак {criterion.code}."}
        for criterion in CRITERIA
    }


def _fake_runtime(monkeypatch, language="ru"):
    model = make_regression_pipeline("ridge", seed=17)
    frame = _training_frame()
    model.fit(frame.loc[:, REGRESSION_FEATURE_SETS["criteria"]], frame[TARGET_NAME])
    monkeypatch.setattr(photo_analysis, "load_regression_model", lambda _path: (model, _metadata()))

    class FakeClient:
        def __init__(self, **kwargs):
            self.options = kwargs

    response = VLMResponse(
        content="{}", model="qwen2.5-vl-3b-instruct", language=language,
        model_variant="3b", backend="cpu", fallback_reason="CUDA probe unavailable",
    )
    validated = ValidatedVLMResult(criteria=_criteria(), response=response, attempts=1)
    monkeypatch.setattr(photo_analysis, "VLMClient", FakeClient)
    monkeypatch.setattr(photo_analysis, "extract_validated", lambda _client, _photo, language: validated)
    return model


def test_cli_and_core_produce_equivalent_photo_analysis(tmp_path, monkeypatch):
    photo = tmp_path / "robot.png"
    Image.new("RGB", (8, 8), color="white").save(photo)
    model = _fake_runtime(monkeypatch)
    args = cli.build_parser().parse_args([
        "--photo", str(photo), "--regression-artifact", str(tmp_path / "regression.joblib"),
    ])

    cli_result = cli._photo_analysis(args)
    core_result = photo_analysis.analyze_photo(
        photo,
        regression_model=model,
        regression_metadata=_metadata(),
        vlm_client=object(),
        vlm_seed=args.vlm_seed,
        language=args.language,
        max_missing=args.max_missing,
    )

    assert cli_result == core_result
    assert cli_result["schema_version"] == "robo-anthro-photo-analysis-v1"


def test_photo_cli_outputs_and_saves_provisional_analysis_without_pii(tmp_path, monkeypatch, capsys):
    photo = tmp_path / "robot.png"
    Image.new("RGB", (8, 8), color="white").save(photo)
    result_file = tmp_path / "out" / "analysis.json"
    _fake_runtime(monkeypatch)
    monkeypatch.setattr("sys.argv", [
        "robo-anthro", "--photo", str(photo), "--language", "ru",
        "--model-variant", "3b", "--regression-artifact", str(tmp_path / "regression.joblib"),
        "--result-file", str(result_file),
    ])

    assert cli.main() == 0
    stdout = capsys.readouterr().out
    output = json.loads(stdout)
    saved = json.loads(result_file.read_text(encoding="utf-8"))

    assert output == saved
    assert "deferred_calculations" not in output
    assert "P_внедр(A)" not in output["prediction"]
    assert list(output["criteria"]) == list(CRITERION_CODES)
    assert len(output["criteria"]) == 18
    assert len(output["criterion_explanations"]) == 18
    assert output["prediction"]["rubric_status"] == "provisional"
    assert output["prediction"]["status"] == "exploratory"
    risk = output["assumptions"]["R_псих"]
    assert risk["value"] is None
    assert risk["status"] == "not_computed"
    assert risk["kind"] == "parameter_assumption"
    assert risk["parameter_source"] == "not_provided"
    assert "не измерено по экспертным данным" in risk["note"]
    assert output["prediction"]["expected_error"] == {
        "validation_scheme": "leave_one_robot_out", "mae": 13.8, "r2": 0.62,
    }
    assert output["model_metadata"]["vlm"]["backend"] == "cpu"
    assert output["model_metadata"]["vlm"]["fallback_reason"] == "CUDA probe unavailable"
    assert output["shap"]["causality_note"].startswith("SHAP describes associational")
    assert output["shap"]["baseline_value"] + sum(output["shap"]["contributions"].values()) == pytest.approx(
        output["prediction"]["raw_prediction"], abs=1e-8
    )
    assert output["criterion_explanations"][0]["evidence"].startswith("На фото")
    assert "shap_contribution" in output["criterion_explanations"][0]
    assert "respondent_group" not in stdout
    assert "source_excel_row" not in stdout
    assert "group_0" not in stdout
    assert "group_1" not in stdout


def test_requested_adoption_probability_is_deferred_not_emitted(tmp_path, monkeypatch, capsys):
    photo = tmp_path / "robot.png"
    Image.new("RGB", (8, 8), color="white").save(photo)
    _fake_runtime(monkeypatch)
    monkeypatch.setattr("sys.argv", [
        "robo-anthro", "--photo", str(photo), "--language", "ru",
        "--model-variant", "3b", "--regression-artifact",
        str(tmp_path / "regression.joblib"), "--request-adoption-probability",
    ])

    assert cli.main() == 0
    output = json.loads(capsys.readouterr().out)
    notice = output["deferred_calculations"][0]
    assert notice == {
        "name": "P_внедр(A)",
        "status": "deferred",
        "reason": "formula_not_defined",
        "message": "Расчёт P_внедр(A) отложен: точное уравнение не определено; поле не выводится.",
    }
    assert "P_внедр(A)" not in output["prediction"]
    assert "value" not in notice


def test_adoption_deferral_ignores_all_supplied_parameters():
    parameters = {"L": 2, "S": 3, "k": 4, "k_u": 5, "A_u": 6}

    notice = cli._adoption_deferred_notice(True, parameters)

    assert notice["status"] == "deferred"
    assert notice["reason"] == "formula_not_defined"
    assert "value" not in notice
    assert cli._adoption_deferred_notice(False, parameters) is None


def test_adoption_probability_request_requires_photo(monkeypatch):
    monkeypatch.setattr("sys.argv", ["robo-anthro", "--request-adoption-probability"])

    with pytest.raises(SystemExit, match="требует --photo"):
        cli.main()


def test_photo_cli_rejects_unsupported_file_before_vlm_call(tmp_path, monkeypatch, capsys):
    photo = tmp_path / "not-an-image.txt"
    photo.write_text("private", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["robo-anthro", "--photo", str(photo)])
    monkeypatch.setattr(photo_analysis, "VLMClient", lambda **_kwargs: pytest.fail("VLM must not be called"))

    with pytest.raises(SystemExit, match="Unsupported image format"):
        cli.main()
    assert capsys.readouterr().out == ""


def test_photo_mode_is_mutually_exclusive_with_existing_analysis_modes(tmp_path, monkeypatch):
    photo = tmp_path / "robot.png"
    Image.new("RGB", (1, 1)).save(photo)
    monkeypatch.setattr("sys.argv", ["robo-anthro", "private.xlsx", "--photo", str(photo)])

    with pytest.raises(SystemExit, match="--photo несовместим"):
        cli.main()
