import hashlib
import json

import numpy as np
import pandas as pd

from robo_anthro_score.data import (APPEARANCE_NAMES, ROBOTS, TARGET_NAME,
                                    data_quality_summary, prepare_targets)
from robo_anthro_score.model_artifacts import load_calibrated_model, save_calibrated_model
from robo_anthro_score.modeling import evaluate_model, fit_calibrated_pipeline
from robo_anthro_score.reports import write_reports


def _frame(n=45):
    rows = []
    for i in range(n):
        for robot in ROBOTS[:2]:
            rows.append({"respondent_group": f"cohort_{i}", "robot": robot,
                         TARGET_NAME: [10, 50, 80][i % 3], "gender": "X", "age": 20 + i % 20,
                         "confidence": np.nan, **{feature: float((i * (j + 1)) % 11)
                                                   for j, feature in enumerate(APPEARANCE_NAMES)}})
    return pd.DataFrame(rows)


def _checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_calibration_end_to_end_repeats_exactly_without_group_tokens_in_reports(tmp_path):
    frame = _frame()
    summaries = []
    for run_name in ("run_a", "run_b"):
        result = evaluate_model(frame, "appearance", n_splits=3, seed=1701, label="pooled")
        model = fit_calibrated_pipeline(frame, "appearance", n_splits=3, seed=1701, label="pooled")
        path, _ = save_calibrated_model(model, tmp_path / run_name / "model.bin")
        reloaded = load_calibrated_model(path)
        predictions = reloaded.predict(frame.iloc[:5])
        output_dir = tmp_path / run_name / "reports"
        report_frame = frame.copy()
        report_frame["target_class"] = prepare_targets(report_frame)
        write_reports(output_dir, config={"seed": 1701, "requested_folds": 3},
                      quality=data_quality_summary(report_frame), frame=report_frame,
                      results=[result])
        summaries.append({"calibration": result["calibration"], "predictions": predictions,
                          "model_metrics": _checksum(output_dir / "model_metrics.csv"),
                          "calibration_metrics": _checksum(output_dir / "calibration_metrics.csv"),
                          "reliability_bins": _checksum(output_dir / "reliability_bins.csv"),
                          "artifact_predictions": reloaded.predict(frame.iloc[:5])})
        serialized_reports = "".join(p.read_text(encoding="utf-8") for p in output_dir.iterdir()
                                      if p.is_file() and p.suffix in {".json", ".csv", ".md", ".html"})
        assert "cohort_" not in serialized_reports
        assert "respondent_group" not in serialized_reports
    assert summaries[0] == summaries[1]
    assert summaries[0]["predictions"] == summaries[0]["artifact_predictions"]
    json.dumps(summaries[0], sort_keys=True)


def test_real_source_workbook_remains_unchanged_and_ignored():
    from pathlib import Path
    from robo_anthro_score.data import read_workbook, prepare_targets, data_quality_summary

    workbooks = list(Path(__file__).resolve().parents[1].glob("*.xlsx"))
    if not workbooks:
        return
    source = workbooks[0]
    checksum_before = _checksum(source)
    frame, _ = read_workbook(source)
    assert len(frame) == 707
    assert frame["respondent_group"].nunique() == 101
    assert _checksum(source) == checksum_before
    assert "source_excel_row" in frame
    assert "respondent_id" not in frame and "name" not in frame
    assert Path(__file__).resolve().parents[1].joinpath(".gitignore").read_text().find("*.xlsx") >= 0
    from robo_anthro_score.modeling import evaluate_model
    result = evaluate_model(frame.loc[frame["robot"] == "robot_1"], "appearance", n_splits=3, seed=1701)
    report_dir = Path(__file__).resolve().parents[1] / ".uv-cache" / "source-workbook-privacy-report"
    from robo_anthro_score.reports import write_reports
    report_frame = frame.copy()
    report_frame["target_class"] = prepare_targets(report_frame)
    write_reports(report_dir, config={"seed": 1701}, quality=data_quality_summary(report_frame),
                  frame=report_frame, results=[result])
    content = "".join(path.read_text(encoding="utf-8") for path in report_dir.iterdir() if path.is_file())
    assert "source_excel_row" not in content
    assert "respondent_group" not in content and "group_1" not in content
