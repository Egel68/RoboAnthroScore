from pathlib import Path

import pandas as pd

from robo_anthro_score.reports import write_reports


def test_aggregate_reports_and_privacy(tmp_path):
    frame = pd.DataFrame({"robot": ["robot_1"], "target_class": ["low"]})
    results = [{"label": "robot_1_appearance", "feature_set": "appearance", "robot_identity": False,
                "status": "supported", "n": 1, "class_support": {"low": 1, "medium": 0, "high": 0},
                "metrics": {"macro_f1": {"mean": 0.5, "std": 0.1}, "balanced_accuracy": {"mean": 0.6, "std": 0.2}},
                "importance": [{"feature": "body_proportions", "importance_mean": 0.1,
                                "importance_std_across_folds": 0.02, "rank_std_across_folds": 1.5,
                                "fold_count": 3, "unstable_rank": True}],
                "importance_fold_values": [], "coefficients": [{"feature": "body_proportions", "coefficient_abs_mean": 0.2, "fold_std": 0.03}], "folds": []}]
    quality = {"row_count": 1, "valid_target_count": 1, "missing_target_count": 0,
               "respondent_count": 1, "missingness_by_robot": {}, "source_mapping": {"name": "should not export"}}
    files = write_reports(tmp_path, config={"seed": 7, "workbook": "<local input workbook>"}, quality=quality, frame=frame, results=results)
    assert len(files) == 9
    html = (tmp_path / "stakeholder_report.html").read_text()
    markdown = (tmp_path / "developer_report.md").read_text()
    assert "не причинность" in html
    assert "macro_f1_mean" in markdown
    metrics = pd.read_csv(tmp_path / "model_metrics.csv")
    assert metrics.loc[0, "feature_set"] == "appearance"
    importance = pd.read_csv(tmp_path / "predictor_importance.csv")
    assert importance.loc[0, "rank_std_across_folds"] == 1.5
    coefficients = pd.read_csv(tmp_path / "predictor_coefficients.csv")
    assert coefficients.loc[0, "feature"] == "body_proportions"
    q = (tmp_path / "data_quality.json").read_text()
    assert "should not export" not in q
    assert "Имя 0" not in html
    config_text = (tmp_path / "configuration.json").read_text()
    assert "personal-workbook.xlsx" not in config_text
