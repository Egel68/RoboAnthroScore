from pathlib import Path

import pandas as pd

from robo_anthro_score.reports import write_reports


def test_aggregate_reports_and_privacy(tmp_path):
    frame = pd.DataFrame({"robot": ["robot_1"], "target_class": ["low"]})
    results = [{"label": "robot_1_appearance", "feature_set": "appearance", "robot_identity": False,
                "status": "supported", "n": 1, "class_support": {"low": 1, "medium": 0, "high": 0},
                "calibration_status": "supported",
                "calibration": {"class_order": ["low", "medium", "high"], "folds": [],
                                "brier_score": 0.2, "log_loss": 0.3,
                                "top_label_ece_equal_width_5_bins": 0.1,
                                "metric_ci95": {"brier_score": [0.1, 0.3], "log_loss": [0.2, 0.4],
                                                "top_label_ece_equal_width_5_bins": [0.0, 0.2]},
                                "accuracy": 0.8, "error_rate": 0.2, "accuracy_ci95": [0.6, 1.0],
                                "error_rate_ci95": [0.0, 0.4], "n_predictions": 12, "n_groups": 12,
                                "uncalibrated_baseline": {"brier_score": 0.25, "log_loss": 0.4,
                                                           "top_label_ece_equal_width_5_bins": 0.2},
                                "reliability_bins": [{"lower": 0.8, "upper": 1.0, "status": "supported",
                                                      "n_predictions": 12, "n_groups": 12, "mean_confidence": 0.9,
                                                      "accuracy": 0.8, "error_rate": 0.2,
                                                      "accuracy_ci95": [0.6, 1.0]}],
                                "raw_reliability_bins": [{"lower": 0.8, "upper": 1.0, "status": "supported",
                                                          "n_predictions": 12, "n_groups": 12, "mean_confidence": 0.9,
                                                          "accuracy": 0.8, "error_rate": 0.2,
                                                          "accuracy_ci95": [0.6, 1.0]}]},
                "metrics": {"macro_f1": {"mean": 0.5, "std": 0.1}, "balanced_accuracy": {"mean": 0.6, "std": 0.2}},
                "importance": [{"feature": "body_proportions", "importance_mean": 0.1,
                                "importance_std_across_folds": 0.02, "rank_std_across_folds": 1.5,
                                "fold_count": 3, "unstable_rank": True}],
                "importance_fold_values": [], "coefficients": [{"feature": "body_proportions", "coefficient_abs_mean": 0.2, "fold_std": 0.03}], "folds": []}]
    quality = {"row_count": 1, "valid_target_count": 1, "missing_target_count": 0,
               "respondent_count": 1, "missingness_by_robot": {}, "source_mapping": {"name": "should not export"}}
    files = write_reports(tmp_path, config={"seed": 7, "workbook": "<local input workbook>",
                                           "calibration": {"ensemble": "mean calibrated member probabilities"}},
                          quality=quality, frame=frame, results=results)
    assert len(files) == 11
    html = (tmp_path / "stakeholder_report.html").read_text()
    markdown = (tmp_path / "developer_report.md").read_text()
    assert "не причинность" in html
    assert "macro_f1_mean" in markdown
    assert "Brier score" in markdown
    assert "reliability bins" in html
    assert "Эмпирическая частота ошибки" in markdown
    readme = Path(__file__).parents[1].joinpath("README.md").read_text()
    assert "не вероятность ошибки именно данного объекта" in readme
    assert "меньше 10 независимых групп" in readme
    assert "наблюдаемую точность/частоту ошибки" in html
    assert "не гарантируют истину" in html
    assert "metric_ci95" in markdown
    assert "calibration_metrics.csv" in html
    assert (tmp_path / "calibration_metrics.csv").exists()
    assert (tmp_path / "reliability_bins.csv").exists()
    calibration = pd.read_csv(tmp_path / "calibration_metrics.csv")
    assert calibration.loc[0, "brier_score"] == 0.2
    assert calibration.loc[0, "uncalibrated_brier_score"] == 0.25
    assert "log_loss" in calibration.loc[0, "metric_ci95"]
    reliability = pd.read_csv(tmp_path / "reliability_bins.csv")
    assert set(reliability["probability_type"]) == {"calibrated", "uncalibrated"}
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
    import json
    config = json.loads(config_text)
    assert config["seed"] == 7
    assert config["calibration"]["ensemble"] == "mean calibrated member probabilities"
    metrics = pd.read_csv(tmp_path / "model_metrics.csv")
    assert metrics.loc[0, "uncalibrated_brier_score"] == 0.25
    assert "brier_score" in metrics.loc[0, "metric_ci95"]
    assert metrics.loc[0, "calibration_status"] == "supported"
    details = json.loads((tmp_path / "model_results.json").read_text())
    assert details[0]["calibration"]["class_order"] == ["low", "medium", "high"]
    assert details[0]["calibration"]["folds"] == [] or all(
        fold["groups_disjoint"] for fold in details[0]["calibration"]["folds"])
