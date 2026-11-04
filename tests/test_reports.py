import json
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
    frame["respondent_group"] = ["GROUP_SECRET_777"]
    frame["name"] = ["PERSON_SECRET_777"]
    frame["respondent_id"] = ["ID_SECRET_777"]
    config_path = "/private/source/PATH_SECRET_777.xlsx"
    files = write_reports(tmp_path, config={"seed": 7, "workbook": config_path,
                                           "calibration": {"ensemble": "mean calibrated member probabilities"},
                                            "shap": {"method": "PermutationExplainer probability output",
                                                     "background_groups_per_fold": 8,
                                                     "explanation_groups_per_fold": 4,
                                                     "max_evals": 43, "seed_policy": "derived from seed and fold",
                                                     "background_policy": "training groups only"}},
                          quality=quality, frame=frame, results=results)
    assert len(files) == 12
    html = (tmp_path / "stakeholder_report.html").read_text()
    markdown = (tmp_path / "developer_report.md").read_text()
    assert "не причинность" in html
    assert "корреляция может делить и маскировать важность" in html
    assert "близки к целевой оценке" in html
    assert "ранговую нестабильность" in markdown
    assert "macro_f1_mean" in markdown
    assert "feature_set" in markdown
    assert "appearance" in markdown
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
    assert metrics.loc[0, "macro_f1_mean"] == 0.5
    assert metrics.loc[0, "status"] == "supported"
    importance = pd.read_csv(tmp_path / "predictor_importance.csv")
    assert importance.loc[0, "rank_std_across_folds"] == 1.5
    assert importance.loc[0, "importance_mean"] == 0.1
    assert importance.loc[0, "importance_std_across_folds"] == 0.02
    assert importance.loc[0, "fold_count"] == 3
    assert importance.loc[0, "unstable_rank"]
    assert list(importance.columns) == ["analysis", "feature", "importance_mean",
                                        "importance_std_across_folds", "rank_std_across_folds",
                                        "fold_count", "unstable_rank"]
    coefficients = pd.read_csv(tmp_path / "predictor_coefficients.csv")
    assert coefficients.loc[0, "feature"] == "body_proportions"
    shap = pd.read_csv(tmp_path / "predictor_shap_importance.csv")
    assert list(shap.columns) == ["analysis", "feature", "output_type", "class", "mean_abs_shap",
                                  "fold_std", "fold_count", "n_explanations", "n_background_rows",
                                  "n_background_groups", "mean_elapsed_seconds_per_fold", "peak_memory_mb"]
    assert shap.empty
    assert "predictor_shap_importance.csv" in html
    assert "shap_runtime.json" in html
    assert "model_results.json" in html
    assert "configuration.json" in html
    assert "data_quality.json" in html
    assert "configuration.json" in html
    assert "shap" in json.loads((tmp_path / "configuration.json").read_text())
    assert "train-only background" in html
    assert "background_groups_per_fold" in (tmp_path / "shap_runtime.json").read_text()
    assert "explanation_groups_per_fold" in (tmp_path / "shap_runtime.json").read_text()
    assert "max_evals" in (tmp_path / "shap_runtime.json").read_text()
    assert "seed_policy" in (tmp_path / "shap_runtime.json").read_text()
    runtime = json.loads((tmp_path / "shap_runtime.json").read_text())
    assert runtime["robot_1_appearance"]["background_groups_per_fold"] == 8
    assert runtime["robot_1_appearance"]["explanation_groups_per_fold"] == 4
    assert runtime["robot_1_appearance"]["max_evals"] == 43
    assert runtime["robot_1_appearance"]["seed_policy"] == "derived from seed and fold"
    assert (tmp_path / "shap_runtime.json").exists()
    assert "Оценивание и калибровка" in markdown
    assert "респондент × робот" in markdown
    assert "Данные и обработка" in html
    q = (tmp_path / "data_quality.json").read_text()
    assert "should not export" not in q
    all_text_reports = "".join(path.read_text(encoding="utf-8") for path in tmp_path.iterdir()
                               if path.is_file() and path.suffix in {".md", ".html"})
    for sensitive in ("PERSON_SECRET_777", "ID_SECRET_777", "GROUP_SECRET_777", "PATH_SECRET_777"):
        assert sensitive not in all_text_reports
    assert "Имя 0" not in html
    config_text = (tmp_path / "configuration.json").read_text()
    assert "personal-workbook.xlsx" not in config_text
    config = json.loads(config_text)
    assert config["seed"] == 7
    assert config["calibration"]["ensemble"] == "mean calibrated member probabilities"
    assert config["shap"]["background_groups_per_fold"] == 8
    assert config["shap"]["explanation_groups_per_fold"] == 4
    assert config["shap"]["max_evals"] == 43
    metrics = pd.read_csv(tmp_path / "model_metrics.csv")
    assert metrics.loc[0, "uncalibrated_brier_score"] == 0.25
    assert "brier_score" in metrics.loc[0, "metric_ci95"]
    assert metrics.loc[0, "calibration_status"] == "supported"
    details = json.loads((tmp_path / "model_results.json").read_text())
    assert details[0]["calibration"]["class_order"] == ["low", "medium", "high"]
    assert details[0]["calibration"]["folds"] == [] or all(
        fold["groups_disjoint"] for fold in details[0]["calibration"]["folds"])
