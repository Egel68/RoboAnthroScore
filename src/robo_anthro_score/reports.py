"""Aggregate-only report and CSV generation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def _json_default(value: Any):
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def write_reports(output_dir: str | Path, *, config: dict[str, Any], quality: dict[str, Any], frame: pd.DataFrame,
                  results: list[dict[str, Any]]) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    count_frames = []
    for robot, subset in frame.groupby("robot", sort=True):
        counts = subset["target_class"].value_counts(dropna=False)
        count_frames.extend({"scope": robot, "class": cls, "count": int(count)} for cls, count in counts.items())
    pooled_counts = frame["target_class"].value_counts(dropna=False)
    count_frames.extend({"scope": "pooled", "class": cls, "count": int(count)} for cls, count in pooled_counts.items())
    class_counts = pd.DataFrame(count_frames, columns=["scope", "class", "count"])
    safe_quality = {k: v for k, v in quality.items() if k != "source_mapping"}
    quality_path = out / "data_quality.json"
    quality_path.write_text(json.dumps(safe_quality, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    written.append(quality_path)
    config_path = out / "configuration.json"
    safe_config = {k: v for k, v in config.items() if k not in {"workbook", "input", "input_path"}}
    config_path.write_text(json.dumps(safe_config, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    written.append(config_path)
    class_path = out / "class_distribution.csv"
    class_counts.to_csv(class_path, index=False)
    written.append(class_path)
    rows = []
    for result in results:
        metric = result.get("metrics", {})
        rows.append({"analysis": result.get("label"), "feature_set": result.get("feature_set"),
                     "robot_identity": result.get("robot_identity"), "status": result.get("status"),
                     "n": result.get("n"), "low_support": result.get("class_support", {}).get("low"),
                     "medium_support": result.get("class_support", {}).get("medium"),
                     "high_support": result.get("class_support", {}).get("high"),
                     "macro_f1_mean": metric.get("macro_f1", {}).get("mean"),
                     "macro_f1_std": metric.get("macro_f1", {}).get("std"),
                     "balanced_accuracy_mean": metric.get("balanced_accuracy", {}).get("mean"),
                     "balanced_accuracy_std": metric.get("balanced_accuracy", {}).get("std"),
                     "majority_macro_f1_mean": result.get("majority_macro_f1_mean"),
                     "calibration_status": result.get("calibration_status"),
                      "shap_status": result.get("shap_status"),
                      "shap_reason": result.get("shap_reason"),
                      "calibration_reason": result.get("calibration_reason"),
                      "brier_score": (result.get("calibration") or {}).get("brier_score"),
                      "log_loss": (result.get("calibration") or {}).get("log_loss"),
                      "top_label_ece_equal_width_5_bins": (result.get("calibration") or {}).get("top_label_ece_equal_width_5_bins"),
                      "metric_ci95": json.dumps((result.get("calibration") or {}).get("metric_ci95")),
                      "uncalibrated_brier_score": ((result.get("calibration") or {}).get("uncalibrated_baseline") or {}).get("brier_score"),
                      "uncalibrated_log_loss": ((result.get("calibration") or {}).get("uncalibrated_baseline") or {}).get("log_loss"),
                      "uncalibrated_ece": ((result.get("calibration") or {}).get("uncalibrated_baseline") or {}).get("top_label_ece_equal_width_5_bins"),
                      "accuracy_ci95": json.dumps((result.get("calibration") or {}).get("accuracy_ci95")),
                      "error_rate_ci95": json.dumps((result.get("calibration") or {}).get("error_rate_ci95")),
                      "reason": result.get("reason")})
    metrics_path = out / "model_metrics.csv"
    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    written.append(metrics_path)
    detail_path = out / "model_results.json"
    detail_path.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    written.append(detail_path)
    calibration_rows = []
    reliability_rows = []
    for result in results:
        calibration = result.get("calibration") or {}
        calibration_rows.append({"analysis": result.get("label"), "status": result.get("calibration_status"),
                                 "reason": result.get("calibration_reason"),
                                 "brier_score": calibration.get("brier_score"),
                                 "log_loss": calibration.get("log_loss"),
                                 "top_label_ece_equal_width_5_bins": calibration.get("top_label_ece_equal_width_5_bins"),
                                 "accuracy": calibration.get("accuracy"), "error_rate": calibration.get("error_rate"),
                                 "accuracy_ci95": json.dumps(calibration.get("accuracy_ci95")),
                                 "error_rate_ci95": json.dumps(calibration.get("error_rate_ci95")),
                                  "metric_ci95": json.dumps(calibration.get("metric_ci95")),
                                 "n_predictions": calibration.get("n_predictions"),
                                 "n_groups": calibration.get("n_groups"),
                                  "class_order": json.dumps(calibration.get("class_order")),
                                  "uncalibrated_brier_score": (calibration.get("uncalibrated_baseline") or {}).get("brier_score"),
                                  "uncalibrated_log_loss": (calibration.get("uncalibrated_baseline") or {}).get("log_loss"),
                                  "uncalibrated_ece": (calibration.get("uncalibrated_baseline") or {}).get("top_label_ece_equal_width_5_bins")})
        for kind, reliability_key in (("calibrated", "reliability_bins"), ("uncalibrated", "raw_reliability_bins")):
            for item in calibration.get(reliability_key, []):
                reliability_rows.append({"analysis": result.get("label"), "probability_type": kind, **item,
                                         "accuracy_ci95": json.dumps(item.get("accuracy_ci95"))})
    calibration_path = out / "calibration_metrics.csv"
    pd.DataFrame(calibration_rows).to_csv(calibration_path, index=False)
    written.append(calibration_path)
    reliability_path = out / "reliability_bins.csv"
    pd.DataFrame(reliability_rows).to_csv(reliability_path, index=False)
    written.append(reliability_path)
    importance_rows = []
    coefficient_rows = []
    for result in results:
        for item in result.get("importance", []):
            importance_rows.append({"analysis": result.get("label"), **item})
        for item in result.get("coefficients", []):
            coefficient_rows.append({"analysis": result.get("label"), **item})
    importance_path = out / "predictor_importance.csv"
    pd.DataFrame(importance_rows, columns=["analysis", "feature", "importance_mean", "importance_std_across_folds", "rank_std_across_folds", "fold_count", "unstable_rank"]).to_csv(importance_path, index=False)
    written.append(importance_path)
    coefficient_path = out / "predictor_coefficients.csv"
    pd.DataFrame(coefficient_rows, columns=["analysis", "feature", "coefficient_abs_mean", "fold_std"]).to_csv(coefficient_path, index=False)
    written.append(coefficient_path)
    shap_rows = []
    for result in results:
        for item in result.get("shap_importance", []):
            shap_rows.append({"analysis": result.get("label"), **item})
    shap_path = out / "predictor_shap_importance.csv"
    pd.DataFrame(shap_rows, columns=["analysis", "feature", "output_type", "class", "mean_abs_shap",
                                     "fold_std", "fold_count", "n_explanations", "n_background_rows",
                                     "n_background_groups", "mean_elapsed_seconds_per_fold", "peak_memory_mb"]).to_csv(shap_path, index=False)
    runtime_path = out / "shap_runtime.json"
    runtime_summary = {}
    for result in results:
        shap_config = result.get("shap_config", {}) or config.get("shap", {})
        timing_rows = [item for item in result.get("shap_importance", []) if item.get("mean_elapsed_seconds_per_fold") is not None]
        runtime_summary[result.get("label", "unknown")] = {
            "status": result.get("shap_status", "insufficient_support"),
            "fold_status": result.get("shap_fold_status", []),
            "background_groups_per_fold": shap_config.get("background_groups_per_fold"),
            "explanation_groups_per_fold": shap_config.get("explanation_groups_per_fold"),
            "max_evals": shap_config.get("max_evals"),
            "seed_policy": shap_config.get("seed_policy"),
            "background_policy": shap_config.get("background_policy"),
            "estimated_peak_memory_mb": max((item.get("peak_memory_mb", 0.0) for item in timing_rows), default=None),
            "mean_elapsed_seconds_per_fold": float(pd.Series([item["mean_elapsed_seconds_per_fold"] for item in timing_rows]).mean()) if timing_rows else None,
            "reason": result.get("shap_reason")}
    runtime_path.write_text(json.dumps(runtime_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    written.append(runtime_path)
    table_frame = pd.DataFrame(rows)
    markdown_table = "| " + " | ".join(map(str, table_frame.columns)) + " |\n"
    markdown_table += "| " + " | ".join("---" for _ in table_frame.columns) + " |\n"
    for _, table_row in table_frame.iterrows():
        cells = [str(value).replace("|", "\\|") for value in table_row.tolist()]
        markdown_table += "| " + " | ".join(cells) + " |\n"
    methodology = (
        "## Данные и обработка\n\n"
        "Вход — локальная книга XLSX: семь роботных блоков шириной 20 колонок преобразуются в длинную таблицу, где строка означает одного респондента и одного робота («респондент × робот»). ID применяется только для группировки и проверки повторов и не входит в признаки; ФИО не используются. Целевая процентная оценка делится на low [0,34), medium [34,67), high [67,101). Пустые ячейки и Н/О трактуются как пропуски, не как нули. `appearance` содержит 13 признаков внешности; `extended` добавляет пять шкал впечатления, уверенность, возраст и пол; robot identity включается только в явно помеченных pooled-моделях.\n\n"
        "Числовые признаки импутируются медианой и стандартизуются, категориальные импутируются модой и one-hot кодируются внутри каждого обучающего фолда. Target и respondent group не являются предикторами. Выходы агрегированы, индивидуальные записи не публикуются.\n\n"
        "## Оценивание и калибровка\n\n"
        "Базовый классификатор — логистическая регрессия с балансировкой классов. StratifiedGroupKFold разделяет данные по респондентам; pooled варианты используют одинаковые внешние фолды. Оценка выполняется на отложенных группах; sigmoid-калибраторы обучаются по grouped out-of-fold вероятностям внутри train части (nested), затем вероятности членов ансамбля усредняются. Качество классификации описывают macro-F1 и balanced accuracy; калибровки — multiclass Brier score, log loss и top-label ECE. Интервалы рассчитываются respondent-cluster bootstrap; reliability bins с менее чем 10 независимыми группами недостаточно поддержаны.\n\n"
        "Статусы supported/insufficient_support и причина отсутствия метрик или SHAP приводятся в таблицах; при неподдержанной оценке числовой рейтинг не подменяется нулями.\n\n"
        "## Интерпретация предикторов\n\n"
        "Permutation importance — снижение held-out macro-F1 после перестановки признака, усреднённое по восьми повторам; сводки содержат оценённые folds и ранговую нестабильность; стандартное отклонение между фолдами отделено от вариации повторов. Ноль или отрицательное значение означает, что метрика в этих перестановках не ухудшилась. Ранговая вариация отмечает нестабильность порядка. В `extended` шкалы впечатления собраны в том же протоколе и близки к цели, а не являются независимой физической причиной. Коэффициенты — параметры преобразованных признаков логистической модели, не причинные эффекты. `predictor_shap_importance.csv` содержит mean absolute SHAP отдельно по модели, классу и базовому/калиброванному вероятностному выходу; background берётся только из outer train-групп, объяснения — из held-out групп. SHAP описывает поведение модели относительно background, не причинность; коррелированные признаки могут делить или маскировать вклады.\n\n"
    )
    dev_md = out / "developer_report.md"
    dev_md.write_text("# Анализ антропоморфности роботов\n\n" + methodology +
                      "Результаты являются предиктивными ассоциациями, не причинными эффектами.\n"
                      "Перестановочная важность рассчитана на held-out фолдах; ранги с большим разбросом помечены unstable. Коэффициенты агрегированы из fold-local моделей.\n\n"
                      f"- Записей: {quality['row_count']}\n- Валидных целей: {quality['valid_target_count']}\n"
                      f"- Отсутствующих целей: {quality['missing_target_count']}\n\n"
                      "## Модели\n\n" + markdown_table + "\n"
                      "Классы цели фиксированы: low [0,34), medium [34,67), high [67,101).\n"
                      "Калибровка: multiclass Brier score и log loss оценивают вероятности; top-label ECE — среднее расхождение уверенности и точности в пяти равных диапазонах. Интервалы Brier score, log loss, ECE, точности и доли ошибок рассчитаны кластерным bootstrap по респондентам. ECE использует пять равных диапазонов уверенности [0,.2), [.2,.4), [.4,.6), [.6,.8), [.8,1]. Индивидуальная вероятность класса отличается от наблюдаемой частоты ошибок по диапазонам надёжности. Эмпирическая частота ошибки является агрегированной характеристикой группы похожих по уверенности прогнозов, а не конкретного объекта. Вероятности описывают совпадение с экспертной меткой, не гарантию истины или переносимости.\n"
                      "Разбиение группируется по респонденту; разброс фолдов важен при малой выборке.\n",
                      encoding="utf-8")
    written.append(dev_md)
    table = pd.DataFrame(rows).to_html(index=False, escape=True, border=0, classes="metrics")
    stakeholder_methodology = (
        "<h2>Данные и обработка</h2><p>Локальная книга XLSX преобразуется из семи роботных блоков в строки «респондент × робот». ID используется только для группировки и проверки повторов; ФИО не входят в модель. Пустые значения и Н/О считаются пропусками, не нулями. Appearance содержит 13 детальных характеристик; extended добавляет пять шкал впечатления, уверенность, возраст и пол. Числовые поля импутируются медианой и стандартизуются, категориальные — модой и one-hot кодированием в каждом train-fold.</p>"
        "<h2>Модель, оценивание и калибровка</h2><p>Используется сбалансированная логистическая регрессия. StratifiedGroupKFold удерживает респондентов целиком; pooled/per-robot варианты сравниваются отдельно. Nested grouped OOF sigmoid-калибровка обучается только внутри train folds. Macro-F1 и balanced accuracy оценивают классы; Brier score, log loss и top-label ECE — вероятности. Bootstrap интервалы кластеризованы по респондентам, reliability bins менее чем с 10 независимыми группами insufficient support. Неоценимые модели помечаются статусом и причиной, без фиктивной оценки.</p>"
        "<h2>Интерпретация важности</h2><p>Permutation importance измеряет падение macro-F1 после восьми held-out перестановок; коэффициенты логистической регрессии — отдельный вспомогательный показатель. SHAP-сводки `predictor_shap_importance.csv` объясняют вероятности базового классификатора и калиброванного ансамбля по классам, с train-only background и held-out объяснениями. Все показатели описывают поведение/предсказательные ассоциации, не причинные эффекты; корреляция может делить и маскировать важность, нестабильность рангов ограничивает порядок, шкалы впечатления близки к целевой оценке и не являются независимыми физическими причинами.</p>"
        "<h2>Доступные артефакты</h2><p>configuration.json, data_quality.json, class_distribution.csv, model_metrics.csv, model_results.json, calibration_metrics.csv, reliability_bins.csv, predictor_importance.csv, predictor_coefficients.csv, predictor_shap_importance.csv, shap_runtime.json, developer_report.md и stakeholder_report.html. SHAP-лимиты, версии анализов и оценка времени/памяти записаны в configuration.json и shap_runtime.json.</p>"
    )
    stakeholder = out / "stakeholder_report.html"
    stakeholder.write_text("<!doctype html><html lang=\"ru\"><meta charset=\"utf-8\"><title>Оценка антропоморфности</title>" + stakeholder_methodology +
                           "<style>body{font:16px system-ui;max-width:1100px;margin:3rem auto;padding:0 1rem;color:#18212b}"
                           "table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ccd3db;padding:.5rem;text-align:left}"
                           "th{background:#eef2f6}.note{background:#f4f7fa;padding:1rem}</style><body>"
                           "<h1>Анализ оценок человекоподобия</h1><div class=\"note\"><p>Классы фиксированы: низкий [0,34), средний [34,67), высокий [67,101).</p>"
                           "<p>Оценка использует проверку с группировкой по респонденту; один респондент не попадает одновременно в обучение и проверку."
                           " Показаны метрики по фолдам и их разброс. Редкие классы помечаются как недостаточно поддержанные.</p>"
                           "<p>Калибровка вероятностей приведена в calibration_metrics.csv; reliability bins показывают наблюдаемую точность/частоту ошибки прогнозов с похожей уверенностью, а не индивидуальную вероятность класса. Model error risk — 1 минус вероятность выбранного класса; empirical error rate — агрегированная частота ошибок в соответствующем диапазоне уверенности. Последняя доступна только при поддержке не менее 10 независимых групп; иначе указывается недостаток данных. Интервалы учитывают повторные оценки одного респондента. Вероятности описывают согласие с экспертной категорией и не гарантируют истину или результат при сдвиге данных.</p>"
                            "<p>Важность признаков рассчитана на отложенных фолдах, нестабильные ранги помечены отдельно. Это ассоциации для предсказания, не причинность. Результаты ограничены размером выборки, пропусками,"
                           " дисбалансом классов, корреляцией признаков и субъективностью экспертов. Расширенный набор содержит интегрально близкие шкалы впечатления и демографию.</p></div>"
                           f"<h2>Сравнение моделей</h2>{table}<p>Прямые идентификаторы респондентов и имена в отчёт не включаются.</p>"
                           "<h2>Таблицы</h2><p>Сопроводительные таблицы: class_distribution.csv, model_metrics.csv, calibration_metrics.csv, reliability_bins.csv, predictor_importance.csv и predictor_coefficients.csv.</p></body></html>",
                           encoding="utf-8")
    written.append(stakeholder)
    return written
