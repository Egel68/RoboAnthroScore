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
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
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
                     "reason": result.get("reason")})
    metrics_path = out / "model_metrics.csv"
    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    written.append(metrics_path)
    detail_path = out / "model_results.json"
    detail_path.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    written.append(detail_path)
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
    table_frame = pd.DataFrame(rows)
    markdown_table = "| " + " | ".join(map(str, table_frame.columns)) + " |\n"
    markdown_table += "| " + " | ".join("---" for _ in table_frame.columns) + " |\n"
    for _, table_row in table_frame.iterrows():
        cells = [str(value).replace("|", "\\|") for value in table_row.tolist()]
        markdown_table += "| " + " | ".join(cells) + " |\n"
    dev_md = out / "developer_report.md"
    dev_md.write_text("# Анализ антропоморфности роботов\n\n"
                      "Результаты являются предиктивными ассоциациями, не причинными эффектами.\n"
                      "Перестановочная важность рассчитана на held-out фолдах; ранги с большим разбросом помечены unstable. Коэффициенты агрегированы из fold-local моделей.\n\n"
                      f"- Записей: {quality['row_count']}\n- Валидных целей: {quality['valid_target_count']}\n"
                      f"- Отсутствующих целей: {quality['missing_target_count']}\n\n"
                      "## Модели\n\n" + markdown_table + "\n"
                      "Классы цели фиксированы: low [0,34), medium [34,67), high [67,101).\n"
                      "Разбиение группируется по респонденту; разброс фолдов важен при малой выборке.\n",
                      encoding="utf-8")
    written.append(dev_md)
    table = pd.DataFrame(rows).to_html(index=False, escape=True, border=0, classes="metrics")
    stakeholder = out / "stakeholder_report.html"
    stakeholder.write_text("<!doctype html><html lang=\"ru\"><meta charset=\"utf-8\"><title>Оценка антропоморфности</title>"
                           "<style>body{font:16px system-ui;max-width:1100px;margin:3rem auto;padding:0 1rem;color:#18212b}"
                           "table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ccd3db;padding:.5rem;text-align:left}"
                           "th{background:#eef2f6}.note{background:#f4f7fa;padding:1rem}</style><body>"
                           "<h1>Анализ оценок человекоподобия</h1><div class=\"note\"><p>Классы фиксированы: низкий [0,34), средний [34,67), высокий [67,101).</p>"
                           "<p>Оценка использует проверку с группировкой по респонденту; один респондент не попадает одновременно в обучение и проверку."
                           " Показаны метрики по фолдам и их разброс. Редкие классы помечаются как недостаточно поддержанные.</p>"
                           "<p>Важность признаков рассчитана на отложенных фолдах, нестабильные ранги помечены отдельно. Это ассоциации для предсказания, не причинность. Результаты ограничены размером выборки, пропусками,"
                           " дисбалансом классов, корреляцией признаков и субъективностью экспертов. Расширенный набор содержит интегрально близкие шкалы впечатления и демографию.</p></div>"
                           f"<h2>Сравнение моделей</h2>{table}<p>Прямые идентификаторы респондентов и имена в отчёт не включаются.</p>"
                           "<h2>Таблицы</h2><p>Сопроводительные таблицы: class_distribution.csv, model_metrics.csv, predictor_importance.csv и predictor_coefficients.csv.</p></body></html>",
                           encoding="utf-8")
    written.append(stakeholder)
    return written
