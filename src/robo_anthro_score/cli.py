"""Command-line interface."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .data import data_quality_summary, prepare_targets, read_workbook
from .modeling import SEED, run_analyses
from .reports import write_reports


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Анализ оценок человекоподобия роботов из книги Excel.")
    parser.add_argument("workbook", type=Path, help="Путь к исходной книге XLSX (только чтение).")
    parser.add_argument("--output", type=Path, default=Path("results"), help="Каталог агрегированных CSV/MD/HTML результатов (по умолчанию ./results).")
    parser.add_argument("--folds", type=int, default=5, help="Максимальное число групповых фолдов (по умолчанию 5).")
    parser.add_argument("--seed", type=int, default=SEED, help="Фиксированное зерно генератора.")
    parser.add_argument("--quality-only", action="store_true", help="Только проверка качества данных, без обучения моделей.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.folds < 2:
        raise SystemExit("--folds должен быть не меньше 2")
    data, _mapping = read_workbook(args.workbook)
    quality = data_quality_summary(data)
    # Mapping is intentionally not serialized; the parser validates it in memory.
    data["target_class"] = prepare_targets(data)
    config = {"workbook": "<local input workbook>", "seed": args.seed, "requested_folds": args.folds,
              "target_bins": {"low": "[0,34)", "medium": "[34,67)", "high": "[67,101)"},
              "feature_sets": ["appearance", "extended"], "identity_predictor": "respondent IDs excluded; robot identity compared in pooled models",
              "source_workbook_modified": False}
    if args.quality_only:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "data_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Агрегаты качества записаны: {args.output.resolve()}")
        return 0
    results = run_analyses(data, n_splits=args.folds, seed=args.seed)
    files = write_reports(args.output, config=config, quality=quality, frame=data, results=results)
    print(f"Создано агрегированных файлов: {len(files)}; каталог: {args.output.resolve()}")
    print(f"Модели с достаточной поддержкой: {sum(r['status'] == 'supported' for r in results)}/{len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
