"""Command-line interface."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .data import data_quality_summary, predictor_columns, prepare_targets, read_workbook
from .modeling import SEED, run_analyses, fit_calibrated_pipeline
from .model_artifacts import load_calibrated_model, save_calibrated_model
from .regression import MissingScoreLimitError, explain_percentage
from .regression_artifacts import RegressionArtifactError, load_regression_model
from .reports import write_reports
from .vlm_client import (
    DEFAULT_ENDPOINT,
    DEFAULT_MODEL_VARIANT,
    DEFAULT_SEED,
    MODEL_PROFILES,
    VLMClient,
    VLMClientError,
)
from .vlm_input import VLMInputError, read_supported_image
from .vlm_rubric import CRITERION_CODES
from .vlm_validation import VLMResponseValidationError, extract_validated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Анализ оценок человекоподобия роботов из книги Excel.")
    parser.add_argument("workbook", type=Path, nargs="?", help="Путь к исходной книге XLSX (только чтение).")
    parser.add_argument("--predict", type=Path, metavar="INPUT.json", help="Прогноз для JSON-объекта или массива объектов с признаками модели.")
    parser.add_argument("--photo", type=Path, metavar="IMAGE", help="Локальный анализ одного фото робота через VLM и регрессор процента.")
    parser.add_argument("--model-variant", choices=tuple(MODEL_PROFILES), default=DEFAULT_MODEL_VARIANT, help="Вариант VLM 3b/7b (по умолчанию 3b).")
    parser.add_argument("--language", choices=("ru", "en"), default="ru", help="Язык оснований VLM.")
    parser.add_argument("--vlm-endpoint", default=os.environ.get("ROBO_VLM_ENDPOINT", DEFAULT_ENDPOINT), help="Локальный loopback endpoint VLM.")
    parser.add_argument("--vlm-seed", type=int, default=DEFAULT_SEED, help="Seed детерминированного извлечения VLM.")
    parser.add_argument("--regression-artifact", type=Path, default=Path(os.environ.get("ROBO_REGRESSION_ARTIFACT", "results/regression/primary-ridge-18.joblib")), help="Доверенный локальный артефакт регрессора процента.")
    parser.add_argument("--max-missing", type=int, default=3, help="Максимум null-оценок для прогноза процента (0–18).")
    parser.add_argument("--result-file", type=Path, help="Дополнительно сохранить полный JSON анализа в локальный файл.")
    parser.add_argument("--request-adoption-probability", action="store_true", help="Запросить P_внедр(A); расчёт отложен до определения формулы.")
    parser.add_argument("--model-artifact", type=Path, help="Путь к доверенному локальному model artifact для --predict или сохранения модели.")
    parser.add_argument("--fit-artifact", action="store_true", help="Полный анализ: сохранить финальную калиброванную модель.")
    parser.add_argument("--robot", choices=[f"robot_{i}" for i in range(1, 8)], help="Робот для обучения/проверки модели при --fit-artifact.")
    parser.add_argument("--feature-set", choices=["appearance", "extended"], help="Набор признаков для model artifact (при обучении по умолчанию appearance; при прогнозе проверяется с артефактом).")
    identity_group = parser.add_mutually_exclusive_group()
    identity_group.add_argument("--include-robot", action="store_true", default=None, help="Использовать robot identity как predictor для pooled модели; при прогнозе — проверить конфигурацию артефакта.")
    identity_group.add_argument("--exclude-robot", action="store_true", default=None, help="Явно использовать pooled модель без robot identity; при прогнозе — проверить конфигурацию артефакта.")
    parser.add_argument("--output", type=Path, default=Path("results"), help="Каталог агрегированных CSV/MD/HTML результатов (по умолчанию ./results).")
    parser.add_argument("--folds", type=int, default=5, help="Максимальное число групповых фолдов (по умолчанию 5).")
    parser.add_argument("--seed", type=int, default=SEED, help="Фиксированное зерно генератора.")
    parser.add_argument("--quality-only", action="store_true", help="Только проверка качества данных, без обучения моделей.")
    return parser


def _adoption_deferred_notice(
    requested: bool, _parameters: dict[str, object] | None = None,
) -> dict[str, str] | None:
    """Never calculate P_внедр(A) until its equation is specified."""
    if not requested:
        return None
    return {
        "name": "P_внедр(A)",
        "status": "deferred",
        "reason": "formula_not_defined",
        "message": "Расчёт P_внедр(A) отложен: точное уравнение не определено; поле не выводится.",
    }


def _photo_analysis(args: argparse.Namespace) -> dict[str, object]:
    """Run a complete local image-to-percentage analysis or fail without partial output."""
    try:
        # Validate and fully decode the photo before contacting the local model.
        read_supported_image(args.photo)
        model, regression_metadata = load_regression_model(args.regression_artifact)
        client = VLMClient(
            endpoint=args.vlm_endpoint,
            model_variant=args.model_variant,
            seed=args.vlm_seed,
        )
        validated = extract_validated(client, args.photo, language=args.language)
        prediction = explain_percentage(
            model, validated.criteria, max_missing=args.max_missing,
        )
    except (VLMInputError, FileNotFoundError, RegressionArtifactError, VLMClientError,
            VLMResponseValidationError, MissingScoreLimitError, ValueError, OSError) as exc:
        raise SystemExit(f"Ошибка анализа фотографии: {exc}") from exc

    vlm_metadata = validated.metadata()
    shap_result = prediction["shap"]
    validation_metrics = regression_metadata["metrics"]
    criterion_explanations = [
        {
            "code": code,
            "score": validated.criteria[code]["score"],
            "evidence": validated.criteria[code]["evidence"],
            "shap_contribution": shap_result["contributions"][code],
            "shap_unit": "percentage_points",
        }
        for code in CRITERION_CODES
    ]
    result = {
        "schema_version": "robo-anthro-photo-analysis-v1",
        # Keep the raw object exactly 18 keys; runtime/provenance metadata stays separate.
        "criteria": validated.criteria,
        "criterion_explanations": criterion_explanations,
        "prediction": {
            "target": "anthropomorphism_percent_A",
            "percentage": prediction["percentage"],
            "raw_prediction": prediction["raw_prediction"],
            "clamped": prediction["clamped"],
            "expected_error": {
                "validation_scheme": "leave_one_robot_out",
                "mae": validation_metrics["leave_one_robot_out"]["mae"],
                "r2": validation_metrics["leave_one_robot_out"]["r2"],
            },
            "expert_group_validation": {
                "mae": validation_metrics["expert_group"]["mae"],
                "r2": validation_metrics["expert_group"]["r2"],
            },
            "missing_count": prediction["missing_count"],
            "missing_criteria": prediction["missing_criteria"],
            "reliability_status": prediction["reliability_status"],
            "imputation_method": prediction["imputation_method"],
            "rubric_status": vlm_metadata["rubric_status"],
            "status": "exploratory",
            "clamp_note": "raw prediction was clipped to [0, 100]" if prediction["clamped"] else None,
        },
        "shap": {
            **shap_result,
            "unit": "percentage_points",
            "causality_note": "SHAP describes associational model contributions; it does not establish causation.",
        },
        "assumptions": {
            "R_псих": {
                "value": None,
                "status": "not_computed",
                "kind": "parameter_assumption",
                "parameter_source": "not_provided",
                "note": "Параметрическое допущение; не измерено по экспертным данным. Значение и источник параметров не предоставлены.",
            },
        },
        "model_metadata": {
            "vlm": vlm_metadata,
            "generation": {"temperature": 0, "seed": args.vlm_seed},
            "regression": {
                "model_version": regression_metadata["model_version"],
                "model_name": regression_metadata["model_name"],
                "feature_set": regression_metadata["feature_set"],
                "seed": regression_metadata["seed"],
                "validation_metrics": validation_metrics,
            },
        },
        "interpretation": (
            "The percentage is a regression estimate, not a direct measurement. The VLM rubric is provisional; "
            "expert-scale alignment and end-to-end photographic accuracy are not validated."
        ),
    }
    deferred = _adoption_deferred_notice(args.request_adoption_probability)
    if deferred is not None:
        result["deferred_calculations"] = [deferred]
    return result


def _save_photo_result(path: Path, result: dict[str, object]) -> None:
    """Persist a completed JSON result locally; no user or respondent IDs are added."""
    target = path.expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    args = build_parser().parse_args()
    if args.request_adoption_probability and not args.photo:
        raise SystemExit("--request-adoption-probability требует --photo")
    if args.photo:
        if (args.workbook or args.predict or args.fit_artifact or args.quality_only or args.robot
                or args.feature_set or args.include_robot or args.exclude_robot or args.model_artifact):
            raise SystemExit("--photo несовместим с workbook, --predict и режимами обучения/классификации")
        result = _photo_analysis(args)
        if args.result_file:
            try:
                _save_photo_result(args.result_file, result)
            except OSError as exc:
                raise SystemExit(f"Не удалось сохранить результат: {exc}") from exc
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if args.predict:
        if not args.model_artifact:
            raise SystemExit("Для --predict требуется --model-artifact")
        artifact = load_calibrated_model(args.model_artifact)
        if args.feature_set is not None and args.feature_set != artifact.metadata["feature_set"]:
            raise SystemExit("--feature-set не соответствует выбранному model artifact")
        artifact_label = artifact.metadata["label"]
        artifact_robot = artifact_label.split("_")[0] + "_" + artifact_label.split("_")[1] if artifact_label.startswith("robot_") else None
        if args.robot and artifact_robot is None:
            raise SystemExit("--robot применим только к per-robot model artifact")
        if args.robot and args.robot != artifact_robot:
            raise SystemExit("--robot не соответствует выбранному model artifact")
        requested_identity = True if args.include_robot else False if args.exclude_robot else None
        if requested_identity is not None and requested_identity != bool(artifact.metadata["robot_identity"]):
            raise SystemExit("Настройки robot identity не соответствуют выбранному model artifact")
        try:
            payload = json.loads(args.predict.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Не удалось прочитать JSON прогноза: {exc}") from exc
        records = payload if isinstance(payload, list) else [payload]
        if not records or any(not isinstance(row, dict) for row in records):
            raise SystemExit("Вход JSON должен быть объектом признаков или массивом таких объектов")
        for record_number, record in enumerate(records, start=1):
            missing = sorted(set(artifact.features) - set(record))
            unexpected = sorted(set(record) - set(artifact.features))
            if missing or unexpected:
                details = []
                if missing:
                    details.append(f"не хватает признаков: {', '.join(missing)}")
                if unexpected:
                    details.append(f"неожиданные признаки: {', '.join(unexpected)}")
                raise SystemExit(f"Запись {record_number}: " + "; ".join(details))
            if any(value is not None and (not isinstance(value, (int, float)) or isinstance(value, bool))
                   for key, value in record.items() if key not in {"gender", "robot"}):
                raise SystemExit(f"Запись {record_number}: числовые признаки должны быть числами или null")
            if "gender" in record and record["gender"] is not None and not isinstance(record["gender"], str):
                raise SystemExit(f"Запись {record_number}: gender должен быть строкой или null")
            if "robot" in record and record["robot"] is not None and not isinstance(record["robot"], str):
                raise SystemExit(f"Запись {record_number}: robot должен быть строкой или null")
        frame = pd.DataFrame.from_records(records, columns=artifact.features)
        for column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce") if column not in {"gender", "robot"} else frame[column]
        output = {"model": artifact.metadata, "predictions": artifact.predict(frame),
                  "interpretation": "Риск оценивает несогласие с экспертным классом; это не гарантия объективной истины."}
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    if not args.workbook:
        raise SystemExit("Укажите workbook или используйте --predict INPUT.json")
    if args.feature_set is None:
        args.feature_set = "appearance"
    if args.folds < 2:
        raise SystemExit("--folds должен быть не меньше 2")
    if args.fit_artifact and args.quality_only:
        raise SystemExit("--fit-artifact несовместим с --quality-only")
    if args.robot and args.include_robot:
        raise SystemExit("--include-robot доступен только для pooled модели; при выборе --robot он не нужен")
    data, _mapping = read_workbook(args.workbook)
    quality = data_quality_summary(data)
    # Mapping is intentionally not serialized; the parser validates it in memory.
    data["target_class"] = prepare_targets(data)
    config = {"workbook": "<local input workbook>", "seed": args.seed, "requested_folds": args.folds,
              "calibration": {"method": "nested StratifiedGroupKFold sigmoid", "ensemble": "mean calibrated member probabilities",
                              "inner_fold_reduction": "decrement folds until each train/calibration partition has all classes; otherwise insufficient_support",
                              "metrics": ["multiclass_brier", "log_loss", "top_label_ece_equal_width_5_bins"],
                              "reliability_bin_edges": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                              "minimum_independent_groups_per_risk_bin": 10,
                              "bootstrap": {"unit": "respondent_group", "samples": 300, "confidence": 0.95}},
              "target_bins": {"low": "[0,34)", "medium": "[34,67)", "high": "[67,101)"},
              "feature_sets": ["appearance", "extended"], "identity_predictor": "respondent IDs excluded; robot identity compared in pooled models",
              "shap": {"method": "PermutationExplainer probability output", "background_groups_per_fold": 8,
                        "explanation_groups_per_fold": 4,
                        "max_evals": 2 * len(predictor_columns("extended")) + 1,
                        "seed_policy": "derived deterministically from analysis seed and fold"},
               "source_workbook_modified": False}
    if args.quality_only:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "data_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Агрегаты качества записаны: {args.output.resolve()}")
        return 0
    results = run_analyses(data, n_splits=args.folds, seed=args.seed)
    files = write_reports(args.output, config=config, quality=quality, frame=data, results=results)
    if args.fit_artifact:
        if args.robot:
            model_frame = data.loc[data["robot"] == args.robot].copy()
            model_label = f"{args.robot}_{args.feature_set}"
        else:
            model_frame = data.copy()
            model_label = f"pooled_{args.feature_set}_robot_{'yes' if args.include_robot else 'no'}"
        trained = fit_calibrated_pipeline(model_frame, args.feature_set, include_robot=args.include_robot,
                                          n_splits=args.folds, seed=args.seed, label=model_label)
        artifact_path = args.model_artifact or (args.output / f"{model_label}.joblib")
        saved, metadata_path = save_calibrated_model(trained, artifact_path)
        files.extend([saved, metadata_path])
    print(f"Создано агрегированных файлов: {len(files)}; каталог: {args.output.resolve()}")
    print(f"Модели с достаточной поддержкой: {sum(r['status'] == 'supported' for r in results)}/{len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
