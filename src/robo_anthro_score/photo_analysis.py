"""Reusable photo-to-percentage analysis shared by CLI and web services."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .regression import explain_percentage
from .regression_artifacts import load_regression_model
from .vlm_client import (
    DEFAULT_ENDPOINT,
    DEFAULT_MODEL_VARIANT,
    DEFAULT_SEED,
    VLMClient,
)
from .vlm_input import read_supported_image
from .vlm_rubric import CRITERION_CODES
from .vlm_validation import ExtractionClient, extract_validated


def adoption_deferred_notice(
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


def analyze_photo(
    photo_path: str | Path,
    *,
    regression_artifact: str | Path | None = None,
    regression_model: Any | None = None,
    regression_metadata: dict[str, Any] | None = None,
    vlm_client: ExtractionClient | None = None,
    vlm_endpoint: str = DEFAULT_ENDPOINT,
    model_variant: str = DEFAULT_MODEL_VARIANT,
    vlm_seed: int = DEFAULT_SEED,
    language: str = "ru",
    max_missing: int = 3,
    request_adoption_probability: bool = False,
) -> dict[str, object]:
    """Run a complete image-to-percentage analysis or fail without partial output.

    Callers may provide a model and validated metadata already loaded at service
    startup. Otherwise a trusted local artifact is loaded for this invocation.
    """
    # Validate and fully decode the photo before loading models or contacting the VLM.
    read_supported_image(photo_path)

    if (regression_model is None) != (regression_metadata is None):
        raise ValueError("regression_model and regression_metadata must be provided together")
    if regression_model is None:
        if regression_artifact is None:
            raise ValueError("regression_artifact is required when no model is provided")
        regression_model, regression_metadata = load_regression_model(regression_artifact)

    client = vlm_client
    if client is None:
        client = VLMClient(
            endpoint=vlm_endpoint,
            model_variant=model_variant,
            seed=vlm_seed,
        )
    validated = extract_validated(client, photo_path, language=language)
    prediction = explain_percentage(
        regression_model, validated.criteria, max_missing=max_missing,
    )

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
    result: dict[str, object] = {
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
            "generation": {"temperature": 0, "seed": vlm_seed},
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
    deferred = adoption_deferred_notice(request_adoption_probability)
    if deferred is not None:
        result["deferred_calculations"] = [deferred]
    return result
