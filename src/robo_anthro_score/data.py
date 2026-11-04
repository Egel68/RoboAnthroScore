"""Workbook schema, parsing, and aggregate data-quality helpers."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import load_workbook

from .vlm_audit import EXPERT_SURVEY_REFERENCE_TYPE

ROBOTS = tuple(f"robot_{i}" for i in range(1, 8))
APPEARANCE_NAMES = (
    "body_proportions", "posture", "limbs", "body_covering", "clothing",
    "skull_architecture", "eyes_gaze", "facial_expression", "skin_texture",
    "hair", "gender_presentation", "ethnic_definition", "age_presentation",
)
IMPRESSION_NAMES = ("impression_attractiveness", "impression_openness", "impression_warmth", "impression_competence", "impression_safety")
TARGET_NAME = "anthropomorphism_percent"
CONFIDENCE_NAME = "confidence"
GROUP_WIDTH = 20
EXPECTED_HEADERS = 7 + GROUP_WIDTH * 7


def _norm_header(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").replace("\u00a0", " ").replace("\t", " ").strip()).casefold()


def _parse_numeric(value: Any) -> float:
    if value is None:
        return math.nan
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip()
    if not text or text.casefold() in {"н/о", "н\о", "н/а", "n/a", "na", "нет данных", "—", "-"}:
        return math.nan
    text = text.replace(" ", "").replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return math.nan


def _validate_headers(headers: list[Any]) -> None:
    issues: list[str] = []
    if len(headers) != EXPECTED_HEADERS:
        issues.append(f"ожидалось {EXPECTED_HEADERS} колонок, получено {len(headers)}")
    mandatory = {0: "ID", 4: "ФИО", 5: "пол", 6: "возраст"}
    for index, label in mandatory.items():
        if index >= len(headers) or not str(headers[index] or "").strip():
            issues.append(f"отсутствует обязательный заголовок {label} в колонке {index + 1}")
    if headers and _norm_header(headers[0]) != "id":
        issues.append("первая колонка должна иметь заголовок ID")
    if len(headers) >= EXPECTED_HEADERS:
        target_indices = [25 + GROUP_WIDTH * i for i in range(7)]
        for i, index in enumerate(target_indices, 1):
            label = _norm_header(headers[index])
            if not ("интегральн" in label or "человекоподоб" in label):
                issues.append(f"группа robot_{i}: неожиданный заголовок итоговой оценки в колонке {index + 1}")
        for i in range(7):
            start = 7 + GROUP_WIDTH * i
            block = headers[start:start + 13]
            if len(block) != 13 or any(h is None or not str(h).strip() for h in block):
                issues.append(f"группа robot_{i + 1}: пропущен заголовок признака")
    if issues:
        raise ValueError("Ошибка схемы книги: " + "; ".join(issues))


def read_workbook(path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read workbook without modifying it; return long table and source mapping."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Книга не найдена: {source}")
    workbook = load_workbook(source, read_only=True, data_only=True)
    sheet = workbook.active
    rows = sheet.iter_rows(values_only=True)
    headers = list(next(rows, ()))
    _validate_headers(headers)
    normalized = [_norm_header(h) for h in headers]
    dup_headers = [h for h, count in Counter(normalized).items() if h and count > 1]
    mapping: dict[str, Any] = {
        "sheet": sheet.title,
        "metadata_columns": {"respondent_id_column_1based": 1, "name_column_1based": 5, "gender_column_1based": 6, "age_column_1based": 7},
        "groups": {},
        "header_drift": [],
        "duplicate_header_labels_expected": len(dup_headers),
    }
    records: list[dict[str, Any]] = []
    seen_id_hashes: set[str] = set()
    duplicate_ids = 0
    respondent_count = 0
    for excel_row, row in enumerate(rows, start=2):
        values = list(row)
        if len(values) < EXPECTED_HEADERS:
            values.extend([None] * (EXPECTED_HEADERS - len(values)))
        raw_id = values[0]
        if raw_id is None or str(raw_id).strip() == "":
            continue
        respondent_count += 1
        respondent_key_hash = hashlib.sha256(str(raw_id).strip().encode("utf-8")).hexdigest()
        if respondent_key_hash in seen_id_hashes:
            duplicate_ids += 1
        seen_id_hashes.add(respondent_key_hash)
        group_token = f"group_{respondent_count}"
        for robot_index, robot_key in enumerate(ROBOTS):
            start = 7 + GROUP_WIDTH * robot_index
            feature_offsets = list(range(13))
            # Blocks 2-7 may permute age and ethnicity columns; resolve each by its own header.
            for offset in (11, 12):
                header = _norm_header(headers[start + offset])
                if "возраст" in header:
                    feature_offsets[12] = offset
                elif "этничес" in header:
                    feature_offsets[11] = offset
            record: dict[str, Any] = {
                "reference_type": EXPERT_SURVEY_REFERENCE_TYPE,
                "respondent_group": group_token,
                "robot": robot_key,
                "gender": values[5],
                "age": _parse_numeric(values[6]),
                "source_excel_row": excel_row,
                "source_robot_block": robot_index + 1,
                "target_source_column": start + 19,
                TARGET_NAME: _parse_numeric(values[start + 18]),
                "confidence": _parse_numeric(values[start + 19]),
            }
            for feature, offset in zip(APPEARANCE_NAMES, feature_offsets):
                record[feature] = _parse_numeric(values[start + offset])
            for offset, feature in enumerate(IMPRESSION_NAMES):
                record[feature] = _parse_numeric(values[start + 13 + offset])
            record["source_feature_columns"] = ",".join(str(start + j + 1) for j in feature_offsets)
            records.append(record)
            if robot_key not in mapping["groups"]:
                feature_mapping = {name: {"excel_column_1based": start + offset + 1,
                                          "header": str(headers[start + offset])}
                                   for name, offset in zip(APPEARANCE_NAMES, feature_offsets)}
                mapping["groups"][robot_key] = {
                    "excel_columns_1based": [start + 1, start + GROUP_WIDTH],
                    "target_excel_column_1based": start + 19,
                    "confidence_excel_column_1based": start + 20,
                    "confidence_status": "column_present",
                    "feature_headers": [str(headers[start + j]) for j in range(13)],
                    "feature_mapping": feature_mapping,
                    "target_header": str(headers[start + 18]),
                }
    workbook.close()
    if duplicate_ids:
        raise ValueError(f"Обнаружены повторяющиеся ключи ID респондента: {duplicate_ids}")
    if mapping["groups"]:
        for robot_key, group_info in mapping["groups"].items():
            block_idx = int(robot_key.split("_")[1]) - 1
            confidence_values = [record["confidence"] for record in records[block_idx::len(ROBOTS)]]
            group_info["confidence_status"] = "all_missing" if all(pd.isna(v) for v in confidence_values) else "has_values"
        baseline = mapping["groups"]["robot_1"]["feature_headers"]
        for robot_key in ROBOTS[1:]:
            observed = mapping["groups"][robot_key]["feature_headers"]
            for offset, (expected, actual) in enumerate(zip(baseline, observed), start=1):
                if _norm_header(expected) != _norm_header(actual):
                    mapping["header_drift"].append({"robot": robot_key, "block_offset_1based": offset,
                                                     "reference": expected, "observed": actual})
    mapping["duplicate_id_count"] = duplicate_ids
    mapping["respondent_count"] = respondent_count
    mapping["unique_id_count"] = len(seen_id_hashes)
    return pd.DataFrame.from_records(records), mapping


def data_quality_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Return aggregate-only quality statistics; no names, IDs, or group tokens."""
    feature_columns = [c for c in frame.columns if c in APPEARANCE_NAMES + IMPRESSION_NAMES + ("age", "confidence")]
    targets = pd.to_numeric(frame[TARGET_NAME], errors="coerce")
    valid = targets.notna() & targets.between(0, 100)
    missingness = {}
    for robot in ROBOTS:
        subset = frame.loc[frame["robot"] == robot]
        missingness[robot] = {
            col: {"missing": int(subset[col].isna().sum()), "total": int(len(subset))}
            for col in feature_columns + [TARGET_NAME]
        }
    return {
        "row_count": int(len(frame)),
        "respondent_count": int(frame["respondent_group"].nunique()),
        "duplicate_key_count": int(frame.duplicated(["respondent_group", "robot"]).sum()),
        "valid_target_count": int(valid.sum()),
        "missing_target_count": int(targets.isna().sum()),
        "out_of_range_target_count": int((targets.notna() & ~targets.between(0, 100)).sum()),
        "missingness_by_robot": missingness,
        "identity_note": "Повторные анкеты с разными ID нельзя надёжно обнаружить без объединения по ФИО; объединение по ФИО не выполняется.",
    }


def prepare_targets(frame: pd.DataFrame) -> pd.Series:
    values = pd.to_numeric(frame[TARGET_NAME], errors="coerce")
    valid = values.between(0, 100, inclusive="both")
    bins = pd.Series(pd.NA, index=frame.index, dtype="string")
    bins.loc[valid & (values < 34)] = "low"
    bins.loc[valid & (values >= 34) & (values < 67)] = "medium"
    bins.loc[valid & (values >= 67)] = "high"
    return bins


def predictor_columns(feature_set: str, include_robot: bool = False) -> list[str]:
    if feature_set == "appearance":
        columns = list(APPEARANCE_NAMES)
    elif feature_set == "extended":
        columns = list(APPEARANCE_NAMES + IMPRESSION_NAMES + ("confidence", "age", "gender"))
    else:
        raise ValueError("feature_set must be 'appearance' or 'extended'")
    if include_robot:
        columns.append("robot")
    assert "respondent_id" not in columns and TARGET_NAME not in columns and "name" not in columns
    return columns


def source_provenance(frame: pd.DataFrame) -> dict[str, Any]:
    return {"source_columns": [int(x) for x in frame["source_feature_columns"].iloc[0].split(",")] if len(frame) else [],
            "target_excel_column_1based": int(frame["target_source_column"].iloc[0]) if len(frame) else None}
