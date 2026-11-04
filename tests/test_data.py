from pathlib import Path

import pytest
from openpyxl import Workbook, load_workbook

from robo_anthro_score.data import APPEARANCE_NAMES, ROBOTS, TARGET_NAME, data_quality_summary, prepare_targets, read_workbook


def fixture_workbook(path: Path, n: int = 3):
    wb = Workbook()
    ws = wb.active
    base = ["ID", "start", "created", "duration", "ФИО", "Пол", "Возраст"]
    robot_headers = []
    for i in range(7):
        features = [f"feature_{j}" for j in range(13)]
        features[11], features[12] = "Признак этнической определенности", "Признак возрастной определенности"
        robot_headers += features + [f"Е0{j}" for j in range(1, 6)] + ["Интегральная оценка", "Уверенность"]
    ws.append(base + robot_headers)
    for r in range(n):
        row = [str(100 + r), None, None, None, f"Имя {r}", "Жен.", str(24 + r)]
        for i in range(7):
            row += [str((r + j) % 8 + 1) for j in range(13)] + ["2"] * 5 + [str(r * 50), "3"]
        ws.append(row)
    wb.save(path)


def test_long_mapping_and_provenance(tmp_path):
    path = tmp_path / "fixture.xlsx"
    fixture_workbook(path)
    data, mapping = read_workbook(path)
    assert list(data.robot.drop_duplicates()) == list(ROBOTS)
    assert len(data) == 21
    assert all(name in data for name in APPEARANCE_NAMES)
    assert TARGET_NAME in data
    assert data.iloc[0].source_excel_row == 2
    assert data.iloc[0].target_source_column == 26
    assert mapping["groups"]["robot_7"]["excel_columns_1based"] == [128, 147]
    assert set(data.reference_type) == {"expert_survey"}
    assert data.respondent_group.nunique() == 3
    assert "respondent_id" not in data.columns and "name" not in data.columns


def test_missing_markers_are_nan_not_zero(tmp_path):
    path = tmp_path / "fixture.xlsx"
    fixture_workbook(path, 1)
    wb = load_workbook(path)
    wb.active.cell(2, 8, "Н/О")
    wb.active.cell(2, 9, "")
    wb.save(path)
    data, _ = read_workbook(path)
    assert data.loc[0, "body_proportions"] != data.loc[0, "body_proportions"]
    assert data.loc[0, "posture"] != data.loc[0, "posture"]
    assert data.loc[0, "limbs"] == 3


def test_schema_drift_fails_loudly(tmp_path):
    path = tmp_path / "bad.xlsx"
    fixture_workbook(path, 1)
    wb = load_workbook(path)
    wb.active.cell(1, 1, "wrong")
    wb.save(path)
    with pytest.raises(ValueError, match="первая колонка"):
        read_workbook(path)


def test_duplicate_respondent_key_is_rejected(tmp_path):
    path = tmp_path / "dupe.xlsx"
    fixture_workbook(path, 2)
    wb = load_workbook(path)
    wb.active.cell(3, 1, "100")
    wb.save(path)
    with pytest.raises(ValueError, match="повторяющиеся ключи"):
        read_workbook(path)


def test_boundaries_and_invalid_targets():
    import pandas as pd
    frame = pd.DataFrame({TARGET_NAME: [0, 33, 34, 66, 67, 100, -1, 101, "bad", None]})
    assert list(prepare_targets(frame).astype(str)) == ["low", "low", "medium", "medium", "high", "high", "<NA>", "<NA>", "<NA>", "<NA>"]


def test_quality_summary_is_aggregate_only(tmp_path):
    path = tmp_path / "fixture.xlsx"
    fixture_workbook(path, 2)
    data, _ = read_workbook(path)
    quality = data_quality_summary(data)
    text = str(quality)
    assert "Имя" not in text and "100" not in text
    assert quality["row_count"] == 14
    assert quality["duplicate_key_count"] == 0
    assert "identity_note" in quality


def test_real_workbook_layout_and_missing_confidence():
    paths = list(Path(__file__).resolve().parents[1].glob("*.xlsx"))
    if not paths:
        pytest.skip("source workbook is local and not required for unit tests")
    frame, mapping = read_workbook(paths[0])
    assert len(frame) == 707 and frame.robot.nunique() == 7
    assert frame.respondent_group.nunique() == 101
    assert frame.confidence.isna().all()
    assert mapping["groups"]["robot_1"]["target_excel_column_1based"] == 26
    assert mapping["groups"]["robot_1"]["confidence_status"] == "all_missing"
    assert mapping["header_drift"]
    assert "body_proportions" in frame
