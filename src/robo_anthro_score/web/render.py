"""Server-side rendering of the analysis result and its caveats."""
from __future__ import annotations

from html import escape
from typing import Any

CAVEAT_TEXT = (
    "Процент — регрессионная оценка, а не прямое измерение. Ожидаемая MAE относится "
    "к проверке на незнакомом роботе и не является ошибкой именно этого фото. "
    "Вклады критериев описывают ассоциации модели и не доказывают причинность."
)


def _number(value: Any, digits: int, *, signed: bool = False) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _badge(label: str, css_class: str, title: str) -> str:
    return (
        f'<span class="badge {css_class}" title="{escape(title)}">{escape(label)}</span>'
    )


def _criterion_rows(result: dict[str, Any]) -> str:
    explanations = result.get("criterion_explanations") or []
    raw_criteria = result.get("criteria") or {}
    rows: list[str] = []
    for item in explanations:
        code = str(item.get("code", ""))
        score = item.get("score")
        evidence = item.get("evidence")
        contribution = item.get("shap_contribution")
        if score is None:
            score_cell = '<td class="score null">нет оценки</td>'
        else:
            score_cell = f'<td class="score">{escape(str(score))}</td>'
        if evidence is None or str(evidence).strip() == "":
            evidence_cell = '<td class="evidence missing">Основание не указано</td>'
        else:
            evidence_cell = f'<td class="evidence">{escape(str(evidence))}</td>'
        rows.append(
            "<tr>"
            f'<td class="code">{escape(code)}</td>'
            f"{score_cell}{evidence_cell}"
            f'<td class="contribution">{_number(contribution, 2, signed=True)}</td>'
            "</tr>"
        )
    if not rows:
        for code, value in raw_criteria.items():
            rows.append(
                "<tr>"
                f'<td class="code">{escape(str(code))}</td>'
                f'<td class="score">{escape(str(value))}</td>'
                "<td class=\"evidence missing\">Основание не указано</td>"
                '<td class="contribution">—</td>'
                "</tr>"
            )
    return "".join(rows)


def render_result(result: dict[str, Any]) -> str:
    """Render a complete analysis; null scores are shown as missing, never as zero."""
    prediction = result.get("prediction") or {}
    percentage = prediction.get("percentage")
    expected = prediction.get("expected_error") or {}
    expert = prediction.get("expert_group_validation") or {}
    missing_count = prediction.get("missing_count")
    missing_criteria = prediction.get("missing_criteria") or []
    reliability = prediction.get("reliability_status")
    status = prediction.get("status")
    rubric_status = prediction.get("rubric_status")
    vlm = (result.get("model_metadata") or {}).get("vlm") or {}

    badges: list[str] = []
    if status == "exploratory":
        badges.append(_badge(
            "Предварительная оценка (exploratory)",
            "badge-warning",
            "Связь шкалы VLM с экспертной шкалой не подтверждена.",
        ))
    if rubric_status == "provisional":
        badges.append(_badge(
            "Рубрика provisional",
            "badge-warning",
            "Рубрика VLM предварительная и может измениться.",
        ))
    badges_html = f'<div class="badges">{"".join(badges)}</div>' if badges else ""

    if missing_count not in (None, 0):
        missing_detail = (
            f' ({escape(", ".join(str(code) for code in missing_criteria))})'
            if missing_criteria else ""
        )
        missing_html = (
            '<p class="missing-note">Пропущено оценок: '
            f"{escape(str(missing_count))} из 18{missing_detail}.</p>"
        )
    else:
        missing_html = '<p class="missing-note">Все 18 оценок получены.</p>'

    clamped = prediction.get("clamped")
    clamp_html = (
        '<p class="clamp-note">Сырой прогноз был ограничен диапазоном 0–100.</p>'
    ) if clamped else ""

    return (
        '<article class="result" aria-live="polite">'
        '<header class="result-header">'
        f'<p class="result-label">Оценка антропоморфности</p>'
        f'<p class="percentage">{_number(percentage, 1)}<span class="unit"> %</span></p>'
        f"{badges_html}"
        "</header>"
        '<section class="metrics">'
        f'<p><strong>Ожидаемая MAE:</strong> {_number(expected.get("mae"), 1)} п.п.</p>'
        f'<p><strong>R²:</strong> {_number(expected.get("r2"), 2)}</p>'
        f'<p><strong>MAE на экспертных группах:</strong> {_number(expert.get("mae"), 1)} п.п.</p>'
        f'<p><strong>Надёжность:</strong> {escape(str(reliability or "не указана"))}</p>'
        f"{missing_html}"
        f"{clamp_html}"
        "</section>"
        '<p class="caveat">' + escape(CAVEAT_TEXT) + "</p>"
        '<section class="criteria">'
        "<h2>Критерии и вклад в процент</h2>"
        '<table>'
        '<thead><tr><th>Критерий</th><th>Балл</th><th>Основание VLM</th><th>Вклад, п.п.</th></tr></thead>'
        f"<tbody>{_criterion_rows(result)}</tbody>"
        "</table>"
        "</section>"
        '<details class="metadata">'
        "<summary>Технические метаданные</summary>"
        f'<p>Схема: {escape(str(result.get("schema_version", "—")))}</p>'
        f'<p>VLM: {escape(str(vlm.get("model", "—")))}; язык: {escape(str(vlm.get("language", "—")))};</p>'
        f'<p>Попыток извлечения: {escape(str(vlm.get("attempts", "—")))}</p>'
        '<p>Вклады SHAP приведены в процентных пунктах и не являются причинным эффектом.</p>'
        "</details>"
        "</article>"
    )


def render_error(message: str, *, status: int | None = None) -> str:
    """Render a recoverable error without any previous or partial prediction."""
    code = f" (код {status})" if status else ""
    return (
        '<div class="error" role="alert">'
        f'<p class="error-title">Не удалось получить результат{escape(code)}.</p>'
        f'<p class="error-message">{escape(message)}</p>'
        '<p class="error-hint">Проверьте файл и доступность локальных сервисов, затем повторите анализ.</p>'
        "</div>"
    )


def render_idle() -> str:
    return (
        '<p class="idle">Выберите фотографию робота и запустите анализ. '
        "Изображение обрабатывается локально.</p>"
    )
