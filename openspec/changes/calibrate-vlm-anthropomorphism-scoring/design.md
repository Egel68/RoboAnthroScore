# Design

## Context

See `proposal.md` for motivation and `specs/vlm-score-calibration/spec.md` for the behavior contract.

- `vlm_rubric.py` currently defines 0/7 endpoints; 1–6 are only described as ordered intermediate scores. `vlm_client.py` sends one generic system prompt plus all criteria, and metadata records the rubric version but not the prompt version. `vlm_validation.py` checks JSON structure, range, and language; it cannot establish whether evidence is grounded in the image.
- The existing Russian audit reports MAE 4.1349/7, two repeated output profiles, 72/126 evidence strings copied from anchors, and eight score/anchor contradictions. The English run has a lower exploratory MAE of 2.6746/7, but its evidence review is pending. Neither comparison is definitive ground truth: only seven photos are available, the image-to-survey map is user-supplied, and the `robot_3` label conflicts with the photo.
- The reference photos and model weights are local; the current tested runtime is Qwen2.5-VL-3B on CPU in rootless Podman. The in-progress `vlm-anthropomorphism-pipeline` already provides the extraction contract and initial reference runs; this change is a follow-up and does not replace its remaining tasks.

## Goals / Non-Goals

**Goals:**
- Produce a blind, separately stored AI-audit vector for each of the seven existing photos, including criterion-level visible evidence and provenance.
- Make each 0–7 score operationally interpretable, version prompt and rubric independently, and compare prompt variants without confusing prompt effects with rubric changes.
- Create a reproducible, paired evaluation report that distinguishes agreement with the AI audit from conditional agreement with expert medians and includes human review of evidence grounding.
- Preserve the existing 18-key response JSON and `rubric_status=provisional` until appropriate expert validation is complete.

**Non-Goals:**
- Change the anthropomorphism-percentage regressor, CLI result schema, or Podman topology.
- Treat this assistant's scores, the current survey mapping, or seven photos as expert ground truth or evidence of generalization to unseen robots.
- Fine-tune a model, automatically download weights, or add an external/cloud VLM call to the application.

## Decisions

### D1. Keep audit annotations separate and blind

Create a standalone local audit set keyed by the photo manifest's stable ID and SHA-256. For the actual review, present de-identified image labels and the selected rubric only; do not expose Qwen outputs, the survey medians, or the claimed robot model. Save each annotation with `reference_type=independent_ai_audit`, evaluator/model identifier, timestamp, rubric/prompt versions, image hash, 18 scores, and visible-cue evidence. Keep it under the ignored local VLM results area; do not blend it with the workbook or training rows. This gives the requested stronger-model comparison without misrepresenting it as expert truth or adding an application dependency on that evaluator.

### D2. Version rubric and prompt separately

First look for authoritative anchors in the questionnaire materials. If they are unavailable, create a new explicitly provisional rubric version with criterion-specific, observable descriptions for all levels; do not assume equal spacing between ordinal scores. Keep the model prompt version separate from the rubric version so an A/B comparison can isolate prompt changes. Never overwrite `draft-0` or its reports. Store `prompt_version` beside `rubric_version` in analysis metadata, outside the raw 18-criterion JSON.

### D3. Отделять зрительное наблюдение от применения шкалы

Задать модели явную последовательность: (1) отметить только фактически видимые признаки и видимость нужных областей; (2) сопоставить подтверждённые признаки с якорем каждого критерия и выбрать балл; (3) повторно сверить каждое фактическое утверждение в evidence с исходным изображением. Не дополнять типичную анатомию и не выдавать текст якоря за наблюдение. Видимое отсутствие признака оценивается по нижнему якорю, а `null` применяется только когда признак нельзя рассмотреть. Противоречащее изображению утверждение запускает ограниченное повторное извлечение; если оно остаётся, результат помечается непригодным для процентного прогноза до ручной коррекции. Сначала проверить эту последовательность в одном запросе, сохранив 18-ключевой JSON и не выводя chain-of-thought. Если подтверждённые галлюцинации сохраняются, отдельно измерить дополнительный verifier-pass и его цену по времени/памяти; самопроверка той же модели не считается независимым доказательством.

### D4. Separate prompt-only comparisons from rubric changes

Freeze the existing outputs as the legacy `draft-0` baseline. For a direct prompt comparison, hold image bytes, model/quantization, rubric version, language, seed, temperature, and output settings fixed; change only the prompt version. Compare the legacy `draft-0` outputs separately when the rubric changes, since a changed scale can shift scores independently of prompt quality. Use the English run (current best numerical baseline) as the initial local-prompt comparison language; keep the existing change's language-default decision separate.

The report includes MAE and within-one agreement per criterion and photo against (1) the blind AI audit and (2) expert medians, each in a separate section; it also reports null/coverage, score-anchor contradictions, repeated profiles as a diagnostic, and human labels for evidence. The evidence review separately classifies hallucinated visual details, missed visible details, score-mapping errors, and unverifiable claims. The expert-median comparison remains exploratory until the photo mapping and questionnaire anchors are confirmed. On seven unique photos, report descriptive results only; do not claim statistical significance or unseen-robot accuracy.

Select a revised prompt as experimental default only if it does not worsen the predeclared score-agreement and grounding checks against its matched baseline, improves at least one, and has no unresolved confirmed hallucinated physical detail after bounded retries/review; otherwise retain the baseline. A gain only against the AI audit is reported as inter-model agreement, not as validated accuracy.

### D5. Preserve local processing and compatibility

The application continues to call only its in-pod loopback VLM endpoint. Annotation/review is a separate evaluation artifact, not a new runtime service. Preserve exact 18 criterion keys and `{score, evidence}` fields, strict validation, and existing results; add provenance in surrounding metadata and write new audit reports beside—not over—the current files. No photo, model weight, or personal workbook row is added to Git.

### D6. Разделять ошибки восприятия и оценки

Для каждого фото×критерия независимая проверка размечает наблюдения как подтверждённые либо относит проблему к `hallucinated_visual_detail`, `missed_visible_detail`, `score_mapping_error` или `unverifiable`. Деталь, которой нет на фото, — отдельная ложная визуальная находка; реальная видимая деталь с неподходящим баллом — ошибка сопоставления со шкалой. Отчёт считает эти случаи отдельно от MAE. Кандидат не становится experimental default, пока после ограниченного повтора/коррекции остаётся хотя бы одна подтверждённая галлюцинация физической детали на проверенных изображениях.

## Risks / Trade-offs

- **[Only seven photos and uncertain photo-to-survey links can make aggregate metrics misleading]** → Report per-photo and per-criterion results; identify the `robot_3` caveat and keep expert comparisons exploratory.
- **[A stronger AI evaluator can share biases with the local VLM or simply disagree with people]** → Blind it to prior outputs/medians, store it as an AI audit, and require independent expert validation before removing the provisional status.
- **[The VLM may confirm its own hallucinated claim during a self-check]** → Treat same-model verification as a heuristic only; use blinded independent visual review for the benchmark and do not promote a candidate with unresolved confirmed hallucinations.
- **[More detailed provisional anchors may encode new assumptions or shift the scale]** → Record source and rubric version; compare prompt variants under one fixed rubric and do not pool metrics across rubric versions.
- **[Prompt iteration on the seven known photos can overfit to them]** → Freeze the benchmark protocol before tuning, avoid using the AI audit as training data, and require additional unseen photos with independent ratings before any generalization claim.
- **[A longer prompt or image crops may increase CPU latency or remove context]** → Start with one compact request, measure wall time and memory, and accept crop variants only with paired evidence that they help.
- **[Impression criteria E01–E05 are subjective and cannot be established as objective visual facts]** → Review cue-grounding separately, phrase them as appearance-based impressions, and do not infer a viewer's actual psychological response.

## Migration Plan

1. Keep current `draft-0` prompts, raw outputs, and reports unchanged as the legacy baseline.
2. Add explicit rubric/prompt versions and metadata without changing the raw response schema or existing regression artifacts.
3. Save the blind AI audit and each paired run as new local files under `results/vlm/`; include model/settings and photo hashes in the report.
4. If the candidate fails the comparison, retain the old prompt as the experimental default. Rollback requires only selecting the prior prompt/rubric version; no stored result or workbook migration is needed.