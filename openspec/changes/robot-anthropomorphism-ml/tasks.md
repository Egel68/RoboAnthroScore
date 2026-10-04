# Tasks

## 1. Data ingestion and schema validation

- [x] 1.1 Add Python project structure and declare runtime/development dependencies, CLI entry point, supported Python version, and test commands in `pyproject.toml`; use `uv` to generate and commit `uv.lock` and create the project `.venv`; verify `uv sync --locked` succeeds in a clean environment and `uv run <cli> --help` documents the input workbook path and output locations.
- [x] 1.2 Implement explicit mapping and parsing of respondent metadata and seven repeated 20-column robot groups into a long-form dataset; verify fixture tests assert expected robot keys, criterion names, target columns, and source provenance.
- [x] 1.3 Add schema-drift, duplicate respondent-key, numeric-string, empty-cell, and «Н/О» handling; verify tests fail clearly on invalid headers, confirm missing values are never converted to zero, and report that repeated submissions under different IDs cannot be reliably detected without merging by name.
- [x] 1.4 Add workbook data-quality summary for row counts, duplicate keys, target validity, and per-robot/per-feature missingness without names or IDs; verify output contains only aggregate values.

## 2. Target and feature preparation

- [x] 2.1 Implement target validation and fixed binning into low [0,34), medium [34,67), and high [67,101); verify boundary tests for 0, 33, 34, 66, 67, 100 and invalid/out-of-range targets.
- [x] 2.2 Implement named appearance-only and extended predictor sets with fold-local preprocessing, excluding name and respondent ID from features; verify tests inspect selected columns and enforce no target leakage.
- [x] 2.3 Add anonymized respondent-group metadata and a rule for insufficient group/class support; verify test splits keep all rows for a respondent together and unsupported conditions are reported rather than silently row-split.

## 3. Per-robot modeling and evaluation

- [x] 3.1 Implement per-robot grouped validation with a class-weighted interpretable baseline and majority-class baseline; verify tests confirm respondent separation, fixed seeds, and fold-local fitting.
- [x] 3.2 Calculate class support, confusion matrices, macro-F1, balanced accuracy, per-class metrics, and fold-level variability for each robot; verify metrics against hand-computed fixtures and mark inadequate class support.
- [x] 3.3 Calculate held-out-fold permutation importance and coefficient-based interpretation per robot; verify importance outputs are fold-derived, label unstable ranks, and contain no causal claims.

## 4. Pooled modeling and comparative analysis

- [x] 4.1 Implement respondent-grouped validation for all robot rows and train pooled models without robot identity and with robot identity as a categorical predictor; verify identical group folds are used for both variants and all rows for a respondent stay within one partition.
- [x] 4.2 Evaluate pooled variants and appearance-only/extended feature sets with the same reported metrics and baselines; verify a comparison table identifies feature set, robot-identity setting, class support, and fold variability.
- [x] 4.3 Calculate and report pooled held-out-fold feature importance with limitations for correlated and rater-level predictors; verify separate results for the two robot-identity settings and no exposure of direct IDs.

## 5. Reports and integration

- [x] 5.1 Generate developer Markdown and CSV outputs for configuration, data quality, class distributions, per-robot/pooled metrics, and predictor interpretation; verify documented command produces all expected aggregate files and does not alter the input workbook.
- [x] 5.2 Generate a stakeholder-facing HTML report and companion CSV tables with explanations of fixed bins, validation, uncertainty, limitations, and non-causal interpretation; verify report rendering succeeds and a privacy scan finds no respondent names or IDs.
- [x] 5.3 Add project documentation covering local-only source workbook handling, Python/uv setup (`uv sync --locked`), reproducible `uv run` commands for CLI and tests, output locations, and interpretation boundaries; verify a new developer can run the documented workflow from environment setup through report generation without global dependency installation.
- [x] 5.4 Run `uv sync --locked`, the test suite via `uv run`, and end-to-end validation against the supplied workbook in read-only mode; audit outputs for all seven robots, target bins, grouped folds, missingness, and personal identifiers, verify fixed-seed reproducibility, and record any insufficiently supported models explicitly.
