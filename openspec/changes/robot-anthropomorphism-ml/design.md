# Design

## Context

See [proposal.md](proposal.md) for motivation and [specs/anthropomorphism-modeling/spec.md](specs/anthropomorphism-modeling/spec.md) for observable requirements. The repository contains the source XLSX and OpenSpec scaffolding, but no application code, tests, or Python dependency manifest. The workbook has 101 rows and 147 columns: respondent metadata followed by seven repeated 20-column robot blocks. Values are predominantly text-formatted; missing/“Н/О” markers occur, and headers are not perfectly consistent across repeated blocks. This makes explicit schema validation and a documented column map essential.

The program is a Python application launched from a project virtual environment managed by `uv`; dependencies are declared in `pyproject.toml` and locked in `uv.lock`. The source workbook remains local and untracked, and the CLI receives its path as an argument.

Each respondent rates multiple robots, so pooled rows are clustered/repeated measures. Per-robot sample size is about 101 before exclusions; the pooled table has up to 707 respondent-robot rows but not 707 independent people. The target is the respondent-provided overall percentage, not a separately observed physical ground truth.

## Goals / Non-Goals

**Goals:**

- Define a testable and auditable workbook-to-long-table transformation and preserve the original source file.
- Produce comparable three-class classification analyses per robot and pooled, with validation splits grouped by respondent.
- Separate robot-description predictors from subjective impression and respondent-level exploratory variables.
- Keep evaluation and feature interpretation appropriate to the small, clustered, potentially imbalanced dataset.

**Non-Goals:**

- Claim causal effects of physical robot features from observational expert ratings.
- Predict objective/externally measured anthropomorphism or robot identity from this single workbook.
- Deploy a production service, interactive dashboard, or continuously updated model.
- Treat classic latent factor analysis as equivalent to predictive feature importance; any such analysis would be a separately scoped extension.

## Decisions

### 1. Use explicit workbook schema mapping and a long-form analysis table

Map each repeated 20-column group to a stable robot key (`robot_1` … `robot_7`) using its position and validated headers. Use metadata column `ID` as an ephemeral respondent grouping key (it is unique in the inspected workbook); map it to anonymized in-memory group tokens before constructing the analysis table, and exclude name and ID values from predictors and output. The same name appears with distinct IDs in two rows, so the analysis must not merge respondents by name and must disclose that repeated submissions under new IDs could still cause leakage. Normalize numeric-looking strings and text markers explicitly, preserve raw source coordinates/column names in mapping metadata, and report schema drift, missingness, and excluded target rows before fitting.

**Alternatives considered:** infer robot groups from header text alone; rejected because repeated headers are identical and some header labels/order have inconsistencies. Renaming or editing the source workbook is rejected to maintain provenance.

### 2. Keep a fixed, interpretable target definition

Use the agreed global bins: low [0,34), medium [34,67), high [67,101), equivalent for integer scores to 0–33, 34–66, and 67–100. Apply exactly the same mapping to every robot and the pooled analysis. Preserve the original numeric target for data checks and descriptive statistics; classification is the primary modeling task.

**Alternatives considered:** per-robot tertiles; rejected because class meaning and thresholds would differ by robot. Quantile bins over the whole dataset; rejected because they change with data distribution and are less readily interpretable. Continuous regression can be considered later but is not part of this change.

### 3. Compare feature sets to avoid target-adjacent leakage in interpretation

Run at least two explicitly named feature sets on identical eligible folds: (A) robot appearance criteria (13 ratings) as the primary feature set; (B) extended predictors adding the five impression scales, confidence, and respondent demographics. Report the latter as exploratory because impression ratings may be conceptually close to the integrated target, and demographic variables describe raters rather than robot properties. The respondent identifier is never a predictor. All preprocessing, imputation, encoding, scaling, feature selection, and resampling (if justified) must be fit inside each training fold.

**Alternatives considered:** use every numeric column as a predictor; rejected due to direct target leakage, identity leakage, and confounding of robot attributes with rater attributes. Excluding the extended set entirely was considered but would omit the user's request to use people’s data; the separate, labeled comparison preserves it without conflating interpretations.

### 4. Validate by respondent group and report class-wise performance

For each robot, split on respondent identity, stratifying at group level where feasible. For the pooled model, keep every row for one respondent in the same fold. Use repeated grouped cross-validation when the available group and class counts support it; otherwise reduce folds or mark performance unsupported rather than reverting to row-wise random splitting. Report macro-F1 and balanced accuracy as primary summaries, plus per-class precision/recall/F1, support, confusion matrices, and fold-level spread. Include a majority-class baseline. Fix and record random seeds and split logic without publishing respondent IDs. Compare the pooled model with no robot identity feature against an identity-aware variant under the same respondent-grouped folds; label them separately because they answer different prediction questions.


**Alternatives considered:** random row split; rejected because the same person contributes multiple robot ratings and would leak response tendencies across train/test. A single holdout set was considered but would waste scarce examples and yield unstable estimates.

### 5. Prefer transparent baselines; compare complexity only when data support it

Start with a class-weighted multinomial logistic regression pipeline as a transparent baseline; use fold-local imputation and scaling, and encode categorical respondent fields only in the extended feature set. Consider a shallow tree-based or other regularized nonlinear comparator only if it can be evaluated under the same grouped folds without extensive hyperparameter search. Any class rebalancing must occur inside training folds only. Do not select a model based on accuracy alone.

**Alternatives considered:** deep models or large grid searches; rejected as disproportionate for roughly 100 independent respondents per robot. A single decision tree is easy to show but can be highly unstable; retain only as an optional visual aid, not the sole model.

### 6. Treat feature importance as predictive association and quantify instability

Compute permutation importance on held-out groups/folds, report the distribution and direction where meaningful, and pair it with standardized logistic coefficients as a model-specific view. Aggregate or compare feature importance only with explicit caveats about correlated predictors and fold instability. A feature with unstable ranks must be identified as such. Do not report causal language. Report appearance-only and extended-set analyses separately.

**Alternatives considered:** one global importance ranking from in-sample fit; rejected due to optimistic bias. SHAP as a required dependency; rejected because it adds complexity and can imply more certainty than the small data supports.

### 7. Produce local, privacy-conscious artifacts

Provide a reproducible Python command-line analysis entry point and save aggregate outputs (configuration, validation metrics, class support, feature importance, and reports) under a designated results directory. Generate Markdown and CSV outputs for developer review, plus an HTML report and CSV tables for stakeholder evaluation. Do not write names or respondent IDs into reports or model features; keep the raw workbook local and untracked by default, and accept its path as an input. Avoid committing generated model artifacts or derived personal data by default.

Use `uv` as the sole project package/dependency manager: declare runtime and development dependencies and CLI/test commands in `pyproject.toml`, commit `uv.lock`, and create/use the project `.venv` through `uv sync`. Developer and CI commands must use `uv run` (including tests and the analysis CLI); do not require global installation of project dependencies or a separate pip workflow. Document the supported Python version in project metadata and validate compatibility through the lockfile and CI/test run.

**Alternatives considered:** interactive dashboard or API; excluded from scope. Save only a fitted model; rejected because it is insufficient to audit a small-sample exploratory analysis.

## Risks / Trade-offs

- [Small effective sample and rare bins produce unstable estimates] → Show per-fold results/support, grouped validation, baseline comparisons, and explicit insufficiency status; do not overstate generalization.
- [Header inconsistency or a shifted repeated block mislabels a robot/criterion] → Validate every group against an explicit map and fail loudly on mismatch; include a small fixture derived from the workbook schema.
- [Missingness and “Н/О” may be systematic, not random] → Never turn them into zero; report missingness patterns and fit any imputation inside training folds.
- [The pooled model may learn respondent style or robot identity rather than general appearance relationships] → Group by respondent, compare appearance-only with extended predictors, and make robot indicator inclusion an explicitly reported design choice; initial pooled model should include robot identity only as a contextual categorical feature in a separate variant, not silently.
- [Integrated score and impression scales share subjective content] → Keep scales out of the primary appearance-only model and label models that include them as predictive/exploratory rather than causal.
- [Repeated answers by the same person violate naïve independence assumptions] → Use respondent-grouped validation and describe pooled metrics as generalization to unseen respondents, not as independent observations.
- [Personal data could leak through intermediate files] → Do not export raw row-level data or identifiers; keep intermediate tables local and aggregate published outputs.

## Migration Plan

No existing application/API or persisted model requires migration. Add the analysis and tests alongside existing project files. Validate against the supplied workbook read-only, generate outputs in a non-source results location, and document the command/configuration. Rollback consists of removing the new analysis code and generated artifacts; the original workbook remains unchanged. Do not commit generated artifacts or derived personal data without an explicit project decision.
