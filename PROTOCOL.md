# ECG Arrhythmia Detection Protocol

This protocol defines the minimum standard for the next publication-quality rerun. The archived notebooks remain exploratory evidence until a run satisfies this document.

## Objective

Evaluate whether ECG beat morphology supports reliable multiclass arrhythmia classification under a reproducible, patient-independent evaluation design.

## Scope

In scope:

- MIT-BIH-derived ECG beat classification.
- Logistic Regression, Random Forest, and one-dimensional CNN baselines.
- Pre-segmented heartbeat tables and raw MLII beat-window extraction.
- Patient-wise evaluation and class-balanced reporting.

Out of scope:

- Clinical diagnosis or patient-care decision support.
- Claims of medical-device performance.
- Hyperparameter searches without a locked evaluation split.

## Data Requirements

For every run, record:

- dataset name, source URL, version, license, and download date;
- file list and input checksums;
- included records and excluded records;
- annotation symbols found, mapped, skipped, and unmapped;
- class distribution before and after filtering;
- patient or record identifiers used for split groups.

No dataset files should be committed to this repository.

## Splitting Rules

Use patient-wise or record-wise splits for raw MIT-BIH record experiments.

Rules:

- A record must not appear in both train and test partitions.
- Validation data must be split from the training side only.
- CNN validation must use a representative stratified split, not the ordered tail of the dataset.
- Beat-level random splitting is allowed only for exploratory baselines where patient identifiers are unavailable and must be labeled as leakage-risk exploratory evidence.

## Label Mapping Rules

Before training, produce a label audit table:

| Field | Required |
|---|---|
| Annotation symbol | Yes |
| Mapped class | Yes |
| Count | Yes |
| Included/skipped status | Yes |
| Rationale for skipped symbols | Yes |

The mapping must explicitly handle normal, supraventricular, ventricular, fusion, paced, and unknown symbols. Any unmapped symbols must be reviewed before model training.

## Model Families

Baseline models:

- Logistic Regression
- Random Forest
- 1D CNN

Each model run must define:

- input representation;
- preprocessing;
- random seed;
- model parameters;
- class weighting or imbalance strategy, if any;
- training, validation, and test partitions;
- artifact output paths.

## Required Metrics

Accuracy alone is insufficient. Every reviewed run must report:

- overall accuracy;
- macro precision, recall, and F1;
- weighted precision, recall, and F1;
- per-class precision, recall, and F1;
- confusion matrix;
- class support counts;
- train/validation/test class distributions.

For imbalanced results, macro-level metrics should control the research interpretation more than raw accuracy.

## Provenance Requirements

Record:

- repository commit SHA;
- Python version;
- package versions;
- operating system;
- hardware or runtime environment;
- random seeds;
- training runtime;
- generated artifacts and checksums.

Recommended artifacts:

- `reports/<run-id>/metrics.json`
- `reports/<run-id>/confusion_matrix.csv`
- `reports/<run-id>/class_distribution.csv`
- `reports/<run-id>/provenance.json`
- `reports/<run-id>/model_card.md`

## Review Gate

A run is review-ready only when:

- the data source and split design are documented;
- no patient/record leakage is present for raw-record experiments;
- annotation mapping has been audited;
- all required metrics are present;
- code and outputs can be reproduced from a clean checkout;
- limitations are documented without overstating clinical value.

## Clinical Use Boundary

This repository is for research and education only. It is not clinically validated and must not be used to diagnose, monitor, or treat patients.

