# ECG Signal Processing for Arrhythmia Detection

> **Research status:** This repository contains archived exploratory experiments. The stored metrics have not yet been validated under a patient-wise evaluation protocol and must not be interpreted as clinical performance or publication-ready evidence. This documentation audit did **not** download data, rerun notebooks, fit models, or generate new predictions.

## Abstract

This project explores beat-level arrhythmia classification using data derived from the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/). It compares Logistic Regression, Random Forest, and a one-dimensional convolutional neural network across two data paths:

1. pre-segmented, normalized heartbeat samples; and
2. beat windows extracted from the MLII lead around annotated R-peaks.

The repository is being prepared for more rigorous research use. Current outputs are preserved as historical evidence, while known threats to validity are tracked as GitHub issues.

## Research objective

The long-term question is whether ECG beat morphology can support reliable multiclass arrhythmia classification under a reproducible, patient-independent evaluation protocol. The current notebooks are exploratory and do not yet answer that question conclusively.

## Repository map

| File | Purpose | Current status |
|---|---|---|
| [`ecg_arrhythmia/`](ecg_arrhythmia/) | Reusable tested helpers for label mapping, window extraction, patient-wise splits, metrics, validation splitting, and provenance | Implementation-ready support code |
| [`tests/`](tests/) | Non-training tests for core research helpers | Runnable with `pytest` |
| [`main.ipynb`](main.ipynb) | Logistic Regression and Random Forest baselines on pre-segmented beats | Archived exploratory outputs |
| [`CNN.ipynb`](CNN.ipynb) | 1D CNN on the same pre-segmented dataset | Archived; validation anomaly |
| [`WINDOW180.ipynb`](WINDOW180.ipynb) | MLII extraction with 180 samples on each side of the R-peak | Archived; final-record-only defect |
| [`WINDOW200.ipynb`](WINDOW200.ipynb) | MLII extraction with 200 samples on each side of the R-peak | Archived; final-record-only defect |
| [`results.ipynb`](results.ipynb) | Consolidated evidence, limitations, and future protocol | Curated research record |
| [`rfcv_Accuracy.npy`](rfcv_Accuracy.npy) | Ten stored Random Forest cross-validation scores | Provenance requires verification |

## Data sources and observed environment

### Pre-segmented heartbeat data

- Kaggle identifier used by the executable notebooks: [`shayanfazeli/heartbeat`](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
- Stored KaggleHub output: version `1`
- Training data: `87,554` beats
- Test data: `21,892` beats
- Representation: `187` signal features plus one class label
- Classes encoded in the dataset: `0` through `4`

The notebooks use the dataset's existing train and test CSV files. They do not construct a new 70:30 split for these experiments, and patient identifiers are not available in the loaded tables.

### Raw MLII window data

- Kaggle identifier used by the executable window notebooks: [`mondejar/mitbih-database`](https://www.kaggle.com/datasets/mondejar/mitbih-database)
- Stored KaggleHub output: version `2`
- Signal lead: MLII
- Intended source: multiple MIT-BIH records and annotation files
- Configured label mapping: five numeric groups

The earlier results narrative linked a different Kaggle mirror. The executable notebooks' persisted output identifies `mondejar/mitbih-database`; dataset provenance remains an open reproducibility task ([#6](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/6)).

## Methods represented in the archive

### Logistic Regression baseline

- Model: `LogisticRegression(max_iter=2000)`
- Evaluation: predefined Kaggle test set
- Additional evaluation: stratified 5-fold and 10-fold cross-validation on the training table

### Random Forest baseline

- Model: `RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1)`
- Evaluation: predefined Kaggle test set
- A separate `.npy` artifact stores ten cross-validation scores, but the generating notebook code is commented out and its exact provenance has not been independently verified.

### CNN experiment

- Architecture: Conv1D layers with 32, 64, and 128 filters; dense layer with 128 units; dropout `0.5`; five-class softmax output
- Optimizer: Adam
- Loss: categorical cross-entropy
- Stored run: 30 epochs, batch size 64, `validation_split=0.2`
- Evaluation: predefined Kaggle test set

### MLII window experiments

The intended process loads raw records, reads annotation R-peaks, extracts a centered beat window, maps annotation symbols, performs a stratified 70:30 beat-level split, and trains a 200-tree Random Forest.

However, beat extraction is in a separate cell after the record-loading loop. Consequently, only the final loaded record contributes beats to the stored results. This is tracked in [#1](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/1).

## Archived results

These values are transcribed from persisted notebook outputs or the committed `.npy` artifact. They were not recomputed during this documentation audit.

| Experiment | Evaluation evidence | Persisted result | Research status |
|---|---|---:|---|
| Logistic Regression | Predefined test table | **91.3393%** accuracy | Archived exploratory result |
| Logistic Regression | Stratified 5-fold CV on training table | **91.3722%** mean accuracy | Archived exploratory result |
| Logistic Regression | Stratified 10-fold CV on training table | **91.3745%** mean accuracy | Archived exploratory result |
| Random Forest | Predefined test table | **97.4785%** accuracy | Archived exploratory result |
| Random Forest | Ten values in `rfcv_Accuracy.npy` | **97.5843%** mean; **97.3501–98.0011%** range | Artifact provenance unverified |
| CNN | Predefined test table | **82.7608%** accuracy | Archived; validation behavior is anomalous |
| Random Forest, 180 samples per side | Stratified beat-level 70:30 split | **99.2736%** accuracy | Final-record-only; not paper-valid |
| Random Forest, 200 samples per side | Stratified beat-level 70:30 split | **99.6368%** accuracy | Final-record-only; not paper-valid |

### Window-output evidence

The persisted window notebooks report:

| Window | Feature matrix | Observed class counts |
|---|---:|---:|
| 180 samples per side | `(2752, 360)` | `2699 / 50 / 3` for classes `0 / 1 / 2` |
| 200 samples per side | `(2752, 400)` | `2699 / 50 / 3` for classes `0 / 1 / 2` |

Although five groups are configured in the mapping, only three classes appear in these stored datasets. The 99% results therefore do not support an all-record, five-class conclusion.

### CNN-output evidence

The stored CNN run reports test accuracy of 82.7608%, but its training history reaches approximately 100% training accuracy while validation accuracy remains around 13.87% with very high validation loss. Because Keras selects the validation tail before training-time shuffling when `validation_split` is used, class ordering may have produced a non-representative validation subset. This must be resolved before interpreting the CNN result ([#5](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/5)).

## Known limitations

1. **Final-record-only extraction:** the raw-window outputs do not include all records ([#1](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/1)).
2. **Patient leakage risk:** beat-level random splitting can place beats from one record in both train and test partitions ([#2](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/2)).
3. **Unverified class mapping:** configured groups and observed classes differ; paced and unknown symbols require an audit ([#3](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/3)).
4. **Metric-reporting defect:** `main.ipynb` calls `classification_report(y_pred, y_test)`, reversing the usual true/predicted argument order ([#4](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/4)).
5. **CNN validation anomaly:** the persisted training and validation behavior is inconsistent with a trustworthy validation design ([#5](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/5)).
6. **Incomplete provenance:** package versions, input integrity, hardware, and artifact lineage are not fully captured ([#6](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/6)).
7. **Accuracy-dominant reporting:** class imbalance requires per-class and macro-level metrics before research conclusions can be made.

The `ecg_arrhythmia` package provides tested helper functions for the corrected implementation paths. The archived notebooks remain historical evidence until they are rerun against an approved protocol.

The README previously stated that class weighting was applied. The archived Random Forest constructors do not set `class_weight`, so that claim has been removed.

## Running non-training tests

Install development dependencies and run:

```bash
pip install -r requirements-dev.txt
pytest
```

These tests validate core helper behavior without downloading datasets, training models, or requiring notebook execution.

## Reproducibility policy

No dataset is committed to this repository. A future reproducible run should record:

- source dataset identifier, version, license, and integrity check;
- repository commit and immutable experiment configuration;
- Python, library, hardware, and operating-system versions;
- random seeds and patient-wise partition membership;
- included and excluded records and beats;
- predictions, per-class metrics, confusion matrices, and uncertainty estimates.

Environment and provenance work is tracked in [#6](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/6). Non-training pipeline tests are tracked in [#7](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/7).

The minimum standard for the next reviewed rerun is defined in [`PROTOCOL.md`](PROTOCOL.md). Use [`REPORTING_CHECKLIST.md`](REPORTING_CHECKLIST.md) before opening any PR that claims new model performance.

## Research roadmap

The backlog follows a Kanban workflow: **Backlog → Ready → In Progress → Review → Done**, with a work-in-progress limit of two issues.

| Priority | Work |
|---|---|
| P0 | Correct multi-record extraction, patient-wise splitting, and class mapping ([#1](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/1), [#2](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/2), [#3](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/3)) |
| P1 | Correct evaluation, CNN validation, provenance, and non-training tests ([#4](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/4), [#5](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/5), [#6](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/6), [#7](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/7)) |
| P2 | Extract reusable modules and approve a paper-grade protocol before rerunning ([#8](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/8), [#9](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/9)) |

Any publication-quality rerun is deliberately deferred until the P0 issues and experimental protocol are reviewed.

## Research and clinical use

This repository is for research and education. It is not a medical device, has not been clinically validated, and must not be used to diagnose, monitor, or treat patients.

## Citation

The repository does not yet have a DOI or formal software citation. Until a reviewed release is archived, cite the repository URL and the exact Git commit used. A paper-grade protocol and reporting package are tracked in [#9](https://github.com/simplyshree/ECG-Signal-Processing-for-Arrhythmia-Detection/issues/9).

## License

Released under the [MIT License](LICENSE). Dataset licenses and terms remain those of their respective providers.
