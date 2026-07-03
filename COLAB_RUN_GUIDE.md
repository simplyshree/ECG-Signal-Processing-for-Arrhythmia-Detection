# Colab Run Guide

## Quick validation run

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `ECG_InterPatient_Uncertainty_Colab.ipynb`.
3. Keep the default configuration:
   - `FAST_MODE = True`
   - `RUN_CNN = False`
   - `RUN_LOPO = False`
   - `RUN_EXTERNAL_INCART = False`
4. Select **Runtime > Run all**.

This validates installation, extraction, provenance, patient/record separation, calibration, abstention, metrics, plots, and artifact export on a small record subset. Never report fast-mode numbers in a paper.

## Full internal paper run

Use a fresh runtime and set:

```python
FAST_MODE = False
RUN_CNN = True
RUN_LOPO = False
RUN_EXTERNAL_INCART = False
```

Select a T4 GPU when running the CNN. Download `ecg_research_artifacts.zip` when execution finishes.

## Leave-one-record-out run

Run separately because it repeatedly fits models:

```python
FAST_MODE = False
RUN_CNN = False
RUN_LOPO = True
RUN_EXTERNAL_INCART = False
```

This stage uses the Logistic Regression baseline with nested group-safe calibration.

## External-validation run

Use a fresh runtime and set:

```python
FAST_MODE = False
RUN_CNN = False
RUN_LOPO = False
RUN_EXTERNAL_INCART = True
```

INCART is large and can take substantial download and processing time. The notebook does not fit, calibrate, or choose thresholds using INCART.

## Window ablation

Perform two otherwise identical full internal runs:

```python
HALF_WINDOW = 180
TARGET_LENGTH = 360
```

and:

```python
HALF_WINDOW = 200
TARGET_LENGTH = 400
```

Keep the exported ZIPs separate and record their source hashes.

## Before writing results

- Confirm `partition_audit.csv` has disjoint record groups.
- Review `mitdb_beat_audit.csv` and all exclusion counts.
- Use macro F1, balanced accuracy, per-class metrics, and bootstrap intervals.
- Report coverage with every selective/abstention result.
- Do not tune models after viewing MIT-BIH test or INCART results.
- Obtain human review of AAMI mapping, statistics, and clinical wording.
