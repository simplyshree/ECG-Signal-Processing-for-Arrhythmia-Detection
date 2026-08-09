"""Generate the Colab notebook from concise source cells."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "ECG_InterPatient_Uncertainty_Colab.ipynb"
MODULE_SOURCE = (ROOT / "src" / "ecg_research.py").read_text(encoding="utf-8")


def markdown(source: str, cell_id: str) -> dict:
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str, cell_id: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


cells = [
    markdown(
        """# Strict Inter-Patient ECG Classification with Calibrated Abstention

Upload this notebook to [Google Colab](https://colab.research.google.com/) and select **Runtime → Run all**. The reusable research module is embedded, so no Git clone is required.

This notebook implements a leakage-audited research pipeline:

- MIT-BIH De Chazal inter-patient development/test partition;
- explicit record-grouped validation;
- AAMI-style N/S/V/F grouping with paced records excluded;
- Logistic Regression, Random Forest, and optional compact 1D CNN;
- validation-only temperature calibration and abstention selection;
- optional nested leave-one-record-out evaluation;
- optional zero-shot MIT-BIH to INCART external validation;
- downloadable predictions, metrics, configuration, and plots.

**Important:** `FAST_MODE=True` is a pipeline smoke test and must never be reported as a paper result. A paper run requires `FAST_MODE=False` and review of the exported audit tables. This notebook is research software, not a medical device.
""",
        "title",
    ),
    markdown(
        """## 1. Runtime configuration

For an inexpensive first run, keep the defaults. For the planned paper run, set `FAST_MODE=False`, enable the desired optional stages, select a GPU runtime if using the CNN, and preserve the downloaded artifact ZIP.
""",
        "runtime-notes",
    ),
    code(
        """FAST_MODE = True
RUN_CNN = False
RUN_LOPO = False
RUN_EXTERNAL_INCART = False

SEED = 42
HALF_WINDOW = 200          # Compare with 180 in a separate, otherwise identical run.
TARGET_LENGTH = HALF_WINDOW * 2
MINIMUM_COVERAGE = 0.80
BOOTSTRAP_ITERATIONS = 100 if FAST_MODE else 1000

WORKDIR = "/content/ecg-arrhythmia-research"
""",
        "configuration",
    ),
    markdown("## 2. Install and import", "install-title"),
    code(
        """import os
import shutil
import subprocess
from pathlib import Path

Path(WORKDIR).mkdir(parents=True, exist_ok=True)
os.chdir(WORKDIR)
subprocess.run([
    "python", "-m", "pip", "install", "-q",
    "wfdb>=4.1,<5", "numpy>=1.26,<3", "pandas>=2.0,<3", "scipy>=1.11,<2",
    "scikit-learn>=1.4,<2", "matplotlib>=3.8,<4", "seaborn>=0.13,<1",
], check=True)
print("Working directory:", Path.cwd())
""",
        "install",
    ),
    code(
        "MODULE_SOURCE = " + repr(MODULE_SOURCE) + "\n"
        "Path('ecg_research.py').write_text(MODULE_SOURCE, encoding='utf-8')\n"
        "print('Embedded research module written:', Path('ecg_research.py').resolve())\n",
        "embedded-module",
    ),
    code(
        """import hashlib
import json
import sys
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(Path.cwd()))

from ecg_research import (
    CLASS_ORDER,
    MITDB_DS1,
    MITDB_DS2,
    MITDB_VALIDATION_RECORDS,
    BeatDataset,
    ExperimentConfig,
    align_probabilities,
    assert_disjoint_groups,
    build_cnn,
    evaluate_probabilities,
    fit_calibrated_estimator,
    fit_temperature_scaler,
    group_bootstrap_confidence_interval,
    grouped_train_validation_split,
    leave_one_group_out_evaluation,
    load_physionet_database,
    map_aami_symbol,
    centered_resampled_beat,
    expected_calibration_error,
    predict_calibrated,
    robust_normalize_per_beat,
    save_config,
    save_json,
    select_abstention_threshold,
    set_global_seed,
)

set_global_seed(SEED)
ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)

config = ExperimentConfig(
    seed=SEED,
    half_window_samples_at_360hz=HALF_WINDOW,
    target_length=TARGET_LENGTH,
    include_unknown_class=False,
    validation_fraction=0.20,
    minimum_abstention_coverage=MINIMUM_COVERAGE,
    bootstrap_iterations=BOOTSTRAP_ITERATIONS,
)
save_config(config, ARTIFACT_DIR / "experiment_config.json")
config
""",
        "imports",
    ),
    markdown("## 2A. Non-training implementation self-checks", "self-check-title"),
    code(
        """assert map_aami_symbol("A") == "S"
assert map_aami_symbol("/") is None
assert centered_resampled_beat(np.arange(1000), 500, 360, 180, 200).shape == (200,)
assert_disjoint_groups(["record-a"], ["record-b"])
assert expected_calibration_error(np.asarray(CLASS_ORDER), np.eye(4)) == 0.0
print("Non-training self-checks passed.")
""",
        "self-checks",
    ),
    markdown(
        """## 3. Load MIT-BIH with record provenance

The primary protocol excludes paced records and uses the fixed DS1/DS2 inter-patient partition. In fast mode, only a small record subset is streamed to verify the complete pipeline.
""",
        "mitdb-title",
    ),
    code(
        """development_records = list(MITDB_DS1[:4] if FAST_MODE else MITDB_DS1)
test_records = list(MITDB_DS2[:4] if FAST_MODE else MITDB_DS2)
requested_records = development_records + test_records

mitdb = load_physionet_database(
    database="mitdb",
    records=requested_records,
    config=config,
    preferred_leads=("MLII", "II"),
)
mitdb.X = robust_normalize_per_beat(mitdb.X)

audit = (
    mitdb.metadata.groupby(["record_id", "patient_id", "label"], observed=False)
    .size()
    .rename("beats")
    .reset_index()
)
display(audit)
audit.to_csv(ARTIFACT_DIR / "mitdb_beat_audit.csv", index=False)
print("Feature matrix:", mitdb.X.shape)
print("Excluded:", mitdb.metadata.attrs.get("excluded_counts", {}))
""",
        "load-mitdb",
    ),
    markdown("## 4. Create disjoint development, validation, and test sets", "split-title"),
    code(
        """development_mask = mitdb.metadata["record_id"].isin(development_records).to_numpy()
test_mask = mitdb.metadata["record_id"].isin(test_records).to_numpy()
development = mitdb.subset(np.flatnonzero(development_mask))
test = mitdb.subset(np.flatnonzero(test_mask))
if FAST_MODE:
    train, validation = grouped_train_validation_split(development, config.validation_fraction, SEED)
else:
    validation_records = list(MITDB_VALIDATION_RECORDS)
    validation_mask = development.metadata["record_id"].isin(validation_records).to_numpy()
    validation = development.subset(np.flatnonzero(validation_mask))
    train = development.subset(np.flatnonzero(~validation_mask))
assert_disjoint_groups(train.groups, validation.groups, test.groups)

partition_rows = []
for partition_name, partition in [("train", train), ("validation", validation), ("test", test)]:
    counts = partition.metadata["label"].value_counts().reindex(CLASS_ORDER, fill_value=0)
    partition_rows.append({
        "partition": partition_name,
        "records": partition.metadata["record_id"].nunique(),
        "patients_or_groups": partition.metadata["patient_id"].nunique(),
        "beats": len(partition.y),
        **{f"class_{label}": int(counts[label]) for label in CLASS_ORDER},
    })
partition_audit = pd.DataFrame(partition_rows)
display(partition_audit)
partition_audit.to_csv(ARTIFACT_DIR / "partition_audit.csv", index=False)
save_json(
    {
        "train": sorted(train.metadata["record_id"].unique().tolist()),
        "validation": sorted(validation.metadata["record_id"].unique().tolist()),
        "test": sorted(test.metadata["record_id"].unique().tolist()),
    },
    ARTIFACT_DIR / "partition_records.json",
)
""",
        "split",
    ),
    markdown(
        """## 5. Fit calibrated classical baselines

Models are fitted on `train`; temperature and abstention threshold are fitted on `validation`; `test` is used once for reporting. The same partitions are used for every model.
""",
        "baseline-title",
    ),
    code(
        """estimators = {
    "logistic_regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED),
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=80 if FAST_MODE else 300,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        random_state=SEED,
        n_jobs=-1,
    ),
}

internal_metrics = {}
prediction_tables = {}
fitted_models = {}

for name, estimator in estimators.items():
    model, temperature, validation_probabilities = fit_calibrated_estimator(
        estimator, train, validation, CLASS_ORDER
    )
    threshold, validation_curve = select_abstention_threshold(
        validation.y,
        validation_probabilities,
        CLASS_ORDER,
        MINIMUM_COVERAGE,
    )
    test_probabilities = predict_calibrated(model, temperature, test.X, CLASS_ORDER)
    metrics, predictions = evaluate_probabilities(test.y, test_probabilities, CLASS_ORDER, threshold)
    raw_test_probabilities = align_probabilities(model.predict_proba(test.X), model.classes_, CLASS_ORDER)
    raw_metrics, _ = evaluate_probabilities(test.y, raw_test_probabilities, CLASS_ORDER)
    metrics["uncalibrated_ece"] = raw_metrics["ece"]
    metrics["uncalibrated_brier_score"] = raw_metrics["brier_score"]
    metrics["uncalibrated_negative_log_likelihood"] = raw_metrics["negative_log_likelihood"]
    metrics["temperature_at_upper_bound"] = bool(temperature.temperature >= 9.99)
    predictions.insert(0, "patient_id", test.groups)
    predictions.insert(0, "record_id", test.metadata["record_id"].to_numpy())
    metrics["temperature"] = temperature.temperature
    internal_metrics[name] = metrics
    prediction_tables[name] = predictions
    fitted_models[name] = (model, temperature, threshold)
    predictions.to_csv(ARTIFACT_DIR / f"{name}_mitdb_predictions.csv", index=False)
    validation_curve.to_csv(ARTIFACT_DIR / f"{name}_validation_risk_coverage.csv", index=False)

summary_columns = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "uncalibrated_ece", "ece", "uncalibrated_brier_score", "brier_score", "coverage", "selective_accuracy", "selective_macro_f1"]
internal_summary = pd.DataFrame(internal_metrics).T[summary_columns]
display(internal_summary)
internal_summary.to_csv(ARTIFACT_DIR / "internal_summary.csv")
save_json(internal_metrics, ARTIFACT_DIR / "internal_metrics.json")
""",
        "classical-models",
    ),
    markdown("## 6. Patient/record-bootstrap uncertainty and diagnostic plots", "statistics-title"),
    code(
        """bootstrap_rows = []
for name, predictions in prediction_tables.items():
    for metric_name, metric_fn in {
        "accuracy": accuracy_score,
        "balanced_accuracy": balanced_accuracy_score,
        "macro_f1": lambda y, p: f1_score(y, p, labels=list(CLASS_ORDER), average="macro", zero_division=0),
    }.items():
        interval = group_bootstrap_confidence_interval(
            predictions["y_true"],
            predictions["y_pred"],
            predictions["patient_id"],
            metric_fn,
            iterations=BOOTSTRAP_ITERATIONS,
            seed=SEED,
        )
        bootstrap_rows.append({"model": name, "metric": metric_name, **interval})
bootstrap_table = pd.DataFrame(bootstrap_rows)
display(bootstrap_table)
bootstrap_table.to_csv(ARTIFACT_DIR / "patient_bootstrap_intervals.csv", index=False)

for name, metrics in internal_metrics.items():
    matrix = np.asarray(metrics["confusion_matrix"])
    plt.figure(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"MIT-BIH inter-patient confusion matrix: {name}")
    plt.tight_layout()
    plt.savefig(ARTIFACT_DIR / f"{name}_mitdb_confusion_matrix.png", dpi=180)
    plt.show()

    predictions = prediction_tables[name].copy()
    predictions["correct"] = predictions["y_true"] == predictions["y_pred"]
    predictions["confidence_bin"] = pd.cut(
        predictions["confidence"], bins=np.linspace(0, 1, 11), include_lowest=True
    )
    reliability = (
        predictions.groupby("confidence_bin", observed=False)
        .agg(mean_confidence=("confidence", "mean"), empirical_accuracy=("correct", "mean"), n=("correct", "size"))
        .dropna()
        .reset_index()
    )
    reliability.to_csv(ARTIFACT_DIR / f"{name}_reliability.csv", index=False)
    plt.figure(figsize=(5, 4))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Ideal")
    plt.plot(reliability["mean_confidence"], reliability["empirical_accuracy"], marker="o", label=name)
    plt.xlabel("Mean calibrated confidence")
    plt.ylabel("Empirical accuracy")
    plt.title(f"Reliability diagram: {name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ARTIFACT_DIR / f"{name}_reliability.png", dpi=180)
    plt.show()

    risk_coverage = pd.read_csv(ARTIFACT_DIR / f"{name}_validation_risk_coverage.csv")
    plt.figure(figsize=(5, 4))
    plt.plot(risk_coverage["coverage"], risk_coverage["selective_risk"])
    plt.xlabel("Coverage")
    plt.ylabel("Selective risk")
    plt.title(f"Validation risk-coverage: {name}")
    plt.tight_layout()
    plt.savefig(ARTIFACT_DIR / f"{name}_risk_coverage.png", dpi=180)
    plt.show()
""",
        "bootstrap-plots",
    ),
    markdown(
        """## 7. Optional corrected CNN

The CNN uses explicit record-disjoint validation data, class weights derived only from training labels, early stopping, and validation-only temperature/threshold selection.
""",
        "cnn-title",
    ),
    code(
        """if RUN_CNN:
    import tensorflow as tf

    label_to_index = {label: index for index, label in enumerate(CLASS_ORDER)}
    y_train_idx = np.asarray([label_to_index[label] for label in train.y])
    y_validation_idx = np.asarray([label_to_index[label] for label in validation.y])
    raw_class_weights = compute_class_weight(class_weight="balanced", classes=np.arange(len(CLASS_ORDER)), y=y_train_idx)
    class_weights = np.sqrt(raw_class_weights)
    class_weight_dict = {index: float(value) for index, value in enumerate(class_weights)}
    save_json(
        {
            "raw_balanced_weights": {str(i): float(v) for i, v in enumerate(raw_class_weights)},
            "applied_sqrt_weights": {str(i): float(v) for i, v in enumerate(class_weights)},
        },
        ARTIFACT_DIR / "cnn_class_weights.json",
    )

    cnn = build_cnn(TARGET_LENGTH, len(CLASS_ORDER), SEED)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5),
    ]
    history = cnn.fit(
        train.X[..., None],
        y_train_idx,
        validation_data=(validation.X[..., None], y_validation_idx),
        epochs=5 if FAST_MODE else 30,
        batch_size=128,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=2,
    )
    raw_validation = cnn.predict(validation.X[..., None], verbose=0)
    cnn_temperature = fit_temperature_scaler(raw_validation, validation.y, CLASS_ORDER)
    calibrated_validation = cnn_temperature.transform(raw_validation)
    cnn_threshold, cnn_curve = select_abstention_threshold(
        validation.y, calibrated_validation, CLASS_ORDER, MINIMUM_COVERAGE
    )
    cnn_test_probabilities = cnn_temperature.transform(cnn.predict(test.X[..., None], verbose=0))
    cnn_metrics, cnn_predictions = evaluate_probabilities(
        test.y, cnn_test_probabilities, CLASS_ORDER, cnn_threshold
    )
    raw_cnn_test_probabilities = cnn.predict(test.X[..., None], verbose=0)
    raw_cnn_metrics, _ = evaluate_probabilities(test.y, raw_cnn_test_probabilities, CLASS_ORDER)
    cnn_metrics["uncalibrated_ece"] = raw_cnn_metrics["ece"]
    cnn_metrics["uncalibrated_brier_score"] = raw_cnn_metrics["brier_score"]
    cnn_metrics["uncalibrated_negative_log_likelihood"] = raw_cnn_metrics["negative_log_likelihood"]
    cnn_metrics["temperature_at_upper_bound"] = bool(cnn_temperature.temperature >= 9.99)
    cnn_predictions.insert(0, "patient_id", test.groups)
    cnn_predictions.insert(0, "record_id", test.metadata["record_id"].to_numpy())
    cnn_metrics["temperature"] = cnn_temperature.temperature
    save_json(cnn_metrics, ARTIFACT_DIR / "cnn_internal_metrics.json")
    cnn_predictions.to_csv(ARTIFACT_DIR / "cnn_mitdb_predictions.csv", index=False)
    pd.DataFrame(history.history).to_csv(ARTIFACT_DIR / "cnn_training_history.csv", index=False)
    cnn_curve.to_csv(ARTIFACT_DIR / "cnn_validation_risk_coverage.csv", index=False)
    display(pd.DataFrame([cnn_metrics])[summary_columns])
else:
    print("CNN skipped. Set RUN_CNN=True to enable it.")
""",
        "cnn",
    ),
    markdown(
        """## 8. Optional nested leave-one-record-out evaluation

This stage is computationally heavier. Each outer held-out record remains untouched while the remaining records are split again into inner training and calibration groups.
""",
        "logo-title",
    ),
    code(
        """if RUN_LOPO:
    logo_estimator = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED),
    )
    logo_metrics, logo_predictions = leave_one_group_out_evaluation(
        logo_estimator, mitdb, config, CLASS_ORDER
    )
    display(logo_metrics.describe(include="all"))
    logo_metrics.to_csv(ARTIFACT_DIR / "logo_fold_metrics.csv", index=False)
    logo_predictions.to_csv(ARTIFACT_DIR / "logo_predictions.csv", index=False)
else:
    print("Leave-one-record-out evaluation skipped. Set RUN_LOPO=True to enable it.")
""",
        "logo",
    ),
    markdown(
        """## 9. Optional external MIT-BIH to INCART validation

INCART is never used for model fitting, calibration, threshold selection, or model choice. Lead-II beats are extracted using the same time window and resampled to the same feature length. All INCART records that can be parsed are retained, with source patient identifiers read from record comments where available.
""",
        "external-title",
    ),
    code(
        """if RUN_EXTERNAL_INCART:
    import wfdb

    incart_records = wfdb.get_record_list("incartdb")
    if FAST_MODE:
        incart_records = incart_records[:4]
    incart = load_physionet_database(
        database="incartdb",
        records=incart_records,
        config=config,
        preferred_leads=("II", "MLII"),
    )
    incart.X = robust_normalize_per_beat(incart.X)
    external_audit = (
        incart.metadata.groupby(["record_id", "patient_id", "label"], observed=False)
        .size()
        .rename("beats")
        .reset_index()
    )
    external_audit.to_csv(ARTIFACT_DIR / "incart_beat_audit.csv", index=False)
    display(external_audit)

    external_metrics = {}
    for name, (model, temperature, threshold) in fitted_models.items():
        probabilities = predict_calibrated(model, temperature, incart.X, CLASS_ORDER)
        metrics, predictions = evaluate_probabilities(incart.y, probabilities, CLASS_ORDER, threshold)
        predictions.insert(0, "patient_id", incart.groups)
        predictions.insert(0, "record_id", incart.metadata["record_id"].to_numpy())
        external_metrics[name] = metrics
        predictions.to_csv(ARTIFACT_DIR / f"{name}_incart_predictions.csv", index=False)
    display(pd.DataFrame(external_metrics).T[summary_columns])
    save_json(external_metrics, ARTIFACT_DIR / "external_incart_metrics.json")
else:
    print("INCART external validation skipped. Set RUN_EXTERNAL_INCART=True to enable it.")
""",
        "external",
    ),
    markdown(
        """## 10. Export the complete research artifact

Do not use results from fast mode in a manuscript. For a paper run, archive this ZIP with the exact repository commit and record the Colab runtime type.
""",
        "export-title",
    ),
    code(
        """run_manifest = {
    "fast_mode": FAST_MODE,
    "run_cnn": RUN_CNN,
    "run_logo": RUN_LOPO,
    "run_external_incart": RUN_EXTERNAL_INCART,
    "source_sha256": hashlib.sha256(MODULE_SOURCE.encode("utf-8")).hexdigest(),
    "class_order": list(CLASS_ORDER),
    "development_records": development_records,
    "test_records": test_records,
}
save_json(run_manifest, ARTIFACT_DIR / "run_manifest.json")
with (ARTIFACT_DIR / "pip_freeze.txt").open("w", encoding="utf-8") as package_file:
    subprocess.run(["python", "-m", "pip", "freeze"], check=True, stdout=package_file)

archive_path = shutil.make_archive("ecg_research_artifacts", "zip", ARTIFACT_DIR)
print("Artifact archive:", archive_path)
print("FAST MODE - NOT FOR PAPER" if FAST_MODE else "FULL RUN - REVIEW AUDITS BEFORE REPORTING")

try:
    from google.colab import files
    files.download(archive_path)
except ImportError:
    print("Outside Colab; download the ZIP manually.")
""",
        "export",
    ),
    markdown(
        """## Research reporting checklist

- Report the full partition and exclusion audit.
- Lead with macro F1 and balanced accuracy, not archived beat-wise accuracy.
- Include patient/record-bootstrap intervals.
- State that calibration and abstention were selected on validation data only.
- Report external degradation without tuning on INCART.
- Keep fast-mode outputs out of the paper.
- Obtain human review of AAMI mapping, statistical claims, and clinical wording.
""",
        "paper-checklist",
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"name": OUTPUT.name, "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.x"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUTPUT.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
print(OUTPUT)
