"""Leakage-aware ECG research utilities for MIT-BIH and INCART experiments.

The module is designed for Google Colab. It keeps record provenance attached to
every beat, separates calibration from testing, and supports reproducible
inter-patient and cross-database evaluation.
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.signal import resample
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut


SEED = 42
CLASS_ORDER = ("N", "S", "V", "F")

# ANSI/AAMI-style heartbeat grouping used by common MIT-BIH evaluations.
AAMI_MAP = {
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",
    "V": "V",
    "E": "V",
    "F": "F",
    "/": "Q",
    "f": "Q",
    "Q": "Q",
}

# Standard De Chazal inter-patient partition. Paced records are excluded.
MITDB_DS1 = (
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
    "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230",
)
MITDB_DS2 = (
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
)
MITDB_PACED_RECORDS = ("102", "104", "107", "217")

# Fixed DS1 validation records with representation from all four primary
# classes. Record 208 remains in training because it contains most DS1 F beats.
MITDB_VALIDATION_RECORDS = ("118", "124", "201", "205", "223")


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = SEED
    half_window_samples_at_360hz: int = 200
    target_length: int = 400
    include_unknown_class: bool = False
    validation_fraction: float = 0.2
    minimum_abstention_coverage: float = 0.8
    bootstrap_iterations: int = 1000


@dataclass
class BeatDataset:
    X: np.ndarray
    metadata: pd.DataFrame
    database: str
    half_window_samples_at_360hz: int
    target_length: int

    @property
    def y(self) -> np.ndarray:
        return self.metadata["label"].to_numpy(dtype=str)

    @property
    def groups(self) -> np.ndarray:
        return self.metadata["patient_id"].to_numpy(dtype=str)

    def subset(self, indices: Sequence[int] | np.ndarray) -> "BeatDataset":
        idx = np.asarray(indices)
        return BeatDataset(
            X=self.X[idx],
            metadata=self.metadata.iloc[idx].reset_index(drop=True),
            database=self.database,
            half_window_samples_at_360hz=self.half_window_samples_at_360hz,
            target_length=self.target_length,
        )


@dataclass(frozen=True)
class TemperatureScaler:
    temperature: float
    epsilon: float = 1e-12

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        probabilities = np.asarray(probabilities, dtype=float)
        logits = np.log(np.clip(probabilities, self.epsilon, 1.0)) / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        return exp_logits / exp_logits.sum(axis=1, keepdims=True)


def set_global_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass
    except ImportError:
        pass


def map_aami_symbol(symbol: str, include_unknown: bool = False) -> str | None:
    label = AAMI_MAP.get(str(symbol))
    if label == "Q" and not include_unknown:
        return None
    return label


def _lead_index(signal_names: Sequence[str], preferred_leads: Sequence[str]) -> tuple[int, str]:
    normalized = [str(name).upper().replace(" ", "") for name in signal_names]
    for preferred in preferred_leads:
        target = preferred.upper().replace(" ", "")
        if target in normalized:
            index = normalized.index(target)
            return index, str(signal_names[index])
    raise ValueError(f"None of the preferred leads {preferred_leads} occur in {list(signal_names)}")


def centered_resampled_beat(
    signal: np.ndarray,
    r_peak: int,
    source_fs: float,
    half_window_samples_at_360hz: int,
    target_length: int,
) -> np.ndarray | None:
    """Extract a time-equivalent centered beat and resample to a fixed length."""
    half_window_seconds = half_window_samples_at_360hz / 360.0
    source_half_window = int(round(half_window_seconds * float(source_fs)))
    start = int(r_peak) - source_half_window
    stop = int(r_peak) + source_half_window
    if start < 0 or stop > len(signal) or stop <= start:
        return None
    beat = np.asarray(signal[start:stop], dtype=np.float32)
    if beat.size != target_length:
        beat = resample(beat, target_length).astype(np.float32)
    return beat


def robust_normalize_per_beat(X: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """Normalize each beat independently without learning from target-domain data."""
    X = np.asarray(X, dtype=np.float32)
    median = np.median(X, axis=1, keepdims=True)
    q75 = np.percentile(X, 75, axis=1, keepdims=True)
    q25 = np.percentile(X, 25, axis=1, keepdims=True)
    scale = np.maximum(q75 - q25, epsilon)
    return ((X - median) / scale).astype(np.float32)


def parse_incart_patient_id(comments: Iterable[str], record_id: str) -> str:
    text = " ".join(str(comment) for comment in comments)
    patterns = (
        r"patient\s*(?:number|no\.?|#)?\s*[:=]?\s*(\d+)",
        r"patient\s+(\d+)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return f"incart-{int(match.group(1)):02d}"
    return f"incart-record-{record_id}"


def load_physionet_database(
    database: str,
    records: Sequence[str],
    config: ExperimentConfig,
    preferred_leads: Sequence[str] = ("MLII", "II"),
) -> BeatDataset:
    """Stream annotated records with WFDB and retain per-beat provenance."""
    import wfdb

    features: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    excluded: dict[str, int] = {"boundary": 0, "unmapped": 0, "unknown": 0, "nonfinite": 0}

    for record_id in records:
        record = wfdb.rdrecord(record_id, pn_dir=database)
        annotation = wfdb.rdann(record_id, "atr", pn_dir=database)
        lead_index, lead_name = _lead_index(record.sig_name, preferred_leads)
        signal = np.asarray(record.p_signal[:, lead_index], dtype=np.float32)
        patient_id = (
            parse_incart_patient_id(record.comments, record_id)
            if database == "incartdb"
            else f"mitdb-{record_id}"
        )

        for r_peak, symbol in zip(annotation.sample, annotation.symbol):
            raw_label = AAMI_MAP.get(str(symbol))
            if raw_label is None:
                excluded["unmapped"] += 1
                continue
            if raw_label == "Q" and not config.include_unknown_class:
                excluded["unknown"] += 1
                continue
            beat = centered_resampled_beat(
                signal=signal,
                r_peak=int(r_peak),
                source_fs=float(record.fs),
                half_window_samples_at_360hz=config.half_window_samples_at_360hz,
                target_length=config.target_length,
            )
            if beat is None:
                excluded["boundary"] += 1
                continue
            if not np.isfinite(beat).all():
                excluded["nonfinite"] += 1
                continue
            features.append(beat)
            rows.append(
                {
                    "database": database,
                    "record_id": str(record_id),
                    "patient_id": patient_id,
                    "symbol": str(symbol),
                    "label": raw_label,
                    "r_peak": int(r_peak),
                    "source_fs": float(record.fs),
                    "lead": lead_name,
                }
            )

    if not features:
        raise ValueError(f"No eligible beats were extracted from {database}")
    metadata = pd.DataFrame(rows)
    metadata.attrs["excluded_counts"] = excluded
    return BeatDataset(
        X=np.stack(features).astype(np.float32),
        metadata=metadata,
        database=database,
        half_window_samples_at_360hz=config.half_window_samples_at_360hz,
        target_length=config.target_length,
    )


def select_records(dataset: BeatDataset, records: Sequence[str]) -> BeatDataset:
    wanted = {str(record) for record in records}
    mask = dataset.metadata["record_id"].astype(str).isin(wanted).to_numpy()
    return dataset.subset(np.flatnonzero(mask))


def grouped_train_validation_split(
    dataset: BeatDataset,
    validation_fraction: float = 0.2,
    seed: int = SEED,
) -> tuple[BeatDataset, BeatDataset]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=validation_fraction, random_state=seed)
    train_idx, validation_idx = next(splitter.split(dataset.X, dataset.y, groups=dataset.groups))
    train = dataset.subset(train_idx)
    validation = dataset.subset(validation_idx)
    assert_disjoint_groups(train.groups, validation.groups)
    return train, validation


def assert_disjoint_groups(*group_arrays: Sequence[str] | np.ndarray) -> None:
    sets = [set(np.asarray(groups, dtype=str)) for groups in group_arrays]
    for left in range(len(sets)):
        for right in range(left + 1, len(sets)):
            overlap = sets[left] & sets[right]
            if overlap:
                raise AssertionError(f"Group leakage detected: {sorted(overlap)}")


def align_probabilities(
    probabilities: np.ndarray,
    model_classes: Sequence[str],
    class_order: Sequence[str] = CLASS_ORDER,
) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=float)
    aligned = np.zeros((len(probabilities), len(class_order)), dtype=float)
    positions = {str(label): index for index, label in enumerate(class_order)}
    for source_index, label in enumerate(model_classes):
        if str(label) in positions:
            aligned[:, positions[str(label)]] = probabilities[:, source_index]
    row_sums = aligned.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("At least one probability row has no recognized class")
    return aligned / row_sums


def fit_temperature_scaler(
    validation_probabilities: np.ndarray,
    validation_labels: Sequence[str],
    class_order: Sequence[str] = CLASS_ORDER,
) -> TemperatureScaler:
    labels = np.asarray(validation_labels, dtype=str)

    def objective(temperature: float) -> float:
        calibrated = TemperatureScaler(float(temperature)).transform(validation_probabilities)
        return float(log_loss(labels, calibrated, labels=list(class_order)))

    result = minimize_scalar(objective, bounds=(0.05, 10.0), method="bounded")
    return TemperatureScaler(float(result.x))


def expected_calibration_error(
    y_true: Sequence[str],
    probabilities: np.ndarray,
    class_order: Sequence[str] = CLASS_ORDER,
    bins: int = 15,
) -> float:
    y_true = np.asarray(y_true, dtype=str)
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = np.asarray(class_order)[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    correct = (predicted == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (confidence > lower) & (confidence <= upper if index == bins - 1 else confidence <= upper)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def multiclass_brier_score(
    y_true: Sequence[str],
    probabilities: np.ndarray,
    class_order: Sequence[str] = CLASS_ORDER,
) -> float:
    positions = {label: index for index, label in enumerate(class_order)}
    one_hot = np.zeros_like(probabilities, dtype=float)
    for row, label in enumerate(np.asarray(y_true, dtype=str)):
        if label not in positions:
            raise ValueError(f"Unknown true label {label!r}")
        one_hot[row, positions[label]] = 1.0
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def select_abstention_threshold(
    validation_labels: Sequence[str],
    validation_probabilities: np.ndarray,
    class_order: Sequence[str] = CLASS_ORDER,
    minimum_coverage: float = 0.8,
) -> tuple[float, pd.DataFrame]:
    y_true = np.asarray(validation_labels, dtype=str)
    predicted = np.asarray(class_order)[validation_probabilities.argmax(axis=1)]
    confidence = validation_probabilities.max(axis=1)
    candidates: list[dict[str, float]] = []
    for threshold in np.linspace(0.25, 0.95, 71):
        accepted = confidence >= threshold
        coverage = float(accepted.mean())
        if not accepted.any():
            macro_f1 = 0.0
            risk = 1.0
        else:
            macro_f1 = float(
                f1_score(y_true[accepted], predicted[accepted], labels=list(class_order), average="macro", zero_division=0)
            )
            risk = float(1.0 - accuracy_score(y_true[accepted], predicted[accepted]))
        candidates.append(
            {"threshold": float(threshold), "coverage": coverage, "macro_f1": macro_f1, "selective_risk": risk}
        )
    table = pd.DataFrame(candidates)
    eligible = table[table["coverage"] >= minimum_coverage]
    if eligible.empty:
        chosen = table.sort_values(["coverage", "macro_f1"], ascending=False).iloc[0]
    else:
        chosen = eligible.sort_values(["macro_f1", "coverage"], ascending=False).iloc[0]
    return float(chosen["threshold"]), table


def evaluate_probabilities(
    y_true: Sequence[str],
    probabilities: np.ndarray,
    class_order: Sequence[str] = CLASS_ORDER,
    abstention_threshold: float | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    y_true = np.asarray(y_true, dtype=str)
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = np.asarray(class_order)[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    accepted = np.ones(len(y_true), dtype=bool)
    if abstention_threshold is not None:
        accepted = confidence >= abstention_threshold

    metrics: dict[str, Any] = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "macro_f1": float(f1_score(y_true, predicted, labels=list(class_order), average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, predicted, labels=list(class_order), average="weighted", zero_division=0)
        ),
        "negative_log_likelihood": float(log_loss(y_true, probabilities, labels=list(class_order))),
        "brier_score": multiclass_brier_score(y_true, probabilities, class_order),
        "ece": expected_calibration_error(y_true, probabilities, class_order),
        "coverage": float(accepted.mean()),
        "abstention_threshold": None if abstention_threshold is None else float(abstention_threshold),
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=list(class_order)).tolist(),
        "classification_report": classification_report(
            y_true,
            predicted,
            labels=list(class_order),
            output_dict=True,
            zero_division=0,
        ),
    }
    if accepted.any():
        metrics["selective_accuracy"] = float(accuracy_score(y_true[accepted], predicted[accepted]))
        metrics["selective_macro_f1"] = float(
            f1_score(
                y_true[accepted],
                predicted[accepted],
                labels=list(class_order),
                average="macro",
                zero_division=0,
            )
        )
    else:
        metrics["selective_accuracy"] = math.nan
        metrics["selective_macro_f1"] = math.nan

    predictions = pd.DataFrame(
        {
            "y_true": y_true,
            "y_pred": predicted,
            "confidence": confidence,
            "accepted": accepted,
        }
    )
    for index, label in enumerate(class_order):
        predictions[f"p_{label}"] = probabilities[:, index]
    return metrics, predictions


def fit_calibrated_estimator(
    estimator: BaseEstimator,
    train: BeatDataset,
    validation: BeatDataset,
    class_order: Sequence[str] = CLASS_ORDER,
) -> tuple[BaseEstimator, TemperatureScaler, np.ndarray]:
    model = clone(estimator)
    model.fit(train.X, train.y)
    validation_probabilities = align_probabilities(model.predict_proba(validation.X), model.classes_, class_order)
    scaler = fit_temperature_scaler(validation_probabilities, validation.y, class_order)
    return model, scaler, scaler.transform(validation_probabilities)


def predict_calibrated(
    model: BaseEstimator,
    scaler: TemperatureScaler,
    X: np.ndarray,
    class_order: Sequence[str] = CLASS_ORDER,
) -> np.ndarray:
    raw = align_probabilities(model.predict_proba(X), model.classes_, class_order)
    return scaler.transform(raw)


def group_bootstrap_confidence_interval(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    groups: Sequence[str],
    metric: Callable[[np.ndarray, np.ndarray], float],
    iterations: int = 1000,
    seed: int = SEED,
    alpha: float = 0.05,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=str)
    y_pred = np.asarray(y_pred, dtype=str)
    groups = np.asarray(groups, dtype=str)
    unique_groups = np.unique(groups)
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(iterations):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        sampled_indices = np.concatenate([np.flatnonzero(groups == group) for group in sampled_groups])
        values.append(float(metric(y_true[sampled_indices], y_pred[sampled_indices])))
    lower, upper = np.quantile(values, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {"estimate": float(metric(y_true, y_pred)), "lower": float(lower), "upper": float(upper)}


def leave_one_group_out_evaluation(
    estimator: BaseEstimator,
    dataset: BeatDataset,
    config: ExperimentConfig,
    class_order: Sequence[str] = CLASS_ORDER,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nested group-safe evaluation with calibration inside every outer fold."""
    logo = LeaveOneGroupOut()
    fold_metrics: list[dict[str, Any]] = []
    all_predictions: list[pd.DataFrame] = []
    for fold, (development_idx, test_idx) in enumerate(
        logo.split(dataset.X, dataset.y, groups=dataset.groups), start=1
    ):
        development = dataset.subset(development_idx)
        test = dataset.subset(test_idx)
        inner_train, inner_validation = grouped_train_validation_split(
            development,
            validation_fraction=config.validation_fraction,
            seed=config.seed + fold,
        )
        assert_disjoint_groups(inner_train.groups, inner_validation.groups, test.groups)
        model, scaler, validation_probabilities = fit_calibrated_estimator(
            estimator, inner_train, inner_validation, class_order
        )
        threshold, _ = select_abstention_threshold(
            inner_validation.y,
            validation_probabilities,
            class_order,
            config.minimum_abstention_coverage,
        )
        test_probabilities = predict_calibrated(model, scaler, test.X, class_order)
        metrics, predictions = evaluate_probabilities(test.y, test_probabilities, class_order, threshold)
        held_out = sorted(set(test.groups))
        fold_metrics.append(
            {
                "fold": fold,
                "held_out_group": held_out[0],
                "temperature": scaler.temperature,
                **{key: value for key, value in metrics.items() if isinstance(value, (int, float))},
            }
        )
        predictions.insert(0, "patient_id", test.groups)
        predictions.insert(0, "record_id", test.metadata["record_id"].to_numpy())
        predictions.insert(0, "fold", fold)
        all_predictions.append(predictions)
    return pd.DataFrame(fold_metrics), pd.concat(all_predictions, ignore_index=True)


def build_cnn(input_length: int, class_count: int, seed: int = SEED):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    inputs = tf.keras.Input(shape=(input_length, 1))
    x = tf.keras.layers.Conv1D(32, 7, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Conv1D(64, 5, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_json(data: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(data, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    save_json(asdict(config), path)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")
