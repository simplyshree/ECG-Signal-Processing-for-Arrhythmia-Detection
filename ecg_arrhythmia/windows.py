"""Beat-window extraction and patient-wise splitting helpers."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .labels import LABEL_MAP, map_symbol


@dataclass(frozen=True)
class WindowExtractionResult:
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    symbols: np.ndarray
    skipped: dict


def load_signal_csv(csv_path):
    """Load a MIT-BIH Kaggle mirror CSV with an MLII lead column."""
    frame = pd.read_csv(
        csv_path,
        header=None,
        names=["sample", "MLII", "V1"],
        engine="python",
        on_bad_lines="skip",
    )
    return frame["MLII"].to_numpy()


def load_annotations(annotation_path):
    """Load MIT-BIH annotation text into a normalized DataFrame."""
    return pd.read_csv(
        annotation_path,
        sep=r"\s+",
        skiprows=1,
        header=None,
        names=["time", "sample", "symbol", "sub", "chan", "num", "aux"],
        engine="python",
        on_bad_lines="skip",
    )


def extract_record_windows(signal, annotations, record_id, window, label_map=None):
    """Extract all valid centered beat windows for one record."""
    label_map = label_map or LABEL_MAP
    beats = []
    labels = []
    groups = []
    symbols = []
    skipped = {"unmapped_symbol": 0, "edge_window": 0}

    for _, row in annotations.iterrows():
        position = int(row["sample"])
        symbol = str(row["symbol"]).strip()
        label = map_symbol(symbol, label_map)

        if label is None:
            skipped["unmapped_symbol"] += 1
            continue

        start = position - window
        stop = position + window
        if start < 0 or stop > len(signal):
            skipped["edge_window"] += 1
            continue

        beats.append(signal[start:stop])
        labels.append(label)
        groups.append(str(record_id))
        symbols.append(symbol)

    return beats, labels, groups, symbols, skipped


def extract_dataset_windows(dataset_dir, window, label_map=None):
    """Extract windows across every record in a dataset directory.

    This fixes the archived notebook defect where annotation iteration happened
    after the record loop, causing only the final loaded record to contribute
    beats.
    """
    dataset_dir = Path(dataset_dir)
    all_beats = []
    all_labels = []
    all_groups = []
    all_symbols = []
    skipped = {"missing_annotation": 0, "unmapped_symbol": 0, "edge_window": 0}

    for csv_path in sorted(dataset_dir.glob("*.csv")):
        record_id = csv_path.stem
        annotation_path = dataset_dir / f"{record_id}annotations.txt"
        if not annotation_path.exists():
            skipped["missing_annotation"] += 1
            continue

        signal = load_signal_csv(csv_path)
        annotations = load_annotations(annotation_path)
        beats, labels, groups, symbols, record_skipped = extract_record_windows(
            signal=signal,
            annotations=annotations,
            record_id=record_id,
            window=window,
            label_map=label_map,
        )
        all_beats.extend(beats)
        all_labels.extend(labels)
        all_groups.extend(groups)
        all_symbols.extend(symbols)
        skipped["unmapped_symbol"] += record_skipped["unmapped_symbol"]
        skipped["edge_window"] += record_skipped["edge_window"]

    return WindowExtractionResult(
        X=np.asarray(all_beats),
        y=np.asarray(all_labels),
        groups=np.asarray(all_groups),
        symbols=np.asarray(all_symbols),
        skipped=skipped,
    )


def patient_wise_train_test_split(X, y, groups, test_size=0.3, random_state=42):
    """Split beats by record/patient group to prevent train-test leakage."""
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx], groups[train_idx], groups[test_idx]

