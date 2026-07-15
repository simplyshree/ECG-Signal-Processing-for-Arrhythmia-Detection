import pandas as pd
import numpy as np

from ecg_arrhythmia.windows import (
    extract_record_windows,
    patient_wise_train_test_split,
)


def test_extract_record_windows_keeps_record_group_and_skips_edges():
    signal = np.arange(20)
    annotations = pd.DataFrame(
        {
            "sample": [2, 5, 10, 19],
            "symbol": ["N", "V", "x", "A"],
        }
    )

    beats, labels, groups, symbols, skipped = extract_record_windows(
        signal=signal,
        annotations=annotations,
        record_id="101",
        window=3,
    )

    assert np.asarray(beats).tolist() == [[2, 3, 4, 5, 6, 7]]
    assert labels == [2]
    assert groups == ["101"]
    assert symbols == ["V"]
    assert skipped == {"unmapped_symbol": 1, "edge_window": 2}


def test_patient_wise_split_has_no_group_overlap():
    X = np.arange(24).reshape(12, 2)
    y = np.array([0, 1] * 6)
    groups = np.array(["101"] * 3 + ["102"] * 3 + ["103"] * 3 + ["104"] * 3)

    _, _, _, _, train_groups, test_groups = patient_wise_train_test_split(
        X,
        y,
        groups,
        test_size=0.5,
        random_state=7,
    )

    assert set(train_groups).isdisjoint(set(test_groups))

