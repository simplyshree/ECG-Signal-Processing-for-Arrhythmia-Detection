import numpy as np
import pytest

from ecg_research import (
    TemperatureScaler,
    assert_disjoint_groups,
    centered_resampled_beat,
    expected_calibration_error,
    map_aami_symbol,
    multiclass_brier_score,
    robust_normalize_per_beat,
    select_abstention_threshold,
)


def test_aami_mapping_and_unknown_policy():
    assert map_aami_symbol("N") == "N"
    assert map_aami_symbol("A") == "S"
    assert map_aami_symbol("V") == "V"
    assert map_aami_symbol("F") == "F"
    assert map_aami_symbol("/") is None
    assert map_aami_symbol("/", include_unknown=True) == "Q"
    assert map_aami_symbol("not-a-beat") is None


def test_centered_beat_rejects_boundaries_and_resamples():
    signal = np.arange(1000, dtype=np.float32)
    assert centered_resampled_beat(signal, 10, 360, 180, 360) is None
    beat = centered_resampled_beat(signal, 500, 360, 180, 200)
    assert beat is not None
    assert beat.shape == (200,)


def test_group_overlap_is_rejected():
    assert_disjoint_groups(["a", "b"], ["c"])
    with pytest.raises(AssertionError):
        assert_disjoint_groups(["a", "b"], ["b", "c"])


def test_robust_normalization_is_per_beat():
    X = np.asarray([[0, 1, 2, 3], [10, 12, 14, 16]], dtype=np.float32)
    normalized = robust_normalize_per_beat(X)
    assert normalized.shape == X.shape
    assert np.allclose(np.median(normalized, axis=1), 0.0)


def test_calibration_metrics_are_zero_for_perfect_predictions():
    y = np.asarray(["N", "S", "V", "F"])
    probabilities = np.eye(4)
    assert expected_calibration_error(y, probabilities) == pytest.approx(0.0)
    assert multiclass_brier_score(y, probabilities) == pytest.approx(0.0)


def test_temperature_scaler_preserves_probability_rows():
    probabilities = np.asarray([[0.7, 0.1, 0.1, 0.1], [0.2, 0.3, 0.4, 0.1]])
    calibrated = TemperatureScaler(2.0).transform(probabilities)
    assert calibrated.shape == probabilities.shape
    assert np.allclose(calibrated.sum(axis=1), 1.0)


def test_abstention_threshold_respects_minimum_coverage():
    y = np.asarray(["N", "N", "S", "V", "F"])
    probabilities = np.asarray(
        [
            [0.90, 0.04, 0.03, 0.03],
            [0.70, 0.10, 0.10, 0.10],
            [0.10, 0.70, 0.10, 0.10],
            [0.10, 0.10, 0.70, 0.10],
            [0.10, 0.10, 0.10, 0.70],
        ]
    )
    threshold, table = select_abstention_threshold(y, probabilities, minimum_coverage=0.8)
    selected = table.loc[np.isclose(table["threshold"], threshold)].iloc[0]
    assert selected["coverage"] >= 0.8
