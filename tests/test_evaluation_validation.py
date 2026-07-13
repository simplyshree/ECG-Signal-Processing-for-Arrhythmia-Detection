import numpy as np

from ecg_arrhythmia.evaluation import classification_summary
from ecg_arrhythmia.validation import stratified_validation_split


def test_classification_summary_uses_true_pred_order():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])

    summary = classification_summary(y_true, y_pred, labels=[0, 1])

    assert summary["accuracy"] == 0.75
    assert summary["confusion_matrix"].tolist() == [[1, 1], [0, 2]]


def test_stratified_validation_split_preserves_classes():
    X = np.arange(100).reshape(50, 2)
    y = np.array([0] * 25 + [1] * 25)

    _, X_val, _, y_val = stratified_validation_split(
        X,
        y,
        validation_size=0.2,
        random_state=42,
    )

    assert len(X_val) == 10
    assert set(y_val) == {0, 1}
    assert (y_val == 0).sum() == 5
    assert (y_val == 1).sum() == 5

