"""Evaluation helpers with explicit y_true/y_pred ordering."""

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def classification_summary(y_true, y_pred, labels=None, target_names=None):
    """Return common classification metrics using the correct argument order."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=target_names,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
    }

