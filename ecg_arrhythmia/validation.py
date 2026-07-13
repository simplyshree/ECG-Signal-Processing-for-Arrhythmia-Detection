"""Validation split helpers for ordered ECG tables."""

import numpy as np
from sklearn.model_selection import train_test_split


def stratified_validation_split(X, y, validation_size=0.2, random_state=42):
    """Create a representative validation split instead of taking the ordered tail."""
    return train_test_split(
        X,
        y,
        test_size=validation_size,
        random_state=random_state,
        stratify=np.asarray(y),
    )

