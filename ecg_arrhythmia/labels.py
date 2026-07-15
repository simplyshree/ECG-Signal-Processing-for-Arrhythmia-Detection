"""AAMI-style label mapping and audit helpers for MIT-BIH symbols."""

from collections import Counter


LABEL_MAP = {
    "N": 0,
    "L": 0,
    "R": 0,
    "e": 0,
    "j": 0,
    "A": 1,
    "a": 1,
    "J": 1,
    "S": 1,
    "V": 2,
    "E": 2,
    "F": 3,
    "Q": 4,
    "/": 4,
    "f": 4,
}

CLASS_NAMES = {
    0: "normal",
    1: "supraventricular",
    2: "ventricular",
    3: "fusion",
    4: "unknown_or_paced",
}


def map_symbol(symbol, label_map=None):
    """Return the numeric class for an annotation symbol, or None if unmapped."""
    return (label_map or LABEL_MAP).get(str(symbol).strip())


def audit_symbols(symbols, label_map=None):
    """Summarize mapped class counts and unmapped annotation symbols."""
    label_map = label_map or LABEL_MAP
    mapped = Counter()
    unmapped = Counter()
    for symbol in symbols:
        symbol = str(symbol).strip()
        label = label_map.get(symbol)
        if label is None:
            unmapped[symbol] += 1
        else:
            mapped[label] += 1
    return {
        "mapped_counts": dict(sorted(mapped.items())),
        "unmapped_counts": dict(sorted(unmapped.items())),
    }

