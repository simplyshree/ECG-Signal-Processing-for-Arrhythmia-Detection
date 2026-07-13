"""Experiment provenance helpers."""

import json
import platform
import subprocess
from datetime import datetime, timezone


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def capture_environment(extra=None):
    """Capture lightweight reproducibility metadata."""
    data = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": get_git_commit(),
    }
    if extra:
        data.update(extra)
    return data


def write_provenance(path, extra=None):
    data = capture_environment(extra=extra)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return data

