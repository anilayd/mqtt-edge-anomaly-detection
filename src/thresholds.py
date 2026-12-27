"""Alarm threshold calibration by false-alarm budget on event-free calibration data."""
from __future__ import annotations

import numpy as np


def calibrate_threshold(calib_scores: np.ndarray, budget: float) -> float:
    """Threshold = (1 - budget) quantile ('higher' method) of calibration scores.

    Alarm rule is strict: alarm iff score > threshold. With ties at the quantile the
    realised calibration alarm rate is therefore <= budget; it is reported separately.
    """
    if not 0 < budget < 1:
        raise ValueError("budget must be in (0, 1)")
    return float(np.quantile(calib_scores, 1 - budget, method="higher"))


def alarms(scores: np.ndarray, threshold: float) -> np.ndarray:
    return scores > threshold
