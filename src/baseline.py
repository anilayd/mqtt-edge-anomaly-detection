"""Robust statistical baseline: per-feature deviation from the training median.

score(x) = max_j |x_j - median_j| / scale_j   (higher = more anomalous)
scale_j  = 1.4826 * MAD_j   (consistent with std for Gaussian data)
If MAD_j == 0 the IQR/1.349 is used, then the std; a feature whose scale is still
zero is constant in training and is excluded (recorded in `excluded`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MAD_TO_STD = 1.4826


@dataclass
class RobustBaseline:
    features: list[str]
    median_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    scale_source_: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)

    def fit(self, X: np.ndarray) -> "RobustBaseline":
        med = np.median(X, axis=0)
        mad = np.median(np.abs(X - med), axis=0) * MAD_TO_STD
        q75, q25 = np.percentile(X, [75, 25], axis=0)
        iqr = (q75 - q25) / 1.349
        std = X.std(axis=0)
        scale, source = np.empty_like(med), []
        for j in range(X.shape[1]):
            for name, value in (("mad", mad[j]), ("iqr", iqr[j]), ("std", std[j])):
                if value > 0:
                    scale[j] = value
                    source.append(name)
                    break
            else:
                scale[j] = np.nan
                source.append("constant")
        self.median_, self.scale_, self.scale_source_ = med, scale, source
        self.excluded = [f for f, s in zip(self.features, source) if s == "constant"]
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        keep = ~np.isnan(self.scale_)
        if not keep.any():
            raise ValueError("All features constant in training; baseline undefined")
        z = np.abs(X[:, keep] - self.median_[keep]) / self.scale_[keep]
        return z.max(axis=1)
