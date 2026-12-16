"""Split Conformal Prediction for finite-sample calibrated uncertainty & applicability domain gating.

Implements:
1. `SplitConformalRegressor`: Standard or Locally-Weighted (ensemble-std normalized) Split Conformal
   Prediction for quantitative pIC50 / pAC50 endpoints, with automatic `in_applicability_domain` gating
   (only axes with interval width <= max_width_log10 enter Stage 3/4 Robust POD calculation!).
2. `MondrianConformalClassifier`: Class-conditional Split Conformal Prediction for binary endpoints,
   explicitly flagging uncertain OOD predictions (prediction set == {0, 1} or {}).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np


def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample conformal quantile at level ceil((n + 1) * (1 - alpha)) / n."""
    scores = np.asarray(scores, dtype=np.float64)
    scores = scores[np.isfinite(scores)]
    n = len(scores)
    if n == 0:
        raise ValueError("Cannot calibrate conformal predictor on empty calibration set.")
    sorted_scores = np.sort(scores)
    k = min(max(int(math.ceil((n + 1) * (1.0 - alpha))), 1), n)
    return float(sorted_scores[k - 1])


@dataclass
class ConformalRegressionOutput:
    pred: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    interval_width: np.ndarray
    in_applicability_domain: np.ndarray


class SplitConformalRegressor:
    """Split Conformal Prediction for pIC50 / pAC50 with optional ensemble-std local weighting."""

    def __init__(
        self,
        alpha: float = 0.10,
        max_ad_width_log10: float = 2.0,
        eps: float = 0.05,
    ) -> None:
        self.alpha = float(alpha)
        self.max_ad_width_log10 = float(max_ad_width_log10)
        self.eps = float(eps)
        self.q_hat: Optional[float] = None
        self.n_calib: int = 0
        self.weighted: bool = False

    def calibrate(
        self,
        y_calib: np.ndarray,
        y_pred_calib: np.ndarray,
        sigma_calib: Optional[np.ndarray] = None,
    ) -> float:
        y_calib = np.asarray(y_calib, dtype=np.float64)
        y_pred_calib = np.asarray(y_pred_calib, dtype=np.float64)
        mask = np.isfinite(y_calib) & np.isfinite(y_pred_calib)
        residuals = np.abs(y_calib[mask] - y_pred_calib[mask])

        if sigma_calib is not None:
            sig = np.asarray(sigma_calib, dtype=np.float64)[mask]
            scores = residuals / (np.maximum(sig, 0.0) + self.eps)
            self.weighted = True
        else:
            scores = residuals
            self.weighted = False

        self.n_calib = int(len(scores))
        self.q_hat = _finite_sample_quantile(scores, self.alpha)
        return self.q_hat

    def predict(
        self,
        y_pred: np.ndarray,
        sigma: Optional[np.ndarray] = None,
    ) -> ConformalRegressionOutput:
        if self.q_hat is None:
            raise RuntimeError("SplitConformalRegressor must be calibrated before predict().")

        y_pred = np.asarray(y_pred, dtype=np.float64)
        if self.weighted:
            if sigma is None:
                raise ValueError("Calibrated with sigma weighting; must supply sigma at predict().")
            half_width = self.q_hat * (np.maximum(np.asarray(sigma, dtype=np.float64), 0.0) + self.eps)
        else:
            half_width = np.full_like(y_pred, self.q_hat, dtype=np.float64)

        lower = y_pred - half_width
        upper = y_pred + half_width
        width = 2.0 * half_width
        in_ad = width <= self.max_ad_width_log10
        return ConformalRegressionOutput(
            pred=y_pred,
            lower=lower,
            upper=upper,
            interval_width=width,
            in_applicability_domain=in_ad,
        )

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sigma: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        y_true = np.asarray(y_true, dtype=np.float64)
        y_pred = np.asarray(y_pred, dtype=np.float64)
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        sig_m = np.asarray(sigma, dtype=np.float64)[mask] if sigma is not None else None
        out = self.predict(y_pred[mask], sigma=sig_m)
        covered = (y_true[mask] >= out.lower) & (y_true[mask] <= out.upper)
        return {
            "nominal_coverage": round(1.0 - self.alpha, 4),
            "empirical_coverage": round(float(covered.mean()), 4) if len(covered) else float("nan"),
            "mean_interval_width_log10": round(float(out.interval_width.mean()), 4) if len(covered) else float("nan"),
            "frac_in_applicability_domain": round(float(out.in_applicability_domain.mean()), 4) if len(covered) else float("nan"),
            "q_hat": round(float(self.q_hat), 4),
            "n_calib": self.n_calib,
        }


class MondrianConformalClassifier:
    """Class-conditional (Mondrian) Split Conformal Prediction for binary toxicity endpoints."""

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = float(alpha)
        self.q_neg: Optional[float] = None
        self.q_pos: Optional[float] = None

    def calibrate(self, y_calib: np.ndarray, prob_pos_calib: np.ndarray) -> Tuple[float, float]:
        y_c = np.asarray(y_calib, dtype=np.int64)
        p_c = np.clip(np.asarray(prob_pos_calib, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        neg_scores = p_c[y_c == 0]        # 1 - P(y=0)
        pos_scores = 1.0 - p_c[y_c == 1]  # 1 - P(y=1)
        self.q_neg = _finite_sample_quantile(neg_scores, self.alpha)
        self.q_pos = _finite_sample_quantile(pos_scores, self.alpha)
        return self.q_neg, self.q_pos

    def predict_sets(self, prob_pos: np.ndarray) -> Dict[str, np.ndarray]:
        if self.q_neg is None or self.q_pos is None:
            raise RuntimeError("MondrianConformalClassifier must be calibrated first.")
        p = np.clip(np.asarray(prob_pos, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        in_neg = p <= self.q_neg
        in_pos = (1.0 - p) <= self.q_pos
        set_size = in_neg.astype(int) + in_pos.astype(int)
        return {
            "in_neg": in_neg,
            "in_pos": in_pos,
            "set_size": set_size,
            "is_singleton_confident": set_size == 1,
            "is_uncertain_both": set_size == 2,
        }

    def evaluate(self, y_true: np.ndarray, prob_pos: np.ndarray) -> Dict[str, float]:
        y_t = np.asarray(y_true, dtype=np.int64)
        sets = self.predict_sets(prob_pos)
        covered = np.where(y_t == 1, sets["in_pos"], sets["in_neg"])
        return {
            "nominal_coverage": round(1.0 - self.alpha, 4),
            "empirical_coverage": round(float(covered.mean()), 4) if len(covered) else float("nan"),
            "singleton_rate": round(float(sets["is_singleton_confident"].mean()), 4) if len(covered) else float("nan"),
            "uncertain_both_rate": round(float(sets["is_uncertain_both"].mean()), 4) if len(covered) else float("nan"),
        }
