"""Split Conformal Risk Control (Angelopoulos et al., ICLR 2024) for provably safe
absent-target abstention (Safe-Abort) in occluded autonomous manipulation.

Theorem (Finite-Sample Absent-Target Safety Guarantee):
Let D_cal = {(H_i, E_i=0)}_{i=1}^{n_cal} be an exchangeable calibration set of empty-workspace
episodes, and let s_i = p_hat_exist(H_i) in [0, 1] be the world model's predicted target-existence
posterior after active verification. Set the conformal abort threshold:

    lambda_hat = Quantile_{ceil((n_cal + 1)(1 - delta)) / n_cal}({s_1, ..., s_{n_cal}})

For any new absent-target test episode (H_test, E_test=0) drawn exchangeably, triggering Safe-Abort
whenever p_hat_exist(H_test) <= lambda_hat guarantees:

    Pr(Unsafe Grasp Attempt | E_test = 0) = Pr(p_hat_exist(H_test) > lambda_hat | E_test = 0)
                                          <= floor((n_cal + 1) * delta) / (n_cal + 1) <= delta.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Sequence
import numpy as np


@dataclass
class ConformalAbortCalibration:
    delta: float
    n_cal: int
    lambda_hat: float
    empirical_cal_abort_rate: float
    theoretical_max_false_grasp_bound: float
    cal_score_mean: float
    cal_score_max: float
    cal_score_p95: float

    def to_dict(self) -> Dict:
        return asdict(self)


def calibrate_conformal_safe_abort(
    absent_existence_scores: Sequence[float],
    delta: float = 0.05,
    margin_eps: float = 1e-4,
) -> ConformalAbortCalibration:
    """Calibrate split conformal safe-abort threshold lambda_hat on disjoint absent-target
    calibration episodes (E = 0).

    Args:
        absent_existence_scores: Predicted existence posteriors p_hat_exist(H_t) on D_cal (E = 0).
        delta: Target upper bound on unsafe grasp attempt probability when target is absent.
        margin_eps: Small numerical tie-breaking safety margin.

    Returns:
        ConformalAbortCalibration containing lambda_hat and exact finite-sample guarantee.
    """
    scores = np.asarray(absent_existence_scores, dtype=np.float64)
    n = len(scores)
    if n == 0:
        raise ValueError("Calibration set must contain at least 1 absent-target episode.")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}.")

    # Exact finite-sample conformal quantile index k = ceil((n + 1) * (1 - delta)) in {1, ..., n+1}
    sorted_s = np.sort(scores)
    k = int(math.ceil((n + 1) * (1.0 - delta)))
    if k > n:
        # Conservative fallback when n is too small for requested delta
        lam_hat = float(min(1.0, sorted_s[-1] + margin_eps))
    else:
        lam_hat = float(min(1.0, sorted_s[k - 1] + margin_eps))

    emp_abort = float(np.mean(scores <= lam_hat))
    # Exact upper bound on Pr(s_test > lam_hat) under exchangeability
    theo_bound = float(math.floor((n + 1) * delta) / (n + 1)) if k <= n else float(1.0 / (n + 1))

    return ConformalAbortCalibration(
        delta=float(delta),
        n_cal=int(n),
        lambda_hat=lam_hat,
        empirical_cal_abort_rate=emp_abort,
        theoretical_max_false_grasp_bound=theo_bound,
        cal_score_mean=float(np.mean(scores)),
        cal_score_max=float(np.max(scores)),
        cal_score_p95=float(np.percentile(scores, 95)),
    )


def conformal_should_abort(
    p_exist: float,
    obs_vis: float,
    calibration: ConformalAbortCalibration,
    moves_taken: int,
    min_verify_moves: int = 1,
    vis_override_high: float = 0.20,
) -> bool:
    """Principled Conformal Safe-Abort rule (NO backdoor `< 0.03` bypass!).

    Triggers Safe-Abort strictly when:
      1. At least `min_verify_moves` active verification move has been executed, AND
      2. The target is not clearly visible in the current observation (`obs_vis < vis_override_high`), AND
      3. The recurrent world model's existence posterior falls inside the conformal absent region:
         `p_exist <= calibration.lambda_hat`.
    """
    if moves_taken < min_verify_moves:
        return False
    if obs_vis >= vis_override_high:
        return False
    return bool(p_exist <= calibration.lambda_hat)
