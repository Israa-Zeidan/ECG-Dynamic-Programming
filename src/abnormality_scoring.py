"""
abnormality_scoring.py  (Member 2)

Defines the three rhythm states and the two kinds of COST the DP uses:

  1. observation cost  : "how badly does this window's evidence disagree with
                          state s?"            -> matrix  obs[t, s]
  2. transition cost   : "how much do we penalise switching from state p to s
                          between consecutive windows?" -> matrix  trans[p, s]

All costs are >= 0.  Smaller = better.  The DP finds the state sequence with
the smallest TOTAL cost.

IMPORTANT: this file never looks at expert annotations.  It only sees the
features computed from the detected R-peaks.

The states are simplified EDUCATIONAL categories, not clinical diagnoses.
"""
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------- states ----
NORMAL = 0
TACHYCARDIA = 1
BRADYCARDIA = 2
NUM_STATES = 3

STATE_NAMES = {
    NORMAL: "Normal",
    TACHYCARDIA: "Suspected tachycardia",
    BRADYCARDIA: "Suspected bradycardia",
}
STATE_SHORT = {NORMAL: "N", TACHYCARDIA: "T", BRADYCARDIA: "B"}


# ------------------------------------------------------------ parameters ----
@dataclass
class DPParams:
    """All tunable numbers in one place (also used by the parameter study)."""

    # Adult resting heart-rate convention used in textbooks/guidelines:
    #   bradycardia  < 60 bpm,  normal 60-100 bpm,  tachycardia > 100 bpm.
    normal_low_bpm: float = 60.0
    normal_high_bpm: float = 100.0

    # How quickly the cost grows once the heart rate is OUTSIDE a state's
    # range.  A window `sigma_bpm` outside the range costs 0.5.
    sigma_bpm: float = 5.0

    # Upper limit on one window's cost (robustness against artefacts, e.g.
    # a window with false R-peaks giving 250 bpm).  12.5 = cost at 5 sigma.
    cost_cap: float = 12.5

    # Price of switching state between two consecutive windows.
    # 1.0 = "moderate smoothing" chosen from the parameter study
    # (main/dp_parameter_study.py).  0 = no temporal model at all.
    # Meaning: a state change must be supported by more evidence than this.
    # An isolated gross outlier is only rejected if 2*switch_penalty > cost_cap.
    switch_penalty: float = 1.0

    # A direct Brady <-> Tachy jump costs `factor * switch_penalty`
    # (physiologically the rate normally passes through the normal range).
    brady_tachy_factor: float = 2.0

    # Which feature gives the heart rate of a window:
    #   "mean_rr" -> 60 / mean_rr   (rate of the average beat interval; robust)
    #   "mean_hr" -> mean of instantaneous 60/RR values (Member 1's column)
    hr_source: str = "mean_rr"

    def validate(self):
        if not (0 < self.normal_low_bpm < self.normal_high_bpm):
            raise ValueError("Need 0 < normal_low_bpm < normal_high_bpm")
        if self.sigma_bpm <= 0:
            raise ValueError("sigma_bpm must be > 0")
        if self.cost_cap <= 0:
            raise ValueError("cost_cap must be > 0")
        if self.switch_penalty < 0 or self.brady_tachy_factor < 1:
            raise ValueError("switch_penalty >= 0 and brady_tachy_factor >= 1")
        if self.hr_source not in ("mean_rr", "mean_hr"):
            raise ValueError("hr_source must be 'mean_rr' or 'mean_hr'")


# ------------------------------------------------------- window heart rate --
def window_heart_rate(features, params):
    """
    Heart rate (bpm) of every window; NaN where the window is unusable.

    `features` is a DataFrame (or dict of arrays) with Member 1's columns.
    A window is unusable if the needed value is NaN/inf or <= 0.
    """
    if params.hr_source == "mean_rr":
        rr = np.asarray(features["mean_rr"], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            hr = 60.0 / rr
    else:
        hr = np.asarray(features["mean_hr"], dtype=float).copy()

    bad = ~np.isfinite(hr) | (hr <= 0)
    hr[bad] = np.nan
    return hr


# ------------------------------------------------------- observation cost ---
def observation_costs(hr_bpm, params):
    """
    obs[t, s] = cost of explaining window t with state s.

    Each state owns a heart-rate RANGE:
        Normal       : [normal_low, normal_high]
        Tachycardia  : [normal_high, +inf)
        Bradycardia  : (0, normal_low]
    Inside its range a state costs 0.  Outside, the cost grows with the
    squared distance d to the range (a Gaussian-shaped penalty = negative
    log-likelihood of a "flat-topped Gaussian"):

        cost = min( 0.5 * (d / sigma)^2 ,  cost_cap )

    Borderline heart rates (e.g. 99 or 101 bpm) therefore cost almost
    nothing for BOTH neighbouring states, so the decision is left to the
    temporal context (transition cost) instead of a hard 100-bpm cut.

    A window with unusable features (NaN) gets cost 0 for every state: it
    carries no evidence, so the DP simply keeps the surrounding state.
    """
    params.validate()
    hr = np.asarray(hr_bpm, dtype=float)
    T = hr.shape[0]
    obs = np.zeros((T, NUM_STATES))

    valid = np.isfinite(hr)
    h = np.where(valid, hr, params.normal_low_bpm)  # dummy value, masked below

    lo, hi = params.normal_low_bpm, params.normal_high_bpm
    d_normal = np.maximum.reduce([lo - h, h - hi, np.zeros(T)])
    d_tachy = np.maximum(hi - h, 0.0)
    d_brady = np.maximum(h - lo, 0.0)

    for state, d in ((NORMAL, d_normal), (TACHYCARDIA, d_tachy),
                     (BRADYCARDIA, d_brady)):
        cost = 0.5 * (d / params.sigma_bpm) ** 2
        obs[:, state] = np.minimum(cost, params.cost_cap)

    obs[~valid, :] = 0.0
    return obs


# ----------------------------------------------------------- transitions ----
def transition_costs(params):
    """
    trans[p, s] = cost of going from state p (window t-1) to state s (window t).

                 to: Normal  Tachy  Brady
        from Normal     0      L      L
        from Tachy      L      0     f*L
        from Brady      L     f*L     0          (L = switch_penalty,
                                                   f = brady_tachy_factor)

    * Staying in the same state is free  -> temporal continuity.
    * Any change costs L > 0             -> a single odd window is not
      enough to switch; sustained evidence is.
    * Brady <-> Tachy is dearer          -> the rate normally passes through
      the normal range, so a direct jump needs stronger evidence.
    * L is finite (not infinite)         -> real changes are still detected.
    """
    params.validate()
    L = params.switch_penalty
    trans = np.full((NUM_STATES, NUM_STATES), L, dtype=float)
    np.fill_diagonal(trans, 0.0)
    trans[TACHYCARDIA, BRADYCARDIA] = params.brady_tachy_factor * L
    trans[BRADYCARDIA, TACHYCARDIA] = params.brady_tachy_factor * L
    return trans


def threshold_baseline(obs):
    """No-DP baseline: every window independently takes its cheapest state."""
    return np.argmin(obs, axis=1)
