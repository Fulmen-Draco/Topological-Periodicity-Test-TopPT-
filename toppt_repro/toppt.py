"""Core TopPT implementation: linear-interpolated sliding-window embedding,
subsampling Hausdorff confidence bound, interpolation-error inflation, and
Vietoris-Rips H1 testing under both diameter-indexed (raw ripser) and
radius-indexed (ripser / 2, matching Definition B.2 / Stability Theorem) conventions.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from ripser import ripser
from scipy.spatial.distance import cdist


@dataclass
class TopPTResult:
    c_hat: float
    zeta: float
    c_err: float
    max_pers_diam: float
    best_birth_diam: float
    best_death_diam: float
    n_h1_points: int
    # Convention A: diameter-indexed VR (raw ripser output compared directly to r_alpha)
    raw_reject_diam: int
    robust_reject_diam: int
    # Convention B: radius-indexed VR (ripser / 2, matching Def B.2 VR(r) = {d < 2r} & d_B <= d_H)
    raw_reject_rad: int
    robust_reject_rad: int


def build_grid(m: int, tau: float, N: int, grid_mode: str = "ep_false") -> tuple[np.ndarray, np.ndarray, float]:
    """Construct scalar observation timestamps s on [0, 2*pi + m*tau] and anchor timestamps in [0, 2*pi].

    grid_mode:
      - 'ep_false': np.linspace(0, 2*pi + m*tau, N, endpoint=False), anchors = s[s < 2*pi].
        Gives exactly N=400, n=336, and s[335] + m*tau == s[399] (zero extrapolation, uniform phase interleaving).
      - 'ep_true': np.linspace(0, 2*pi + m*tau, N, endpoint=True), anchors = s[s <= 2*pi].
        Gives exactly N=400, n=336, spacing T_end/399 (causes 67.032 steps/period clumping).
    """
    t_end = 2.0 * np.pi + m * tau
    if grid_mode == "ep_false":
        s = np.linspace(0.0, t_end, N, endpoint=False)
        anchors = s[s < 2.0 * np.pi]
    elif grid_mode == "ep_true":
        s = np.linspace(0.0, t_end, N, endpoint=True)
        anchors = s[s <= 2.0 * np.pi]
    else:
        raise ValueError(f"Unknown grid_mode: {grid_mode}")
    delta_N = float(np.max(np.diff(s)))
    return s, anchors, delta_N


def build_delay_cloud(
    s: np.ndarray,
    y: np.ndarray,
    anchors: np.ndarray,
    m: int,
    tau: float,
) -> np.ndarray:
    """Piecewise-linear interpolation sliding-window embedding SW_{m,tau} f_hat(anchors) in R^{m+1}."""
    offsets = np.arange(m + 1, dtype=np.float64) * tau
    t_eval = anchors[:, None] + offsets[None, :]
    return np.interp(t_eval, s, y)


def compute_subsampling_radius(
    D: np.ndarray,
    b: int,
    B: int,
    alpha: float,
    rng: np.random.Generator,
) -> float:
    """Compute c_hat_alpha = 2 * L_bar^{-1}(alpha) via B Monte Carlo subsamples of size b without replacement.

    Generalized inverse convention (Section 5.1):
      L_bar(t) = (1/B) sum_{j=1}^B I(d_H(X, X_b^{(j)}) > t)
      L_bar^{-1}(alpha) = inf {t >= 0 : L_bar(t) <= alpha}
    For sorted distances d_(1) <= ... <= d_(B), L_bar(d_(k)) <= alpha iff (B - k)/B <= alpha iff k >= ceil((1 - alpha)*B).
    """
    n = D.shape[0]
    dH = np.empty(B, dtype=np.float64)
    for j in range(B):
        idx = rng.choice(n, size=b, replace=False)
        dH[j] = D[:, idx].min(axis=1).max()
    dH.sort()
    k = int(np.ceil((1.0 - alpha) * B)) - 1
    k = min(max(k, 0), B - 1)
    return 2.0 * float(dH[k])


def eval_rejection_region(dgm1: np.ndarray, radius: float, scale_factor: float = 1.0) -> int:
    """Test whether P_1(Y) intersects R(r) = {(b, d) : b <= r, d - b > 2r}
    after multiplying diagram coordinates by scale_factor (1.0 for diameter VR, 0.5 for radius VR).
    """
    if dgm1.size == 0:
        return 0
    births = dgm1[:, 0] * scale_factor
    deaths = dgm1[:, 1] * scale_factor
    pers = deaths - births
    return int(np.any((births <= radius) & (pers > 2.0 * radius)))


def run_toppt_from_distance(
    D: np.ndarray,
    dgm1: np.ndarray,
    m: int,
    b: int,
    B: int,
    alpha: float,
    sigma: float,
    L_int: float,
    delta_N: float,
    rng: np.random.Generator,
) -> TopPTResult:
    c_hat = compute_subsampling_radius(D, b=b, B=B, alpha=alpha, rng=rng)
    eta_N = sigma + (L_int * (delta_N ** 2)) / 8.0
    zeta = float(np.sqrt(m + 1) * eta_N)
    c_err = c_hat + 5.0 * zeta

    if dgm1.size > 0:
        pers = dgm1[:, 1] - dgm1[:, 0]
        best_idx = int(np.argmax(pers))
        best_b = float(dgm1[best_idx, 0])
        best_d = float(dgm1[best_idx, 1])
        max_pers = float(pers[best_idx])
    else:
        best_b, best_d, max_pers = float("nan"), float("nan"), 0.0

    return TopPTResult(
        c_hat=c_hat,
        zeta=zeta,
        c_err=c_err,
        max_pers_diam=max_pers,
        best_birth_diam=best_b,
        best_death_diam=best_d,
        n_h1_points=int(dgm1.shape[0]),
        raw_reject_diam=eval_rejection_region(dgm1, c_hat, scale_factor=1.0),
        robust_reject_diam=eval_rejection_region(dgm1, c_err, scale_factor=1.0),
        raw_reject_rad=eval_rejection_region(dgm1, c_hat, scale_factor=0.5),
        robust_reject_rad=eval_rejection_region(dgm1, c_err, scale_factor=0.5),
    )


def compute_vr_h1(D: np.ndarray) -> np.ndarray:
    """Compute exact full H1 Vietoris-Rips persistence diagram via ripser (diameter-indexed)."""
    return ripser(D, distance_matrix=True, maxdim=1)["dgms"][1]
