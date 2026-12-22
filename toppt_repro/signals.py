"""Synthetic signal definitions, dense-grid smoothness estimation, and bounded noise models
for reproducing Table 1 (and Appendix Table 3) of arXiv:2512.06324v4 (TopPT).
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple
import numpy as np
from scipy.stats import truncnorm

XI_TRUE = 2.0 * np.pi / 5.0


def f1(t: np.ndarray) -> np.ndarray:
    return 3.0 / (2.0 - np.cos(5.0 * t))


def f2(t: np.ndarray) -> np.ndarray:
    return 5.0 * np.log(np.sin(10.0 * t) + 5.0) + np.exp(np.cos(5.0 * t))


def h1(t: np.ndarray) -> np.ndarray:
    return (t - np.pi) / np.pi


def h2(t: np.ndarray) -> np.ndarray:
    return ((t - np.pi) / np.pi) ** 2


def h3(t: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-5.0 * (t - np.pi) / np.pi)) - 0.5


def h4(t: np.ndarray) -> np.ndarray:
    return 0.45 * (t - np.pi) / np.pi + 0.35 * np.sin(1.7 * t + 0.2)


def g1(t: np.ndarray) -> np.ndarray:
    return np.sin(5.0 * t + 0.18 * (t ** 2))


def g2(t: np.ndarray) -> np.ndarray:
    return (1.0 + 0.18 * np.cos(0.5 * t) + 0.08 * t) * np.sin(5.0 * t)


SIGNALS: Dict[str, Tuple[Callable[[np.ndarray], np.ndarray], str]] = {
    "f1": (f1, "periodic"),
    "f2": (f2, "periodic"),
    "h1": (h1, "non-periodic"),
    "h2": (h2, "non-periodic"),
    "h3": (h3, "non-periodic"),
    "h4": (h4, "non-periodic"),
    "g1": (g1, "stress"),
    "g2": (g2, "stress"),
}

TABLE1_SIGNALS: List[str] = ["f1", "f2", "h1", "h2", "h3", "h4"]
STRESS_SIGNALS: List[str] = ["g1", "g2"]

# Paper reported values (Table 1 and Appendix Table 3)
PAPER_TABLE1: Dict[str, Dict[str, float]] = {
    "f1": {"raw_toppt": 1.000, "robust_toppt": 0.699, "gls": 1.000, "fisher_g": 1.000, "perm": 1.000},
    "f2": {"raw_toppt": 1.000, "robust_toppt": 0.457, "gls": 1.000, "fisher_g": 1.000, "perm": 1.000},
    "h1": {"raw_toppt": 0.000, "robust_toppt": 0.000, "gls": 1.000, "fisher_g": 1.000, "perm": 1.000},
    "h2": {"raw_toppt": 0.000, "robust_toppt": 0.000, "gls": 1.000, "fisher_g": 1.000, "perm": 1.000},
    "h3": {"raw_toppt": 0.000, "robust_toppt": 0.000, "gls": 1.000, "fisher_g": 1.000, "perm": 1.000},
    "h4": {"raw_toppt": 0.000, "robust_toppt": 0.000, "gls": 1.000, "fisher_g": 1.000, "perm": 1.000},
}

PAPER_TABLE3: Dict[str, Dict[str, float]] = {
    "g1": {"raw_toppt": 0.791, "robust_toppt": 0.137, "gls": 1.000, "fisher_g": 1.000, "perm": 1.000},
    "g2": {"raw_toppt": 1.000, "robust_toppt": 0.714, "gls": 1.000, "fisher_g": 1.000, "perm": 1.000},
}

BOUNDED_NOISE_SETTINGS: List[Tuple[str, float]] = [
    ("none", 0.00),
    ("uniform", 0.02),
    ("uniform", 0.05),
    ("uniform", 0.10),
    ("trunc_gauss", 0.02),
    ("trunc_gauss", 0.05),
    ("trunc_gauss", 0.10),
]


def estimate_L_int(fn: Callable[[np.ndarray], np.ndarray], t_start: float, t_end: float, n_dense: int = 20001) -> float:
    """Dense-grid numerical estimate of sup_{t in [t_start, t_end]} |f''(t)|."""
    t_dense = np.linspace(t_start, t_end, n_dense)
    dt = t_dense[1] - t_dense[0]
    vals = fn(t_dense)
    d2 = np.diff(vals, n=2) / (dt ** 2)
    return float(np.max(np.abs(d2)))


def sample_bounded_noise(
    noise_type: str,
    sigma: float,
    size: int,
    rng: np.random.Generator,
    trunc_scale_factor: float = 0.5,
) -> np.ndarray:
    """Sample bounded noise xi_i with |xi_i| <= sigma."""
    if noise_type == "none" or sigma == 0.0:
        return np.zeros(size, dtype=np.float64)
    if noise_type == "uniform":
        return rng.uniform(-sigma, sigma, size=size)
    if noise_type == "trunc_gauss":
        # Truncated Gaussian supported on [-sigma, sigma] with parent std = trunc_scale_factor * sigma
        scale = sigma * trunc_scale_factor
        a = -sigma / scale
        b = sigma / scale
        return truncnorm.rvs(a, b, loc=0.0, scale=scale, size=size, random_state=rng)
    raise ValueError(f"Unknown noise_type: {noise_type}")
