#!/usr/bin/env python3
"""Single-file end-to-end reproduction script for Table 1 (and sensitivity/calibration checks)
of "Topological Periodicity Test (TopPT) via Confidence Bound of Time-Delay Embeddings"
(NeurIPS 2026, arXiv:2512.06324v4).

Usage:
  # Full paper-scale run (~35 min on 2 CPU cores: 4,200 Table 1 reps + 700 ep_true ablation + 700 stress calibration)
  python reproduce.py --out-dir ./repro_outputs --workers 2

  # Fast end-to-end smoke check (~30-45 s)
  python reproduce.py --quick --out-dir ./repro_outputs_quick --workers 2
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import os
import platform
import time
from typing import Any, Callable, Dict, List, Tuple

import astropy
from astropy.timeseries import LombScargle
import numpy as np
import pandas as pd
import ripser as ripser_pkg
from ripser import ripser
import scipy
from scipy.spatial.distance import cdist
from scipy.special import gammaln
from scipy.stats import binomtest, truncnorm


# =============================================================================
# 1. Signals, Paper Reference Values, and Bounded Noise Models
# =============================================================================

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

TABLE1_SIGNALS = ["f1", "f2", "h1", "h2", "h3", "h4"]
PERIODIC_SIGNALS = ["f1", "f2"]
STRESS_SIGNALS = ["g1", "g2"]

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
    if noise_type == "none" or sigma == 0.0:
        return np.zeros(size, dtype=np.float64)
    if noise_type == "uniform":
        return rng.uniform(-sigma, sigma, size=size)
    if noise_type == "trunc_gauss":
        scale = sigma * trunc_scale_factor
        a, b_lim = -sigma / scale, sigma / scale
        return truncnorm.rvs(a, b_lim, loc=0.0, scale=scale, size=size, random_state=rng)
    raise ValueError(f"Unknown noise_type: {noise_type}")


# =============================================================================
# 2. Core TopPT Algorithm (Dual Diameter-VR and Radius-VR Scoring)
# =============================================================================

@dataclass
class TopPTResult:
    c_hat: float
    zeta: float
    c_err: float
    max_pers_diam: float
    best_birth_diam: float
    best_death_diam: float
    n_h1_points: int
    raw_reject_diam: int
    robust_reject_diam: int
    raw_reject_rad: int
    robust_reject_rad: int


def build_grid(m: int, tau: float, N: int, grid_mode: str = "ep_false") -> Tuple[np.ndarray, np.ndarray, float]:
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


def build_delay_cloud(s: np.ndarray, y: np.ndarray, anchors: np.ndarray, m: int, tau: float) -> np.ndarray:
    offsets = np.arange(m + 1, dtype=np.float64) * tau
    t_eval = anchors[:, None] + offsets[None, :]
    return np.interp(t_eval, s, y)


def compute_subsampling_radius(D: np.ndarray, b: int, B: int, alpha: float, rng: np.random.Generator) -> float:
    n = D.shape[0]
    dH = np.empty(B, dtype=np.float64)
    for j in range(B):
        idx = rng.choice(n, size=b, replace=False)
        dH[j] = D[:, idx].min(axis=1).max()
    dH.sort()
    k = min(max(int(np.ceil((1.0 - alpha) * B)) - 1, 0), B - 1)
    return 2.0 * float(dH[k])


def eval_rejection_region(dgm1: np.ndarray, radius: float, scale_factor: float = 1.0) -> int:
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
        best_b, best_d, max_pers = float(dgm1[best_idx, 0]), float(dgm1[best_idx, 1]), float(pers[best_idx])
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


# =============================================================================
# 3. Scalar Spectral Baselines (GLS, Fisher g, Permutation Max-Periodogram)
# =============================================================================

@dataclass
class BaselinesResult:
    gls_max_power: float
    gls_fap: float
    gls_reject: int
    fisher_g: float
    fisher_p: float
    fisher_reject: int
    perm_obs_max: float
    perm_p: float
    perm_reject: int


def run_all_baselines(t: np.ndarray, y: np.ndarray, alpha: float, rng: np.random.Generator, n_perm: int = 200) -> BaselinesResult:
    # 1. Generalized Lomb-Scargle (floating mean)
    ls = LombScargle(t, y, fit_mean=True, center_data=True)
    _, power = ls.autopower()
    gls_max = float(np.max(power))
    gls_fap = float(ls.false_alarm_probability(gls_max))

    # 2. Fisher's exact g-test
    yc = y - np.mean(y)
    M = (len(y) - 1) // 2
    I = np.abs(np.fft.rfft(yc)[1 : M + 1]) ** 2
    total = float(np.sum(I))
    if total <= 0.0:
        fg, fg_p = 0.0, 1.0
    else:
        fg = float(np.max(I) / total)
        K = int(np.floor(1.0 / fg))
        p = 0.0
        for j in range(1, K + 1):
            val = 1.0 - j * fg
            if val <= 0.0:
                break
            log_term = gammaln(M + 1) - gammaln(j + 1) - gammaln(M - j + 1) + (M - 1) * np.log(val)
            term = float(np.exp(log_term))
            p += term if (j % 2 == 1) else -term
        fg_p = float(np.clip(p, 0.0, 1.0))

    # 3. Permutation max-periodogram test
    obs_max = float(np.max(I))
    perms = np.empty((n_perm, len(yc)), dtype=np.float64)
    for i in range(n_perm):
        perms[i] = rng.permutation(yc)
    perm_max = np.max(np.abs(np.fft.rfft(perms, axis=1)[:, 1 : M + 1]) ** 2, axis=1)
    perm_p = float((1.0 + np.sum(perm_max >= obs_max)) / (n_perm + 1.0))

    return BaselinesResult(
        gls_max_power=gls_max,
        gls_fap=gls_fap,
        gls_reject=int(gls_fap <= alpha),
        fisher_g=fg,
        fisher_p=fg_p,
        fisher_reject=int(fg_p <= alpha),
        perm_obs_max=obs_max,
        perm_p=perm_p,
        perm_reject=int(perm_p <= alpha),
    )


# =============================================================================
# 4. Numerical Verification of VR Stability Constant (Diameter vs. Radius)
# =============================================================================

def verify_vr_stability_constant() -> str:
    theta = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    X = np.column_stack([np.cos(theta), np.sin(theta)])
    Y = 1.2 * X
    D_xy = cdist(X, Y)
    dH = float(max(D_xy.min(axis=1).max(), D_xy.min(axis=0).max()))
    pX_diam = ripser(X, maxdim=1)["dgms"][1][0]
    pY_diam = ripser(Y, maxdim=1)["dgms"][1][0]
    dB_diam = float(np.max(np.abs(pY_diam - pX_diam)))
    dB_rad = float(np.max(np.abs(pY_diam / 2.0 - pX_diam / 2.0)))
    assert dB_diam > dH, "Expected diameter VR bottleneck distance to exceed d_H"
    assert dB_rad <= dH + 1e-12, "Expected radius VR bottleneck distance <= d_H"
    lines = [
        "=== VR Stability Constant Check (20-gon R=1.0 vs R=1.2, exact d_H=0.2) ===",
        f"  d_H(X, Y)                   = {dH:.6f}",
        f"  Raw ripser (diameter VR) d_B = {dB_diam:.6f}  (d_B / d_H = {dB_diam / dH:.6f} > 1; violates d_B <= d_H)",
        f"  ripser / 2 (radius VR)   d_B = {dB_rad:.6f}  (d_B / d_H = {dB_rad / dH:.6f} <= 1; satisfies Def. B.2)",
    ]
    return "\n".join(lines)


# =============================================================================
# 5. Experiment Execution & Statistical Analysis
# =============================================================================

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_p(n10: int, n01: int) -> float:
    total = n10 + n01
    if total == 0:
        return 1.0
    return float(binomtest(min(n10, n01), total, 0.5, alternative="two-sided").pvalue)


def paired_summary(a: np.ndarray, b: np.ndarray, strata: np.ndarray) -> Dict[str, Any]:
    unique_strata = np.unique(strata)
    means, vars_ = [], []
    for st in unique_strata:
        mask = strata == st
        d = a[mask] - b[mask]
        means.append(float(np.mean(d)))
        vars_.append(float(np.var(d, ddof=1) / len(d)) if len(d) > 1 else 0.0)
    M = len(unique_strata)
    diff_mean = float(np.mean(means))
    diff_se = float(np.sqrt(np.sum(vars_) / (M ** 2)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    return {
        "diff": diff_mean,
        "se": diff_se,
        "ci_lo": diff_mean - 1.959964 * diff_se,
        "ci_hi": diff_mean + 1.959964 * diff_se,
        "n10": n10,
        "n01": n01,
        "mcnemar_p": exact_mcnemar_p(n10, n01),
    }


def run_cell(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    sig_name = task["signal"]
    noise_type = task["noise_type"]
    sigma = task["sigma"]
    n_seeds = task["n_seeds"]
    m, tau, N, b, B, alpha = task["m"], task["tau"], task["N"], task["b"], task["B"], task["alpha"]
    grid_mode = task["grid_mode"]
    trunc_scale_factor = task["trunc_scale_factor"]
    n_perm = task["n_perm"]
    base_seed, cell_index = task["base_seed"], task["cell_index"]

    fn, sig_class = SIGNALS[sig_name]
    s, anchors, delta_N = build_grid(m=m, tau=tau, N=N, grid_mode=grid_mode)
    t_end = 2.0 * np.pi + m * tau
    L_int = estimate_L_int(fn, 0.0, t_end, n_dense=20001)
    y_clean = fn(s)

    D_clean, dgm1_clean = None, None
    if noise_type == "none" or sigma == 0.0:
        X_clean = build_delay_cloud(s, y_clean, anchors, m=m, tau=tau)
        D_clean = cdist(X_clean, X_clean, metric="euclidean")
        dgm1_clean = ripser(D_clean, distance_matrix=True, maxdim=1)["dgms"][1]

    rows: List[Dict[str, Any]] = []
    for seed in range(n_seeds):
        ss = np.random.SeedSequence([base_seed, cell_index, seed])
        c_noise, c_sub, c_perm = ss.spawn(3)
        rng_noise = np.random.default_rng(c_noise)
        rng_sub = np.random.default_rng(c_sub)
        rng_perm = np.random.default_rng(c_perm)

        if D_clean is not None and dgm1_clean is not None:
            y, D, dgm1 = y_clean, D_clean, dgm1_clean
        else:
            y = y_clean + sample_bounded_noise(noise_type, sigma, N, rng_noise, trunc_scale_factor)
            X = build_delay_cloud(s, y, anchors, m=m, tau=tau)
            D = cdist(X, X, metric="euclidean")
            dgm1 = ripser(D, distance_matrix=True, maxdim=1)["dgms"][1]

        t_res = run_toppt_from_distance(D, dgm1, m, b, B, alpha, sigma, L_int, delta_N, rng_sub)
        b_res = run_all_baselines(s, y, alpha, rng_perm, n_perm=n_perm)

        rows.append(
            {
                "signal": sig_name,
                "class": sig_class,
                "noise_type": noise_type,
                "sigma": sigma,
                "seed": seed,
                "N": N,
                "n_anchors": len(anchors),
                "delta_N": delta_N,
                "L_int": L_int,
                "c_hat": t_res.c_hat,
                "zeta": t_res.zeta,
                "c_err": t_res.c_err,
                "max_pers_diam": t_res.max_pers_diam,
                "best_birth_diam": t_res.best_birth_diam,
                "best_death_diam": t_res.best_death_diam,
                "n_h1_points": t_res.n_h1_points,
                "raw_toppt_diam": t_res.raw_reject_diam,
                "robust_toppt_diam": t_res.robust_reject_diam,
                "raw_toppt_rad": t_res.raw_reject_rad,
                "robust_toppt_rad": t_res.robust_reject_rad,
                "gls": b_res.gls_reject,
                "gls_max_power": b_res.gls_max_power,
                "gls_fap": b_res.gls_fap,
                "fisher_g": b_res.fisher_reject,
                "fisher_g_stat": b_res.fisher_g,
                "fisher_p": b_res.fisher_p,
                "perm": b_res.perm_reject,
                "perm_p": b_res.perm_p,
            }
        )
    return rows


def format_analysis_report(df: pd.DataFrame, title: str) -> str:
    df = df.copy()
    df["stratum"] = df["noise_type"].astype(str) + "_" + df["sigma"].map(lambda x: f"{x:.2f}")
    out: List[str] = [f"=== {title} ({len(df)} replicates) ==="]
    header = (
        f"{'Sig':4s} {'Class':12s} | {'Raw(Diam)':19s} {'Rob(Diam)':19s} | "
        f"{'Raw(Rad)':19s} {'Rob(Rad)':19s} | {'GLS/Fg/Perm':11s} | {'Paper(Raw/Rob)':14s}"
    )
    out.append(header)
    out.append("-" * len(header))
    for sig, sub in df.groupby("signal", sort=False):
        cls = sub["class"].iloc[0]
        n = len(sub)
        ref = PAPER_TABLE1.get(sig, PAPER_TABLE3.get(sig, {}))

        def fmt(col: str) -> str:
            k = int(sub[col].sum())
            lo, hi = wilson_ci(k, n)
            return f"{k/n:.3f} [{lo:.3f},{hi:.3f}]"

        out.append(
            f"{sig:4s} {cls:12s} | {fmt('raw_toppt_diam'):19s} {fmt('robust_toppt_diam'):19s} | "
            f"{fmt('raw_toppt_rad'):19s} {fmt('robust_toppt_rad'):19s} | "
            f"{sub['gls'].mean():.2f}/{sub['fisher_g'].mean():.2f}/{sub['perm'].mean():.2f} | "
            f"{ref.get('raw_toppt', float('nan')):.3f} / {ref.get('robust_toppt', float('nan')):.3f}"
        )

    out.append("\nPaired-Arm Comparisons:")
    for label, ca, cb in [
        ("Raw(Diam) - Rob(Diam)", "raw_toppt_diam", "robust_toppt_diam"),
        ("Raw(Diam) - Raw(Rad)", "raw_toppt_diam", "raw_toppt_rad"),
        ("Rob(Diam) - Rob(Rad)", "robust_toppt_diam", "robust_toppt_rad"),
        ("GLS - Raw(Diam)", "gls", "raw_toppt_diam"),
    ]:
        out.append(f"  {label}:")
        for sig, sub in df.groupby("signal", sort=False):
            r = paired_summary(sub[ca].to_numpy(), sub[cb].to_numpy(), sub["stratum"].to_numpy())
            out.append(
                f"    {sig:4s}: diff={r['diff']:+.4f} (SE={r['se']:.4f}), "
                f"discordance=(n10={r['n10']}, n01={r['n01']}), McNemar p={r['mcnemar_p']:.3e}"
            )
    return "\n".join(out)


def run_suite(
    suite_name: str,
    sig_list: List[str],
    n_seeds: int,
    grid_mode: str,
    out_dir: str,
    workers: int,
    base_seed: int = 2026,
) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    m, N, b, B, alpha, n_perm, trunc_scale = 20, 400, 120, 500, 0.05, 200, 0.5
    tau = XI_TRUE / (m + 1)

    tasks: List[Dict[str, Any]] = []
    idx = 0
    for sig_name in sig_list:
        for noise_type, sigma in BOUNDED_NOISE_SETTINGS:
            tasks.append(
                {
                    "signal": sig_name,
                    "noise_type": noise_type,
                    "sigma": sigma,
                    "n_seeds": n_seeds,
                    "m": m,
                    "tau": tau,
                    "N": N,
                    "b": b,
                    "B": B,
                    "alpha": alpha,
                    "grid_mode": grid_mode,
                    "trunc_scale_factor": trunc_scale,
                    "n_perm": n_perm,
                    "base_seed": base_seed,
                    "cell_index": idx,
                }
            )
            idx += 1

    print(
        f"\n>>> Starting suite '{suite_name}': signals={sig_list}, seeds={n_seeds}, "
        f"grid_mode={grid_mode}, replicates={len(tasks) * n_seeds}, workers={workers}",
        flush=True,
    )
    t0 = time.time()
    all_rows: List[Dict[str, Any]] = []
    if workers <= 1:
        for i, task in enumerate(tasks, 1):
            all_rows.extend(run_cell(task))
            print(f"  [{i:02d}/{len(tasks)}] {task['signal']} {task['noise_type']}({task['sigma']:.2f}) elapsed={time.time()-t0:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, (task, rows) in enumerate(zip(tasks, ex.map(run_cell, tasks)), 1):
                all_rows.extend(rows)
                print(f"  [{i:02d}/{len(tasks)}] {task['signal']} {task['noise_type']}({task['sigma']:.2f}) elapsed={time.time()-t0:.1f}s", flush=True)

    elapsed = time.time() - t0
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(out_dir, "raw_results.csv"), index=False)

    # Save grouped & combined summaries
    methods = ["raw_toppt_diam", "robust_toppt_diam", "raw_toppt_rad", "robust_toppt_rad", "gls", "fisher_g", "perm"]
    grp_rows = []
    for (sig, cls, ntype, sigma), sub in df.groupby(["signal", "class", "noise_type", "sigma"], sort=False):
        n_rep = len(sub)
        row: Dict[str, Any] = {
            "signal": sig, "class": cls, "noise_type": ntype, "sigma": sigma, "n_replicates": n_rep,
            "mean_c_hat": float(sub["c_hat"].mean()), "mean_c_err": float(sub["c_err"].mean()),
            "mean_max_pers_diam": float(sub["max_pers_diam"].mean()),
        }
        for col in methods:
            k = int(sub[col].sum())
            lo, hi = wilson_ci(k, n_rep)
            row[f"{col}_count"] = k
            row[f"{col}_rate"] = k / n_rep
            row[f"{col}_ci_lo"] = lo
            row[f"{col}_ci_hi"] = hi
        grp_rows.append(row)
    df_grp = pd.DataFrame(grp_rows)
    df_grp.to_csv(os.path.join(out_dir, "summary_by_noise.csv"), index=False)

    comb_rows = []
    for (sig, cls), sub in df.groupby(["signal", "class"], sort=False):
        n_tot = len(sub)
        ref = PAPER_TABLE1.get(sig, PAPER_TABLE3.get(sig, {}))
        row = {"signal": sig, "class": cls, "n_total": n_tot}
        for col in methods:
            k = int(sub[col].sum())
            lo, hi = wilson_ci(k, n_tot)
            row[f"{col}_count"] = k
            row[f"{col}_rate"] = k / n_tot
            row[f"{col}_wilson_lo"] = lo
            row[f"{col}_wilson_hi"] = hi
        row["paper_raw_toppt"] = ref.get("raw_toppt", float("nan"))
        row["paper_robust_toppt"] = ref.get("robust_toppt", float("nan"))
        comb_rows.append(row)
    pd.DataFrame(comb_rows).to_csv(os.path.join(out_dir, "summary_table1.csv"), index=False)

    report = format_analysis_report(df, suite_name)
    with open(os.path.join(out_dir, "analysis_report.txt"), "w") as f:
        f.write(report + "\n")
    print("\n" + report, flush=True)

    _, anchors, delta_N = build_grid(m=m, tau=tau, N=N, grid_mode=grid_mode)
    cfg = {
        "suite": suite_name,
        "signals": sig_list,
        "noise_settings": BOUNDED_NOISE_SETTINGS,
        "seeds": n_seeds,
        "m": m,
        "Xi": XI_TRUE,
        "tau": tau,
        "N": N,
        "n_anchors": int(len(anchors)),
        "delta_N": delta_N,
        "b": b,
        "B": B,
        "alpha": alpha,
        "grid_mode": grid_mode,
        "trunc_scale_factor": trunc_scale,
        "n_perm": n_perm,
        "base_seed": base_seed,
        "elapsed_seconds": elapsed,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "ripser": ripser_pkg.__version__,
            "astropy": astropy.__version__,
            "pandas": pd.__version__,
        },
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end reproduction of TopPT (arXiv:2512.06324v4) Table 1.")
    parser.add_argument("--out-dir", type=str, default="repro_outputs")
    parser.add_argument("--seeds", type=int, default=100, help="Seeds per noise setting for primary Table 1 run")
    parser.add_argument("--ablation-seeds", type=int, default=50, help="Seeds per noise setting for ablations")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--quick", action="store_true", help="Fast 2-seed smoke verification across all suites")
    parser.add_argument("--skip-ablations", action="store_true", help="Run only the primary Table 1 suite")
    args = parser.parse_args()

    seeds_main = 2 if args.quick else args.seeds
    seeds_abl = 2 if args.quick else args.ablation_seeds

    os.makedirs(args.out_dir, exist_ok=True)
    stability_report = verify_vr_stability_constant()
    print(stability_report, flush=True)
    with open(os.path.join(args.out_dir, "vr_stability_check.txt"), "w") as f:
        f.write(stability_report + "\n")

    run_suite(
        suite_name="Table 1 Primary (ep_false, 6 signals x 7 bounded-error settings)",
        sig_list=TABLE1_SIGNALS,
        n_seeds=seeds_main,
        grid_mode="ep_false",
        out_dir=os.path.join(args.out_dir, "table1_ep_false"),
        workers=args.workers,
    )

    if not args.skip_ablations:
        run_suite(
            suite_name="Ablation: Grid Aliasing (ep_true, periodic f1 & f2)",
            sig_list=PERIODIC_SIGNALS,
            n_seeds=seeds_abl,
            grid_mode="ep_true",
            out_dir=os.path.join(args.out_dir, "ablation_ep_true"),
            workers=args.workers,
        )
        run_suite(
            suite_name="Out-of-Table Calibration: Appendix Table 3 Stress Signals (g1 & g2)",
            sig_list=STRESS_SIGNALS,
            n_seeds=seeds_abl,
            grid_mode="ep_false",
            out_dir=os.path.join(args.out_dir, "calibration_stress"),
            workers=args.workers,
        )

    print(f"\nAll reproduction suites completed. Outputs saved under: {args.out_dir}/", flush=True)


if __name__ == "__main__":
    main()
