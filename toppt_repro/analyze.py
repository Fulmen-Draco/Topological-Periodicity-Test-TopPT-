"""Statistical analysis & paired-arm uncertainty quantification for TopPT Table 1 reproduction."""

from __future__ import annotations

import argparse
import os
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from signals import PAPER_TABLE1, PAPER_TABLE3


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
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


def paired_summary(a: np.ndarray, b: np.ndarray, strata: np.ndarray) -> dict:
    """Compute paired difference mean(a - b), stratified SE, discordance counts, and exact McNemar p."""
    unique_strata = np.unique(strata)
    means = []
    vars_ = []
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


def analyze(csv_path: str) -> None:
    df = pd.read_csv(csv_path)
    df["stratum"] = df["noise_type"].astype(str) + "_" + df["sigma"].map(lambda x: f"{x:.2f}")
    print(f"Loaded {len(df)} replicates from {csv_path}")
    print(f"Signals: {list(df['signal'].unique())}, Strata: {list(df['stratum'].unique())}\n")

    print("=" * 105)
    print("1. COMBINED TABLE 1 SUMMARY (EQUAL-WEIGHT AVERAGE OVER 7 BOUNDED-ERROR SETTINGS)")
    print("=" * 105)
    header = (
        f"{'Sig':4s} {'Class':12s} | {'Raw(Diam)':16s} {'Rob(Diam)':16s} | "
        f"{'Raw(Rad)':16s} {'Rob(Rad)':16s} | {'GLS/Fg/Perm':11s} | {'Paper(Raw/Rob)':14s}"
    )
    print(header)
    print("-" * len(header))
    for sig, sub in df.groupby("signal", sort=False):
        cls = sub["class"].iloc[0]
        n = len(sub)
        ref = PAPER_TABLE1.get(sig, PAPER_TABLE3.get(sig, {}))

        def fmt(col: str) -> str:
            k = int(sub[col].sum())
            lo, hi = wilson_ci(k, n)
            return f"{k/n:.3f} [{lo:.3f},{hi:.3f}]"

        g_r = sub["gls"].mean()
        f_r = sub["fisher_g"].mean()
        p_r = sub["perm"].mean()
        pr = ref.get("raw_toppt", float("nan"))
        prb = ref.get("robust_toppt", float("nan"))
        print(
            f"{sig:4s} {cls:12s} | {fmt('raw_toppt_diam'):16s} {fmt('robust_toppt_diam'):16s} | "
            f"{fmt('raw_toppt_rad'):16s} {fmt('robust_toppt_rad'):16s} | "
            f"{g_r:.2f}/{f_r:.2f}/{p_r:.2f} | {pr:.3f} / {prb:.3f}"
        )

    print("\n" + "=" * 105)
    print("2. PER-NOISE-SETTING BREAKDOWN (REJECTION COUNTS / N AND MEAN PERSISTENCE MARGINS)")
    print("=" * 105)
    for sig, sub in df.groupby("signal", sort=False):
        print(f"\n--- {sig} ({sub['class'].iloc[0]}) ---")
        print(
            f"  {'Setting':18s} {'N':>4s} | {'Raw(D)':>7s} {'Rob(D)':>7s} | {'Raw(R)':>7s} {'Rob(R)':>7s} | "
            f"{'GLS':>5s} {'Fg':>5s} {'Prm':>5s} | {'p_diam':>6s} {'2*c_hat':>7s} {'2*c_err':>7s}"
        )
        for (ntype, sigma), g in sub.groupby(["noise_type", "sigma"], sort=False):
            n = len(g)
            print(
                f"  {f'{ntype}({sigma:.2f})':18s} {n:4d} | "
                f"{int(g['raw_toppt_diam'].sum()):3d}/{n:<3d} {int(g['robust_toppt_diam'].sum()):3d}/{n:<3d} | "
                f"{int(g['raw_toppt_rad'].sum()):3d}/{n:<3d} {int(g['robust_toppt_rad'].sum()):3d}/{n:<3d} | "
                f"{g['gls'].mean():5.2f} {g['fisher_g'].mean():5.2f} {g['perm'].mean():5.2f} | "
                f"{g['max_pers_diam'].mean():6.3f} {(2*g['c_hat']).mean():7.3f} {(2*g['c_err']).mean():7.3f}"
            )

    print("\n" + "=" * 105)
    print("3. PAIRED-ARM COMPARISONS (RETAINING SEED-LEVEL PAIRING & STRATIFIED SE)")
    print("=" * 105)
    comparisons = [
        ("Raw(Diam) - Rob(Diam)", "raw_toppt_diam", "robust_toppt_diam"),
        ("Raw(Diam) - Raw(Rad)", "raw_toppt_diam", "raw_toppt_rad"),
        ("Rob(Diam) - Rob(Rad)", "robust_toppt_diam", "robust_toppt_rad"),
        ("GLS - Raw(Diam)", "gls", "raw_toppt_diam"),
    ]
    for label, col_a, col_b in comparisons:
        print(f"\nComparison: {label}")
        for sig, sub in df.groupby("signal", sort=False):
            res = paired_summary(sub[col_a].to_numpy(), sub[col_b].to_numpy(), sub["stratum"].to_numpy())
            print(
                f"  {sig:4s}: diff={res['diff']:+.4f} (SE={res['se']:.4f}, 95% CI [{res['ci_lo']:+.4f}, {res['ci_hi']:+.4f}]) "
                f"| discordance (n10={res['n10']}, n01={res['n01']}), exact McNemar p={res['mcnemar_p']:.3e}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=str)
    args = parser.parse_args()
    analyze(args.csv_path)
