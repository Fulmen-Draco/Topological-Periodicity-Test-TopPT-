"""CLI runner to reproduce Table 1 (and optional sensitivity/stress checks) of
'Topological Periodicity Test (TopPT) via Confidence Bound of Time-Delay Embeddings'
(arXiv:2512.06324v4).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import platform
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy
import ripser as ripser_pkg
import astropy
from scipy.spatial.distance import cdist

from signals import (
    BOUNDED_NOISE_SETTINGS,
    PAPER_TABLE1,
    PAPER_TABLE3,
    SIGNALS,
    STRESS_SIGNALS,
    TABLE1_SIGNALS,
    XI_TRUE,
    estimate_L_int,
    sample_bounded_noise,
)
from toppt import build_delay_cloud, build_grid, compute_vr_h1, run_toppt_from_distance
from baselines import run_all_baselines


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """95% Wilson score confidence interval for binomial proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def run_signal_setting(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Run all seeds for one (signal, noise_type, sigma) cell."""
    sig_name: str = task["signal"]
    noise_type: str = task["noise_type"]
    sigma: float = task["sigma"]
    n_seeds: int = task["n_seeds"]
    m: int = task["m"]
    tau: float = task["tau"]
    N: int = task["N"]
    b: int = task["b"]
    B: int = task["B"]
    alpha: float = task["alpha"]
    grid_mode: str = task["grid_mode"]
    trunc_scale_factor: float = task["trunc_scale_factor"]
    n_perm: int = task["n_perm"]
    base_seed: int = task["base_seed"]
    cell_index: int = task["cell_index"]

    fn, sig_class = SIGNALS[sig_name]
    s, anchors, delta_N = build_grid(m=m, tau=tau, N=N, grid_mode=grid_mode)
    t_end = 2.0 * np.pi + m * tau
    L_int = estimate_L_int(fn, 0.0, t_end, n_dense=20001)
    y_clean = fn(s)

    # For noiseless setting, delay cloud, distance matrix, and H1 persistence diagram are invariant across seeds
    D_clean = None
    dgm1_clean = None
    if noise_type == "none" or sigma == 0.0:
        X_clean = build_delay_cloud(s, y_clean, anchors, m=m, tau=tau)
        D_clean = cdist(X_clean, X_clean, metric="euclidean")
        dgm1_clean = compute_vr_h1(D_clean)

    rows: List[Dict[str, Any]] = []
    for seed in range(n_seeds):
        ss = np.random.SeedSequence([base_seed, cell_index, seed])
        child_noise, child_sub, child_perm = ss.spawn(3)
        rng_noise = np.random.default_rng(child_noise)
        rng_sub = np.random.default_rng(child_sub)
        rng_perm = np.random.default_rng(child_perm)

        if D_clean is not None and dgm1_clean is not None:
            y = y_clean
            D = D_clean
            dgm1 = dgm1_clean
        else:
            noise = sample_bounded_noise(
                noise_type=noise_type,
                sigma=sigma,
                size=N,
                rng=rng_noise,
                trunc_scale_factor=trunc_scale_factor,
            )
            y = y_clean + noise
            X = build_delay_cloud(s, y, anchors, m=m, tau=tau)
            D = cdist(X, X, metric="euclidean")
            dgm1 = compute_vr_h1(D)

        toppt_res = run_toppt_from_distance(
            D=D,
            dgm1=dgm1,
            m=m,
            b=b,
            B=B,
            alpha=alpha,
            sigma=sigma,
            L_int=L_int,
            delta_N=delta_N,
            rng=rng_sub,
        )
        base_res = run_all_baselines(t=s, y=y, alpha=alpha, rng=rng_perm, n_perm=n_perm)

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
                "c_hat": toppt_res.c_hat,
                "zeta": toppt_res.zeta,
                "c_err": toppt_res.c_err,
                "max_pers_diam": toppt_res.max_pers_diam,
                "best_birth_diam": toppt_res.best_birth_diam,
                "best_death_diam": toppt_res.best_death_diam,
                "n_h1_points": toppt_res.n_h1_points,
                "raw_toppt_diam": toppt_res.raw_reject_diam,
                "robust_toppt_diam": toppt_res.robust_reject_diam,
                "raw_toppt_rad": toppt_res.raw_reject_rad,
                "robust_toppt_rad": toppt_res.robust_reject_rad,
                "gls": base_res.gls_reject,
                "gls_max_power": base_res.gls_max_power,
                "gls_fap": base_res.gls_fap,
                "fisher_g": base_res.fisher_reject,
                "fisher_g_stat": base_res.fisher_g,
                "fisher_p": base_res.fisher_p,
                "perm": base_res.perm_reject,
                "perm_p": base_res.perm_p,
            }
        )
    return rows


def summarize_results(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Produce grouped-by-noise summary and combined Table-1-style summary with uncertainty quantification."""
    methods = [
        "raw_toppt_diam",
        "robust_toppt_diam",
        "raw_toppt_rad",
        "robust_toppt_rad",
        "gls",
        "fisher_g",
        "perm",
    ]

    # 1. Grouped by (signal, class, noise_type, sigma)
    grp_rows = []
    for (sig, sig_cls, ntype, sigma), sub in df.groupby(["signal", "class", "noise_type", "sigma"], sort=False):
        n_rep = len(sub)
        row: Dict[str, Any] = {
            "signal": sig,
            "class": sig_cls,
            "noise_type": ntype,
            "sigma": sigma,
            "n_replicates": n_rep,
            "mean_c_hat": float(sub["c_hat"].mean()),
            "mean_c_err": float(sub["c_err"].mean()),
            "mean_max_pers_diam": float(sub["max_pers_diam"].mean()),
        }
        for col in methods:
            k = int(sub[col].sum())
            lo, hi = wilson_ci(k, n_rep)
            row[f"{col}_count"] = k
            row[f"{col}_rate"] = k / n_rep
            row[f"{col}_ci_lo"] = lo
            row[f"{col}_ci_hi"] = hi
        # Paired raw vs robust (diameter) within this noise setting
        diff_diam = sub["raw_toppt_diam"].to_numpy() - sub["robust_toppt_diam"].to_numpy()
        row["paired_raw_minus_rob_diam_mean"] = float(diff_diam.mean())
        row["paired_raw_minus_rob_diam_se"] = float(diff_diam.std(ddof=1) / np.sqrt(n_rep)) if n_rep > 1 else 0.0
        grp_rows.append(row)
    df_by_noise = pd.DataFrame(grp_rows)

    # 2. Combined across the 7 bounded-error settings (equal weight per noise setting, matching Table 1)
    comb_rows = []
    for (sig, sig_cls), sub in df.groupby(["signal", "class"], sort=False):
        sub_grp = df_by_noise[df_by_noise["signal"] == sig]
        n_settings = len(sub_grp)
        n_total = len(sub)
        row = {
            "signal": sig,
            "class": sig_cls,
            "n_settings": n_settings,
            "n_total": n_total,
        }
        paper_ref = PAPER_TABLE1.get(sig, PAPER_TABLE3.get(sig, {}))
        for col in methods:
            k_tot = int(sub[col].sum())
            # Exact stratified mean and stratified variance across independent settings
            setting_rates = sub_grp[f"{col}_rate"].to_numpy()
            setting_ns = sub_grp["n_replicates"].to_numpy()
            mean_rate = float(np.mean(setting_rates))
            # Variance of average of M independent binomial proportions: (1/M^2) sum p_i(1-p_i)/n_i
            strat_var = float(np.sum(setting_rates * (1.0 - setting_rates) / setting_ns) / (n_settings ** 2))
            strat_se = float(np.sqrt(strat_var))
            lo_w, hi_w = wilson_ci(k_tot, n_total)
            row[f"{col}_count"] = k_tot
            row[f"{col}_rate"] = mean_rate
            row[f"{col}_strat_se"] = strat_se
            row[f"{col}_wilson_lo"] = lo_w
            row[f"{col}_wilson_hi"] = hi_w
        # Paired raw vs robust across all replicates (stratified SE of paired difference)
        paired_means = sub_grp["paired_raw_minus_rob_diam_mean"].to_numpy()
        paired_ses = sub_grp["paired_raw_minus_rob_diam_se"].to_numpy()
        row["paired_raw_minus_rob_diam"] = float(np.mean(paired_means))
        row["paired_raw_minus_rob_diam_se"] = float(np.sqrt(np.sum(paired_ses ** 2) / (n_settings ** 2)))
        # Discordance counts (n10: raw=1, rob=0; n01: raw=0, rob=1)
        row["diam_n10_raw1_rob0"] = int(((sub["raw_toppt_diam"] == 1) & (sub["robust_toppt_diam"] == 0)).sum())
        row["diam_n01_raw0_rob1"] = int(((sub["raw_toppt_diam"] == 0) & (sub["robust_toppt_diam"] == 1)).sum())
        # Paper reference columns
        row["paper_raw_toppt"] = paper_ref.get("raw_toppt", float("nan"))
        row["paper_robust_toppt"] = paper_ref.get("robust_toppt", float("nan"))
        row["paper_gls"] = paper_ref.get("gls", float("nan"))
        row["paper_fisher_g"] = paper_ref.get("fisher_g", float("nan"))
        row["paper_perm"] = paper_ref.get("perm", float("nan"))
        comb_rows.append(row)
    df_combined = pd.DataFrame(comb_rows)
    return df_by_noise, df_combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce TopPT Table 1 bounded-error synthetic experiment")
    parser.add_argument("--signals", choices=["table1", "stress", "all", "periodic"], default="table1")
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--m", type=int, default=20)
    parser.add_argument("--N", type=int, default=400)
    parser.add_argument("--b", type=int, default=120)
    parser.add_argument("--B", type=int, default=500)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--grid-mode", choices=["ep_false", "ep_true"], default="ep_false")
    parser.add_argument("--trunc-scale", type=float, default=0.5, help="Truncated Gaussian parent std / sigma")
    parser.add_argument("--n-perm", type=int, default=200)
    parser.add_argument("--base-seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out-dir", type=str, default="results/table1_ep_false")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tau = XI_TRUE / (args.m + 1)

    if args.signals == "table1":
        sig_list = TABLE1_SIGNALS
    elif args.signals == "stress":
        sig_list = STRESS_SIGNALS
    elif args.signals == "periodic":
        sig_list = ["f1", "f2"]
    else:
        sig_list = TABLE1_SIGNALS + STRESS_SIGNALS

    tasks: List[Dict[str, Any]] = []
    cell_idx = 0
    for sig_name in sig_list:
        for noise_type, sigma in BOUNDED_NOISE_SETTINGS:
            tasks.append(
                {
                    "signal": sig_name,
                    "noise_type": noise_type,
                    "sigma": sigma,
                    "n_seeds": args.seeds,
                    "m": args.m,
                    "tau": tau,
                    "N": args.N,
                    "b": args.b,
                    "B": args.B,
                    "alpha": args.alpha,
                    "grid_mode": args.grid_mode,
                    "trunc_scale_factor": args.trunc_scale,
                    "n_perm": args.n_perm,
                    "base_seed": args.base_seed,
                    "cell_index": cell_idx,
                }
            )
            cell_idx += 1

    print(
        f"Starting TopPT synthetic reproduction: signals={sig_list}, seeds={args.seeds}, "
        f"grid_mode={args.grid_mode}, trunc_scale={args.trunc_scale}, workers={args.workers}, "
        f"total_cells={len(tasks)}, total_replicates={len(tasks) * args.seeds}",
        flush=True,
    )

    t0 = time.time()
    all_rows: List[Dict[str, Any]] = []
    if args.workers <= 1:
        for i, task in enumerate(tasks, 1):
            t_cell = time.time()
            rows = run_signal_setting(task)
            all_rows.extend(rows)
            print(
                f"[{i:02d}/{len(tasks)}] {task['signal']} {task['noise_type']}({task['sigma']:.2f}): "
                f"done in {time.time()-t_cell:.1f}s (elapsed {time.time()-t0:.1f}s)",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, (task, rows) in enumerate(zip(tasks, ex.map(run_signal_setting, tasks)), 1):
                all_rows.extend(rows)
                print(
                    f"[{i:02d}/{len(tasks)}] {task['signal']} {task['noise_type']}({task['sigma']:.2f}): "
                    f"elapsed {time.time()-t0:.1f}s",
                    flush=True,
                )

    elapsed = time.time() - t0
    df_raw = pd.DataFrame(all_rows)
    df_by_noise, df_combined = summarize_results(df_raw)

    df_raw.to_csv(os.path.join(args.out_dir, "raw_results.csv"), index=False)
    df_by_noise.to_csv(os.path.join(args.out_dir, "summary_by_noise.csv"), index=False)
    df_combined.to_csv(os.path.join(args.out_dir, "summary_table1.csv"), index=False)

    s, anchors, delta_N = build_grid(m=args.m, tau=tau, N=args.N, grid_mode=args.grid_mode)
    config = {
        "signals": sig_list,
        "noise_settings": BOUNDED_NOISE_SETTINGS,
        "seeds": args.seeds,
        "m": args.m,
        "Xi": XI_TRUE,
        "tau": tau,
        "T_end": 2.0 * np.pi + args.m * tau,
        "N": args.N,
        "n_anchors": int(len(anchors)),
        "delta_N": delta_N,
        "b": args.b,
        "B": args.B,
        "alpha": args.alpha,
        "grid_mode": args.grid_mode,
        "trunc_scale_factor": args.trunc_scale,
        "n_perm": args.n_perm,
        "base_seed": args.base_seed,
        "workers": args.workers,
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
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nFinished in {elapsed:.1f}s. Saved outputs to {args.out_dir}/", flush=True)
    cols_show = [
        "signal",
        "class",
        "raw_toppt_diam_rate",
        "robust_toppt_diam_rate",
        "raw_toppt_rad_rate",
        "robust_toppt_rad_rate",
        "gls_rate",
        "fisher_g_rate",
        "perm_rate",
        "paper_raw_toppt",
        "paper_robust_toppt",
    ]
    print("\nCombined Table 1 Summary:")
    print(df_combined[cols_show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
