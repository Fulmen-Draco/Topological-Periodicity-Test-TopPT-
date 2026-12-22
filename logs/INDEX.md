# Run Logs Index

Full, unedited stdout/stderr output of every experimental and diagnostic run, including the aborted/terminated early run (`02_diag_25seed_ep_true_ABORTED_exit143_ca48e6ee.log`).

| # | Log File | What Ran | Exit Code | Notes |
| :-: | :--- | :--- | :-: | :--- |
| 01 | `01_diag_scale_check_9b63ed04.log` | 1-seed persistence & radius diagnostic across `f1, f2, g1, g2, h1, h4` | `0` | First identified the Diameter vs. Radius VR factor-of-2 mismatch |
| 02 | `02_diag_25seed_ep_true_ABORTED_exit143_ca48e6ee.log` | 25-seed single-core diagnostic on `ep_true` (`f1, f2, g1, g2`) | **`143` (killed/aborted)** | Completed `f1` (`rob=0.697`) and `f2` (`rob=0.194`) in >300s; terminated via SIGTERM to profile and parallelize |
| 03 | `03_diag_f2_quantiles_be086d7a.log` | Timing profile & `f2` Hausdorff quantile / nearest-neighbor inspection | `0` | Revealed 5-period phase clumping (`NN1..5 <= 0.093`, `NN6 = 0.678`) on `ep_true` |
| 04 | `04_diag_grid_comparison_24afa06f.log` | Comparison of `ep_true`, `ep_false`, `N=401`, and random uniform grids | `0` | Identified `ep_false` (`s[335] + m*tau == s[399]`) and ruled out random uniform timestamps (`2*c_err > 11` at σ = 0) |
| 05 | `05_diag_30seed_ep_false_d6e71796.log` | 30-seed 2-core diagnostic on `ep_false` (`f1, f2, g1, g2`) | `0` | Confirmed simultaneous match on all four signals (`f1, f2, g1, g2`) |
| 06 | `06_diag_baselines_check_8b504538.log` | Verification of GLS (`astropy`), exact Fisher *g*, and permutation baselines | `0` | Confirmed *p* < 10<sup>−60</sup> for GLS/Fisher *g* and *p* = 0.005 for permutation on all 6 signals |
| 07 | `07_smoke_test_5seed_08df4b88.log` | 5-seed full-pipeline smoke test (`table1`, 210 replicates, 72.4s) | `0` | Calibrated exact runtime (~24 min for 100 seeds) and verified schemas |
| 08 | `08_verify_theory_and_smoke_analyze_e06fc7e4.log` | Numerical stability-constant verification (`d_B/d_H`) + smoke analysis | `0` | Verified raw `ripser` gives *d*<sub>B</sub> / *d*<sub>H</sub> = 1.782 > 1 while `ripser/2` gives 0.891 ≤ 1 |
| 09 | `09_full_table1_100seed_ep_false_7fe2ed4d.log` | **Primary full-scale Table 1 run** (6 signals × 7 settings × 100 seeds = 4,200 replicates, 1,427.2s) | `0` | Main paper-scale reproduction |
| 10 | `10_full_table1_analyze_048c81ab.log` | Full statistical analysis (Wilson CIs, per-noise counts, paired McNemar) on 4,200 replicates | `0` | Produced `results/table1_ep_false/analysis_report.txt` |
| 11 | `11_ablation_ep_true_and_stress_cf244ba3.log` | 50-seed `ep_true` grid ablation (`f1, f2`, 398.0s) + 50-seed Appendix Table 3 calibration (`g1, g2`, 337.3s) | `0` | Quantified grid aliasing and authenticated Diameter VR convention on Table 3 |
| 12 | `12_single_script_quick_check_fcb7182e.log` | End-to-end verification of standalone `reproduce.py --quick` | `0` | Verified single-script reproducibility from start to finish |
