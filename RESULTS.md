# Results: Paper vs. Independent Reproduction

Paper: *Topological Periodicity Test (TopPT) via Confidence Bound of Time-Delay Embeddings* (NeurIPS 2026, arXiv:2512.06324v4), Table 1.

## 1. Combined Table 1 Matrix (Full Scale: 6 Signals × 7 Bounded-Error Settings × 100 Seeds = 4,200 Paired Replicates)

Rates are equal-weight averages over the 7 bounded-error settings (`none`, `uniform` at σ ∈ {0.02, 0.05, 0.10}, `trunc_gauss` at σ ∈ {0.02, 0.05, 0.10}), with 95% Wilson CIs on exact counts out of 700 (`results/table1_ep_false/raw_results.csv`).

| Signal | Ground-Truth Role | Paper Raw / Rob | **Ours: Raw (Diam VR)** | **Ours: Rob (Diam VR)** | **Ours: Raw (Rad VR, Def. B.2)** | **Ours: Rob (Rad VR, Def. B.2)** | Paper Baselines (GLS / Fisher *g* / Perm) | Ours Baselines (GLS / Fisher *g* / Perm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *f*<sub>1</sub> | periodic (detection) | `1.000` / `0.699` | **1.000** (700/700) `[0.995, 1.000]` | **0.714** (500/700) `[0.680, 0.747]` | **0.867** (607/700) `[0.840, 0.890]` | **0.143** (100/700) `[0.119, 0.171]` | `1.000` / `1.000` / `1.000` | `1.000` / `1.000` / `1.000` |
| *f*<sub>2</sub> | periodic (detection) | `1.000` / `0.457` | **1.000** (700/700) `[0.995, 1.000]` | **0.429** (300/700) `[0.392, 0.466]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | `1.000` / `1.000` / `1.000` | `1.000` / `1.000` / `1.000` |
| *h*<sub>1</sub> | clean null (false rej.) | `0.000` / `0.000` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | `1.000` / `1.000` / `1.000` | `1.000` / `1.000` / `1.000` |
| *h*<sub>2</sub> | clean null (false rej.) | `0.000` / `0.000` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | `1.000` / `1.000` / `1.000` | `1.000` / `1.000` / `1.000` |
| *h*<sub>3</sub> | clean null (false rej.) | `0.000` / `0.000` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | `1.000` / `1.000` / `1.000` | `1.000` / `1.000` / `1.000` |
| *h*<sub>4</sub> | clean null (false rej.) | `0.000` / `0.000` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | `1.000` / `1.000` / `1.000` | `1.000` / `1.000` / `1.000` |

## 2. Per-Noise-Setting Breakdown (*f*<sub>1</sub>, *f*<sub>2</sub>; *n* = 100 seeds/setting)

For *h*<sub>1</sub>–*h*<sub>4</sub>, TopPT rejected `0/100` in every noise setting under all VR conventions, while GLS, Fisher *g*, and permutation rejected `100/100` in every setting (see `results/table1_ep_false/summary_by_noise.csv`).

| Signal | Noise Setting | Raw (Diam) | Robust (Diam) | Raw (Rad) | Robust (Rad) | Mean *p*<sub>diam</sub> | Mean 2*ĉ*<sub>α</sub> | Mean 2*ĉ*<sub>α</sub><sup>err</sup> |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *f*<sub>1</sub> | `none(0.00)` | 100/100 | 100/100 | 100/100 | 100/100 | 5.325 | 2.227 | 2.377 |
| *f*<sub>1</sub> | `uniform(0.02)` | 100/100 | 100/100 | 100/100 | 0/100 | 5.258 | 2.253 | 3.320 |
| *f*<sub>1</sub> | `uniform(0.05)` | 100/100 | 100/100 | 100/100 | 0/100 | 5.126 | 2.301 | 4.742 |
| *f*<sub>1</sub> | `uniform(0.10)` | 100/100 | 0/100 | 10/100 | 0/100 | 4.919 | 2.547 | 7.280 |
| *f*<sub>1</sub> | `trunc_gauss(0.02)` | 100/100 | 100/100 | 100/100 | 0/100 | 5.275 | 2.241 | 3.308 |
| *f*<sub>1</sub> | `trunc_gauss(0.05)` | 100/100 | 100/100 | 100/100 | 0/100 | 5.175 | 2.275 | 4.717 |
| *f*<sub>1</sub> | `trunc_gauss(0.10)` | 100/100 | 0/100 | 97/100 | 0/100 | 5.014 | 2.410 | 7.143 |
| *f*<sub>2</sub> | `none(0.00)` | 100/100 | 100/100 | 0/100 | 0/100 | 7.183 | 4.962 | 5.243 |
| *f*<sub>2</sub> | `uniform(0.02)` | 100/100 | 100/100 | 0/100 | 0/100 | 7.132 | 4.962 | 6.159 |
| *f*<sub>2</sub> | `uniform(0.05)` | 100/100 | 0/100 | 0/100 | 0/100 | 7.019 | 5.000 | 7.572 |
| *f*<sub>2</sub> | `uniform(0.10)` | 100/100 | 0/100 | 0/100 | 0/100 | 6.804 | 5.083 | 9.946 |
| *f*<sub>2</sub> | `trunc_gauss(0.02)` | 100/100 | 100/100 | 0/100 | 0/100 | 7.147 | 4.924 | 6.121 |
| *f*<sub>2</sub> | `trunc_gauss(0.05)` | 100/100 | 0/100 | 0/100 | 0/100 | 7.064 | 4.965 | 7.536 |
| *f*<sub>2</sub> | `trunc_gauss(0.10)` | 100/100 | 0/100 | 0/100 | 0/100 | 6.899 | 5.023 | 9.886 |

## 3. Paired-Arm Comparisons (Retaining Seed-Level Correlation)

| Paired Comparison | Signal | Paired Δ (Stratified SE) | Discordant (*n*<sub>10</sub>, *n*<sub>01</sub>) | Exact McNemar *p* |
| :--- | :--- | :---: | :---: | :---: |
| `Raw(Diam) - Robust(Diam)` | *f*<sub>1</sub> | `+0.2857` (SE `0.0000`) | `(200, 0)` | 1.25 × 10<sup>−60</sup> |
| `Raw(Diam) - Robust(Diam)` | *f*<sub>2</sub> | `+0.5714` (SE `0.0000`) | `(400, 0)` | 7.75 × 10<sup>−121</sup> |
| `Raw(Diam) - Raw(Rad)` | *f*<sub>1</sub> | `+0.1329` (SE `0.0050`, 95% CI `[+0.123, +0.143]`) | `(93, 0)` | 2.02 × 10<sup>−28</sup> |
| `Raw(Diam) - Raw(Rad)` | *f*<sub>2</sub> | `+1.0000` (SE `0.0000`) | `(700, 0)` | 3.80 × 10<sup>−211</sup> |
| `Robust(Diam) - Robust(Rad)` | *f*<sub>1</sub> | `+0.5714` (SE `0.0000`) | `(400, 0)` | 7.75 × 10<sup>−121</sup> |
| `Robust(Diam) - Robust(Rad)` | *f*<sub>2</sub> | `+0.4286` (SE `0.0000`) | `(300, 0)` | 9.82 × 10<sup>−91</sup> |
| `GLS - Raw(Diam)` | *h*<sub>1</sub>–*h*<sub>4</sub> (each) | `+1.0000` (SE `0.0000`) | `(700, 0)` | 3.80 × 10<sup>−211</sup> |

## 4. Sensitivity Ablation & Out-of-Table Calibration (50 Seeds = 350 Replicates/Signal)

- **Grid-endpoint aliasing (`endpoint=True` vs `endpoint=False`, `results/ablation_ep_true/`):**
  - *f*<sub>1</sub>: Raw(Diam) `1.000`, Robust(Diam) `0.709` `[0.659, 0.754]` (vs `0.714` on `ep_false`); Raw(Rad) `0.600`, Robust(Rad) `0.017`.
  - *f*<sub>2</sub>: Raw(Diam) `1.000`, Robust(Diam) `0.194` `[0.156, 0.239]` (drops sharply from `0.429` due to Ξ / δ<sub>*N*</sub> = 67.032 phase clumping); Raw(Rad) `0.031`, Robust(Rad) `0.000`.
- **Out-of-table Appendix Table 3 calibration (*g*<sub>1</sub>, *g*<sub>2</sub>, `results/calibration_stress/`, strictly excluded from Table 1 clean nulls):**
  - *g*<sub>1</sub> (paper `0.791` / `0.137`): Raw(Diam) `0.737` `[0.689, 0.781]`, Robust(Diam) `0.129` `[0.097, 0.168]`; Raw(Rad) `0.000`, Robust(Rad) `0.000`.
  - *g*<sub>2</sub> (paper `1.000` / `0.714`): Raw(Diam) `1.000` `[0.989, 1.000]`, Robust(Diam) `0.714` `[0.665, 0.759]`; Raw(Rad) `1.000`, Robust(Rad) `0.143`.
- **VR stability-constant proof (`logs/08_verify_theory_and_smoke_analyze_e06fc7e4.log`):** On a regular 20-gon (*R* = 1.0 vs *R* = 1.2, exact *d*<sub>H</sub> = 0.2), raw `ripser` gives *d*<sub>B</sub> = 0.356403 (*d*<sub>B</sub> / *d*<sub>H</sub> = 1.782 > 1), whereas `ripser / 2` gives *d*<sub>B</sub> = 0.178201 (*d*<sub>B</sub> / *d*<sub>H</sub> = 0.891 ≤ 1).
