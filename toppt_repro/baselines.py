"""Scalar spectral periodicity baselines:
1. Generalized Lomb-Scargle periodogram (GLS, Zechmeister & Kuerster 2009) via astropy
2. Fisher's exact g-test (Fisher 1929)
3. Permutation max-periodogram test
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from astropy.timeseries import LombScargle
from scipy.special import gammaln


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


def run_gls(t: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, float, int]:
    ls = LombScargle(t, y, fit_mean=True, center_data=True)
    _, power = ls.autopower()
    max_power = float(np.max(power))
    fap = float(ls.false_alarm_probability(max_power))
    return max_power, fap, int(fap <= alpha)


def run_fisher_g(y: np.ndarray, alpha: float) -> tuple[float, float, int]:
    yc = y - np.mean(y)
    fft_vals = np.fft.rfft(yc)
    M = (len(y) - 1) // 2
    I = np.abs(fft_vals[1 : M + 1]) ** 2
    total = float(np.sum(I))
    if total <= 0.0:
        return 0.0, 1.0, 0
    g = float(np.max(I) / total)
    K = int(np.floor(1.0 / g))
    p = 0.0
    for j in range(1, K + 1):
        val = 1.0 - j * g
        if val <= 0.0:
            break
        log_term = gammaln(M + 1) - gammaln(j + 1) - gammaln(M - j + 1) + (M - 1) * np.log(val)
        term = float(np.exp(log_term))
        p += term if (j % 2 == 1) else -term
    p = float(np.clip(p, 0.0, 1.0))
    return g, p, int(p <= alpha)


def run_perm_periodogram(
    y: np.ndarray,
    alpha: float,
    rng: np.random.Generator,
    n_perm: int = 200,
) -> tuple[float, float, int]:
    yc = y - np.mean(y)
    M = (len(y) - 1) // 2
    obs_max = float(np.max(np.abs(np.fft.rfft(yc)[1 : M + 1]) ** 2))
    # Generate n_perm shuffled copies of yc
    perms = np.empty((n_perm, len(yc)), dtype=np.float64)
    for i in range(n_perm):
        perms[i] = rng.permutation(yc)
    perm_max = np.max(np.abs(np.fft.rfft(perms, axis=1)[:, 1 : M + 1]) ** 2, axis=1)
    pval = float((1.0 + np.sum(perm_max >= obs_max)) / (n_perm + 1.0))
    return obs_max, pval, int(pval <= alpha)


def run_all_baselines(
    t: np.ndarray,
    y: np.ndarray,
    alpha: float,
    rng: np.random.Generator,
    n_perm: int = 200,
) -> BaselinesResult:
    gls_p, gls_fap, gls_rej = run_gls(t, y, alpha)
    fg, fg_p, fg_rej = run_fisher_g(y, alpha)
    pm, pm_p, pm_rej = run_perm_periodogram(y, alpha, rng, n_perm=n_perm)
    return BaselinesResult(
        gls_max_power=gls_p,
        gls_fap=gls_fap,
        gls_reject=gls_rej,
        fisher_g=fg,
        fisher_p=fg_p,
        fisher_reject=fg_rej,
        perm_obs_max=pm,
        perm_p=pm_p,
        perm_reject=pm_rej,
    )
