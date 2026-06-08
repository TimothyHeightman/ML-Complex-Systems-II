"""
stats_tests.py  --  standardised statistical referees for the practical session
==============================================================================

Three functions you can drop plain numpy arrays into and get a number back.
No global state, no side effects -- wire your own experiment straight in.

    welch_t_test(sample_a, sample_b)  -> WelchResult(mean_a, mean_b, diff, t, dof, p_value)
        Is design A's metric distribution different from design B's, when the
        two have different variances? Feed it one number per random seed.

    gelman_rubin(chains)              -> float   (the R-hat / Rubin metric)
        Do several independent runs agree? R-hat ~ 1 means yes (reproducible /
        converged); R-hat >> 1 means they disagree.

    tail_window_mean(trace, window)   -> float
        Collapse a noisy training trace into one number by averaging its tail
        (used to denoise the fixed-LR "bounce" before comparing designs).
"""

from collections import namedtuple

import numpy as np
from scipy.stats import t as student_t


WelchResult = namedtuple(
    "WelchResult", ["mean_a", "mean_b", "diff", "t", "dof", "p_value"]
)


def welch_t_test(sample_a, sample_b):
    """
    Welch's two-sample t-test (does NOT assume equal variances).

    sample_a, sample_b : 1-D arrays of independent measurements -- e.g. one
        final-metric value per random seed for design A and design B.

    Returns a WelchResult. `p_value` is two-sided: small p means the two means
    are unlikely to be equal. Compare `mean_a` vs `mean_b` to see the direction.
    """
    a = np.asarray(sample_a, dtype=float)
    b = np.asarray(sample_b, dtype=float)
    na, nb = a.size, b.size
    mean_a, mean_b = a.mean(), b.mean()
    var_a, var_b = a.var(ddof=1), b.var(ddof=1)   # unbiased sample variances

    se = np.sqrt(var_a / na + var_b / nb)          # standard error of the difference
    t_stat = (mean_a - mean_b) / se

    # Welch-Satterthwaite effective degrees of freedom
    dof = (var_a / na + var_b / nb) ** 2 / (
        (var_a / na) ** 2 / (na - 1) + (var_b / nb) ** 2 / (nb - 1)
    )

    p_value = 2.0 * float(student_t.sf(abs(t_stat), dof))   # two-sided
    return WelchResult(float(mean_a), float(mean_b), float(mean_a - mean_b),
                       float(t_stat), float(dof), p_value)


def gelman_rubin(chains):
    """
    Gelman-Rubin potential scale reduction factor, R-hat.

    chains : 2-D array of shape (n_chains, n_samples) -- one row per independent
        run (here, one row per random seed; the columns are that run's tail
        window of the metric).

    Compares between-run variance to within-run variance. R-hat ~ 1.0 means the
    runs are statistically indistinguishable (seed-safe / converged); a value
    noticeably above 1 means the outcome depends on which seed you got.
    """
    x = np.asarray(chains, dtype=float)
    m, n = x.shape                       # m chains (runs), n samples each

    chain_means = x.mean(axis=1)
    chain_vars = x.var(axis=1, ddof=1)
    grand_mean = chain_means.mean()

    between = n / (m - 1) * np.sum((chain_means - grand_mean) ** 2)   # B
    within = chain_vars.mean()                                       # W
    var_hat = (n - 1) / n * within + between / n                     # pooled estimate
    return float(np.sqrt(var_hat / within))


def tail_window_mean(trace, window=100):
    """Mean of the last `window` entries -- one number summarising a noisy trace."""
    a = np.asarray(trace, dtype=float)
    return float(a[-window:].mean())


# --------------------------------------------------------------------------
# Stationarity: "has training actually converged, or is it still drifting?"
# (Chapter 2, Box 2.14 -- the MCMC tests applied to an SGD/VMC trajectory)
# --------------------------------------------------------------------------
def _integrated_autocorr_time(x):
    """tau = 1 + 2 sum_k rho_k, truncated at the first non-positive rho (Geyer).

    A run of N correlated steps carries only ~ N / tau independent observations.
    Used to deflate sample sizes before any stationarity test.
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = x.size
    var = np.dot(x, x) / n
    if var == 0.0:
        return 1.0
    tau, k = 1.0, 1
    while k < n:
        rho = np.dot(x[:-k], x[k:]) / (n * var)
        if rho <= 0.0:
            break
        tau += 2.0 * rho
        k += 1
    return float(max(tau, 1.0))


def effective_sample_size(trace):
    """Number of *independent* observations in a correlated trace: N / tau."""
    a = np.asarray(trace, dtype=float)
    return float(a.size / _integrated_autocorr_time(a))


def geweke_z(trace):
    """Geweke split test for stationarity of a single trajectory.

    Split the (already transient-trimmed) trace into two non-overlapping halves.
    If training has settled, both halves sample the SAME stationary distribution,
    so their means agree to within the (autocorrelation-corrected) noise:

        z = (mean_early - mean_late) / sqrt(var_early/neff_early + var_late/neff_late)

    Returns the z-score. Under stationarity |z| is order 1; |z| >~ 3 is strong
    evidence the loss is still drifting (not converged).
    """
    a = np.asarray(trace, dtype=float)
    half = a.size // 2
    out = []
    for seg in (a[:half], a[half:]):
        m = seg.mean()
        v = seg.var(ddof=1)
        neff = seg.size / _integrated_autocorr_time(seg)
        out.append((m, v, neff))
    (m1, v1, n1), (m2, v2, n2) = out
    return float((m1 - m2) / np.sqrt(v1 / n1 + v2 / n2))


HWResult = namedtuple("HWResult", ["slope", "t", "p_value", "tau", "neff"])


def heidelberger_welch_slope(trace):
    """Heidelberger-Welch slope test for stationarity of a single trajectory.

    Fit a straight line  x_t ~ a + b*t  to the (transient-trimmed) trace and ask
    whether the slope b is significantly different from zero, with the standard
    error inflated by the autocorrelation time (so correlated steps are not
    double-counted). One slope test covers the whole tail at once.

    Returns HWResult(slope, t, p_value, tau, neff). A small two-sided p_value
    (slope significantly non-zero) means the trace is still trending -> NOT
    stationary; extend the run or shrink the window. Inspect `slope` for the
    direction (negative = still improving).
    """
    y = np.asarray(trace, dtype=float)
    n = y.size
    t = np.arange(n, dtype=float)
    tc = t - t.mean()
    b = np.dot(tc, y - y.mean()) / np.dot(tc, tc)        # OLS slope
    a = y.mean() - b * t.mean()
    resid = y - (a + b * t)
    s2 = np.dot(resid, resid) / (n - 2)
    se_ols = np.sqrt(s2 / np.dot(tc, tc))
    tau = _integrated_autocorr_time(resid)
    se = se_ols * np.sqrt(tau)                            # autocorrelation inflation
    t_stat = b / se
    neff = n / tau
    dof = max(neff - 2.0, 1.0)
    p_value = 2.0 * float(student_t.sf(abs(t_stat), dof))
    return HWResult(float(b), float(t_stat), p_value, float(tau), float(neff))
