"""Shared statistics. Units: percentages for proportions, joules for energy."""
import numpy as np
from scipy import stats


def wilson(k, n, z=1.959963984540054):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def mean_ci(x):
    """Mean and 95% t half-width over independent units (seeds)."""
    x = np.asarray(x, float)
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def paired(a, b):
    """Mean paired difference a - b, 95% t half-width, paired t p-value."""
    d = np.asarray(a, float) - np.asarray(b, float)
    m, h = mean_ci(d)
    p = 1.0 if np.allclose(d, d[0]) and np.isclose(d[0], 0) else stats.ttest_1samp(d, 0).pvalue
    return m, h, p


def mcnemar(a, b):
    """Exact McNemar test on paired binary outcomes; returns (only a, only b, p)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    return n10, n01, (stats.binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0)


def holm(ps):
    ps = np.asarray(ps, float)
    order, out, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        out[i] = min(1.0, run)
    return out
