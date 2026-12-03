"""Metrics used by the audit. NumPy only; every function is small enough to check by hand."""

from __future__ import annotations

import numpy as np


def auc(y_true, score) -> float:
    """Area under the ROC curve via the rank-sum (Mann-Whitney) identity, ties averaged."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    n1 = int(y.sum())
    n0 = int(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ks(y_true, score) -> float:
    """Kolmogorov-Smirnov separation between the score distributions of the two classes."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    grid = np.unique(s)
    c1 = np.searchsorted(np.sort(s[y == 1]), grid, side="right") / max(int(y.sum()), 1)
    c0 = np.searchsorted(np.sort(s[y == 0]), grid, side="right") / max(int((1 - y).sum()), 1)
    return float(np.max(np.abs(c1 - c0)))


def recall(y_true, flagged) -> float:
    """Share of actual positives (defaults / losses) that the decision flagged."""
    y = np.asarray(y_true).astype(int)
    f = np.asarray(flagged).astype(int)
    pos = y.sum()
    return float((f[y == 1]).sum() / pos) if pos else float("nan")


def expected_calibration_error(y_true, prob, bins: int = 10) -> float:
    """ECE with equal-frequency bins: weighted mean |observed rate - mean predicted|."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(prob, dtype=float)
    if len(y) == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    total = 0.0
    for chunk in np.array_split(order, min(bins, len(y))):
        if len(chunk):
            total += len(chunk) * abs(y[chunk].mean() - p[chunk].mean())
    return float(total / len(y))


def calibration_ratio(y_true, prob) -> float:
    """Observed events / expected events. 1.0 is perfectly calibrated in the large."""
    expected = float(np.sum(prob))
    return float(np.sum(y_true) / expected) if expected > 0 else float("nan")


def psi(reference, comparison, bins: int = 10) -> float:
    """Population Stability Index of ``comparison`` against ``reference``.

    Bin edges are the reference deciles. Empty cells are floored at 1e-4 so the
    index stays finite. Common reading: < 0.10 stable, 0.10-0.25 moderate
    shift, > 0.25 significant shift.
    """
    r = np.asarray(reference, dtype=float)
    c = np.asarray(comparison, dtype=float)
    if len(r) == 0 or len(c) == 0:
        return float("nan")
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)[1:-1]))
    pr = np.bincount(np.searchsorted(edges, r, side="right"), minlength=len(edges) + 1) / len(r)
    pc = np.bincount(np.searchsorted(edges, c, side="right"), minlength=len(edges) + 1) / len(c)
    pr = np.clip(pr, 1e-4, None)
    pc = np.clip(pc, 1e-4, None)
    return float(np.sum((pc - pr) * np.log(pc / pr)))


def adverse_impact_ratio(rate_group: float, rate_reference: float) -> float:
    """Favourable-outcome rate of a group divided by that of the reference group."""
    return float(rate_group / rate_reference) if rate_reference > 0 else float("nan")


def standardized_mean_difference(a, b) -> float:
    """(mean(a) - mean(b)) / pooled standard deviation."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0


def two_proportion_z(x1: int, n1: int, x2: int, n2: int) -> float:
    """z statistic for the difference between two proportions (pooled variance)."""
    if n1 == 0 or n2 == 0:
        return float("nan")
    p = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return float((x1 / n1 - x2 / n2) / se) if se > 0 else 0.0
