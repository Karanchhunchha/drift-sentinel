"""Pure-Python statistics used by DriftSentinel (standard library only).

Conventions (documented so results are reproducible):
- ``std`` is the *population* standard deviation (divide by N), matching how
  a reference profile describes the whole reference window.
- Quantiles use linear interpolation between closest ranks (the common
  "type 7" definition, same as NumPy's default).
- PSI clips zero proportions to ``epsilon`` before taking logs.
- Jensen-Shannon divergence uses log base 2, so it lies in [0, 1].
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Mapping, Sequence


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean of empty sequence")
    return math.fsum(values) / len(values)


def variance(values: Sequence[float], *, sample: bool = False) -> float:
    if not values:
        raise ValueError("variance of empty sequence")
    if sample and len(values) < 2:
        raise ValueError("sample variance needs at least 2 values")
    mu = mean(values)
    denom = len(values) - 1 if sample else len(values)
    return math.fsum((v - mu) ** 2 for v in values) / denom


def std(values: Sequence[float], *, sample: bool = False) -> float:
    return math.sqrt(variance(values, sample=sample))


def quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile. ``sorted_values`` must be sorted."""
    if not sorted_values:
        raise ValueError("quantile of empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[int(pos)])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def quantiles(values: Sequence[float], qs: Iterable[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {f"p{int(round(q * 100))}": quantile(ordered, q) for q in qs}


def decile_edges(values: Sequence[float], bins: int = 10) -> list[float]:
    """Interior bin edges from reference quantiles (unique, sorted).

    Returns at most ``bins - 1`` edges; duplicates (common for discrete
    columns) are removed, which simply yields fewer, wider bins.
    """
    ordered = sorted(values)
    edges: list[float] = []
    for i in range(1, bins):
        edge = quantile(ordered, i / bins)
        if not edges or edge > edges[-1]:
            edges.append(edge)
    return edges


def bin_proportions(values: Sequence[float], edges: Sequence[float]) -> list[float]:
    """Fraction of ``values`` in each bin defined by interior ``edges``.

    Bins are (-inf, e0], (e0, e1], ..., (e_last, +inf) — i.e. a value equal
    to an edge falls in the lower bin. There are ``len(edges) + 1`` bins.
    """
    if not values:
        return [0.0] * (len(edges) + 1)
    counts = [0] * (len(edges) + 1)
    for v in values:
        idx = 0
        while idx < len(edges) and v > edges[idx]:
            idx += 1
        counts[idx] += 1
    n = len(values)
    return [c / n for c in counts]


def psi(expected: Sequence[float], actual: Sequence[float], *, epsilon: float = 1e-4) -> float:
    """Population Stability Index between two aligned proportion vectors.

    PSI = sum((actual - expected) * ln(actual / expected)).
    Zero proportions are clipped to ``epsilon`` (smoothing) so a bin that
    empties or appears contributes a large-but-finite penalty.
    """
    if len(expected) != len(actual):
        raise ValueError("PSI inputs must have the same number of bins")
    if not expected:
        raise ValueError("PSI inputs must not be empty")
    total = 0.0
    for e, a in zip(expected, actual):
        e = max(e, epsilon)
        a = max(a, epsilon)
        total += (a - e) * math.log(a / e)
    return total


def ks_statistic(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sample Kolmogorov-Smirnov statistic: max |F_a(x) - F_b(x)|."""
    if not a or not b:
        raise ValueError("KS statistic needs two non-empty samples")
    sa, sb = sorted(a), sorted(b)
    i = j = 0
    na, nb = len(sa), len(sb)
    d = 0.0
    while i < na and j < nb:
        if sa[i] <= sb[j]:
            x = sa[i]
            while i < na and sa[i] == x:
                i += 1
            while j < nb and sb[j] == x:
                j += 1
        else:
            x = sb[j]
            while j < nb and sb[j] == x:
                j += 1
        d = max(d, abs(i / na - j / nb))
    return d


def _aligned(p: Mapping[str, float], q: Mapping[str, float]) -> tuple[list[float], list[float]]:
    keys = sorted(set(p) | set(q))
    return [p.get(k, 0.0) for k in keys], [q.get(k, 0.0) for k in keys]


def js_divergence(p: Mapping[str, float] | Sequence[float],
                  q: Mapping[str, float] | Sequence[float]) -> float:
    """Jensen-Shannon divergence (log base 2), in [0, 1].

    Accepts either two aligned proportion sequences or two mappings of
    category -> proportion (aligned over the union of keys). Inputs are
    renormalised to sum to 1, so raw counts also work.
    """
    if isinstance(p, Mapping) and isinstance(q, Mapping):
        pv, qv = _aligned(p, q)  # type: ignore[arg-type]
    elif isinstance(p, Sequence) and isinstance(q, Sequence):
        if len(p) != len(q):
            raise ValueError("JS inputs must have the same length")
        pv, qv = list(p), list(q)  # type: ignore[arg-type]
    else:
        raise TypeError("JS inputs must both be mappings or both be sequences")
    sp, sq = math.fsum(pv), math.fsum(qv)
    if sp <= 0 or sq <= 0:
        raise ValueError("JS inputs must have positive total mass")
    pv = [v / sp for v in pv]
    qv = [v / sq for v in qv]

    def kl(x: list[float], m: list[float]) -> float:
        return math.fsum(xi * math.log2(xi / mi) for xi, mi in zip(x, m) if xi > 0)

    m = [(x + y) / 2.0 for x, y in zip(pv, qv)]
    return 0.5 * kl(pv, m) + 0.5 * kl(qv, m)


def chi_square(reference_props: Mapping[str, float],
               current_counts: Mapping[str, int]) -> tuple[float, int]:
    """Chi-square-style statistic of current counts vs reference proportions.

    Returns (statistic, degrees_of_freedom). Categories absent from the
    reference are grouped into an implicit "unseen" bucket with expected
    proportion ``epsilon`` so they inflate the statistic instead of being
    silently ignored. This is a descriptive magnitude, not a p-value:
    with large N even trivial shifts produce huge statistics, which is why
    severity is driven by JS divergence / PSI, not by this number.
    """
    n = sum(current_counts.values())
    if n == 0:
        return 0.0, 0
    epsilon = 1e-4
    stat = 0.0
    cats = set(reference_props) | set(current_counts)
    for cat in cats:
        expected = max(reference_props.get(cat, 0.0), epsilon) * n
        observed = current_counts.get(cat, 0)
        stat += (observed - expected) ** 2 / expected
    return stat, max(len(cats) - 1, 0)


def distribution(values: Iterable[str]) -> dict[str, float]:
    counts = Counter(values)
    total = sum(counts.values())
    if total == 0:
        return {}
    return {k: c / total for k, c in counts.most_common()}
