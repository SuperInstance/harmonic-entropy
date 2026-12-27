"""Harmonic entropy estimator (Mesner 2025, arXiv:2505.20153) + comparators.

Python port of the Rust crate ``harmonic-entropy``
(https://github.com/SuperInstance/harmonic-entropy). Zero dependencies.

Given counts ``m_j`` from ``n`` i.i.d. samples and harmonic numbers
``J(m) = sum_{k=1}^m 1/k`` (``J(0) = 0``), the estimator is

    H_hat = J(n) - sum_j (m_j / n) * J(m_j)          [nats]

Mesner proves ``L2``-minimax MSE of order ``1/n`` for tails
``p_j <=~ j^-2`` and semiparametric efficiency (asymptotic variance
``Var[log p(X)]``) for ``p_j = o(j^-2)``.

Novelty caveat: the statistic equals the older digamma-form estimator
``psi(n+1) - (1/n) sum_i psi(m_{X_i}+1)`` because ``psi(m+1) = J(m) - gamma``.
The paper's contribution is the theory, not the formula. Finite-sample
MSE in our simulations is worse than Miller-Madow / Chao-Shen; see the
repository README for the table.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Hashable, Iterable, Optional, Sequence

__all__ = [
    "EULER_MASCHERONI",
    "harmonic_number",
    "harmonic_entropy_counts",
    "harmonic_entropy_samples",
    "plug_in_entropy_counts",
    "miller_madow_entropy_counts",
    "chao_shen_entropy_counts",
    "estimate_all",
    "entropy_of_probs",
    "var_log_p",
    "zipf_probs",
    "to_bits",
]

EULER_MASCHERONI = 0.5772156649015329


def harmonic_number(m: int) -> float:
    """The m-th harmonic number J(m) = sum_{k=1}^m 1/k, J(0) = 0."""
    if m < 0:
        raise ValueError("harmonic_number is defined for m >= 0")
    if m == 0:
        return 0.0
    if m <= 100_000:
        return math.fsum(1.0 / k for k in range(1, m + 1))
    inv = 1.0 / m
    inv2 = inv * inv
    return (
        math.log(m)
        + EULER_MASCHERONI
        + 0.5 * inv
        - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0))
    )


def _shape(counts: Sequence[int]) -> Optional[tuple[int, int, int]]:
    n = distinct = singletons = 0
    for c in counts:
        if c < 0:
            raise ValueError("counts must be non-negative")
        if c > 0:
            n += c
            distinct += 1
            if c == 1:
                singletons += 1
    return None if n == 0 else (n, distinct, singletons)


def harmonic_entropy_counts(counts: Sequence[int]) -> Optional[float]:
    """Mesner harmonic estimator from counts, in nats. None if n = 0."""
    shape = _shape(counts)
    if shape is None:
        return None
    n, _, _ = shape
    table = [0.0] * (n + 1)
    s = 0.0
    for k in range(1, n + 1):
        s += 1.0 / k
        table[k] = s
    return table[n] - sum(c * table[c] for c in counts if c > 0) / n


def harmonic_entropy_samples(samples: Iterable[Hashable]) -> Optional[float]:
    """Harmonic estimator directly from samples. None if empty."""
    counts = list(Counter(samples).values())
    return harmonic_entropy_counts(counts)


def plug_in_entropy_counts(counts: Sequence[int]) -> Optional[float]:
    """Plug-in (empirical) entropy estimator, nats. None if n = 0."""
    shape = _shape(counts)
    if shape is None:
        return None
    n, _, _ = shape
    return -math.fsum((c / n) * math.log(c / n) for c in counts if c > 0)


def miller_madow_entropy_counts(counts: Sequence[int]) -> Optional[float]:
    """Miller-Madow: plug-in + (K-1)/(2n), K = observed distinct. Nats."""
    shape = _shape(counts)
    if shape is None:
        return None
    n, distinct, _ = shape
    return plug_in_entropy_counts(counts) + (distinct - 1) / (2.0 * n)


def chao_shen_entropy_counts(counts: Sequence[int]) -> Optional[float]:
    """Chao-Shen estimator, nats. Falls back to plug-in if coverage = 0."""
    shape = _shape(counts)
    if shape is None:
        return None
    n, _, singletons = shape
    coverage = 1.0 - singletons / n
    if coverage <= 0.0:
        return plug_in_entropy_counts(counts)
    total = 0.0
    for c in counts:
        if c > 0:
            p = coverage * c / n
            seen = -math.expm1(n * math.log1p(-p))  # 1 - (1-p)^n, stably
            if seen > 0.0:
                total -= p * math.log(p) / seen
    return total


def estimate_all(counts: Sequence[int]) -> Optional[dict]:
    """All four estimators plus sample shape, or None if n = 0."""
    shape = _shape(counts)
    if shape is None:
        return None
    n, distinct, singletons = shape
    return {
        "n": n,
        "distinct": distinct,
        "singletons": singletons,
        "harmonic": harmonic_entropy_counts(counts),
        "plug_in": plug_in_entropy_counts(counts),
        "miller_madow": miller_madow_entropy_counts(counts),
        "chao_shen": chao_shen_entropy_counts(counts),
    }


def entropy_of_probs(probs: Sequence[float]) -> float:
    """True entropy (nats) of a probability vector summing to 1."""
    return -math.fsum(p * math.log(p) for p in probs if p > 0.0)


def var_log_p(probs: Sequence[float]) -> float:
    """Var[log p(X)]: the semiparametric efficiency bound (Mesner 2025)."""
    h = entropy_of_probs(probs)
    return math.fsum(p * (math.log(p) + h) ** 2 for p in probs if p > 0.0)


def zipf_probs(s: float, terms: int) -> list[float]:
    """Zipf p_j ~ j^-s truncated at `terms`, renormalised. [] if s <= 1."""
    if s <= 1.0 or terms == 0:
        return []
    weights = [(j) ** (-s) for j in range(1, terms + 1)]
    z = math.fsum(weights)
    return [w / z for w in weights]


def to_bits(nats: float) -> float:
    """Convert nats to bits."""
    return nats / math.log(2.0)
