"""Candidate layouts."""

from __future__ import annotations

import numpy as np

from .truth import Grid


def kernel(g: Grid, V: np.ndarray) -> np.ndarray:
    """M such that C = X'MX when replicates are fixed effects."""
    W = (g.block[:, None] == np.unique(g.block)[None]).astype(float)
    Vi = np.linalg.inv(V)
    return Vi - Vi @ W @ np.linalg.solve(W.T @ Vi @ W, W.T @ Vi)


def randomised_blocks(g: Grid, v: int, rng) -> np.ndarray:
    """Every treatment once in every replicate, in random order."""
    d = np.empty(g.n, int)
    for b in np.unique(g.block):
        d[g.block == b] = rng.permutation(v)
    return d


def completely_random(g: Grid, v: int, rng) -> np.ndarray:
    return rng.permutation(np.arange(g.n) % v)


def _value(d, Ms, weights, v):
    X = np.eye(v)[d]
    f = [np.trace(np.linalg.inv(X.T @ M @ X + 1 / v)) - 1 for M in Ms]
    return np.dot(weights, f) if weights is not None else max(f)


def _descend(g: Grid, v: int, Ms, weights, rng, starts: int):
    """Best layout from several swap descents inside the replicates."""
    pairs = [
        (i, j)
        for b in np.unique(g.block)
        for i in np.flatnonzero(g.block == b)
        for j in np.flatnonzero(g.block == b)
        if i < j
    ]
    best, best_value = None, np.inf
    for _ in range(starts):
        d = randomised_blocks(g, v, rng)
        now, dry = _value(d, Ms, weights, v), 0
        while dry < len(pairs):
            for t in rng.permutation(len(pairs)):
                i, j = pairs[t]
                d[i], d[j] = d[j], d[i]
                new = _value(d, Ms, weights, v)
                if new < now - 1e-12:
                    now, dry = new, 0
                else:
                    d[i], d[j] = d[j], d[i]
                    dry += 1
                if dry >= len(pairs):
                    break
        if now < best_value:
            best, best_value = d.copy(), now
    return best, best_value


def optimised(g: Grid, v: int, Vs, rng, worst_case: bool = False, starts: int = 4) -> np.ndarray:
    """Layout for one covariance, or a compromise for several.

    For several covariances each variance is divided by the best value found for that
    covariance alone. The compromise minimises the average of these ratios, or the
    largest one (minimax regret). It assumes that the analyst uses the right covariance.
    """
    Ms = [kernel(g, V) for V in Vs]
    if len(Ms) == 1:
        return _descend(g, v, Ms, [1.0], rng, starts)[0]
    best = [_descend(g, v, [M], [1.0], rng, starts)[1] for M in Ms]
    Ms = [M * b for M, b in zip(Ms, best)]  # trace(C^+) / best
    weights = None if worst_case else np.full(len(Ms), 1 / len(Ms))
    return _descend(g, v, Ms, weights, rng, starts)[0]
