"""Working models of the analyst, and their real performance under another truth."""

from __future__ import annotations

import numpy as np

from .truth import Grid, ar1, losses, smooth_surface


def blocks_only(g: Grid) -> np.ndarray:
    return np.eye(g.n)


ANALYSES = {
    "blocks": blocks_only,
    "AR(1) x AR(1)": ar1,
    "P-spline surface": smooth_surface,
}


def fit_matrices(d: np.ndarray, g: Grid, V: np.ndarray, v: int, keep=None):
    """Estimator matrix T (centred treatment effects = T y), its inner inverse and P.

    Fixed effects are the replicates and the treatments. y'Py/df is the scale estimate.
    """
    keep = np.ones(g.n, bool) if keep is None else keep
    X = np.eye(v)[d[keep]]
    W = (g.block[keep][:, None] == np.unique(g.block[keep])[None]).astype(float)
    Vi = np.linalg.inv(V[np.ix_(keep, keep)])
    M = Vi - Vi @ W @ np.linalg.solve(W.T @ Vi @ W, W.T @ Vi)
    A = X.T @ M @ X + 1 / v
    if np.linalg.eigvalsh(A)[0] < 1e-8:
        return None
    G = np.linalg.inv(A)
    J = np.eye(v) - 1 / v
    T = J @ G @ X.T @ M
    P = M - M @ X @ G @ X.T @ M
    df = keep.sum() - W.shape[1] - v + 1
    return T, J @ G @ J, P, df, keep


def performance(
    d, g: Grid, truth: np.ndarray, working: np.ndarray, v: int, keep=None
) -> tuple[float, float]:
    """(true average pairwise variance, true variance / variance the analyst expects).

    Exact, no simulation: the estimator is linear in y.
    """
    fit = fit_matrices(d, g, working, v, keep)
    if fit is None:
        return float("inf"), float("nan")
    T, G, P, df, k = fit
    S = truth[np.ix_(k, k)]
    true = 2 * np.sum((T @ S) * T) / (v - 1)
    scale = np.sum(P * S) / df
    claimed = 2 * scale * np.trace(G) / (v - 1)
    return float(true), float(true / claimed)


def simulate(
    d, g: Grid, truth: np.ndarray, working: np.ndarray, v: int, rng, reps: int = 500,
    loss: str | None = None, share: float = 0.2, tail_df: float | None = None, spread: float = 1.0,
) -> dict[str, float]:  # fmt: skip
    """Mean squared error and coverage of 95 % intervals from simulated trials.

    spread: SD of the true treatment effects. tail_df: plot errors are multiplied by
    independent scale factors so that they follow a t distribution with these degrees of
    freedom (the variance stays the same).
    """
    from scipy import stats

    root = np.linalg.cholesky(truth + 1e-10 * np.eye(g.n))
    error, cover = [], []
    for _ in range(reps):
        tau = spread * rng.normal(size=v)
        e = root @ rng.normal(size=g.n)
        if tail_df is not None:
            e = e * np.sqrt((tail_df - 2) / rng.chisquare(tail_df, g.n))
        y = tau[d] + e
        keep = None if loss is None else losses(loss, g, share, rng, y)
        fit = fit_matrices(d, g, working, v, keep)
        if fit is None:
            continue
        T, G, P, df, k = fit
        est = T @ y[k]
        s2 = y[k] @ P @ y[k] / df
        diff = np.subtract.outer(est, est) - np.subtract.outer(tau, tau)
        i, j = np.triu_indices(v, 1)
        se = np.sqrt(s2 * (np.diag(G)[i] + np.diag(G)[j] - 2 * G[i, j]))
        error.append(np.mean(diff[i, j] ** 2))
        cover.append(np.mean(np.abs(diff[i, j]) <= stats.t.ppf(0.975, df) * se))
    return dict(mse=float(np.mean(error)), coverage=float(np.mean(cover)), usable=len(error) / reps)
