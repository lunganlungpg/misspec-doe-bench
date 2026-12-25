"""What the field may really be like: covariances, losses, error shapes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    """A rectangular field. block: replicate labels in row-major order."""

    rows: int
    cols: int
    block: np.ndarray

    @property
    def n(self) -> int:
        return self.rows * self.cols

    @property
    def xy(self) -> np.ndarray:
        return np.stack(np.divmod(np.arange(self.n), self.cols), 1).astype(float)


def _lags(g: Grid):
    r, c = g.xy.T
    return np.abs(np.subtract.outer(r, r)), np.abs(np.subtract.outer(c, c))


def independent(g: Grid) -> np.ndarray:
    return np.eye(g.n)


def ar1(g: Grid, rho_row: float = 0.6, rho_col: float = 0.6, nugget: float = 0.2) -> np.ndarray:
    """Separable AR(1) x AR(1) with a nugget."""
    dr, dc = _lags(g)
    return (1 - nugget) * rho_row**dr * rho_col**dc + nugget * np.eye(g.n)


def matern(
    g: Grid, length: float = 2.5, ratio: float = 2.0, angle: float = 30, nugget: float = 0.1
):
    """Matern 3/2, stretched `ratio` times along a direction that is not a field axis."""
    a = np.deg2rad(angle)
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    z = g.xy @ R.T / np.array([length * ratio, length])
    h = np.sqrt(3) * np.linalg.norm(z[:, None] - z[None], axis=2)
    return (1 - nugget) * (1 + h) * np.exp(-h) + nugget * np.eye(g.n)


def slope(g: Grid, share: float = 0.7) -> np.ndarray:
    """Independent errors and a linear fertility trend with a random direction."""
    z = (g.xy - g.xy.mean(0)) / g.xy.std(0)
    K = z @ z.T / 2
    return share * K / np.mean(np.diag(K)) + (1 - share) * np.eye(g.n)


def spline_basis(x: np.ndarray, knots: int) -> np.ndarray:
    """Cubic B-spline basis on equally spaced knots."""
    lo, hi = x.min(), x.max() + 1e-9
    h = (hi - lo) / (knots - 3)
    t = lo + h * np.arange(-3, knots + 1)
    B = ((x[:, None] >= t[:-1]) & (x[:, None] < t[1:])).astype(float)
    for k in range(1, 4):
        left = (x[:, None] - t[: -k - 1]) / (k * h) * B[:, :-1]
        right = (t[k + 1 :] - x[:, None]) / (k * h) * B[:, 1:]
        B = left + right
    return B


def smooth_surface(g: Grid, share: float = 0.8, knots: int = 6) -> np.ndarray:
    """A random tensor-product spline surface plus independent errors."""
    B = np.einsum("ij,ik->ijk", spline_basis(g.xy[:, 0], knots), spline_basis(g.xy[:, 1], knots))
    B = B.reshape(g.n, -1)
    K = B @ B.T
    return share * K / np.mean(np.diag(K)) + (1 - share) * np.eye(g.n)


def season_mean(
    g: Grid, times: int = 6, a: float = 1.0, c: float = 0.5, beta: float = 1.0
) -> np.ndarray:
    """Mean of several visits under Gneiting's non-separable space-time covariance.

    C(h, u) = (a u^2 + 1)^-1 exp(-c h / (a u^2 + 1)^(beta / 2)), beta = 0 is separable.
    """
    h = np.sqrt(sum(d**2 for d in _lags(g)))
    u = np.abs(np.subtract.outer(np.arange(times), np.arange(times)))
    V = np.zeros((g.n, g.n))
    for lag in range(times):
        psi = a * lag**2 + 1
        V += np.sum(u == lag) * np.exp(-c * h / psi ** (beta / 2)) / psi
    V = V / V[0, 0]
    return 0.9 * V + 0.1 * np.eye(g.n)


def strips(g: Grid, share: float = 0.6) -> np.ndarray:
    """Machine strips: every column of the field has its own level."""
    c = g.xy[:, 1]
    return share * (c[:, None] == c[None]) + (1 - share) * np.eye(g.n)


TRUTHS = {
    "independent": independent,
    "AR(1) x AR(1)": ar1,
    "Matern, oblique": matern,
    "linear slope": slope,
    "smooth surface": smooth_surface,
    "season mean, non-separable": season_mean,
    "machine strips": strips,
}


def losses(kind: str, g: Grid, share: float, rng: np.random.Generator, y=None) -> np.ndarray:
    """True for plots that are kept.

    MCAR: lost at random. MAR: lost near a flooded corner, a place that is known. MNAR:
    the poorest plots are lost, so the loss depends on the missing yield itself.
    """
    if kind == "MCAR":
        score = rng.random(g.n)
    elif kind == "MAR":
        corner = np.array([rng.choice([0, g.rows - 1]), rng.choice([0, g.cols - 1])])
        score = np.linalg.norm(g.xy - corner, axis=1) + 1.5 * rng.gumbel(size=g.n)
    elif kind == "MNAR":
        score = np.asarray(y) + 0.5 * rng.gumbel(size=g.n)
    else:
        raise ValueError(f"unknown kind of loss: {kind}")
    keep = np.ones(g.n, bool)
    keep[np.argsort(score)[: round(share * g.n)]] = False
    return keep
