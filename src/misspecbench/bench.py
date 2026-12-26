"""Score one layout against every truth. Also the command line tool."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .analysis import ANALYSES, performance
from .truth import TRUTHS, Grid


def score(d, g: Grid, v: int, analysis: str = "AR(1) x AR(1)", references: int = 30, seed: int = 0):
    """One row for each truth.

    variance: true average variance of a comparison. efficiency: average variance after
    shuffling the plots inside the blocks at random, divided by it. honesty: variance that
    the analysis reports, divided by the true one; below 1 the standard errors are too small.
    """
    rng = np.random.default_rng(seed)
    working = ANALYSES[analysis](g)
    refs = []
    for _ in range(references):
        r = np.array(d)
        for b in np.unique(g.block):
            i = np.flatnonzero(g.block == b)
            r[i] = r[rng.permutation(i)]
        refs.append(r)
    rows = []
    for name, truth in TRUTHS.items():
        V = truth(g)
        true, ratio = performance(d, g, V, working, v)
        base = np.mean([performance(r, g, V, working, v)[0] for r in refs])
        rows.append(
            dict(truth=name, variance=true, efficiency=float(base / true), honesty=1 / ratio)
        )
    return rows


def pareto(points: np.ndarray) -> np.ndarray:
    """True for points that no other point beats in both columns (larger is better)."""
    p = np.asarray(points, float)
    better = (p[:, None] >= p[None]).all(2) & (p[:, None] > p[None]).any(2)
    return ~better.any(0)


def read_layout(path: Path) -> tuple[np.ndarray, int, int, list[str]]:
    """A CSV file that looks like the field: one line for each row of plots.

    Commas, semicolons and tabs are recognised, and so is the invisible mark that spreadsheets
    put at the start of a file.
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    first = text.lstrip().split("\n", 1)[0]
    mark = max(",;\t", key=first.count)
    rows = csv.reader(text.splitlines(), delimiter=mark)
    cells = [[c.strip() for c in row] for row in rows if any(c.strip() for c in row)]
    if not cells:
        raise ValueError("the layout is empty")
    if len({len(r) for r in cells}) != 1 or any(c == "" for r in cells for c in r):
        raise ValueError("every row of the layout must have the same number of filled cells")
    names, codes = np.unique(np.array(cells).ravel(), return_inverse=True)
    return codes, len(cells), len(cells[0]), names.tolist()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="misspec-bench", description="Stress-test a field layout.")
    ap.add_argument("layout", type=Path, help="CSV with treatment names, arranged as in the field")
    ap.add_argument("--blocks", type=Path, help="CSV of the same shape with replicate labels")
    ap.add_argument("--analysis", choices=list(ANALYSES), default="AR(1) x AR(1)")
    a = ap.parse_args(argv)
    d, rows, cols, names = read_layout(a.layout)
    v = len(names)
    once = [name for name, n in zip(names, np.bincount(d)) if n == 1]
    if v < 2 or len(once) == v:
        ap.error("the layout needs at least two treatments, and some of them more than once")
    if once:
        print(f"note: only one plot of {', '.join(once[:5])}{' ...' if len(once) > 5 else ''}")
    if a.blocks:
        block, r2, c2, _ = read_layout(a.blocks)
        if (r2, c2) != (rows, cols):
            ap.error("blocks and layout must have the same shape")
    else:
        block = np.zeros(rows * cols, int)
    g = Grid(rows, cols, block)
    out = score(d, g, v, a.analysis)
    print(f"{rows} x {cols} plots, {v} treatments, analysis: {a.analysis}")
    print(f"{'truth':28s}{'variance':>10s}{'efficiency':>12s}{'honesty':>9s}")
    for r in out:
        print(f"{r['truth']:28s}{r['variance']:10.3f}{r['efficiency']:12.3f}{r['honesty']:9.2f}")
    worst = min(out, key=lambda r: r["efficiency"])
    print(f"worst case: {worst['truth']} ({worst['efficiency']:.3f})")
    return 0
