import numpy as np
import pytest

import misspecbench as B
from misspecbench.bench import main
from misspecbench.truth import spline_basis

BLOCK = np.kron(np.array([[0, 1], [2, 3]]), np.ones((3, 4), int)).ravel()
G = B.Grid(6, 8, BLOCK)
V = 12


@pytest.fixture
def rng():
    return np.random.default_rng(1)


@pytest.mark.parametrize("name", list(B.TRUTHS))
def test_truths_are_covariances_with_average_variance_one(name):
    S = B.TRUTHS[name](G)
    assert np.allclose(S, S.T)
    assert np.linalg.eigvalsh(S)[0] > 1e-3
    assert np.mean(np.diag(S)) == pytest.approx(1)


def test_spline_basis_sums_to_one():
    assert np.allclose(spline_basis(np.arange(8.0), 6).sum(1), 1)


def test_season_mean_is_non_separable():
    """The spatial correlation at lag (1, 1) is not the product of lags (1, 0) and (0, 1)."""
    S = B.TRUTHS["season mean, non-separable"](G)
    assert abs(S[0, 9] - S[0, 1] * S[0, 8]) > 0.05


def test_right_model_is_honest_and_best(rng):
    d = B.randomised_blocks(G, V, rng)
    for S in (f(G) for f in B.TRUTHS.values()):
        best, ratio = B.performance(d, G, S, S, V)
        assert ratio == pytest.approx(1)
        assert all(B.performance(d, G, S, f(G), V)[0] >= best - 1e-9 for f in B.ANALYSES.values())


def test_blocks_analysis_known_value(rng):
    d = B.randomised_blocks(G, V, rng)
    assert B.performance(d, G, np.eye(48), np.eye(48), V) == pytest.approx((2 / 4, 1))


def test_formula_agrees_with_simulation(rng):
    d = B.randomised_blocks(G, V, rng)
    truth, working = B.TRUTHS["Matern, oblique"](G), np.eye(48)
    s = B.simulate(d, G, truth, working, V, rng, reps=3000)
    assert s["mse"] == pytest.approx(B.performance(d, G, truth, working, V)[0], rel=0.05)
    assert s["usable"] == 1


def test_coverage_is_right_for_the_right_model(rng):
    d = B.randomised_blocks(G, V, rng)
    S = B.TRUTHS["AR(1) x AR(1)"](G)
    assert B.simulate(d, G, S, S, V, rng, reps=800)["coverage"] == pytest.approx(0.95, abs=0.012)


@pytest.mark.parametrize("kind", ["MCAR", "MAR", "MNAR"])
def test_losses(kind, rng):
    y = np.arange(48.0)
    keep = B.losses(kind, G, 0.25, rng, y)
    assert (~keep).sum() == 12
    if kind == "MNAR":
        assert y[~keep].mean() < y[keep].mean()
    with pytest.raises(ValueError):
        B.losses("other", G, 0.1, rng)


def test_optimised_layouts(rng):
    S = [B.TRUTHS[k](G) for k in ("AR(1) x AR(1)", "machine strips")]
    d = B.optimised(G, V, S[:1], rng, starts=1)
    e = B.optimised(G, V, S, rng, worst_case=True, starts=1)
    random = np.mean(
        [B.performance(B.randomised_blocks(G, V, rng), G, S[0], S[0], V)[0] for _ in range(20)]
    )
    assert B.performance(d, G, S[0], S[0], V)[0] < random
    for x in (d, e):
        assert all(sorted(x[BLOCK == b]) == list(range(V)) for b in range(4))


def test_pareto():
    p = B.pareto(np.array([[1, 1], [2, 0], [0, 2], [0.5, 0.5], [2, 0]]))
    assert p.tolist() == [True, True, True, False, True]


def test_command_line(tmp_path, capsys, rng):
    d = B.randomised_blocks(G, V, rng).reshape(6, 8)
    a, b = tmp_path / "layout.csv", tmp_path / "blocks.csv"
    a.write_text("\n".join(",".join(f"T{x}" for x in r) for r in d))
    b.write_text("\n".join(",".join(map(str, r)) for r in BLOCK.reshape(6, 8)))
    assert main([str(a), "--blocks", str(b)]) == 0
    out = capsys.readouterr().out
    assert "12 treatments" in out and "worst case" in out
    a.write_text("A,B\nA\n")
    with pytest.raises(ValueError):
        B.read_layout(a)


@pytest.mark.parametrize("mark", [",", ";", "\t"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_files_from_spreadsheets(tmp_path, mark, encoding):
    """The invisible first character made the first plot a treatment of its own."""
    f = tmp_path / "layout.csv"
    f.write_text(
        "\n".join(mark.join(r) for r in ("ABC", "BCA", "CAB")) + f"\n{mark * 2}\n",
        encoding=encoding,
    )
    codes, rows, cols, names = B.read_layout(f)
    assert names == ["A", "B", "C"] and (rows, cols) == (3, 3)
    assert codes.tolist() == [0, 1, 2, 1, 2, 0, 2, 0, 1]


def test_layouts_that_cannot_be_analysed(tmp_path, capsys):
    f = tmp_path / "layout.csv"
    f.write_text("A,B\nC,D\n")
    with pytest.raises(SystemExit):
        main([str(f)])
    assert "more than once" in capsys.readouterr().err
    f.write_text("\n")
    with pytest.raises(ValueError, match="empty"):
        B.read_layout(f)
