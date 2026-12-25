"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import sys

import figstyle as fs
import numpy as np

import misspecbench as B

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])

V = 12
G = B.Grid(6, 8, np.kron(np.array([[0, 1], [2, 3]]), np.ones((3, 4), int)).ravel())
TRUTH = {k: f(G) for k, f in B.TRUTHS.items()}
WORK = {k: f(G) for k, f in B.ANALYSES.items()}


def candidates(rng):
    n, s = (3, 1) if QUICK else (60, 10)
    every = [TRUTH["AR(1) x AR(1)"], TRUTH["smooth surface"]] if QUICK else list(TRUTH.values())
    return {
        "completely random": [B.completely_random(G, V, rng) for _ in range(n)],
        "random blocks": [B.randomised_blocks(G, V, rng) for _ in range(n)],
        "optimal for AR(1)": [B.optimised(G, V, [TRUTH["AR(1) x AR(1)"]], rng, starts=s)],
        "optimal for a smooth surface": [
            B.optimised(G, V, [TRUTH["smooth surface"]], rng, starts=s)
        ],
        "compromise, average": [B.optimised(G, V, every, rng, starts=s)],
        "compromise, worst case": [B.optimised(G, V, every, rng, worst_case=True, starts=s)],
    }


def main():
    rng = np.random.default_rng(1)
    designs = candidates(rng)
    # variance[analysis][design][truth]
    var = {
        a: {
            n: np.array([[B.performance(d, G, S, W, V)[0] for S in TRUTH.values()] for d in ds])
            for n, ds in designs.items()
        }
        for a, W in WORK.items()
    }
    honest = {
        a: np.mean(
            [
                [1 / B.performance(d, G, S, W, V)[1] for S in TRUTH.values()]
                for d in designs["random blocks"]
            ],
            0,
        )
        for a, W in WORK.items()
    }
    fs.table("analysis", [
        dict(truth=t, **{f"variance: {a}": float(var[a]["random blocks"].mean(0)[i]) for a in WORK},
             **{f"honesty: {a}": float(honest[a][i]) for a in WORK})
        for i, t in enumerate(TRUTH)], 3)  # fmt: skip

    if not QUICK:
        chosen = {n: ds[0] for n, ds in designs.items() if n != "completely random"}
        text = "".join("".join(chr(65 + k) for k in d) for d in chosen.values())
        (fs.ROOT / "results" / "layouts.txt").write_text(text + "\n")

    a = "AR(1) x AR(1)"
    best = np.min([x.min(0) for x in var[a].values()], 0)
    rows, points = [], {}
    for n, x in var[a].items():
        eff = best / x
        rows.append(dict(layout=n, **{t: float(eff.mean(0)[i]) for i, t in enumerate(TRUTH)},
                         average=float(eff.mean()), worst=float(eff.min(1).mean())))  # fmt: skip
        points[n] = np.stack([eff[:, list(TRUTH).index(a)], eff.min(1)], 1)
    fs.table("designs", rows, 3)

    reps = 20 if QUICK else 3000
    out = []
    for loss, share, tail in (
        (None, 0, None),
        ("MCAR", 0.2, None),
        ("MAR", 0.2, None),
        ("MNAR", 0.2, None),
        (None, 0, 3),
    ):
        for n in ("random blocks", "optimal for AR(1)", "compromise, average"):
            r = B.simulate(
                designs[n][0],
                G,
                TRUTH[a],
                WORK[a],
                V,
                np.random.default_rng(5),
                reps,
                loss,
                share,
                tail,
            )
            name = loss or ("none" if tail is None else "none, heavy tails (t, 3 df)")
            out.append(
                dict(
                    plots_lost=name,
                    layout=n,
                    mse=r["mse"],
                    coverage=r["coverage"],
                    usable=r["usable"],
                )
            )
    fs.table("losses", out, 3)

    fig, ax = fs.plt.subplots(1, 2, figsize=(10.5, 3.9), width_ratios=[1.25, 1])
    names = list(TRUTH)
    x = np.arange(len(names))
    for shift, (k, c) in zip((-0.25, 0, 0.25), zip(WORK, (fs.GREY, fs.BLUE, fs.ORANGE))):
        ax[0].bar(x + shift, var[k]["random blocks"].mean(0), 0.22, color=c, label=k)
    ax[0].set_xticks(
        x,
        [n.replace(", ", ",\n").replace(" x ", " ×\n").replace(" s", "\ns", 1) for n in names],
        fontsize=8,
    )
    ax[0].set(ylabel="true variance of a comparison")
    ax[0].set_title("Random blocks: the analysis model matters most", fontsize=10)
    ax[0].grid(axis="x", visible=False)
    ax[0].legend(title="analysis")
    style = {"completely random": (fs.GREY, "x"), "random blocks": (fs.GREY, "."), "optimal for AR(1)": (fs.ORANGE, "s"),
             "optimal for a smooth surface": (fs.GREEN, "^"), "compromise, average": (fs.BLUE, "D"), "compromise, worst case": (fs.BLUE, "o")}  # fmt: skip
    for n, p in points.items():
        c, m = style[n]
        many = len(p) > 5
        ax[1].plot(
            p[:, 0], p[:, 1], m, color=c, ms=5 if many else 8, alpha=0.6 if many else 1, label=n
        )
    ax[1].set(
        xlabel="efficiency if the AR(1) model is right", ylabel="worst efficiency over seven truths"
    )
    ax[1].set_title("Layouts, all analysed with AR(1)", fontsize=10)
    ax[1].legend(fontsize=8, loc="upper left")
    fs.save(fig, "bench")


if __name__ == "__main__":
    main()
