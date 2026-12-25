"""Stress tests for experimental layouts when the model is wrong."""

from .analysis import ANALYSES, fit_matrices, performance, simulate
from .bench import pareto, read_layout, score
from .designs import completely_random, kernel, optimised, randomised_blocks
from .truth import TRUTHS, Grid, losses

__all__ = [
    "ANALYSES",
    "TRUTHS",
    "Grid",
    "completely_random",
    "fit_matrices",
    "kernel",
    "losses",
    "optimised",
    "pareto",
    "performance",
    "randomised_blocks",
    "read_layout",
    "score",
    "simulate",
]
__version__ = "0.1.0"
