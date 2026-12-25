"""Trains the small classifier that tells a message about a plan from small talk (plans.npy).

    uv run python scripts/train-plans.py [--write]

It is logistic regression on the search model's vectors, from the lines in plan_examples.py. Prints
how often it is right on lines it was not trained on. Train again when the search model changes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from plan_examples import PLAN, SMALL_TALK

from hearsay import paths
from hearsay.meaning import PASSAGE, LiteRtEmbedder

FOLDS = 5
RIDGE = 0.01

type Array = NDArray[np.float64]


def train(vectors: Array, labels: Array) -> Array:
    """Newton's method, in the span of the examples since they are fewer than the dimensions."""
    basis = np.linalg.qr(vectors.T)[0]
    rows = np.c_[vectors @ basis, np.ones(len(vectors))]
    weights = np.zeros(rows.shape[1])
    ridge = np.eye(len(weights)) * RIDGE
    ridge[-1, -1] = 1e-6
    for _ in range(30):
        chance = 1 / (1 + np.exp(-rows @ weights))
        slope = rows.T @ (chance - labels) + ridge @ weights
        weights -= np.linalg.solve(
            (rows * (chance * (1 - chance))[:, None]).T @ rows + ridge, slope
        )
    return np.r_[basis @ weights[:-1], weights[-1]]


def held_out(vectors: Array, labels: Array) -> float:
    order = np.random.default_rng(0).permutation(len(labels))
    right = 0
    for fold in range(FOLDS):
        test = order[fold::FOLDS]
        rest = np.setdiff1d(order, test)
        weights = train(vectors[rest], labels[rest])
        right += int(((vectors[test] @ weights[:-1] + weights[-1] > 0) == labels[test]).sum())
    return right / len(labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="replace src/hearsay/plans.npy")
    args = parser.parse_args()
    embedder = LiteRtEmbedder(paths.compiled())
    vectors = np.array([embedder.embed(PASSAGE.format("none", t)) for t in (*PLAN, *SMALL_TALK)])
    embedder.close()
    labels = np.r_[np.ones(len(PLAN)), np.zeros(len(SMALL_TALK))]
    print(f"right on lines not trained on: {held_out(vectors, labels):.0%} of {len(labels)}")
    path = Path(__file__).parents[1] / "src/hearsay/plans.npy"
    said = vectors @ (now := np.load(path))[:-1] + now[-1] > 0
    print(f"the saved weights are right on {(said == labels).mean():.0%} here")
    if args.write:
        np.save(path, train(vectors, labels).astype(np.float32))


if __name__ == "__main__":
    main()
