"""Runs the e-means reference in Faiss on the cases scripts/validate.ts hands over.

    python scripts/faiss_reference.py input.json output.json

Needs faiss-cpu 1.16.0 or later and NumPy. For every case it trains NumpyEmeans once per
seed and reports the loss of the final centroids on all points. For the replay seeds it also
reports everything random the run consumed (starting points, the shuffle of every pass, the
uniform numbers behind the revival draws), so that another implementation can be fed the same
numbers and must then arrive at the same centroids.
"""

import json
import sys

import faiss
import numpy as np
from faiss.contrib.e_means import NumpyEmeans
from faiss.contrib.e_means.base import _epoch_seed

faiss.omp_set_num_threads(1)


def mean_loss(x, centroids):
    distance, _ = faiss.knn(x, centroids, 1)
    return float(distance.sum(dtype="float64") / len(x))


def train(x, case, seed):
    model = NumpyEmeans(
        2, case["k"], nepochs=case["epochs"], seed=seed,
        unused_threshold=case["threshold"],
    )
    centroids, _ = model.train(x)
    return model, centroids


def main(source, target):
    with open(source) as handle:
        cases = json.load(handle)["cases"]
    results = []
    for case in cases:
        x = np.asarray(case["points"], dtype="float32").reshape(-1, 2)
        n = len(x)
        losses = []
        for seed in case["seeds"]:
            _, centroids = train(x, case, seed)
            losses.append(mean_loss(x, centroids))
        replays = []
        for seed in case["replay"]:
            model, centroids = train(x, case, seed)
            recipe = model.recipe
            replays.append({
                "seed": seed,
                "start": np.random.RandomState(seed).permutation(n)[: case["k"]].tolist(),
                "orders": [
                    np.random.RandomState(_epoch_seed(seed, epoch)).permutation(n).tolist()
                    for epoch in range(len(recipe["epoch_rows"]))
                ],
                # More than any run can use: one draw per cluster per revival check.
                "uniforms": np.random.RandomState(seed).random_sample(
                    case["k"] * (recipe["total_steps"] // 5 + 1)
                ).tolist() if recipe["unused_threshold"] > 0 else [],
                "batchSize": int(recipe["batch_size"]),
                "alpha0": float(recipe["alpha0"]),
                "totalSteps": int(recipe["total_steps"]),
                "epochRows": [int(rows) for rows in recipe["epoch_rows"]],
                "threshold": float(recipe["unused_threshold"]),
                "splits": int(model.n_splits),
                "centroids": centroids.astype("float64").ravel().tolist(),
                "loss": mean_loss(x, centroids),
            })
        results.append({"name": case["name"], "losses": losses, "replays": replays})
    with open(target, "w") as handle:
        json.dump({"faiss": faiss.__version__, "cases": results}, handle)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
