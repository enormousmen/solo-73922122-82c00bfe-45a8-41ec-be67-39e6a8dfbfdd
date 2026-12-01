"""Single-worker reference run and exactness check for the elastic run."""

import numpy as np

from . import dataset
from .model import initial_weights, slice_gradient

LEARNING_RATE = 0.5


def reference_run(learning_rate: float = LEARNING_RATE) -> dict:
    """One worker over the whole fixed global order, same batch boundaries.

    The reference uses exactly the slice decomposition the elastic run uses,
    but a single actor evaluates every slice and sums them in shard order.
    This is the semantics the elastic run must reproduce.
    """
    weights = initial_weights()
    steps = []
    committed = 0
    for batch_index, (start, end) in enumerate(dataset.BATCH_BOUNDARIES):
        gradients = []
        counts = []
        for a, b in dataset.BATCH_SHARDS[batch_index]:
            sl = slice(start + a, start + b)
            features = dataset.FEATURES[sl]
            labels = dataset.LABELS[sl]
            gradients.append(slice_gradient(weights, features, labels))
            counts.append(int(b - a))
        combined = sum(g * c for g, c in zip(gradients, counts)) / sum(counts)
        before = weights.copy()
        weights = before - learning_rate * combined
        committed += int(end - start)
        steps.append(
            {
                "batch_id": batch_index,
                "sample_indices": list(range(start, end)),
                "committed_samples": committed,
                "weights_before": [float(v) for v in before],
                "weights_after": [float(v) for v in weights],
            }
        )
    return {
        "steps": steps,
        "weights": [float(v) for v in weights],
        "committed_samples": committed,
    }


def verify(run) -> dict:
    """Compare the run's committed steps against the reference run."""
    reference = reference_run(run.learning_rate)
    problems = []
    max_weight_diff = 0.0

    if run.committed_samples != reference["committed_samples"]:
        problems.append(
            {
                "kind": "sample_progress_mismatch",
                "expected": reference["committed_samples"],
                "actual": run.committed_samples,
            }
        )

    steps_ok = len(run.history) == len(reference["steps"])
    if not steps_ok:
        problems.append(
            {
                "kind": "step_count_mismatch",
                "expected": len(reference["steps"]),
                "actual": len(run.history),
            }
        )

    for actual, expected in zip(run.history, reference["steps"]):
        if actual["batch_id"] != expected["batch_id"]:
            problems.append({"kind": "batch_order", "batch_id": expected["batch_id"]})
            continue
        if sorted(actual["sample_indices"]) != sorted(expected["sample_indices"]):
            problems.append(
                {
                    "kind": "sample_set_mismatch",
                    "batch_id": expected["batch_id"],
                    "expected": expected["sample_indices"],
                    "actual": actual["sample_indices"],
                }
            )
        if actual["committed_samples"] != expected["committed_samples"]:
            problems.append(
                {
                    "kind": "step_progress_mismatch",
                    "batch_id": expected["batch_id"],
                    "expected": expected["committed_samples"],
                    "actual": actual["committed_samples"],
                }
            )
        diff = float(
            np.max(
                np.abs(
                    np.asarray(actual["weights_after"], dtype=np.float64)
                    - np.asarray(expected["weights_after"], dtype=np.float64)
                )
            )
        )
        max_weight_diff = max(max_weight_diff, diff)
        if diff > 1e-9:
            problems.append(
                {
                    "kind": "weight_mismatch",
                    "batch_id": expected["batch_id"],
                    "max_abs_diff": diff,
                }
            )

    final_diff = float(
        np.max(
            np.abs(
                np.asarray(run.weights, dtype=np.float64)
                - np.asarray(reference["weights"], dtype=np.float64)
            )
        )
    )
    max_weight_diff = max(max_weight_diff, final_diff)
    if final_diff > 1e-9:
        problems.append({"kind": "final_weight_mismatch", "max_abs_diff": final_diff})

    return {
        "ok": not problems,
        "finished": run.finished,
        "steps_compared": len(run.history),
        "reference_steps": len(reference["steps"]),
        "committed_samples": run.committed_samples,
        "max_abs_weight_diff": max_weight_diff,
        "tolerance": 1e-9,
        "problems": problems,
        "final_weights": [float(v) for v in run.weights],
        "reference_weights": reference["weights"],
    }
