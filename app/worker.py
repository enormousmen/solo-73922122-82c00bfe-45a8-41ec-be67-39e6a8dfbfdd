"""Simulated worker: computes a slice gradient and reports it to the coordinator.

Workers are simulations (no real remote process).  A worker answers a
``/assign`` for its current lease, then POSTs ``/report`` back.  A report made
after the coordinator re-dispatched the slice (resize / hold release) is
rejected as stale, which models a late reply from an old lease.  Workers are
pure stateless helpers; they never mutate coordinator state, so a worker that
is never called again simply stops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from . import dataset
from .model import slice_gradient


@dataclass
class Assignment:
    batch_id: int
    shard_id: str
    worker_id: str
    attempt: int
    sample_indices: List[int]


def build_report(assignment: Assignment, weights: np.ndarray) -> dict:
    """Payload produced by a worker that received the current weights."""
    features = dataset.FEATURES[assignment.sample_indices]
    labels = dataset.LABELS[assignment.sample_indices]
    gradient = slice_gradient(weights, features, labels)
    return {
        "batch_id": assignment.batch_id,
        "shard_id": assignment.shard_id,
        "worker_id": assignment.worker_id,
        "attempt": assignment.attempt,
        "sample_indices": list(assignment.sample_indices),
        "sample_count": len(assignment.sample_indices),
        "gradient": [float(v) for v in gradient],
    }
