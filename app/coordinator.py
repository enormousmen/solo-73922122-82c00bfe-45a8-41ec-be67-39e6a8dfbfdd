"""Elastic batch coordinator for a linear classifier.

A run walks the fixed global batch sequence.  Every batch is split into
contiguous record slices.  Each slice is dispatched as one task to one of up to
three simulated workers.  A worker's report carries its slice gradient and the
``attempt`` (dispatch generation) it belongs to.  The coordinator commits a
batch only once every slice has an accepted report and none of them is
deliberately held back; weight and sample-progress updates are applied together
in that single commit step.  Reports from an attempt that has since been
re-dispatched (because workers were resized mid-batch, or because a slice was
withheld) are rejected as stale and never counted.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from fastapi import HTTPException

from . import dataset
from .model import (
    combine_slice_gradients,
    initial_weights,
    slice_gradient,
    WEIGHT_LEN,
)

MAX_WORKERS = 3
LEARNING_RATE = 0.5


@dataclass
class Shard:
    shard_id: str
    index: int
    start: int
    end: int
    status: str = "pending"  # pending | assigned | reported | committed
    worker_id: Optional[str] = None
    attempt: int = 0
    report: Optional[dict] = None
    held: bool = False

    @property
    def sample_indices(self) -> List[int]:
        return list(range(self.start, self.end))

    def public(self) -> dict:
        return {
            "shard_id": self.shard_id,
            "sample_indices": self.sample_indices,
            "status": self.status,
            "worker_id": self.worker_id,
            "attempt": self.attempt,
            "held": self.held,
        }


@dataclass
class Run:
    run_id: str
    num_workers: int
    learning_rate: float = LEARNING_RATE
    weights: np.ndarray = field(default_factory=initial_weights)
    batch_index: int = 0
    committed_samples: int = 0
    shards: List[Shard] = field(default_factory=list)
    history: List[dict] = field(default_factory=list)
    accepted_reports: int = 0
    stale_reports: int = 0
    duplicate_reports: int = 0
    held_reports: int = 0
    finished: bool = False
    verification: Optional[dict] = None
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    # ----- derived helpers -------------------------------------------------
    def active_workers(self) -> List[str]:
        return [f"worker-{i}" for i in range(self.num_workers)]

    def current_batch(self):
        if self.batch_index >= len(dataset.BATCH_BOUNDARIES):
            return None
        return dataset.batch_range(self.batch_index)

    def shard(self, shard_id: str) -> Shard:
        for s in self.shards:
            if s.shard_id == shard_id:
                return s
        raise HTTPException(status_code=404, detail=f"unknown shard {shard_id!r}")

    def prepare_batch(self, batch_index: int) -> None:
        start, _ = dataset.BATCH_BOUNDARIES[batch_index]
        self.batch_index = batch_index
        self.shards = []
        for k, (a, b) in enumerate(dataset.BATCH_SHARDS[batch_index]):
            self.shards.append(
                Shard(
                    shard_id=f"b{batch_index}-s{k}",
                    index=k,
                    start=start + a,
                    end=start + b,
                )
            )
        self._dispatch_pending()

    def _dispatch_pending(self) -> None:
        """Assign every pending slice once, to the least-loaded active worker."""
        workers = self.active_workers()
        load = {w: 0 for w in workers}
        for s in self.shards:
            if s.status == "assigned":
                load[s.worker_id] += 1
        for s in self.shards:
            if s.status != "pending":
                continue
            worker = min(workers, key=lambda w: (load[w], w))
            load[worker] += 1
            s.worker_id = worker
            s.attempt += 1
            s.status = "assigned"

    def batch_complete(self) -> bool:
        return all(s.status in ("reported", "committed") for s in self.shards)

    def held_shards(self) -> List[Shard]:
        return [s for s in self.shards if s.held]

    def public_state(self) -> dict:
        batch = self.current_batch()
        return {
            "run_id": self.run_id,
            "num_workers": self.num_workers,
            "active_workers": self.active_workers(),
            "finished": self.finished,
            "weights": [float(v) for v in self.weights],
            "committed_samples": self.committed_samples,
            "total_samples": dataset.N_SAMPLES,
            "current_batch": None if batch is None else self.batch_index,
            "current_batch_range": None if batch is None else list(batch),
            "shards": [s.public() for s in self.shards],
            "held_shards": [s.shard_id for s in self.held_shards()],
            "history": [
                {
                    "batch_id": h["batch_id"],
                    "sample_indices": h["sample_indices"],
                    "committed_samples": h["committed_samples"],
                    "weights": h["weights_after"],
                }
                for h in self.history
            ],
            "counters": {
                "accepted_reports": self.accepted_reports,
                "stale_reports": self.stale_reports,
                "duplicate_reports": self.duplicate_reports,
                "held_reports": self.held_reports,
            },
            "verification": self.verification,
        }


# --------------------------------------------------------------------------
# Coordinator operations.  All mutate the Run while holding run.lock.
# --------------------------------------------------------------------------


def _maybe_commit(run: Run) -> Optional[dict]:
    """Atomically commit the current batch if complete and nothing is held."""
    if not run.shards or not run.batch_complete() or run.held_shards():
        return None
    if any(s.status != "reported" for s in run.shards):
        return None

    gradients = [s.report["gradient"] for s in run.shards]
    counts = [len(s.sample_indices) for s in run.shards]
    combined = combine_slice_gradients(gradients, counts)

    weights_before = run.weights.copy()
    weights_after = weights_before - run.learning_rate * combined
    committed_samples = run.committed_samples + sum(counts)
    sample_indices = [i for s in run.shards for i in s.sample_indices]
    batch_id = run.batch_index

    # Single atomic step: weights, per-slice status, sample progress, history.
    run.weights = weights_after
    run.committed_samples = committed_samples
    for s in run.shards:
        s.status = "committed"
    run.history.append(
        {
            "batch_id": batch_id,
            "sample_indices": sample_indices,
            "committed_samples": committed_samples,
            "weights_before": [float(v) for v in weights_before],
            "weights_after": [float(v) for v in weights_after],
        }
    )

    if run.batch_index + 1 < len(dataset.BATCH_BOUNDARIES):
        run.prepare_batch(run.batch_index + 1)
    else:
        run.finished = True
    return run.history[-1]


def _validate_report(run: Run, shard: Shard, worker_id: str, attempt: int) -> None:
    if shard.status in ("committed",):
        run.duplicate_reports += 1
        raise HTTPException(status_code=409, detail="slice already committed")
    if shard.status == "reported":
        run.duplicate_reports += 1
        raise HTTPException(status_code=409, detail="duplicate report for slice")
    if shard.worker_id != worker_id or shard.attempt != attempt:
        run.stale_reports += 1
        raise HTTPException(
            status_code=409,
            detail={
                "reason": "stale_report",
                "expected_worker": shard.worker_id,
                "expected_attempt": shard.attempt,
                "received_worker": worker_id,
                "received_attempt": attempt,
            },
        )


def submit_report(run: Run, payload: dict) -> dict:
    with run.lock:
        batch_id = int(payload["batch_id"])
        if batch_id != run.batch_index:
            run.stale_reports += 1
            raise HTTPException(status_code=409, detail="stale batch")
        shard = run.shard(str(payload["shard_id"]))
        _validate_report(
            run, shard, str(payload["worker_id"]), int(payload["attempt"])
        )

        features = dataset.FEATURES[shard.sample_indices]
        labels = dataset.LABELS[shard.sample_indices]
        # Accept a worker-reported gradient only if it matches the slice the
        # coordinator assigned (guards against re-computed / misrouted work).
        expected = slice_gradient(run.weights, features, labels)
        gradient = np.asarray(payload["gradient"], dtype=np.float64)
        if gradient.shape != (WEIGHT_LEN,) or not np.all(np.isfinite(gradient)):
            raise HTTPException(status_code=422, detail="malformed gradient")
        if int(payload["sample_count"]) != len(shard.sample_indices):
            raise HTTPException(status_code=422, detail="sample_count mismatch")
        if list(payload["sample_indices"]) != shard.sample_indices:
            raise HTTPException(status_code=422, detail="sample_indices mismatch")
        if not np.allclose(
            gradient, expected, rtol=1e-12, atol=1e-12
        ):
            raise HTTPException(status_code=422, detail="gradient does not match slice")

        shard.report = {
            "gradient": [float(v) for v in gradient],
            "worker_id": shard.worker_id,
            "attempt": shard.attempt,
        }
        shard.status = "reported"
        run.accepted_reports += 1
        if shard.held:
            run.held_reports += 1

        committed = _maybe_commit(run)
        return {
            "accepted": True,
            "shard": shard.public(),
            "held": shard.held,
            "committed": committed is not None,
            "committed_batch": None if committed is None else committed["batch_id"],
            "finished": run.finished,
            "weights": [float(v) for v in run.weights],
            "committed_samples": run.committed_samples,
        }


def set_hold(run: Run, shard_id: str, held: bool) -> dict:
    with run.lock:
        shard = run.shard(shard_id)
        if shard.status == "committed":
            raise HTTPException(status_code=409, detail="slice already committed")
        if held:
            if shard.held:
                return {"shard": shard.public(), "committed": False}
            if run.held_shards():
                raise HTTPException(
                    status_code=409,
                    detail="only one slice may be held at a time",
                )
            shard.held = True
        else:
            shard.held = False
        committed = _maybe_commit(run)
        return {
            "shard": shard.public(),
            "committed": committed is not None,
            "committed_batch": None if committed is None else committed["batch_id"],
            "finished": run.finished,
            "weights": [float(v) for v in run.weights],
            "committed_samples": run.committed_samples,
        }


def resize_workers(run: Run, count: int) -> dict:
    with run.lock:
        if not 1 <= count <= MAX_WORKERS:
            raise HTTPException(
                status_code=422, detail=f"num_workers must be 1..{MAX_WORKERS}"
            )
        old = set(run.active_workers())
        run.num_workers = count
        kept = set(run.active_workers())
        # Any slice that has not reported yet is re-leased across the new
        # worker pool.  Old leases are fenced by an attempt bump, so a late
        # reply from a worker that is gone (or from a lease we replaced) is
        # rejected rather than counted.  We never wait for old workers.
        for s in run.shards:
            if s.status == "assigned":
                s.status = "pending"
                s.worker_id = None
        run._dispatch_pending()
        committed = _maybe_commit(run)
        return {
            "num_workers": run.num_workers,
            "active_workers": run.active_workers(),
            "removed_workers": sorted(old - kept),
            "shards": [s.public() for s in run.shards],
            "committed": committed is not None,
            "committed_batch": None if committed is None else committed["batch_id"],
            "finished": run.finished,
            "weights": [float(v) for v in run.weights],
            "committed_samples": run.committed_samples,
        }
