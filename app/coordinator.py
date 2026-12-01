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
from .quota import QuotaExceeded, quota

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
    # Sample-quota participation.  An enrolled run reserves every whole batch
    # against the process-wide budget before its first slice is dispatched.
    quota_enrolled: bool = False
    # True while the current batch could not be reserved (and therefore has no
    # shards / leases).  Cleared by a successful retry_quota().
    quota_blocked: bool = False
    last_quota_error: Optional[dict] = None
    # Cancellation is terminal: reservations are released and later reports
    # from in-flight workers are rejected.
    cancelled: bool = False
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    # ----- derived helpers -------------------------------------------------
    def active_workers(self) -> List[str]:
        return [f"worker-{i}" for i in range(self.num_workers)]

    def current_batch_size(self) -> int:
        start, end = dataset.BATCH_BOUNDARIES[self.batch_index]
        return end - start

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
        """Prepare a batch: reserve its whole-batch quota, then dispatch shards.

        For quota-enrolled runs the reservation for the *entire* batch happens
        before any slice is leased.  If the budget cannot cover the batch the
        run is left ``quota_blocked`` with no shards and no leases, so no work
        is dispatched until :meth:`retry_quota` succeeds.
        """
        self.batch_index = batch_index
        self.shards = []
        if self.quota_enrolled:
            amount = self.current_batch_size()
            try:
                quota.reserve(self.run_id, batch_index, amount)
            except QuotaExceeded as exc:
                self.quota_blocked = True
                self.last_quota_error = {
                    "reason": "sample_quota_exhausted",
                    "batch_id": batch_index,
                    "requested": exc.requested,
                    "available": exc.available,
                    "limit": exc.limit,
                    "reserved": exc.reserved,
                    "used": exc.used,
                }
                return
        self.quota_blocked = False
        self.last_quota_error = None
        self._build_and_dispatch(batch_index)

    def retry_quota(self) -> dict:
        """Retry the reservation of the batch that previously got blocked.

        The original batch is retried unchanged (same batch id, same slices);
        only the budget has hopefully been freed in the meantime.
        """
        if self.cancelled:
            raise HTTPException(status_code=409, detail="run has been cancelled")
        if self.finished:
            return {"retried": False, "reason": "run already finished"}
        if not self.quota_enrolled:
            return {"retried": False, "reason": "run does not use the sample quota"}
        if not self.quota_blocked:
            return {"retried": False, "reason": "no blocked batch to retry"}
        batch_index = self.batch_index
        amount = self.current_batch_size()
        try:
            quota.reserve(self.run_id, batch_index, amount)
        except QuotaExceeded as exc:
            self.last_quota_error = {
                "reason": "sample_quota_exhausted",
                "batch_id": batch_index,
                "requested": exc.requested,
                "available": exc.available,
                "limit": exc.limit,
                "reserved": exc.reserved,
                "used": exc.used,
            }
            raise HTTPException(
                status_code=503,
                detail=self.last_quota_error,
                headers={"Retry-After": "5"},
            )
        self.quota_blocked = False
        self.last_quota_error = None
        self._build_and_dispatch(batch_index)
        return {
            "retried": True,
            "batch_id": batch_index,
            "reserved": amount,
            "shards": [s.public() for s in self.shards],
        }

    def _build_and_dispatch(self, batch_index: int) -> None:
        start, _ = dataset.BATCH_BOUNDARIES[batch_index]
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
        state = {
            "run_id": self.run_id,
            "num_workers": self.num_workers,
            "active_workers": self.active_workers(),
            "finished": self.finished,
            "cancelled": self.cancelled,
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
        if self.quota_enrolled:
            state["quota"] = quota.run_view(self.run_id)
            state["quota"]["blocked"] = self.quota_blocked
            state["quota"]["last_error"] = self.last_quota_error
        else:
            state["quota"] = {"enrolled": False}
        return state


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
    # The whole-batch reservation only becomes "used" here, at the single
    # commit point.  It must happen before the next batch's reservation.
    if run.quota_enrolled:
        quota.commit(run.run_id, batch_id)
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
        # prepare_batch() reserves the next whole batch before dispatching it;
        # a budget shortfall leaves the run quota_blocked with no shards.
        run.prepare_batch(run.batch_index + 1)
    else:
        run.finished = True
        if run.quota_enrolled:
            # A finished job no longer occupies any budget.
            quota.release_run(run.run_id)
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
        if run.cancelled:
            # Cancellation won first: every later report is refused, even one
            # whose slice would otherwise have completed the batch.
            raise HTTPException(status_code=409, detail="run has been cancelled")
        batch_id = int(payload["batch_id"])
        if batch_id != run.batch_index:
            run.stale_reports += 1
            raise HTTPException(status_code=409, detail="stale batch")
        if run.quota_blocked:
            # No slice was ever dispatched for this batch: there is nothing to
            # report until the reservation retry succeeds.
            raise HTTPException(
                status_code=503,
                detail={
                    "reason": "sample_quota_exhausted",
                    **(run.last_quota_error or {}),
                },
                headers={"Retry-After": "5"},
            )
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
        if run.cancelled:
            raise HTTPException(status_code=409, detail="run has been cancelled")
        if run.quota_blocked:
            raise HTTPException(
                status_code=503,
                detail={
                    "reason": "sample_quota_exhausted",
                    **(run.last_quota_error or {}),
                },
            )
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
        if run.cancelled:
            raise HTTPException(status_code=409, detail="run has been cancelled")
        if not 1 <= count <= MAX_WORKERS:
            raise HTTPException(
                status_code=422, detail=f"num_workers must be 1..{MAX_WORKERS}"
            )
        if run.quota_blocked:
            # No leases exist while blocked; remember the desired pool size so
            # the retried batch dispatches across it.
            run.num_workers = count
            raise HTTPException(
                status_code=503,
                detail={
                    "reason": "sample_quota_exhausted",
                    **(run.last_quota_error or {}),
                },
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


def cancel_run(run: Run) -> dict:
    """Cancel a run and release the reservations of its uncommitted batches.

    Batches already committed keep their recorded usage inside the run's
    history; the run's whole current budget footprint (the open reservation
    plus any committed usage still attributed to it) is handed back to the
    pool so blocked jobs can retry.  Cancellation is terminal: later reports,
    holds, resizes and retries are rejected with 409.
    """
    with run.lock:
        if run.cancelled:
            return {
                "cancelled": True,
                "already_cancelled": True,
                "released": {"released_reserved": 0, "released_used": 0},
            }
        if run.finished:
            raise HTTPException(status_code=409, detail="run already finished")
        run.cancelled = True
        # Drop leases so no shard looks dispatchable anymore.
        for s in run.shards:
            if s.status == "assigned":
                s.status = "pending"
                s.worker_id = None
        if run.quota_enrolled:
            released = quota.release_run(run.run_id)
        else:
            released = {"released_reserved": 0, "released_used": 0}
        return {
            "cancelled": True,
            "already_cancelled": False,
            "released": released,
            "committed_samples": run.committed_samples,
        }
