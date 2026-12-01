"""FastAPI service for the elastic, batch-synchronous linear classifier drill."""

from __future__ import annotations

import itertools
import threading
import uuid
from typing import Annotated, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import dataset, reference
from .coordinator import (
    MAX_WORKERS,
    Run,
    cancel_run,
    resize_workers,
    set_hold,
    submit_report,
)
from .quota import quota
from .worker import Assignment, build_report

app = FastAPI(
    title="Elastic Batch-Synchronous Linear Classifier",
    description=(
        "Training drill: fixed global sample order, whole-batch gradient "
        "updates, simulated workers that can be resized mid-batch, one report "
        "slice may be withheld, late/stale reports are ignored, and a "
        "process-wide sample quota is reserved per whole batch."
    ),
    version="1.1.0",
)

_runs: Dict[str, Run] = {}
_runs_lock = threading.Lock()
_run_ids = itertools.count(1)


# --------------------------------------------------------------------------
# Request / response models
# --------------------------------------------------------------------------


class CreateRunRequest(BaseModel):
    num_workers: int = Field(default=MAX_WORKERS, ge=1, le=MAX_WORKERS)
    learning_rate: float = Field(default=0.5, gt=0.0, le=2.0)
    use_quota: bool = Field(
        default=False,
        description="Join the process-wide sample quota and reserve per whole batch.",
    )


class ResizeRequest(BaseModel):
    num_workers: int = Field(ge=1, le=MAX_WORKERS)


class HoldRequest(BaseModel):
    held: bool = True


class AssignRequest(BaseModel):
    worker_id: str
    batch_id: Optional[int] = None


class ReportRequest(BaseModel):
    batch_id: int
    shard_id: str
    worker_id: str
    attempt: int
    sample_indices: Annotated[List[int], Field(min_length=1)]
    sample_count: Annotated[int, Field(ge=1)]
    gradient: Annotated[List[float], Field(min_length=5, max_length=5)]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _get_run(run_id: str) -> Run:
    run = _runs.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"unknown run {run_id!r}")
    return run


def _roundtrip(run: Run) -> None:
    """Simulated workers answer every outstanding lease for the current batch.

    A held slice is not answered by the simulated workers: its result stays
    withheld until the hold is released, so the batch cannot commit.  A lease
    whose attempt was superseded by a resize is skipped, and a rejected (409)
    report is dropped as a late reply.
    """
    if run.finished or run.cancelled or run.quota_blocked:
        return
    leases = [
        Assignment(
            batch_id=run.batch_index,
            shard_id=s.shard_id,
            worker_id=s.worker_id,
            attempt=s.attempt,
            sample_indices=s.sample_indices,
        )
        for s in run.shards
        if s.status == "assigned" and not s.held
    ]
    for assignment in leases:
        shard = run.shard(assignment.shard_id)
        if shard.status != "assigned" or shard.attempt != assignment.attempt:
            continue
        payload = build_report(assignment, run.weights.copy())
        try:
            submit_report(run, payload)
        except HTTPException as exc:
            if exc.status_code != 409:
                raise


@app.get("/health")
def health():
    return {
        "status": "ok",
        "max_workers": MAX_WORKERS,
        "sample_quota_limit": quota.limit,
    }


@app.get("/quota")
def get_quota():
    """Process-wide sample budget: limit, reserved, used, remaining balance."""
    return quota.snapshot()


@app.get("/dataset")
def get_dataset():
    return {
        "n_samples": dataset.N_SAMPLES,
        "feature_dim": dataset.FEATURES.shape[1],
        "classes": sorted({int(v) for v in dataset.LABELS}),
        "global_order": [
            {
                "index": i,
                "features": [float(v) for v in dataset.FEATURES[i]],
                "label": int(dataset.LABELS[i]),
            }
            for i in range(dataset.N_SAMPLES)
        ],
        "batches": [
            {
                "batch_id": b,
                "sample_indices": list(range(*dataset.BATCH_BOUNDARIES[b])),
                "shards": [
                    {
                        "shard_id": f"b{b}-s{k}",
                        "sample_indices": list(
                            range(dataset.BATCH_BOUNDARIES[b][0] + a,
                                  dataset.BATCH_BOUNDARIES[b][0] + b2)
                        ),
                    }
                    for k, (a, b2) in enumerate(dataset.BATCH_SHARDS[b])
                ],
            }
            for b in range(len(dataset.BATCH_BOUNDARIES))
        ],
    }


@app.get("/reference")
def get_reference(learning_rate: float = 0.5):
    if not 0.0 < learning_rate <= 2.0:
        raise HTTPException(status_code=422, detail="invalid learning_rate")
    return reference.reference_run(learning_rate)


@app.post("/runs", status_code=201)
def create_run(req: CreateRunRequest):
    with _runs_lock:
        run_id = f"run-{next(_run_ids):04d}-{uuid.uuid4().hex[:6]}"
        run = Run(
            run_id=run_id,
            num_workers=req.num_workers,
            learning_rate=req.learning_rate,
            quota_enrolled=req.use_quota,
        )
        # prepare_batch() reserves the whole first batch before any slice is
        # dispatched; a budget shortfall leaves the run quota_blocked (still
        # 201 — the job exists and can retry its original batch later).
        run.prepare_batch(0)
        _runs[run_id] = run
    return run.public_state()


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    run = _get_run(run_id)
    with run.lock:
        return run.public_state()


@app.post("/runs/{run_id}/assign")
def assign(run_id: str, req: AssignRequest):
    """Return the lease (shard, worker, attempt, sample indices) for a worker.

    Leases are created by the coordinator when a batch is prepared or resized;
    this endpoint simply hands them back so simulated workers know what to
    compute.  Submitting a lease with a stale attempt is rejected by /report.
    Manual assignment and automatic training share the same quota rules: a
    blocked batch answers 503 with the quota gap so the caller can retry.
    """
    run = _get_run(run_id)
    with run.lock:
        if run.cancelled:
            raise HTTPException(status_code=409, detail="run has been cancelled")
        if run.finished:
            return {"finished": True, "assignment": None}
        if run.quota_blocked:
            raise HTTPException(
                status_code=503,
                detail={
                    "reason": "sample_quota_exhausted",
                    **(run.last_quota_error or {}),
                },
                headers={"Retry-After": "5"},
            )
        wanted = run.batch_index if req.batch_id is None else req.batch_id
        if wanted != run.batch_index:
            raise HTTPException(status_code=409, detail="stale batch")
        leases = []
        for shard in run.shards:
            if shard.status != "assigned":
                continue
            if shard.worker_id != req.worker_id:
                continue
            leases.append(
                {
                    "batch_id": run.batch_index,
                    "shard_id": shard.shard_id,
                    "worker_id": shard.worker_id,
                    "attempt": shard.attempt,
                    "sample_indices": shard.sample_indices,
                    "weights": [float(v) for v in run.weights],
                }
            )
        return {"finished": False, "batch_id": run.batch_index, "assignments": leases}


@app.post("/runs/{run_id}/report")
def report(run_id: str, req: ReportRequest):
    run = _get_run(run_id)
    result = submit_report(
        run,
        {
            "batch_id": req.batch_id,
            "shard_id": req.shard_id,
            "worker_id": req.worker_id,
            "attempt": req.attempt,
            "sample_indices": req.sample_indices,
            "sample_count": req.sample_count,
            "gradient": req.gradient,
        },
    )
    if result["finished"]:
        with run.lock:
            run.verification = reference.verify(run)
    result["state"] = run.public_state()
    return result


@app.post("/runs/{run_id}/hold/{shard_id}")
def hold(run_id: str, shard_id: str, req: HoldRequest = HoldRequest()):
    run = _get_run(run_id)
    result = set_hold(run, shard_id, req.held)
    result["state"] = run.public_state()
    return result


@app.post("/runs/{run_id}/workers")
def resize(run_id: str, req: ResizeRequest):
    run = _get_run(run_id)
    result = resize_workers(run, req.num_workers)
    result["state"] = run.public_state()
    return result


@app.post("/runs/{run_id}/retry_quota")
def retry_quota(run_id: str):
    """Retry reserving the original batch after a sample-quota shortfall."""
    run = _get_run(run_id)
    with run.lock:
        result = run.retry_quota()
        result["state"] = run.public_state()
        return result


@app.post("/runs/{run_id}/cancel")
def cancel(run_id: str):
    """Cancel the job and release its uncommitted batch reservations."""
    run = _get_run(run_id)
    with run.lock:
        result = cancel_run(run)
        result["state"] = run.public_state()
        result["quota"] = quota.snapshot()
        return result


@app.post("/runs/{run_id}/step")
def step(run_id: str):
    """Run one simulated worker round-trip (both worker types).

    Convenience for the drill / example scripts: all currently leased slices
    are computed and reported.  Slices held back are not reported; a stale
    lease produces a 409 that is silently dropped, exactly like a late reply.
    A quota-blocked or cancelled run simply returns its state unchanged, so
    automatic training follows the same quota rules as manual assignment.
    """
    run = _get_run(run_id)
    with run.lock:
        _roundtrip(run)
        if run.finished and run.verification is None:
            run.verification = reference.verify(run)
        return run.public_state()


@app.post("/runs/{run_id}/run_to_completion")
def run_to_completion(run_id: str):
    run = _get_run(run_id)
    with run.lock:
        for _ in range(1000):
            if run.finished:
                break
            before = (run.batch_index, run.committed_samples, len(run.history))
            _roundtrip(run)
            after = (run.batch_index, run.committed_samples, len(run.history))
            if after == before:
                break  # blocked (held slice / no lease can progress)
        if run.finished:
            run.verification = reference.verify(run)
        state = run.public_state()
    state["blocked_by_hold"] = list(state["held_shards"])
    return state


@app.get("/runs/{run_id}/verify")
def verify_run(run_id: str):
    run = _get_run(run_id)
    with run.lock:
        if not run.finished:
            raise HTTPException(status_code=409, detail="run not finished")
        run.verification = reference.verify(run)
        return run.verification
