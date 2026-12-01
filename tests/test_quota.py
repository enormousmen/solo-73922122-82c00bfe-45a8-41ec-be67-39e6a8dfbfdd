"""Sample-quota scenarios: whole-batch reservation, contention, cancel/retry.

These tests drive the HTTP API exactly like an operator would, plus a few
coordinator-level race tests for the commit-vs-cancel ordering.
"""

import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.dataset import DATASET
from app.main import app
from app.model import slice_gradient
from app.quota import quota


@pytest.fixture(autouse=True)
def reset_quota():
    quota.configure(30)
    yield
    quota.configure(30)


@pytest.fixture()
def client():
    return TestClient(app)


def _new_run(client, *, use_quota=True, workers=3):
    r = client.post("/runs", json={"num_workers": workers, "use_quota": use_quota})
    assert r.status_code == 201
    return r.json()


def _all_leases(client, run_id, num_workers):
    leases = []
    for w in (f"worker-{i}" for i in range(num_workers)):
        r = client.post(f"/runs/{run_id}/assign", json={"worker_id": w})
        assert r.status_code == 200
        leases.extend(r.json()["assignments"])
    return leases


def _report_lease(client, run_id, lease):
    w = np.asarray(lease["weights"], dtype=np.float64)
    idx = lease["sample_indices"]
    gradient = slice_gradient(w, DATASET[idx, :4], DATASET[idx, 4])
    return client.post(
        f"/runs/{run_id}/report",
        json={
            "batch_id": lease["batch_id"],
            "shard_id": lease["shard_id"],
            "worker_id": lease["worker_id"],
            "attempt": lease["attempt"],
            "sample_indices": idx,
            "sample_count": len(idx),
            "gradient": [float(v) for v in gradient],
        },
    )


def _commit_batch(client, run_id, num_workers, *, hold=None):
    """Round-trip every current lease; optionally hold one slice first."""
    leases = _all_leases(client, run_id, num_workers)
    if hold is not None:
        assert client.post(
            f"/runs/{run_id}/hold/{hold}", json={"held": True}
        ).status_code == 200
    for lease in leases:
        assert _report_lease(client, run_id, lease).status_code == 200
    if hold is not None:
        released = client.post(f"/runs/{run_id}/hold/{hold}", json={"held": False})
        assert released.status_code == 200
        assert released.json()["committed"] is True


def _drive_to_completion(client, run_id, num_workers):
    for _ in range(20):
        state = client.get(f"/runs/{run_id}").json()
        if state["finished"] or state["cancelled"] or state["quota"].get("blocked"):
            return state
        _commit_batch(client, run_id, num_workers)
    return client.get(f"/runs/{run_id}").json()


# --------------------------------------------------------------------------
# Configuration / introspection
# --------------------------------------------------------------------------


def test_health_and_quota_endpoint_expose_limit(client):
    health = client.get("/health").json()
    assert health["sample_quota_limit"] == 30
    snap = client.get("/quota").json()
    assert snap == {
        "limit": 30,
        "reserved": 0,
        "used": 0,
        "available": 30,
        "total_committed": 0,
        "runs": {},
    }


def test_run_state_carries_quota_block(client):
    run = _new_run(client, use_quota=True)
    q = run["quota"]
    assert q["enrolled"] is True
    assert q["reserved"] == 4  # whole first batch reserved before dispatch
    assert q["used"] == 0
    assert q["blocked"] is False
    assert q["reservations"] == [{"batch_id": 0, "amount": 4}]
    snap = client.get("/quota").json()
    assert snap["reserved"] == 4 and snap["available"] == 26


def test_non_enrolled_run_ignores_quota(client):
    run = _new_run(client, use_quota=False)
    assert run["quota"] == {"enrolled": False}
    state = client.post(f"/runs/{run['run_id']}/run_to_completion").json()
    assert state["verification"]["ok"] is True
    snap = client.get("/quota").json()
    assert snap["reserved"] == 0 and snap["used"] == 0 and snap["available"] == 30


# --------------------------------------------------------------------------
# Reservation before dispatch, and the blocked state
# --------------------------------------------------------------------------


def test_batch_not_dispatched_when_quota_cannot_cover_it(client):
    quota.configure(3)  # smaller than the smallest batch (4 samples)
    run = _new_run(client)
    assert run["shards"] == []
    assert run["quota"]["blocked"] is True
    assert run["quota"]["last_error"]["reason"] == "sample_quota_exhausted"
    assert run["quota"]["last_error"]["requested"] == 4
    assert run["quota"]["last_error"]["available"] == 3
    # No lease can be handed out while blocked.
    r = client.post(f"/runs/{run['run_id']}/assign", json={"worker_id": "worker-0"})
    assert r.status_code == 503
    assert r.headers.get("retry-after") == "5"
    # Nothing was reserved, so nothing is occupied.
    snap = client.get("/quota").json()
    assert snap["reserved"] == 0 and snap["available"] == 3
    # Retrying while still exhausted fails the same way.
    r = client.post(f"/runs/{run['run_id']}/retry_quota")
    assert r.status_code == 503


def test_retry_original_batch_succeeds_after_budget_freed(client):
    quota.configure(4)
    blocked = _new_run(client)
    rid = blocked["run_id"]
    assert blocked["quota"]["blocked"] is False
    # The whole 4-sample budget is now reserved; a second job cannot start.
    other = _new_run(client)
    assert other["quota"]["blocked"] is True
    assert other["current_batch"] == 0  # original batch remembered
    assert client.post(f"/runs/{other['run_id']}/retry_quota").status_code == 503
    # Cancel the first job: its reservation returns to the pool.
    cancelled = client.post(f"/runs/{rid}/cancel").json()
    assert cancelled["released"] == {"released_reserved": 4, "released_used": 0}
    # The blocked job retries its *original* batch and gets shards now.
    retried = client.post(f"/runs/{other['run_id']}/retry_quota").json()
    assert retried["retried"] is True
    assert retried["batch_id"] == 0 and retried["reserved"] == 4
    assert len(retried["shards"]) == 3
    state = client.get(f"/runs/{other['run_id']}").json()
    assert state["quota"]["blocked"] is False and state["quota"]["reserved"] == 4


def test_reserved_becomes_used_only_on_whole_batch_commit(client):
    quota.configure(12)
    run = _new_run(client)
    rid = run["run_id"]
    # Hold one slice: reports land but the batch cannot commit / charge usage.
    leases = _all_leases(client, rid, 3)
    assert client.post(f"/runs/{rid}/hold/b0-s1", json={"held": True}).status_code == 200
    for lease in leases:
        assert _report_lease(client, rid, lease).status_code == 200
    snap = client.get("/quota").json()
    assert snap["reserved"] == 4 and snap["used"] == 0
    state = client.get(f"/runs/{rid}").json()
    assert state["committed_samples"] == 0
    # Releasing the hold commits the whole batch: reservation -> used, and the
    # next whole batch (5 samples) is reserved before it is dispatched.
    released = client.post(f"/runs/{rid}/hold/b0-s1", json={"held": False}).json()
    assert released["committed"] is True
    snap = client.get("/quota").json()
    assert snap["used"] == 4 and snap["reserved"] == 5
    assert snap["total_committed"] == 4
    assert snap["available"] == 3


def test_redispatch_and_duplicate_reports_reuse_one_reservation(client):
    quota.configure(12)
    run = _new_run(client, workers=3)
    rid = run["run_id"]
    leases = _all_leases(client, rid, 3)
    first = leases[0]
    assert _report_lease(client, rid, first).status_code == 200
    # A duplicate report must not change quota accounting.
    assert _report_lease(client, rid, first).status_code == 409
    # Resizing re-dispatches the remaining slices under the same reservation.
    assert client.post(f"/runs/{rid}/workers", json={"num_workers": 1}).status_code == 200
    snap = client.get("/quota").json()
    assert snap["reserved"] == 4 and snap["used"] == 0
    state = _drive_to_completion(client, rid, 1)
    assert state["cancelled"] is False
    # Under a 12-sample cap the run eventually blocks (or sits mid-batch); in
    # every case reserved + used never exceeds the limit and only the single
    # original reservation was ever taken (no extra charge on resize/dup).
    snap = client.get("/quota").json()
    assert snap["used"] == state["committed_samples"]
    if state["quota"].get("blocked"):
        assert snap["reserved"] == 0
        assert state["quota"]["enrolled"] is True
    else:
        assert snap["reserved"] > 0
    assert snap["reserved"] + snap["used"] <= 12
    assert snap["total_committed"] == state["committed_samples"]


def test_enrolled_run_full_lifecycle_releases_footprint_on_finish(client):
    quota.configure(30)
    run = _new_run(client)
    rid = run["run_id"]
    final = _drive_to_completion(client, rid, 3)
    assert final["finished"] is True
    assert final["verification"]["ok"] is True
    snap = client.get("/quota").json()
    # All 30 samples were counted as used over the run's life ...
    assert snap["total_committed"] == 30
    # ... but a finished job holds no footprint, so the full budget is reusable.
    assert snap["reserved"] == 0 and snap["used"] == 0 and snap["available"] == 30
    assert snap["runs"] == {}


def test_cancel_releases_uncommitted_reservation_and_keeps_history(client):
    quota.configure(12)
    run = _new_run(client)
    rid = run["run_id"]
    _commit_batch(client, rid, 3)  # batch 0 (4) used, batch 1 (5) reserved
    snap = client.get("/quota").json()
    assert snap["used"] == 4 and snap["reserved"] == 5
    # Hold a slice of batch 1, report the others, then cancel mid-batch.
    leases = _all_leases(client, rid, 3)
    held = leases[-1]["shard_id"]
    client.post(f"/runs/{rid}/hold/{held}", json={"held": True})
    for lease in leases:
        _report_lease(client, rid, lease)
    result = client.post(f"/runs/{rid}/cancel").json()
    assert result["cancelled"] is True
    # The uncommitted batch reservation (5) and prior used footprint (4) free.
    assert result["released"] == {"released_reserved": 5, "released_used": 4}
    assert result["committed_samples"] == 4  # committed history is retained
    snap = client.get("/quota").json()
    assert snap["reserved"] == 0 and snap["used"] == 0 and snap["available"] == 12


def test_report_after_cancel_is_rejected_even_if_it_would_commit(client):
    quota.configure(12)
    run = _new_run(client)
    rid = run["run_id"]
    leases = _all_leases(client, rid, 3)
    # Report every slice except the last, keeping its payload to send later.
    for lease in leases[:-1]:
        assert _report_lease(client, rid, lease).status_code == 200
    last = leases[-1]
    assert client.post(f"/runs/{rid}/cancel").status_code == 200
    # The late "last slice" report must be refused: cancellation won.
    resp = _report_lease(client, rid, last)
    assert resp.status_code == 409
    assert resp.json()["detail"] == "run has been cancelled"
    state = client.get(f"/runs/{rid}").json()
    assert state["cancelled"] is True and state["committed_samples"] == 0
    # All follow-up control calls are refused as well.
    assert client.post(f"/runs/{rid}/retry_quota").status_code == 409
    assert client.post(f"/runs/{rid}/workers", json={"num_workers": 1}).status_code == 409
    assert client.post(
        f"/runs/{rid}/hold/b0-s0", json={"held": True}
    ).status_code == 409


def test_last_report_that_commits_first_keeps_the_usage(client):
    """Race ordering: if the final-slice report commits first, cancel loses."""
    from app.coordinator import Run, cancel_run, submit_report
    from app.model import slice_gradient as sg

    quota.configure(12)
    run = Run(run_id="race-commit", num_workers=3, quota_enrolled=True)
    run.prepare_batch(0)
    payloads = []
    for shard in run.shards:
        idx = shard.sample_indices
        payloads.append(
            {
                "batch_id": 0,
                "shard_id": shard.shard_id,
                "worker_id": shard.worker_id,
                "attempt": shard.attempt,
                "sample_indices": idx,
                "sample_count": len(idx),
                "gradient": [
                    float(v)
                    for v in sg(run.weights.copy(), DATASET[idx, :4], DATASET[idx, 4])
                ],
            }
        )
    for payload in payloads:
        submit_report(run, payload)  # last one commits batch 0
    assert run.history and run.committed_samples == 4
    # Cancel after the commit: reservation of batch 0 is already used.
    result = cancel_run(run)
    assert result["released"]["released_reserved"] == 5  # batch 1 reservation
    assert result["released"]["released_used"] == 4      # batch 0 usage handed back
    snap = quota.snapshot()
    assert snap["reserved"] == 0 and snap["used"] == 0
    assert snap["total_committed"] == 4  # audit counter still records the commit


def test_cancel_and_commit_are_serialized_under_the_run_lock(client):
    """Whichever operation takes the run lock first wins, never both."""
    from app.coordinator import Run, cancel_run, submit_report
    from fastapi import HTTPException
    from app.model import slice_gradient as sg

    quota.configure(12)
    outcomes = []

    def make_run(seed):
        run = Run(run_id=f"race-{seed}", num_workers=3, quota_enrolled=True)
        run.prepare_batch(0)
        payloads = []
        for shard in run.shards:
            idx = shard.sample_indices
            payloads.append(
                {
                    "batch_id": 0,
                    "shard_id": shard.shard_id,
                    "worker_id": shard.worker_id,
                    "attempt": shard.attempt,
                    "sample_indices": idx,
                    "sample_count": len(idx),
                    "gradient": [
                        float(v)
                        for v in sg(
                            run.weights.copy(), DATASET[idx, :4], DATASET[idx, 4]
                        )
                    ],
                }
            )
        return run, payloads

    for seed in range(20):
        run, payloads = make_run(seed)
        for payload in payloads[:-1]:
            submit_report(run, payload)
        last = payloads[-1]
        barrier = threading.Barrier(2)

        def report():
            barrier.wait()
            try:
                submit_report(run, last)
                outcomes.append("committed")
            except HTTPException as exc:
                outcomes.append(("rejected", exc.status_code))

        def cancel():
            barrier.wait()
            try:
                cancel_run(run)
                outcomes.append("cancelled")
            except HTTPException as exc:
                outcomes.append(("cancel_rejected", exc.status_code))

        t1 = threading.Thread(target=report)
        t2 = threading.Thread(target=cancel)
        t1.start(); t2.start(); t1.join(); t2.join()

        if run.cancelled:
            assert run.committed_samples == 0
        else:
            assert run.committed_samples == 4 and run.history
        # The ledger must be internally consistent regardless of ordering.
        snap = quota.snapshot()
        assert snap["reserved"] >= 0 and snap["used"] >= 0
        assert snap["reserved"] + snap["used"] <= snap["limit"]
        quota.configure(12)


def test_concurrent_job_creation_never_overcommits_the_budget(client):
    quota.configure(12)
    created = []
    errors = []
    barrier = threading.Barrier(8)

    def create(i):
        barrier.wait()
        try:
            r = client.post("/runs", json={"num_workers": 1, "use_quota": True})
            created.append(r.json())
        except Exception as exc:  # pragma: no cover - surfaced as failure
            errors.append(exc)

    threads = [threading.Thread(target=create, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    snap = client.get("/quota").json()
    # Footprint can never exceed the limit, even under parallel creation.
    assert snap["reserved"] + snap["used"] <= 12
    running = [r for r in created if not r["quota"].get("blocked")]
    blocked = [r for r in created if r["quota"].get("blocked")]
    assert sum(r["quota"]["reserved"] for r in running) == snap["reserved"]
    assert len(blocked) == 8 - len(running)
    # Free everything, then every blocked job can retry its original batch.
    for r in running:
        assert client.post(f"/runs/{r['run_id']}/cancel").status_code == 200
    for r in blocked:
        resp = client.post(f"/runs/{r['run_id']}/retry_quota")
        assert resp.status_code == 200
        assert resp.json()["retried"] is True
        client.post(f"/runs/{r['run_id']}/cancel")
    snap = client.get("/quota").json()
    assert snap["reserved"] == 0 and snap["used"] == 0 and snap["available"] == 12


def test_blocked_run_does_not_advance_under_auto_training(client):
    quota.configure(4)
    first = _new_run(client)
    blocked = _new_run(client)
    assert blocked["quota"]["blocked"] is True
    # Automatic training endpoints simply report the blocked state, no crash.
    step = client.post(f"/runs/{blocked['run_id']}/step").json()
    assert step["committed_samples"] == 0
    done = client.post(f"/runs/{blocked['run_id']}/run_to_completion").json()
    assert done["finished"] is False
    assert done["quota"]["blocked"] is True
    # Meanwhile the other job can still take leases and make progress.
    leases = _all_leases(client, first["run_id"], 3)
    for lease in leases:
        assert _report_lease(client, first["run_id"], lease).status_code == 200
    state = client.get(f"/runs/{first['run_id']}").json()
    assert state["committed_samples"] == 4


def test_quota_rejects_oversized_reservation_and_accepts_smaller_batch_later(client):
    quota.configure(4)
    run = _new_run(client)
    rid = run["run_id"]
    _commit_batch(client, rid, 3)  # 4 used; next batch needs 5 -> blocked
    state = client.get(f"/runs/{rid}").json()
    assert state["quota"]["blocked"] is True
    assert state["quota"]["last_error"]["requested"] == 5
    assert state["quota"]["last_error"]["available"] == 0
    # A second job still cannot start (no room at all).
    other = _new_run(client)
    assert other["quota"]["blocked"] is True
    # Cancel the first run: its committed usage (4) returns to the pool.
    client.post(f"/runs/{rid}/cancel")
    # The blocked job retries its original 4-sample batch and fits now.
    retried = client.post(f"/runs/{other['run_id']}/retry_quota")
    assert retried.status_code == 200
    assert retried.json()["retried"] is True
    assert retried.json()["reserved"] == 4
    # An operator raising the process limit is picked up on the next reserve.
    quota.configure(30)
    final = _drive_to_completion(client, other["run_id"], 3)
    assert final["finished"] is True
    assert final["verification"]["ok"] is True
