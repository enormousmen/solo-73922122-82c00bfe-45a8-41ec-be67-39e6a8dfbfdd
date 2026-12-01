"""Drill scenarios: reference equality, resize mid-batch, held slice, late reply."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.dataset import BATCH_SHARDS, BATCH_BOUNDARIES, DATASET
from app.main import app
from app import reference
from app.model import slice_gradient


@pytest.fixture()
def client():
    return TestClient(app)


def _new_run(client, workers=3, lr=0.5):
    r = client.post("/runs", json={"num_workers": workers, "learning_rate": lr})
    assert r.status_code == 201
    return r.json()["run_id"]


def _leases(client, run_id, worker_id):
    r = client.post(f"/runs/{run_id}/assign", json={"worker_id": worker_id})
    assert r.status_code == 200
    return r.json()["assignments"]


def _report(client, run_id, lease, weights=None):
    w = np.asarray(lease["weights"] if weights is None else weights, dtype=np.float64)
    features = DATASET[:, :4][lease["sample_indices"]]
    labels = DATASET[:, 4][lease["sample_indices"]]
    gradient = slice_gradient(w, features, labels)
    return client.post(
        f"/runs/{run_id}/report",
        json={
            "batch_id": lease["batch_id"],
            "shard_id": lease["shard_id"],
            "worker_id": lease["worker_id"],
            "attempt": lease["attempt"],
            "sample_indices": lease["sample_indices"],
            "sample_count": len(lease["sample_indices"]),
            "gradient": [float(v) for v in gradient],
        },
    )


def test_shard_plan_covers_each_batch_contiguously():
    for b, (start, end) in enumerate(BATCH_BOUNDARIES):
        shards = BATCH_SHARDS[b]
        assert shards[0][0] == 0
        assert shards[-1][1] == end - start
        for left, right in zip(shards, shards[1:]):
            assert left[1] == right[0]


def test_reference_is_deterministic():
    a = reference.reference_run()
    b = reference.reference_run()
    assert a["weights"] == b["weights"]
    assert a["committed_samples"] == 30
    assert len(a["steps"]) == len(BATCH_BOUNDARIES)


def test_full_run_matches_reference(client):
    run_id = _new_run(client, workers=3)
    state = client.post(f"/runs/{run_id}/run_to_completion").json()
    assert state["finished"] is True
    assert state["committed_samples"] == 30
    v = state["verification"]
    assert v["ok"] is True
    assert v["max_abs_weight_diff"] <= 1e-9
    ref = reference.reference_run()
    assert np.allclose(state["weights"], ref["weights"], rtol=0, atol=1e-9)
    assert [h["sample_indices"] for h in state["history"]] == [
        s["sample_indices"] for s in ref["steps"]
    ]


@pytest.mark.parametrize("workers", [1, 2, 3])
def test_initial_worker_count_matches_reference(client, workers):
    run_id = _new_run(client, workers=workers)
    state = client.post(f"/runs/{run_id}/run_to_completion").json()
    assert state["verification"]["ok"] is True


def test_resize_down_mid_batch_does_not_wait_for_old_worker(client):
    run_id = _new_run(client, workers=3)
    # Capture the leases worker-1 and worker-2 are about to answer, but do not
    # answer them yet: those workers are "still busy" when the resize happens.
    old_leases = {
        w: _leases(client, run_id, w) for w in ("worker-1", "worker-2")
    }
    lease = _leases(client, run_id, "worker-0")
    assert lease[0]["shard_id"] == "b0-s0"
    assert _report(client, run_id, lease[0]).status_code == 200
    # Shrink to one worker while the other two leases are still outstanding.
    r = client.post(f"/runs/{run_id}/workers", json={"num_workers": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["removed_workers"] == ["worker-1", "worker-2"]
    # Outstanding slices are re-leased to worker-0 at a new attempt; the
    # already-reported slice keeps its original lease.
    for s in body["shards"]:
        assert s["worker_id"] == "worker-0"
        if s["status"] == "assigned":
            assert s["attempt"] == 2
    # Late replies from the old leases are rejected, never counted.
    for w, leases in old_leases.items():
        for old in leases:
            payload = {
                "batch_id": old["batch_id"],
                "shard_id": old["shard_id"],
                "worker_id": w,
                "attempt": old["attempt"],
                "sample_indices": old["sample_indices"],
                "sample_count": len(old["sample_indices"]),
                "gradient": [0.0, 0.0, 0.0, 0.0, 0.0],
            }
            stale_resp = client.post(f"/runs/{run_id}/report", json=payload)
            assert stale_resp.status_code == 409
            assert stale_resp.json()["detail"]["reason"] == "stale_report"
    state = client.post(f"/runs/{run_id}/run_to_completion").json()
    assert state["verification"]["ok"] is True
    assert state["counters"]["stale_reports"] == 2


def test_old_worker_report_after_resize_is_ignored(client):
    run_id = _new_run(client, workers=3)
    leases = {w: _leases(client, run_id, w) for w in ("worker-0", "worker-1", "worker-2")}
    # worker-1 and worker-2 hold leases for batch 0.  Compute their gradient
    # now (as an old worker would), then resize down.
    old_payloads = []
    for w in ("worker-1", "worker-2"):
        for lease in leases[w]:
            old_payloads.append(
                {
                    "batch_id": lease["batch_id"],
                    "shard_id": lease["shard_id"],
                    "worker_id": w,
                    "attempt": lease["attempt"],
                    "sample_indices": lease["sample_indices"],
                    "sample_count": len(lease["sample_indices"]),
                    "gradient": [0.0, 0.0, 0.0, 0.0, 0.0],
                }
            )
    assert client.post(f"/runs/{run_id}/workers", json={"num_workers": 1}).status_code == 200
    for p in old_payloads:
        resp = client.post(f"/runs/{run_id}/report", json=p)
        assert resp.status_code == 409
    # Only worker-0's report was accepted; the batch is still open.
    state = client.get(f"/runs/{run_id}").json()
    assert state["committed_samples"] == 0
    final = client.post(f"/runs/{run_id}/run_to_completion").json()
    assert final["verification"]["ok"] is True


def test_hold_one_slice_then_release_commits_whole_batch(client):
    run_id = _new_run(client, workers=3)
    # Round-trip a batch's leases manually, but hold shard b0-s1 before the
    # last report arrives.
    leases = [
        lease for w in ("worker-0", "worker-1", "worker-2")
        for lease in _leases(client, run_id, w)
    ]
    assert {l["shard_id"] for l in leases} == {"b0-s0", "b0-s1", "b0-s2"}
    r = client.post(f"/runs/{run_id}/hold/b0-s1", json={"held": True})
    assert r.status_code == 200
    # Reporting all three leaves the batch open because one slice is held.
    for lease in leases:
        assert _report(client, run_id, lease).status_code == 200
    state = client.get(f"/runs/{run_id}").json()
    assert state["committed_samples"] == 0
    assert state["held_shards"] == ["b0-s1"]
    assert state["current_batch"] == 0
    # Releasing commits all four slices in one atomic step.
    r = client.post(f"/runs/{run_id}/hold/b0-s1", json={"held": False})
    assert r.status_code == 200
    assert r.json()["committed"] is True
    state = client.get(f"/runs/{run_id}").json()
    assert state["committed_samples"] == 4
    assert state["history"][0]["sample_indices"] == [0, 1, 2, 3]
    final = client.post(f"/runs/{run_id}/run_to_completion").json()
    assert final["verification"]["ok"] is True


def test_only_one_slice_may_be_held(client):
    run_id = _new_run(client, workers=3)
    assert client.post(f"/runs/{run_id}/hold/b0-s0", json={"held": True}).status_code == 200
    r = client.post(f"/runs/{run_id}/hold/b0-s1", json={"held": True})
    assert r.status_code == 409


def test_hold_does_not_commit_weights_early(client):
    run_id = _new_run(client, workers=2)
    ref = reference.reference_run()
    client.post(f"/runs/{run_id}/hold/b0-s2", json={"held": True})
    for w in ("worker-0", "worker-1"):
        for lease in _leases(client, run_id, w):
            assert _report(client, run_id, lease).status_code == 200
    state = client.get(f"/runs/{run_id}").json()
    assert state["weights"] == [0.0] * 5
    assert state["history"] == []
    # run_to_completion respects the hold: the batch stays open.
    blocked = client.post(f"/runs/{run_id}/run_to_completion").json()
    assert blocked["finished"] is False
    assert blocked["committed_samples"] == 0
    # Releasing the slice commits the whole batch in one step, and the
    # remaining batches then complete normally.
    released = client.post(f"/runs/{run_id}/hold/b0-s2", json={"held": False}).json()
    assert released["committed"] is True
    client.post(f"/runs/{run_id}/run_to_completion")
    final = client.get(f"/runs/{run_id}").json()
    assert final["verification"]["ok"] is True
    assert np.allclose(final["weights"], ref["weights"], atol=1e-9)


def test_resize_up_mid_batch(client):
    run_id = _new_run(client, workers=1)
    leases = _leases(client, run_id, "worker-0")
    # One of the three slices reports; then grow to 3 workers mid-batch.
    assert _report(client, run_id, leases[0]).status_code == 200
    r = client.post(f"/runs/{run_id}/workers", json={"num_workers": 3})
    assert r.status_code == 200
    body = r.json()
    assigned = [s for s in body["shards"] if s["status"] == "assigned"]
    assert len(assigned) == 2
    # Growth re-leases the two unreported slices; the first one keeps its
    # original (already accepted) lease.
    assert len({s["worker_id"] for s in assigned}) == 2
    final = client.post(f"/runs/{run_id}/run_to_completion").json()
    assert final["verification"]["ok"] is True


def test_duplicate_report_rejected(client):
    run_id = _new_run(client, workers=2)
    lease = _leases(client, run_id, "worker-0")[0]
    assert _report(client, run_id, lease).status_code == 200
    dup = {
        "batch_id": lease["batch_id"],
        "shard_id": lease["shard_id"],
        "worker_id": lease["worker_id"],
        "attempt": lease["attempt"],
        "sample_indices": lease["sample_indices"],
        "sample_count": len(lease["sample_indices"]),
        "gradient": [0.0] * 5,
    }
    assert client.post(f"/runs/{run_id}/report", json=dup).status_code == 409
    state = client.get(f"/runs/{run_id}").json()
    assert state["counters"]["duplicate_reports"] >= 1


def test_wrong_gradient_for_slice_rejected(client):
    run_id = _new_run(client, workers=2)
    lease = _leases(client, run_id, "worker-0")[0]
    bad = {
        "batch_id": lease["batch_id"],
        "shard_id": lease["shard_id"],
        "worker_id": lease["worker_id"],
        "attempt": lease["attempt"],
        "sample_indices": lease["sample_indices"],
        "sample_count": len(lease["sample_indices"]),
        "gradient": [1.0, 1.0, 1.0, 1.0, 1.0],
    }
    assert client.post(f"/runs/{run_id}/report", json=bad).status_code == 422


def test_resize_and_hold_combined_still_matches_reference(client):
    run_id = _new_run(client, workers=3)
    client.post(f"/runs/{run_id}/hold/b0-s0", json={"held": True})
    for w in ("worker-0", "worker-1", "worker-2"):
        for lease in _leases(client, run_id, w):
            _report(client, run_id, lease)
    client.post(f"/runs/{run_id}/workers", json={"num_workers": 2})
    client.post(f"/runs/{run_id}/workers", json={"num_workers": 3})
    client.post(f"/runs/{run_id}/hold/b0-s0", json={"held": False})
    client.post(f"/runs/{run_id}/run_to_completion")
    state = client.get(f"/runs/{run_id}").json()
    assert state["verification"]["ok"] is True
    ref = reference.reference_run()
    assert np.allclose(state["weights"], ref["weights"], atol=1e-9)
    assert state["counters"]["stale_reports"] >= 0


def test_invalid_worker_count_rejected(client):
    r = client.post("/runs", json={"num_workers": 4})
    assert r.status_code == 422
    run_id = _new_run(client, workers=3)
    assert client.post(f"/runs/{run_id}/workers", json={"num_workers": 0}).status_code == 422
    assert client.post(f"/runs/{run_id}/workers", json={"num_workers": 4}).status_code == 422


def test_verify_before_finish_conflicts(client):
    run_id = _new_run(client, workers=2)
    assert client.get(f"/runs/{run_id}/verify").status_code == 409


def test_concurrent_reports_commit_batch_once():
    """Reports arriving in parallel must commit exactly once (Run lock)."""
    import threading

    from app.coordinator import Run, submit_report
    from app.model import slice_gradient
    from app import dataset

    run = Run(run_id="race", num_workers=3)
    run.prepare_batch(0)
    leases = list(run.shards)
    barrier = threading.Barrier(len(leases))
    results = []
    errors = []

    def worker(shard):
        idx = shard.sample_indices
        payload = {
            "batch_id": 0,
            "shard_id": shard.shard_id,
            "worker_id": shard.worker_id,
            "attempt": shard.attempt,
            "sample_indices": idx,
            "sample_count": len(idx),
            "gradient": [
                float(v) for v in slice_gradient(
                    run.weights.copy(), dataset.FEATURES[idx], dataset.LABELS[idx]
                )
            ],
        }
        barrier.wait()
        try:
            results.append(submit_report(run, payload))
        except Exception as exc:  # pragma: no cover - surfaced as failure
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(s,)) for s in leases]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    with run.lock:
        assert len(run.history) == 1
        assert run.committed_samples == 4
        # The committed slices of batch 0 are done; batch 1's shards were
        # prepared only after the single commit.
        assert run.batch_index == 1
        assert run.shards[0].shard_id.startswith("b1-")
    assert sum(1 for r in results if r["committed"]) == 1




def _lease_payload(run, shard, rnd=None):
    idx = shard.sample_indices
    g = slice_gradient(run.weights.copy(), DATASET[idx, :4], DATASET[idx, 4])
    return {
        "batch_id": run.batch_index,
        "shard_id": shard.shard_id,
        "worker_id": shard.worker_id,
        "attempt": shard.attempt,
        "sample_indices": idx,
        "sample_count": len(idx),
        "gradient": [float(v) for v in g],
    }


@pytest.mark.parametrize("seed", range(10))
def test_fuzz_random_resize_hold_stale_replay(seed):
    """Random resize / hold / stale-replay interleavings still match reference."""
    import random

    from fastapi import HTTPException as HttpError

    from app.coordinator import Run, resize_workers, set_hold, submit_report

    rnd = random.Random(seed)
    run = Run(run_id=f"fuzz-{seed}", num_workers=rnd.randint(1, 3))
    run.prepare_batch(0)
    late = []
    for _ in range(400):
        if run.finished:
            break
        # Occasionally resize mid-batch.
        if rnd.random() < 0.25:
            try:
                resize_workers(run, rnd.randint(1, 3))
            except HttpError:
                pass
        # Occasionally withhold a slice; sometimes release a held one.
        if rnd.random() < 0.2 and run.shards and not run.held_shards():
            s = rnd.choice(run.shards)
            if s.status != "committed":
                try:
                    set_hold(run, s.shard_id, True)
                except HttpError:
                    pass
        if run.held_shards() and rnd.random() < 0.5:
            try:
                set_hold(run, run.held_shards()[0].shard_id, False)
            except HttpError:
                pass
        # Reply to leases, sometimes replaying an old (stale) lease instead,
        # and sometimes leaving a lease unanswered (a slow worker).
        for s in list(run.shards):
            if s.status != "assigned" or s.held:
                continue
            payload = _lease_payload(run, s)
            if late and rnd.random() < 0.3:
                try:
                    submit_report(run, rnd.choice(late))
                except HttpError:
                    pass
            if rnd.random() < 0.15:
                late.append(payload)
                continue
            try:
                submit_report(run, payload)
            except HttpError:
                pass
        # If the batch is fully reported but a hold blocks it, release it.
        if (
            run.shards
            and run.held_shards()
            and all(s.status in ("reported", "committed") for s in run.shards)
            and not any(
                s.status == "assigned" and not s.held for s in run.shards
            )
        ):
            try:
                set_hold(run, run.held_shards()[0].shard_id, False)
            except HttpError:
                pass

    assert run.finished, f"seed {seed}: run stalled at batch {run.batch_index}"
    ref = reference.reference_run()
    assert run.committed_samples == 30
    assert run.history and all(not h["sample_indices"] == [] for h in run.history)
    assert np.allclose(run.weights, ref["weights"], atol=1e-9)
    assert [sorted(h["sample_indices"]) for h in run.history] == [
        s["sample_indices"] for s in ref["steps"]
    ]
