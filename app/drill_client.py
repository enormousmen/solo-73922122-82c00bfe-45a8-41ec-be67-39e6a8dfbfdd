"""End-to-end drill client: drives an elastic run against the live API.

This is the "一批分给 1~3 个模拟工作者 / 暂扣一片 / 中途缩容 / 迟到回报"
scenario, exercised over HTTP against the FastAPI service.  It uses only
httpx and NumPy; gradients are computed by the simulated worker locally from
its lease, then POSTed back.

Usage:
    python -m app.drill_client --base-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import sys

import httpx
import numpy as np

from . import dataset
from .model import slice_gradient


def _gradient(lease, weights):
    idx = lease["sample_indices"]
    return slice_gradient(
        np.asarray(weights, dtype=np.float64),
        dataset.FEATURES[idx],
        dataset.LABELS[idx],
    )


def _report(client, run_id, lease, weights, *, stale_worker=None):
    if stale_worker is not None:
        worker_id, attempt = stale_worker
    else:
        worker_id, attempt = lease["worker_id"], lease["attempt"]
    payload = {
        "batch_id": lease["batch_id"],
        "shard_id": lease["shard_id"],
        "worker_id": worker_id,
        "attempt": attempt,
        "sample_indices": lease["sample_indices"],
        "sample_count": len(lease["sample_indices"]),
        "gradient": [float(v) for v in _gradient(lease, weights)],
    }
    return client.post(f"/runs/{run_id}/report", json=payload)


def _leases(client, run_id, worker_id):
    r = client.post(f"/runs/{run_id}/assign", json={"worker_id": worker_id})
    r.raise_for_status()
    return r.json().get("assignments", [])


def drill(base_url: str, workers: int = 3) -> dict:
    client = httpx.Client(base_url=base_url, timeout=30.0)
    client.get("/health").raise_for_status()

    created = client.post("/runs", json={"num_workers": workers}).json()
    run_id = created["run_id"]
    print(f"[run] {run_id} workers={workers}")

    # ---- batch 0: hold one slice, shrink workers mid-batch, late reply -----
    leases = {}
    for w in created["active_workers"]:
        leases.update({l["shard_id"]: l for l in _leases(client, run_id, w)})

    held = "b0-s1"
    client.post(f"/runs/{run_id}/hold/{held}", json={"held": True})
    print(f"[hold] withheld {held}")

    # Keep the old worker-1/worker-2 leases to replay them after the resize.
    old = {l["shard_id"]: l for w in ("worker-1", "worker-2")
           for l in leases.values() if l["worker_id"] == w}

    # Report the slices handled by worker-0 only, then shrink to 1 worker.
    for shard_id, lease in leases.items():
        if lease["worker_id"] == "worker-0":
            resp = _report(client, run_id, lease, created["weights"])
            print(f"[report] {shard_id} by worker-0 -> {resp.status_code}")

    resized = client.post(f"/runs/{run_id}/workers", json={"num_workers": 1}).json()
    print(f"[resize] -> {resized['num_workers']} worker(s), "
          f"removed={resized['removed_workers']}")
    for s in resized["shards"]:
        print(f"         {s['shard_id']} -> {s['worker_id']} attempt={s['attempt']} "
              f"status={s['status']}")

    # Late replies from the removed workers are rejected as stale.
    for shard_id, lease in old.items():
        resp = _report(client, run_id, lease, created["weights"])
        print(f"[late]  {shard_id} from {lease['worker_id']} -> {resp.status_code} "
              f"({resp.json().get('detail', {}).get('reason', resp.reason_phrase)})")

    # The single remaining worker answers all outstanding leases.
    for lease in _leases(client, run_id, "worker-0"):
        weights = client.get(f"/runs/{run_id}").json()["weights"]
        if lease["shard_id"] == held:
            resp = _report(client, run_id, lease, weights)
            print(f"[report] {held} by worker-0 -> {resp.status_code} (held)")
        else:
            resp = _report(client, run_id, lease, weights)
            print(f"[report] {lease['shard_id']} by worker-0 -> {resp.status_code}")
    state = client.get(f"/runs/{run_id}").json()
    print(f"[state] committed_samples={state['committed_samples']} "
          f"held={state['held_shards']} weights={np.round(state['weights'], 6).tolist()}")
    assert state["committed_samples"] == 0, "held slice must block the batch commit"

    # Release the held slice: whole batch commits atomically.
    released = client.post(f"/runs/{run_id}/hold/{held}", json={"held": False}).json()
    print(f"[release] {held} -> committed={released['committed']} "
          f"samples={released['committed_samples']}")

    # Grow back to 3 workers for the rest of the run.
    client.post(f"/runs/{run_id}/workers", json={"num_workers": 3})
    done = client.post(f"/runs/{run_id}/run_to_completion").json()
    print(f"[done] finished={done['finished']} samples={done['committed_samples']} "
          f"stale={done['counters']['stale_reports']}")
    verification = done["verification"] or client.get(f"/runs/{run_id}/verify").json()
    print(f"[verify] ok={verification['ok']} "
          f"max_abs_weight_diff={verification['max_abs_weight_diff']:.3e} "
          f"steps={verification['steps_compared']}")
    for problem in verification["problems"]:
        print(f"  ! {problem}")
    client.close()
    return verification


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args(argv)
    verification = drill(args.base_url, args.workers)
    return 0 if verification["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
