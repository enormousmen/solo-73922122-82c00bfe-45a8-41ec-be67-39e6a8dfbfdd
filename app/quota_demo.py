"""Quota drill: concurrent sample-budget contention and retry-after-cancel.

Drives the live HTTP API through the sample-quota rules:

1. the process-wide budget (``SAMPLE_QUOTA``, 12 in docker-compose) is shown
   via ``GET /quota`` — limit / reserved / used / available;
2. several jobs join the budget at creation; the whole first batch of every
   accepted job is reserved *before* its first slice is dispatched;
3. once the budget cannot cover another whole batch, the extra job is created
   anyway but stays ``quota_blocked`` with no shards, and its ``/assign`` call
   receives a 503 quota-gap response while other jobs keep working;
4. cancelling a running job releases its uncommitted reservation (and its
   committed footprint), after which the blocked job retries its *original*
   batch successfully and completes it;
5. reports arriving after a successful cancel are rejected with 409.

Usage:
    python -m app.quota_demo --base-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import sys

import httpx
import numpy as np

from . import dataset
from .model import slice_gradient


def _gradient(lease):
    idx = lease["sample_indices"]
    return slice_gradient(
        np.asarray(lease["weights"], dtype=np.float64),
        dataset.FEATURES[idx],
        dataset.LABELS[idx],
    )


def _print_quota(client, tag):
    snap = client.get("/quota").json()
    print(
        f"[quota:{tag}] limit={snap['limit']} reserved={snap['reserved']} "
        f"used={snap['used']} available={snap['available']} "
        f"total_committed={snap['total_committed']}"
    )
    for run_id, view in snap["runs"].items():
        print(f"           - {run_id}: {view}")
    return snap


def _create(client, use_quota=True):
    resp = client.post("/runs", json={"num_workers": 3, "use_quota": use_quota})
    resp.raise_for_status()
    return resp.json()


def _leases(client, run_id):
    leases = []
    for worker in ("worker-0", "worker-1", "worker-2"):
        r = client.post(f"/runs/{run_id}/assign", json={"worker_id": worker})
        if r.status_code != 200:
            return r, []
        leases.extend(r.json()["assignments"])
    return None, leases


def _report(client, run_id, lease):
    idx = lease["sample_indices"]
    payload = {
        "batch_id": lease["batch_id"],
        "shard_id": lease["shard_id"],
        "worker_id": lease["worker_id"],
        "attempt": lease["attempt"],
        "sample_indices": idx,
        "sample_count": len(idx),
        "gradient": [float(v) for v in _gradient(lease)],
    }
    return client.post(f"/runs/{run_id}/report", json=payload)


def _commit_current_batch(client, run_id):
    """Manually round-trip every lease of the run's current batch."""
    err, leases = _leases(client, run_id)
    if err is not None:
        return err
    if not leases:
        return None
    for lease in leases:
        resp = _report(client, run_id, lease)
        print(
            f"  [report] {run_id} {lease['shard_id']} by {lease['worker_id']} "
            f"-> {resp.status_code}"
        )
        resp.raise_for_status()
    return None


def demo(base_url: str) -> int:
    client = httpx.Client(base_url=base_url, timeout=30.0)
    client.get("/health").raise_for_status()
    print("== process-wide sample quota drill ==")
    _print_quota(client, "startup")

    # ------------------------------------------------------------------
    # 1. Concurrent contention: create jobs until the budget is exhausted.
    #    Every first batch has 4 samples; with a 12-sample cap three jobs
    #    fill the budget (4 + 4 + 4 = 12), so the fourth job starts blocked.
    # ------------------------------------------------------------------
    print("\n-- 1. create jobs that opt into the shared quota --")
    runs = []
    for i in range(4):
        state = _create(client)
        q = state["quota"]
        print(
            f"[create] {state['run_id']} blocked={q.get('blocked')} "
            f"reserved={q.get('reserved')} shards={len(state['shards'])}"
        )
        runs.append(state)
    _print_quota(client, "after-create")

    running = [r for r in runs if not r["quota"].get("blocked")]
    blocked_jobs = [r for r in runs if r["quota"].get("blocked")]
    assert running and blocked_jobs, "demo needs one blocked and one running job"
    blocked = blocked_jobs[0]
    assert blocked["current_batch"] == 0, "blocked job must keep its original batch"

    # A blocked job's manual assignment is answered with the quota gap (503).
    print("\n-- 2. blocked job asks for work and receives the quota gap --")
    gap = client.post(
        f"/runs/{blocked['run_id']}/assign", json={"worker_id": "worker-0"}
    )
    print(f"[assign] {blocked['run_id']} -> {gap.status_code} {gap.json()}")
    assert gap.status_code == 503
    assert gap.json()["detail"]["reason"] == "sample_quota_exhausted"
    retry = client.post(f"/runs/{blocked['run_id']}/retry_quota")
    print(f"[retry]  {blocked['run_id']} while exhausted -> {retry.status_code}")
    assert retry.status_code == 503

    # ------------------------------------------------------------------
    # 3. Other jobs keep making progress on the same budget.
    # ------------------------------------------------------------------
    print("\n-- 3. accepted jobs train while the blocked one waits --")
    victim = running[0]
    for state in running[1:]:
        err = _commit_current_batch(client, state["run_id"])
        assert err is None
        body = client.get(f"/runs/{state['run_id']}").json()
        print(
            f"[commit] {state['run_id']} samples={body['committed_samples']} "
            f"next_batch={body['current_batch']} blocked={body['quota'].get('blocked')}"
        )
    _print_quota(client, "peer-progress")

    # Keep one late lease of the victim to prove cancel wins over its report.
    err, victim_leases = _leases(client, victim["run_id"])
    assert err is None and victim_leases
    late_lease = victim_leases[-1]

    # ------------------------------------------------------------------
    # 4. Cancel a running job: uncommitted reservations are released.
    # ------------------------------------------------------------------
    print("\n-- 4. cancel a running job to free the budget --")
    cancelled = client.post(f"/runs/{victim['run_id']}/cancel").json()
    print(f"[cancel] {victim['run_id']} -> released={cancelled['released']}")
    _print_quota(client, "after-cancel")

    # The late report from a worker that had not answered yet is refused.
    late = _report(client, victim["run_id"], late_lease)
    print(f"[late-report after cancel] -> {late.status_code} {late.json()}")
    assert late.status_code == 409

    # ------------------------------------------------------------------
    # 5. The blocked job retries its original batch and now gets dispatched.
    # ------------------------------------------------------------------
    print("\n-- 5. blocked job retries its original batch --")
    retried = client.post(f"/runs/{blocked['run_id']}/retry_quota").json()
    print(
        f"[retry] {blocked['run_id']} retried={retried['retried']} "
        f"batch={retried.get('batch_id')} reserved={retried.get('reserved')} "
        f"shards={len(retried.get('shards', []))}"
    )
    assert retried["retried"] is True and retried["batch_id"] == 0
    err = _commit_current_batch(client, blocked["run_id"])
    assert err is None
    body = client.get(f"/runs/{blocked['run_id']}").json()
    print(
        f"[commit] {blocked['run_id']} samples={body['committed_samples']} "
        f"reserved={body['quota']['reserved']} used={body['quota']['used']}"
    )
    assert body["committed_samples"] == 4
    _print_quota(client, "after-retry-commit")

    # Automatic training uses the identical quota rules.
    print("\n-- 6. automatic run_to_completion honours the same quota --")
    auto = _create(client)
    print(f"[create] auto job {auto['run_id']} blocked={auto['quota'].get('blocked')}")
    done = client.post(f"/runs/{auto['run_id']}/run_to_completion").json()
    print(
        f"[auto] finished={done['finished']} blocked={done['quota'].get('blocked')} "
        f"samples={done['committed_samples']}"
    )

    # Clean up everything we created so the ledger is empty again.
    print("\n-- 7. cleanup --")
    for state in runs + [auto]:
        rid = state["run_id"]
        body = client.get(f"/runs/{rid}").json()
        if not body["finished"] and not body["cancelled"]:
            client.post(f"/runs/{rid}/cancel")
            print(f"[cleanup] cancelled {rid}")
        else:
            print(f"[cleanup] {rid} already finished/cancelled")
    final = _print_quota(client, "final")
    client.close()
    ok = final["reserved"] == 0 and final["used"] == 0
    print("\nDEMO OK" if ok else "\nDEMO FAILED")
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args(argv)
    return demo(args.base_url)


if __name__ == "__main__":
    sys.exit(main())
