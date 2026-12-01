# Elastic Batch-Synchronous Linear Classifier (local drill)

A FastAPI + NumPy training drill for a **batch-synchronous elastic** linear
classifier. It reproduces the scenario where a worker node is temporarily
reclaimed: the job keeps going, workers can be resized mid-batch, one result
slice can be withheld, and late/stale worker reports are ignored. Final
weights and per-step sample progress match a single-worker reference run.

A **process-wide sample quota** lets the operator cap the total number of
samples that concurrently running jobs may hold. Jobs opt in at creation; the
whole batch is reserved before its first slice is dispatched, and the
reservation only becomes used when the full batch commits.

## Sample quota rules

- **Startup configuration.** The in-process budget is set once at service
  startup from the `SAMPLE_QUOTA` environment variable
  (default `30`, `12` in docker-compose). It is shared by every job created
  with `use_quota: true`; jobs created with `use_quota: false` ignore it.
- **Reserve before dispatch.** Before the first slice of a batch is leased
  out, the coordinator reserves the *entire* batch's sample count
  (`Run.prepare_batch` → `quota.reserve`). If the remaining balance cannot
  cover the whole batch, no shard is built and no lease is handed out: the run
  is marked `quota_blocked` and `/assign` answers `503` with the gap.
- **One reservation per batch.** Re-dispatch after a resize, duplicate report
  collection and withheld ("held") slices all reuse the same reservation; no
  extra budget is ever taken for them.
- **Reserved → used on whole-batch commit.** Only when every slice is accepted
  and the batch commits atomically does the reservation move into the used
  column. A job waiting for gradients therefore keeps holding its reservation
  while other jobs can still take leases (or receive quota gaps).
- **Cancellation.** `POST /runs/{id}/cancel` releases the reservation of every
  uncommitted batch and returns the run's footprint to the pool; already
  committed usage stays recorded in the run's history and in the monotonic
  `total_committed` audit counter. If cancellation wins first, every later
  report/hold/resize/retry for that run is rejected with `409` — even a report
  whose slice would otherwise have completed the batch. If the final-slice
  report commits the batch first, that batch's usage is kept and cancellation
  only frees the rest (the two are serialized by the run lock).
- **Retry the original batch.** Once budget is freed, a blocked job calls
  `POST /runs/{id}/retry_quota` to reserve the *same* batch it was blocked on;
  successful retry dispatches the original shards unchanged.
- **Manual and automatic paths share the rules.** Manual `/assign` +
  `/report` round-trips and the automatic `/step` / `/run_to_completion`
  helpers go through the same coordinator code, so both obey the quota.
- **Introspection.** `GET /quota` returns `limit`, `reserved`, `used`,
  `available` (remaining balance) and a per-run breakdown; each run's state
  carries its own `quota` block.

## How it works

- **Built-in labelled data** – `app/dataset.py` holds 30 hard-coded samples
  (4 features, 2 classes, labels alternating). No randomness at runtime, so
  the global sample order is identical everywhere.
- **Fixed batch plan** – the global order is cut into 6 contiguous batches
  (4/5/4/5/5/7 samples). Each batch is split into 3 contiguous record slices
  (shards). A batch advances only when **all** of its slices have an accepted
  report; weights and sample progress are updated together in one atomic
  commit.
- **Workers** – 1–3 simulated workers, identified as `worker-0..2`. Every
  non-reported slice is leased to one worker with an `attempt` (lease
  generation) number. Gradients are computed per slice with mean
  cross-entropy loss; the coordinator combines slice gradients weighted by
  sample count, which is exactly the full-batch gradient (up to float
  summation order).
- **Resize mid-batch** – `POST /runs/{id}/workers` changes the pool without
  waiting for old workers. Unreported slices are re-leased to the new pool
  and the attempt is bumped, so a late report from an old lease is rejected
  as `stale_report` and never counted. Already-committed samples are never
  recomputed.
- **Withhold one slice** – `POST /runs/{id}/hold/{shard}` keeps at most one
  slice's result held. The batch cannot commit until it is released with
  `held=false`; then the whole batch commits in one step.
- **Verification** – `app/reference.py` replays the fixed order in a single
  worker with the same shards. `GET /runs/{id}/verify` compares every
  committed step's sample set and progress plus per-step/final weights
  (tolerance `1e-9`).

See the module docstrings in `app/coordinator.py` and `app/main.py` for details.

## Run with Docker Compose

```bash
docker compose up --build
# service `coordinator` listens on http://localhost:8000 (SAMPLE_QUOTA=12)
# service `drill` runs the end-to-end elastic scenario and exits 0 on verify
# service `quota-demo` runs the quota contention + cancel/retry scenario
```

`drill` waits for the coordinator healthcheck, then drives: hold a slice, resize
3→1 workers, replay two late stale reports, release the slice, resize back to 3,
finish, and verify. `quota-demo` creates four quota-enabled jobs (the fourth
starts blocked), shows the 503 quota gap, cancels a running job to free budget,
retries the blocked job's original batch, and confirms a post-cancel report is
rejected with 409.

## Run locally (no Docker)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt pytest
SAMPLE_QUOTA=12 uvicorn app.main:app --port 8000
python -m app.drill_client --base-url http://127.0.0.1:8000
python -m app.quota_demo --base-url http://127.0.0.1:8000
pytest -q
```

## API examples

```bash
# 1. create a run with 3 workers that joins the shared sample quota
curl -s -X POST localhost:8000/runs \
  -H 'content-type: application/json' \
  -d '{"num_workers": 3, "learning_rate": 0.5, "use_quota": true}'

# 2. inspect the process-wide budget (limit / reserved / used / available)
curl -s localhost:8000/quota

# 3. a simulated worker asks for its leases (returns shard id + attempt + weights)
curl -s -X POST localhost:8000/runs/<run_id>/assign \
  -H 'content-type: application/json' -d '{"worker_id": "worker-1"}'

# 4. worker reports its slice gradient back (count-weighted, mean BCE gradient)
curl -s -X POST localhost:8000/runs/<run_id>/report \
  -H 'content-type: application/json' -d '{
    "batch_id": 0, "shard_id": "b0-s1", "worker_id": "worker-1", "attempt": 1,
    "sample_indices": [1, 2], "sample_count": 2,
    "gradient": [0.0, -0.9242, -0.48745, 0.53685, -0.0576]
  }'

# 5. withhold one slice result for the current batch
curl -s -X POST localhost:8000/runs/<run_id>/hold/b0-s1 \
  -H 'content-type: application/json' -d '{"held": true}'

# 6. release it -> batch commits atomically (reserved samples become used)
curl -s -X POST localhost:8000/runs/<run_id>/hold/b0-s1 \
  -H 'content-type: application/json' -d '{"held": false}'

# 7. resize workers mid-batch (old leases become stale; reservation is reused)
curl -s -X POST localhost:8000/runs/<run_id>/workers \
  -H 'content-type: application/json' -d '{"num_workers": 1}'

# 8. quota contention: retry the original blocked batch after budget frees up
curl -s -X POST localhost:8000/runs/<run_id>/retry_quota

# 9. cancel: uncommitted reservations are released; later reports get 409
curl -s -X POST localhost:8000/runs/<run_id>/cancel

# 10. finish, inspect, and verify against the single-worker reference
curl -s -X POST localhost:8000/runs/<run_id>/run_to_completion
curl -s localhost:8000/runs/<run_id>
curl -s localhost:8000/runs/<run_id>/verify
```

Other endpoints: `GET /health`, `GET /dataset`, `GET /reference?learning_rate=0.5`,
`POST /runs/{id}/step` (one worker round-trip).

## Verified behaviour

- `pytest -q` → 43 passed (28 pre-existing elastic-drill tests + 15 quota
  tests).  The quota tests cover: whole-batch reservation before dispatch,
  blocked runs with 503 gaps, reserved→used only on whole-batch commit,
  resize/duplicate/hold reusing one reservation, cancellation releasing
  uncommitted reservations, reports rejected after cancel, last-report-commits
  first keeping the usage, 20-iteration commit-vs-cancel race serialization,
  parallel job creation never overcommitting, and cancel → retry of the
  original batch.
- Live drills against uvicorn (`SAMPLE_QUOTA=12`): the original elastic drill
  still finishes with `committed_samples=30` and
  `max_abs_weight_diff=0.0`, and `app/quota_demo` walks contention → 503 gap →
  cancel → retry → commit → post-cancel 409, ending with an empty ledger.

## Known gaps / notes

- Simulated workers are in-process/HTTP clients (`app/drill_client.py`,
  `app/main.py::_roundtrip`); there is no separate worker service or queue.
  The lease/attempt protocol is the part that models reclamation.
- A slice is held by clamping it (`held`); the coordinator still accepts and
  stages a report for it if one arrives, but the batch commit is blocked until
  the hold is released. Only one slice may be held at a time.
- Run state and the quota ledger are in memory: a coordinator restart drops
  runs and resets the quota; no persistence, authentication, or rate limiting
  (local drill only). `SAMPLE_QUOTA` is read once at startup; changing it
  later requires a restart (tests use `quota.configure(...)` directly).
- Finished/cancelled runs return their whole footprint so the budget is
  reusable; `total_committed` is a monotonic audit counter and intentionally
  does not decrease. Run records themselves remain queryable after cancellation.
- `num_workers` is capped at 3 (`MAX_WORKERS`); the API returns 422 beyond it.
- Docker/Compose files are included but this sandbox has no Docker daemon,
  so the image build itself was not executed here. The Compose YAML parses,
  and the same app plus both drill clients were exercised under uvicorn locally.
- Verification uses strict `1e-9` on weights; the theoretical float difference
  from summation order is far below that.
