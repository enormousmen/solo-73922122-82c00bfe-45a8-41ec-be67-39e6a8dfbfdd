# Elastic Batch-Synchronous Linear Classifier (local drill)

A FastAPI + NumPy training drill for a **batch-synchronous elastic** linear
classifier. It reproduces the scenario where a worker node is temporarily
reclaimed: the job keeps going, workers can be resized mid-batch, one result
slice can be withheld, and late/stale worker reports are ignored. Final
weights and per-step sample progress match a single-worker reference run.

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
# service `coordinator` listens on http://localhost:8000
# service `drill` runs the end-to-end scenario and exits 0 if verification passes
```

`drill` waits for the coordinator healthcheck, then drives: hold a slice, resize
3→1 workers, replay two late stale reports, release the slice, resize back to 3,
finish, and verify.

## Run locally (no Docker)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt pytest
uvicorn app.main:app --port 8000
python -m app.drill_client --base-url http://127.0.0.1:8000
pytest -q
```

## API examples

```bash
# 1. create a run with 3 workers
curl -s -X POST localhost:8000/runs \
  -H 'content-type: application/json' \
  -d '{"num_workers": 3, "learning_rate": 0.5}'

# 2. a simulated worker asks for its leases (returns shard id + attempt + weights)
curl -s -X POST localhost:8000/runs/<run_id>/assign \
  -H 'content-type: application/json' -d '{"worker_id": "worker-1"}'

# 3. worker reports its slice gradient back (count-weighted, mean BCE gradient)
curl -s -X POST localhost:8000/runs/<run_id>/report \
  -H 'content-type: application/json' -d '{
    "batch_id": 0, "shard_id": "b0-s1", "worker_id": "worker-1", "attempt": 1,
    "sample_indices": [1, 2], "sample_count": 2,
    "gradient": [0.0, -0.9242, -0.48745, 0.53685, -0.0576]
  }'

# 4. withhold one slice result for the current batch
curl -s -X POST localhost:8000/runs/<run_id>/hold/b0-s1 \
  -H 'content-type: application/json' -d '{"held": true}'

# 5. release it -> batch commits atomically
curl -s -X POST localhost:8000/runs/<run_id>/hold/b0-s1 \
  -H 'content-type: application/json' -d '{"held": false}'

# 6. resize workers mid-batch (old leases become stale)
curl -s -X POST localhost:8000/runs/<run_id>/workers \
  -H 'content-type: application/json' -d '{"num_workers": 1}'

# 7. finish, inspect, and verify against the single-worker reference
curl -s -X POST localhost:8000/runs/<run_id>/run_to_completion
curl -s localhost:8000/runs/<run_id>
curl -s localhost:8000/runs/<run_id>/verify
```

Other endpoints: `GET /health`, `GET /dataset`, `GET /reference?learning_rate=0.5`,
`POST /runs/{id}/step` (one worker round-trip).

## Verified behaviour

- `pytest -q` → 28 passed, including reference equality for 1/2/3 initial
  workers, resize-down (no wait), resize-up, hold/release, duplicate and wrong
  gradient rejection, concurrent reports committing once, 10 seeded random
  interleavings of resize/hold/stale-replay, and combined hold+resize+late
  scenarios.
- Live drill against uvicorn: 3 workers → hold `b0-s1` → 1 worker with two
  stale 409s → release → finish (`committed_samples=30`,
  `max_abs_weight_diff=0.0` for default LR; tolerance `1e-9`).

## Known gaps / notes

- Simulated workers are in-process/HTTP clients (`app/drill_client.py`,
  `app/main.py::_roundtrip`); there is no separate worker service or queue.
  The lease/attempt protocol is the part that models reclamation.
- A slice is held by clamping it (`held`); the coordinator still accepts and
  stages a report for it if one arrives, but the batch commit is blocked until
  the hold is released. Only one slice may be held at a time.
- Run state is in memory: a coordinator restart drops runs; no persistence,
  no authentication, no rate limiting (local drill only).
- `num_workers` is capped at 3 (`MAX_WORKERS`); the API returns 422 beyond it.
- Docker/Compose files are included but this sandbox has no Docker daemon,
  so the image build itself was not executed here. The Compose YAML parses,
  and the same app + drill client were exercised under uvicorn locally.
- Verification uses strict `1e-9` on weights; the theoretical float difference
  from summation order is far below that.
