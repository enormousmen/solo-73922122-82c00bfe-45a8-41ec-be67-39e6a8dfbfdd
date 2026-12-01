"""Process-wide sample quota shared by all concurrently running training jobs.

The operator sets one total sample budget when the service starts (the
``SAMPLE_QUOTA`` environment variable, see :data:`DEFAULT_SAMPLE_QUOTA`).  A
job joins the budget at creation time (``use_quota=true``).  The accounting
rules are:

* **Reserve before dispatch.**  Before the first slice of a batch is leased
  out, the coordinator reserves the *whole* batch's sample count against the
  budget.  Re-dispatch (resize), duplicate collection and held slices all reuse
  that single reservation — no extra budget is ever taken for them.
* **Reserved -> used on whole-batch commit.**  A reservation only becomes
  "used" when the complete batch commits atomically.  Withheld or in-flight
  batches keep occupying their reservation until they commit or the job is
  cancelled.
* **Cancellation releases reservations, never committed usage.**  Cancelling a
  job releases the reservation of every batch that has not committed; batches
  already committed keep their usage for as long as the job exists.
* **Reuse after the job ends.**  A finished or cancelled job frees its whole
  footprint (reserved + used), so blocked jobs can then retry their original
  batch.  ``total_committed`` is a monotonic audit counter of every sample ever
  counted as used, independent of reuse.

The manager is thread-safe.  Coordinator code always holds the run lock before
taking the manager lock, so the nesting order is run-lock -> quota-lock and no
deadlock cycle is possible.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Dict

DEFAULT_SAMPLE_QUOTA = 30


class QuotaExceeded(Exception):
    """Raised when a whole-batch reservation does not fit the remaining budget."""

    def __init__(self, *, requested: int, reserved: int, used: int, limit: int):
        self.requested = requested
        self.reserved = reserved
        self.used = used
        self.limit = limit
        self.available = limit - reserved - used
        super().__init__(
            f"sample quota exhausted: requested {requested}, "
            f"available {self.available} (limit {limit}, reserved {reserved}, "
            f"used {used})"
        )


@dataclass
class _Reservation:
    batch_id: int
    amount: int


@dataclass
class QuotaManager:
    """In-memory reservation ledger shared by every quota-enabled run."""

    limit: int = DEFAULT_SAMPLE_QUOTA
    _reserved: int = 0
    _used: int = 0
    _total_committed: int = 0
    # run_id -> {batch_id: reserved sample amount}; a run holds at most one
    # open reservation at a time (its current batch).
    _reservations: Dict[str, Dict[int, int]] = field(default_factory=dict)
    _used_by_run: Dict[str, int] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    # ------------------------------------------------------------------
    # Configuration / introspection
    # ------------------------------------------------------------------
    def configure(self, limit: int) -> None:
        """Reset the ledger with a new limit (used at startup / in tests)."""
        if limit < 0:
            raise ValueError("sample quota limit must be >= 0")
        with self._lock:
            self.limit = int(limit)
            self._reserved = 0
            self._used = 0
            self._total_committed = 0
            self._reservations = {}
            self._used_by_run = {}

    def snapshot(self) -> dict:
        with self._lock:
            reserved = self._reserved
            used = self._used
            return {
                "limit": self.limit,
                "reserved": reserved,
                "used": used,
                "available": self.limit - reserved - used,
                "total_committed": self._total_committed,
                "runs": {
                    run_id: {
                        "reserved": sum(batches.values()),
                        "used": self._used_by_run.get(run_id, 0),
                        "reservations": [
                            {"batch_id": b, "amount": amount}
                            for b, amount in sorted(batches.items())
                        ],
                    }
                    # Include enrolled runs that currently hold nothing (e.g.
                    # a blocked run waiting for budget) for full visibility.
                    for run_id, batches in sorted(self._reservations.items())
                },
            }

    def run_view(self, run_id: str) -> dict:
        """Quota fields embedded in a single run's public state."""
        with self._lock:
            batches = self._reservations.get(run_id, {})
            reserved = sum(batches.values())
            used = self._used_by_run.get(run_id, 0)
            # An enrolled run may momentarily hold neither an open reservation
            # nor used samples (e.g. right after a failed whole-batch reserve);
            # membership of either ledger marks it as enrolled.
            return {
                "enrolled": run_id in self._reservations
                or run_id in self._used_by_run,
                "reserved": reserved,
                "used": used,
                "footprint": reserved + used,
                "reservations": [
                    {"batch_id": b, "amount": amount}
                    for b, amount in sorted(batches.items())
                ],
            }

    # ------------------------------------------------------------------
    # Reservation lifecycle
    # ------------------------------------------------------------------
    def reserve(self, run_id: str, batch_id: int, amount: int) -> None:
        """Reserve ``amount`` samples for one whole batch before dispatch.

        Raises :class:`QuotaExceeded` without mutating any state if the budget
        cannot cover the full batch.  Re-reserving the same (run, batch) pair is
        an idempotent no-op so retries cannot double-charge.
        """
        if amount <= 0:
            raise ValueError("reservation amount must be positive")
        with self._lock:
            batches = self._reservations.setdefault(run_id, {})
            existing = batches.get(batch_id)
            if existing is not None:
                if existing != amount:
                    raise RuntimeError(
                        f"batch {batch_id} of run {run_id!r} already reserved "
                        f"with {existing} samples, asked for {amount}"
                    )
                return
            available = self.limit - self._reserved - self._used
            if amount > available:
                raise QuotaExceeded(
                    requested=amount,
                    reserved=self._reserved,
                    used=self._used,
                    limit=self.limit,
                )
            batches[batch_id] = amount
            self._reserved += amount

    def commit(self, run_id: str, batch_id: int) -> int:
        """Move a batch's reservation into the used column.

        Called while the whole batch commits atomically.  Returns the committed
        amount.  A missing reservation means the batch was never reserved
        (non-enrolled run) — nothing is charged in that case.
        """
        with self._lock:
            batches = self._reservations.get(run_id)
            if not batches or batch_id not in batches:
                return 0
            amount = batches.pop(batch_id)
            self._reserved -= amount
            self._used += amount
            self._total_committed += amount
            self._used_by_run[run_id] = self._used_by_run.get(run_id, 0) + amount
            return amount

    def release_reservation(self, run_id: str, batch_id: int) -> int:
        """Give back one uncommitted batch's reservation (cancellation)."""
        with self._lock:
            batches = self._reservations.get(run_id)
            if not batches or batch_id not in batches:
                return 0
            amount = batches.pop(batch_id)
            self._reserved -= amount
            return amount

    def release_all_reservations(self, run_id: str) -> int:
        """Release every uncommitted reservation held by a run."""
        with self._lock:
            batches = self._reservations.get(run_id, {})
            amount = sum(batches.values())
            batches.clear()
            self._reserved -= amount
            return amount

    def release_run(self, run_id: str) -> dict:
        """Free a finished/cancelled run's whole footprint.

        Uncommitted reservations are released and any committed usage held by
        the run is given back so the budget can serve other jobs.
        """
        with self._lock:
            released_reserved = self.release_all_reservations(run_id)
            released_used = self._used_by_run.pop(run_id, 0)
            self._used -= released_used
            self._reservations.pop(run_id, None)
            return {
                "released_reserved": released_reserved,
                "released_used": released_used,
            }


def _limit_from_env() -> int:
    raw = os.environ.get("SAMPLE_QUOTA")
    if raw is None or raw.strip() == "":
        return DEFAULT_SAMPLE_QUOTA
    value = int(raw)
    if value < 0:
        raise ValueError("SAMPLE_QUOTA must be >= 0")
    return value


# Process-wide singleton, configured once at service startup.
quota = QuotaManager(limit=_limit_from_env())
