"""
In-process pub/sub + replay buffer for SSE streams, so a client that
disconnects and reconnects (network blip, mobile tab backgrounded, etc.)
doesn't lose events emitted while it was gone — it resumes from wherever it
left off instead of only being able to poll GET /research/{job_id} for a
coarse status string.

## Why this shape
Previously the SSE generator in routes.py *was* the thing driving
graph.astream() — if the client disconnected, nothing kept the run's
progress anywhere, so a reconnect had no way to catch up; the graph might
even keep running server-side with zero consumers, per the original flagged
limitation. Now:

1. POST /research/stream and POST /research/{job_id}/review each start the
   graph run as a background asyncio task that PUBLISHES events into a
   JobEventBus, instead of yielding them directly to the HTTP response.
2. The HTTP response — for the original connection AND any reconnect — is
   just a subscriber to that bus via GET /research/{job_id}/stream (or the
   initial POST response itself, which subscribes from event 0).
3. Each event gets a monotonically increasing id (SSE's standard "id: N"
   field). A reconnecting client sends `Last-Event-ID: N`; subscribe()
   replays everything after that id from the buffer, then continues live.

## Known limits, stated plainly rather than hidden
- **In-process memory, not Redis/a queue.** Correct for this project's
  single-process deployment. WRONG the moment you run more than one API
  worker — a reconnect could land on a process that never saw the run. If
  you deploy with multiple workers/processes, this needs a shared backend
  (Redis Streams is the natural fit) instead of the module-level dict below.
- **Buffers expire JOB_BUFFER_TTL_SECONDS after the run pauses/finishes**,
  not instantly — so a reconnect shortly after completion still catches the
  final event(s). A reconnect attempt after that window gets a single
  synthetic status event (from the DB) instead of full replay — see
  routes.py's GET /research/{job_id}/stream.
- **A bus "closes" when the graph run pauses at human_review (interrupt),
  not just when it fully finishes.** That's correct: the run genuinely stops
  producing events at that point (the whole reason for using LangGraph's
  checkpointer here is that a review can sit for hours/days). The
  awaiting_review period itself is covered by GET /research/{job_id}'s
  status field, not by SSE replay. When /review resumes, a NEW bus is
  created under the same job_id key.
"""
import asyncio
import logging
import time
from dataclasses import dataclass, field

logger = logging.getLogger("api.event_stream")

JOB_BUFFER_TTL_SECONDS = 600  # keep a paused/finished run's buffer around this long for late reconnects


@dataclass
class _Event:
    id: int
    data: str  # pre-formatted "data: {...}\n\n" SSE line (no "id:" prefix yet)


@dataclass
class JobEventBus:
    events: list[_Event] = field(default_factory=list)
    done: bool = False
    _next_id: int = 1
    _condition: asyncio.Condition = field(default_factory=asyncio.Condition)

    async def publish(self, data: str) -> None:
        async with self._condition:
            self.events.append(_Event(id=self._next_id, data=data))
            self._next_id += 1
            self._condition.notify_all()

    async def close(self) -> None:
        async with self._condition:
            self.done = True
            self._condition.notify_all()

    async def subscribe(self, after_id: int = 0):
        """Yield SSE lines (with an "id: N" line prepended to each) for every
        event with id > after_id: buffered ones first, then live ones as
        they arrive, until the bus is closed. Safe for multiple concurrent
        subscribers on the same bus (original connection + a reconnect that
        raced it, in principle)."""
        next_index = 0
        while True:
            async with self._condition:
                await self._condition.wait_for(lambda: len(self.events) > next_index or self.done)
                pending = [e for e in self.events[next_index:] if e.id > after_id]
                next_index = len(self.events)
                is_done = self.done

            for event in pending:
                yield f"id: {event.id}\n{event.data}"

            if is_done:
                return


_buses: dict[str, JobEventBus] = {}


def create_bus(job_id: str) -> JobEventBus:
    """Registers a fresh bus for job_id, replacing any prior one (e.g. a
    /review resume creates a new bus for the same job_id after the initial
    /stream run's bus closed at the interrupt)."""
    bus = JobEventBus()
    _buses[job_id] = bus
    return bus


def get_bus(job_id: str) -> JobEventBus | None:
    return _buses.get(job_id)


async def _expire_bus_later(job_id: str, bus: JobEventBus) -> None:
    await asyncio.sleep(JOB_BUFFER_TTL_SECONDS)
    # Only evict if it's still the same bus instance registered — a /review
    # resume may have already replaced it with a new one under this job_id,
    # and we don't want to evict that newer, still-live bus.
    if _buses.get(job_id) is bus:
        _buses.pop(job_id, None)
        logger.debug("Expired event buffer for job %s", job_id)


def schedule_expiry(job_id: str, bus: JobEventBus) -> None:
    """Call once `bus` is closed."""
    asyncio.create_task(_expire_bus_later(job_id, bus))