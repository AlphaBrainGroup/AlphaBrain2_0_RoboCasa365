"""Async bounded queue with one synchronous model execution thread.
"""
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time

from .batching import batch_key, collate_requests, request_size, split_result
from .performance import PerformanceLog


@dataclass(eq=False)
class _Request:
    # Queue removal uses request identity because payloads contain NumPy arrays.
    payload: dict
    key: tuple
    size: int
    created: float
    future: asyncio.Future
    request_id: str


class BatchExecutor:
    def __init__(self, policy, *, max_batch_size=8, max_wait_ms=5.0,
                 max_pending_requests=1024, request_timeout_s=120.0):
        if max_batch_size < 1 or max_pending_requests < 1 or max_wait_ms < 0 or request_timeout_s <= 0:
            raise ValueError("Invalid batching limits")
        self.policy = policy
        self.max_batch_size = max_batch_size
        self.max_wait_s = max_wait_ms / 1000
        self.max_pending_requests = max_pending_requests
        self.request_timeout_s = request_timeout_s
        self._queue = deque()
        self._wake = asyncio.Event()
        self._runner = None
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy")
        self._closed = False
        self._outstanding = 0
        self._active = []
        self._batches = 0
        self.perf = PerformanceLog("batch_executor")

    @property
    def stats(self):
        return {"pending_requests": self._outstanding, "batches": self._batches}

    async def submit(self, payload, *, request_id="default"):
        if self._closed:
            raise RuntimeError("Batch executor is closed")
        size = request_size(payload)
        key = batch_key(payload)
        if size > self.max_batch_size:
            raise ValueError(f"Request batch {size} exceeds max_batch_size={self.max_batch_size}")
        if self._outstanding >= self.max_pending_requests:
            self.perf.count("rejected_full")
            raise RuntimeError("Inference queue is full; retry later")
        if self._runner is None:
            self._runner = asyncio.create_task(self._run())
        future = asyncio.get_running_loop().create_future()
        created = time.monotonic()
        self._queue.append(_Request(payload, key, size, created, future, request_id))
        self._outstanding += 1
        self.perf.count("requests")
        self._wake.set()
        try:
            return await asyncio.wait_for(future, self.request_timeout_s)
        except asyncio.TimeoutError:
            self.perf.count("timeouts")
            raise
        finally:
            self._outstanding -= 1
            self.perf.observe(request_s=time.monotonic() - created)
            if future.cancelled():
                self._queue = deque(item for item in self._queue if item.future is not future)

    def _execute(self, requests):
        payload = collate_requests([item.payload for item in requests])
        output = self.policy.predict_action(**payload)
        return split_result(output, [item.size for item in requests])

    async def _run(self):
        while not self._closed:
            self._queue = deque(item for item in self._queue if not item.future.done())
            if not self._queue:
                self._wake.clear()
                await self._wake.wait()
                continue

            first = self._queue.popleft()
            self._active = [first]
            deadline = first.created + self.max_wait_s
            while not self._closed and sum(item.size for item in self._active) < self.max_batch_size:
                remaining_capacity = self.max_batch_size - sum(item.size for item in self._active)
                compatible = next(
                    (item for item in self._queue
                     if item.key == first.key and item.size <= remaining_capacity and not item.future.done()),
                    None,
                )
                if compatible is not None:
                    self._queue.remove(compatible)
                    self._active.append(compatible)
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), remaining)
                except asyncio.TimeoutError:
                    break

            self._active = [item for item in self._active if not item.future.done()]
            if not self._active:
                continue
            if self._closed:
                for item in self._active:
                    if not item.future.done():
                        item.future.set_exception(RuntimeError("Batch executor is closed"))
                self._active = []
                break

            batch = list(self._active)
            self._batches += 1
            started = time.monotonic()
            self.perf.count("batches")
            self.perf.observe(batch_size=sum(item.size for item in batch))
            for item in batch:
                self.perf.observe(queue_s=started - item.created)
            self.perf.event("batch_start", request_ids=[item.request_id for item in batch])
            try:
                outputs = await asyncio.get_running_loop().run_in_executor(self._thread, self._execute, batch)
            except Exception as error:
                self.perf.count("failed_batches")
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(RuntimeError(f"Policy inference failed: {error}"))
            else:
                for item, output in zip(batch, outputs):
                    if not item.future.done():
                        item.future.set_result(output)
            finally:
                self.perf.observe(inference_s=time.monotonic() - started)
                self._active = []

    async def close(self):
        self._closed = True
        for item in [*self._queue, *self._active]:
            if not item.future.done():
                item.future.set_exception(RuntimeError("Batch executor is closed"))
        self._queue.clear()
        self._wake.set()
        if self._runner is not None:
            await self._runner
        self._thread.shutdown(wait=True)
        self.perf.flush()
