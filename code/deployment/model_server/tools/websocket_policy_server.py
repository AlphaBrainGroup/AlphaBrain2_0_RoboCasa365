# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License").
"""Websocket transport with bounded V2 batch execution.
"""
import asyncio
import json
import os
from pathlib import Path
import time
import websockets.asyncio.server
from . import msgpack_numpy
from .batch_executor import BatchExecutor


class WebsocketPolicyServer:
    def __init__(self, policy, host="0.0.0.0", port=10093, idle_timeout=-1, metadata=None,
                 *, max_batch_size=8, max_wait_ms=5.0, max_pending_requests=1024,
                 request_timeout_s=120.0, ready_file=None):
        self._host, self._port, self._metadata = host, port, metadata or {}
        self._idle_timeout, self._last_active, self._ready_file = idle_timeout, time.monotonic(), ready_file
        self.executor = BatchExecutor(policy, max_batch_size=max_batch_size, max_wait_ms=max_wait_ms,
            max_pending_requests=max_pending_requests, request_timeout_s=request_timeout_s)

    def serve_forever(self):
        asyncio.run(self.run())

    async def run(self):
        options = {}
        if self._host in ("127.0.0.1", "::1", "localhost") and os.environ.get("V2_LOCAL_WEBSOCKET_NO_PING_TIMEOUT") == "1":
            options["ping_timeout"] = None
        try:
            async with websockets.asyncio.server.serve(self._handler, self._host, self._port,
                                                       compression=None, max_size=None, **options) as server:
                if self._ready_file:
                    path = Path(self._ready_file)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(path.suffix + ".tmp")
                    temporary.write_text(json.dumps(self._metadata, indent=2, default=str) + "\n", encoding="utf-8")
                    temporary.replace(path)
                if self._idle_timeout > 0:
                    await self._idle_watchdog()
                else:
                    await server.serve_forever()
        finally:
            await self.executor.close()

    async def _idle_watchdog(self):
        while True:
            await asyncio.sleep(min(5, self._idle_timeout))
            if not self.executor.stats["pending_requests"] and time.monotonic() - self._last_active > self._idle_timeout:
                return

    async def _handler(self, websocket):
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self._metadata))
        try:
            async for raw in websocket:
                self._last_active = time.monotonic()
                try:
                    msg = msgpack_numpy.unpackb(raw)
                    response = await self._route_message(msg)
                except Exception as error:
                    response = self._error("default", str(error))
                await websocket.send(packer.pack(response))
        except websockets.ConnectionClosed:
            return

    async def _route_message(self, msg):
        if not isinstance(msg, dict):
            return self._error("default", "Message must be a dict")
        request_id, kind = msg.get("request_id", "default"), msg.get("type", "infer")
        if kind == "ping":
            return {"status": "ok", "ok": True, "type": "ping", "request_id": request_id,
                    "batching": self.executor.stats}
        if kind not in ("infer", "predict_action"):
            return self._error(request_id, f"Unsupported message type '{kind}'")
        try:
            data = await self.executor.submit(msg["payload"], request_id=request_id)
            return {"status": "ok", "ok": True, "type": "inference_result", "request_id": request_id, "data": data}
        except Exception as error:
            return self._error(request_id, str(error))

    @staticmethod
    def _error(request_id, message):
        return {"status": "error", "ok": False, "type": "inference_result", "request_id": request_id,
                "error": {"message": message}}
