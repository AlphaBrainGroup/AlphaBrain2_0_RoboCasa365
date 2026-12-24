# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License").
# Implemented by [Jinhui YE / HKUST University] in [2025].
"""Synchronous client for the V2 single-request websocket protocol."""
import os
import time
from typing import Dict, Optional, Tuple


class WebsocketClientPolicy:
    def __init__(self, host: str = "127.0.0.1", port: Optional[int] = 10093,
                 api_key: Optional[str] = None, connect_timeout: float = 600,
                 request_timeout: float = 120):
        self._uri = f"ws://{host}" + (f":{port}" if port is not None else "")
        import websockets.sync.client
        from . import msgpack_numpy
        self._websocket_client = websockets.sync.client
        self._msgpack_numpy = msgpack_numpy
        self._packer = msgpack_numpy.Packer()
        self._api_key, self._request_timeout = api_key, request_timeout
        self._connect_options = {}
        if host in ("127.0.0.1", "::1", "localhost") and os.environ.get("V2_LOCAL_WEBSOCKET_NO_PING_TIMEOUT") == "1":
            self._connect_options["ping_timeout"] = None
        self._ws, self._server_metadata = self._wait_for_server(connect_timeout)

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self, timeout: float) -> Tuple[object, Dict]:
        started = time.monotonic()
        while True:
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                break
            conn = None
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                conn = self._websocket_client.connect(self._uri, compression=None, max_size=None,
                    additional_headers=headers, open_timeout=min(150, remaining), **self._connect_options)
                remaining = timeout - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("Connection deadline elapsed before metadata")
                metadata = conn.recv(timeout=remaining)
            except OSError:
                if conn is not None:
                    conn.close()
                time.sleep(min(0.2, max(0.0, timeout - (time.monotonic() - started))))
                continue
            try:
                decoded = self._msgpack_numpy.unpackb(metadata)
                if not isinstance(decoded, dict):
                    raise ValueError("Policy server metadata must be an object")
            except Exception:
                conn.close()
                raise
            return conn, decoded
        raise TimeoutError(f"Failed to connect to server within {timeout} seconds")

    def _request(self, message):
        self._ws.send(self._packer.pack(message))
        response = self._ws.recv(timeout=self._request_timeout)
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server: {response}")
        decoded = self._msgpack_numpy.unpackb(response)
        if decoded.get("status") == "error":
            error = decoded.get("error", {}).get("message", "unknown server error")
            raise RuntimeError(f"Inference server error: {error}")
        return decoded

    def infer(self, obs: Dict) -> Dict:
        envelope = self._request({"payload": obs, "type": "infer"})
        return envelope["data"]

    def predict_action(self, query_info: Dict) -> Dict:
        """The V1 benchmark interfaces' call (benchmarks/*/eval/model2*_interface.py): the whole envelope, data included."""
        return self._request({"payload": query_info, "type": "infer"})

    def close(self) -> None:
        self._ws.close()
