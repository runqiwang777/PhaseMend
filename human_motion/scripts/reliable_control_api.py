"""Persistent loopback HTTP client for high-rate SONIC reference updates."""
import http.client
import json
import threading
import time
import uuid


class ReliableControlAPI:
    def __init__(self, port):
        self.port = int(port)
        self.transport_faults = []
        self._connection = None
        self._lock = threading.Lock()

    def _discard_connection(self):
        connection = self._connection
        self._connection = None
        if connection is not None:
            connection.close()

    def request(self, method, path, body=None):
        with self._lock:
            if self._connection is None:
                self._connection = http.client.HTTPConnection(
                    "127.0.0.1", self.port, timeout=1.0
                )
            connection = self._connection
            try:
                data = json.dumps(body).encode() if body is not None else None
                connection.request(
                    method,
                    path,
                    body=data,
                    headers={
                        "Content-Type": "application/json",
                        "Connection": "keep-alive",
                    },
                )
                response = connection.getresponse()
                status = response.status
                payload = response.read()
                value = json.loads(payload)
                if response.will_close:
                    self._discard_connection()
                if status >= 400:
                    raise ValueError(f"HTTP {status}: {value}")
                return value
            except Exception:
                self._discard_connection()
                raise

    def retry(self, method, path, body=None):
        for attempt in range(5):
            try:
                return self.request(method, path, body)
            except (OSError, http.client.HTTPException) as exc:
                self.transport_faults.append(
                    {
                        "operation": method,
                        "path": path,
                        "attempt": attempt + 1,
                        "error": str(exc),
                    }
                )
                if attempt == 4:
                    raise
                time.sleep(0.02 * 2**attempt)

    def state(self):
        return self.retry("GET", "/api/state")

    def post(self, action, q=None, **kw):
        body = dict(action=action, **kw)
        if q is not None:
            body.update(q=q.tolist(), units="rad", joint_order="mujoco")
        if action != "operator":
            body["request_id"] = uuid.uuid4().hex
        accepted = self.retry("POST", "/api/command", body)
        if action not in ("takeover", "release"):
            return accepted
        until = time.monotonic() + 3.0
        while time.monotonic() < until:
            ack = self.retry("GET", "/api/command/" + body["request_id"])
            if ack["status"] == "rejected":
                raise RuntimeError(f"Command rejected: {ack}")
            if ack["status"] == "applied":
                return ack["state"]
            time.sleep(0.02)
        raise TimeoutError(
            "Command admission acknowledged, application unresolved; no new ID retry"
        )
