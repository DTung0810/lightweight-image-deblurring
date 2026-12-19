"""Stop requests are consumed only by the current run writer."""

import signal
import time
from pathlib import Path

from deblur.io import read_json, unique_id, utc_now, write_json


class StopController:
    def __init__(self, run, run_id, attempt_id, session):
        self.file = Path(run) / "control/STOP_REQUEST.json"
        self.run_id = run_id
        self.attempt_id = attempt_id
        self.started = time.monotonic()
        budget = session["max_seconds"]
        self.deadline = (
            None
            if budget is None
            else self.started + budget - session["stop_grace_seconds"]
        )
        self.reason = None
        self.handlers = {}

    def __enter__(self):
        for event in (signal.SIGINT, signal.SIGTERM):
            self.handlers[event] = signal.signal(event, self._signal)
        return self

    def __exit__(self, *_):
        for event, handler in self.handlers.items():
            signal.signal(event, handler)

    def _signal(self, signum, _):
        self.reason = signal.Signals(signum).name

    def requested(self):
        if self.reason:
            return True
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self.reason = "session_deadline"
            return True
        try:
            request = read_json(self.file)
        except FileNotFoundError:
            return False
        if (request["run_id"], request["attempt_id"]) == (self.run_id, self.attempt_id):
            self.reason = request["reason"]
        return self.reason is not None

    def consume(self):
        try:
            request = read_json(self.file)
        except FileNotFoundError:
            return
        if (request["run_id"], request["attempt_id"]) == (self.run_id, self.attempt_id):
            self.file.unlink(missing_ok=True)


def request_stop(store, *, wait, timeout):
    run = store.get_run()
    if not store.writer_active() or run.get("status") != "RUNNING":
        raise ValueError("Run has no active training attempt")
    path = store.path / "control/STOP_REQUEST.json"
    payload = {
        "request_id": unique_id(),
        "run_id": run["run_id"],
        "attempt_id": run["latest_attempt"],
        "reason": "operator_request",
        "created_at_utc": utc_now(),
    }
    write_json(path, payload)
    if wait:
        deadline = time.monotonic() + timeout
        while store.writer_active() and time.monotonic() < deadline:
            time.sleep(0.2)
        status = store.get_run()
        if store.writer_active() or status["status"] not in {"STOPPED", "FINISHED"}:
            raise TimeoutError(
                "Stop has not been acknowledged with a committed checkpoint"
            )
        store.select("latest")
    return path
