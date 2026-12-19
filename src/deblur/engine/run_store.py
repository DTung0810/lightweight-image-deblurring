"""One writer per run, checkpoint publication and committed ancestry."""

import contextlib
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

from deblur.io import (
    atomic_bytes,
    canonical_bytes,
    file_hash,
    read_json,
    sync_directory,
    unique_id,
    utc_now,
    within,
    write_json,
)

CHECKPOINT_ID = re.compile(r"cp_[0-9]{8}_[0-9]{8}_[A-Za-z0-9_]+")


class RunStore:
    def __init__(self, run):
        self.path = Path(run).resolve()
        self.locked = False

    def get_run(self):
        return read_json(self.path / "run.json")

    def set_run(self, **values):
        self._assert_writer()
        current = self.get_run()
        current.update(values)
        write_json(self.path / "run.json", current)

    def _assert_writer(self):
        if not self.locked:
            raise RuntimeError("Run writer lock required")

    @contextlib.contextmanager
    def writer(self, *, attempt_id=None):
        import fcntl

        directory = self.path / "locks"
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "writer.lock").open("ab") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Run already has an active writer") from error
            self.locked = True
            try:
                write_json(
                    directory / "owner.json",
                    {
                        "pid": os.getpid(),
                        "hostname": os.uname().nodename,
                        "attempt_id": attempt_id,
                        "acquired_at_utc": utc_now(),
                    },
                )
                yield self
            finally:
                self.locked = False
                (directory / "owner.json").unlink(missing_ok=True)
                fcntl.flock(lock, fcntl.LOCK_UN)

    def writer_active(self):
        import fcntl

        try:
            with (self.path / "locks/writer.lock").open("rb") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True
                fcntl.flock(lock, fcntl.LOCK_UN)
        except FileNotFoundError:
            pass
        return False

    def event(self, attempt, kind, **fields):
        file = self.path / "attempts" / attempt / "events.jsonl"
        with file.open("ab") as stream:
            stream.write(
                canonical_bytes(
                    {
                        "event": kind,
                        "attempt_id": attempt,
                        "time": utc_now(),
                        **fields,
                    }
                )
                + b"\n"
            )
            stream.flush()
            os.fsync(stream.fileno())

    @property
    def ledger(self):
        return self.path / "history/lineage.jsonl"

    def _add_node(self, node):
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open("a+b") as stream:
            stream.seek(0, os.SEEK_END)
            end = stream.tell()
            if end:
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) != b"\n":
                    stream.seek(0)
                    content = stream.read()
                    stream.truncate(content.rfind(b"\n") + 1)
            stream.write(canonical_bytes(node) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        sync_directory(self.ledger.parent)

    def lineage(self, checkpoint_id):
        nodes = {}
        with self.ledger.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                node = json.loads(line)
                key = node["checkpoint_id"]
                if key in nodes:
                    raise ValueError(f"Duplicate lineage node: {key}")
                nodes[key] = node
        lineage, seen = [], set()
        while checkpoint_id is not None:
            if checkpoint_id in seen or checkpoint_id not in nodes:
                raise ValueError(f"Invalid committed ancestry at {checkpoint_id}")
            seen.add(checkpoint_id)
            node = nodes[checkpoint_id]
            lineage.append(node)
            checkpoint_id = node["parent_id"]
        return lineage[::-1]

    def pointer(self, name):
        return read_json(self.path / "pointers" / f"{name}.json")

    def _checkpoint(self, checkpoint_id, expected_hash=None):
        if not CHECKPOINT_ID.fullmatch(checkpoint_id):
            raise ValueError(f"Invalid checkpoint ID: {checkpoint_id}")
        directory = self.path / "checkpoints" / checkpoint_id
        manifest = directory / "manifest.json"
        manifest_hash = file_hash(manifest)
        if expected_hash and manifest_hash != expected_hash:
            raise ValueError(f"Checkpoint manifest checksum mismatch: {checkpoint_id}")
        metadata = read_json(manifest)
        payload = directory / "state.pt"
        checksum = file_hash(payload)
        if (
            metadata["checkpoint_id"] != checkpoint_id
            or metadata["state_sha256"] != checksum
            or metadata["state_size"] != payload.stat().st_size
        ):
            raise ValueError(f"Checkpoint payload mismatch: {checkpoint_id}")
        expected = f"{checksum}  state.pt\n{manifest_hash}  manifest.json\n"
        if (directory / "SHA256SUMS").read_text(encoding="utf-8") != expected:
            raise ValueError(f"Checkpoint checksum file mismatch: {checkpoint_id}")
        return directory, metadata | {"manifest_sha256": manifest_hash}

    def select(self, selector):
        if selector in ("latest", "best_gopro"):
            pointer = self.pointer(selector)
            return self._checkpoint(
                pointer["checkpoint_id"], pointer["manifest_sha256"]
            )
        latest = self.pointer("latest")
        nodes = self.lineage(latest["checkpoint_id"])
        node = next((node for node in nodes if node["checkpoint_id"] == selector), None)
        if node is None:
            raise ValueError(f"Checkpoint is not on committed lineage: {selector}")
        return self._checkpoint(selector, node["manifest_sha256"])

    def recover_latest(self, attempt):
        self._assert_writer()
        try:
            return self.select("latest")
        except (OSError, ValueError) as error:
            pointer = self.pointer("latest")
            for node in reversed(self.lineage(pointer["checkpoint_id"])[:-1]):
                try:
                    directory, manifest = self._checkpoint(
                        node["checkpoint_id"], node["manifest_sha256"]
                    )
                except (OSError, ValueError):
                    continue
                write_json(
                    self.path / "pointers/latest.json",
                    {
                        "checkpoint_id": node["checkpoint_id"],
                        "manifest_sha256": node["manifest_sha256"],
                    },
                )
                self.event(
                    attempt,
                    "CHECKPOINT_RECOVERED",
                    from_checkpoint=pointer["checkpoint_id"],
                    checkpoint_id=node["checkpoint_id"],
                    reason=str(error),
                )
                return directory, manifest
            raise RuntimeError("No verified committed ancestor remains") from error

    def reconcile_best(self, best):
        self._assert_writer()
        path = self.path / "pointers/best_gopro.json"
        if best is None:
            path.unlink(missing_ok=True)
            if path.parent.exists():
                sync_directory(path.parent)
        else:
            self._checkpoint(best["checkpoint_id"], best["manifest_sha256"])
            write_json(path, best)

    def commit(self, state, history, attempt, keep_recent):
        from deblur.engine.checkpoint import write_state

        self._assert_writer()
        started = time.monotonic()
        pointer_path = self.path / "pointers/latest.json"
        previous = self.pointer("latest") if pointer_path.exists() else None
        parent_id = previous["checkpoint_id"] if previous else None
        sequence = state["checkpoint_sequence"] + 1
        checkpoint_id = f"cp_{sequence:08d}_{state['global_step']:08d}_{unique_id()}"
        spans = history.frontier()
        history_node = {
            "checkpoint_id": checkpoint_id,
            "parent_id": parent_id,
            "sequence": sequence,
            "attempt_id": attempt,
            "global_step": state["global_step"],
            "spans": spans,
            "evaluations": state["evaluation_refs"],
            "hide_evaluation": state["hide_evaluation"],
        }
        state.update(checkpoint_sequence=sequence, history_frontier=history_node)
        checkpoints = self.path / "checkpoints"
        staging = checkpoints / ".staging" / checkpoint_id
        staging.mkdir(parents=True)
        write_state(staging / "state.pt", state)
        payload_hash = file_hash(staging / "state.pt")
        manifest = history_node | {
            "schema": "checkpoint_manifest_v1",
            "phase": state["phase"],
            "scientific_hash": state["scientific_hash"],
            "manifest_hashes": state["manifest_hashes"],
            "execution_fingerprint": state["execution_fingerprint"],
            "state_sha256": payload_hash,
            "state_size": (staging / "state.pt").stat().st_size,
            "best": state["best"],
            "completed_epochs": state["completed_epochs"],
            "pending_checkpoint": state["pending_checkpoint"],
            "created_at_utc": utc_now(),
        }
        write_json(staging / "manifest.json", manifest)
        manifest_hash = file_hash(staging / "manifest.json")
        atomic_bytes(
            staging / "SHA256SUMS",
            f"{payload_hash}  state.pt\n{manifest_hash}  manifest.json\n".encode(
                "ascii"
            ),
        )
        sync_directory(staging)
        target = checkpoints / checkpoint_id
        os.rename(staging, target)
        sync_directory(checkpoints)
        sync_directory(staging.parent)
        pointer = {"checkpoint_id": checkpoint_id, "manifest_sha256": manifest_hash}
        self._add_node(history_node | pointer)
        write_json(pointer_path, pointer)
        history.committed(spans)
        self.event(
            attempt,
            "CHECKPOINT_COMMITTED",
            checkpoint_id=checkpoint_id,
            phase=state["phase"],
        )
        self.reconcile_best(state["best"])
        self._retain(pointer, state, keep_recent)
        return manifest | pointer, time.monotonic() - started

    def _retain(self, pointer, state, keep_recent):
        lineage = self.lineage(pointer["checkpoint_id"])
        # Keep a verified recovery ancestor even when optional retention is zero.
        protected = {
            node["checkpoint_id"] for node in lineage[-max(2, keep_recent + 1) :]
        }
        for node in lineage[-max(2, keep_recent + 1) :]:
            checkpoint = (
                self.path / "checkpoints" / node["checkpoint_id"] / "manifest.json"
            )
            if checkpoint.is_file():
                manifest = read_json(checkpoint)
                best = manifest.get("best")
                if best:
                    protected.add(best["checkpoint_id"])
                if manifest.get("pending_checkpoint"):
                    protected.add(manifest["pending_checkpoint"]["checkpoint_id"])
        for field in ("best", "pending_checkpoint"):
            if state[field]:
                protected.add(state[field]["checkpoint_id"])
        directory = self.path / "checkpoints"
        for node in lineage:
            checkpoint_id = node["checkpoint_id"]
            if checkpoint_id in protected or not CHECKPOINT_ID.fullmatch(checkpoint_id):
                continue
            path = within(directory, checkpoint_id)
            if path.is_dir():
                shutil.rmtree(path)

    def records(self, lineage, kind):
        for node in lineage:
            for span in node["spans"]:
                if span["kind"] != kind:
                    continue
                path = within(self.path, span["path"])
                with path.open("rb") as stream:
                    stream.seek(span["start"])
                    data = stream.read(span["end"] - span["start"])
                if hashlib.sha256(data).hexdigest() != span["sha256"]:
                    raise ValueError(f"Committed history span changed: {path}")
                for line in data.splitlines():
                    yield json.loads(line)
