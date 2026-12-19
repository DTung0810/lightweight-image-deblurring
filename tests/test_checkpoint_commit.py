from pathlib import Path

import pytest

from deblur.engine.history import History
from deblur.engine.run_store import RunStore

pytestmark = pytest.mark.skipif(
    __import__("sys").platform == "win32", reason="Linux writer locks"
)


def fixture_store(tmp_path):
    store = RunStore(tmp_path / "fixture")
    attempt = store.path / "attempts/fixture_attempt"
    attempt.mkdir(parents=True)
    history = History(store.path, attempt, {"tensorboard_enabled": False})
    state = {
        "checkpoint_sequence": 0,
        "global_step": 0,
        "phase": "TRAIN",
        "completed_epochs": 0,
        "scientific_hash": "fixture",
        "manifest_hashes": {},
        "execution_fingerprint": "fixture",
        "best": None,
        "pending_checkpoint": None,
        "evaluation_refs": [],
        "hide_evaluation": None,
    }
    return store, history, state


def test_checkpoint_failure_and_checksum_recovery(tmp_path, monkeypatch):
    import deblur.engine.checkpoint as checkpoint
    import deblur.engine.run_store as run_store

    store, history, state = fixture_store(tmp_path)
    with store.writer():
        oldest, _ = store.commit(state, history, "fixture_attempt", 3)

        def failed_write(path, _):
            path.write_bytes(b"incomplete")
            raise OSError("fault before staging finishes")

        with monkeypatch.context() as patch:
            patch.setattr(checkpoint, "write_state", failed_write)
            with pytest.raises(OSError, match="fault"):
                store.commit(state.copy(), history, "fixture_attempt", 3)
        assert store.select("latest")[1]["checkpoint_id"] == oldest["checkpoint_id"]

        publish = run_store.write_json

        def fail_before_pointer(path, value):
            if Path(path).name == "latest.json":
                raise OSError("fault before pointer publication")
            publish(path, value)

        with monkeypatch.context() as patch:
            patch.setattr(run_store, "write_json", fail_before_pointer)
            with pytest.raises(OSError, match="fault"):
                store.commit(state.copy(), history, "fixture_attempt", 3)
        assert store.select("latest")[1]["checkpoint_id"] == oldest["checkpoint_id"]

        history.append("train_steps", {"global_step": 1})
        state["global_step"] = 1
        latest, _ = store.commit(state, history, "fixture_attempt", 3)
        assert len(store.lineage(latest["checkpoint_id"])) == 2
        (store.path / "checkpoints" / latest["checkpoint_id"] / "state.pt").write_bytes(
            b"corrupt"
        )
        assert (
            store.recover_latest("fixture_attempt")[1]["checkpoint_id"]
            == oldest["checkpoint_id"]
        )
        assert (
            list(store.records(store.lineage(oldest["checkpoint_id"]), "train_steps"))
            == []
        )


def test_best_recovery_after_latest_publication(tmp_path, monkeypatch):
    store, history, state = fixture_store(tmp_path)
    with store.writer():
        first, _ = store.commit(state, history, "fixture_attempt", 3)
        best = {key: first[key] for key in ("checkpoint_id", "manifest_sha256")}
        state["best"] = best
        original = store.reconcile_best

        def interrupt(_):
            raise OSError("fault after latest pointer publication")

        with monkeypatch.context() as patch:
            patch.setattr(store, "reconcile_best", interrupt)
            with pytest.raises(OSError, match="fault"):
                store.commit(state, history, "fixture_attempt", 3)
        recovered = store.select("latest")[1]
        assert recovered["checkpoint_id"] != first["checkpoint_id"]
        assert recovered["best"] == best
        original(recovered["best"])
        assert store.select("best_gopro")[1]["checkpoint_id"] == first["checkpoint_id"]
        with pytest.raises(RuntimeError, match="active writer"):
            with RunStore(store.path).writer():
                pass


@pytest.mark.gpu
def test_storage_gate(target, evidence, tmp_path, monkeypatch):
    test_checkpoint_failure_and_checksum_recovery(tmp_path / "recovery", monkeypatch)
    test_best_recovery_after_latest_publication(tmp_path / "best", monkeypatch)
    evidence(
        target,
        "G6",
        {
            "staging_fault",
            "publication_fault",
            "best_repair",
            "checksum_recovery",
            "rollback_history",
        },
    )
