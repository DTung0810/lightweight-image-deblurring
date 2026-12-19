"""A real full-epoch continuous/resumed comparison in separate Python processes."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


def _equal(a, b):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b)
        for first, second in zip(a, b):
            _equal(first, second)
    else:
        assert a == b


def _worker(machine_file, run, cutoff):
    import time

    from deblur.config import resolve_machine, resolve_recipe
    from deblur.engine.checkpoint import read_state
    from deblur.engine.control import StopController
    from deblur.engine.history import History
    from deblur.engine.run_store import RunStore
    from deblur.engine.trainer import (
        Trainer,
        _close_attempt,
        _model_hash,
        _open_attempt,
        _write_provenance,
        data_inputs,
    )
    from deblur.io import unique_id
    from deblur.models.network import build_model
    from deblur.provenance import collect, configure_torch

    class Interruptible(Trainer):
        def _batch(self, *args):
            super()._batch(*args)
            if (cutoff == "mid" and self.state["global_step"] == 3) or (
                cutoff == "last" and self.state["global_step"] == 526
            ):
                self.stop.reason = cutoff

        def _finalize_epoch(self):
            super()._finalize_epoch()
            if cutoff == "eval":
                self.stop.reason = cutoff

    machine = resolve_machine(machine_file)
    machine["monitoring"]["tensorboard_enabled"] = False
    recipe = resolve_recipe("baseline", "formal")
    # Preserve a full 2,103-sample epoch; reduce only the test fixture's evaluation budget.
    recipe["budget"].update(epochs=1, evaluation_every=1, gopro_limit=2)
    recipe["mode"] = "pilot"
    device = configure_torch(machine)
    execution = collect(device, machine=machine)
    data = data_inputs(machine, recipe)
    model = build_model(recipe, convolution=execution["resblock_convolution"])
    store = RunStore(run)
    attempt = unique_id()
    start = time.monotonic()
    state, source = None, None
    with store.writer(attempt_id=attempt):
        if (store.path / "run.json").exists():
            directory, manifest = store.select("latest")
            state = read_state(directory / "state.pt")
            source = manifest["checkpoint_id"]
        else:
            _write_provenance(
                store, recipe, execution, None, data, _model_hash(model), model
            )
        directory = _open_attempt(
            store, attempt, machine, execution, None, "acceptance_fixture", source
        )
        history = History(store.path, directory, machine["monitoring"])
        stop = StopController(
            store.path,
            store.path.name,
            attempt,
            machine["session"] | {"max_seconds": None},
        )
        with stop:
            trainer = Interruptible(
                store,
                recipe,
                machine,
                execution,
                data,
                device,
                model,
                history,
                stop,
                state,
            )
            status = trainer.run()
        history.close()
        _close_attempt(store, directory, status, stop.reason, time.monotonic() - start)


@pytest.mark.gpu
def test_actual_training_resume(target, evidence, request, tmp_path):
    from deblur.engine.checkpoint import read_state
    from deblur.engine.run_store import RunStore
    from deblur.reporting.curves import reconstruct

    from test_protocol_boundaries import (
        test_final_epoch_phases_and_strict_cursor,
        test_step_lr_resume_near_milestone,
    )

    machine_file = request.config.getoption("--machine-config").resolve()
    a, b = tmp_path / "continuous", tmp_path / "resumed"
    env = dict(os.environ, PYTHONHASHSEED="100", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    expected_phases = {
        "mid": "TRAIN",
        "last": "EPOCH_FINALIZE_PENDING",
        "eval": "EVAL_PENDING",
    }
    for directory, cutoff in (
        (a, "none"),
        (b, "mid"),
        (b, "last"),
        (b, "eval"),
        (b, "none"),
    ):
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                str(machine_file),
                str(directory),
                cutoff,
            ],
            env=env,
            check=True,
        )
        _, manifest = RunStore(directory).select("latest")
        assert manifest["phase"] == expected_phases.get(cutoff, "FINISHED")
    states, steps = [], []
    for run in (a, b):
        store = RunStore(run)
        checkpoint, manifest = store.select("latest")
        states.append(read_state(checkpoint / "state.pt"))
        lineage = store.lineage(manifest["checkpoint_id"])
        steps.append(
            [
                {
                    key: step[key]
                    for key in (
                        "global_step",
                        "epoch_index",
                        "batch_size_actual",
                        "lr",
                        "pixel_loss",
                        "fft_loss_raw",
                        "fft_loss_weighted",
                        "total_loss",
                        "sample_ids",
                    )
                }
                for step in store.records(lineage, "train_steps")
            ]
        )
        info, epochs, evaluations = reconstruct(run)
        assert info["history_complete"]
        assert epochs[0]["samples"] == 2103 and epochs[0]["updates"] == 526
        assert len(evaluations) == 1 and evaluations[0]["benchmark_valid"]
    assert steps[0] == steps[1]
    for field in (
        "model",
        "optimizer",
        "scheduler",
        "rng",
        "permutation",
        "global_step",
        "completed_epochs",
        "phase",
        "next_sample_position",
    ):
        _equal(states[0][field], states[1][field])
    assert states[0]["best"]["psnr"] == states[1]["best"]["psnr"]
    test_step_lr_resume_near_milestone()
    test_final_epoch_phases_and_strict_cursor()
    evidence(
        target,
        "G5",
        {
            "full_epoch",
            "mid_epoch",
            "batch_last",
            "finalize_pending",
            "eval_pending",
            "lr_boundary",
            "state_equality",
        },
        details={
            "full_epoch_updates": 526,
            "samples": 2103,
            "interruptions": expected_phases,
            "state_equality": ["model", "optimizer", "scheduler", "rng", "data_cursor"],
        },
    )


if __name__ == "__main__":
    _worker(*sys.argv[1:])
