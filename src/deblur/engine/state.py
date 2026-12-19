"""Checks at the boundaries where training can be interrupted."""

import numpy as np
import torch

from deblur.data.sampler import epoch_permutation

TRAIN = "TRAIN"
EPOCH_FINALIZE_PENDING = "EPOCH_FINALIZE_PENDING"
EVAL_PENDING = "EVAL_PENDING"
TRAINING_COMPLETE = "TRAINING_COMPLETE"
FINISHED = "FINISHED"
PHASES = {TRAIN, EPOCH_FINALIZE_PENDING, EVAL_PENDING, TRAINING_COMPLETE, FINISHED}


def empty_epoch():
    return {
        "samples": 0,
        "updates": 0,
        "pixel_sum": 0.0,
        "fft_sum": 0.0,
        "weighted_sum": 0.0,
        "total_sum": 0.0,
        "train_seconds": 0.0,
        "checkpoint_seconds": 0.0,
        "peak_allocated_bytes": 0,
        "peak_reserved_bytes": 0,
    }


def new_epoch(state, count, seed, *, position):
    state.update(
        epoch_index=position,
        next_sample_position=0,
        partial_epoch=empty_epoch(),
        permutation=torch.from_numpy(epoch_permutation(position, count, seed)),
        phase=TRAIN,
    )


def validate_state(state, recipe, count, manifest_hashes):
    phase = state["phase"]
    epoch = state["epoch_index"]
    completed = state["completed_epochs"]
    cursor = state["next_sample_position"]
    batch = recipe["training"]["batch_size"]
    budget = recipe["budget"]["epochs"]
    permutation = state["permutation"]
    if (
        state["schema"] != "training_state_v1"
        or phase not in PHASES
        or not 0 <= epoch < budget
        or not 0 <= completed <= budget
        or not 0 <= cursor <= count
    ):
        raise ValueError("Invalid checkpoint counters/phase")
    if (
        state["manifest_hashes"] != manifest_hashes
        or state["numpy_version"] != np.__version__
    ):
        raise ValueError("Checkpoint data identity differs")
    if (state["shuffle_rng"], state["crop_rng"], state["base_seed"]) != (
        "deblur-shuffle-v1",
        "deblur-crop-v1",
        recipe["training"]["seed"],
    ):
        raise ValueError("Checkpoint randomness policy differs")
    if permutation.dtype != torch.int64 or not np.array_equal(
        permutation.numpy(), epoch_permutation(epoch, count, state["base_seed"])
    ):
        raise ValueError("Invalid saved epoch permutation")
    partial = state["partial_epoch"]
    updates = (cursor + batch - 1) // batch
    if (
        (cursor % batch and cursor != count)
        or partial["samples"] != cursor
        or partial["updates"] != updates
        or state["global_step"] != epoch * ((count + batch - 1) // batch) + updates
    ):
        raise ValueError("Inconsistent partial epoch and update counters")
    if phase in (TRAIN, EPOCH_FINALIZE_PENDING):
        if completed != epoch or (cursor == count) != (phase == EPOCH_FINALIZE_PENDING):
            raise ValueError("Inconsistent active training phase")
    elif cursor != count or completed != epoch + 1:
        raise ValueError("Inconsistent finalized epoch")
    if phase == EVAL_PENDING and completed % recipe["budget"]["evaluation_every"]:
        raise ValueError("Evaluation is pending outside a scheduled epoch")
    if phase in (TRAINING_COMPLETE, FINISHED) and completed != budget:
        raise ValueError("Terminal training state before final epoch")


def protocol_failures(state, recipe, samples_per_epoch):
    budget = recipe["budget"]
    epochs, cadence = budget["epochs"], budget["evaluation_every"]
    batch = recipe["training"]["batch_size"]
    updates = epochs * ((samples_per_epoch + batch - 1) // batch)
    failures = []
    if (state["completed_epochs"], state["global_step"]) != (epochs, updates):
        failures.append(
            f"Expected {epochs} completed epochs and {updates} optimizer updates"
        )
    schedule = list(range(cadence, epochs + 1, cadence))
    committed = state["evaluation_refs"]
    if (
        [item["epoch"] for item in committed] != schedule
        or any(item["status"] != "completed_valid" for item in committed)
        or state["best"] is None
    ):
        valid = sum(item["status"] == "completed_valid" for item in committed)
        failures.append(
            f"Expected {len(schedule)} valid scheduled GoPro evaluations, got {valid}"
        )
    if recipe["mode"] == "formal":
        hide = state["hide_evaluation"] or {"status": "not_evaluated"}
        if hide["status"] != "completed_valid":
            failures.append(f"HIDE: {hide['status']}")
        elif (
            state["best"] is None
            or hide["checkpoint_id"] != state["best"]["checkpoint_id"]
        ):
            failures.append("HIDE checkpoint does not match GoPro best")
    return failures
