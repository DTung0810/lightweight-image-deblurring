import math

import numpy as np
import pytest
import torch

from deblur.config import resolve_recipe
from deblur.engine.state import (
    EPOCH_FINALIZE_PENDING,
    EVAL_PENDING,
    FINISHED,
    TRAINING_COMPLETE,
    new_epoch,
    protocol_failures,
    validate_state,
)
from deblur.engine.trainer import build_optimizer
from deblur.evaluation.metrics import decode_score, encode_score


def test_step_lr_resume_near_milestone():
    recipe = resolve_recipe("baseline", "formal")
    model = torch.nn.Linear(1, 1)
    adam, lr = build_optimizer(model, recipe)
    for _ in range(499):
        adam.step()
        lr.step()
    assert adam.param_groups[0]["lr"] == 1e-4
    saved_adam, saved_lr = adam.state_dict(), lr.state_dict()
    adam.step()
    lr.step()
    assert adam.param_groups[0]["lr"] == 5e-5
    backup_adam, backup_lr = build_optimizer(model, recipe)
    backup_adam.load_state_dict(saved_adam)
    backup_lr.load_state_dict(saved_lr)
    backup_adam.step()
    backup_lr.step()
    assert backup_adam.param_groups[0]["lr"] == 5e-5
    assert backup_lr.state_dict() == lr.state_dict()


def test_final_epoch_phases_and_strict_cursor():
    recipe = resolve_recipe("baseline", "formal")
    recipe["budget"].update(epochs=1, evaluation_every=1)
    state = {
        "schema": "training_state_v1",
        "completed_epochs": 0,
        "global_step": 0,
        "manifest_hashes": {"gopro_train": "fixture"},
        "numpy_version": np.__version__,
        "base_seed": 100,
        "shuffle_rng": "deblur-shuffle-v1",
        "crop_rng": "deblur-crop-v1",
    }
    new_epoch(state, 7, 100, position=0)
    validate_state(state, recipe, 7, state["manifest_hashes"])
    state.update(global_step=2, next_sample_position=7, phase=EPOCH_FINALIZE_PENDING)
    state["partial_epoch"].update(samples=7, updates=2)
    validate_state(state, recipe, 7, state["manifest_hashes"])
    for phase in (EVAL_PENDING, TRAINING_COMPLETE, FINISHED):
        state.update(phase=phase, completed_epochs=1)
        validate_state(state, recipe, 7, state["manifest_hashes"])
    state["completed_epochs"] = 2
    with pytest.raises(ValueError):
        validate_state(state, recipe, 7, state["manifest_hashes"])


def test_perfect_psnr_is_valid_and_json_safe():
    perfect = encode_score(math.inf)
    assert perfect == {"value": None, "status": "positive_infinity"}
    assert decode_score(perfect) > decode_score(encode_score(100))
    assert decode_score(perfect) >= decode_score(perfect)
    assert decode_score(encode_score(None, "undefined_reference_information")) is None


@pytest.mark.parametrize(
    "experiment,epochs,updates",
    [
        ("baseline", 3000, 1_578_000),
        ("rotation0", 2600, 1_367_600),
        ("one_stage", 2600, 1_367_600),
        ("no_dinat", 2600, 1_367_600),
    ],
)
def test_formal_completion_requires_all_scheduled_results_and_valid_hide(
    experiment, epochs, updates
):
    recipe = resolve_recipe(experiment, "formal")
    assert recipe["training"]["epochs"] == recipe["budget"]["epochs"] == epochs
    assert recipe["budget"]["evaluation_every"] == 100
    assert recipe["evaluation"]["every_epochs"] == 100
    refs = [
        {"epoch": epoch, "status": "completed_valid"}
        for epoch in range(100, epochs + 1, 100)
    ]
    state = {
        "completed_epochs": epochs,
        "global_step": updates,
        "evaluation_refs": refs,
        "best": {"checkpoint_id": "best"},
        "hide_evaluation": {
            "checkpoint_id": "best",
            "status": "completed_valid",
        },
    }
    assert protocol_failures(state, recipe, 2103) == []
    mismatched = state | {
        "hide_evaluation": state["hide_evaluation"] | {"checkpoint_id": "other"}
    }
    assert "HIDE checkpoint does not match GoPro best" in protocol_failures(
        mismatched, recipe, 2103
    )
    assert protocol_failures(state | {"evaluation_refs": refs[:-1]}, recipe, 2103)
    refs[0]["status"] = "completed_invalid"
    assert protocol_failures(state, recipe, 2103) == [
        f"Expected {epochs // 100} valid scheduled GoPro evaluations, got {epochs // 100 - 1}"
    ]
    reasons = protocol_failures(
        state | {"best": None, "hide_evaluation": None}, recipe, 2103
    )
    assert "HIDE: not_evaluated" in reasons
