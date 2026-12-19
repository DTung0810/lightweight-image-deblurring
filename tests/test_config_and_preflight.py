from pathlib import Path

import pytest
import yaml

from deblur.config import (
    EXPERIMENTS,
    ConfigError,
    resolve_machine,
    resolve_recipe,
    scientific_identity,
)
from deblur.io import file_hash, read_json, write_json


def test_machine_config_cannot_change_science(tmp_path):
    original = resolve_recipe("baseline", "formal")
    config = tmp_path / "machine.yaml"
    template = yaml.safe_load(
        Path("configs/machines/ubuntu_server.example.yaml").read_text()
    )
    template["paths"]["gopro_root"] = str(tmp_path / "different-dataset-root")
    template["loader"]["num_workers"] = 0
    config.write_text(yaml.safe_dump(template))
    machine = resolve_machine(config)
    assert not machine["loader"]["persistent_workers"]
    assert "prefetch_factor" not in machine["loader"]
    assert scientific_identity(
        original, {"gopro_train": "hash"}
    ) == scientific_identity(
        resolve_recipe("baseline", "formal"), {"gopro_train": "hash"}
    )
    template["training"] = {"batch": 2}
    config.write_text(yaml.safe_dump(template))
    with pytest.raises(ConfigError, match="Unknown field"):
        resolve_machine(config)


def test_formal_approval_records_four_run_estimate(tmp_path, monkeypatch):
    from deblur.tools import doctor

    machine = {
        "machine_id": "fixture",
        "paths": {"output_root": str(tmp_path)},
        "session": {"stop_grace_seconds": 120},
    }
    execution = {"attention": {"version": "fixture"}}
    approval_file = tmp_path / "environment_approval.json"
    monkeypatch.setattr(doctor, "configure_torch", lambda machine: None)
    monkeypatch.setattr(doctor, "collect", lambda *args, **kwargs: execution)
    monkeypatch.setattr(doctor, "approval_path", lambda *args: approval_file)
    monkeypatch.setattr(doctor, "read_manifest", lambda _, name: ([], name))
    manifests = {name: name for name in ("gopro_train", "gopro_test", "hide_test")}
    index = {}

    def add(gate, checks, **metadata):
        path = doctor.report(
            machine, gate, execution, dict.fromkeys(checks, "PASS"), **metadata
        )
        index.setdefault(gate, []).append(
            {
                "report_path": path.relative_to(tmp_path).as_posix(),
                "report_sha256": file_hash(path),
            }
        )

    add("G0", doctor.REQUIRED_CHECKS["G0"], details={"manifest_hashes": manifests})
    for gate in ("G1", "G5", "G6"):
        add(gate, doctor.REQUIRED_CHECKS[gate])
    add("metric_reports", {"psnr_mse", "ssim3d", "ms_ssim", "vif"})
    add(
        "preflight_reports",
        {
            "data",
            "model",
            "metrics",
            "history",
            "completion",
            "pilot",
            "approval_rejection",
        },
        coverage={"real_pilot": True},
    )

    projections = {exp: (75 + index) * 3600 for index, exp in enumerate(EXPERIMENTS)}
    for exp, duration in projections.items():
        coverage = {
            "experiments": [exp],
            "scientific_hashes": {
                exp: scientific_identity(resolve_recipe(exp, "formal"), manifests)
            },
        }
        for gate in ("G2", "G3", "G4"):
            add(
                gate,
                doctor.REQUIRED_CHECKS[gate],
                coverage=coverage,
                details={
                    "formal_estimate_seconds": duration,
                    "checkpoint_save_p95_seconds": 1,
                    "training": {"minimum_free_bytes": 8 * 2**30},
                    "driver_free_memory": {"minimum_free_bytes": 8 * 2**30},
                }
                if gate == "G4"
                else None,
            )

    index_file = tmp_path / "gate_index.json"
    write_json(index_file, index)
    assert doctor.approve(machine, index_file) == approval_file
    approval = read_json(approval_file)
    assert approval["formal_estimate_seconds"] == sum(projections.values())
    g8 = read_json(tmp_path / approval["gates"]["G8"]["report_path"])
    assert g8["checks"]["runtime_estimate"] == "PASS"
    assert g8["details"]["formal_estimates_by_experiment_seconds"] == projections


@pytest.mark.gpu
def test_formal_preflight(target, evidence, request, tmp_path):
    from deblur.data.manifest import DEFAULT_ROOT, read_manifest
    from deblur.provenance import require_approval
    from deblur.reporting.curves import reconstruct
    from deblur.tools.inspect_model import inspect_model

    from test_protocol_boundaries import (
        test_final_epoch_phases_and_strict_cursor,
        test_formal_completion_requires_all_scheduled_results_and_valid_hide,
    )

    run = request.config.getoption("--pilot-run")
    if run is None:
        pytest.skip("Provide a completed real baseline pilot with --pilot-run")
    info, epochs, evaluations = reconstruct(run)
    assert (
        info["mode"] == "pilot"
        and info["experiment"] == "baseline"
        and info["history_complete"]
    )
    assert (
        len(epochs) == 2
        and len(evaluations) == 2
        and all(row["benchmark_valid"] for row in evaluations)
    )
    from deblur.io import digest

    pilot = read_json(Path(run) / "run.json")
    environment = read_json(
        Path(run) / "attempts" / pilot["latest_attempt"] / "environment.json"
    )
    assert environment["execution_fingerprint"] == digest(target[2])
    assert pilot["protocol_complete"]
    manifests = {
        name: read_manifest(DEFAULT_ROOT, name)[1]
        for name in ("gopro_train", "gopro_test", "hide_test")
    }
    audit = read_json(DEFAULT_ROOT / "audit_report.json")
    assert all(record["status"] == "PASS" for record in audit["datasets"].values())
    model_audit = inspect_model("baseline", tmp_path / "architecture_validation.json")
    assert set(read_json(model_audit)["variants"]) == set(EXPERIMENTS)
    test_final_epoch_phases_and_strict_cursor()
    test_formal_completion_requires_all_scheduled_results_and_valid_hide()
    from test_reporting_history import test_weighted_history_and_rollback

    test_weighted_history_and_rollback(tmp_path / "rollback")
    machine, _, execution = target
    with pytest.raises(FileNotFoundError):
        require_approval(
            machine | {"machine_id": "_fixture_no_approval"},
            execution,
            "fixture",
            manifests,
        )
    evidence(
        target,
        "preflight_reports",
        {
            "data",
            "model",
            "metrics",
            "history",
            "completion",
            "pilot",
            "approval_rejection",
        },
        details={"manifest_hashes": manifests, "pilot_run": str(run)},
        coverage={"real_pilot": True},
    )
