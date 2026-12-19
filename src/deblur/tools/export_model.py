import shutil

import torch

from deblur.engine.checkpoint import read_state
from deblur.engine.run_store import RunStore
from deblur.io import atomic_bytes, file_hash, read_json, unique_id, write_json


def export_model(run, selector):
    store = RunStore(run)
    folder, checkpoint = store.select(selector)
    meta = store.get_run()
    root = store.path.parents[2] if meta["mode"] == "formal" else store.path.parents[1]
    target = root / "exports" / unique_id()
    target.mkdir(parents=True)
    state = read_state(folder / "state.pt")
    torch.save(state["model"], target / "model_weights.pt")
    shutil.copyfile(store.path / "config.resolved.yaml", target / "model_config.yaml")
    shutil.copyfile(
        store.path / "assumptions.snapshot.json", target / "assumptions.json"
    )
    summaries = {}
    best = checkpoint["best"]
    if best and best["checkpoint_id"] == checkpoint["checkpoint_id"]:
        summaries["gopro"] = read_json(store.path / best["evaluation"] / "summary.json")
    latest_manifest = store.select("latest")[1]
    hide = latest_manifest["hide_evaluation"]
    if hide and hide.get("checkpoint_id") == checkpoint["checkpoint_id"]:
        summaries["hide"] = read_json(store.path / hide["path"] / "summary.json")
    write_json(target / "metrics.json", summaries)
    write_json(
        target / "manifest.json",
        {
            "schema": "deblur_inference_export_v1",
            "run_id": meta["run_id"],
            "checkpoint_id": checkpoint["checkpoint_id"],
            "checkpoint_manifest_sha256": checkpoint["manifest_sha256"],
            "scientific_hash": meta["scientific_hash"],
            "dataset_hashes": meta["manifest_hashes"],
            "weights_only": True,
        },
    )
    sums = "".join(
        f"{file_hash(path)}  {path.name}\n" for path in sorted(target.iterdir())
    )
    atomic_bytes(target / "SHA256SUMS", sums.encode("utf-8"))
    return target
