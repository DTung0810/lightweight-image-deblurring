"""Collect execution identity and validate formal approval evidence."""

import hashlib
import importlib.metadata
import os
import platform
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from deblur.config import ENVIRONMENT
from deblur.io import digest, file_hash, nfc, read_json, within

APPROVAL_SCHEMA = "environment_approval_v1"
GATES = ("G0", "G1", "G2", "G3", "G4", "G5", "G6", "G8")


def configure_torch(machine):
    import torch

    for key, expected in ENVIRONMENT.items():
        if os.environ.get(key) != expected:
            raise RuntimeError(f"{key}={expected} must be set before process startup")
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Training and target checks require Ubuntu Linux")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    index = machine["device"]["cuda_index"]
    if index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device index unavailable: {index}")
    torch.cuda.set_device(index)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)
    return torch.device("cuda", index)


def _git(*args):
    result = subprocess.run(
        ["git", *args],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def code_identity():
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=all")
    patch_process = subprocess.run(
        ["git", "diff", "HEAD", "--binary"], capture_output=True, check=False
    )
    patch = patch_process.stdout if patch_process.returncode == 0 else b""
    source_files = sorted(
        path
        for root in (Path("src/deblur"), Path("configs"))
        for path in root.rglob("*")
        if path.suffix in (".py", ".yaml") and not path.name.endswith(".local.yaml")
    )
    result = {
        "commit": commit,
        "tree": _git("rev-parse", "HEAD^{tree}"),
        "dirty": status != "",
        "status": status,
        "remote": _git("config", "--get", "remote.origin.url"),
        "diff_sha256": hashlib.sha256(patch).hexdigest() if patch else None,
        "source_hashes": {path.as_posix(): file_hash(path) for path in source_files},
    }
    return result, patch


def _normalize_distribution(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def collect(device, *, formal=False, machine=None):
    import torch

    from deblur.models.attention import BACKEND
    from deblur.models.convolution_policy import convolution_identity

    props = torch.cuda.get_device_properties(device)
    version_string = Path("/proc/sys/kernel/osrelease").read_text().strip()
    os_release = platform.freedesktop_os_release()
    distributions = {
        _normalize_distribution(dist.metadata["Name"]): dist.version
        for dist in importlib.metadata.distributions()
        if dist.metadata.get("Name")
    }
    uv = subprocess.check_output(["uv", "--version"], text=True).strip().split()[1]
    code, _ = code_identity()
    if formal and (code["dirty"] or not code["commit"] or not code["tree"]):
        raise RuntimeError("Formal execution requires a clean Git commit and tree")
    gpu_uuid = getattr(props, "uuid", None)
    if gpu_uuid is None:
        raise RuntimeError("CUDA did not report a device UUID")
    uuid_text = str(gpu_uuid)
    rows = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"],
            text=True,
        )
        .strip()
        .splitlines()
    )
    drivers = {
        gpu.lower().removeprefix("gpu-"): driver
        for gpu, driver in (
            [part.strip() for part in row.split(",", 1)] for row in rows
        )
    }
    driver = drivers.get(uuid_text.lower().removeprefix("gpu-"))
    if driver is None and len(set(drivers.values())) == 1:
        driver = next(iter(drivers.values()))
    if not driver:
        raise RuntimeError(
            "Cannot determine the NVIDIA driver of the selected CUDA device"
        )
    metadata = nfc(
        {
            "schema": "execution_fingerprint_v1",
            "os": {
                "id": os_release["ID"],
                "version": os_release["VERSION_ID"],
                "kernel": version_string,
                "arch": platform.machine(),
                "kind": "linux",
            },
            "gpu": {
                "uuid": uuid_text,
                "name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "memory_bytes": props.total_memory,
                "driver_version": driver,
            },
            "python": {
                "implementation": platform.python_implementation(),
                "version": platform.python_version(),
                "build": sys.version,
                "executable_sha256": file_hash(sys.executable),
                "uv_version": uv,
                "pin_sha256": file_hash(".python-version"),
            },
            "dependencies": {
                "lock_sha256": file_hash("uv.lock"),
                "pyproject_sha256": file_hash("pyproject.toml"),
                "installed": distributions,
                "torch_cuda": torch.version.cuda,
                "cudnn": str(torch.backends.cudnn.version()),
            },
            "source": {
                "commit": code["commit"],
                "tree": code["tree"],
                "working_tree_sha256": digest(code["source_hashes"])
                if code["dirty"]
                else None,
            },
            "attention": {
                "id": "triton_fused_rpb",
                "version": BACKEND,
                "implementation_sha256": file_hash("src/deblur/models/attention.py"),
                "kernel_sha256": file_hash("src/deblur/models/attention_triton.py"),
                "dinat_sha256": file_hash("src/deblur/models/dinat.py"),
            },
            "stage_execution": {
                "train_rotated_square_cuda": "batch_native_and_companion",
                "stage_sha256": file_hash("src/deblur/models/stage.py"),
            },
            "resblock_convolution": convolution_identity(
                machine, uuid_text, torch.backends.cudnn.version()
            ),
            "cuda_allocator": {"evaluation": "release_unused_cache_at_boundaries"},
            "numerics": {
                **{key: os.environ.get(key) for key in ENVIRONMENT},
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "cuda.matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
                "cudnn.benchmark": torch.backends.cudnn.benchmark,
                "cudnn.deterministic": torch.backends.cudnn.deterministic,
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
                "amp": False,
                "compile": False,
                "cuda_graphs": False,
                "model_precision": "fp32",
                "torch_fft_dtype": "complex64",
                "fft": "weighted_rfft2",
                "cuda_adam": "fused",
                "model_memory_format": "channels_last",
                "training_mode": "train",
                "evaluation_mode": "eval_inference_mode",
            },
        }
    )
    if formal:
        verify_stack(metadata)
    return metadata


def verify_stack(metadata):
    python = metadata["python"]
    if (python["implementation"], python["version"], python["uv_version"]) != (
        "CPython",
        "3.12.16",
        "0.13.9",
    ):
        raise RuntimeError("Expected managed CPython 3.12.16 and uv 0.13.9")
    managed = subprocess.check_output(
        ["uv", "python", "find", "--managed-python"], text=True
    ).strip()
    if Path(managed).resolve() != Path(sys.executable).resolve():
        raise RuntimeError(
            "Running interpreter does not match the uv-managed interpreter"
        )
    system = metadata["os"]
    if (system["id"], system["arch"]) != ("ubuntu", "x86_64") or system[
        "version"
    ] not in ("22.04", "24.04"):
        raise RuntimeError("Expected Ubuntu 22.04 or 24.04 on Linux x86-64")
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    installed = metadata["dependencies"]["installed"]
    for requirement in (
        pyproject["project"]["dependencies"] + pyproject["dependency-groups"]["dev"]
    ):
        name, expected = requirement.split("==", 1)
        if installed.get(_normalize_distribution(name)) != expected:
            raise RuntimeError(f"Dependency mismatch: {requirement}")
    if (
        installed.get("natten") is not None
        or installed.get("triton") != "3.4.0"
        or metadata["dependencies"]["torch_cuda"] != "12.8"
    ):
        raise RuntimeError("Expected CUDA 12.8, Triton 3.4.0 and no NATTEN package")
    numerics = metadata["numerics"]
    expected = {
        **ENVIRONMENT,
        "float32_matmul_precision": "highest",
        "cuda.matmul.allow_tf32": False,
        "cudnn.allow_tf32": False,
        "cudnn.benchmark": False,
        "cudnn.deterministic": True,
        "deterministic_algorithms": True,
        "deterministic_warn_only": False,
    }
    if any(numerics[key] != value for key, value in expected.items()):
        raise RuntimeError("Numerical flags differ from the formal recipe")


def approval_path(host_id, fingerprint):
    return (
        Path("environment/approvals")
        / host_id
        / fingerprint
        / "environment_approval.json"
    )


def file_evidence(root, entry):
    path = within(root, entry["report_path"])
    if file_hash(path) != entry["report_sha256"]:
        raise ValueError(f"Evidence checksum mismatch: {path}")
    return read_json(path)


def require_approval(machine, metadata, scientific_hash, manifest_hashes):
    fingerprint = digest(metadata)
    path = approval_path(machine["machine_id"], fingerprint)
    approval = read_json(path)
    if (
        approval["schema"] != APPROVAL_SCHEMA
        or approval.get("scope") != "single_host"
        or approval["status"] != "PASS"
        or approval["host_id"] != machine["machine_id"]
        or approval["execution_fingerprint"] != fingerprint
        or approval["execution_metadata"] != metadata
        or set(approval["gates"]) != set(GATES)
    ):
        raise RuntimeError("Approval schema, status, host or fingerprint mismatch")
    root = machine["paths"]["output_root"]
    for gate, entry in approval["gates"].items():
        report = file_evidence(root, entry)
        if (
            entry["status"] != "PASS"
            or report.get("status") != "PASS"
            or report.get("gate_id") != gate
            or report.get("execution_fingerprint") != fingerprint
        ):
            raise RuntimeError(f"Invalid approval evidence: {gate}")
        if (
            gate == "G8"
            and report.get("details", {}).get("approval_scope") != "single_host"
        ):
            raise RuntimeError("G8 evidence does not match the single-host scope")
        for reference in report.get("inputs", []):
            if file_evidence(root, reference).get("status") != "PASS":
                raise RuntimeError(f"Invalid underlying evidence: {gate}")
    coverage = approval["coverage"]
    if scientific_hash not in coverage["scientific_hashes"]:
        raise RuntimeError("Scientific recipe absent from approval")
    if any(coverage["manifest_hashes"].get(k) != v for k, v in manifest_hashes.items()):
        raise RuntimeError("Manifest differs from approved data")
    if coverage["backend"] != metadata["attention"]["version"]:
        raise RuntimeError("Attention backend differs from approval")
    if coverage["storage_device"] != Path(root).stat().st_dev:
        raise RuntimeError("Output filesystem differs from approved storage")
    return path
