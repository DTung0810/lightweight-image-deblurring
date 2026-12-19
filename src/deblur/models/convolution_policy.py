"""Machine-local ResBlock execution settings, independent of the recipe."""

from pathlib import Path

from deblur import V1_DOMAIN
from deblur.io import digest, read_json

BATCHES = (3, 4, 6, 8)
SIZES = {128: 64, 64: 128, 32: 256}
DIRECTIONS = ("forward", "data_grad", "filter_grad")
DEFAULT_CONVOLUTION = {
    "backend": "torch",
    "channels": [128],
    "workspace_mib": 4608,
    "plan_file": None,
    "dmfn_pointwise": False,
    "fused_norm": False,
}
PLAN_SCHEMA = "deblur_cudnn_convolution_plan_v1"
_LEGACY_PLAN_SCHEMA = V1_DOMAIN.decode("ascii") + "_cudnn_convolution_plan_v1"


def shape_key(shape):
    return "x".join(map(str, shape))


def shapes_for(channels):
    return [(b, c, SIZES[c], SIZES[c]) for c in channels for b in BATCHES]


def _validate_spec(spec):
    if spec is None:
        return
    if (
        not isinstance(spec, dict)
        or set(spec) != {"engine", "knobs"}
        or type(spec["engine"]) is not int
        or spec["engine"] < 0
        or not isinstance(spec["knobs"], list)
    ):
        raise ValueError("Invalid cuDNN engine specification")
    for knob in spec["knobs"]:
        if (
            not isinstance(knob, list)
            or len(knob) != 2
            or any(type(value) is not int for value in knob)
            or knob[0] < 0
        ):
            raise ValueError("Invalid cuDNN engine knob")
    if len({knob[0] for knob in spec["knobs"]}) != len(spec["knobs"]):
        raise ValueError("Duplicate cuDNN engine knob")


def convolution_identity(machine, gpu_uuid, cudnn_version):
    config = (
        DEFAULT_CONVOLUTION
        if machine is None
        else machine.get("convolution", DEFAULT_CONVOLUTION)
    )
    backend = config["backend"]
    dinat = {
        "dmfn_pointwise": config.get("dmfn_pointwise", False),
        "fused_norm": config.get("fused_norm", False),
    }
    if backend == "torch":
        return {"backend": backend, **dinat}
    policy = {
        "backend": backend,
        "channels": sorted(config["channels"]),
        **dinat,
    }
    if backend == "winograd":
        return {**policy, "implementation": "fp32_f2_3@1", "weight_partials": 8}
    path = Path(config["plan_file"])
    plan = read_json(path)
    if (
        not isinstance(plan, dict)
        or plan.get("schema") not in (PLAN_SCHEMA, _LEGACY_PLAN_SCHEMA)
        or plan.get("gpu_uuid") != gpu_uuid
        or plan.get("cudnn_version") != str(cudnn_version)
        or not isinstance(plan.get("plans"), dict)
    ):
        raise ValueError("cuDNN plan file must match the CUDA device and cuDNN version")
    selected = {}
    for shape in shapes_for(policy["channels"]):
        key = shape_key(shape)
        entry = plan["plans"].get(key)
        if not isinstance(entry, dict) or set(entry) != set(DIRECTIONS):
            raise ValueError(f"Missing or invalid cuDNN plan for {key}")
        for spec in entry.values():
            _validate_spec(spec)
        selected[key] = entry
    return {
        **policy,
        "implementation": "fp32_cudnn_9.10.2@1",
        "workspace_bytes": config["workspace_mib"] * 2**20,
        "plans": selected,
        "plans_sha256": digest(selected),
    }
