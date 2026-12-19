from pathlib import Path

from deblur.config import CONFIG_ROOT, resolve_machine

OUTPUTS = (
    "smoke",
    "pilot",
    "formal",
    "checks",
    "benchmarks",
    "comparisons",
    "exports",
)


def init_workspace(machine_file):
    machine_file = Path(machine_file)
    if not machine_file.exists() and machine_file.name.endswith(".local.yaml"):
        template = (
            CONFIG_ROOT
            / "machines"
            / machine_file.name.replace(".local.yaml", ".example.yaml")
        )
        if template.is_file():
            machine_file.parent.mkdir(parents=True, exist_ok=True)
            with machine_file.open("xb") as stream:
                stream.write(template.read_bytes())
    machine = resolve_machine(machine_file)
    paths = machine["paths"]
    for key in ("gopro_root", "hide_root"):
        if not Path(paths[key]).is_dir():
            raise FileNotFoundError(f"{key} does not exist: {paths[key]}")
    root = Path(paths["output_root"])
    for location in OUTPUTS:
        (root / location).mkdir(parents=True, exist_ok=True)
    for location in (
        "data/downloads",
        "data/manifests",
        "data/raw",
        paths["cache_root"],
    ):
        Path(location).mkdir(parents=True, exist_ok=True)
    return root
