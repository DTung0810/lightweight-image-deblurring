# Formal approval records

`deblur doctor --approve --gate-index PATH --machine MACHINE` verifies G0–G6, metric and preflight evidence for the current host and fingerprint. It validates and records the per-experiment and total G4 forecasts and checks VRAM headroom and checkpoint save latency. A successful G8 writes `HOST_ID/EXECUTION_FINGERPRINT/environment_approval.json` with the total in `formal_estimate_seconds`. Report paths are relative to the machine output root. Each formal run keeps immutable approval snapshots at creation and at each attempt.

See §10 and §14 of the [specification](../../PROJECT_SPEC.md) for details.
