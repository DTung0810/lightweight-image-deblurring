# Run and acceptance operations

Run commands from the repository root on the Ubuntu server. The commands below document runtime verification for the revision selected for acceptance.

~~~sh
MACHINE=configs/machines/ubuntu_server.local.yaml
uv run --locked deblur doctor --machine "$MACHINE"
uv run --locked deblur train --experiment baseline --mode smoke --machine "$MACHINE"
uv run --locked deblur train --experiment baseline --mode pilot --machine "$MACHINE"
for experiment in baseline rotation0 one_stage no_dinat; do
  uv run --locked deblur benchmark --experiment "$experiment" --machine "$MACHINE"
done
~~~

The benchmarks provide G2–G4 and an end-to-end estimate for each recipe. They measure batch sizes 4 and 3, native GoPro and HIDE inference, CPU metrics and checkpoint I/O. G4 estimates the cost of a full run from its configured training limit and evaluation schedule, including one final HIDE evaluation. G8 requires at least 4 GiB of measured free VRAM and records each G4 estimate and their sum.

The benchmark uses the same loss check, backward, Adam update and loss transfer as the trainer. It warms up five updates per batch size and measures 100 batch-4 updates and ten batch-3 updates. It records the first batch-3 update separately and checks the return to training after native inference. When selecting a faster implementation, compare median and p95 update times, peak allocated and reserved memory, and the minimum driver-reported free memory. Aim for about 5 GiB of free VRAM at the heaviest point.

## Convolution tuning

The machine profile defaults to `convolution.backend: torch`. Run the operator comparison and collect a training trace with these commands.

~~~sh
uv run --locked deblur tune-convolution --machine "$MACHINE" --channels 128 64 32
uv run --locked deblur benchmark --machine "$MACHINE" --experiment baseline --trace
~~~

The tuner writes `measurements.json` and `cudnn_plan.json` under the benchmark output root. It times forward, input gradient and weight gradient independently for each width and batches 3, 4, 6 and 8. It filters cuDNN engines to deterministic FP32, checks against Torch, and pins the selected engine index and knobs per direction and shape. A null direction in the plan uses Torch. Winograd is measured as a complete forward and backward pair. The optional Chrome trace is collected after the G4 measurement windows.

To compare full updates, use a copy of the local machine profile and set its `convolution` section. Start with `channels: [128]` and add `64` in a separate round. Set `backend: cudnn` with the path to the generated `plan_file`, or set `backend: winograd` with `plan_file: null`. `workspace_mib` caps each cuDNN scratch allocation and defaults to 4608. Enable `dmfn_pointwise` independently to compare the NHWC pointwise projections. Enable `fused_norm` to compare the FP32 Triton LayerNorm with its optional spatial mean. Keep a selected cuDNN plan file with the machine setup, since a run uses its content at startup.

Use the same full-update benchmark on each candidate. Check the real VRAM floor during batch 4, batch 3, native inference and the return to train. Warm-up, tuning and traces belong to verification. Training and resume load a pinned plan without retuning.

~~~sh
uv run --locked pytest tests -m 'not gpu' --gate-evidence
PYTHONHASHSEED=100 CUBLAS_WORKSPACE_CONFIG=:4096:8 uv run --locked pytest tests -m gpu -s \
  --machine-config "$MACHINE" --gate-evidence --pilot-run /path/to/PILOT_RUN
~~~

All scheduled pilot evaluations must be valid on the current fingerprint. G5 compares a full-epoch baseline run with the resumed path. Pass `--vif-reference /path/to/vifp_mscale.m` when the checksum-verified reference and MATLAB or Octave are available.

Build the gate index with G0–G6, `metric_reports` and `preflight_reports`. Each entry holds `report_path` relative to the output root and `report_sha256` of the report. Include one G4 report per experiment and G2–G3 coverage for all four. Use reports from the same clean Git revision and execution fingerprint.

~~~sh
uv run --locked deblur doctor --approve --gate-index /path/to/gate_index.json --machine "$MACHINE"
uv run --locked deblur train --experiment baseline --mode formal --machine "$MACHINE"
~~~

Run one formal experiment at a time. For long sessions, use tmux and keep TensorBoard bound to localhost. Follow the loss and GoPro PSNR curves in TensorBoard. Before deciding whether to continue, use `deblur plot --run RUN_DIR` to review the committed history. See [stop and resume](resume.md) for how to save progress and continue from a checkpoint.
