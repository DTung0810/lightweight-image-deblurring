# Stop and resume on the server

Request an orderly stop and wait for the committed checkpoint.

~~~sh
uv run --locked deblur stop --run RUN_DIR --wait --timeout 120
uv run --locked deblur status --run RUN_DIR
uv run --locked deblur resume --run RUN_DIR --machine configs/machines/ubuntu_server.local.yaml
~~~

Ctrl+C and SIGTERM also request a stop. The trainer finishes the current update before saving. During evaluation it persists the incomplete result and restarts that evaluation on resume. Periodic saves default to 300 seconds. Evaluation boundaries and deliberate stops also commit checkpoints. A crash can require replay from the last verified checkpoint.

Resume opens a new attempt in the original run on the same fingerprint. It restores model weights, Adam, scheduler, RNG, sample permutation and cursor, phase and the committed history frontier. It uses `latest` and recovers a verified retained ancestor if the latest payload is corrupt. `best_gopro` is the evaluation and export selector.

## Version compatibility

Evaluation accepts the current `deblur_v5` settings and the archived v4 baseline. The configuration reader maps known versioned names and decision labels before comparing recipes. It checks the stored scientific identity against the unmodified recipe. A weight-only state dictionary preserves parameter paths under `stages` independently of the Python package name.

Strict resume requires the original code revision, recipe and execution fingerprint. Changing the package layout changes that fingerprint. Use the original checkout for an existing run and collect fresh approval evidence for a new checkout. The fingerprint includes the CUDA attention backend, stage execution policy, convolution backend and active plan contents, and DiNAT pointwise and normalization settings. Retain the selected plan file and machine settings for new attempts.

TensorBoard tails the live logs. Use `deblur plot --run RUN_DIR` to render figures and CSVs from committed history when needed.
