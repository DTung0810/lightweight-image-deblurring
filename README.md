# DeblurNet

DeblurNet restores a sharp RGB image from a single motion-blurred frame. Each restoration stage combines features from the input and a 90° rotation. A shared decoder reconstructs residuals in both orientations. The second stage refines the first stage's output.

## Experiments

| Experiment | Configuration |
| --- | --- |
| `baseline` | Two stages, two orientations and neighborhood attention |
| `rotation0` | Reuse the native orientation in both contributions |
| `one_stage` | Train a single restoration stage |
| `no_dinat` | Replace each decoder attention block with a residual convolution block |

Each experiment trains independently on GoPro. Monitor training loss and GoPro PSNR to decide whether to continue or [stop and resume](docs/resume.md). The checkpoint with the highest mean GoPro test PSNR is used for HIDE evaluation. The [protocol](docs/protocol.md) explains the five metrics and the limits of checkpoint selection on the test split.

## Working with the project

The Python package and command-line entry point are named `deblur`. Start with the [Ubuntu setup](docs/setup.md) and the [dataset layout](docs/data.md). The [operations guide](docs/operations.md) covers GPU checks, training and approval. See [stop and resume](docs/resume.md) for checkpoint recovery.

The [project specification](PROJECT_SPEC.md), [architecture](docs/architecture.md) and [design decisions](docs/assumptions.md) define the model and data pipeline.

## Reading results

The [metadata](main%20output/metadata.json) lists the four configurations and their checkpoint IDs. The [aggregate table](main%20output/history/final_results.csv) lists the selected scores. The [epoch history](main%20output/history/convergence_epoch.csv) and [GoPro history](main%20output/history/convergence_evaluation.csv) can be compared at evaluation points shared by all four experiments. Independent verification requires evaluating the corresponding weights on the specified datasets.

The training CLI writes full run directories under the configured output root. See [results and reporting](docs/results.md) for the differences between those directories and the summary files in `main output/`.
