# Evaluation and reporting

## Result summaries

The files under [main output](../main%20output/metadata.json) use a shared evaluation window. Join the [epoch history](../main%20output/history/convergence_epoch.csv) to the [GoPro evaluations](../main%20output/history/convergence_evaluation.csv) using `run_id` and `epoch`. The [final table](../main%20output/history/final_results.csv) contains a GoPro row and a HIDE row for each experiment. Match each row to the corresponding `evaluation_id` in the metadata.

Only GoPro contributes a trajectory. HIDE uses the selected checkpoint once. The included weights are reference files. Checksums verify file integrity. Establishing a link between a score and a particular model requires independent evaluation. The `main output/` directory lacks the state and journals required for strict resume.

## Full runs

Full runs live under the machine's configured output root. The CLI writes `reports/final_metrics.csv` and `reports/experiment_report.md`. Immutable evaluation directories contain per-image scores and metadata. Regenerate plots from committed history with `deblur plot --run RUN_DIR`. TensorBoard may include provisional steps.

For `deblur compare --selection selection.json`, supply a JSON object with a `runs` array. Each entry identifies the formal `experiment`, `run` path, `run_id`, GoPro `checkpoint_id` and `evaluation_id`. Include `hide_evaluation_id` for each run with a committed HIDE result. For an early-stopped run, this field can identify a valid manual HIDE evaluation of the same GoPro-best checkpoint. Relative run paths resolve from the selection file's directory.

The comparison records planned and completed epochs, the last scheduled GoPro evaluation, the selected checkpoint and each evaluation's purpose. Each ablation is compared with the baseline for the same dataset. The optional [reference table](../references/reference_results.csv) can contain just the column headers. With no matching reference, `delta_vs_reference.csv` leaves reference values and differences empty. The baseline differences are still calculated for valid pairs.

Use `deblur evaluate --run RUN_DIR --checkpoint best_gopro --dataset hide --machine MACHINE_FILE` for a manual HIDE evaluation of a formal run. Use `deblur export` for inference weights.
