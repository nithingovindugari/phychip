# Experiment records

Run `python3 experiments/verify.py` from the repository root. No GPU, simulator or model download is needed. `sha256.json` pins the exported CSV and JSON files; verification checks their contents and recounts key results. It does not re-run training.

| Directory | Contents |
|---|---|
| `training/` | An index and per-step metrics for 101 logged attempts (including smokes, exploratory runs and failures). `configs/` contains the available numerical knobs for 39 RL runs. Missing fields mean unrecorded, not zero. |
| `causal_training/` | Later contract-intervention training trajectories, separate from the 101-attempt ledger. |
| `replay/` | 6,761 distinct scored jobs plus their cohort memberships and cell summaries. Do not sum overlapping cohorts as if they were independent designs. |
| `comparisons/` | Checkpoint outcomes by suite, shared-start seeds, objective variants, coverage, timing, and family comparisons. In the objective plot inputs, GSPO seed 0 has a recorded evaluation but a truncated training log. |
| `controls/` | The 116 available evaluation cells (not 116 completed training runs), buck first-answer verdicts, no-training template control, precharge diagnostics and verifier replay decomposition. |
| `policy_changes/` | First-answer gains and losses, answer lengths, device signatures and adapter norms. |
| `sizing_and_transfer/` | Paired sizing verdicts, family summaries, free-form physics outcomes and repair versus blind retries. |
| `audit/` | Known-case counts, 68 fresh probes grouped by verdict, and the replay of the 37 identified shortcuts. Calibration is for model judges, not human designers. |

Scores are comparable only within the same suite, verifier and sampling protocol. A sample is not a training seed. The 116-cell matrix covers available checkpoints; the third paired sizing training seed and the second matched buck-RL seed were not completed.

This export contains metrics and verdicts, not the private scorer patches, held-out prompt text or reference netlists, raw model conversations, answer keys, or weights. Hashes identify source records but cannot reconstruct them. Private inputs are not needed to inspect the results here; they are needed to replay every simulation or train identical checkpoints.
