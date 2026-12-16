# PhyChip

Post-training language models to generate SPICE circuits across **23 analog circuit families**. ngspice computes the response; the test bench selects the stimulus, observation window and pass thresholds. All electrical results are simulations, not hardware measurements.

## Run the checks

```sh
python3 experiments/verify.py
python3 -m unittest discover -s tests -p 'test_score_cli.py'
```

## Current results

| Comparison | Result |
|---|---|
| First answer, Familiar-200 (v15, step 75) | Distilled SFT **141/200**; three RL runs from that checkpoint **179, 175, 172**. Allow eight sampled answers and the counts are **184** before versus **186, 177, 181** after. |
| Sizing, Tight-200 (v16.1) | Literal values **80/200** vs executable equations **140/200**, averaged across two paired training seeds. |
| Buck setpoint sweep (v16.1) | Demonstration-trained RL **19/27**; substituting setpoints into its controller template **20/27**; best demonstrated template **27/27**. |
| Verifier audit | The old grader gave zero to all **49** known cases. **37/68** fresh probes received full reward without the intended behavior; all 37 scored zero after the fix. Not 117 distinct exploits. |
| Fixed-answer replay | **273/6,761** unique jobs changed verdict: 112 gains, 161 losses. |

The early AnalogCoder and 50-task development scores are not the basis for these claims. We did not establish generalization to unseen circuit families.

## Repository map

- [`experiments/`](experiments/): per-run training metrics, per-task verdicts, configs, controlled comparisons, limitations and verification instructions.
- [`rl/`](rl/): training, generation and scoring utilities. `rl/score.py` is the historical scoring entry point, not the operating-condition verifier used in the latest replay.
- [`athma-train/`](athma-train/) and [`eval_sets/`](eval_sets/): early environment and evaluation code. Benchmark names, scorer revisions and denominators matter when comparing scores.

## License

Code is **Apache-2.0**. Model weights are released **CC-BY-NC-SA-4.0** (research/educational). Training-data sources are license-tagged in `NOTICE`.

## Author

Nithin Reddy Govindugari — nithingovindugari@gmail.com

Evaluated with the [AnalogCoder](https://arxiv.org/abs/2405.14918) benchmark (eval-only) on [SmolLM3-3B-Base](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base).
