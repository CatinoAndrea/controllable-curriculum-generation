# Usage

Run commands in the GPU Docker environment described in the README. The default experiment uses 4,577 PPO updates = 299,958,272 solver interactions. Output paths must be new directories; files are not tracked by Git. All models use a common recurrent actor-critic and optimized FP32 BPTT. The SFL scorer uses trace-based reduction.

## Methods

```bash
python -m ccg.train --method sfl --seed 0 --output artifacts/runs/sfl/seed0
python -m ccg.train --method learning_bands --seed 0 --bands .15 .70 .15 --limit-target .3 --replay-ranking F_MAX --output artifacts/runs/bands/seed0
python -m ccg.train --method g12 --seed 0 --output artifacts/runs/g12/seed0
python -m ccg.train --method two_stage --seed 0 --output artifacts/runs/two_stage/seed0
python -m ccg.train --method two_stage_consolidation --replay-ranking F_MAX --seed 0 --output artifacts/runs/consolidation_f_max/seed0
python -m ccg.train --method two_stage_consolidation --replay-ranking CURRENT_L --seed 0 --output artifacts/runs/consolidation_current_l/seed0
python -m ccg.train --method uniform --seed 0 --output artifacts/runs/uniform/seed0
```

Learning Bands exposes only the intended scientific controls: three allocation fractions, limit-testing target and replay ranking (F_MAX, DELTA_L, CURRENT_L). Use 0 .85 .15 for no limit testing, .15 .85 0 for no replay. Two Stage and Uniform retain fixed target definitions, screening size and selection. Generator worker count and episode actor batch are execution settings. `--updates` supports shorter smoke experiments; it also changes the PPO annealing schedule, so it is not equivalent to truncating a full run. Use the same seed and held-out path for paired runs.

## Generate evaluation levels

```bash
python -m ccg.evaluation.datasets --distribution sfl --count 100000 --seed 94094 --output artifacts/datasets/sfl100k
python -m ccg.evaluation.datasets --distribution tgs --count 100000 --seed 20261129 --workers 4 --output artifacts/datasets/tgs100k
```

Both commands generate levels locally from the bundled implementation. TGS count must be divisible by 5 and at least 85. Dataset manifest records seed, distribution and NPZ SHA-256. Pass `--heldout artifacts/datasets/tgs100k` (or sfl100k) when training to save evaluations at the checkpoint milestones. TGS training excludes supplied held-out topology identities; SFL training keeps the original unconditioned proposal distribution, so independently drawn evaluation samples are not a guarantee of absolute topology disjointness. Do not select training hyperparameters on final evaluation results.

## Unified evaluation

```bash
python -m ccg.evaluation.evaluate --dataset artifacts/datasets/sfl100k \
  --model SFL=artifacts/runs/sfl/seed0/checkpoints/u04577.safetensors \
  --model G12=artifacts/runs/g12/seed0/checkpoints/u04577.safetensors \
  --rank-seed 94094 --score-seed 94095 --episodes 10 \
  --output artifacts/results/evaluation/sfl_vs_g12_seed0
```

Repeat `--model LABEL=PATH` for any trained model or milestone. Choose the dataset independently of the method that trained the policy. Default tails: 0.001, 0.01, 0.05, 0.1; repeat `--tail-fraction` to override. Metrics JSON contains mean success, empirical CVaR, independently scored lower-tail estimates, seeds and model hashes. Per-level rank and score arrays are saved locally for subsequent analysis.

## Experiments, resume and checkpoints

Use one YAML file for the methods and seeds in a comparison:

```bash
python -m ccg.experiment --config configs/examples/g12_comparison.yaml --dry-run
python -m ccg.experiment --config configs/examples/g12_comparison.yaml
```

The manager runs methods sequentially in paired-seed order. It reads the saved experiment definition, skips completed runs, and resumes incomplete runs. Choose a new output directory for a changed experimental configuration. Paths in YAML are resolved relative to the working directory. Examples for Learning Bands and TGS are in configs/examples/.

Training accepts `--total-steps` or `--updates` (not both). The requested transition budget is rounded down to whole PPO updates of 65,536 transitions. `--checkpoint-interval` defaults to 50,000,000 and is rounded up to the first update reaching each intermediate milestone. The final model is always saved at the actual final update; the manifest records both requested and actual budgets.

```bash
python -m ccg.train --resume artifacts/runs/g12/seed0
```

The resume archive (`checkpoints/resume.zip`) contains the full solver/optimizer state, update and cycle, JAX keys, replay memory and NumPy RNG, teacher and generator state, topology registry, interaction tracker and committed log offsets. It is written atomically after each completed refresh. The previous valid snapshot is retained. Because the next refresh constructs a new curriculum, no in-progress rollout or curriculum needs to be persisted at this boundary. In case of an abrupt interruption, the unfinished refresh is replayed; uncommitted logs, checkpoints and G12 audits are rolled back to the last durable boundary. If the newest archive is damaged, the previous one is tried. The first valid snapshot is created at initialization; failures before that point require a fresh output directory. Resume refuses changed scientific configuration, dataset, source hashes or dependency/determinism contracts. Exact numerical continuation is tested on identical hardware/runtime, not promised across different hardware.

Use `--stop-after-refreshes N` to stop intentionally at a durable boundary without changing the configured training horizon. Only milestone policies (initial, intermediate and final) and the two rolling complete snapshots are retained. The final policy is additionally available as `final.safetensors`.

## Interaction budgets and analysis

The manifest records scientific configuration, dependency versions, hardware, source hashes and Git commit (when available). Per-refresh curriculum, per-update PPO and progress logs record separate PPO, SFL pool, replay, structural screening, mutation screening, confirmation and held-out evaluation costs. Requested transitions are nominal fixed-horizon budgets; executed transitions include padding. These are not counts of only pre-terminal active steps. Confirmation and held-out evaluation are diagnostics: they are excluded from required training interactions but included in total interactions. Elapsed time includes overhead and diagnostics; component timings exclude some storage overhead.

With `--heldout`, each policy milestone receives the same independent two-pass evaluation protocol as the standalone evaluator, including CVaR and independently scored lower tails. This adds evaluation cost, logged separately.

```bash
python -m ccg.analyze --experiment artifacts/runs/g12_comparison
python -m ccg.analyze --experiment artifacts/runs/tgs_comparison --baseline uniform --output artifacts/results/tgs_analysis
```

Analysis includes completed runs only and reports missing seeds. It exports CSV and JSON with per-seed milestones, mean and standard deviation, 95% Student-t intervals across seeds, matched seed differences, curriculum and target metrics, normalized trapezoidal AUC over common observed support, and first observed crossings of performance thresholds. The learning curves compare PPO steps, total training interactions (requested and executed), and elapsed time. The analyzer creates static PNG/PDF plots (use `--no-plots` to omit them). No dashboard, server or tracking service is required. Without held-out evaluations, the analyzer reports budgets and curriculum metrics rather than inventing performance measurements.

## Tests

```bash
JAX_PLATFORMS=cpu python -m unittest discover -s tests -p 'test_*.py' -v
JAX_PLATFORMS=cpu python tests/smoke_backend.py
python tests/smoke_generator.py
```

Use GPU smoke tests for real training validation. Tests and generated outputs remain separate from publication experiments.


## Frozen paper campaign

```bash
python -m ccg.campaign --config configs/paper/protocol.yaml --output artifacts/runs/paper --plan-only
python -m ccg.campaign --config configs/paper/protocol.yaml --output artifacts/runs/paper
```

The paper protocol has nine configurations and five seeds (45 independent trainings), sharing the five SFL reference runs across Learning Bands and G12 comparisons. A clean Git commit is required. The campaign validates three freshly generated datasets, trains each run with its comparison's primary 100k-level dataset, and evaluates all seven saved policy milestones on the other 100k-level dataset and on the canonical eight 13x13 JaxUED prefab maps (1,000 episodes per map in each pass). The prefab benchmark is not the larger variable-size DCD/Minimax suite. The fixed eight-map benchmark is summarized by macro and per-map success; do not interpret its lower tail as population CVaR.

All external evaluation costs are kept distinct from required training interactions. The primary training wall time includes its own diagnostic evaluation and confirmation passes. Restart the same command to continue from durable snapshots and skip validated completed evaluations. The paper analysis exports all checkpoint results on all three distributions, paired group summaries, target allocation, curriculum metrics and prefab-level success. For interim analysis, run `python -m ccg.paper_analysis --campaign artifacts/runs/paper`.

The runtime queue and live monitoring dashboard are not research dependencies. The campaign is reproducible with the CLI and frozen YAML alone.
