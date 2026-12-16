# Usage

Run commands in the GPU Docker environment described in the README. The default experiment uses 4,577 PPO updates = 299,958,272 solver interactions. Output paths must be new directories; files are not tracked by Git. All models use a common recurrent actor-critic and optimized FP32 BPTT. The SFL scorer retains the historical trace-based reduction because attempted replacements had inconsistent speed or score changes.

## Methods

```bash
python -m ued.train --method sfl --seed 0 --output artifacts/results/sfl/seed0
python -m ued.train --method learning_bands --seed 0 --bands .15 .70 .15 --limit-target .3 --replay-ranking F_MAX --output artifacts/results/bands/seed0
python -m ued.train --method g12 --seed 0 --output artifacts/results/g12/seed0
python -m ued.train --method two_stage --seed 0 --output artifacts/results/two_stage/seed0
python -m ued.train --method uniform --seed 0 --output artifacts/results/uniform/seed0
```

Learning Bands exposes only the intended scientific controls: three allocation fractions, limit-testing target and replay ranking (F_MAX, DELTA_L, CURRENT_L). Use 0 .85 .15 for no limit testing, .15 .85 0 for no replay. Two Stage and Uniform retain fixed target definitions, screening size and selection. Generator worker count and episode actor batch are execution settings. `--updates` supports shorter smoke experiments; it also changes the PPO annealing schedule, so it is not equivalent to truncating a full run. Use the same seed and held-out path for paired runs.

## Generate evaluation levels

```bash
python -m ued.evaluation.datasets --distribution sfl --count 100000 --seed 94094 --output artifacts/datasets/sfl100k
python -m ued.evaluation.datasets --distribution tgs --count 100000 --seed 20261129 --workers 4 --output artifacts/datasets/tgs100k
```

Both commands generate levels from code, without downloading previous artifacts. TGS count must be divisible by 5 and at least 85. Dataset manifest records seed, distribution and NPZ SHA-256. Pass `--heldout artifacts/datasets/tgs100k` (or sfl100k) when training to save evaluations at the checkpoint milestones. TGS training excludes supplied held-out topology identities; SFL training keeps the original unconditioned proposal distribution, so independently drawn evaluation samples are not a guarantee of absolute topology disjointness. Do not select training hyperparameters on final evaluation results.

## Unified evaluation

```bash
python -m ued.evaluation.evaluate --dataset artifacts/datasets/sfl100k \
  --model SFL=artifacts/results/sfl/seed0/checkpoints/u04577.safetensors \
  --model G12=artifacts/results/g12/seed0/checkpoints/u04577.safetensors \
  --rank-seed 94094 --score-seed 94095 --episodes 10 \
  --output artifacts/results/evaluation/sfl_vs_g12_seed0
```

Repeat `--model LABEL=PATH` for any trained model or milestone. Choose the dataset independently of the method that trained the policy. Default tails: 0.001, 0.01, 0.05, 0.1; repeat `--tail-fraction` to override. Metrics JSON contains mean success, empirical CVaR, independently scored lower-tail estimates, seeds and model hashes. Per-level rank and score arrays are saved locally for subsequent analysis.

## Artifacts and tests

Training writes a manifest, per-refresh curriculum metrics, per-update training metrics, checkpoint policies and final status. G12 writes compressed detailed audits. The latest optimizer state is saved, but complete interrupted-run resumption (including curriculum, RNG and replay/teacher state) is not implemented in this initial clean version. Do not assume latest.msgpack alone is a resume checkpoint.

```bash
JAX_PLATFORMS=cpu python -m unittest discover -s tests -p 'test_*.py' -v
JAX_PLATFORMS=cpu python tests/smoke_backend.py
```

The backend smoke executes the episode scorer and small SFL scorer and traces both PPO actor allocation paths; it is not a full GPU training validation. Use explicit GPU tests before running publication experiments.
