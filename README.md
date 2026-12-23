# Controllable Curriculum Generation for Reinforcement Learning through Learnability-Based Environment Design

A research codebase for **adaptive, automatic curricula** in partially observable MiniGrid Maze. The goal is to improve the generalization and lower-tail robustness of RL agents through Unsupervised Environment Design (UED).

We retain the success-based utility from Sampling for Learnability (SFL), `L(p)=p(1-p)`, and investigate two complementary parts of curriculum design: **which levels to train on** and **which levels to construct**.

| Research area | Method | Purpose |
|---|---|---|
| Reference | SFL | Rank fresh random environments by learnability |
| Curriculum curation | Learning Bands | Allocate limit testing, learning and consolidation |
| Curriculum generation | G12 | Edit levels outside the learning frontier |
| Curriculum generation | Structural generator | Construct levels matching one of 48 fixed targets |
| Integrated generation + curation | Two Stage | Allocate generator requests using current-policy target learnability; rank generated levels |
| Consolidation | Two Stage + F-max / Current-L | Revisit regressed levels using either replay ranking |
| Matched baseline | Uniform | Same structural generator, pool and solver budget, non-adaptive target allocation |

## Repository
```text
ccg/
  core/                   # Level schema, utility, recurrent PPO, rollout kernels
  curation/               # SFL and one configurable Learning Bands implementation
  generation/
    g12.py                # Batched local editing and independent confirmation
    procedural/           # Fixed five-property, 48-target structural generator
  tgs/                    # Two Stage, Uniform and forgetting-aware consolidation
  evaluation/             # One dataset generator and one policy evaluator
  utils/                  # Atomic checkpoints, resume, budgets and manifests
  train.py                # Unified training entry point
  experiment.py           # Sequential multi-method/seed runner
  analyze.py              # Statistical analysis and static plots
configs/examples/         # Ready-to-edit experiment YAML files
docs/
  research.md             # Questions, design rationale, protocol and limitations
  usage.md                # Reproduction commands and outputs
tests/
artifacts/
  models/
  checkpoints/
  datasets/
  runs/
  results/
vendor/jaxued/             # Minimal licensed environment dependency
```

All generated datasets, checkpoints, model weights, training logs and result files are **local and Git-ignored**. The repository generates its evaluation datasets locally and trains every policy from scratch.

## Start here

Build the pinned GPU environment from the repository root:

```bash
docker build -t controllable-curriculum-generation:local .
docker run --rm -it --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/repo" -w /repo controllable-curriculum-generation:local bash
```

Generate a held-out dataset and run a baseline:

```bash
python -m ccg.evaluation.datasets --distribution sfl --count 100000 --seed 94094 --output artifacts/datasets/sfl100k
python -m ccg.train --method sfl --seed 0 --heldout artifacts/datasets/sfl100k --output artifacts/runs/sfl/seed0
```

The Python package is named **CCG** (Controllable Curriculum Generation), not UED. For a multi-seed comparison, use:

```bash
python -m ccg.experiment --config configs/examples/g12_comparison.yaml
python -m ccg.analyze --experiment artifacts/runs/g12_comparison
```

Resume a single interrupted training with `python -m ccg.train --resume PATH`, or rerun the same experiment YAML to resume an interrupted queue.

Run `python -m ccg.train --help` or read [usage](docs/usage.md) for all retained methods and evaluation options. See [research design](docs/research.md) for the exact scientific protocol.

## Reproduce the study

Run the bundled configuration to generate both datasets and train and evaluate all 11 configurations on ten seeds:

```bash
python -m ccg.campaign --config configs/paper/protocol.yaml --output artifacts/runs/paper --plan-only
python -m ccg.campaign --config configs/paper/protocol.yaml --output artifacts/runs/paper
python -m ccg.analyze --experiment artifacts/runs/paper/runs
```

Run these commands inside the container above. The first command prints the run plan. Use the same configuration and output directory to resume a campaign. GPU and JAX settings can affect execution time and numerical results.

## Attribution

The recurrent actor-critic and parts of the PPO/rollout implementation derive from Rutherford et al., *No Regrets: Investigating and Improving Regret Approximations for Curriculum Discovery* (Sampling for Learnability, 2024), Apache-2.0, https://github.com/amacrutherford/sampling-for-learnability. Maze dynamics and the original random level generator use the vendored JaxUED subset (see its LICENSE and README). The repository-level license is Apache-2.0. Optimized research kernels were ported and reorganized, while the orchestration and interfaces were reimplemented.
