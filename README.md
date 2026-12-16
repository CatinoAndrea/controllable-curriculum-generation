# Controllable Curriculum Generation for Reinforcement Learning through Learnability-Based Environment Design

A research codebase for **adaptive, automatic curricula** in partially observable MiniGrid Maze. The goal is to improve the generalization and lower-tail robustness of RL agents through Unsupervised Environment Design (UED).

We retain the success-based utility from Sampling for Learnability (SFL), `L(p)=p(1-p)`, and investigate two complementary parts of curriculum design: **which levels to train on** and **which levels to construct**. The project is organized by research problem, not by thesis chapters.

| Research area | Method | Purpose |
|---|---|---|
| Reference | SFL | Rank fresh random environments by learnability |
| Curriculum curation | Learning Bands | Allocate limit testing, learning and consolidation |
| Curriculum generation | G12 | Edit levels outside the learning frontier |
| Curriculum generation | Structural generator | Construct levels matching one of 48 fixed targets |
| Integrated generation + curation | Two Stage | Allocate generator requests using current-policy target learnability; rank generated levels |
| Matched baseline | Uniform | Same structural generator, pool and solver budget, non-adaptive target allocation |

## Repository
```text
ued/
  core/                   # Level schema, utility, recurrent PPO, rollout kernels
  curation/               # SFL and one configurable Learning Bands implementation
  generation/
    g12.py                # Batched local editing and independent confirmation
    procedural/           # Fixed five-property, 48-target structural generator
  tgs/                    # Two Stage and Uniform target allocation
  evaluation/             # One dataset generator and one policy evaluator
  train.py                # Unified training entry point
docs/
  research.md             # Questions, design rationale, protocol and limitations
  usage.md                # Reproduction commands and outputs
  results.md              # Evidence status; no imported result artifacts
tests/
artifacts/
  models/
  checkpoints/
  datasets/
  results/
vendor/jaxued/             # Minimal licensed environment dependency
```

All generated datasets, checkpoints, model weights, training logs and result files are **local and Git-ignored**. There are no pretrained weights, generated datasets, historical experiments, thesis files or slides in this repository.

## Start here

Build the pinned GPU environment from the repository root:

```bash
docker build -t controllable-curriculum-generation:local .
docker run --rm -it --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/repo" -w /repo controllable-curriculum-generation:local bash
```

Generate a held-out dataset and run a baseline:

```bash
python -m ued.evaluation.datasets --distribution sfl --count 100000 --seed 94094 --output artifacts/datasets/sfl100k
python -m ued.train --method sfl --seed 0 --heldout artifacts/datasets/sfl100k --output artifacts/results/sfl/seed0
```

Run `python -m ued.train --help` or read [usage](docs/usage.md) for all retained methods and evaluation options. See [research design](docs/research.md) for the exact scientific protocol and [validation status](docs/results.md) before treating output as publication-ready.

## Attribution

The recurrent actor-critic and parts of the PPO/rollout implementation derive from Rutherford et al., *No Regrets: Investigating and Improving Regret Approximations for Curriculum Discovery* (Sampling for Learnability, 2024), Apache-2.0, https://github.com/amacrutherford/sampling-for-learnability. Maze dynamics and the original random level generator use the vendored JaxUED subset (see its LICENSE and README). The repository-level license is Apache-2.0. Optimized research kernels were ported and reorganized, while the orchestration and interfaces were reimplemented.
