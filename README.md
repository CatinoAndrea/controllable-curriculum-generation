# Controllable Curriculum Generation for Reinforcement Learning through Learnability-Based Environment Design

CCG is a research toolkit for generating and selecting training curricula in partially observable 13 × 13 mazes. It uses recurrent PPO and the learnability score `L(p) = p(1 − p)`, where `p` is the agent's estimated probability of solving a level.

| Method | Role |
|---|---|
| SFL | Select learnable levels from a random candidate pool. |
| Learning Bands | Allocate levels to limit testing, learning and replay. |
| G12 | Edit candidate levels to move them toward the agent's learning frontier. |
| Uniform | Allocate requests using a property-balanced prior over 48 structural targets. |
| Two Stage | Allocate requests using the current policy's estimated learnability across structural targets. |
| Two Stage + consolidation | Combine structural generation with replay of regressed levels. Replay ranks by the success drop (F-max) or current learnability (Current-L). |

## Setup

Use Docker with NVIDIA GPU support. From the repository root:

```bash
docker build -t ccg .
docker run --rm -it --gpus all --user "$(id -u):$(id -g)"   -e HOME=/tmp -v "$PWD:/repo" -w /repo ccg bash
```

Run the commands below inside this container. Datasets, policies and results are written to `artifacts/` and ignored by Git.

## Quick test

Generate a small evaluation set, then run one PPO update each for Uniform and Two Stage. Copy the example YAML and edit its methods, seeds and budget to try another configuration.

```bash
python -m ccg.evaluation.datasets --distribution tgs --count 85 --seed 20261129 --output artifacts/datasets/tgs85
python -m ccg.experiment --config configs/examples/quickstart.yaml
python -m ccg.analyze --experiment artifacts/runs/quickstart
```

## Reproduce the study

Read the [study manuscript](docs/paper.pdf) for the experimental results and their interpretation. For edits, see the [LaTeX sources](docs/paper/README.md).

The study configuration defines 11 methods and ablations, ten seeds each, a nominal budget of 300M PPO transitions per run, and seven checkpoints evaluated on both SFL100k and TGS100k.

```bash
python -m ccg.campaign --config configs/study/protocol.yaml --output artifacts/runs/study --plan-only
python -m ccg.campaign --config configs/study/protocol.yaml --output artifacts/runs/study
python -m ccg.analyze --experiment artifacts/runs/study/runs --output artifacts/results/study
```

The campaign generates and validates both datasets. Start from a clean Git checkout and repeat the same command to resume. Use a new output path if you change the configuration. The run plan records which seeds use frozen or standard GPU math. Hardware and library differences can affect numerical reproducibility.

See [methods and evaluation design](docs/research.md) and [CLI usage](docs/usage.md) for single runs, budgets, checkpointing and tests.

## Attribution

The recurrent actor–critic and parts of the PPO and rollout implementation adapt *No Regrets: Investigating and Improving Regret Approximations for Curriculum Discovery* (Rutherford et al., 2024), [Sampling for Learnability](https://github.com/amacrutherford/sampling-for-learnability), under the Apache License 2.0. CCG bundles third-party [JaxUED maze components](vendor/jaxued/README.md) locally. See [LICENSE](LICENSE).
