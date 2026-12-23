# Definitive CCG campaign

The campaign comprises 110 training runs: 11 configurations with ten seeds each, evaluated on SFL100k and TGS100k at seven policy checkpoints. The nominal PPO budget was 300 million transitions per run. Screening and replay costs are counted separately from PPO, and held-out evaluation costs are reported separately from training.

| Comparison | Final SFL100k Worst 1% difference | Paired 95% CI (pp) |
|---|---:|---:|
| Bands Current-L vs SFL | +5.59 pp | [2.19, 8.99] |
| G12 vs SFL | +6.49 pp | [4.42, 8.56] |
| Two Stage vs Uniform | +12.81 pp | [9.73, 15.89] |
| Two Stage + F-max vs Two Stage | +17.14 pp | [13.68, 20.59] |
| Two Stage + Current-L vs Two Stage | +18.21 pp | [16.31, 20.11] |
| Current-L vs F-max consolidation | +1.07 pp | [-2.25, 4.40] |

Intervals are nominal. G12, Two Stage, and both consolidation contrasts against Two Stage retain evidence on SFL100k after the paper's exploratory Holm adjustment. The Bands contrast does not pass the adjustment. Both consolidation rankings improve Worst 1% on TGS100k relative to Two Stage. The direct ranking comparison remains uncertain on both datasets. Consolidation costs about 3.3 times as many training interactions as base Two Stage.

The campaign includes 54 runs with forced deterministic XLA settings and 56 with standard settings. Both used XLA. The manuscript reports paired sensitivity analyses by numerical mode and documents the timing audit.

Campaign code revisions are `16037aa` (base protocol), `c3c33ab` (consolidation extension), and `396f186` (Current-L extension). The manuscript and aggregate evaluation data are distributed separately.

## Initial technical verification

CPU-only tests in the pinned JAX environment (Numba 0.61.2 / LLVMlite 0.44.0) passed:

- Four unit test groups covering the utility, replay ranking and allocations, fixed target policy, and a synthetic full G12 search with independent confirmation.
- Execution of a small encoder-based evaluator and a small SFL scorer; successful JAX shape tracing of both PPO allocation paths.
- Fresh generation of one solvable level for every one of the 48 targets, checking the actual geometric metric and topology uniqueness.
- A balanced 85-level TGS dataset (17 levels per property, all 48 targets), verified save/load and checksum.
- A fresh ten-level SFL dataset and the unified two-pass evaluator with CVaR calculation on a temporary randomly initialized policy.

The temporary generated test data and weights were not added to the repository. These checks preceded the definitive campaign. Historical implementations are performance references, not required parity targets.


## GPU checks before the infrastructure refactor

On RTX 3080 Ti, all five trainer CLI smoke runs completed a real full refresh and one PPO update. Both TGS methods generated a full 2,000-level pool. A five-update TGS PPO benchmark measured 1.690 s for the shared custom-BPTT backend versus 2.239 s for the earlier optimized TGS kernel; a 240-level screening microbenchmark measured 0.0821 s for encoder lookup versus 0.0647 s for the earlier kernel. These are component timings, not matched training trajectories or multi-seed scientific results.

The new infrastructure includes atomic resume snapshots, milestone policies, local experiment orchestration, phase budgets, manifests and offline statistical analysis. Its independent unit tests cover snapshot fallback and log rollback, milestone boundaries, budgets, experiment ordering and paired analysis.

## CCG experiment infrastructure checks

On the desktop RTX 3080 Ti, nine unit-test groups passed. A deliberately corrupted newest resume archive was recovered from the previous archive, and uncommitted logs/checkpoints were rolled back. In an 11-update Two Stage run (real 2,000-level pools, two refreshes, tiny independent held-out dataset), stopping after update 10 and resuming produced byte-identical policy milestone files, identical success and lower-tail scores, and identical requested/executed interaction counters compared with uninterrupted training. Timing is not expected to match. A real one-seed Uniform/Two Stage experiment completed, the repeated experiment command skipped both completed runs, and the analyzer generated its tables and plots. These are technical tests, not evidence of performance gains or full-training stability. Exact interrupted/resumed full-length runs for every method have not yet been tested.

The package is now named `ccg`. Generated validation artifacts remain outside the repository. The tests used the existing pinned JAX container plus Numba dependencies; the fresh Dockerfile build is not independently verified.


## Extended technical validation before paper campaign

All five trainers passed interrupted-versus-continuous GPU checks (101 updates for SFL, Learning Bands, G12; 21 updates for Uniform and Two Stage), including identical policy hashes, curriculum statistics, held-out results and interaction counts. G12 initially had zero eligible edits in that short scratch run; a separate controlled test fixture forced two eligible levels per refresh and exercised real GPU edit screening, independent confirmation, PPO and resume. Both two-update arms had byte-identical policy and G12 audit files. The fixture is a technical test, not a scientific result. A fresh Docker build passed CPU tests and actual GPU training/evaluation; 10,000-level SFL and TGS generation passed. Custom BPTT gradients matched automatic differentiation within tolerance (maximum absolute error 2.86e-6 in the tested case).

Before long training, finite ribbon support required a correction: uniqueness now applies to each training candidate pool, rather than across all refreshes. The scientific campaign verifies full-sized datasets and stresses the restrictive 88-step ribbon target against the held-out exclusion set before training.
