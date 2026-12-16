# Results and evidence status

This is a new clean implementation, not a bundle of previous thesis outputs. No historical checkpoint, generated dataset, evaluation table, figures, thesis or presentation is included.

| Research question | Evidence status |
|---|---|
| Learning Bands vs SFL | New multi-seed experiments are needed for quantitative results attributable to this implementation. |
| G12 vs SFL, scratch to 300M | Five paired seeds are running in the separately frozen G12 experiment. Results are not yet available. |
| Structural generator | The tested 48-target catalog and optimized construction primitives are retained; All 48 target constraints were checked in technical smoke tests; large-scale throughput remains to be benchmarked. |
| Two Stage vs Uniform | Retained allocation rules and matched budget; quantitative results must be tied to the exact experimental code and evaluation protocol. |

For the eventual paper, record exact run manifests, PPO and total interaction budgets, paired success curves, mean and lower-tail performance, uncertainty across seeds, G12 confirmation-based improvements, and target allocation/coverage. Keep experimental evidence and source provenance outside Git as needed; report any numerical or protocol differences transparently. Do not claim robustness improvement in advance of the results.

## Validation boundary

- No claim of bitwise reproduction of earlier runs: shared PPO now samples levels at update start, RNG namespaces are unified, and evaluation uses the independent first-terminal protocol. The older TGS fixed FEEDBACK pass was not used for Two Stage or Uniform selection; it is omitted here as separate telemetry. Historical FEEDBACK cost and evaluation protocols must not be silently mixed with this one.
- Fixed generator target catalog and tested geometric primitives were ported, not recalibrated from scratch.
- Independent ranking/scoring reduces selection bias in lower-tail evaluation; empirical CVaR of noisy per-level rates is a separate quantity.
- Full scratch G12 on the old frozen snapshot continues independently; the clean repository is the updated implementation, not a compatibility layer for the old results.

## Initial technical verification

CPU-only tests in the pinned JAX environment (Numba 0.61.2 / LLVMlite 0.44.0) passed:

- Four unit test groups covering the utility, replay ranking and allocations, fixed target policy, and a synthetic full G12 search with independent confirmation.
- Execution of a small encoder-based evaluator and a small SFL scorer; successful JAX shape tracing of both PPO allocation paths.
- Fresh generation of one solvable level for every one of the 48 targets, checking the actual geometric metric and topology uniqueness.
- A balanced 85-level TGS dataset (17 levels per property, all 48 targets), verified save/load and checksum.
- A fresh ten-level SFL dataset and the unified two-pass evaluator with CVaR calculation on a temporary randomly initialized policy.

The temporary generated test data and weights were not added to the repository. Full multi-seed training in the clean repository remains unverified. Historical implementations are performance references, not required parity targets.


## GPU checks before the infrastructure refactor

On RTX 3080 Ti, all five trainer CLI smoke runs completed a real full refresh and one PPO update. Both TGS methods generated a full 2,000-level pool. A five-update TGS PPO benchmark measured 1.690 s for the shared custom-BPTT backend versus 2.239 s for the earlier optimized TGS kernel; a 240-level screening microbenchmark measured 0.0821 s for encoder lookup versus 0.0647 s for the earlier kernel. These are component timings, not matched training trajectories or multi-seed scientific results.

The new infrastructure includes atomic resume snapshots, milestone policies, local experiment orchestration, phase budgets, manifests and offline statistical analysis. Its independent unit tests cover snapshot fallback and log rollback, milestone boundaries, budgets, experiment ordering and paired analysis.

## CCG experiment infrastructure checks

On the desktop RTX 3080 Ti, nine unit-test groups passed. A deliberately corrupted newest resume archive was recovered from the previous archive, and uncommitted logs/checkpoints were rolled back. In an 11-update Two Stage run (real 2,000-level pools, two refreshes, tiny independent held-out dataset), stopping after update 10 and resuming produced byte-identical policy milestone files, identical success and lower-tail scores, and identical requested/executed interaction counters compared with uninterrupted training. Timing is not expected to match. A real one-seed Uniform/Two Stage experiment completed, the repeated experiment command skipped both completed runs, and the analyzer generated its tables and plots. These are technical tests, not evidence of performance gains or full-training stability. Exact interrupted/resumed full-length runs for every method have not yet been tested.

The package is now named `ccg`. Generated validation artifacts remain outside the repository. The tests used the existing pinned JAX container plus Numba dependencies; the fresh Dockerfile build is not independently verified.


## Extended technical validation before paper campaign

All five trainers passed interrupted-versus-continuous GPU checks (101 updates for SFL, Learning Bands, G12; 21 updates for Uniform and Two Stage), including identical policy hashes, curriculum statistics, held-out results and interaction counts. G12 initially had zero eligible edits in that short scratch run; a separate controlled test fixture forced two eligible levels per refresh and exercised real GPU edit screening, independent confirmation, PPO and resume. Both two-update arms had byte-identical policy and G12 audit files. The fixture is a technical test, not a scientific result. A fresh Docker build passed CPU tests and actual GPU training/evaluation; 10,000-level SFL and TGS generation passed. Custom BPTT gradients matched automatic differentiation within tolerance (maximum absolute error 2.86e-6 in the tested case).

Before long training, finite ribbon support required a correction: uniqueness now applies to each training candidate pool, rather than across all refreshes. The scientific campaign verifies full-sized datasets and stresses the restrictive 88-step ribbon target against the held-out exclusion set before training.
