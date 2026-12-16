# Results and evidence status

This is a new clean implementation, not a bundle of previous thesis outputs. No historical checkpoint, generated dataset, evaluation table, figures, thesis or presentation is included.

| Research question | Evidence status |
|---|---|
| Learning Bands vs SFL | Reimplementation requires a controlled parity/replication run before reporting quantitative results from this code. |
| G12 vs SFL, scratch to 300M | Five paired seeds are running in the separately frozen G12 experiment. Results are not yet available. |
| Structural generator | The tested 48-target catalog and optimized construction primitives are retained; regeneration and independent target validation are required. |
| Two Stage vs Uniform | Retained allocation rules and matched budget; quantitative results must be tied to the exact experimental code and evaluation protocol. |

For the eventual paper, record exact run manifests, PPO and total interaction budgets, paired success curves, mean and lower-tail performance, uncertainty across seeds, G12 confirmation-based improvements, and target allocation/coverage. Keep experimental evidence and source provenance outside Git as needed; report any numerical or protocol differences transparently. Do not claim robustness improvement in advance of the results.

## Validation boundary

- No claim of bitwise reproduction of earlier runs: shared PPO now samples levels at update start, RNG namespaces are unified, and evaluation uses the independent first-terminal protocol. The older TGS fixed FEEDBACK pass was not used for Two Stage or Uniform selection; it is omitted here as separate telemetry. Historical FEEDBACK cost and evaluation protocols must not be silently mixed with this one.
- Fixed generator target catalog and tested geometric primitives were ported, not recalibrated from scratch.
- Independent ranking/scoring reduces selection bias in lower-tail evaluation; empirical CVaR of noisy per-level rates is a separate quantity.
- Full scratch G12 on the old frozen snapshot continues independently; this code must undergo GPU parity and performance validation before replacing it.

## Initial technical verification

CPU-only tests in the pinned JAX environment (Numba 0.61.2 / LLVMlite 0.44.0) passed:

- Four unit test groups covering the utility, replay ranking and allocations, fixed target policy, and a synthetic full G12 search with independent confirmation.
- Execution of a small encoder-based evaluator and a small SFL scorer; successful JAX shape tracing of both PPO allocation paths.
- Fresh generation of one solvable level for every one of the 48 targets, checking the actual geometric metric and topology uniqueness.
- A balanced 85-level TGS dataset (17 levels per property, all 48 targets), verified save/load and checksum.
- A fresh ten-level SFL dataset and the unified two-pass evaluator with CVaR calculation on a temporary randomly initialized policy.

The temporary generated test data and weights were not added to the repository. Full GPU training, large-pool throughput benchmarks and numerical/algorithmic parity against the frozen experimental implementations remain unverified.
