# Research design

## Objective and framework

Robustness means high performance even on difficult levels; generalization means performance on unseen levels, including distributions that differ from training when explicitly tested. Mean success is necessary but can conceal a weak lower tail.

An adaptive UED system has three design axes: **utility assessment** (what makes an environment useful to the current agent), **curriculum curation** (how useful environments are selected or combined), and **curriculum generation** (how the supply of useful environments is constructed). These are conceptual axes, not a claim that every UED algorithm decomposes uniquely.

The reference utility is SFL learnability, \(L(p)=p(1-p)\), with estimated success probability \(p\) for the current solver. It peaks at 0.5. This is a useful proxy for training opportunity, not a direct measurement of learning progress, robustness or causal learning gain. In particular, it does not identify which structural features caused the outcome.

## RQ1 — Curriculum curation: Learning Bands

Does a curriculum combining learning, limit testing and consolidation improve lower-tail performance relative to SFL?

- SFL: fresh raw random pool of 25,000, first ten completed episodes in a fixed 2,000-step rollout, 1,000 selected. No solvability filter on training proposals.
- Learning: rank fresh levels by learnability; limit testing: closest success rate to the configured target (default 0.3); consolidation: replay of levels with measured forgetting greater than 0.05.
- Default allocation 15/70/15, changeable through three fractions summing to one. Fresh bands are independently selected and can overlap. Fresh fallback consolidation targets p=0.7.
- Replay admission: up to 1,000 fresh levels closest to 0.8, p in [0.6,0.95]. Memory grows append-only. Replay re-evaluates up to three random chunks of 5,000 levels, stopping when enough eligible candidates exist.
- Ranking ablation on the same eligible set: F_MAX = p_old - p_now; DELTA_L = L_now - L_old; CURRENT_L = L_now. Stable buffer-index tie breaking.
- SFL and Bands use 128 fresh random and 128 sampled-curriculum actors per PPO update, refresh every 100 updates.

**Sampling bottleneck:** selecting or replaying environments cannot create missing useful structures. If useful fresh environments have low probability under the proposal distribution, a fixed-size pool may yield few frontier candidates. Log pool frontier coverage and replay fallback; do not assume frontier supply decreases monotonically for every seed.

## RQ2 — Curriculum generation: G12

Can local search improve the usefulness of an SFL curriculum and accelerate solver learning?

The G12 operator acts on the top-1,000 SFL positions outside the inclusive success band [0.4,0.6]. Propose 16 depth-six edits, keep four best parents, then propose four additional six-edit descendants per parent. Toggle distinct interior wall/empty cells, protect endpoints and borders, ensure solvability at every edited prefix, and reject duplicate full identities. Screen each candidate with ten independent episodes. Choose the most frontier-like descendant among all 32 (ties by proposal order); preserve the source on proposal shortfall. No reranking after replacement.

After the final curriculum is fixed, confirm changed source/final pairs with 100 independent episodes per role. Estimate learnability as k(n-k)/(n(n-1)); report per-edit differences, improved/tied/worse rates, the curriculum-wide difference (sum over changed positions divided by 1,000) and frontier fraction change. Report depth 6 and 12 separately. Confirmation does not influence selection.

G12 reduces reliance on finding a suitable new level by chance but still depends on proposal search and repeated rollout evaluations. Learnability can **guide the selection of edit candidates**, but it is a scalar score, not a constructive explanation of which edit or property will help.

Compare matched scratch-training seeds against SFL, saving policy checkpoints at 0, 50, 100, 150, 200, 250 and about 300 million PPO steps. Account for extra screening and confirmation interactions separately.

## RQ3 — Structural generation and TGS

Separate structural construction from utility estimation. A deterministic interface of five properties and 48 targets defines the request space:

| Property | Targets |
|---|---|
| Shortest path (steps) | 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 56, 64, 72, 80, 88 |
| Cycles (graph cycle rank) | 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20 |
| Dead ends (degree 1) | 2, 4, 6, 8, 10, 12 |
| Junctions (degree ≥ 3) | 4, 6, 8, 10, 12, 14, 16, 18 |
| Wall density | 0.15, 0.25, 0.30, 0.35, 0.45, 0.50 |

Each generated level targets **one** property; the others emerge. Density tolerance is half a cell in a 13×13 grid. Feasibility-routed spanning trees, ribbons, rooms and conditioned random walls construct solvable levels. Topology uniqueness is enforced within each generated training pool, and held-out TGS and canonical prefab topologies are permanently excluded. Training topology reuse across refreshes is allowed: the ribbon family for shortest path 88 has only 3,364 distinct topologies, so global training uniqueness would exhaust its finite support. Dataset generation itself retains global topology uniqueness. Target exhaustion fails explicitly. This changes and controls the sampling distribution; it does not remove distributional limits or guarantee that useful levels exist.

Two Stage: 48 × 5 exploration levels, 10 episodes per level. Estimate target utility as the mean of individual L values (not L of pooled success). Allocate the remaining 1,760 requests proportionally to prior-weighted utility with 15% exploration prior. The prior weights each property equally, then targets equally within property. If utility is zero everywhere, use the prior. Combine, shuffle and retain the top 256 levels by learnability. Uniform draws all 2,000 requests from the same prior and uses the same selection and solver. Both refresh every 10 updates with 256 selected actors and entropy coefficient 0.005; neither uses replay. Target allocation uses only the current candidate pool; there is no separate fixed feedback dataset or before/after monitoring pass in either method.

Two Stage with consolidation reserves 38 of 256 slots for replay. It fills any unused replay slots with fresh levels closest to a success rate of 0.7. Both rankings first require an observed success drop greater than 0.05, then sort eligible levels by either the success drop (F-max) or current learnability (Current-L). Each refresh admits at most 256 eligible fresh levels.

Teacher, Generator, Solver have distinct roles: the teacher requests promising structural targets, the generator constructs matching levels and the solver supplies success feedback and learns from curated levels. The target distribution therefore adapts using learnability, as does selection of levels within the pool.

Equal screening budgets for Two Stage and Uniform isolate the adaptive target allocation. SFL/Bands/G12 and TGS have different refresh schedules and actor allocations; comparisons across families must disclose differences and report total interactions as well as PPO steps. More useful curricula and higher robustness are hypotheses to test, not conclusions encoded in the implementation.

## Evaluation and claim discipline

SFL-solvable and TGS-balanced are independently seeded held-out distributions, not automatically OOD benchmarks. TGS-balanced gives equal integer quotas per property, then target and compatible family; SFL-solvable filters the original random generator for connectivity. Both store the same compact level schema. The evaluator uses independent first-terminal episodes, with two passes: rank levels in one and estimate the selected lower tail with a second seed. Report empirical CVaR and the separately scored lower-tail estimate, not an exact population CVaR. Tails 0.1%, 1%, 5%, 10%. Use seed as the experimental unit; evaluate paired differences and uncertainty across seeds. Reserve unseen data for evaluation, never teacher allocation. A stronger cross-distribution or OOD robustness claim requires suitable held-out distributions.
