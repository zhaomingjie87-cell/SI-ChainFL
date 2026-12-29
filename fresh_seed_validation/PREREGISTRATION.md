# SI-ChainFL fresh-seed validation (seeds 5–7) — pre-registration (written 2026-12-02, before any run on seeds 5–7)

## Context and user decisions (2026-12-02)

- **Dataset-level tuning (stage 1) gave no gain.** No grid point beat the frozen P3 on D_dev MAE:
  - PEMS03: best grid point 0.0542 vs P3 0.0521;
  - HSR: best grid point 0.1510 vs P3 0.1498.
- **The user decided not to freeze any tuned configuration.** P3 stays the unified algorithm, with identical
  parameters on both datasets. Stage 2 is not run.
- **The guard_budget ablation** (dev seeds 0–1) found that P3C keeps the P3 gain: P3C is P3 with the guard evaluated
  on the original 1000 validation rows, so it needs no data beyond the original budget. That pre-registration says
  P3C may replace P3 only after a fresh-seed validation. This is that validation.
- User choices:
  - variants P0, P3, P3C and V0S;
  - non-inferiority margin of 1 % relative.

## Design

| Item | Value |
|---|---|
| seeds | 5, 6, 7. Never used before: development used 0–1, Phase 3 used 2–4, and the runner refuses seeds 0–4 |
| scenarios | all 7: clean, fr_0.10, fr_0.50, fr_0.90, pa_0.10, pa_0.50, pa_0.90 |
| datasets | HSR-105, PEMS03 |
| rounds | 10 (accepted protocol); ρ0 calibration per dataset × seed (3 clean rounds) |
| size | 2 × 4 × 7 × 3 = 168 runs + 6 calibrations |
| test | final test metrics stored as post-freeze reports (as in Phase 3); never a decision input |

Variants (`fresh_seed_validation/variants.py`). All of them reuse existing definitions unchanged, and this is checked
at every load:

- **P3**: frozen unified algorithm = Phase 2 / Phase 3 P3, with the guard on the 5000 extra D_guard rows.
- **P3C**: P3 with the guard on the original 1000 validation rows (guard_budget P3C). Its only difference from P3
  is `guard_source`.
- **P0**: V4-matched control (guard_budget P0 = Phase 2 P0).
- **V0S**: original V0 (Phase 2 V0S); its guard is logged only. Its `guard_source` is 'extra', which has no
  behavioural effect.

All variants run on `guard_budget.method.GuardBudgetSIChainFL`. With guard_source 'extra' it is the unchanged
`Phase2SIChainFL`. D_dev is identical for every variant.

## Decision rules (`fresh_seed_validation/decision.py`)

- Metric: final **D_dev MAE**, never read by any aggregation decision.
- Test metrics, true identities and attack ratios are never read by any rule.
- Paired means paired by seed. A cell is one (dataset, scenario). On each dataset there are 21 paired runs.
- GUARD = 0.01 (absolute), the same as Phase 3.

**R1 — P3 replication on fresh seeds.** R1a uses V0S as the reference and R1b uses P0. Each is supported iff, on each
dataset, both of the following hold (the Phase 3 H1 / H2 rule):
1. P3's mean over the 21 runs is strictly lower than the reference's.
2. No cell has a mean paired increase (P3 − ref) above GUARD.

**P3 REPLICATED iff R1a and R1b both hold.**

**R2 — can P3C replace P3?** It needs all three of the following:
- **C1**: P3C vs V0S under the R1 rule.
- **C2**: P3C vs P0 under the R1 rule.
- **C3, non-inferiority to P3.** On each dataset, both of the following hold:
  1. The upper end of the 95 % paired bootstrap interval of mean(P3C − P3) is ≤ **1 % × mean(P3)** on that dataset.
     The interval uses 10 000 resamples of the 21 paired differences, seed 20261203.
  2. No cell has a mean paired increase (P3C − P3) above GUARD.

**P3C CAN REPLACE P3 iff C1, C2 and C3 all hold.** R2 does not depend on R1.

## Interpretation fixed in advance

**P3 replication**
- P3 replicated → the Phase 3 claim holds on a second set of fresh seeds.
- P3 not replicated → the failing dataset or reference is reported, and the claim is weakened accordingly. Nothing is
  re-tuned.

**P3C replacement**
- P3C can replace P3 → the paper may present P3C, which needs no extra data, as the algorithm. The reported numbers
  are then P3C's on seeds 5–7. The P3 results remain in the record.
- P3C cannot replace P3 → P3 stays the algorithm, and the 5000 extra server-held D_guard rows must be disclosed as an
  additional data budget.

## Reported, not decided on

- The retained share of the P3 gain by P3C.
- Phase 1 independent-validation MAE.
- D_dev Event-MAE. On PEMS03 it is not interpretable, because D_dev has very few events.
- Final test metrics: MAE, event MAE, AUPRC / MCC. In particular, the HSR test event regression that P3 showed in
  Phase 3 is reported again for P3 and P3C.
- No-op rate, honest and malicious weight mass, round runtime.
- Candidate-selection frequencies and guard rejection reasons.
- Every failure is reported. Failed attempts are moved aside, never deleted.
