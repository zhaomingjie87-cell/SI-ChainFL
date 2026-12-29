# P3C main-table report (seeds 0–4)

Written 2026-12-03, before any run.

## What runs

- The frozen P3C on the main-table seeds 0–4, so that P3C can stand in the main table next to the baselines.
- Default design: PEMS03 × P3C × 7 scenarios × seeds 0–4 = 35 runs + 5 rho0 calibrations, 10 rounds.

## Nothing is defined anew

- The task (`fresh_seed_validation.task`), the P3C definition (`configs/fresh_seed_validation/P3C.json`), the job
  layout, the skip / verify logic and the structural check all come from `scripts/run_fresh_seed_validation.py`,
  imported unchanged.
- This package changes only:
  - the allowed seeds (0–4 instead of fresh seeds);
  - the variant list (P3C only);
  - the output directory (`results/p3c_main_table/`).
- `codecheck` compares the code, config and data hashes with an earlier fresh-seed protocol, to show that the same
  P3C code runs.

## Status of the numbers

- P3C is frozen. The final test metrics are a **post-freeze report**; they never feed any decision.
- **Disclose next to the table:**
  - seeds 0–1 were the development seeds of P3 / P3C (design choices used their D_dev MAE, never test);
  - seeds 2–4 were the Phase 3 validation seeds (D_dev).

## Comparability

- The world (partition, malicious ids, initial model, event labels) is built by the same configuration functions as
  every PEMS03 baseline.
- `check --reference DIR` compares it with every earlier record of the same (dataset, scenario, seed) that stores a
  world, and reports the D_dev MAE reproduction of earlier P3C runs as information.
