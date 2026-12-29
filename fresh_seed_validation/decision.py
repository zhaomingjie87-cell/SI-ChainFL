"""Pre-registered fresh-seed validation rules (pure functions; see PREREGISTRATION.md). Written 2026-12-02, before any
run on seeds 5-7.

Metric: final D_dev MAE (identical D_dev for every variant; never read by any aggregation decision). Test metrics, true
malicious identities and attack ratios are never read here. A cell = (dataset, scenario); paired = same seed; on each
dataset there are 7 scenarios x 3 seeds = 21 paired runs.

R1  P3 replication. 'replicated' iff complete and both hold:
    R1a  P3 vs V0S and R1b  P3 vs P0: on EACH dataset, the mean over the 21 runs is strictly lower than the reference's
         AND no cell has a mean paired increase (P3 - ref) larger than GUARD = 0.01 (the Phase 3 H1 / H2 rule).
R2  P3C replaces P3 (no data beyond the original budget). 'P3C can replace P3' iff complete and all three hold:
    C1  P3C vs V0S and C2  P3C vs P0 under the same rule as R1;
    C3  non-inferiority to P3, on EACH dataset: the upper end of the 95 % paired bootstrap interval of mean(P3C - P3)
        (BOOT resamples of the 21 paired differences, fixed BOOT_SEED) is <= NI_REL x mean(P3) over the same 21 runs
        (relative margin 1 %, the user's choice of 2026-12-02), AND no cell has a mean paired increase (P3C - P3)
        larger than GUARD.
    R2 does not depend on R1.
Descriptive (no decision): the retained share of the P3 gain over P0, (mean P0 - mean P3C) / (mean P0 - mean P3),
reported only when the P3 gain is positive.
"""
import math
import random

from guard_budget.decision import lower_with_guard, paired

GUARD = 0.01
NI_REL = 0.01
BOOT = 10000
BOOT_SEED = 20261203
VARIANTS = ('P0', 'P3', 'P3C', 'V0S')
REFS = (('V0S', 'a'), ('P0', 'b'))


def _mean(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else float('nan')


def bootstrap_ci(xs, n=BOOT, seed=BOOT_SEED):
    if not xs:
        return float('nan'), float('nan')
    rng = random.Random(seed)
    k = len(xs)
    means = sorted(sum(xs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def non_inferior(by, datasets, scenarios, seeds, x='P3C', ref='P3'):
    out = dict(candidate=x, reference=ref, margin_rel=NI_REL, guard=GUARD, datasets={})
    ok = True
    for ds in datasets:
        cells_d = paired(by, ds, x, ref, scenarios, seeds)
        diffs = [d for v in cells_d.values() for d in v]
        lo, hi = bootstrap_ci(diffs)
        ref_mean = _mean([by[(ds, ref, sc, s)] for sc in scenarios for s in seeds])
        margin = NI_REL * ref_mean
        cells = {sc: _mean(d) for sc, d in cells_d.items()}
        worst = max(cells, key=lambda sc: cells[sc])
        ci_ok = hi <= margin
        guard_ok = cells[worst] <= GUARD
        ok &= ci_ok and guard_ok
        out['datasets'][ds] = dict(mean_diff=_mean(diffs), ci95=[lo, hi], reference_mean=ref_mean, margin=margin,
                                   ci_upper_within_margin=ci_ok, worst_cell=worst,
                                   worst_cell_mean_paired_increase=cells[worst], guard_ok=guard_ok, cells=cells)
    out['supported'] = ok
    return out


def retention(by, datasets, scenarios, seeds, x='P3C'):
    out = {}
    for ds in datasets:
        m = {v: _mean([by[(ds, v, sc, s)] for sc in scenarios for s in seeds]) for v in ('P0', 'P3', x)}
        g3, gx = m['P0'] - m['P3'], m['P0'] - m[x]
        out[ds] = dict(gain_p3=g3, gain=gx, retained_share=gx / g3 if g3 > 0 else float('nan'))
    return out


def decide(by, datasets, scenarios, seeds, variants=VARIANTS):
    """by: {(dataset, variant, scenario, seed): final D_dev MAE}."""
    missing = [(ds, v, sc, s) for ds in datasets for v in VARIANTS for sc in scenarios for s in seeds
               if (ds, v, sc, s) not in by]
    if missing or not set(VARIANTS) <= set(variants):
        return dict(applicable=False, missing=len(missing), first_missing=[list(m) for m in missing[:10]],
                    decision='incomplete run or variant set: no decision')
    res = dict(applicable=True, guard=GUARD, ni_rel=NI_REL, bootstrap=dict(resamples=BOOT, seed=BOOT_SEED))
    for ref, tag in REFS:
        res[f'R1{tag}'] = lower_with_guard(by, 'P3', ref, datasets, scenarios, seeds)
    res['P3_replicated'] = res['R1a']['supported'] and res['R1b']['supported']
    for ref, tag in REFS:
        res[f'C{1 if tag == "a" else 2}'] = lower_with_guard(by, 'P3C', ref, datasets, scenarios, seeds)
    res['C3'] = non_inferior(by, datasets, scenarios, seeds)
    res['P3C_can_replace_P3'] = res['C1']['supported'] and res['C2']['supported'] and res['C3']['supported']
    res['retention'] = retention(by, datasets, scenarios, seeds)
    failed = [c for c in ('C1', 'C2', 'C3') if not res[c]['supported']]
    res['decision'] = ('P3 REPLICATED' if res['P3_replicated'] else 'P3 NOT REPLICATED') + '; ' + \
        ('P3C CAN REPLACE P3' if res['P3C_can_replace_P3'] else f'P3C CANNOT replace P3 (failed {", ".join(failed)})')
    return res
