"""Pre-registered guard-budget decision rules (pure functions; see PREREGISTRATION.md). Written 2026-12-01, before any
guard-budget run.

Metric: final D_dev MAE (identical D_dev for every variant; never read by any aggregation decision). Test metrics, true
malicious identities and attack ratios are never read here. A cell = (dataset, scenario); paired = same seed.

FB-C  P3C (guard on the original 1000 validation rows) vs P0   } 'supported' iff complete and, on EACH dataset, the
FB-R  P3R (guard on the trusted root) vs P0                     } mean over all scenario x seed runs is strictly lower
                                                                  than P0's AND no cell has a mean paired increase
                                                                  (X - P0) larger than GUARD = 0.01 (same rule as
                                                                  Phase 3 H2).
Descriptive (no decision): the reference P3 vs P0 under the same rule; per dataset the retained share of the P3 gain
  (mean P0 - mean X) / (mean P0 - mean P3), reported only when the P3 gain is positive; and the 95 % paired bootstrap
  interval of mean(X - P3) (BOOT resamples, BOOT_SEED).
Neither result changes the frozen P3.
"""
import math
import random

GUARD = 0.01
BOOT = 10000
BOOT_SEED = 20261202
REF = 'P0'
FULL = 'P3'
TESTED = {'FB-C': 'P3C', 'FB-R': 'P3R'}


def _mean(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else float('nan')


def paired(by, ds, a, b, scenarios, seeds):
    """{scenario: [by[a] - by[b] per seed]} for the seeds present in both."""
    return {sc: [by[(ds, a, sc, s)] - by[(ds, b, sc, s)] for s in seeds
                 if (ds, a, sc, s) in by and (ds, b, sc, s) in by] for sc in scenarios}


def bootstrap_ci(xs, n=BOOT, seed=BOOT_SEED):
    if not xs:
        return float('nan'), float('nan')
    rng = random.Random(seed)
    k = len(xs)
    means = sorted(sum(xs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def lower_with_guard(by, a, ref, datasets, scenarios, seeds):
    out = dict(candidate=a, reference=ref, datasets={})
    ok = True
    for ds in datasets:
        ma = _mean([by[(ds, a, sc, s)] for sc in scenarios for s in seeds])
        mr = _mean([by[(ds, ref, sc, s)] for sc in scenarios for s in seeds])
        cells = {sc: _mean(d) for sc, d in paired(by, ds, a, ref, scenarios, seeds).items()}
        worst = max(cells, key=lambda sc: cells[sc])
        lower = ma < mr
        guard_ok = cells[worst] <= GUARD
        ok &= lower and guard_ok
        out['datasets'][ds] = dict(mean=ma, reference_mean=mr, mean_diff=ma - mr, lower=lower, worst_cell=worst,
                                   worst_cell_mean_paired_increase=cells[worst], guard_ok=guard_ok, cells=cells)
    out['supported'] = ok
    return out


def retention(by, x, datasets, scenarios, seeds):
    out = {}
    for ds in datasets:
        m = {v: _mean([by[(ds, v, sc, s)] for sc in scenarios for s in seeds]) for v in (REF, FULL, x)}
        gain_full, gain_x = m[REF] - m[FULL], m[REF] - m[x]
        diffs = [d for v in paired(by, ds, x, FULL, scenarios, seeds).values() for d in v]     # X - P3
        lo, hi = bootstrap_ci(diffs)
        out[ds] = dict(gain_p3=gain_full, gain=gain_x,
                       retained_share=gain_x / gain_full if gain_full > 0 else float('nan'),
                       mean_minus_p3=_mean(diffs), ci95_minus_p3=[lo, hi])
    return out


def decide(by, datasets, scenarios, seeds, variants=('P0', 'P3', 'P3C', 'P3R')):
    """by: {(dataset, variant, scenario, seed): final D_dev MAE}."""
    missing = [(ds, v, sc, s) for ds in datasets for v in variants for sc in scenarios for s in seeds
               if (ds, v, sc, s) not in by]
    if missing or not {REF, FULL, *TESTED.values()} <= set(variants):
        return dict(applicable=False, missing=len(missing), first_missing=[list(m) for m in missing[:10]],
                    decision='incomplete run or variant set: no decision')
    res = dict(applicable=True, guard=GUARD, bootstrap=dict(resamples=BOOT, seed=BOOT_SEED))
    res['reference_P3_vs_P0'] = lower_with_guard(by, FULL, REF, datasets, scenarios, seeds)
    parts = []
    for h, x in TESTED.items():
        res[h] = lower_with_guard(by, x, REF, datasets, scenarios, seeds)
        res[h]['retention'] = retention(by, x, datasets, scenarios, seeds)
        parts.append(f'{h} ({x}) {"SUPPORTED" if res[h]["supported"] else "NOT supported"}')
    res['decision'] = '; '.join(parts)
    return res
