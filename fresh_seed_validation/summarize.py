"""Fresh-seed validation summary (read-only): python scripts/run_fresh_seed_validation.py summarize [run dir]

Writes <run>/summary/summary.md, records.csv, selection.csv, rejection.csv and <run>/decision.json, plus
<run>/fresh_seed_validation_export.tar.gz. Only directories named exactly seed_<int> are read (moved-aside attempts
seed_<k>_failed_* and any other copy are ignored and counted).
The pre-registered decision (decision.py) uses the final D_dev MAE only. Test metrics are post-freeze reports.
"""
import csv
import json
import math
import re
import statistics
import tarfile
import time
from collections import Counter
from pathlib import Path

from cross_dataset_diagnosis.world import DATASET_DISPLAY, OUT_NAME, SCENARIOS
from fresh_seed_validation import decision as DEC
from fresh_seed_validation.variants import DISPLAY, VARIANTS

SEED_DIR = re.compile(r'^seed_\d+$')
COMPARE = (('P3', 'V0S', 'R1a'), ('P3', 'P0', 'R1b'), ('P3C', 'V0S', 'C1'), ('P3C', 'P0', 'C2'), ('P3C', 'P3', 'C3'))
TEST_KEYS = ('mae', 'event_mae_all', 'event_mae_continuation', 'auprc_continuation', 'mcc_continuation')


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float('nan')


def mean(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else float('nan')


def sd(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return statistics.stdev(xs) if len(xs) > 1 else float('nan')


def f(x, d=4):
    return 'N/A' if x is None or not math.isfinite(x) else f'{x:.{d}f}'


def load(run_dir):
    recs, ignored = [], []
    inv = {v: k for k, v in OUT_NAME.items()}
    for p in sorted(run_dir.glob('*/*/*/*/record.json')):
        if not SEED_DIR.match(p.parent.name) or p.parts[-5] not in inv:
            ignored.append(str(p.relative_to(run_dir)))
            continue
        r = json.loads(p.read_text())
        if r.get('status') != 'ok':
            ignored.append(str(p.relative_to(run_dir)))
            continue
        r['_hist'] = json.loads((p.parent / 'history.json').read_text())['history']
        recs.append(r)
    return recs, ignored


def mechanism(r):
    h = r['_hist']
    sel = Counter(x.get('selected_candidate') or 'no-op' for x in h)
    reasons = Counter(why for x in h for c in x.get('p2_candidates') or []
                      for why in (c.get('rejection_reason') or '').split('|') if why)
    return dict(noop=mean([num(x.get('noop_round')) for x in h]),
                mal=mean([num(x.get('malicious_weight_mass_zero_filled')) for x in h]),
                hon=mean([num(x.get('honest_weight_mass_zero_filled')) for x in h]),
                runtime=mean([num(x.get('xd_round_runtime')) for x in h]),
                n_cand=sum(len(x.get('p2_candidates') or []) for x in h), sel=sel, reasons=reasons)


def table(rows, header):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return out


def decision_lines(res):
    md = []
    if not res.get('applicable'):
        return md
    for h in ('R1a', 'R1b', 'C1', 'C2'):
        d = res[h]
        md.append(f'- {h}: {d["candidate"]} vs {d["reference"]}: {"SUPPORTED" if d["supported"] else "NOT supported"}')
        for ds, x in d['datasets'].items():
            md.append(f'  - {DATASET_DISPLAY[ds]}: {d["candidate"]} {f(x["mean"], 5)} vs {f(x["reference_mean"], 5)} '
                      f'(diff {f(x["mean_diff"], 5)}); worst cell {x["worst_cell"]} '
                      f'{f(x["worst_cell_mean_paired_increase"], 5)} (guard {DEC.GUARD})')
    d = res['C3']
    md.append(f'- C3: P3C non-inferior to P3 (CI upper <= {DEC.NI_REL:.0%} of mean P3; cell guard {DEC.GUARD}): '
              f'{"SUPPORTED" if d["supported"] else "NOT supported"}')
    for ds, x in d['datasets'].items():
        md.append(f'  - {DATASET_DISPLAY[ds]}: mean(P3C - P3) {f(x["mean_diff"], 5)}, 95% CI [{f(x["ci95"][0], 5)}, '
                  f'{f(x["ci95"][1], 5)}], margin {f(x["margin"], 5)}; worst cell {x["worst_cell"]} '
                  f'{f(x["worst_cell_mean_paired_increase"], 5)}')
    for ds, x in res['retention'].items():
        md.append(f'- retained share of the P3 gain over P0 by P3C ({DATASET_DISPLAY[ds]}, descriptive): '
                  f'{f(x["retained_share"], 3)} (P3 gain {f(x["gain_p3"], 5)}, P3C gain {f(x["gain"], 5)})')
    return md


def summarize(run_dir):
    run_dir = Path(run_dir)
    proto = json.loads((run_dir / 'protocol.json').read_text())
    datasets, variants = proto['datasets'], [v for v in VARIANTS if v in proto['variants']]
    scenarios = [s for s in SCENARIOS if s in proto['scenarios']]
    seeds = proto['seeds']
    recs, ignored = load(run_dir)
    key = {(r['dataset'], r['variant'], r['scenario'], r['seed']): r for r in recs}
    dupes = len(recs) - len(key)
    by = {k: num(r['dev']['mae']) for k, r in key.items()}
    res = DEC.decide(by, datasets, scenarios, seeds, variants)
    res['rule'] = DEC.__doc__
    res['n_records'], res['ignored_paths'], res['duplicate_keys'] = len(recs), ignored, dupes
    (run_dir / 'decision.json').write_text(json.dumps(res, indent=2), encoding='utf-8')

    out = run_dir / 'summary'
    out.mkdir(exist_ok=True)
    mech = {k: mechanism(r) for k, r in key.items()}
    md = ['# SI-ChainFL fresh-seed validation (seeds 5-7): P3 and P3C', '',
          f'- generated {time.strftime("%Y-%m-%d %H:%M:%S")} by fresh_seed_validation/summarize.py (read-only)',
          f'- records {len(key)} of {len(datasets) * len(variants) * len(scenarios) * len(seeds)} planned; '
          f'ignored paths {len(ignored)}; duplicate keys {dupes}',
          f'- datasets {datasets}; variants {variants}; scenarios {scenarios}; seeds {seeds}',
          '- decision metric: final D_dev MAE (pre-registered, PREREGISTRATION.md). Test = post-freeze report only.',
          '', '## Pre-registered decision', '', f'**{res.get("decision")}**', '', *decision_lines(res), '']

    def metric_table(ds, getter, title, d=4):
        rows = []
        for v in variants:
            cells = []
            for sc in scenarios:
                xs = [getter(key[(ds, v, sc, s)]) for s in seeds if (ds, v, sc, s) in key]
                cells.append(f'{f(mean(xs), d)} ± {f(sd(xs), d)}' + ('' if len(xs) == len(seeds) else f' [n={len(xs)}]'))
            allx = [getter(key[(ds, v, sc, s)]) for sc in scenarios for s in seeds if (ds, v, sc, s) in key]
            rows.append([DISPLAY[v], *cells, f(mean(allx), d)])
        return [f'### {title}', '', *table(rows, ['variant', *scenarios, 'mean']), '']

    def paired_table(ds, getter, title):
        rows = []
        for x, ref, label in COMPARE:
            if x not in variants or ref not in variants:
                continue
            cells, allx = [], []
            for sc in scenarios:
                d = [getter(key[(ds, x, sc, s)]) - getter(key[(ds, ref, sc, s)]) for s in seeds
                     if (ds, x, sc, s) in key and (ds, ref, sc, s) in key]
                allx += d
                cells.append(f'{mean(d):+.4f} [{min(d):+.4f}, {max(d):+.4f}]' if d else 'N/A')
            rows.append([f'{x} - {ref} ({label})', *cells, f'{mean(allx):+.4f}' if allx else 'N/A'])
        return [f'### {title}', '', *table(rows, ['comparison', *scenarios, 'mean']), '']

    for ds in datasets:
        md += [f'## {DATASET_DISPLAY[ds]}', '']
        md += metric_table(ds, lambda r: num(r['dev']['mae']), 'D_dev MAE (decision metric)')
        md += paired_table(ds, lambda r: num(r['dev']['mae']), 'Paired D_dev MAE (same seed; negative = first better; '
                           '[min, max] over seeds)')
        md += metric_table(ds, lambda r: num(r['validation']['mae']), 'Phase 1 independent-validation MAE (secondary)')
        md += metric_table(ds, lambda r: num(r['dev'].get('event_mae')),
                           'D_dev Event-MAE (descriptive; see event counts below)')
        md += metric_table(ds, lambda r: num(r['test'].get('mae')), 'Test MAE (post-freeze report; not a decision input)')
        md += paired_table(ds, lambda r: num(r['test'].get('mae')), 'Paired test MAE (post-freeze report)')
        for k in TEST_KEYS[1:]:
            md += metric_table(ds, lambda r, k=k: num(r['test'].get(k)), f'Test {k} (post-freeze report)')
        ev = {s: r['split_audit']['dev']['n_event'] for (d, _, _, s), r in key.items() if d == ds}
        gv = {(v, s): r['split_audit']['guard']['n_event'] for (d, v, _, s), r in key.items() if d == ds}
        md += [f'- event samples per seed (split audit): D_dev {dict(sorted(ev.items()))}; '
               f'guard rows (variant, seed) {dict(sorted(gv.items()))}', '']
        rows = []
        for v in variants:
            ms = [mech[(ds, v, sc, s)] for sc in scenarios for s in seeds if (ds, v, sc, s) in mech]
            rows.append([DISPLAY[v], f(mean([m['noop'] for m in ms]), 3), f(mean([m['hon'] for m in ms]), 3),
                         f(mean([m['mal'] for m in ms]), 3), f(mean([m['runtime'] for m in ms]), 2),
                         sum(m['reasons'].get('norm_bound', 0) for m in ms), sum(m['n_cand'] for m in ms)])
        md += ['### Mechanism (mean per round over all scenario x seed runs)', '',
               *table(rows, ['variant', 'no-op rate', 'honest mass', 'malicious mass', 'round runtime s',
                             'norm_bound rejections', 'candidate evaluations']), '']
        rows = []
        for v in variants:
            for sc in scenarios:
                ms = [mech[(ds, v, sc, s)] for s in seeds if (ds, v, sc, s) in mech]
                rows.append([DISPLAY[v], sc, f(mean([m['noop'] for m in ms]), 3), f(mean([m['mal'] for m in ms]), 3)])
        md += ['### No-op rate and malicious mass per scenario', '',
               *table(rows, ['variant', 'scenario', 'no-op rate', 'malicious mass']), '']
        names = ['A', 'B', 'C', 'D', 'no-op']
        for v in ('P3', 'P3C'):
            if v not in variants:
                continue
            rows = []
            for sc in scenarios:
                c = Counter()
                for s in seeds:
                    if (ds, v, sc, s) in mech:
                        c.update(mech[(ds, v, sc, s)]['sel'])
                tot = sum(c.values()) or 1
                rows.append([sc, *[f'{c.get(n, 0) / tot:.2f}' for n in names]])
            md += [f'### {v} candidate selection frequency (A=(1,.5) B=(1,.1) C=(.5,.5) D=(.5,.1))', '',
                   *table(rows, ['scenario', *names]), '']

    with open(out / 'records.csv', 'w', newline='', encoding='utf-8') as fh:
        cols = ['dataset', 'variant', 'scenario', 'seed', 'dev_mae', 'dev_event_mae', 'val_mae', 'guard_mae',
                'guard_rows', *[f'test_{k}' for k in TEST_KEYS], 'noop_rate', 'honest_mass', 'malicious_mass',
                'round_runtime_s', 'seconds']
        w = csv.writer(fh)
        w.writerow(cols)
        for k, r in sorted(key.items()):
            m = mech[k]
            w.writerow([*k, r['dev']['mae'], r['dev'].get('event_mae'), r['validation']['mae'], r['guard']['mae'],
                        r['split_audit']['guard'].get('n'), *[r['test'].get(t) for t in TEST_KEYS], m['noop'],
                        m['hon'], m['mal'], m['runtime'], r['seconds']])
    with open(out / 'selection.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['dataset', 'variant', 'scenario', 'seed', 'A', 'B', 'C', 'D', 'no-op'])
        for k, m in sorted(mech.items()):
            w.writerow([*k, *[m['sel'].get(n, 0) for n in ('A', 'B', 'C', 'D', 'no-op')]])
    with open(out / 'rejection.csv', 'w', newline='', encoding='utf-8') as fh:
        reasons = sorted({x for m in mech.values() for x in m['reasons']})
        w = csv.writer(fh)
        w.writerow(['dataset', 'variant', 'scenario', 'seed', 'candidate_evaluations', *reasons])
        for k, m in sorted(mech.items()):
            w.writerow([*k, m['n_cand'], *[m['reasons'].get(x, 0) for x in reasons]])
    md += ['## Notes', '',
           '- Ignored paths (not seed_<int> or status != ok): ' + (', '.join(ignored) if ignored else 'none'),
           '- PEMS03 D_dev holds very few event samples, so its D_dev Event-MAE is not interpretable; event claims '
           'must use the post-freeze test metrics and state that.',
           '- Seeds 5-7 were never used before (development 0-1, Phase 3 2-4).', '']
    (out / 'summary.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    tar = run_dir / 'fresh_seed_validation_export.tar.gz'
    with tarfile.open(tar, 'w:gz') as t:
        for p in (out, run_dir / 'decision.json', run_dir / 'protocol.json', run_dir / 'PREREGISTRATION.md'):
            if p.exists():
                t.add(p, arcname=f'fresh_seed_validation/{p.relative_to(run_dir)}')
    print(f'[summary] {len(key)} records ({len(ignored)} ignored) -> {out}; decision: {res.get("decision")}; '
          f'archive {tar} ({tar.stat().st_size:,} B)', flush=True)
    return res
