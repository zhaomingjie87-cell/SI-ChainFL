"""Summary of an HSR-105 matrix run (reads <run>/calibration/*/calibration.json and <run>/raw/**/record.json).

Writes <run>/summary/:
  robustness_matrix_by_seed.csv   same columns as the PEMS03 matrix (scenario, method, seed, metrics...)
  robustness_matrix_summary.csv   mean / SD per (scenario, method)
  summary.md                      MAE table + completeness + world-identity check
"""
import csv
import json
import math
from pathlib import Path

from hsr_taskgate_matrix.world import DISPLAY, METHODS, SCENARIOS

METRICS = ('mae', 'rmse', 'normal_mae', 'event_mae_all', 'event_mae_onset', 'event_mae_continuation', 'auprc_all',
           'auprc_onset', 'auprc_continuation', 'mcc_all', 'mcc_onset', 'mcc_continuation')


def stats(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    return m, (math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0)


def summarize(run, seeds=None):
    run = Path(run)
    recs = {}
    for p in sorted((run / 'raw').glob('*/*/seed_*/record.json')):
        r = json.loads(p.read_text())
        recs[(r['scenario'], r['method'], r['seed'])] = r
    if not recs:
        raise SystemExit(f'no record.json under {run}/raw')
    seeds = sorted(seeds or {k[2] for k in recs})
    out = run / 'summary'
    out.mkdir(exist_ok=True)
    with open(out / 'robustness_matrix_by_seed.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(('scenario', 'method', 'seed', *METRICS))
        for (sc, m, s), r in sorted(recs.items()):
            w.writerow((sc, m, s, *(r['final'].get(k) for k in METRICS)))
    missing, rows = [], []
    for sc in SCENARIOS:
        for m in METHODS:
            got = [s for s in seeds if (sc, m, s) in recs]
            if len(got) < len(seeds):
                missing.append(f'{sc} {DISPLAY[m]}: seeds {sorted(set(seeds) - set(got))} missing')
            row = dict(scenario=sc, method=m, n=len(got))
            for k in METRICS:
                row[f'{k}_mean'], row[f'{k}_std'] = stats([recs[(sc, m, s)]['final'].get(k) for s in got])
            rows.append(row)
    with open(out / 'robustness_matrix_summary.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # world identity: every method of one (scenario, seed) must share partition / malicious ids / event labels;
    # partition and event labels must also be identical across scenarios of one seed
    issues = []
    for s in seeds:
        for sc in SCENARIOS:
            ws = {m: recs[(sc, m, s)]['world'] for m in METHODS if (sc, m, s) in recs}
            for field in ('partition', 'malicious', 'event_labels', 'initial_model'):
                vals = {json.dumps(v[field]) for v in ws.values()}
                if len(vals) > 1:
                    issues.append(f'seed {s} {sc}: {field} differs across methods '
                                  f'({ {m: str(v[field])[:20] for m, v in ws.items()} })')
        for field in ('partition', 'event_labels'):
            vals = {json.dumps(r['world'][field]) for (sc, m, ss), r in recs.items() if ss == s}
            if len(vals) > 1:
                issues.append(f'seed {s}: {field} differs across scenarios')
    cal = {}
    for p in sorted((run / 'calibration').glob('seed_*/calibration.json')):
        c = json.loads(p.read_text())
        cal[c['seed']] = c['rho0']
    f4 = lambda v: '-' if v is None else f'{v:.4f}'
    md = ['# HSR-105 robustness matrix (PEMS03 rare-event protocol, matched synthetic events)', '',
          f'- records: {len(recs)}; seeds {seeds}; missing cells: {len(missing)}; world-identity issues: {len(issues)}',
          f'- TaskGate rho0 per seed (clean 3-round calibration): {cal}',
          '- values: test MAE mean ± SD over seeds (normalized flow); SI-ChainFL = trust_soft_task_gate', '',
          '| Method | ' + ' | '.join(SCENARIOS) + ' |', '|---|' + '---|' * len(SCENARIOS)]
    for m in METHODS:
        cells = []
        for sc in SCENARIOS:
            r = next(x for x in rows if x['scenario'] == sc and x['method'] == m)
            cells.append(f"{f4(r['mae_mean'])} ± {f4(r['mae_std'])}" + ('' if r['n'] == len(seeds) else f" (n={r['n']})"))
        md.append(f'| {DISPLAY[m]} | ' + ' | '.join(cells) + ' |')
    if missing:
        md += ['', '## Missing', ''] + [f'- {x}' for x in missing]
    if issues:
        md += ['', '## World-identity issues', ''] + [f'- {x}' for x in issues]
    (out / 'summary.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    try:
        import sys
        sys.stdout.reconfigure(errors='replace')
    except (AttributeError, ValueError):
        pass
    print('\n'.join(md))
