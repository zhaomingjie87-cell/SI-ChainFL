"""Read-only summary of a P3C main-table run: summary/summary.md, summary/records.csv, p3c_main_table_export.tar.gz.

Every metric is the FINAL model's (post-freeze report). Nothing here decides anything."""
import csv
import json
import math
import statistics
import tarfile
import time
from pathlib import Path

DISPLAY = {'pems03': 'PEMS03', 'hsr': 'HSR-105'}
OUT_NAME = {'pems03': 'pems03', 'hsr': 'hsr105'}
SCENARIOS = ('clean', 'fr_0.10', 'fr_0.50', 'fr_0.90', 'pa_0.10', 'pa_0.50', 'pa_0.90')
TEST_METRICS = ('mae', 'rmse', 'normal_mae', 'event_mae_all', 'auprc_all', 'mcc_all')
VARIANT = 'P3C'


def _num(x):
    return float(x) if isinstance(x, (int, float)) and math.isfinite(float(x)) else None


def _fmt(xs, nd=4):
    xs = [x for x in xs if x is not None]
    if not xs:
        return '-'
    if len(xs) == 1:
        return f'{xs[0]:.{nd}f}'
    return f'{statistics.mean(xs):.{nd}f} ± {statistics.stdev(xs):.{nd}f}'


def load(run_dir):
    recs, ignored = [], []
    for ds, name in OUT_NAME.items():
        for p in sorted(Path(run_dir).glob(f'{name}/{VARIANT}/*/seed_*/record.json')):
            r = json.loads(p.read_text())
            if r.get('status') != 'ok' or r.get('dataset') != ds:
                ignored.append(str(p))
                continue
            recs.append(r)
    return recs, ignored


def _get(r, part, key):
    d = r.get(part)
    return _num(d.get(key)) if isinstance(d, dict) else None


def summarize(run_dir):
    run_dir = Path(run_dir)
    proto = json.loads((run_dir / 'protocol.json').read_text())
    recs, ignored = load(run_dir)
    keys = [(r['dataset'], r['scenario'], r['seed']) for r in recs]
    dup = len(keys) - len(set(keys))
    nonfinite = sum(1 for r in recs if _get(r, 'test', 'mae') is None)
    out = run_dir / 'summary'
    out.mkdir(exist_ok=True)
    fields = ['dataset', 'variant', 'scenario', 'seed', 'rho0', *[f'test_{m}' for m in TEST_METRICS],
              'dev_mae', 'validation_mae', 'seconds']
    with open(out / 'records.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sorted(recs, key=lambda r: (r['dataset'], SCENARIOS.index(r['scenario']), r['seed'])):
            w.writerow(dict(dataset=r['dataset'], variant=r['variant'], scenario=r['scenario'], seed=r['seed'],
                            rho0=r.get('rho0'), **{f'test_{m}': _get(r, 'test', m) for m in TEST_METRICS},
                            dev_mae=_get(r, 'dev', 'mae'), validation_mae=_get(r, 'validation', 'mae'),
                            seconds=round(float(r.get('seconds', 0.)), 1)))
    md = [f'# P3C main-table report ({run_dir.name})', '',
          f'- generated {time.strftime("%Y-%m-%d %H:%M:%S")} by p3c_main_table/summarize.py (read-only)',
          f'- records {len(recs)}; ignored {len(ignored)}; duplicate keys {dup}; non-finite test MAE {nonfinite}; '
          f'fingerprint {proto["fingerprint"]}; kind {proto["kind"]}',
          f'- design: datasets {proto["datasets"]}; seeds {proto["seeds"]}; scenarios {proto["scenarios"]}', '',
          '**Status of these numbers.** P3C is frozen; every number below is the final model\'s and is a post-freeze '
          'report. Test metrics never fed any decision. Seeds 0-1 were the development seeds of P3 / P3C (design '
          'choices were made on their D_dev MAE, never on test); seeds 2-4 were the Phase 3 validation seeds (D_dev). '
          'State this in the paper next to the main table.', '']
    scen = [s for s in SCENARIOS if s in proto['scenarios']]
    for ds in proto['datasets']:
        rs = [r for r in recs if r['dataset'] == ds]
        if not rs:
            continue
        md += [f'## {DISPLAY[ds]}', '', '### Final TEST metrics (mean ± SD over seeds)', '',
               '| metric | ' + ' | '.join(scen) + ' | mean over scenarios |', '|---' * (len(scen) + 2) + '|']
        for m in TEST_METRICS:
            cells = [[_get(r, 'test', m) for r in rs if r['scenario'] == sc] for sc in scen]
            means = [statistics.mean([x for x in c if x is not None]) for c in cells if any(x is not None for x in c)]
            overall = f'{statistics.mean(means):.4f}' if len(means) == len(scen) else '-'
            md += [f'| {m} | ' + ' | '.join(_fmt(c) for c in cells) + f' | {overall} |']
        seeds = sorted({r['seed'] for r in rs})
        md += ['', '### Final TEST MAE per seed', '', '| scenario | ' + ' | '.join(f'seed {s}' for s in seeds) + ' |',
               '|---' * (len(seeds) + 1) + '|']
        for sc in scen:
            by = {r['seed']: _get(r, 'test', 'mae') for r in rs if r['scenario'] == sc}
            md += [f'| {sc} | ' + ' | '.join('-' if by.get(s) is None else f'{by[s]:.4f}' for s in seeds) + ' |']
        md += ['', '### Final D_dev and validation MAE (mean ± SD over seeds; same model)', '',
               '| split | ' + ' | '.join(scen) + ' |', '|---' * (len(scen) + 1) + '|']
        for part in ('dev', 'validation'):
            md += [f'| {part} | ' + ' | '.join(_fmt([_get(r, part, 'mae') for r in rs if r['scenario'] == sc])
                                              for sc in scen) + ' |']
        md += ['']
    md += ['## Notes', '',
           '- Same task, P3C definition and checks as fresh_seed_validation (scripts/run_fresh_seed_validation.py); '
           'only the seeds (main-table seeds 0-4) and the output directory differ.',
           '- Baselines are not rerun here; compare with the main-table baselines of the same seeds only after the '
           'world identity check (check --reference).', '']
    (out / 'summary.md').write_text('\n'.join(md), encoding='utf-8')
    tar = run_dir / 'p3c_main_table_export.tar.gz'
    with tarfile.open(tar, 'w:gz') as t:
        for p in (out, run_dir / 'protocol.json', run_dir / 'README.md', run_dir / 'configs'):
            if p.exists():
                t.add(p, arcname=f'p3c_main_table_{run_dir.name}/{p.relative_to(run_dir)}')
    print(f'[summary] {len(recs)} records ({len(ignored)} ignored, {dup} duplicate keys, {nonfinite} non-finite test '
          f'MAE) -> {out}; archive {tar} ({tar.stat().st_size:,} B)')
    return dict(n_records=len(recs), ignored=ignored, duplicate_keys=dup, nonfinite=nonfinite)
