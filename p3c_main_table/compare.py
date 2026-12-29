"""Read-only: put the P3C main-table run next to an existing main-table matrix (same seeds), after a world check.

    python -m p3c_main_table.compare --run results/p3c_main_table/main_hsr --dataset hsr \
        --matrix-csv results/hsr_taskgate_matrix/formal/summary/robustness_matrix_by_seed.csv \
        --world-root results/hsr_taskgate_matrix/formal/raw [--metrics mae rmse event_mae_all]

- --matrix-csv: robustness_matrix_by_seed.csv (columns scenario, method, seed, mae, ...), as written by
  run_hsr_taskgate_matrix.py (HSR) or run_current_code_robustness_matrix.py (PEMS03). Read only; nothing is rerun.
- --world-root (optional): every record.json below it that stores world + scenario + seed is compared with the P3C
  record of the same (scenario, seed): partition, malicious ids, initial model, event labels.
- Output: <run>/summary/compare_<dataset>.md and the same table on stdout. Test MAE mean ± SD over the seeds of the
  P3C run; matrix rows use exactly the same seeds. Values are shown as they are (no clipping, no re-scaling).
"""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from p3c_main_table.summarize import SCENARIOS, load

WORLD_KEYS = ('partition', 'malicious', 'initial_model', 'event_labels')
# every metric below is computed by the unchanged core (data.GraphData.metrics / RareEventFL.evaluate) on the
# normalized flow of the TEST split; event_mae_all = MAE over the test samples whose pre-defined event label is 1
LABEL = {'mae': 'MAE, all test samples', 'rmse': 'RMSE, all test samples',
         'event_mae_all': 'Event-MAE, test samples with event label 1 (regression error only)',
         'normal_mae': 'MAE, test samples with event label 0'}
METRICS = tuple(LABEL)


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def matrix_rows(path, seeds, metric='mae'):
    vals, order = {}, []
    with open(path, newline='', encoding='utf-8-sig') as fh:
        for r in csv.DictReader(fh):
            if metric not in r:
                raise SystemExit(f'{path} has no column {metric}')
            if int(r['seed']) not in seeds:
                continue
            if r['method'] not in order:
                order.append(r['method'])
            vals.setdefault((r['method'], r['scenario']), {})[int(r['seed'])] = _f(r.get(metric))
    return order, vals


def world_check(recs, root):
    refs = {}
    for p in sorted(Path(root).rglob('record.json')):
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if r.get('status') == 'ok' and isinstance(r.get('world'), dict) and 'scenario' in r and 'seed' in r:
            refs.setdefault((r['scenario'], int(r['seed'])), []).append((str(p), r['world']))
    problems, compared = [], 0
    for r in recs:
        for path, w in refs.get((r['scenario'], int(r['seed'])), []):
            compared += 1
            for k in WORLD_KEYS:
                if w.get(k) != r['world'].get(k):
                    problems.append(f'{r["scenario"]} seed {r["seed"]}: {k} differs from {path}')
    return compared, problems


def cell(xs, n_expected):
    xs = [x for x in xs if x is not None]
    if not xs:
        return '-', None
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.
    return f'{m:.4f} ± {sd:.4f}' + ('' if len(xs) == n_expected else f' (n={len(xs)})'), m


def table(metric, matrix_csv, recs, seeds, scen):
    order, vals = matrix_rows(matrix_csv, set(seeds), metric)
    p3c = {}
    for r in recs:
        t = r.get('test') if isinstance(r.get('test'), dict) else {}
        p3c.setdefault(('P3C', r['scenario']), {})[int(r['seed'])] = _f(t.get(metric))
    md = ['', f'## {LABEL[metric]} (`{metric}`)', '',
          '| method | ' + ' | '.join(scen) + ' | mean over scenarios |', '|---' * (len(scen) + 2) + '|']
    means = {}
    for m, src in [(m, vals) for m in order] + [('P3C', p3c)]:
        cells, ms = [], []
        for sc in scen:
            by = src.get((m, sc), {})
            txt, mu = cell([by.get(s) for s in seeds], len(seeds))
            cells.append(txt)
            ms.append(mu)
            means[(m, sc)] = mu
        overall = f'{statistics.mean(ms):.4f}' if all(x is not None for x in ms) else '-'
        md += [f'| {m} | ' + ' | '.join(cells) + f' | {overall} |']
    md += ['', f'Rank of P3C per scenario ({metric}; 1 = lowest mean among all rows above):', '']
    for sc in scen:
        ranked = sorted((mu, m) for (m, s), mu in means.items() if s == sc and mu is not None)
        if not ranked or means.get(('P3C', sc)) is None:
            md += [f'- {sc}: -']
            continue
        pos = [m for _, m in ranked].index('P3C') + 1
        md += [f'- {sc}: P3C rank {pos}/{len(ranked)}; lowest {ranked[0][1]} {ranked[0][0]:.4f}']
    return md


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--dataset', choices=('pems03', 'hsr'), required=True)
    ap.add_argument('--matrix-csv', dest='matrix_csv', type=Path, required=True)
    ap.add_argument('--world-root', dest='world_root', type=Path, default=None)
    ap.add_argument('--metrics', nargs='+', default=['mae'], choices=METRICS)
    a = ap.parse_args()
    recs = [r for r in load(a.run)[0] if r['dataset'] == a.dataset]
    if not recs:
        raise SystemExit(f'no {a.dataset} P3C records in {a.run}')
    seeds = sorted({int(r['seed']) for r in recs})
    scen = [s for s in SCENARIOS if any(r['scenario'] == s for r in recs)]
    order = matrix_rows(a.matrix_csv, set(seeds), a.metrics[0])[0]
    md = [f'# {a.dataset}: P3C (this run) next to the main-table matrix, final test metrics {a.metrics}', '',
          f'- P3C run {a.run}: {len(recs)} records, seeds {seeds}',
          f'- matrix {a.matrix_csv}: methods {order} (only seeds {seeds} read)']
    if a.world_root:
        compared, problems = world_check(recs, a.world_root)
        md += [f'- world check vs {a.world_root}: {compared} comparisons, problems {len(problems)}']
        md += [f'  - PROBLEM {p}' for p in problems[:20]]
    md += ['- post-freeze report (P3C frozen; test never fed a decision); mean ± SD over seeds; values as they are '
           '(normalized flow scale); lower is better for every metric here']
    for metric in a.metrics:
        md += table(metric, a.matrix_csv, recs, seeds, scen)
    text = '\n'.join(md) + '\n'
    out = a.run / 'summary' / f'compare_{a.dataset}.md'
    out.parent.mkdir(exist_ok=True)
    out.write_text(text, encoding='utf-8')
    print(text)
    print(f'-> {out}')


if __name__ == '__main__':
    main()
