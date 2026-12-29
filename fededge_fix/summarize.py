"""Read-only summary of results/revision/fededge_fix/{repro,formal}; writes a NEW directory summary[_<time>]/.

  summary.md            reproduction (per-round update norms vs the expected free-rider coefficient), MAE / RMSE
                        mean ± std (ddof=1) of the fixed FedEdge next to the unchanged FedEdge / FedAvg of the main matrix,
                        FedAvg reproduction, divergence counts, per-round local-training counts and time
  formal_summary.csv    dataset, method, mode, scenario, metric, n, mean, std
  per_round_all.csv     every per-round instrumentation row of every run
"""
import csv
import json
import math
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('pems03', 'hsr')
DISPLAY = {'pems03': 'PEMS03', 'hsr': 'HSR-105'}
FR = ('fr_0.10', 'fr_0.50', 'fr_0.90')
METRICS = ('mae', 'rmse')
MATRIX = {'pems03': ROOT / 'results/pems03_current_code_full_robustness_matrix/robustness_matrix_by_seed.csv',
          'hsr': ROOT / 'results/hsr_taskgate_matrix/formal/summary/robustness_matrix_by_seed.csv'}
THR = 1.0
VARIANTS = (('fededge', 'first'), ('fededge', 'split'), ('fedavg', 'original'))
NAME = {('fededge', 'original'): 'FedEdge (unchanged)', ('fededge', 'first'): 'FedEdge fix "first"',
        ('fededge', 'split'): 'FedEdge fix "split"', ('fedavg', 'original'): 'FedAvg'}


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x


def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return dict(n=0, mean=None, std=None)
    fin = all(math.isfinite(x) for x in xs)
    return dict(n=len(xs), mean=statistics.fmean(xs) if fin else math.fsum(xs) / len(xs),
                std=statistics.stdev(xs) if len(xs) > 1 and fin else None)


def f4(x):
    if x is None:
        return '-'
    if not math.isfinite(x):
        return repr(x)
    return f'{x:.3e}' if abs(x) >= 1e3 else f'{x:.4f}'


def cell(c):
    if c['n'] == 0:
        return '-'
    return f'{f4(c["mean"])} ± {f4(c["std"])} (n={c["n"]})'


def load(run_dir):
    recs = {}
    for p in sorted(Path(run_dir).glob('*/*_*/*/seed_*/record.json')):
        r = json.loads(p.read_text())
        if r.get('status') == 'ok' and r.get('phase') == 'fededge_fix':
            recs[(r['dataset'], r['method'], r['mode'], r['scenario'], int(r['seed']))] = r
    return recs


def matrix(ds, seeds):
    vals, p = {}, MATRIX[ds]
    if not p.is_file():
        return vals
    with open(p, newline='', encoding='utf-8-sig') as fh:
        for r in csv.DictReader(fh):
            if r['method'] in ('fededge', 'fedavg') and r['scenario'] in FR and int(r['seed']) in seeds:
                vals[(r['method'], r['scenario'], int(r['seed']))] = {m: _f(r.get(m)) for m in METRICS}
    return vals


def _free(path):
    return path if not path.exists() else path.with_name(f'{path.name}_{time.strftime("%Y%m%d_%H%M%S")}')


def repro_section(rec_dir):
    recs = load(rec_dir)
    L = ['## 1. Minimal reproduction (unchanged FedEdge vs FedAvg, FR 90%, seed 0, 10 rounds)', '',
         'Expected free-rider coefficient of g = Delta_{t-1} in Delta_t (exact, from the selected clients and edges): '
         'FedEdge (unchanged) K * p_t with K = edge_iters = 2; FedAvg p_t (p_t = free-rider sample-weight share of the '
         "round's selected clients). proj = <Delta_t, Delta_{t-1}> / ||Delta_{t-1}||^2 adds the honest clients' "
         'projection to it; ratio = ||Delta_t|| / ||Delta_{t-1}||.', '']
    if not recs:
        return L + [f'- no reproduction records under {rec_dir}', '']
    for (ds, m, mode, sc, s), r in sorted(recs.items()):
        mx = matrix(ds, {s}).get((m, sc, s), {})
        L += [f'### {DISPLAY[ds]} {NAME[(m, mode)]} {sc} seed {s}: final test MAE {r["test"]["mae"]!r} '
              f'(main matrix {mx.get("mae")!r})', '',
              '| round | p_t | expected FR coef | proj coef | ‖Δ_t‖ | ratio | local calls | local s | round s |',
              '|---|---|---|---|---|---|---|---|---|']
        for d in r['per_round']:
            L += [f'| {d["round"]} | {d["fr_weight_share"]:.3f} | {d["fr_coef_expected"]:.3f} | '
                  f'{"-" if d["proj_coef"] is None else format(d["proj_coef"], ".3f")} | {d["update_norm"]:.4g} | '
                  f'{"-" if d["norm_ratio"] is None else format(d["norm_ratio"], ".3f")} | {d["local_calls"]} | '
                  f'{d["local_seconds"]:.2f} | {d["round_seconds"]:.2f} |']
        L += ['']
    return L


def summarize(out_root):
    out_root = Path(out_root)
    out = _free(out_root / 'summary')
    out.mkdir(parents=True)
    md = ['# FedEdge free-rider fix (revision)', '',
          '- Cause: FL.fededge runs edge_iters = 2 edge aggregations per round and a free-rider (fl.py:108-109) returns '
          'the full previous global update g in each, so the round gains 2 p_t g (FedAvg: p_t g).',
          '- Fix "first": the free-rider submits g in the first edge aggregation and a zero update (weight kept) in the '
          'second. Fix "split": it submits g / 2 in each. Both give p_t g per round (as FedAvg); they differ only in '
          'whether the honest clients of the second edge aggregation start from a model containing p_e g ("first") or '
          'p_e g / 2 ("split"). Other methods and FedEdge without FR are unchanged.',
          '- Pre-declared choice for the paper (written before any result): "first", because the free-rider then '
          'submits exactly the same vector g as for every other method, once per round; "split" changes the submitted '
          'vector. Both are reported.',
          '- Protocol: main-table configuration (20 clients, frac 0.5, 10 rounds, dp none), seeds 0-4; normalized test '
          f'scale; std ddof = 1; a run counts as diverged if its final test MAE is non-finite or > {THR:g}.', '']
    md += repro_section(out_root / 'repro')
    recs = load(out_root / 'formal')
    seeds = sorted({k[4] for k in recs})
    rows_csv, per_round = [], []
    md += ['## 2. FR 10 / 50 / 90 %: MAE and RMSE (mean ± std over seeds)', '']
    if not recs:
        md += [f'- no formal records under {out_root / "formal"}', '']
    for ds in DATASETS:
        mx = matrix(ds, set(seeds))
        if not any(k[0] == ds for k in recs):
            continue
        for met in METRICS:
            md += [f'### {DISPLAY[ds]} — {met.upper()}', '', '| method | ' + ' | '.join(FR) + ' |', '|---|---|---|---|']
            ref_e = {sc: stats([mx.get(('fededge', sc, s), {}).get(met) for s in seeds]) for sc in FR}
            md += ['| FedEdge (unchanged, main matrix) | ' + ' | '.join(cell(ref_e[sc]) for sc in FR) + ' |']
            for m, mode in VARIANTS:
                cs = {sc: stats([_f(recs.get((ds, m, mode, sc, s), {}).get('test', {}).get(met)) for s in seeds])
                      for sc in FR}
                for sc in FR:
                    rows_csv.append([ds, m, mode, sc, met, cs[sc]['n'], repr(cs[sc]['mean']), repr(cs[sc]['std'])])
                md += [f'| {NAME[(m, mode)]} (this run) | ' + ' | '.join(cell(cs[sc]) for sc in FR) + ' |']
            ref_a = {sc: stats([mx.get(('fedavg', sc, s), {}).get(met) for s in seeds]) for sc in FR}
            md += ['| FedAvg (main matrix) | ' + ' | '.join(cell(ref_a[sc]) for sc in FR) + ' |', '']
        md += [f'Diverged runs (final MAE non-finite or > {THR:g}) in {DISPLAY[ds]}:', '']
        for m, mode in (('fededge', 'original'),) + VARIANTS:
            parts = []
            for sc in FR:
                if mode == 'original':
                    xs = [mx.get(('fededge', sc, s), {}).get('mae') for s in seeds]
                else:
                    xs = [_f(recs.get((ds, m, mode, sc, s), {}).get('test', {}).get('mae')) for s in seeds]
                bad = [s for s, x in zip(seeds, xs) if x is not None and (not math.isfinite(x) or x > THR)]
                parts.append(f'{sc} {len(bad)}/{len(seeds)}' + (f' (seeds {bad})' if bad else ''))
            md += [f'- {NAME[(m, mode)]}{" (main matrix)" if mode == "original" else ""}: ' + '; '.join(parts)]
        rep = [abs(_f(recs[(ds, 'fedavg', 'original', sc, s)]['test']['mae']) - mx[('fedavg', sc, s)]['mae'])
               for sc in FR for s in seeds if (ds, 'fedavg', 'original', sc, s) in recs and ('fedavg', sc, s) in mx
               and mx[('fedavg', sc, s)]['mae'] is not None]
        md += ['', f'- FedAvg rerun vs main matrix, per-run |test MAE diff| over {len(rep)} runs: '
               + (f'max {max(rep):.3e}, mean {statistics.fmean(rep):.3e}' if rep else 'not available'), '']
    md += ['## 3. Local training per round (FedEdge vs FedAvg, this run)', '',
           'local calls = local_train calls (free-riders never train); local steps = SGD mini-batch steps; times are '
           'CUDA-synchronised wall-clock seconds per round (mean over rounds and seeds).', '',
           '| dataset | method | scenario | local calls / round | local steps / round | local s / round | '
           'round s / round | calls ratio to FedAvg | local-time ratio to FedAvg |', '|---|---|---|---|---|---|---|---|---|']
    for ds in DATASETS:
        for sc in FR:
            agg = {}
            for m, mode in VARIANTS:
                rr = [d for s in seeds for d in (recs.get((ds, m, mode, sc, s)) or {}).get('per_round', [])]
                per_round += [dict(dataset=ds, method=m, mode=mode, scenario=sc, **d) for d in rr]
                if rr:
                    agg[(m, mode)] = {k: statistics.fmean(d[k] for d in rr)
                                      for k in ('local_calls', 'local_steps', 'local_seconds', 'round_seconds')}
            base = agg.get(('fedavg', 'original'))
            for key, a in agg.items():
                rc = f'{a["local_calls"] / base["local_calls"]:.2f}' if base and base['local_calls'] else '-'
                rt = f'{a["local_seconds"] / base["local_seconds"]:.2f}' if base and base['local_seconds'] else '-'
                md += [f'| {DISPLAY[ds]} | {NAME[key]} | {sc} | {a["local_calls"]:.2f} | {a["local_steps"]:.1f} | '
                       f'{a["local_seconds"]:.3f} | {a["round_seconds"]:.3f} | {rc} | {rt} |']
    md += ['']
    (out / 'summary.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    with open(out / 'formal_summary.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['dataset', 'method', 'mode', 'scenario', 'metric', 'n', 'mean', 'std_ddof1'])
        w.writerows(rows_csv)
    with open(out / 'per_round_all.csv', 'w', newline='', encoding='utf-8') as fh:
        keys = ['dataset', 'method', 'mode', 'scenario',
                *sorted(per_round[0].keys() - {'dataset', 'method', 'mode', 'scenario'} if per_round else [])]
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(per_round)
    print('\n'.join(md))
    print(f'-> {out}')
    return out
