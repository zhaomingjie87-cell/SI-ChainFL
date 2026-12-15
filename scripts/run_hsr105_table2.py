#!/usr/bin/env python3
"""HSR-105 Table II / Fig. 10 runner (8 methods x {FR, PA} x {10, 50, 90}% x seeds 0-4 = 240 formal runs).

    python scripts/run_hsr105_table2.py --validate                 # data checks only
    python scripts/run_hsr105_table2.py --dry-run                  # list the formal matrix + what is complete
    python scripts/run_hsr105_table2.py --preflight --device cuda:0   # the 4 short GPU validation runs (2 rounds, 1 epoch)
    python scripts/run_hsr105_table2.py --execute --resume --device cuda:0   # formal matrix (sequential)
    python scripts/run_hsr105_table2.py --summary-only             # Table II CSVs + Fig. 10 PNGs from raw results

Methods / attacks / training use the existing fl.py implementations via hsr105_fl.HSR105FL; data via
hsr105_data.HSR105Data. Formal settings are the config.py paper defaults (100 clients, frac 0.7, 100 rounds,
5 local epochs, SGD lr 0.01, 10 validators). SI-ChainFL uses --si-dp (default local: clip 1.0, sigma/C 8,
delta 1e-5); the other seven methods never read cfg.dp. Every run is a separate output directory; --resume
skips only runs whose result.json passes `complete()`; nothing valid is overwritten without --force.
"""
import argparse
import csv
import gc
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                  # noqa: E402
import torch                                        # noqa: E402

import hsr105_data as hd                             # noqa: E402
from config import get_args                         # noqa: E402

OUT = ROOT / 'results' / 'hsr105_table2'
METHODS = ('fedavg', 'fedprox', 'fededge', 'fedsage', 'p2fms', 'fltrust', 'raga', 'sichainfl')
DISPLAY = dict(fedavg='FedAvg', fedprox='FedProx', fededge='FedEdge', fedsage='FedSage', p2fms='P2FMS',
               fltrust='FLTrust', raga='RAGA', sichainfl='SI-ChainFL')
SCENARIOS = {'fr_0.1': ('fr', 0.1), 'pa_0.1': ('pa', 0.1), 'fr_0.5': ('fr', 0.5), 'pa_0.5': ('pa', 0.5),
             'fr_0.9': ('fr', 0.9), 'pa_0.9': ('pa', 0.9)}
ROW = {'fr_0.1': 'FR10', 'pa_0.1': 'PA10', 'fr_0.5': 'FR50', 'pa_0.5': 'PA50', 'fr_0.9': 'FR90', 'pa_0.9': 'PA90'}
SEEDS = (0, 1, 2, 3, 4)
PREFLIGHT = (('fedavg', 'clean'), ('sichainfl', 'clean'), ('fedavg', 'pa_0.9'), ('sichainfl', 'pa_0.9'))
PREFLIGHT_OVERRIDES = dict(rounds=2, local_epochs=1)
# validated categorical palette (dataviz reference instance, light mode) + per-method markers (identity
# never by color alone)
COLORS = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948')
MARKERS = ('o', 's', '^', 'v', 'D', 'P', 'X', '*')


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    for flag in ('--validate', '--dry-run', '--preflight', '--execute', '--summary-only'):
        mode.add_argument(flag, action='store_true')
    p.add_argument('--resume', action='store_true', help='skip valid completed runs (required with --execute)')
    p.add_argument('--force', action='store_true', help='re-run even if a valid result exists')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--si-dp', choices=('local', 'none'), default='local',
                   help='SI-ChainFL DP: local = clip 1.0 + Gaussian sigma/C 8 (paper); none = clip only')
    p.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    p.add_argument('--scenarios', nargs='+', choices=tuple(SCENARIOS), default=list(SCENARIOS))
    p.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    p.add_argument('--data-dir', default='data')
    p.add_argument('--out', type=Path, default=OUT)
    args = p.parse_args(argv)
    if args.execute and not args.resume:
        p.error('--execute requires --resume (only valid completed runs are skipped)')
    return args


# ---------------------------------------------------------------- configuration / identity
def dataset_identity(data_dir):
    sha = {k: hd.sha256(v) for k, v in hd.paths(data_dir).items() if k != 'adjacency_norm'}
    return dict(name='hsr105_chengdu_east_2023_2024', nodes=hd.N_NODES, days=hd.N_DAYS, window=hd.WINDOW,
                split=list(hd.SPLIT), split_rule='chronological over target days', files_sha256=sha)


def build_cfg(args, method, scenario, seed, preflight=False):
    attack, frac = ('none', 0.0) if scenario == 'clean' else SCENARIOS[scenario]
    cfg = get_args(['--dataset', 'hsr', '--model', 'stgcn', '--device', args.device, '--data_dir', args.data_dir])
    cfg.method, cfg.attack, cfg.mal_frac, cfg.seed = method, attack, frac, seed
    cfg.dp = args.si_dp if method == 'sichainfl' else 'none'          # baselines never read cfg.dp
    cfg.hsr_csv = str(hd.paths(args.data_dir)['flow'])
    if preflight:
        for k, v in PREFLIGHT_OVERRIDES.items():
            setattr(cfg, k, v)
    return cfg


def run_dir(args, method, scenario, seed, preflight=False):
    return args.out / ('preflight' if preflight else 'raw') / method / scenario / f'seed_{seed}'


def run_id(method, scenario, seed, preflight=False):
    return f"{'preflight__' if preflight else ''}{method}__{scenario}__seed{seed}"


def complete(directory, method, scenario, seed, rounds, identity):
    """Valid only if result.json parses and matches the expected run exactly; never raises."""
    try:
        r = json.loads((directory / 'result.json').read_text(encoding='utf-8'))
        attack, frac = ('none', 0.0) if scenario == 'clean' else SCENARIOS[scenario]
        final = r['final']
        ok = (r.get('completed') is True and r['method'] == method and r['attack'] == attack
              and math.isclose(r['malicious_fraction'], frac) and r['seed'] == seed
              and r['rounds_completed'] == rounds and r['history'][-1]['round'] == rounds
              and r['dataset_identity'] == identity and math.isfinite(final['test_mae']))
        return r if ok else None
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def environment():
    info = dict(python=sys.version.split()[0], platform=platform.platform(), torch=torch.__version__,
                cuda=torch.version.cuda, cuda_available=torch.cuda.is_available())
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        info.update(gpu=prop.name, vram_gib=round(prop.total_memory / 2 ** 30, 2))
    try:
        info['git_commit'] = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                                            text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        info['git_commit'] = None
    return info


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- one run
def jsonable(value):
    """numpy scalars/arrays -> Python (json.dumps default)."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=jsonable), encoding='utf-8')
    tmp.replace(path)                                                    # atomic: no partial result.json


def hms(seconds):
    seconds = int(max(0, seconds))
    days, rest = divmod(seconds, 86400)
    text = f'{rest // 3600:d}:{rest % 3600 // 60:02d}:{rest % 60:02d}'
    return f'{days}d {text}' if days else text


def label(scenario):
    return 'clean' if scenario == 'clean' else ROW[scenario]


class LogPrint:
    """log_print(message): print to the console with flush=True AND append the same line to the current run
    log (and to logs/matrix_progress.log when set). raw() writes only to the run log (JSON round records)."""

    def __init__(s, matrix_log=None):
        s.matrix_log, s.run_log = matrix_log, None

    def _append(s, path, text):
        with path.open('a', encoding='utf-8') as handle:
            handle.write(text)

    def __call__(s, message):
        print(message, flush=True)
        for path in (s.run_log, s.matrix_log):
            if path is not None:
                s._append(path, message + '\n')

    def raw(s, text):
        if s.run_log is not None:
            s._append(s.run_log, text + '\n')


def execute_one(args, method, scenario, seed, identity, preflight=False, log_print=None, tag=None):
    from hsr105_fl import HSR105FL
    log_print = log_print or LogPrint()
    cfg = build_cfg(args, method, scenario, seed, preflight)
    directory, rid = run_dir(args, method, scenario, seed, preflight), run_id(method, scenario, seed, preflight)
    tag = tag or rid
    resolved = dict(vars(cfg), dataset_identity=identity, run_id=rid, preflight=preflight)
    write_json(args.out / 'configs' / f'{rid}.json', resolved)
    log_path = args.out / 'logs' / f'{rid}.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_print.run_log = log_path
    log_print.raw(f'\n=== {datetime.now(timezone.utc).isoformat(timespec="seconds")} {rid}')
    log_print('=' * 60)
    log_print(f'[{tag.replace("Run", "RUN")}]')
    log_print(f'Method: {DISPLAY[method]}')
    log_print(f"Attack: {cfg.attack.upper() if cfg.attack != 'none' else 'none (clean)'}")
    log_print(f'Malicious fraction: {cfg.mal_frac:g}')
    log_print(f'Seed: {seed}')
    log_print(f'Device: {cfg.device}')
    log_print(f'Rounds: {cfg.rounds} | local_epochs: {cfg.local_epochs}' + (f' | DP: {cfg.dp}' if method == 'sichainfl' else ''))
    log_print(f"Start time: {datetime.now().isoformat(sep=' ', timespec='seconds')}")
    log_print('=' * 60)
    seed_everything(seed)
    dev = torch.device(cfg.device)
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    started = time.perf_counter()

    def emit(rec):
        elapsed = time.perf_counter() - started
        per_round = elapsed / rec['round']                              # build + rounds so far, simple average
        loss = 'n/a' if rec['train_loss'] is None else f"{rec['train_loss']:.4f}"
        # MAE is evaluated on the test split after EVERY round (eval_every = 1), so it is never a cached value
        line = (f"[{tag}] Round {rec['round']}/{cfg.rounds} | MAE={rec['test_mae']:.6f} | train_loss={loss} | "
                f"elapsed={hms(elapsed)} | ETA={hms(per_round * (cfg.rounds - rec['round']))}")
        if 'si' in rec:                                                  # concise SI-ChainFL diagnostics
            phi = rec['si']['shapley_phi']
            line += (f" | accepted_clients={rec.get('n_admit')} (malicious {rec.get('mal_admit')}) | "
                     f"malicious_weight={rec['malicious_weight']:.3f} | mean_shapley={sum(phi) / max(1, len(phi)):.4g}")
        log_print(line)
        log_print.raw(json.dumps(rec, ensure_ascii=False, default=jsonable))
    try:
        experiment = HSR105FL(cfg)
        build_seconds = time.perf_counter() - started
        shapes = dict(nodes=int(experiment.d.num_nodes), input_features=int(experiment.d.F),
                      window=int(experiment.d.w), ego_nodes=int(experiment.d.k1),
                      samples={k: int(v) for k, v in experiment.d.n.items()},
                      client_sample_counts=experiment.n_i.astype(int).tolist(),
                      model_parameters=int(experiment.theta.numel()))
        x, _ = experiment.d.get('train', np.arange(2))
        shapes['input_tensor_example'] = list(x[0].shape)              # (B, w, k+1, F)
        history = experiment.run_logged(log=emit)
    except Exception as error:                                         # preserved failure log, no result.json
        log_print.raw(traceback.format_exc())
        write_json(directory / 'failure.json', dict(run_id=rid, error=f'{type(error).__name__}: {error}',
                                                    traceback=traceback.format_exc(),
                                                    at=datetime.now(timezone.utc).isoformat(timespec='seconds')))
        log_print(f'[ERROR] {tag} {rid}: {type(error).__name__}: {error} '
                  f'(partial log kept: {log_path}; failure.json written; no result.json)')
        log_print.run_log = None
        gc.collect()
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
        return None
    seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else None
    final = {k: v for k, v in history[-1].items() if k.startswith('test_')}
    result = dict(completed=True, run_id=rid, method=method, display_name=DISPLAY[method],
                  attack=cfg.attack, malicious_fraction=cfg.mal_frac, scenario=scenario, seed=seed,
                  preflight=preflight, rounds_completed=len(history), malicious_clients=sorted(experiment.mal),
                  dataset_identity=identity, resolved_config=resolved, shapes=shapes, final=final,
                  history=history, runtime_seconds=seconds, build_seconds=build_seconds,
                  seconds_per_round=float(np.mean([h['seconds'] for h in history])),
                  peak_cuda_memory_mib=peak, dp_epsilon=experiment.eps if cfg.dp == 'local' else None,
                  any_nonfinite=not all(h['theta_finite'] for h in history), environment=environment(),
                  finished_at=datetime.now(timezone.utc).isoformat(timespec='seconds'))
    fields = ('round', 'seconds', 'train_loss', 'train_loss_honest', 'train_loss_malicious', 'val_mse', 'test_mae',
              'test_rmse', 'test_acc', 'test_auprc', 'malicious_weight', 'fedavg_malicious_weight', 'n_admit',
              'mal_admit')
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'rounds.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(history)
    write_json(directory / 'result.json', result)
    (directory / 'failure.json').unlink(missing_ok=True)
    del experiment
    gc.collect()
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    log_print(f"[COMPLETE] {rid} test_mae={final['test_mae']:.6f} {seconds:.1f}s "
              f"({result['seconds_per_round']:.1f}s/round) peak={'n/a' if peak is None else f'{peak:.0f}MiB'}")
    log_print.run_log = None
    return result


# ---------------------------------------------------------------- modes
def require_cuda(args):
    env = environment()
    print('ENVIRONMENT:', json.dumps(env, ensure_ascii=False))
    if str(args.device).startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit(f'CUDA unavailable for --device {args.device}; no CPU fallback')
    return env


def validate(args):
    info = hd.validate(args.data_dir)
    print('HSR-105 DATA VALIDATION: PASS')
    for key in ('flow_range', 'flow_rows', 'nodes', 'station_order_len', 'flow_all_zero_days', 'weather_missing',
                'metadata_source_type', 'adjacency_shape', 'adjacency_symmetric', 'adjacency_diagonal',
                'adjacency_offdiag_nonzero_per_row', 'weather_source'):
        print(f'  {key}: {info[key]}')
    split = hd.chronological_split(hd.N_DAYS)
    dates = hd.load(args.data_dir)['dates']
    for k, v in split.items():
        print(f'  {k}: {len(v)} target days {dates[v[0]]}..{dates[v[-1]]}')
    return info


def formal_runs(args):
    return [(m, s, k) for m in args.methods for s in args.scenarios for k in args.seeds]


def dry_run(args):
    identity = dataset_identity(args.data_dir)
    rows = formal_runs(args)
    done = sum(complete(run_dir(args, m, s, k), m, s, k, 100, identity) is not None for m, s, k in rows)
    print(f'formal matrix: {len(args.methods)} methods x {len(args.scenarios)} scenarios x {len(args.seeds)} seeds '
          f'= {len(rows)} runs; complete {done}; to run {len(rows) - done}')
    cfg = build_cfg(args, 'sichainfl', 'pa_0.9', 0)
    print('formal settings:', {k: getattr(cfg, k) for k in ('rounds', 'local_epochs', 'n_clients', 'frac', 'lr', 'batch',
                                                         'n_validators', 'clip', 'noise_mult', 'dp_delta', 'amp')},
          '| SI-ChainFL dp =', cfg.dp)


def preflight(args):
    require_cuda(args)
    validate(args)
    identity = dataset_identity(args.data_dir)
    results = []
    for method, scenario in PREFLIGHT:
        directory = run_dir(args, method, scenario, 0, True)
        if not args.force and complete(directory, method, scenario, 0, PREFLIGHT_OVERRIDES['rounds'], identity):
            print(f'[SKIP VALID] preflight {method} {scenario}')
            results.append(json.loads((directory / 'result.json').read_text(encoding='utf-8')))
            continue
        results.append(execute_one(args, method, scenario, 0, identity, preflight=True))
    report = preflight_report(results)
    write_json(args.out / 'preflight' / 'preflight_report.json', report)
    print(json.dumps(report, indent=1, ensure_ascii=False, default=jsonable))


def preflight_report(results):
    rows = []
    for r in results:
        if r is None:
            rows.append(dict(completed=False))
            continue
        h = r['history']
        row = dict(run=r['run_id'], completed=True, test_mae=r['final']['test_mae'], runtime_s=round(r['runtime_seconds'], 1),
                   build_s=round(r['build_seconds'], 1), s_per_round=round(r['seconds_per_round'], 1),
                   peak_cuda_mib=round(r['peak_cuda_memory_mib'] or 0, 1), nonfinite=r['any_nonfinite'],
                   shapes=r['shapes'], malicious_clients=r['malicious_clients'],
                   per_round=[{k: x.get(k) for k in ('round', 'test_mae', 'val_mse', 'train_loss', 'train_loss_honest',
                                                     'train_loss_malicious', 'cos_to_honest_mean_honest',
                                                     'cos_to_honest_mean_malicious', 'malicious_weight',
                                                     'fedavg_malicious_weight', 'n_admit', 'mal_admit')} for x in h])
        if 'si' in h[-1]:
            si = h[-1]['si']
            row['si_last_round'] = dict(admitted=si['admitted'], clip=si['clip'], dp=si['dp'], noise_mult=si['noise_mult'],
                                        weights_nonzero=sum(w > 0 for w in si['weights']),
                                        weight_max=max(si['weights']), weight_min=min(si['weights']))
        rows.append(row)
    return dict(runs=rows, at=datetime.now(timezone.utc).isoformat(timespec='seconds'))


def execute(args):
    require_cuda(args)
    validate(args)
    identity = dataset_identity(args.data_dir)
    write_protocol(args, identity)
    rows = formal_runs(args)
    total = len(rows)
    log_print = LogPrint(args.out / 'logs' / 'matrix_progress.log')
    log_print(f"\n##### formal matrix start {datetime.now().isoformat(sep=' ', timespec='seconds')}: {total} runs "
              f"(SI-ChainFL dp={args.si_dp}) #####")
    matrix_started, durations, finished, failed = time.perf_counter(), [], 0, []
    for j, (m, s, k) in enumerate(rows, 1):
        if not args.force and complete(run_dir(args, m, s, k), m, s, k, 100, identity) is not None:
            finished += 1
            log_print(f'[SKIP {j}/{total}] {DISPLAY[m]} {label(s)} seed={k} already complete')
            continue
        run_started = time.perf_counter()
        result = execute_one(args, m, s, k, identity, log_print=log_print, tag=f'Run {j}/{total}')
        if result is None:
            failed.append(f'{m} {label(s)} seed={k}')
            log_print(f'[ERROR {j}/{total}] {DISPLAY[m]} {label(s)} seed={k} failed; continuing with the next run '
                      '(it stays incomplete and is retried by the next --resume)')
            continue
        finished += 1
        durations.append(time.perf_counter() - run_started)
        to_run = total - j                                   # later runs may still turn out to be complete
        log_print(f'[DONE {j}/{total}]')
        log_print(f'Method={DISPLAY[m]}')
        log_print(f'Attack={label(s)}')
        log_print(f'Seed={k}')
        log_print(f"Final MAE={result['final']['test_mae']:.6f}")
        log_print(f'Run time={hms(durations[-1])}')
        log_print(f'Overall elapsed={hms(time.perf_counter() - matrix_started)}')
        log_print(f'Estimated remaining time={hms(statistics.mean(durations) * to_run)} '
                  f'(average of {len(durations)} run(s) this session x {to_run} remaining)')
        log_print(f'Overall progress: {finished} / {total} completed ({100 * finished / total:.1f}%)')
    log_print(f"##### formal matrix pass finished {datetime.now().isoformat(sep=' ', timespec='seconds')}: "
              f"{finished}/{total} complete, failed this pass: {failed or 'none'} #####")
    summarize(args)


# ---------------------------------------------------------------- summary / figures
def collect(args):
    identity = dataset_identity(args.data_dir)
    cells = {}
    for m in METHODS:
        for s in SCENARIOS:
            for k in SEEDS:
                r = complete(run_dir(args, m, s, k), m, s, k, 100, identity)
                if r is not None:
                    cells[m, s, k] = r['final']['test_mae']
    return cells


def summarize(args):
    cells = collect(args)
    out = args.out / 'summaries'
    out.mkdir(parents=True, exist_ok=True)
    header = ['scenario', *[DISPLAY[m] for m in METHODS]]
    table, seed0, source = [], [], []
    for s in SCENARIOS:
        row, row0 = [ROW[s]], [ROW[s]]
        for m in METHODS:
            vals = [cells[m, s, k] for k in SEEDS if (m, s, k) in cells]
            if len(vals) >= 2:
                row.append(f'{statistics.mean(vals):.4f} ± {statistics.stdev(vals):.4f}' + ('' if len(vals) == 5 else f' (n={len(vals)})'))
            else:
                row.append(f'{vals[0]:.4f} (n=1)' if vals else 'n/a')
            row0.append(f'{cells[m, s, 0]:.4f}' if (m, s, 0) in cells else 'n/a')
            source.append(dict(attack=SCENARIOS[s][0], malicious_pct=int(SCENARIOS[s][1] * 100), method=DISPLAY[m],
                               n=len(vals), mae_mean=statistics.mean(vals) if vals else '',
                               mae_std=statistics.stdev(vals) if len(vals) > 1 else ''))
        table.append(row)
        seed0.append(row0)
    for name, rows in (('table2_hsr105_mae.csv', table), ('table2_hsr105_mae_seed0.csv', seed0)):
        with (out / name).open('w', newline='', encoding='utf-8-sig') as handle:
            w = csv.writer(handle)
            w.writerow(header)
            w.writerows(rows)
    fig_dir = args.out / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    with (fig_dir / 'hsr105_fig10_source.csv').open('w', newline='', encoding='utf-8') as handle:
        w = csv.DictWriter(handle, fieldnames=list(source[0]))
        w.writeheader()
        w.writerows(source)
    print(f'complete runs: {len(cells)}/{len(METHODS) * len(SCENARIOS) * len(SEEDS)}')
    for row in [header, *table]:
        print(' | '.join(row))
    plot(source, fig_dir)


def plot(source, fig_dir):
    try:
        import matplotlib
    except ImportError:
        print(f'matplotlib not installed: figures skipped (source data in {fig_dir}); '
              'install it and re-run --summary-only')
        return
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for attack, name in (('fr', 'hsr105_fr_mae.png'), ('pa', 'hsr105_pa_mae.png')):
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=160)
        fig.patch.set_facecolor('#fcfcfb'); ax.set_facecolor('#fcfcfb')
        drawn = 0
        for j, m in enumerate(METHODS):
            pts = sorted((r['malicious_pct'], r['mae_mean'], r['mae_std'] or 0.) for r in source
                         if r['attack'] == attack and r['method'] == DISPLAY[m] and r['mae_mean'] != '')
            if not pts:
                continue
            x, y, e = zip(*pts)
            ax.errorbar(x, y, yerr=e, color=COLORS[j], marker=MARKERS[j], markersize=6, linewidth=2, capsize=3,
                        elinewidth=1, label=DISPLAY[m])
            drawn += 1
        ax.set_xticks([10, 50, 90]); ax.set_xticklabels(['10%', '50%', '90%'])
        ax.set_xlabel('Malicious clients', color='#52514e'); ax.set_ylabel('MAE (normalized)', color='#52514e')
        ax.set_title(f"HSR-105, {'free-rider (FR)' if attack == 'fr' else 'poisoning (PA)'} attack: "
                     'mean ± std over 5 seeds', color='#0b0b0b', fontsize=10)
        ax.grid(axis='y', color='#e5e4df', linewidth=0.8); ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color('#c3c2b7')
        ax.tick_params(colors='#52514e')
        if drawn:
            ax.legend(frameon=False, fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(fig_dir / name)
        plt.close(fig)
    print(f'figures -> {fig_dir}')


def write_protocol(args, identity):
    env = environment()
    L = hd.load(args.data_dir)
    cfg = build_cfg(args, 'sichainfl', 'pa_0.9', 0)
    split = {k: f'{len(v)} target days {L["dates"][v[0]]}..{L["dates"][v[-1]]}' for k, v in L['split'].items()}
    sha = '\n'.join(f'| {k} | `{hd.FILES[k]}` | `{v}` |' for k, v in identity['files_sha256'].items())
    text = f"""# HSR-105 Table II / Fig. 10 protocol

Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} by `scripts/run_hsr105_table2.py`.

## Data
| role | file | SHA256 |
|---|---|---|
{sha}

- Date range: {hd.START}..{hd.END} ({hd.N_DAYS} daily observations); nodes = {hd.N_NODES} (derived from the flow file).
- **The passenger-flow data after 2023-03-31 are calendar-aware semi-synthetic values** (metadata source_type counts: {hd.validate(args.data_dir)['metadata_source_type']}).
- **The graph is a correlation-based proxy graph built only from the observed 2023-01-01 through 2023-03-31 segment** (Pearson, negatives clipped, top-4 symmetrized, self-loop 1); it is not a physical railway graph and is not recomputed here.
- **The weather data are historical/reanalysis weather as encoded by the weather CSV metadata**: {', '.join(sorted(set(pd_unique_sources(args.data_dir))))}; one regional daily vector (Chengdu East station area) broadcast to all nodes.

## Task and preprocessing (existing GraphData pipeline)
- Input: history window w = {hd.WINDOW} days; prediction horizon = 1 day (next-day flow + surge probability).
- Sample = (center station, target day); ego subgraph = center + 4 strongest neighbours from the proxy graph.
- Adjacency: raw `{hd.FILES['adjacency']}`; GraphData normalizes each ego subgraph as D^-1/2 (A+I) D^-1/2 (A has self-loop 1); `{hd.FILES['adjacency_norm']}` is NOT used (no double normalization).
- Split: chronological 70/15/15 over target days: {split}.
- Flow normalization: per-node min-max with TRAIN target days only (existing rule). Missing-day rule: all-zero day -> interpolation (none in this file).
- MAE scale: normalized (min-max) space, as in the existing GraphData.metrics.
- Regional input features ({len(L['regional_features'])}): {', '.join(L['regional_features'])}. Weather min-max with TRAIN target days only; wind direction as sin/cos; weather is never a target. Calendar flags from the metadata file.

## Federated setting and methods
- Methods: {', '.join(DISPLAY[m] for m in METHODS)} (existing fl.py implementations; `sichainfl` = SI-ChainFL).
- rounds {cfg.rounds}, local epochs {cfg.local_epochs}, n_clients {cfg.n_clients}, participation {cfg.frac}, SGD lr {cfg.lr}, batch {cfg.batch}, n_validators {cfg.n_validators}, AMP {cfg.amp}.
- SI-ChainFL DP: `{cfg.dp}` (clip C {cfg.clip}, sigma/C {cfg.noise_mult}, delta {cfg.dp_delta}); baselines run without DP (they never read cfg.dp).
- Clients: stations randomly grouped with log-normal group sizes (existing GraphData rule).

## Attacks (existing fl.py)
- FR (free-rider): a malicious client does not train and submits the previous global update (`last_global`).
- PA (poisoning): a malicious client trains on flipped labels: normalized flow y -> 1 - y and surge label s -> 1 - s.
- Malicious identities: `rng.choice(n_clients, round(frac * n_clients))` drawn right after data loading from the
  seed's single NumPy stream, before any method-specific draw -> identical across methods for a given
  seed / fraction (FR and PA share them too). Separate RNG streams for training / partition / attack /
  evaluation are not supported by fl.py (one stream per seed).
- Fractions {{0.1, 0.5, 0.9}}; seeds {list(SEEDS)}; Python / NumPy / torch CPU / CUDA seeded per run.

## Environment
{json.dumps(env, ensure_ascii=False)}
"""
    (args.out / 'PROTOCOL.md').parent.mkdir(parents=True, exist_ok=True)
    (args.out / 'PROTOCOL.md').write_text(text, encoding='utf-8')


def pd_unique_sources(data_dir):
    import pandas as pd
    return pd.read_csv(hd.paths(data_dir)['weather'])['weather_source'].dropna().unique().tolist()


def main(argv=None):
    args = arguments(argv)
    for stream in (sys.stdout, sys.stderr):              # line-buffered even when redirected (also use python -u)
        try:
            stream.reconfigure(line_buffering=True, encoding='utf-8', errors='replace')
        except (AttributeError, ValueError):
            pass
    import os
    os.chdir(ROOT)                                   # data/ and results/ are relative to the repository root
    if args.validate:
        validate(args)
    elif args.dry_run:
        dry_run(args)
    elif args.preflight:
        preflight(args)
        write_protocol(args, dataset_identity(args.data_dir))
    elif args.execute:
        execute(args)
    else:
        summarize(args)


if __name__ == '__main__':
    main()
