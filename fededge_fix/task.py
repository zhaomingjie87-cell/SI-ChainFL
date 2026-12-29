"""One run per process (GPU only; never falls back to CPU).

  python -m fededge_fix.task --dataset hsr|pems03 --method fededge|fedavg --mode original|first|split
                             --scenario S --seed K --out DIR [--rounds R] [--fingerprint F]
      -> DIR/record.json, DIR/round_metrics.csv (test metrics per round), DIR/per_round.csv (update norms, timing)
Configuration = the unchanged main-table configuration of that baseline (PEMS03: mean_candidate_baselines.world,
HSR-105: hsr_taskgate_matrix.world; 20 clients, frac 0.5, 10 rounds, dp none); only cfg.fededge_fr_mode is added.
Failures write DIR/error.json (never hidden).
"""
import argparse
import csv
import json
import platform
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARTIFACT_DIR = {'pems03': 'rare_event_artifacts', 'hsr': 'rare_event_artifacts_hsr_matched'}
PER_ROUND = ('round', 'n_selected', 'n_fr_selected', 'fr_weight_share', 'fr_coef_expected', 'update_norm',
             'prev_update_norm', 'norm_ratio', 'proj_coef', 'local_calls', 'local_steps', 'local_seconds',
             'round_seconds', 'finite')


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=lambda v: v.item() if hasattr(v, 'item') else str(v)))
    tmp.replace(path)


def train_cfg(a, work):
    if a.dataset == 'hsr':
        from hsr_taskgate_matrix import world as HW
        cfg = HW.train_cfg(a, a.method, a.scenario, a.seed, work, a.rounds)
    else:
        from mean_candidate_baselines import world as MB
        cfg = MB.train_cfg(a, a.method, a.scenario, a.seed, work, a.rounds)
    if cfg.method != a.method:
        raise RuntimeError(f'config method {cfg.method}, expected {a.method}')
    if cfg.dp != 'none':
        raise RuntimeError(f'main-table protocol has dp none, got {cfg.dp}')
    cfg.fededge_fr_mode = a.mode
    return cfg


def construct(dataset, cfg):
    if dataset == 'hsr':
        from incentive_hsr.world import hsr_world
        ctx = hsr_world()
    else:
        ctx = nullcontext()
    with ctx:
        from fededge_fix.method import FedEdgeFixFL
        return FedEdgeFixFL(cfg)


def main():
    from hsr_taskgate_matrix.world import SCENARIOS, world_identity
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=tuple(ARTIFACT_DIR))
    ap.add_argument('--method', required=True, choices=('fededge', 'fedavg'))
    ap.add_argument('--mode', required=True, choices=('original', 'first', 'split'))
    ap.add_argument('--scenario', required=True, choices=list(SCENARIOS))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--rounds', type=int, default=None, help='None = accepted protocol (10 rounds)')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--data-dir', dest='data_dir', default='data')
    ap.add_argument('--fingerprint', default='')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.artifact_dir = ARTIFACT_DIR[a.dataset]
    if a.method == 'fedavg' and a.mode != 'original':
        raise SystemExit('FedAvg runs only with --mode original')

    import torch
    import run_rare_event_baseline_comparison as clean
    if not a.device.startswith('cuda'):
        raise SystemExit('GPU only (no CPU training)')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA not available; refusing to fall back to CPU')
    started = time.strftime('%Y-%m-%dT%H:%M:%S')
    t0 = time.perf_counter()
    cfg = train_cfg(a, a.out / 'work')
    exp = construct(a.dataset, cfg)
    ident = world_identity(exp)
    attack, ratio = SCENARIOS[a.scenario]
    if len(ident['malicious']) != round(ratio * cfg.n_clients):
        raise RuntimeError(f'{len(ident["malicious"])} malicious clients, expected {round(ratio * cfg.n_clients)}')
    label = f'{a.dataset} {a.method}/{a.mode} {a.scenario} seed {a.seed}'

    def log(row):
        d = exp.ff_rounds[-1] if exp.ff_rounds else {}
        r = d.get('norm_ratio')
        print(f"[{label}] round {row.get('round')} test mae {row.get('mae'):.6g}  |Delta| {d.get('update_norm', 0):.4g}"
              f"  ratio {'-' if r is None else format(r, '.3f')}  proj {d.get('proj_coef')}"
              f"  expected FR coef {d.get('fr_coef_expected', 0):.3f}  local calls {d.get('local_calls')}"
              f"  local {d.get('local_seconds', 0):.2f}s / round {d.get('round_seconds', 0):.2f}s", flush=True)

    result = exp.run(log=log)
    hist = result['history']
    with open(a.out / 'round_metrics.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['round', *clean.METRICS])
        w.writeheader()
        w.writerows({'round': h.get('round'), **{k: h.get(k) for k in clean.METRICS}} for h in hist)
    with open(a.out / 'per_round.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(PER_ROUND))
        w.writeheader()
        w.writerows({k: r.get(k) for k in PER_ROUND} for r in exp.ff_rounds)
    env = dict(python=sys.version.split()[0], torch=torch.__version__, device=torch.cuda.get_device_name(0),
               platform=platform.platform())
    write_json(a.out / 'record.json', dict(
        status='ok', phase='fededge_fix', dataset=a.dataset, method=a.method, mode=a.mode, scenario=a.scenario,
        attack=attack, mal_frac=ratio, seed=a.seed, rounds=cfg.rounds, n_rounds_logged=len(hist),
        n_clients=cfg.n_clients, frac=cfg.frac, dp=cfg.dp, edge_iters=cfg.edge_iters, n_edges=cfg.n_edges,
        local_epochs=cfg.local_epochs, lr=cfg.lr, batch=cfg.batch, server_lr=cfg.server_lr,
        test={k: result['final'].get(k) for k in clean.METRICS}, per_round=exp.ff_rounds, world=ident,
        fingerprint=a.fingerprint, started=started, seconds=time.perf_counter() - t0, environment=env,
        argv=sys.argv[1:]))
    print(f"[DONE] {label}: test mae {result['final'].get('mae')}", flush=True)


if __name__ == '__main__':
    try:
        main()
    except SystemExit as error:
        if error.code not in (0, None) and '--out' in sys.argv:
            write_json(Path(sys.argv[sys.argv.index('--out') + 1]) / 'error.json',
                       dict(status='error', error=f'SystemExit: {error.code}', argv=sys.argv[1:]))
        raise
    except BaseException as error:
        if '--out' in sys.argv:
            write_json(Path(sys.argv[sys.argv.index('--out') + 1]) / 'error.json',
                       dict(status='error', error=f'{type(error).__name__}: {error}',
                            traceback=traceback.format_exc(), argv=sys.argv[1:]))
        traceback.print_exc()
        sys.exit(1)
