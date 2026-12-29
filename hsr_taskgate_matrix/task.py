"""One task per process.
  python -m hsr_taskgate_matrix.task calibrate --seed K --out DIR            -> DIR/calibration.json (rho0)
  python -m hsr_taskgate_matrix.task train --method M --scenario S --seed K --out DIR [--rho0-file F]
                                                                             -> DIR/record.json, DIR/round_metrics.csv
Failures write DIR/error.json (never hidden)."""
import argparse
import csv
import json
import platform
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=lambda v: v.item() if hasattr(v, 'item') else str(v)))
    tmp.replace(path)


def _log(tag):
    def log(row):
        mae = row.get('mae') if isinstance(row, dict) else None
        print(f'[{tag}] round {row.get("round")} mae {mae:.6g}' if isinstance(mae, float) else f'[{tag}] {row}',
              flush=True)
    return log


def env():
    import numpy as np
    import torch
    return dict(python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__,
                device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                platform=platform.platform())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=('calibrate', 'train'))
    ap.add_argument('--method', default=None)
    ap.add_argument('--scenario', default='clean')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--rounds', type=int, default=None, help='None = accepted protocol')
    ap.add_argument('--rho0-file', dest='rho0_file', type=Path, default=None)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--data-dir', dest='data_dir', default='data')
    ap.add_argument('--artifact-dir', dest='artifact_dir', default='rare_event_artifacts_hsr_matched')
    ap.add_argument('--fingerprint', default='')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()

    import torch
    import run_rare_event_baseline_comparison as clean
    from hsr_taskgate_matrix import world as W
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit('CUDA not available; refusing to fall back to CPU')
    work = a.out / 'work'
    started = time.strftime('%Y-%m-%dT%H:%M:%S')
    t0 = time.perf_counter()

    if a.kind == 'calibrate':
        cfg = W.calibration_cfg(a, a.seed, work, a.rounds)
        exp = W.construct('sichainfl', cfg, calibration=True)
        ident = W.world_identity(exp)
        result = exp.run(log=_log(f'rho0 calibration seed {a.seed}'))
        rho0 = float(result['rho0_final'])
        if not 0 <= rho0 < 1:
            raise RuntimeError(f'invalid rho0 {rho0}')
        write_json(a.out / 'calibration.json', dict(
            status='ok', seed=a.seed, rho0=rho0, rounds=cfg.rounds, observations=result.get('rho0_observations'),
            world=ident, fingerprint=a.fingerprint, started=started, seconds=time.perf_counter() - t0,
            environment=env(), argv=sys.argv[1:]))
        print(f'[DONE] calibration seed {a.seed}: rho0 {rho0:.6g}', flush=True)
        return

    if a.method not in W.METHODS or a.scenario not in W.SCENARIOS:
        raise SystemExit(f'unknown method / scenario {a.method} / {a.scenario}')
    rho0 = None
    if a.method == W.GATE:
        cal = json.loads(a.rho0_file.read_text())
        if cal.get('status') != 'ok' or cal.get('seed') != a.seed or cal.get('fingerprint') != a.fingerprint:
            raise RuntimeError(f'{a.rho0_file}: calibration of another seed / protocol')
        rho0 = cal['rho0']
    cfg = W.train_cfg(a, a.method, a.scenario, a.seed, work, a.rounds, rho0)
    exp = W.construct(a.method, cfg)
    ident = W.world_identity(exp)
    attack, ratio = W.SCENARIOS[a.scenario]
    if len(ident['malicious']) != round(ratio * cfg.n_clients):
        raise RuntimeError(f'{len(ident["malicious"])} malicious clients, expected {round(ratio * cfg.n_clients)}')
    result = exp.run(log=_log(f'{a.method} {a.scenario} seed {a.seed}'))
    hist = result['history']
    rows = [{'round': h.get('round'), **{k: h.get(k) for k in clean.METRICS}} for h in hist]
    with open(a.out / 'round_metrics.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['round', *clean.METRICS])
        w.writeheader()
        w.writerows(rows)
    write_json(a.out / 'record.json', dict(
        status='ok', method=a.method, display=W.DISPLAY[a.method], scenario=a.scenario, attack=attack,
        mal_frac=ratio, seed=a.seed, rounds=cfg.rounds, n_clients=cfg.n_clients, frac=cfg.frac, rho0=rho0,
        final={k: result['final'].get(k) for k in clean.METRICS}, world=ident, fingerprint=a.fingerprint,
        started=started, seconds=time.perf_counter() - t0, environment=env(), argv=sys.argv[1:]))
    print(f"[DONE] {a.method} {a.scenario} seed {a.seed}: test mae {result['final'].get('mae')}", flush=True)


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
