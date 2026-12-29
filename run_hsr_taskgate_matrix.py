#!/usr/bin/env python3
"""HSR-105 robustness matrix in the PEMS03 rare-event pipeline: 7 baselines + SI-ChainFL (TaskGate).
See hsr_taskgate_matrix/README.md.

    python run_hsr_taskgate_matrix.py plan
    python run_hsr_taskgate_matrix.py check                     # CPU: build seed-0 worlds (no training), event report
    python run_hsr_taskgate_matrix.py smoke  --device cuda:0    # seed 0, clean + pa_0.90, all 8 methods, 2 rounds
    python run_hsr_taskgate_matrix.py formal --device cuda:0 [--resume] [--retry-failed] [--run-id formal]
                                             [--scenarios ...] [--methods ...] [--seeds 0 1 2 3 4]
    python run_hsr_taskgate_matrix.py summarize results/hsr_taskgate_matrix/<run>
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'hsr_taskgate_matrix'
CODE = ['run_hsr_taskgate_matrix.py', 'hsr_taskgate_matrix/world.py', 'hsr_taskgate_matrix/task.py',
        'incentive_hsr/world.py', 'incentive_hsr_matched/world.py', 'hsr105_data.py', 'controlled_contribution.py',
        'run_rare_event_baseline_comparison.py', 'run_rare_event_attack_baseline_comparison.py',
        'run_pems03_rare_events.py', 'config.py', 'data.py', 'models.py', 'fl.py', 'chain.py', 'shapley.py',
        'rare_event_data.py', 'rare_event_experiment.py', 'rare_event_calibration.py', 'predictable_rare_utility.py',
        'trust_anchored_sichainfl.py', 'fair_efficiency/methods.py']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def protocol(a, kind, rounds):
    import hsr105_data as hd
    code = {f: sha(ROOT / f) for f in CODE if (ROOT / f).is_file()}
    data = {k: sha(p) for k, p in hd.paths(ROOT / a.data_dir).items() if p.is_file()}
    p = dict(kind=kind, rounds=rounds, amp=a.amp, device_type=a.device.split(':')[0], data_sha256=data, code=code)
    p['fingerprint'] = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]
    return p


def call(a, proto, args, out, rounds, label):
    rec = out / ('calibration.json' if args[0] == 'calibrate' else 'record.json')
    err = out / 'error.json'
    if rec.is_file():
        fp = json.loads(rec.read_text()).get('fingerprint')
        if fp != proto['fingerprint']:
            raise SystemExit(f'{rec} has fingerprint {fp}, current {proto["fingerprint"]}: never overwritten')
        return 'skip'
    if err.is_file() and not a.retry_failed:
        print(f'[SKIP failed] {label} (use --retry-failed)', flush=True)
        return 'failed'
    out.mkdir(parents=True, exist_ok=True)
    if err.is_file():
        err.rename(out / f'error_{int(time.time())}.json')
    cmd = [sys.executable, '-m', 'hsr_taskgate_matrix.task', *args, '--device', a.device,
           '--amp' if a.amp else '--no-amp', '--data-dir', a.data_dir, '--artifact-dir', a.artifact_dir,
           '--fingerprint', proto['fingerprint'], '--out', str(out)]
    if rounds is not None:
        cmd += ['--rounds', str(rounds)]
    with open(out / 'console.log', 'w') as log:
        code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if code == 0 and rec.is_file():
        r = json.loads(rec.read_text())
        print(f"      {'rho0 ' + format(r['rho0'], '.4g') if 'rho0' in r and args[0] == 'calibrate' else 'test mae ' + str(r.get('final', {}).get('mae'))}"
              f"  ({r['seconds']:.0f} s)", flush=True)
        return 'done'
    print(f'      FAILED (exit {code}); see {out / "console.log"}', flush=True)
    return 'failed'


def run(a, kind, run_dir, seeds, scenarios, methods, rounds):
    from hsr_taskgate_matrix.world import GATE
    proto = protocol(a, kind, rounds)
    ppath = run_dir / 'protocol.json'
    if ppath.is_file():
        old = json.loads(ppath.read_text())
        if not a.resume:
            raise SystemExit(f'{ppath} exists: use --resume (same protocol) or a new --run-id')
        if old['fingerprint'] != proto['fingerprint']:
            raise SystemExit(f'--resume refused: protocol fingerprint changed ({old["fingerprint"]} -> '
                             f'{proto["fingerprint"]}); use a new --run-id')
    run_dir.mkdir(parents=True, exist_ok=True)
    if not ppath.is_file():
        ppath.write_text(json.dumps(dict(proto, seeds=seeds, scenarios=scenarios, methods=methods,
                                         created=time.strftime('%Y-%m-%dT%H:%M:%S')), indent=2))
    jobs = []
    for s in seeds:                                                      # seed-major; calibration first
        if GATE in methods:
            jobs.append((['calibrate', '--seed', str(s)], run_dir / 'calibration' / f'seed_{s}', f'calibration seed {s}'))
        for sc in scenarios:
            for m in methods:
                extra = ['--rho0-file', str(run_dir / 'calibration' / f'seed_{s}' / 'calibration.json')] if m == GATE else []
                jobs.append((['train', '--method', m, '--scenario', sc, '--seed', str(s), *extra],
                             run_dir / 'raw' / m / sc / f'seed_{s}', f'{m} {sc} seed {s}'))
    t0, count = time.time(), dict(done=0, skip=0, failed=0)
    for i, (args, out, label) in enumerate(jobs, 1):
        if args[0] == 'train' and '--rho0-file' in args and not Path(args[args.index('--rho0-file') + 1]).is_file():
            print(f'[{i}/{len(jobs)}] {label}: SKIPPED, calibration missing', flush=True)
            count['failed'] += 1
            continue
        rec = out / ('calibration.json' if args[0] == 'calibrate' else 'record.json')
        if not rec.is_file():
            print(f'[{i}/{len(jobs)}] {label} (elapsed {(time.time() - t0) / 60:.1f} min)', flush=True)
        count[call(a, proto, args, out, rounds, label)] += 1
    print(f"\n{run_dir}: done {count['done']}, skipped (already done) {count['skip']}, failed {count['failed']}, "
          f'total {(time.time() - t0) / 60:.1f} min')


def check(a):
    """CPU-only: build the clean calibration world and one attacked TaskGate world of seed 0 (no training)."""
    from hsr_taskgate_matrix import world as W
    from incentive_hsr_matched.world import event_report
    work = OUT / 'check_work'
    cfg = W.calibration_cfg(a, 0, work)
    exp = W.construct('sichainfl', cfg, calibration=True)
    print('calibration world:', json.dumps(dict(n_clients=cfg.n_clients, n=exp.d.n, events=event_report(exp.d)),
                                           default=str))
    for m, sc in (('fedavg', 'pa_0.90'), (W.GATE, 'pa_0.90')):
        cfg = W.train_cfg(a, m, sc, 0, work, rho0=0.5 if m == W.GATE else None)
        e = W.construct(m, cfg)
        print(f'{m} {sc}: class {type(e).__name__}, world {W.world_identity(e)}, trust_variant '
              f'{getattr(cfg, "trust_variant", None)}')
    print('check passed (worlds built; rho0 0.5 is a placeholder for construction only)')


def main():
    from hsr_taskgate_matrix.world import METHODS, SCENARIOS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('plan')
    for name in ('check', 'smoke', 'formal'):
        s = sub.add_parser(name)
        s.add_argument('--device', default='cpu' if name == 'check' else 'cuda:0')
        s.add_argument('--amp', action=argparse.BooleanOptionalAction, default=name != 'check')
        s.add_argument('--data-dir', dest='data_dir', default='data')
        s.add_argument('--artifact-dir', dest='artifact_dir', default='rare_event_artifacts_hsr_matched')
        if name != 'check':
            s.add_argument('--resume', action='store_true')
            s.add_argument('--retry-failed', action='store_true')
            s.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
        if name == 'formal':
            s.add_argument('--scenarios', nargs='+', choices=list(SCENARIOS), default=list(SCENARIOS))
            s.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
            s.add_argument('--run-id', default='formal')
    s = sub.add_parser('summarize')
    s.add_argument('run')
    a = ap.parse_args()
    if a.cmd == 'plan':
        n = len(METHODS) * len(SCENARIOS) * 5
        print(f'HSR-105 matched events, PEMS03 matrix protocol (20 clients, frac 0.5, 10 rounds): {len(METHODS)} '
              f'methods x {len(SCENARIOS)} scenarios x 5 seeds = {n} training runs + 5 rho0 calibrations')
        print('scenarios', list(SCENARIOS))
        print('methods  ', list(METHODS), '(trust_soft_task_gate = SI-ChainFL)')
    elif a.cmd == 'check':
        check(a)
    elif a.cmd == 'summarize':
        from hsr_taskgate_matrix.summarize import summarize
        summarize(a.run)
    elif a.cmd == 'smoke':
        run(a, 'smoke', OUT / 'smoke' / time.strftime('%Y%m%d_%H%M%S'), [0], ['clean', 'pa_0.90'], a.methods, 2)
    else:
        run(a, 'formal', OUT / a.run_id, a.seeds, a.scenarios, a.methods, None)


if __name__ == '__main__':
    main()
