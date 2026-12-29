#!/usr/bin/env python3
"""FedEdge free-rider fix for the revision (fededge_fix/method.py). Output only below results/revision/fededge_fix/.

    python scripts/run_fededge_fix.py plan
    python scripts/run_fededge_fix.py selftest                     # CPU: free-rider arithmetic + summary, no training
    python scripts/run_fededge_fix.py repro --device cuda:0        # minimal reproduction: FedEdge (unchanged) and FedAvg,
                                                                   #   FR 90%, seed 0, both datasets, 10 rounds (4 runs)
    python scripts/run_fededge_fix.py smoke --device cuda:0        # FedEdge first / split, FR 90%, seed 0, 2 rounds (4 runs)
    python scripts/run_fededge_fix.py formal --device cuda:0 --resume
                                                                   # FedEdge first / split + FedAvg, FR 10/50/90%,
                                                                   #   seeds 0-4, both datasets (90 runs)
    python scripts/run_fededge_fix.py status|check <run dir>
    python scripts/run_fededge_fix.py summarize                    # reads repro/ and formal/ -> new summary dir

A finished run is skipped only after fingerprint, status and round count are verified; a changed fingerprint refuses
--resume; failed attempts are moved aside, never deleted; an existing protocol is never replaced.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

OUT = ROOT / 'results' / 'revision' / 'fededge_fix'
ROUNDS = 10
DATASETS = ('pems03', 'hsr')
OUT_NAME = {'pems03': 'pems03', 'hsr': 'hsr105'}
FR = ('fr_0.10', 'fr_0.50', 'fr_0.90')
SEEDS = (0, 1, 2, 3, 4)
CODE = ['scripts/run_fededge_fix.py', 'fededge_fix/method.py', 'fededge_fix/task.py', 'fededge_fix/summarize.py',
        'fl.py', 'rare_event_experiment.py', 'config.py', 'data.py', 'models.py', 'chain.py', 'shapley.py',
        'rare_event_data.py', 'predictable_rare_utility.py', 'hsr_taskgate_matrix/world.py',
        'mean_candidate_baselines/world.py', 'incentive_hsr/world.py', 'incentive_hsr_matched/world.py',
        'hsr105_data.py', 'run_rare_event_baseline_comparison.py', 'run_rare_event_attack_baseline_comparison.py',
        'run_pems03_rare_events.py']
REFERENCE = {'hsr': ROOT / 'results' / 'hsr_taskgate_matrix' / 'formal' / 'raw',
             'pems03': ROOT / 'results' / 'mean_candidate' / 'dev' / 'pems03'}
WORLD_KEYS = ('partition', 'malicious', 'initial_model', 'event_labels')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def protocol(a, kind, rounds):
    import hsr105_data as hd
    missing = [f for f in CODE if not (ROOT / f).is_file()]
    if missing:
        raise SystemExit(f'missing code files: {missing}')
    data = {k: sha(p) for k, p in hd.paths(ROOT / a.data_dir).items() if p.is_file()}
    pems = sorted(p for p in (ROOT / a.data_dir).rglob('*') if p.is_file() and 'pems03' in p.name.lower())
    data.update({f'pems03:{p.relative_to(ROOT / a.data_dir).as_posix()}': sha(p) for p in pems})
    p = dict(kind=kind, rounds=rounds, amp=a.amp, device_type=a.device.split(':')[0], data_sha256=data,
             code={f: sha(ROOT / f) for f in CODE})
    p['fingerprint'] = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]
    return p


def design(kind):
    if kind == 'repro':
        return [(ds, m, 'original', 'fr_0.90', 0) for ds in DATASETS for m in ('fededge', 'fedavg')]
    if kind == 'smoke':
        return [(ds, 'fededge', mode, 'fr_0.90', 0) for ds in DATASETS for mode in ('first', 'split')]
    return [(ds, m, mode, sc, s) for ds in DATASETS for s in SEEDS for sc in FR
            for m, mode in (('fededge', 'first'), ('fededge', 'split'), ('fedavg', 'original'))]


def job_dir(run_dir, ds, m, mode, sc, s):
    return run_dir / OUT_NAME[ds] / f'{m}_{mode}' / sc / f'seed_{s}'


def verify(out, fp, rounds):
    rec = out / 'record.json'
    if not rec.is_file():
        return 'missing'
    r = json.loads(rec.read_text())
    if r.get('fingerprint') != fp:
        raise SystemExit(f'{rec}: fingerprint {r.get("fingerprint")} != current {fp}; never overwritten')
    problems = []
    if r.get('status') != 'ok':
        problems.append('status not ok')
    if r.get('rounds') != rounds or r.get('n_rounds_logged') != rounds or len(r.get('per_round') or []) != rounds:
        problems.append(f'rounds {r.get("rounds")} / logged {r.get("n_rounds_logged")}, expected {rounds}')
    for f in ('round_metrics.csv', 'per_round.csv'):
        if not (out / f).is_file():
            problems.append(f'{f} missing')
    return 'done' if not problems else '; '.join(problems)


def call(a, fp, job, out, rounds):
    ds, m, mode, sc, s = job
    label = f'{ds} {m}/{mode} {sc} seed {s}'
    state = verify(out, fp, rounds)
    if state == 'done':
        return 'skip'
    if state != 'missing' or (out / 'error.json').is_file():
        if not a.retry_failed:
            print(f'[SKIP failed/incomplete] {label}: {state if state != "missing" else "error.json"} '
                  '(use --retry-failed)', flush=True)
            return 'failed'
        aside = out.parent / f'{out.name}_failed_{int(time.time())}'
        out.rename(aside)
        print(f'      previous attempt moved to {aside}', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-m', 'fededge_fix.task', '--dataset', ds, '--method', m, '--mode', mode, '--scenario', sc,
           '--seed', str(s), '--device', a.device, '--amp' if a.amp else '--no-amp', '--data-dir', a.data_dir,
           '--fingerprint', fp, '--out', str(out)]
    if rounds != ROUNDS:
        cmd += ['--rounds', str(rounds)]
    with open(out / 'console.log', 'w') as log:
        code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if code == 0 and verify(out, fp, rounds) == 'done':
        r = json.loads((out / 'record.json').read_text())
        print(f"      test mae {r['test']['mae']:.6g}  ({r['seconds']:.0f} s)", flush=True)
        return 'done'
    print(f'      FAILED (exit {code}); see {out / "console.log"}', flush=True)
    return 'failed'


def run(a, kind, run_dir, rounds):
    run_dir = run_dir.resolve()
    if OUT.resolve() not in run_dir.parents:
        raise SystemExit(f'{run_dir} is outside {OUT}: refused')
    if not a.device.startswith('cuda'):
        raise SystemExit('GPU only (no CPU training)')
    proto = protocol(a, kind, rounds)
    ppath = run_dir / 'protocol.json'
    if ppath.is_file():
        old = json.loads(ppath.read_text())
        if not a.resume:
            raise SystemExit(f'{ppath} exists: use --resume (same protocol); nothing is overwritten')
        if old['fingerprint'] != proto['fingerprint']:
            raise SystemExit(f'--resume refused: fingerprint changed ({old["fingerprint"]} -> {proto["fingerprint"]})')
    jobs = design(kind)
    run_dir.mkdir(parents=True, exist_ok=True)
    if not ppath.is_file():
        ppath.write_text(json.dumps(dict(proto, design=jobs, created=time.strftime('%Y-%m-%dT%H:%M:%S')), indent=2))
    print(f'{run_dir}: {len(jobs)} jobs ({kind}; fingerprint {proto["fingerprint"]}; {rounds} rounds)', flush=True)
    t0, count = time.time(), dict(done=0, skip=0, failed=0)
    for i, job in enumerate(jobs, 1):
        out = job_dir(run_dir, *job)
        if verify(out, proto['fingerprint'], rounds) != 'done':
            print(f'[{i}/{len(jobs)}] {job} (elapsed {(time.time() - t0) / 60:.1f} min)', flush=True)
        count[call(a, proto['fingerprint'], job, out, rounds)] += 1
    print(f"\n{run_dir}: done {count['done']}, skipped (verified complete) {count['skip']}, failed {count['failed']}, "
          f'total {(time.time() - t0) / 60:.1f} min', flush=True)


def records(run_dir):
    out = []
    for p in sorted(Path(run_dir).glob('*/*_*/*/seed_*/record.json')):
        r = json.loads(p.read_text())
        if r.get('status') == 'ok' and r.get('phase') == 'fededge_fix':
            out.append(r)
    return out


def status(run_dir):
    run_dir = Path(run_dir)
    print(f"{run_dir}: records {len(records(run_dir))}; error.json {len(list(run_dir.glob('*/*_*/*/seed_*/error.json')))}; "
          f"moved-aside {len(list(run_dir.glob('*/*_*/*/seed_*_failed_*')))}")
    for e in run_dir.glob('*/*_*/*/seed_*/error.json'):
        print('  error:', e.parent, json.loads(e.read_text()).get('error', '')[:160])


def reference_worlds(ds):
    out = {}
    root = REFERENCE[ds]
    if not root.is_dir():
        return out
    for p in sorted(root.rglob('record.json')):
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if r.get('status') == 'ok' and isinstance(r.get('world'), dict) and 'scenario' in r and 'seed' in r:
            out.setdefault((r['scenario'], int(r['seed'])), []).append((str(p), r['world']))
    return out


def check(run_dir):
    run_dir = Path(run_dir)
    proto = json.loads((run_dir / 'protocol.json').read_text())
    recs = records(run_dir)
    have = {(r['dataset'], r['method'], r['mode'], r['scenario'], int(r['seed'])): r for r in recs}
    problems, compared = [], 0
    for job in map(tuple, proto['design']):
        r = have.get(job)
        if r is None:
            problems.append(f'{job}: record missing')
            continue
        if r.get('fingerprint') != proto['fingerprint'] or r.get('n_rounds_logged') != proto['rounds']:
            problems.append(f'{job}: fingerprint / rounds')
        if (r.get('n_clients'), r.get('frac'), r.get('dp')) != (20, 0.5, 'none'):
            problems.append(f'{job}: protocol {r.get("n_clients")} clients, frac {r.get("frac")}, dp {r.get("dp")}')
    cells = {}
    for r in recs:
        cells.setdefault((r['dataset'], r['scenario'], int(r['seed'])), []).append(r)
    refs = {ds: reference_worlds(ds) for ds in DATASETS}
    for (ds, sc, s), rs in sorted(cells.items()):
        w0 = rs[0]['world']
        for r in rs[1:]:
            problems += [f'{ds} {sc} seed {s}: {r["method"]}/{r["mode"]} {k} differs' for k in WORLD_KEYS
                         if r['world'].get(k) != w0.get(k)]
        for path, w in refs[ds].get((sc, s), []):
            compared += 1
            problems += [f'{ds} {sc} seed {s}: {k} differs from {path}' for k in WORLD_KEYS if w.get(k) != w0.get(k)]
    for p in problems[:40]:
        print('  PROBLEM', p)
    print(f'{run_dir}: {len(recs)} records; world comparisons with references {compared}; problems {len(problems)}')
    return not problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('plan')
    sub.add_parser('selftest')
    for name in ('repro', 'smoke', 'formal'):
        s = sub.add_parser(name)
        s.add_argument('--device', default='cuda:0')
        s.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
        s.add_argument('--data-dir', dest='data_dir', default='data')
        s.add_argument('--resume', action='store_true')
        s.add_argument('--retry-failed', action='store_true')
    for name in ('status', 'check'):
        sub.add_parser(name).add_argument('run')
    sub.add_parser('summarize')
    a = ap.parse_args()
    if a.cmd == 'plan':
        for k in ('repro', 'smoke', 'formal'):
            print(f'{k}: {len(design(k))} runs, {2 if k == "smoke" else ROUNDS} rounds -> '
                  f'{OUT / (k if k != "smoke" else "smoke_<time>")}')
    elif a.cmd == 'selftest':
        from fededge_fix.selftest import main as st
        st()
    elif a.cmd == 'repro':
        run(a, 'repro', OUT / 'repro', ROUNDS)
    elif a.cmd == 'smoke':
        run(a, 'smoke', OUT / f'smoke_{time.strftime("%Y%m%d_%H%M%S")}', 2)
    elif a.cmd == 'formal':
        run(a, 'formal', OUT / 'formal', ROUNDS)
    elif a.cmd == 'status':
        status(a.run)
    elif a.cmd == 'check':
        sys.exit(0 if check(a.run) else 1)
    else:
        from fededge_fix.summarize import summarize
        summarize(OUT)


if __name__ == '__main__':
    main()
