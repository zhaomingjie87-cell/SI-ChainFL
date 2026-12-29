#!/usr/bin/env python3
"""P3C main-table report: the frozen P3C on the main-table seeds 0-4 (post-freeze test report; p3c_main_table/README.md).

    python scripts/run_p3c_main_table.py plan
    python scripts/run_p3c_main_table.py selftest                       # CPU, no data, no training
    python scripts/run_p3c_main_table.py codecheck [--reference PROTOCOL.json]
    python scripts/run_p3c_main_table.py smoke --device cuda:0          # pems03 x P3C x clean, pa_0.90 x seed 0, 2 rounds
    python scripts/run_p3c_main_table.py main --device cuda:0 [--resume]   # pems03 x P3C x 7 scenarios x seeds 0-4
    python scripts/run_p3c_main_table.py status [run dir]
    python scripts/run_p3c_main_table.py check [run dir] [--reference DIR]
    python scripts/run_p3c_main_table.py summarize [run dir]

Nothing is defined anew: the task, the P3C variant, the job layout, the skip / verify logic and the structural check
are those of scripts/run_fresh_seed_validation.py (imported, unchanged). This runner only changes the output directory,
the allowed seeds (main-table seeds 0-4 instead of fresh seeds) and the variant list (P3C only).
Output only below results/p3c_main_table/ (logs below logs/p3c_main_table/).
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_fresh_seed_validation as R  # noqa: E402

OUT = ROOT / 'results' / 'p3c_main_table'
LOGS = ROOT / 'logs' / 'p3c_main_table'
OWN = ['scripts/run_p3c_main_table.py']          # summarize / selftest / README may change without a new fingerprint
MAIN_SEEDS = [0, 1, 2, 3, 4]
VARIANT = 'P3C'
WORLD_KEYS = ('partition', 'malicious', 'initial_model', 'event_labels')
DEFAULT_REFERENCE = OUT.parent / 'fresh_seed_validation' / 'val_hsr' / 'protocol.json'


def protocol(a, kind):
    """the fresh-seed protocol hashes (code + configs + data) plus this runner; fingerprint recomputed."""
    p = R.protocol(a, kind)
    p.pop('fingerprint')
    p['code'].update({f: R.sha(ROOT / f) for f in OWN})
    p['fingerprint'] = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]
    return p


def refuse(a, kind):
    """every refusal happens before any file is written."""
    if not set(a.seeds) <= set(MAIN_SEEDS):
        raise SystemExit(f'seeds {sorted(set(a.seeds) - set(MAIN_SEEDS))} refused: main-table seeds are {MAIN_SEEDS}')
    if kind == 'main' and a.rounds is not None:
        raise SystemExit('main uses the accepted protocol (10 rounds); --rounds is refused')
    if a.run_id == 'main' and kind != 'main':
        raise SystemExit('run id "main" is reserved for the main run')
    if a.run_id.startswith('smoke') and kind != 'smoke':
        raise SystemExit('run ids starting with "smoke" are reserved for smoke runs')
    run_dir = (OUT / a.run_id).resolve()
    if OUT.resolve() not in run_dir.parents:
        raise SystemExit(f'{run_dir} is outside {OUT}: refused')
    return run_dir


def run(a, kind):
    run_dir = refuse(a, kind)
    proto = protocol(a, kind)
    ppath = run_dir / 'protocol.json'
    if ppath.is_file():
        old = json.loads(ppath.read_text())
        if not a.resume and not a.dry_run:
            raise SystemExit(f'{ppath} exists: use --resume (same protocol) or a new --run-id')
        if old['fingerprint'] != proto['fingerprint']:
            raise SystemExit(f'--resume refused: fingerprint changed ({old["fingerprint"]} -> {proto["fingerprint"]})')
    design = dict(datasets=a.datasets, variants=[VARIANT], scenarios=a.scenarios, seeds=a.seeds)
    if not a.dry_run:
        run_dir.mkdir(parents=True, exist_ok=True)
        if not ppath.is_file():
            ppath.write_text(json.dumps(dict(proto, **design, created=time.strftime('%Y-%m-%dT%H:%M:%S'),
                                             note='post-freeze report of the frozen P3C; test never feeds a decision'),
                                        indent=2))
            (run_dir / 'configs').mkdir(exist_ok=True)
            shutil.copy2(ROOT / 'configs' / 'fresh_seed_validation' / f'{VARIANT}.json',
                         run_dir / 'configs' / f'{VARIANT}.json')
            shutil.copy2(ROOT / 'p3c_main_table' / 'README.md', run_dir / 'README.md')
    rounds = a.rounds if a.rounds is not None else R.ROUNDS
    jobs = R.jobs_for(run_dir, a.datasets, [VARIANT], a.scenarios, a.seeds, rounds)
    print(f'{run_dir}: {len(jobs)} jobs ({kind}; fingerprint {proto["fingerprint"]}; {rounds} rounds; final test '
          f'stored as post-freeze report){" [dry-run]" if a.dry_run else ""}', flush=True)
    t0, count = time.time(), dict(done=0, skip=0, failed=0, dry=0)
    for i, (args, ds, out, label, params, rds) in enumerate(jobs, 1):
        if args[0] == 'train' and not a.dry_run and not Path(args[args.index('--rho0-file') + 1]).is_file():
            print(f'[{i}/{len(jobs)}] {label}: SKIPPED, calibration missing', flush=True)
            count['failed'] += 1
            continue
        if R.verify(out, proto['fingerprint'], params, rds) != 'done':
            print(f'[{i}/{len(jobs)}] {label} (elapsed {(time.time() - t0) / 60:.1f} min)', flush=True)
        count[R.call(a, proto, args, ds, out, label, params, rds)] += 1
    print(f"\n{run_dir}: done {count['done']}, skipped (verified complete) {count['skip']}, failed {count['failed']}"
          + (f", dry-run {count['dry']}" if a.dry_run else '') + f', total {(time.time() - t0) / 60:.1f} min',
          flush=True)


def codecheck(a):
    """compare the code / config / data hashes with an earlier P3C protocol (default: the fresh-seed HSR run)."""
    ref = Path(a.reference)
    if not ref.is_file():
        raise SystemExit(f'{ref} missing; pass --reference results/fresh_seed_validation/<run>/protocol.json')
    old = json.loads(ref.read_text())
    a.rounds, a.device, a.amp = None, 'cuda:0', True
    cur = protocol(a, 'codecheck')
    diff = sorted(f for f in old['code'] if f in cur['code'] and old['code'][f] != cur['code'][f])
    gone = sorted(f for f in old['code'] if f not in cur['code'])
    data = sorted(k for k in set(old['data_sha256']) | set(cur['data_sha256'])
                  if old['data_sha256'].get(k) != cur['data_sha256'].get(k))
    print(f'reference {ref} (fingerprint {old.get("fingerprint")})')
    print(f'code files compared {len(old["code"]) - len(gone)}; differing {len(diff)}; missing here {len(gone)}; '
          f'data files differing {len(data)}')
    for f in diff + gone + data:
        print('  DIFF', f)
    return not (diff or gone or data)


def records(run_dir):
    from cross_dataset_diagnosis.world import OUT_NAME
    out = []
    for ds, name in OUT_NAME.items():
        for p in sorted(Path(run_dir).glob(f'{name}/{VARIANT}/*/seed_*/record.json')):
            r = json.loads(p.read_text())
            if r.get('status') == 'ok':
                out.append(r)
    return out


def reference_records(ref_dir):
    """{(dataset, scenario, seed): [record]} from any record.json with a world below ref_dir."""
    out = {}
    for p in sorted(Path(ref_dir).rglob('record.json')):
        if 'p3c_main_table' in p.parts:
            continue
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if r.get('status') != 'ok' or not isinstance(r.get('world'), dict) or 'scenario' not in r:
            continue
        ds = {'hsr105': 'hsr'}.get(r.get('dataset'), r.get('dataset'))
        if ds is None or 'seed' not in r:
            continue
        r['_path'] = str(p)
        out.setdefault((ds, r['scenario'], int(r['seed'])), []).append(r)
    return out


def reference_check(run_dir, ref_dir):
    """world identity vs every reference record of the same (dataset, scenario, seed); D_dev MAE reproduction of
    earlier P3C runs is reported (information, not a problem: cudnn autotuning may change the last digits)."""
    recs, refs = records(run_dir), reference_records(ref_dir)
    problems, compared, repro = [], 0, []
    for r in recs:
        key = (r['dataset'], r['scenario'], int(r['seed']))
        for ref in refs.get(key, []):
            compared += 1
            for k in WORLD_KEYS:
                if ref['world'].get(k) != r['world'].get(k):
                    problems.append(f'{key}: {k} differs from {ref["_path"]}')
            if ref.get('variant') == VARIANT and isinstance(ref.get('dev'), dict) and isinstance(r.get('dev'), dict):
                a, b = r['dev'].get('mae'), ref['dev'].get('mae')
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    repro.append((key, a - b))
    for p in problems:
        print('  PROBLEM', p)
    if repro:
        worst = max(repro, key=lambda x: abs(x[1]))
        print(f'  P3C D_dev MAE reproduction vs earlier P3C runs: {len(repro)} pairs; max |diff| {abs(worst[1]):.2e} '
              f'at {worst[0]} (information only)')
    print(f'{run_dir}: {len(recs)} records; world comparisons with reference: {compared}; problems {len(problems)}')
    return not problems


def main():
    from cross_dataset_diagnosis.world import SCENARIOS
    scen7 = list(SCENARIOS)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('plan')
    sub.add_parser('selftest')
    s = sub.add_parser('codecheck')
    s.add_argument('--reference', default=str(DEFAULT_REFERENCE))
    s.add_argument('--data-dir', dest='data_dir', default='data')
    defaults = dict(smoke=dict(datasets=['pems03'], scenarios=['clean', 'pa_0.90'], seeds=[0], rounds=2, run_id=None),
                    main=dict(datasets=['pems03'], scenarios=scen7, seeds=MAIN_SEEDS, rounds=None, run_id='main'))
    for name, d in defaults.items():
        s = sub.add_parser(name)
        s.add_argument('--device', default='cuda:0')
        s.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
        s.add_argument('--data-dir', dest='data_dir', default='data')
        s.add_argument('--datasets', nargs='+', choices=['hsr', 'pems03'], default=d['datasets'])
        s.add_argument('--scenarios', nargs='+', choices=scen7, default=d['scenarios'])
        s.add_argument('--seeds', type=int, nargs='+', default=d['seeds'])
        s.add_argument('--rounds', type=int, default=d['rounds'])
        s.add_argument('--run-id', default=d['run_id'] or f'smoke_{time.strftime("%Y%m%d_%H%M%S")}')
        s.add_argument('--dry-run', action='store_true')
        s.add_argument('--resume', action='store_true')
        s.add_argument('--retry-failed', action='store_true')
    s = sub.add_parser('check')
    s.add_argument('run', nargs='?', default=str(OUT / 'main'))
    s.add_argument('--reference', default=None)
    for name in ('status', 'summarize'):
        s = sub.add_parser(name)
        s.add_argument('run', nargs='?', default=str(OUT / 'main'))
    a = ap.parse_args()
    if a.cmd == 'plan':
        n = len(scen7) * len(MAIN_SEEDS)
        print(f'main : pems03 x {VARIANT} x {scen7} x seeds {MAIN_SEEDS} = {n} runs + {len(MAIN_SEEDS)} calibrations '
              f'(10 rounds; final test stored as post-freeze report)')
        print(f'smoke: pems03 x {VARIANT} x [clean, pa_0.90] x seed 0, 2 rounds = 2 runs + 1 calibration')
    elif a.cmd == 'selftest':
        sys.exit(subprocess.call([sys.executable, '-m', 'p3c_main_table.selftest'], cwd=ROOT))
    elif a.cmd == 'codecheck':
        sys.exit(0 if codecheck(a) else 1)
    elif a.cmd == 'status':
        R.status(a.run)
    elif a.cmd == 'check':
        ok = R.check(a.run)
        if a.reference:
            ok = reference_check(a.run, a.reference) and ok
        sys.exit(0 if ok else 1)
    elif a.cmd == 'summarize':
        from p3c_main_table.summarize import summarize
        summarize(Path(a.run))
    else:
        LOGS.mkdir(parents=True, exist_ok=True)
        run(a, a.cmd)


if __name__ == '__main__':
    main()
