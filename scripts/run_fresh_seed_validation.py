#!/usr/bin/env python3
"""Fresh-seed validation (seeds 5-7) of the frozen P3 and of its no-extra-data variant P3C, with the controls P0 and
V0S (fresh_seed_validation/PREREGISTRATION.md).

    python scripts/run_fresh_seed_validation.py plan
    python scripts/run_fresh_seed_validation.py selftest                       # CPU, no data, no training
    python scripts/run_fresh_seed_validation.py smoke --device cuda:0          # hsr x 4 variants x pa_0.50 x seed 5, 2 rounds
    python scripts/run_fresh_seed_validation.py check <run dir>                # structural / mechanism checks
    python scripts/run_fresh_seed_validation.py val --device cuda:0 --resume   # 2 x 4 x 7 x seeds 5-7 = 168 runs
    python scripts/run_fresh_seed_validation.py status [run dir]
    python scripts/run_fresh_seed_validation.py summarize [run dir]            # summary.md, decision.json, CSVs, tar.gz
Run options: --datasets --variants --scenarios --seeds --rounds --run-id --dry-run --resume --retry-failed
Final test metrics are stored as post-freeze reports (never a decision input). Output only below
results/fresh_seed_validation/ (logs below logs/fresh_seed_validation/). A finished run is skipped only after its record,
per-round / per-candidate logs, history, fingerprint, parameters and round count are verified; failed attempts are moved
aside, never deleted. A changed code fingerprint refuses --resume (never overwrites).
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / 'results' / 'fresh_seed_validation'
LOGS = ROOT / 'logs' / 'fresh_seed_validation'
CODE = ['scripts/run_fresh_seed_validation.py', 'fresh_seed_validation/variants.py', 'fresh_seed_validation/task.py',
        'fresh_seed_validation/decision.py', 'fresh_seed_validation/PREREGISTRATION.md',
        'guard_budget/sources.py', 'guard_budget/variants.py', 'guard_budget/method.py', 'guard_budget/task.py',
        'guard_budget/decision.py',
        'cross_dataset_phase2/variants.py', 'cross_dataset_phase2/splits.py', 'cross_dataset_phase2/guard.py',
        'cross_dataset_phase2/method.py', 'cross_dataset_phase2/task.py',
        'broadcast_sweep/method.py', 'broadcast_sweep/variants.py',
        'cross_dataset_diagnosis/variants.py', 'cross_dataset_diagnosis/method.py', 'cross_dataset_diagnosis/world.py',
        'cross_dataset_diagnosis/task.py', 'taskgate_v2/world.py', 'hsr_taskgate_matrix/world.py',
        'hsr_taskgate_matrix/task.py', 'incentive_hsr/world.py', 'incentive_hsr_matched/world.py', 'hsr105_data.py',
        'run_rare_event_baseline_comparison.py', 'run_rare_event_attack_baseline_comparison.py', 'config.py',
        'data.py', 'models.py', 'fl.py', 'chain.py', 'shapley.py', 'rare_event_data.py', 'rare_event_experiment.py',
        'rare_event_calibration.py', 'predictable_rare_utility.py', 'trust_anchored_sichainfl.py',
        'fair_efficiency/methods.py']
VAL_SEEDS = [5, 6, 7]
USED_SEEDS = [0, 1, 2, 3, 4]                      # development 0-1, Phase 3 2-4: never reused here
ROUNDS = 10


def configs():
    from fresh_seed_validation.variants import VARIANTS
    return [f'configs/fresh_seed_validation/{v}.json' for v in VARIANTS]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def protocol(a, kind):
    import hsr105_data as hd
    files = CODE + configs()
    missing = [f for f in files if not (ROOT / f).is_file()]
    if missing:
        raise SystemExit(f'missing code / config files: {missing}')
    code = {f: sha(ROOT / f) for f in files}
    data = {k: sha(p) for k, p in hd.paths(ROOT / a.data_dir).items() if p.is_file()}
    pems = sorted(p for p in (ROOT / a.data_dir).rglob('*') if p.is_file() and 'pems03' in p.name.lower())
    data.update({f'pems03:{p.relative_to(ROOT / a.data_dir)}': sha(p) for p in pems})
    p = dict(kind=kind, rounds=a.rounds, amp=a.amp, device_type=a.device.split(':')[0], data_sha256=data, code=code)
    p['fingerprint'] = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]
    return p


def verify(out, fp, params, rounds):
    rec = out / ('record.json' if params is not None else 'calibration.json')
    if not rec.is_file():
        return 'missing'
    r = json.loads(rec.read_text())
    if r.get('fingerprint') != fp:
        raise SystemExit(f'{rec}: fingerprint {r.get("fingerprint")} != current {fp}; never overwritten '
                         '(use a new --run-id)')
    problems = []
    if r.get('status') != 'ok':
        problems.append('status not ok')
    if params is not None:
        if json.loads(json.dumps(r.get('params'))) != params:
            problems.append('parameters differ')
        if r.get('n_rounds_logged') != rounds:
            problems.append(f"{r.get('n_rounds_logged')} rounds logged, expected {rounds}")
        if not isinstance(r.get('test'), dict):
            problems.append('final test metrics missing')
        for f in ('per_round.csv', 'per_candidate.csv', 'history.json', 'split_audit.json'):
            if not (out / f).is_file():
                problems.append(f'{f} missing')
        if (out / 'per_round.csv').is_file():
            n = sum(1 for _ in open(out / 'per_round.csv', encoding='utf-8')) - 1
            if n != rounds:
                problems.append(f'per_round.csv has {n} rows')
    return 'done' if not problems else '; '.join(problems)


def call(a, proto, args, dataset, out, label, params, rounds):
    from cross_dataset_diagnosis.world import ARTIFACT_DIR
    state = verify(out, proto['fingerprint'], params, rounds)
    if state == 'done':
        return 'skip'
    if state != 'missing' or (out / 'error.json').is_file():
        if not a.retry_failed:
            print(f'[SKIP failed/incomplete] {label}: {state if state != "missing" else "error.json"} '
                  '(use --retry-failed)', flush=True)
            return 'failed'
        if not a.dry_run:
            aside = out.parent / f'{out.name}_failed_{int(time.time())}'
            out.rename(aside)
            print(f'      previous attempt moved to {aside}', flush=True)
    if a.dry_run:
        print(f'      [dry-run] would run: {" ".join(args)}', flush=True)
        return 'dry'
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-m', 'fresh_seed_validation.task', *args, '--dataset', dataset, '--device', a.device,
           '--amp' if a.amp else '--no-amp', '--data-dir', a.data_dir, '--artifact-dir', ARTIFACT_DIR[dataset],
           '--fingerprint', proto['fingerprint'], '--out', str(out)]
    if a.rounds is not None and args[0] == 'train':
        cmd += ['--rounds', str(a.rounds)]
    if a.rounds is not None and args[0] == 'calibrate':
        cmd += ['--rounds', str(min(3, a.rounds))]
    with open(out / 'console.log', 'w') as log:
        code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if code == 0 and verify(out, proto['fingerprint'], params, rounds) == 'done':
        if args[0] == 'calibrate':
            r = json.loads((out / 'calibration.json').read_text())
            print(f"      rho0 {r['rho0']:.4g}  ({r['seconds']:.0f} s)", flush=True)
        else:
            r = json.loads((out / 'record.json').read_text())
            print(f"      dev mae {r['dev']['mae']:.4f}  val mae {r['validation']['mae']:.4f}  ({r['seconds']:.0f} s)",
                  flush=True)
        return 'done'
    print(f'      FAILED (exit {code}); see {out / "console.log"}', flush=True)
    return 'failed'


def jobs_for(run_dir, datasets, variants, scenarios, seeds, rounds):
    from cross_dataset_diagnosis.world import OUT_NAME
    from fresh_seed_validation.variants import load
    jobs = []
    for ds in datasets:
        for s in seeds:
            cal = run_dir / OUT_NAME[ds] / 'calibration' / f'seed_{s}'
            jobs.append((['calibrate', '--seed', str(s)], ds, cal, f'{ds} calibration seed {s}', None, None))
            for sc in scenarios:
                for v in variants:
                    jobs.append((['train', '--variant', v, '--scenario', sc, '--seed', str(s),
                                  '--rho0-file', str(cal / 'calibration.json')], ds,
                                 run_dir / OUT_NAME[ds] / v / sc / f'seed_{s}', f'{ds} {v} {sc} seed {s}', load(v),
                                 rounds))
    return jobs


def run(a, kind):
    run_dir = (OUT / a.run_id).resolve()
    if OUT.resolve() not in run_dir.parents:
        raise SystemExit(f'{run_dir} is outside {OUT}: refused')
    if a.run_id == 'val' and (kind != 'val' or sorted(a.seeds) != VAL_SEEDS or a.rounds is not None):
        raise SystemExit('run id "val" is reserved for the pre-registered seeds 5-7 with the accepted 10 rounds')
    if kind == 'val' and set(a.seeds) & set(USED_SEEDS):
        raise SystemExit(f'seeds {sorted(set(a.seeds) & set(USED_SEEDS))} were used before; fresh seeds only')
    proto = protocol(a, kind)
    ppath = run_dir / 'protocol.json'
    if ppath.is_file():
        old = json.loads(ppath.read_text())
        if not a.resume and not a.dry_run:
            raise SystemExit(f'{ppath} exists: use --resume (same protocol) or a new --run-id')
        if old['fingerprint'] != proto['fingerprint']:
            raise SystemExit(f'--resume refused: fingerprint changed ({old["fingerprint"]} -> {proto["fingerprint"]})')
    design = dict(datasets=a.datasets, variants=a.variants, scenarios=a.scenarios, seeds=a.seeds)
    if not a.dry_run:
        run_dir.mkdir(parents=True, exist_ok=True)
        if not ppath.is_file():
            ppath.write_text(json.dumps(dict(proto, **design, created=time.strftime('%Y-%m-%dT%H:%M:%S')), indent=2))
            (run_dir / 'configs').mkdir(exist_ok=True)
            for c in configs():
                shutil.copy2(ROOT / c, run_dir / 'configs' / Path(c).name)
            shutil.copy2(ROOT / 'fresh_seed_validation' / 'PREREGISTRATION.md', run_dir / 'PREREGISTRATION.md')
    rounds = a.rounds if a.rounds is not None else ROUNDS
    jobs = jobs_for(run_dir, a.datasets, a.variants, a.scenarios, a.seeds, rounds)
    print(f'{run_dir}: {len(jobs)} jobs (fingerprint {proto["fingerprint"]}){" [dry-run]" if a.dry_run else ""}',
          flush=True)
    t0, count = time.time(), dict(done=0, skip=0, failed=0, dry=0)
    for i, (args, ds, out, label, params, rds) in enumerate(jobs, 1):
        if args[0] == 'train' and not a.dry_run and not Path(args[args.index('--rho0-file') + 1]).is_file():
            print(f'[{i}/{len(jobs)}] {label}: SKIPPED, calibration missing', flush=True)
            count['failed'] += 1
            continue
        if verify(out, proto['fingerprint'], params, rds) != 'done':
            print(f'[{i}/{len(jobs)}] {label} (elapsed {(time.time() - t0) / 60:.1f} min)', flush=True)
        count[call(a, proto, args, ds, out, label, params, rds)] += 1
    print(f"\n{run_dir}: done {count['done']}, skipped (verified complete) {count['skip']}, failed {count['failed']}"
          + (f", dry-run {count['dry']}" if a.dry_run else '') + f', total {(time.time() - t0) / 60:.1f} min')


def status(run_dir):
    run_dir = Path(run_dir)
    recs = list(run_dir.glob('*/*/*/seed_*/record.json'))
    errs = list(run_dir.glob('*/*/*/seed_*/error.json'))
    aside = list(run_dir.glob('*/*/*/seed_*_failed_*'))
    cals = list(run_dir.glob('*/calibration/seed_*/calibration.json'))
    p = run_dir / 'protocol.json'
    planned = ''
    if p.is_file():
        d = json.loads(p.read_text())
        planned = (f" of {len(d['datasets']) * len(d['variants']) * len(d['scenarios']) * len(d['seeds'])} planned "
                   f"({len(d['datasets']) * len(d['seeds'])} calibrations)")
    print(f'{run_dir}: training records {len(recs)}{planned}; calibrations {len(cals)}; error.json {len(errs)}; '
          f'moved-aside attempts {len(aside)}')
    for e in errs:
        print('  error:', e.parent, json.loads(e.read_text()).get('error', '')[:160])


def check(run_dir):
    """structural / mechanism checks of a run (no metric is judged)."""
    import csv
    import math
    from cross_dataset_diagnosis.world import OUT_NAME
    from cross_dataset_phase2.task import PER_ROUND
    from fresh_seed_validation.variants import load
    run_dir = Path(run_dir)
    proto = json.loads((run_dir / 'protocol.json').read_text())
    rounds = proto['rounds'] or ROUNDS
    problems, n = [], 0

    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return float('nan')

    for ds in proto['datasets']:
        for s in proto['seeds']:
            for sc in proto['scenarios']:
                worlds, first, splits = set(), {}, set()
                for v in proto['variants']:
                    out = run_dir / OUT_NAME[ds] / v / sc / f'seed_{s}'
                    tag = f'{ds} {v} {sc} seed {s}'
                    n += 1
                    params = load(v)
                    st = verify(out, proto['fingerprint'], params, rounds)
                    if st != 'done':
                        problems.append(f'{tag}: {st}')
                        continue
                    r = json.loads((out / 'record.json').read_text())
                    worlds.add(json.dumps(r['world'], sort_keys=True))
                    au = r['split_audit']
                    splits.add(json.dumps({k: au[k]['index_sha256_16']
                                           for k in ('guard_extra', 'dev', 'contrib', 'root')}))
                    if any(au['sample_overlap'].values()) or any(au['test_time_overlap'].values()):
                        problems.append(f'{tag}: split overlap {au["sample_overlap"]} {au["test_time_overlap"]}')
                    if au.get('guard_source') != params['guard_source'] or r.get('guard_source') != params['guard_source']:
                        problems.append(f'{tag}: guard source {au.get("guard_source")} != {params["guard_source"]}')
                    if au.get('guard_dev_sample_overlap') != 0:
                        problems.append(f'{tag}: guard rows overlap D_dev')
                    expect = dict(extra=au['guard_extra']['n'], contrib=au['contrib']['n'],
                                  root=r['root']['n_root'])[params['guard_source']]
                    if au['guard']['n'] != expect:
                        problems.append(f'{tag}: guard rows {au["guard"]["n"]} != expected {expect}')
                    if params['guard_source'] != 'extra' and au['guard']['index_sha256_16'] == \
                            au['guard_extra']['index_sha256_16']:
                        problems.append(f'{tag}: guard source {params["guard_source"]} still uses the extra rows')
                    if not isinstance(r.get('test'), dict) or not math.isfinite(num(r['test'].get('mae'))):
                        problems.append(f'{tag}: final test metrics missing / non-finite')
                    hist = json.loads((out / 'history.json').read_text())['history']
                    leaked = sorted(set(r.get('withheld_test_keys', [])) & {k for h in hist for k in h})
                    if leaked:
                        problems.append(f'{tag}: per-round test keys present in history {leaked[:5]}')
                    head = open(out / 'per_round.csv', encoding='utf-8').readline().strip().split(',')
                    lost = [k for k in PER_ROUND if k not in head]
                    if lost:
                        problems.append(f'{tag}: per-round fields missing {lost[:6]}')
                    names = [c[0] for c in params['candidates']]
                    ncand = 0
                    for h in hist:
                        rnd, cands = h.get('round'), h.get('p2_candidates') or []
                        ncand += len(cands)
                        if sorted({c['name'] for c in cands}) != sorted(names):
                            problems.append(f'{tag} r{rnd}: evaluated candidates {sorted({c["name"] for c in cands})} '
                                            f'!= registered {names}')
                        if any(c['step'] > 1.0 + 1e-12 for c in cands):
                            problems.append(f'{tag} r{rnd}: step > 1')
                        if any(c['weight_sum'] > 1.0 + 1e-6 for c in cands):
                            problems.append(f'{tag} r{rnd}: candidate weight mass > 1 (renormalisation?)')
                        if h.get('selected_candidate') not in (None, *names):
                            problems.append(f'{tag} r{rnd}: selected {h.get("selected_candidate")} not registered')
                        if params['broadcast'] == 'all' and h.get('selected_base_equals_theta_fraction') != 1.0:
                            problems.append(f'{tag} r{rnd}: a selected client trained from a stale base')
                        if h.get('all_candidates_rejected') and not h.get('noop_round'):
                            problems.append(f'{tag} r{rnd}: all candidates rejected but the model moved')
                        if params['guard'] != 'none' and not h.get('all_candidates_rejected') and \
                                not h.get('selected_guard_pass'):
                            problems.append(f'{tag} r{rnd}: a guard-failing candidate was applied')
                        if h.get('commit_called') and not h.get('commit_bound_digest'):
                            problems.append(f'{tag} r{rnd}: commit without the bound digest')
                        hm, mm = num(h.get('honest_weight_mass_zero_filled')), num(h.get('malicious_weight_mass_zero_filled'))
                        fm = num(h.get('final_weight_sum'))
                        if math.isfinite(fm) and abs(hm + mm - fm) > 1e-6:
                            problems.append(f'{tag} r{rnd}: honest + malicious mass {hm + mm} != final {fm}')
                    with open(out / 'per_candidate.csv', encoding='utf-8') as fh:
                        rows = list(csv.DictReader(fh))
                    if len(rows) != ncand:
                        problems.append(f'{tag}: per_candidate.csv rows {len(rows)} != {ncand}')
                    first[v] = (hist[0].get('xd_selected_clients'), hist[0].get('rng_fingerprint'))
                if len(worlds) > 1:
                    problems.append(f'{ds} {sc} seed {s}: world identity differs across variants')
                if len(splits) > 1:
                    problems.append(f'{ds} {sc} seed {s}: data partition differs across variants')
                if len({json.dumps(x) for x in first.values()}) > 1:
                    problems.append(f'{ds} {sc} seed {s}: round-1 client sampling / RNG state differs across variants')
    print(f'{run_dir}: {n} tasks checked; problems {len(problems)}')
    for p in problems:
        print('  -', p)
    return not problems


def main():
    from cross_dataset_diagnosis.world import SCENARIOS
    from fresh_seed_validation.variants import VARIANTS
    scen7 = list(SCENARIOS)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('plan')
    sub.add_parser('selftest')
    defaults = dict(
        smoke=dict(datasets=['hsr'], variants=list(VARIANTS), scenarios=['pa_0.50'], seeds=[5], rounds=2,
                   run_id=None),
        val=dict(datasets=['hsr', 'pems03'], variants=list(VARIANTS), scenarios=scen7, seeds=VAL_SEEDS, rounds=None,
                 run_id='val'))
    for name, d in defaults.items():
        s = sub.add_parser(name)
        s.add_argument('--device', default='cuda:0')
        s.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
        s.add_argument('--data-dir', dest='data_dir', default='data')
        s.add_argument('--datasets', nargs='+', choices=['hsr', 'pems03'], default=d['datasets'])
        s.add_argument('--variants', nargs='+', choices=VARIANTS, default=d['variants'])
        s.add_argument('--scenarios', nargs='+', choices=scen7, default=d['scenarios'])
        s.add_argument('--seeds', type=int, nargs='+', default=d['seeds'])
        s.add_argument('--rounds', type=int, default=d['rounds'])
        s.add_argument('--run-id', default=d['run_id'] or f'smoke_{time.strftime("%Y%m%d_%H%M%S")}')
        s.add_argument('--dry-run', action='store_true')
        s.add_argument('--resume', action='store_true')
        s.add_argument('--retry-failed', action='store_true')
    s = sub.add_parser('check')
    s.add_argument('run')
    s = sub.add_parser('status')
    s.add_argument('run', nargs='?', default=str(OUT / 'val'))
    s = sub.add_parser('summarize')
    s.add_argument('run', nargs='?', default=str(OUT / 'val'))
    a = ap.parse_args()
    if a.cmd == 'plan':
        n = 2 * len(VARIANTS) * len(scen7) * len(VAL_SEEDS)
        print(f'val  : hsr, pems03 x {list(VARIANTS)} x {scen7} x seeds {VAL_SEEDS} = {n} runs + '
              f'{2 * len(VAL_SEEDS)} calibrations (10 rounds)')
        print(f'smoke: hsr x {list(VARIANTS)} x pa_0.50 x seed 5, 2 rounds = {len(VARIANTS)} runs + 1 calibration')
    elif a.cmd == 'selftest':
        sys.exit(subprocess.call([sys.executable, '-m', 'fresh_seed_validation.selftest'], cwd=ROOT))
    elif a.cmd == 'check':
        sys.exit(0 if check(a.run) else 1)
    elif a.cmd == 'status':
        status(a.run)
    elif a.cmd == 'summarize':
        from fresh_seed_validation.summarize import summarize
        summarize(Path(a.run))
    else:
        LOGS.mkdir(parents=True, exist_ok=True)
        run(a, a.cmd)


if __name__ == '__main__':
    main()
