"""One fresh-seed validation task per process (GPU only; never falls back to CPU).

  python -m fresh_seed_validation.task calibrate --dataset D --seed K --artifact-dir A --out DIR   -> calibration.json
  python -m fresh_seed_validation.task train --dataset D --variant P3C --scenario S --seed K --rho0-file F
                                           --artifact-dir A --out DIR
      -> record.json, per_round.csv, per_candidate.csv, history.json, split_audit.json   (failure: error.json)

Identical to guard_budget.task (same world, same GuardBudgetSIChainFL, same per-round / per-candidate logs) except:
  * the variant comes from fresh_seed_validation.variants (P0, P3, P3C, V0S);
  * the algorithm is frozen, so the FINAL test metrics of the unchanged core are stored in record['test'] (post-freeze
    reporting only, exactly as Phase 3; no decision reads them). Per-round test values are still kept out of every log.
"""
import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hsr_taskgate_matrix.task import env, write_json  # noqa: E402
from cross_dataset_diagnosis.task import root_composition  # noqa: E402
from cross_dataset_phase2.task import BASE, CAND_FIELDS, PER_ROUND, _cell  # noqa: E402
from guard_budget.task import construct  # noqa: E402

TEST_NOTE = 'post-freeze report only (final model); never read by any fresh-seed validation decision'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=('calibrate', 'train'))
    ap.add_argument('--dataset', required=True, choices=('hsr', 'pems03'))
    ap.add_argument('--variant', default=None)
    ap.add_argument('--scenario', default='clean')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--rounds', type=int, default=None, help='None = accepted protocol (10)')
    ap.add_argument('--rho0-file', dest='rho0_file', type=Path, default=None)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--data-dir', dest='data_dir', default='data')
    ap.add_argument('--artifact-dir', dest='artifact_dir', required=True)
    ap.add_argument('--fingerprint', default='')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()

    import torch
    import cross_dataset_diagnosis.world as XW
    import run_rare_event_baseline_comparison as clean
    from fresh_seed_validation.variants import configure
    if not a.device.startswith('cuda'):
        raise SystemExit('GPU only (no CPU training)')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA not available; refusing to fall back to CPU')
    work = a.out / 'work'
    started = time.strftime('%Y-%m-%dT%H:%M:%S')
    t0 = time.perf_counter()

    if a.kind == 'calibrate':
        cfg = XW.calibration_cfg(a, a.dataset, a.seed, work, a.rounds)
        exp = construct(a.dataset, cfg, calibration=True)
        ident = XW.world_identity(exp)
        result = exp.run(log=lambda row: None)
        rho0 = float(result['rho0_final'])
        if not 0 <= rho0 < 1:
            raise RuntimeError(f'invalid rho0 {rho0}')
        write_json(a.out / 'calibration.json', dict(
            status='ok', dataset=a.dataset, seed=a.seed, rho0=rho0, rounds=cfg.rounds,
            observations=result.get('rho0_observations'), world=ident, fingerprint=a.fingerprint,
            started=started, seconds=time.perf_counter() - t0, environment=env(), argv=sys.argv[1:]))
        print(f'[DONE] calibration {a.dataset} seed {a.seed}: rho0 {rho0:.6g}', flush=True)
        return

    if a.scenario not in XW.SCENARIOS:
        raise SystemExit(f'unknown scenario {a.scenario}')
    cal = json.loads(a.rho0_file.read_text())
    if (cal.get('status') != 'ok' or cal.get('seed') != a.seed or cal.get('dataset') != a.dataset
            or cal.get('fingerprint') != a.fingerprint):
        raise RuntimeError(f'{a.rho0_file}: calibration of another dataset / seed / protocol')
    cfg = XW.TW.train_cfg(a, a.dataset, XW.GATE, a.scenario, a.seed, work, a.rounds, cal['rho0'])
    cfg = configure(cfg, a.variant)
    exp = construct(a.dataset, cfg)
    ident = XW.world_identity(exp)
    attack, ratio = XW.SCENARIOS[a.scenario]
    if len(ident['malicious']) != round(ratio * cfg.n_clients):
        raise RuntimeError(f'{len(ident["malicious"])} malicious clients, expected {round(ratio * cfg.n_clients)}')
    root_info = root_composition(exp)
    result = exp.run(log=lambda row: None)
    keep = exp._p2_info_keys | {'round'}
    hist = list(exp._p2_infos)                     # round info only: no per-round test metric enters the logs
    if len(hist) != len(result['history']):
        raise RuntimeError(f'{len(hist)} round infos vs {len(result["history"])} history rows')
    withheld = sorted({k for h in result['history'] for k in h} - keep)
    test = {k: result['final'].get(k) for k in clean.METRICS}
    final_val = exp._xd_restore(exp._xd_val_metrics, exp.theta)
    final_dev = exp._p2_eval(exp.theta, 'dev')
    final_guard = exp._p2_eval(exp.theta, 'guard')
    with open(a.out / 'per_round.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=[*BASE, *PER_ROUND])
        w.writeheader()
        for h in hist:
            base = dict(dataset=a.dataset, variant=a.variant, seed=a.seed, scenario=a.scenario, attack_type=attack,
                        attack_ratio=ratio, round=h.get('round'))
            w.writerow({**base, **{k: _cell(h.get(k if k != 'selected_clients' else 'xd_selected_clients'))
                                   for k in PER_ROUND}})
    with open(a.out / 'per_candidate.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'variant', 'scenario', 'seed', *CAND_FIELDS])
        w.writeheader()
        for h in hist:
            for c in h.get('p2_candidates') or []:
                row = dict(dataset=a.dataset, variant=a.variant, scenario=a.scenario, seed=a.seed, round=h['round'],
                           selected=(c['name'] == h.get('selected_candidate')
                                     and float(c['step']) == float(h.get('selected_step_size') or -1)),
                           **{k: c.get(k) for k in CAND_FIELDS if k not in ('round', 'selected')})
                w.writerow({k: _cell(v) for k, v in row.items()})
    write_json(a.out / 'history.json', dict(dataset=a.dataset, variant=a.variant, scenario=a.scenario, seed=a.seed,
                                            withheld_test_keys=withheld, history=hist))
    write_json(a.out / 'split_audit.json', exp.p2_split_audit)
    write_json(a.out / 'record.json', dict(
        status='ok', phase='fresh_seed_validation', dataset=a.dataset, variant=a.variant, params=cfg.p2_params,
        guard_source=cfg.p2_params['guard_source'], scenario=a.scenario, attack=attack, mal_frac=ratio, seed=a.seed,
        rounds=cfg.rounds, n_rounds_logged=len(hist), n_clients=cfg.n_clients, frac=cfg.frac, rho0=cal['rho0'],
        dp=cfg.dp, clip=cfg.clip, validation=final_val, dev=final_dev, guard=final_guard,
        test=test, test_note=TEST_NOTE,
        withheld_test_keys=withheld, root=root_info, world=ident, split_audit=exp.p2_split_audit,
        fingerprint=a.fingerprint, started=started, seconds=time.perf_counter() - t0,
        round_runtime_mean=sum(h.get('xd_round_runtime', 0.) for h in hist) / max(1, len(hist)),
        total_runtime_mean=sum(h.get('total_runtime', 0.) for h in hist) / max(1, len(hist)),
        environment=env(), argv=sys.argv[1:]))
    print(f"[DONE] {a.dataset} {a.variant} {a.scenario} seed {a.seed}: dev mae {final_dev['mae']:.5f} "
          f"val mae {final_val['mae']:.5f}", flush=True)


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
