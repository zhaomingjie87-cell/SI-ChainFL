"""One task per process (GPU only; never falls back to CPU).

  python -m cross_dataset_phase2.task calibrate --dataset D --seed K --artifact-dir A --out DIR   -> calibration.json
  python -m cross_dataset_phase2.task train --dataset D --variant P3 --scenario S --seed K --rho0-file F
                                          --artifact-dir A --out DIR
      -> record.json, per_round.csv, per_candidate.csv, history.json, split_audit.json   (failure: error.json)

The world / configuration is exactly the Phase 1 one (taskgate_v2.world via cross_dataset_diagnosis.world) plus the
Phase 2 variant (variants.configure). Calibration builds the unchanged CalibratedRareEventFL (3 clean rounds).
TEST METRICS ARE WITHHELD in Phase 2A: the unchanged core loop evaluates the test split each round in memory, but every
key that is not part of the round's aggregation info is removed before anything is written; record['test'] is a note.
"""
import argparse
import csv
import json
import math
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hsr_taskgate_matrix.task import env, write_json  # noqa: E402
from cross_dataset_diagnosis.task import PER_ROUND as XD_PER_ROUND, root_composition  # noqa: E402
from broadcast_sweep.method import BS_KEYS  # noqa: E402
from cross_dataset_phase2.method import P2_ROUND_KEYS  # noqa: E402

BASE = ('dataset', 'variant', 'seed', 'scenario', 'attack_type', 'attack_ratio', 'round')
PER_ROUND = (*[k for k in XD_PER_ROUND if k != 'mae'], *BS_KEYS, *P2_ROUND_KEYS)
CAND_FIELDS = ('round', 'name', 'beta', 'lambda_gate', 'step', 'detector_only', 'weight_sum', 'norm', 'norm_ref',
               'norm_bound', 'root_norm', 'norm_ratio', 'finite', 'mae', 'event_mae', 'event_mae_continuation', 'auprc', 'mcc', 'overall_gain',
               'rare_gain', 'guard_pass', 'rejection_reason', 'selected', 'detector_rejected_mass',
               'nonpositive_phi_mass', 'n_accepted', 'honest_mass', 'malicious_mass', 'weights')


def _cell(v):
    if isinstance(v, float) and not math.isfinite(v):
        return 'NaN'
    if isinstance(v, (list, tuple)):
        return ' '.join(map(str, v))
    return '' if v is None else v


def construct(dataset, cfg, calibration=False):
    import cross_dataset_diagnosis.world as XW
    if calibration:
        return XW.construct(dataset, cfg, calibration=True)
    if dataset == 'hsr':
        from incentive_hsr.world import hsr_world
        ctx = hsr_world()
    else:
        ctx = nullcontext()
    with ctx:
        from cross_dataset_phase2.method import Phase2SIChainFL
        return Phase2SIChainFL(cfg)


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
    from cross_dataset_phase2.variants import configure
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
    hist = list(exp._p2_infos)                     # round info only: no test metric can enter the written history
    if len(hist) != len(result['history']):
        raise RuntimeError(f'{len(hist)} round infos vs {len(result["history"])} history rows')
    withheld = sorted({k for h in result['history'] for k in h} - keep)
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
        status='ok', dataset=a.dataset, variant=a.variant, params=cfg.p2_params, scenario=a.scenario,
        attack=attack, mal_frac=ratio, seed=a.seed, rounds=cfg.rounds, n_rounds_logged=len(hist),
        n_clients=cfg.n_clients, frac=cfg.frac, rho0=cal['rho0'], dp=cfg.dp, clip=cfg.clip,
        validation=final_val, dev=final_dev, guard=final_guard,
        test='withheld in Phase 2A (computed in memory by the unchanged core loop, never stored or used)',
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
