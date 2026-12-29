"""One task per process (GPU only).
  python -m cross_dataset_diagnosis.task calibrate --dataset D --seed K --out DIR        -> DIR/calibration.json
  python -m cross_dataset_diagnosis.task train --dataset D --variant V --scenario S --seed K --rho0-file F --out DIR
        -> DIR/record.json, DIR/per_round.csv, DIR/history.json
record.json 'validation' = final metrics on the INDEPENDENT validation subset (val minus the 100-sample trusted root):
the only metrics used for selection. 'test' is reported for background only. Failures write DIR/error.json."""
import argparse
import csv
import json
import math
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hsr_taskgate_matrix.task import env, write_json  # noqa: E402

BASE = ('dataset', 'variant', 'seed', 'scenario', 'attack_type', 'attack_ratio', 'round')
PER_ROUND = (
    'selected_clients', 'rho_raw', 'rho0', 'rho_calibrated', 'committee_acceptance_rate', 'detector_acceptance_rate',
    'honest_cosine_mean', 'honest_cosine_std', 'honest_cosine_median', 'honest_nonpositive_cosine_ratio',
    'malicious_cosine_mean', 'malicious_cosine_std', 'malicious_nonpositive_cosine_ratio', 'honest_trust_mean',
    'malicious_trust_mean', 'honest_raw_trust_mean', 'all_trust_zero', 'all_phi_nonpositive', 'root_update_norm',
    'xd_candidates', 'xd_honest_candidates', 'xd_malicious_candidates', 'honest_gate_acceptance_rate',
    'malicious_gate_acceptance_rate', 'honest_gate_gain_mean', 'malicious_gate_gain_mean', 'overall_mae_gain',
    'event_mae_gain', 'auprc_gain', 'mcc_gain', 'rare_gain', 'objective_conflict_rate',
    'tiny_negative_rejection_count', 'task_reconstruction_error', 'joint_task_gain', 'joint_gate_utility_gain',
    'joint_overall_gain', 'joint_negative_all_single_positive', 'pre_gate_weight_sum', 'post_gate_weight_sum',
    'final_weight_sum', 'honest_weight_mass', 'malicious_weight_mass', 'honest_acceptance_rate',
    'malicious_acceptance_rate', 'effective_client_count', 'max_client_weight', 'mean_client_update_norm',
    'median_client_update_norm', 'fedavg_update_norm', 'final_update_norm', 'update_norm_ratio', 'noop_round',
    'zero_mass_round', 'rescue_path_used', 'consensus_success', 'shapley_players', 'task_path_type',
    'validation_mae_before', 'validation_mae_after', 'validation_event_mae', 'validation_event_mae_continuation',
    'validation_auprc', 'validation_mcc', 'honest_phi_round_mean', 'malicious_phi_round_mean', 'honest_Phi_mean',
    'malicious_Phi_mean', 'xd_round_runtime', 'xd_diagnostic_overhead', 'mae')


def _cell(v):
    if isinstance(v, float) and not math.isfinite(v):
        return 'NaN'
    if isinstance(v, list):
        return ' '.join(map(str, v))
    return '' if v is None else v


def root_composition(exp):
    """which validation rows / events the trusted root holds (diagnostic only)."""
    import numpy as np
    import torch
    root = np.unique(np.asarray(exp.root, dtype=np.int64))
    _, target = exp.d.get('val', root)
    event = target['s'].bool()
    cont = torch.as_tensor(exp.d.event_type_masks['val']['continuation'], dtype=torch.bool,
                           device=event.device)[torch.as_tensor(root, device=event.device)]
    n_val = int(exp.d.n['val'])
    cover = {}
    if hasattr(exp.d, 'S') and 'val' in getattr(exp.d, 'S', {}):          # graph data: a sample = (station, time)
        c_all, t_all = (np.asarray(x.cpu() if hasattr(x, 'cpu') else x) for x in exp.d.S['val'])
        cover = dict(root_n_stations=int(len(np.unique(c_all[root]))), val_n_stations=int(len(np.unique(c_all))),
                     root_n_times=int(len(np.unique(t_all[root]))), val_n_times=int(len(np.unique(t_all))),
                     root_time_span=[int(t_all[root].min()), int(t_all[root].max())],
                     val_time_span=[int(t_all.min()), int(t_all.max())])
    return dict(n_root=int(len(root)), n_val=n_val, **cover, root_index_min=int(root.min()), root_index_max=int(root.max()),
                root_index_quartiles=[float(q) for q in np.quantile(root, [.25, .5, .75])],
                root_n_event=int(event.sum().item()), root_n_continuation=int(cont.sum().item()),
                root_event_ratio=float(event.float().mean().item()),
                val_event_ratio=float(torch.cat([exp.d.get('val', b)[1]['s'].bool().flatten() for b in
                                                 np.array_split(np.arange(n_val), max(1, n_val // 2048))])
                                      .float().mean().item()))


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
    from cross_dataset_diagnosis import world as W
    from cross_dataset_diagnosis.method import DiagnosticSIChainFL
    if not a.device.startswith('cuda'):
        raise SystemExit('GPU only (no CPU training)')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA not available; refusing to fall back to CPU')
    work = a.out / 'work'
    started = time.strftime('%Y-%m-%dT%H:%M:%S')
    t0 = time.perf_counter()

    if a.kind == 'calibrate':
        cfg = W.calibration_cfg(a, a.dataset, a.seed, work, a.rounds)
        exp = W.construct(a.dataset, cfg, calibration=True)
        ident = W.world_identity(exp)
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

    if a.scenario not in W.SCENARIOS:
        raise SystemExit(f'unknown scenario {a.scenario}')
    cal = json.loads(a.rho0_file.read_text())
    if (cal.get('status') != 'ok' or cal.get('seed') != a.seed or cal.get('dataset') != a.dataset
            or cal.get('fingerprint') != a.fingerprint):
        raise RuntimeError(f'{a.rho0_file}: calibration of another dataset / seed / protocol')
    cfg = W.train_cfg(a, a.dataset, a.variant, a.scenario, a.seed, work, a.rounds, cal['rho0'])
    exp = W.construct(a.dataset, cfg)
    if not isinstance(exp, DiagnosticSIChainFL):
        raise RuntimeError('unexpected class')
    ident = W.world_identity(exp)
    attack, ratio = W.SCENARIOS[a.scenario]
    if len(ident['malicious']) != round(ratio * cfg.n_clients):
        raise RuntimeError(f'{len(ident["malicious"])} malicious clients, expected {round(ratio * cfg.n_clients)}')
    root_info = root_composition(exp)
    result = exp.run(log=lambda row: None)
    hist = result['history']
    final_val = exp._xd_restore(exp._xd_val_metrics, exp.theta)
    with open(a.out / 'per_round.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=[*BASE, *PER_ROUND])
        w.writeheader()
        for h in hist:
            base = dict(dataset=a.dataset, variant=a.variant, seed=a.seed, scenario=a.scenario, attack_type=attack,
                        attack_ratio=ratio, round=h.get('round'))
            w.writerow({**base, **{k: _cell(h.get(k if k != 'selected_clients' else 'xd_selected_clients'))
                                   for k in PER_ROUND}})
    write_json(a.out / 'history.json', dict(dataset=a.dataset, variant=a.variant, scenario=a.scenario, seed=a.seed,
                                            history=hist))
    import run_rare_event_baseline_comparison as clean
    write_json(a.out / 'record.json', dict(
        status='ok', dataset=a.dataset, variant=a.variant, params=cfg.xd_params, scenario=a.scenario,
        attack=attack, mal_frac=ratio, seed=a.seed, rounds=cfg.rounds, n_rounds_logged=len(hist),
        n_clients=cfg.n_clients, frac=cfg.frac, rho0=cal['rho0'], dp=cfg.dp, clip=cfg.clip,
        validation=final_val, test={k: result['final'].get(k) for k in clean.METRICS},
        test_mae_per_round=[h.get('mae') for h in hist], root=root_info, world=ident,
        fingerprint=a.fingerprint, started=started, seconds=time.perf_counter() - t0,
        round_runtime_mean=sum(h.get('xd_round_runtime', 0.) for h in hist) / max(1, len(hist)),
        environment=env(), argv=sys.argv[1:]))
    print(f"[DONE] {a.dataset} {a.variant} {a.scenario} seed {a.seed}: val mae {final_val['mae']:.5f} "
          f"test mae {result['final'].get('mae')}", flush=True)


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
