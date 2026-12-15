"""Frozen PA=90%, seed-0 trust-soft task gate verification (validation only).

The task gate is implemented in TrustAnchoredSIChainFL. This entry point
never calls experiment.evaluate(), which would read the held-out test split.
"""
import argparse
import copy
import hashlib
import math
from pathlib import Path
import statistics

import torch
from torch.nn.utils import vector_to_parameters as v2p

import run_rare_event_attack_baseline_comparison as attack_runner
import run_rare_event_baseline_comparison as clean
import run_trust_anchored_sichainfl_ablation as ablation
from trust_anchored_sichainfl import TrustAnchoredSIChainFL


ROUND_FIELDS = (
    'round', 'eval_split', 'eval_subset_hash', 'loss', 'mae', 'rmse',
    'event_mae_all', 'event_mae_onset', 'event_mae_continuation',
    'auprc_all', 'auprc_onset', 'auprc_continuation',
    'mcc_all', 'mcc_onset', 'mcc_continuation',
    'n_samples', 'n_event', 'n_onset', 'n_continuation',
    'task_candidate_count', 'task_pass_count',
    'honest_task_pass_count', 'malicious_task_pass_count',
    'pre_gate_weight_mass', 'surviving_weight_mass',
    'effective_malicious_weight_mass',
    'effective_honest_weight_mass', 'ess', 'zero_update_round',
    'rho_raw', 'rho_calibrated', 'commit_ok')
CLIENT_FIELDS = (
    'round', 'client_id', 'is_malicious', 'path_type',
    'pre_gain_weight', 'root_cosine',
    'task_utility_before', 'task_utility_after',
    'task_utility_gain', 'task_pass', 'final_weight')


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--amp', dest='amp', action='store_true')
    parser.add_argument('--no-amp', dest='amp', action='store_false')
    parser.set_defaults(amp=True)
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--artifact-dir', default='rare_event_artifacts')
    parser.add_argument('--clean-out', type=Path,
                        default=Path('results/pems03_rare_baseline_comparison'))
    parser.add_argument('--attack-out', type=Path,
                        default=Path('results/pems03_rare_attack_baseline_comparison'))
    parser.add_argument('--out', type=Path,
                        default=Path('results/pems03_trust_soft_task_gate'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args(argv)
    if args.resume and args.force:
        parser.error('--resume and --force cannot be combined')
    if args.out.resolve() != Path(
            'results/pems03_trust_soft_task_gate').resolve():
        parser.error('this frozen run requires '
                     '--out results/pems03_trust_soft_task_gate')
    args.attack, args.mal_frac = 'pa', .90
    return args


def _configuration(args):
    config = attack_runner._config(
        ablation._attack_args(args), 'pa', .90, 'sichainfl', 0)
    config.out = str(args.out)
    config.trust_variant = 'trust_soft_task_gate'
    config.trust_soft_gamma = 1.0
    config.trust_threshold = 0.0
    config.rescue_weight_eps = 1e-12
    if (config.dataset != 'pems03' or config.seed != 0 or
            config.rounds != 10 or config.val_size != 1000 or
            config.eval_seed != 2025 or config.event_seed != 2025 or
            config.partition_seed != 2025 or
            config.rare_utility != 'full' or
            config.rare_lambda != .5 or
            config.rare_event_mae_weight != .75 or
            config.rare_auprc_weight != .20 or
            config.rare_mcc_weight != .05):
        raise RuntimeError('Frozen task-gate scientific configuration changed')
    return config


def _validation_metrics(experiment):
    """Read-only validation1000 report; never call the test evaluator."""
    cuda_devices = (list(range(torch.cuda.device_count()))
                    if experiment.dev.type == 'cuda' else [])
    theta_before = experiment.theta.detach().clone()
    model_before = {name: value.detach().clone() for name, value in
                    experiment.model.state_dict().items()}
    modes_before = [module.training for module in
                    experiment.model.modules()]
    with torch.random.fork_rng(devices=cuda_devices):
        with torch.no_grad():
            temporary = copy.deepcopy(experiment.model)
            temporary.eval()
            v2p(theta_before.clone(), temporary.parameters())
            metrics, _ = experiment._task_validation_state(
                temporary, theta_before)
    if (not torch.equal(experiment.theta, theta_before) or
            any(not torch.equal(value, model_before[name])
                for name, value in experiment.model.state_dict().items()) or
            any(module.training != old for module, old in
                zip(experiment.model.modules(), modes_before))):
        raise RuntimeError('Validation reporting changed training state')
    return metrics


def _source_hash():
    digest = hashlib.sha256()
    digest.update(ablation._source_hash().encode('ascii'))
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def main(argv=None):
    args = arguments(argv)
    output = args.out
    manifest_path = output / 'experiment_config.json'
    round_path = output / 'per_round.csv'
    client_path = output / 'task_gate_client_diagnostics.csv'
    summary_path = output / 'summary.json'
    expected = (manifest_path, round_path, client_path, summary_path)
    if args.resume and summary_path.is_file():
        if not all(path.is_file() for path in expected):
            raise RuntimeError('Incomplete task-gate output; rerun with '
                               '--force and without --resume')
        saved = clean._read(summary_path)
        if saved.get('completed') is True:
            print(f'[SKIP] complete frozen task-gate result: {output}',
                  flush=True)
            return
    if output.is_dir() and any(output.iterdir()) and not args.force:
        raise RuntimeError(f'{output}: nonempty or incomplete; use '
                           '--force without --resume to archive known files')
    if args.force:
        for path in expected:
            clean._archive(path)

    cfg = _configuration(args)
    clean_manifest, _ = attack_runner._clean_reference(
        ablation._attack_args(args), 'sichainfl', 0)
    cfg.rho0_fixed = float(clean_manifest['rho0'])
    experiment = TrustAnchoredSIChainFL(cfg)
    manifest = ablation._manifest(
        args, cfg, cfg.trust_variant, experiment,
        clean_manifest, _source_hash())
    _, _, historical, _, checks = ablation._checked_historical(
        args, cfg, current=manifest)
    print('[HISTORICAL FAIRNESS] ' + ' '.join(
        f'{name}={item["status"]}' for name, item in checks.items()),
        flush=True)

    rounds, clients, selections = [], [], []
    for round_idx in range(cfg.rounds):
        info = experiment.round(round_idx)
        selected = list(map(int, info['selected_client_ids']))
        selections.append(selected)
        metrics = _validation_metrics(experiment)
        row = dict(round=round_idx + 1, eval_split='val',
                   eval_subset_hash=manifest['eval_subset_hash'],
                   **{name: metrics[name] for name in (
                       'loss', 'mae', 'rmse', 'event_mae_all',
                       'event_mae_onset', 'event_mae_continuation',
                       'auprc_all', 'auprc_onset',
                       'auprc_continuation', 'mcc_all', 'mcc_onset',
                       'mcc_continuation', 'n_samples', 'n_event',
                       'n_onset', 'n_continuation')},
                   **{name: info[name] for name in (
                       'task_candidate_count', 'task_pass_count',
                       'honest_task_pass_count',
                       'malicious_task_pass_count',
                       'pre_gate_weight_mass', 'surviving_weight_mass',
                       'effective_malicious_weight_mass',
                       'effective_honest_weight_mass', 'ess',
                       'zero_update_round', 'rho_raw', 'rho_calibrated',
                       'commit_ok')})
        if set(row) != set(ROUND_FIELDS):
            raise RuntimeError('Per-round task-gate row differs from schema')
        rounds.append(row)
        for client in info['task_gate_client_diagnostics']:
            item = {'round': round_idx + 1,
                    **{name: client[name] for name in CLIENT_FIELDS
                       if name != 'round'}}
            if set(item) != set(CLIENT_FIELDS):
                raise RuntimeError('Client task-gate row differs from schema')
            clients.append(item)
        print(f'[ROUND {round_idx + 1}] val_mae={row["mae"]:.6f} '
              f'candidates={row["task_candidate_count"]} '
              f'passed={row["task_pass_count"]} '
              f'mass={row["surviving_weight_mass"]:.6f}', flush=True)

    previous_selections = historical.get('selected_client_ids_by_round')
    if previous_selections is None:
        print('[SELECTION CHECK] UNAVAILABLE: historical baseline did not '
              'save selected_client_ids_by_round', flush=True)
    if (previous_selections is not None and
            previous_selections != selections):
        raise RuntimeError('Selected clients differ from the seed-0 '
                           'historical trajectory; no result was saved')
    for row in rounds:
        if (row['surviving_weight_mass'] < 0. or
                row['surviving_weight_mass'] > 1. + 1e-6 or
                row['surviving_weight_mass'] >
                row['pre_gate_weight_mass'] + 1e-6):
            raise RuntimeError('Task gate did not preserve pre-gate mass')
        if row['task_pass_count'] == 0 and not row['zero_update_round']:
            raise RuntimeError('No task-pass clients but update was nonzero')
    summary = dict(
        completed=True, variant='trust_soft_task_gate',
        diagnostic_first_run=True, attack='pa', mal_frac=.90, seed=0,
        rounds=cfg.rounds, eval_split='val',
        test_evaluation_executed=False,
        eval_subset_hash=manifest['eval_subset_hash'],
        event_realization_hash=manifest['event_realization_hash'],
        partition_hash=manifest['partition_hash'],
        malicious_client_hash=manifest['malicious_client_hash'],
        root_subset_hash=manifest['root_subset_hash'],
        initial_model_hash=manifest['initial_model_hash'],
        selected_client_ids_by_round=selections,
        selection_match_historical=(previous_selections is not None),
        final_validation_metrics={name: rounds[-1][name] for name in (
            'loss', 'mae', 'rmse', 'event_mae_all',
            'event_mae_onset', 'event_mae_continuation',
            'auprc_continuation', 'mcc_continuation')},
        totals=dict(
            task_candidates=sum(row['task_candidate_count'] for row in rounds),
            task_pass=sum(row['task_pass_count'] for row in rounds),
            zero_update_rounds=sum(row['zero_update_round'] for row in rounds)),
        averages={name: statistics.mean(float(row[name]) for row in rounds)
                  for name in ('pre_gate_weight_mass',
                               'surviving_weight_mass',
                               'effective_malicious_weight_mass',
                               'effective_honest_weight_mass', 'ess')},
        manifest_sha256=clean._hash_parts(manifest))
    if any(not math.isfinite(value) for value in summary['averages'].values()):
        raise RuntimeError('Non-finite task-gate summary')
    clean._json(manifest_path, manifest)
    clean._csv(round_path, rounds, ROUND_FIELDS)
    clean._csv(client_path, clients, CLIENT_FIELDS)
    clean._json(summary_path, summary)  # Completion marker last.
    if not all(path.is_file() for path in expected):
        raise RuntimeError('Frozen task-gate outputs were not written')
    print(f'[COMPLETE] {output}', flush=True)


if __name__ == '__main__':
    main()
