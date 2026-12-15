"""Opt-in PEMS03 trust-anchor ablation; the original reuses a historical run.

Only trust variants train. The root subset is the existing FLTrust validation
subset, never the held-out test split.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np

import run_rare_event_attack_baseline_comparison as attack_runner
import run_rare_event_baseline_comparison as clean
from trust_anchored_sichainfl import TrustAnchoredSIChainFL
from trust_weight_audit import audit_round


SCHEMA = 'pems03_trust_anchored_sichainfl_ablation_v1'
LEGACY_VARIANTS = ('original', 'trust_gate', 'trust_clip',
                   'trust_shapley', 'trust_safe')
NEW_VARIANTS = ('trust_soft', 'trust_gate_minimal_safe', 'trust_soft_rescue',
                'trust_soft_gain_rescue', 'trust_soft_gain_gate',
                'trust_soft_task_gate')
VARIANTS = LEGACY_VARIANTS + NEW_VARIANTS
TASK_GATE_CLIENT_FIELDS = (
    'round', 'client_id', 'is_malicious', 'path_type',
    'pre_gain_weight', 'root_cosine',
    'task_utility_before', 'task_utility_after',
    'task_utility_gain', 'task_pass', 'final_weight')
TASK_GATE_SUMMARY_FIELDS = (
    'task_candidates', 'task_pass', 'zero_update_rounds',
    'surviving_weight_mass', 'effective_malicious_weight_mass',
    'effective_honest_weight_mass', 'task_gate_ess')
FAIRNESS_FIELDS = (
    'event_realization_hash', 'partition_hash', 'eval_subset_hash',
    'malicious_client_hash', 'root_subset_hash', 'initial_model_hash')
TABLE_FIELDS = (
    'variant', 'result_source', 'mae', 'rmse',
    'event_mae_continuation',
    'auprc_continuation', 'mcc_continuation',
    'malicious_trust_pass_fraction', 'honest_trust_pass_fraction',
    'malicious_weight_mass', 'honest_weight_mass',
    'effective_malicious_weight_fraction',
    'ess', 'rho_raw', 'rho_calibrated', 'safe_mode_rounds',
    'malicious_root_cosine_mean', 'honest_root_cosine_mean',
    'normal_mae', 'event_mae_all', 'event_mae_onset',
    'auprc_all', 'auprc_onset', 'mcc_all', 'mcc_onset',
    'zero_weight_rounds_before_rescue', 'zero_weight_rounds_after_rescue',
    'rescue_triggered_rounds', 'rescue_success_rounds',
    'rescue_failed_rounds', 'rescue_success_rate',
    'mean_rescue_candidate_count', 'malicious_rescue_weight_mass',
    'honest_rescue_weight_mass', 'ess_all_rounds', 'ess_nonzero_rounds',
    'zero_weight_rounds_before_gain_rescue',
    'zero_weight_rounds_after_gain_rescue',
    'gain_rescue_triggered_rounds', 'gain_rescue_success_rounds',
    'gain_rescue_failed_rounds', 'gain_rescue_nonzero_recovery_rate',
    'mean_pre_gain_candidate_count', 'mean_positive_gain_candidate_count',
    'malicious_gain_rescue_weight_mass',
    'honest_gain_rescue_weight_mass',
    'normal_gain_gate_rounds', 'normal_gain_gate_reject_all_rounds',
    'total_gain_evaluated_clients', 'total_positive_gain_clients',
    'total_gain_verified_honest_clients',
    'total_gain_verified_malicious_clients',
    'total_effective_honest_clients',
    'total_effective_malicious_clients',
    'zero_mass_rescue_triggered_rounds',
    'zero_mass_rescue_recovered_rounds',
    'zero_mass_rescue_fail_closed_rounds', 'zero_weight_rounds_final')
COSINE_FIELDS = tuple(
    f'{group}_root_cosine_{stat}'
    for group in ('malicious', 'honest')
    for stat in ('mean', 'median', 'positive_fraction',
                 'q10', 'q25', 'q50', 'q75', 'q90'))
SUMMARY_FIELDS = (
    'malicious_trust_pass_fraction', 'honest_trust_pass_fraction',
    'malicious_positive_shapley_fraction',
    'honest_positive_shapley_fraction',
    'malicious_weight_mass', 'honest_weight_mass',
    'effective_malicious_weight_fraction', *COSINE_FIELDS,
    'ess', 'rho_raw', 'rho_calibrated', 'safe_mode_rounds',
    'rounds_with_no_honest_selected_clients',
    'rounds_with_honest_selected_but_zero_honest_effective_weight',
    'zero_weight_rounds_before_rescue', 'zero_weight_rounds_after_rescue',
    'rescue_triggered_rounds', 'rescue_success_rounds',
    'rescue_failed_rounds', 'rescue_success_rate',
    'mean_rescue_candidate_count', 'malicious_rescue_weight_mass',
    'honest_rescue_weight_mass', 'ess_all_rounds', 'ess_nonzero_rounds',
    'zero_weight_rounds_before_gain_rescue',
    'zero_weight_rounds_after_gain_rescue',
    'gain_rescue_triggered_rounds', 'gain_rescue_success_rounds',
    'gain_rescue_failed_rounds', 'gain_rescue_nonzero_recovery_rate',
    'mean_pre_gain_candidate_count', 'mean_positive_gain_candidate_count',
    'malicious_gain_rescue_weight_mass',
    'honest_gain_rescue_weight_mass',
    'normal_gain_gate_rounds', 'normal_gain_gate_reject_all_rounds',
    'total_gain_evaluated_clients', 'total_positive_gain_clients',
    'total_gain_verified_honest_clients',
    'total_gain_verified_malicious_clients',
    'total_effective_honest_clients',
    'total_effective_malicious_clients',
    'zero_mass_rescue_triggered_rounds',
    'zero_mass_rescue_recovered_rounds',
    'zero_mass_rescue_fail_closed_rounds', 'zero_weight_rounds_final',
    *clean.METRICS)
ROOT_GAIN_FIELDS = (
    'round', 'client_id', 'is_malicious', 'sample_count', 'Phi', 'psi',
    'root_cosine', 'trust_score', 'rescue_raw_score', 'rescue_weight',
    'root_validation_loss_before', 'root_validation_loss_after',
    'root_validation_gain', 'root_validation_relative_gain',
    'root_validation_improves', 'root_subset_hash')
NORMAL_GAIN_ROUNDS = (1, 4, 5, 7, 9)
NORMAL_GAIN_FIELDS = (
    'round', 'client_id', 'is_malicious', 'sample_count', 'Phi', 'psi',
    'original_detector_pass', 'original_admitted',
    'original_si_raw_score', 'original_si_weight',
    'root_cosine', 'trust_score', 'trust_pass', 'pre_gain_final_weight',
    'root_validation_loss_before', 'root_validation_loss_after',
    'root_validation_gain', 'root_validation_relative_gain',
    'root_validation_improves', 'root_subset_hash')
NORMAL_HYPOTHETICAL_FIELDS = (
    'round', 'status', 'original_si_raw_mass',
    'original_malicious_weight_mass', 'original_honest_weight_mass',
    'evaluated_client_count', 'positive_gain_client_count',
    'hypothetical_positive_gain_raw_mass',
    'hypothetical_malicious_weight_mass',
    'hypothetical_honest_weight_mass',
    'hypothetical_effective_malicious_weight_fraction')
ROUND4_SCALING_FIELDS = (
    'round', 'client_id', 'is_malicious',
    'original_si_weight', 'trust_soft_raw_weight',
    'trust_soft_raw_mass', 'pre_gain_weight', 'final_weight',
    'renorm_amplification',
    'server_lr', 'client_update_norm', 'applied_update_norm',
    'evaluation_set', 'model_state',
    'n_samples', 'n_event', 'n_onset', 'n_continuation',
    'loss', 'mae', 'event_mae_all', 'event_mae_onset',
    'event_mae_continuation', 'root_subset_hash',
    'independent_val_hash', 'overlap_count')
TASK_STATE_METRICS = (
    'loss', 'mae', 'rmse', 'event_mae_all', 'event_mae_onset',
    'event_mae_continuation', 'auprc_all', 'auprc_onset',
    'auprc_continuation', 'mcc_all', 'mcc_onset',
    'mcc_continuation', 'mcc_threshold')
TASK_GAIN_METRICS = (
    'loss', 'mae', 'rmse', 'event_mae_all', 'event_mae_onset',
    'event_mae_continuation', 'auprc_all', 'auprc_onset',
    'auprc_continuation', 'mcc_all', 'mcc_onset',
    'mcc_continuation', 'overall_utility', 'rare_utility',
    'task_utility')
TASK_GAIN_FIELDS = (
    'round', 'client_id', 'is_malicious', 'path_type',
    'sample_count', 'Phi', 'psi', 'original_detector_pass',
    'original_si_weight', 'root_cosine', 'trust_score', 'trust_pass',
    'trust_soft_raw_weight', 'rescue_raw_weight', 'pre_gain_weight',
    'server_lr', 'client_update_norm', 'full_update_norm',
    'scaled_update_norm', 'eval_subset_hash', 'eval_n_samples',
    'eval_n_event', 'eval_n_onset', 'eval_n_continuation',
    *(f'{state}_{metric}' for state in ('baseline', 'full', 'scaled')
      for metric in TASK_STATE_METRICS),
    *(f'{component}_utility_{suffix}'
      for component in ('overall', 'rare', 'task')
      for suffix in ('before', 'after_full', 'after_scaled')),
    *(f'{metric}_gain_{scale}' for metric in TASK_GAIN_METRICS
      for scale in ('full', 'scaled')),
    *(f'{signal}_gate_{scale}'
      for signal in ('loss', 'mae', 'event_mae', 'task_utility')
      for scale in ('full', 'scaled')),
    'mae_and_event_gate_scaled', 'mae_and_task_utility_gate_scaled')
TASK_ROUND_FIELDS = (
    'round', 'path_type', 'signal', 'scale', 'candidate_count',
    'positive_count', 'honest_positive_count',
    'malicious_positive_count', 'honest_positive_fraction',
    'malicious_positive_fraction', 'surviving_pre_gain_mass')
HARD_CONFIG_FIELDS = (
    'dataset', 'seed', 'attack', 'mal_frac', 'byz_frac', 'dp',
    'rounds', 'local_epochs', 'n_clients', 'frac', 'batch', 'val_size',
    'event_source', 'event_predictable', 'event_ratio', 'event_severity',
    'event_duration', 'event_precursor_steps',
    'event_min_precursor_steps', 'event_type_mode',
    'continuation_ratio', 'continuation_ratio_target',
    'event_partition', 'event_seed', 'partition_seed', 'eval_seed',
    'rare_lambda', 'rare_event_mae_weight',
    'rare_auprc_weight', 'rare_mcc_weight')
HARD_EXECUTION_FIELDS = ('device', 'amp', 'data_dir')
TRUST_ONLY_FIELDS = (
    'trusted_root_source', 'root_update_rule', 'root_update_start',
    'root_uses_test_data', 'root_validation_overlap', 'root_subset_hash')


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variants', nargs='+', choices=VARIANTS,
                   default=list(LEGACY_VARIANTS))
    p.add_argument('--attack', choices=('none', 'fr', 'pa'), default='pa')
    p.add_argument('--mal-frac', type=float, default=None)
    p.add_argument('--seeds', nargs='+', type=int, default=[0])
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--amp', dest='amp', action='store_true')
    p.add_argument('--no-amp', dest='amp', action='store_false')
    p.set_defaults(amp=True)
    p.add_argument('--data-dir', default='data')
    p.add_argument('--artifact-dir', default='rare_event_artifacts')
    p.add_argument('--clean-out', type=Path,
                   default=Path('results/pems03_rare_baseline_comparison'))
    p.add_argument('--attack-out', type=Path,
                   default=Path('results/pems03_rare_attack_baseline_comparison'))
    p.add_argument('--out', type=Path,
                   default=Path('results/pems03_trust_anchored_ablation'))
    p.add_argument('--trust-threshold', type=float, default=0.)
    p.add_argument('--trust-soft-gamma', type=float, default=1.0)
    p.add_argument('--rescue-weight-eps', type=float, default=1e-12)
    p.add_argument('--trusted-root-gain-diagnostic', action='store_true',
                   help='Only PA90 seed-0 rescue candidates in rounds 2, 6, 8')
    p.add_argument('--normal-path-gain-diagnostic', action='store_true',
                   help='PA90 seed-0 normal effective clients in rounds 1,4,5,7,9')
    p.add_argument('--round4-scaling-diagnostic', action='store_true',
                   help='PA90 seed-0 Round-4 gain survivors: full versus pre-gain mass')
    p.add_argument(
        '--task-aligned-gain-diagnostic', action='store_true', default=False,
        help='Diagnostic only: compare loss, MAE, EventMAE and existing '
             'rare-task utility for candidate updates on fixed validation')
    p.add_argument('--minimal-safe-weight-eps', type=float, default=1e-12)
    p.add_argument('--root-clip-kappa', type=float, default=1.)
    p.add_argument('--trust-gamma', type=float, default=2.)
    p.add_argument('--shapley-beta', type=float, default=0.5)
    p.add_argument('--epsilon-phi', type=float, default=1e-8)
    p.add_argument('--min-trusted-clients', type=int, default=2)
    p.add_argument('--min-trust-pass-ratio', type=float, default=0.20)
    p.add_argument('--min-ess', type=float, default=2.)
    p.add_argument('--fallback-mode', choices=('root', 'blend'), default='root')
    p.add_argument('--eta-root', type=float, default=1.)
    p.add_argument('--lambda-safe', type=float, default=0.5)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--force', action='store_true')
    p.add_argument('--summary-only', action='store_true')
    p.add_argument('--revalidate-original-only', action='store_true',
                   help='Validate the canonical historical original without training')
    args = p.parse_args(argv)
    if len(set(args.variants)) != len(args.variants):
        p.error('--variants must not contain duplicates')
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds or min(args.seeds) < 0:
        p.error('--seeds must be distinct nonnegative integers')
    if args.mal_frac is None:
        args.mal_frac = 0. if args.attack == 'none' else 0.90
    if not 0. <= args.mal_frac <= 1. or (
            args.attack == 'none' and args.mal_frac != 0.):
        p.error('clean runs require --mal-frac 0; all fractions must be in [0,1]')
    bounds = dict(trust_threshold=(args.trust_threshold, 0., 1.),
                  min_trust_pass_ratio=(args.min_trust_pass_ratio, 0., 1.),
                  lambda_safe=(args.lambda_safe, 0., 1.))
    for name, (value, low, high) in bounds.items():
        if not math.isfinite(value) or not low <= value <= high:
            p.error(f'--{name.replace("_", "-")} must be in [{low}, {high}]')
    positives = ('root_clip_kappa', 'epsilon_phi', 'eta_root',
                 'trust_soft_gamma', 'minimal_safe_weight_eps',
                 'rescue_weight_eps')
    nonnegative = ('trust_gamma', 'shapley_beta', 'min_ess')
    for name in positives:
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0.:
            p.error(f'--{name.replace("_", "-")} must be positive and finite')
    for name in nonnegative:
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0.:
            p.error(f'--{name.replace("_", "-")} must be nonnegative and finite')
    if args.min_trusted_clients < 1:
        p.error('--min-trusted-clients must be at least 1')
    if args.trusted_root_gain_diagnostic and (
            args.variants != ['trust_soft_rescue'] or args.seeds != [0] or
            args.attack != 'pa' or args.mal_frac != .90 or
            args.out == Path('results/pems03_trust_anchored_ablation')):
        p.error('trusted-root gain diagnostic requires PA=90%, seed=0, '
                '--variants trust_soft_rescue and a separate --out directory')
    if args.normal_path_gain_diagnostic and (
            args.trusted_root_gain_diagnostic or
            args.variants != ['trust_soft_gain_rescue'] or
            args.seeds != [0] or args.attack != 'pa' or
            args.mal_frac != .90 or
            args.out.resolve() == Path(
                'results/pems03_trust_anchored_ablation').resolve()):
        p.error('normal-path gain diagnostic requires PA=90%, seed=0, '
                '--variants trust_soft_gain_rescue and a separate --out directory')
    if args.round4_scaling_diagnostic and (
            args.trusted_root_gain_diagnostic or
            args.normal_path_gain_diagnostic or
            args.task_aligned_gain_diagnostic or
            args.summary_only or args.revalidate_original_only or
            args.variants != ['trust_soft_gain_gate'] or
            args.seeds != [0] or args.attack != 'pa' or
            args.mal_frac != .90 or
            args.out.resolve() == Path(
                'results/pems03_trust_anchored_ablation').resolve()):
        p.error('round-4 scaling diagnostic requires PA=90%, seed=0, '
                '--variants trust_soft_gain_gate and a separate --out directory')
    if args.task_aligned_gain_diagnostic and (
            args.trusted_root_gain_diagnostic or
            args.normal_path_gain_diagnostic or
            args.round4_scaling_diagnostic or
            args.summary_only or args.revalidate_original_only or
            args.variants != ['trust_soft_gain_gate'] or
            args.seeds != [0] or args.attack != 'pa' or
            args.mal_frac != .90 or
            args.out.resolve() != Path(
                'results/pems03_task_aligned_gain_diagnostic').resolve()):
        p.error('task-aligned gain diagnostic requires PA=90%, seed=0, '
                '--variants trust_soft_gain_gate and '
                '--out results/pems03_task_aligned_gain_diagnostic')
    if args.force and (args.resume or args.summary_only):
        p.error('--force is incompatible with --resume/--summary-only')
    if args.revalidate_original_only and (
            args.force or args.resume or args.summary_only or
            args.variants != ['original']):
        p.error('--revalidate-original-only requires --variants original '
                'and cannot be combined with --force/--resume/--summary-only')
    return args


def _attack_args(args):
    return argparse.Namespace(
        out=args.attack_out, clean_out=args.clean_out,
        device=args.device, amp=args.amp, data_dir=args.data_dir,
        artifact_dir=args.artifact_dir)


def _directory(args, variant, seed):
    return (args.out / variant /
            f'{args.attack}_{args.mal_frac:.2f}' / f'seed_{seed}')


def _config(args, variant, seed):
    cfg = attack_runner._config(_attack_args(args), args.attack,
                                args.mal_frac, 'sichainfl', seed)
    cfg.out = str(_directory(args, variant, seed))
    if variant != 'original':
        cfg.trust_variant = variant
        if variant == 'trust_gate_minimal_safe':
            cfg.trust_threshold = args.trust_threshold
        elif variant not in NEW_VARIANTS:
            # Preserve the exact legacy configuration for completed V1-V4.
            for name in ('trust_threshold', 'root_clip_kappa', 'trust_gamma',
                         'shapley_beta', 'epsilon_phi',
                         'min_trusted_clients', 'min_trust_pass_ratio',
                         'min_ess', 'fallback_mode', 'eta_root',
                         'lambda_safe'):
                setattr(cfg, name, getattr(args, name))
        if variant in ('trust_soft', 'trust_soft_rescue',
                       'trust_soft_gain_rescue', 'trust_soft_gain_gate'):
            cfg.trust_soft_gamma = args.trust_soft_gamma
            if variant in ('trust_soft_rescue', 'trust_soft_gain_rescue',
                           'trust_soft_gain_gate'):
                cfg.trust_threshold = args.trust_threshold
                cfg.rescue_weight_eps = args.rescue_weight_eps
                if (variant == 'trust_soft_rescue' and
                        args.trusted_root_gain_diagnostic):
                    cfg.trusted_root_gain_diagnostic = True
                if (variant == 'trust_soft_gain_rescue' and
                        args.normal_path_gain_diagnostic):
                    cfg.normal_path_gain_diagnostic = True
                if (variant == 'trust_soft_gain_gate' and
                        args.round4_scaling_diagnostic):
                    cfg.round4_scaling_diagnostic = True
                if (variant == 'trust_soft_gain_gate' and
                        args.task_aligned_gain_diagnostic):
                    cfg.task_aligned_gain_diagnostic = True
        elif variant == 'trust_soft_task_gate':
            # Match run_trust_soft_task_gate.py exactly. CLI trust knobs may
            # still serve other variants in a combined run, never this one.
            cfg.trust_soft_gamma = 1.0
            cfg.trust_threshold = 0.0
            cfg.rescue_weight_eps = 1e-12
            frozen_utility = dict(
                rare_lambda=.5, rare_event_mae_weight=.75,
                rare_auprc_weight=.20, rare_mcc_weight=.05)
            if any(getattr(cfg, name) != value for name, value in
                   frozen_utility.items()) or cfg.rare_utility != 'full':
                raise RuntimeError('Frozen task-gate utility changed')
        elif variant == 'trust_gate_minimal_safe':
            cfg.minimal_safe_weight_eps = args.minimal_safe_weight_eps
    return cfg


def _source_hash():
    digest = hashlib.sha256()
    digest.update(attack_runner._source_hash().encode('ascii'))
    for name in ('trust_anchored_sichainfl.py', Path(__file__).name):
        digest.update(name.encode('utf-8'))
        digest.update((Path(__file__).resolve().parent / name).read_bytes())
    return digest.hexdigest()


def _finite(value):
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _mean(values):
    finite = [float(value) for value in values if value is not None]
    return statistics.mean(finite) if finite else None


def _effective_malicious_fraction(values):
    """Ratio of stored mean weight masses, not mean of round ratios."""
    malicious = values.get('malicious_weight_mass')
    honest = values.get('honest_weight_mass')
    if malicious is None or honest is None:
        return None
    malicious, honest = float(malicious), float(honest)
    if (not math.isfinite(malicious) or not math.isfinite(honest) or
            malicious < 0. or honest < 0.):
        raise ValueError('Invalid stored malicious/honest weight mass')
    return malicious / (malicious + honest + 1e-12)


def _fraction(rows, key, predicate):
    chosen = [row for row in rows if predicate(row)]
    values = [row[key] for row in chosen if row[key] is not None]
    return sum(bool(v) for v in values) / len(values) if values else None


def _cosine_summary(clients):
    """Diagnostic-only distribution; no labels enter defense decisions."""
    summary = {}
    for group, malicious in (('malicious', True), ('honest', False)):
        values = []
        for row in clients:
            label = row['is_malicious']
            if isinstance(label, str):
                label = label.lower() in ('true', '1')
            if bool(label) != malicious:
                continue
            try:
                value = float(row['root_cosine'])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                values.append(value)
        prefix = f'{group}_root_cosine_'
        summary[prefix + 'mean'] = statistics.mean(values) if values else None
        summary[prefix + 'median'] = statistics.median(values) if values else None
        summary[prefix + 'positive_fraction'] = (
            sum(value > 0. for value in values) / len(values)
            if values else None)
        for label, quantile in (('q10', .10), ('q25', .25), ('q50', .50),
                                ('q75', .75), ('q90', .90)):
            summary[prefix + label] = (
                float(np.quantile(values, quantile)) if values else None)
    return summary


def _manifest(args, cfg, variant, experiment, clean_manifest, source_hash):
    fingerprints = clean._fingerprints(experiment.d)
    attack_runner._clean_reference(
        _attack_args(args), 'sichainfl', cfg.seed, fingerprints)
    malicious_ids, malicious_hash = attack_runner._malicious(experiment)
    expected_malicious = int(round(args.mal_frac * cfg.n_clients))
    if len(malicious_ids) != expected_malicious:
        raise RuntimeError('Realized malicious-client count differs from configuration')
    manifest = attack_runner._manifest(
        cfg, clean._world(experiment.d), fingerprints,
        malicious_ids, malicious_hash, clean_manifest, source_hash)
    manifest.update(
        schema=SCHEMA, variant=variant,
        source='new_run', training_executed=True,
        root_subset_hash=clean._realized_hash(
            np.asarray(experiment.root, dtype=np.int64)),
        initial_model_hash=clean._realized_hash(experiment.theta),
        trust_anchor_active=variant != 'original')
    if variant != 'original':
        manifest.update(
            trusted_root_source=(
                'existing FLTrust root indices from PEMS03 val'),
            root_uses_test_data=False,
            root_validation_overlap=True,
            client_update_start=(
                'base[i]; may be stale after admitted-only broadcast'),
            root_update_start='current global theta',
            root_update_rule=(
                'FL.local_train(theta, root, val); isolated RNG in V1-V4'))
    return manifest


def _baseline_reference(args, cfg):
    if cfg.attack == 'none':
        directory = args.clean_out / 'sichainfl' / f'seed_{cfg.seed}'
    else:
        directory = (args.attack_out / cfg.attack /
                     f'mal_{cfg.mal_frac:.2f}' / 'sichainfl' /
                     f'seed_{cfg.seed}')
    mp, rp = directory / 'experiment_config.json', directory / 'metrics.json'
    if not mp.is_file() and not rp.is_file():
        return None
    if not mp.is_file() or not rp.is_file():
        raise RuntimeError(f'Partial historical reference: {directory}')
    old_manifest, old_result = clean._read(mp), clean._read(rp)
    marker = 'complete' if cfg.attack == 'none' else 'completed'
    if (old_result.get(marker) is not True or
            old_result.get('manifest_sha256') != clean._hash_parts(old_manifest)):
        raise RuntimeError(f'Invalid historical reference: {directory}')
    return old_manifest, old_result


def _historical_directory(args, cfg):
    if cfg.attack == 'none':
        return args.clean_out / 'sichainfl' / f'seed_{cfg.seed}'
    return (args.attack_out / cfg.attack / f'mal_{cfg.mal_frac:.2f}' /
            'sichainfl' / f'seed_{cfg.seed}')


def _fairness_checks(historical, current):
    checks = {}
    for name in FAIRNESS_FIELDS[:4]:
        old, new = historical.get(name), current.get(name)
        checks[name] = dict(
            historical=old, current=new,
            status=('UNAVAILABLE' if old is None or new is None else
                    'PASS' if old == new else 'FAIL'))
    return checks


def _checked_historical(args, cfg, current=None):
    directory = _historical_directory(args, cfg)
    reference = _baseline_reference(args, cfg)
    if reference is None:
        raise FileNotFoundError(f'Canonical original result is missing: {directory}')
    historical, result = reference
    if cfg.attack == 'none':
        clean._validate_metrics(result, 'sichainfl', cfg.seed,
                                historical, cfg.rounds)
    else:
        attack_runner._validate_result(result, historical)
    if historical.get('method') != 'sichainfl':
        raise RuntimeError(f'{directory}: historical method is not sichainfl')
    expected = dict(vars(cfg))
    expected['execution'] = dict(device=args.device, amp=args.amp,
                                 data_dir=args.data_dir)
    comparison = _config_comparison(historical, expected)
    incorrect = [name for name, item in comparison['hard_fields'].items()
                 if item['status'] != 'PASS']
    if incorrect:
        raise RuntimeError(f'{directory}: scientific config differs or is '
                           f'unavailable: {incorrect}')
    if historical.get('dataset_sha256') != clean._dataset_sha256(args.data_dir):
        raise RuntimeError(f'{directory}: PEMS03 dataset hash differs')
    if current is not None:
        checks = _fairness_checks(historical, current)
        failures = [name for name, item in checks.items()
                    if item['status'] == 'FAIL']
        if failures:
            raise RuntimeError(f'{directory}: fairness hashes differ: {failures}')
    else:
        checks = _fairness_checks(historical, {})
    return directory, historical, result, comparison, checks


def _config_comparison(historical, current):
    """Compare only scientific settings, never entire provenance objects."""
    hard_fields = {}
    for name in HARD_CONFIG_FIELDS:
        old_present = name in historical
        new_present = name in current
        old, new = historical.get(name), current.get(name)
        hard_fields[name] = dict(
            historical=old, current=new,
            status=('UNAVAILABLE' if not old_present or not new_present else
                    'PASS' if old == new else 'FAIL'))
    for name in HARD_EXECUTION_FIELDS:
        old_execution = historical.get('execution', {})
        new_execution = current.get('execution', {})
        old, new = old_execution.get(name), new_execution.get(name)
        hard_fields[f'execution.{name}'] = dict(
            historical=old, current=new,
            status=('UNAVAILABLE' if name not in old_execution or
                    name not in new_execution else
                    'PASS' if old == new else 'FAIL'))

    metadata = {}
    for name in ('schema', 'source_sha256', 'client_update_start'):
        metadata[name] = dict(historical=historical.get(name),
                              current=current.get(name),
                              status='NOT_APPLICABLE',
                              reason='provenance_or_description_only')
    metadata['execution.output_dir'] = dict(
        historical=historical.get('execution', {}).get('output_dir'),
        current=current.get('execution', {}).get('output_dir'),
        status='NOT_APPLICABLE', reason='separate_result_directory')

    unavailable = {}
    for name in ('initial_model_hash', 'root_subset_hash'):
        if name not in historical or name not in current:
            unavailable[name] = dict(
                historical=historical.get(name), current=current.get(name),
                status='UNAVAILABLE',
                reason='not_saved_in_both_runs')
    not_applicable = {
        name: dict(historical=historical.get(name),
                   current=current.get(name),
                   status='NOT_APPLICABLE',
                   reason='trust_anchor_inactive_in_original_control')
        for name in TRUST_ONLY_FIELDS}
    hard_status = ('FAIL' if any(
        item['status'] == 'FAIL' for item in hard_fields.values()) else 'PASS')
    return dict(hard_status=hard_status, hard_fields=hard_fields,
                metadata_fields=metadata, unavailable_fields=unavailable,
                not_applicable_fields=not_applicable)


def _identity_rows(rows, malicious_ids):
    identities = []
    for row in rows:
        selected = row.get('selected_client_ids')
        weights = row.get('aggregation_weights')
        identity = dict(
            round=row.get('round'),
            selected_client_ids=(list(map(int, selected))
                                 if selected is not None else None),
            malicious_selected_ids=(
                sorted(int(client) for client in selected
                       if int(client) in malicious_ids)
                if selected is not None else
                row.get('malicious_selected_ids',
                        row.get('selected_malicious_client_ids'))),
            rho_raw=row.get('rho_raw'),
            rho_calibrated=row.get('rho_calibrated'),
            admitted_client_ids=row.get('admitted_client_ids'),
            aggregation_weight_checksum=(
                clean._realized_hash(np.asarray(weights, dtype=np.float64))
                if weights is not None else
                row.get('aggregation_weight_checksum')),
            global_model_checksum=row.get(
                'global_model_checksum', row.get('global_model_hash')))
        identities.append(identity)
    return identities


def _diagnostics(experiment, result, variant):
    malicious_ids = set(map(int, experiment.mal))
    root_gain_active = bool(getattr(
        experiment.cfg, 'trusted_root_gain_diagnostic', False))
    root_hash = (clean._realized_hash(np.asarray(experiment.root, dtype=np.int64))
                 if root_gain_active or variant in (
                     'trust_soft_gain_rescue', 'trust_soft_gain_gate')
                 else None)
    if len(experiment.phi_history) != len(result['history']):
        raise RuntimeError('Shapley and round histories are misaligned')
    clients, rounds = [], []
    for history, phi_global in zip(result['history'], experiment.phi_history):
        selected = list(map(int, history['selected_client_ids']))
        n = len(selected)
        if any(len(history[key]) != n for key in (
                'phi_round', 'aggregation_weights', 'client_update_norms')):
            raise RuntimeError('Selected-client diagnostic lengths differ')
        admitted = set(map(int, history['admitted_client_ids']))
        final_phi = [float(phi_global[client]) for client in selected]
        positive = [max(value, 0.) for value in final_phi]
        maximum = max(positive, default=0.)
        original_weights = (history['original_aggregation_weights']
                            if variant != 'original'
                            else history['aggregation_weights'])
        current = []
        for j, client_id in enumerate(selected):
            final_weight = (
                history['fallback_client_aggregation_weights'][j]
                if variant == 'trust_safe' and
                history['safe_mode_triggered'] and
                history['fallback_mode'] == 'blend'
                else history['aggregation_weights'][j])
            raw_norm = (history['raw_client_update_norms'][j]
                        if variant != 'original'
                        else history['client_update_norms'][j])
            original_norm = (
                history['norm_after_original_clipping'][j]
                if variant != 'original' else
                (1. - float(history['rho_calibrated'])) * float(raw_norm) +
                float(history['rho_calibrated']) * min(
                    float(raw_norm), float(history['clip_thresholds'][j])))
            row = dict(
                seed=int(experiment.cfg.seed),
                round=int(history['round']), client_id=client_id,
                is_malicious=client_id in malicious_ids, selected=True,
                root_cosine=(history['root_cosines'][j]
                             if variant != 'original' else None),
                trust_score=(history['trust_scores'][j]
                             if variant != 'original' else None),
                trusted_gate_pass=(history['trusted_gate_pass'][j]
                                   if variant != 'original' else None),
                shapley_raw=float(history['phi_round'][j]),
                shapley_final=final_phi[j],
                positive_shapley=final_phi[j] > 0.,
                contribution_score=positive[j] / max(maximum, 1e-12),
                original_aggregation_weight=float(original_weights[j]),
                trust_shapley_factor=(
                    float(history['trust_shapley_factors'][j])
                    if variant not in ('original', *NEW_VARIANTS) else None),
                trust_multiplier=(
                    float(history['trust_multipliers'][j])
                    if variant in NEW_VARIANTS else None),
                final_unnormalized_weight=(
                    _finite(history['final_unnormalized_weights'][j])
                    if variant in NEW_VARIANTS else None),
                final_normalized_weight=float(final_weight),
                final_aggregation_weight=float(final_weight),
                chain_aggregation_weight=float(
                    history['aggregation_weights'][j]),
                update_norm_raw=_finite(raw_norm),
                update_norm_after_original_clipping=_finite(original_norm),
                update_norm_after_root_clipping=(
                    _finite(history['norm_after_root_clipping'][j])
                    if variant in ('trust_clip', 'trust_shapley', 'trust_safe')
                    else None),
                clipping_threshold=float(history['clip_thresholds'][j]),
                root_clip_bound=(history['root_clip_bound']
                                 if variant != 'original' else None),
                client_base_staleness_norm=(
                    _finite(history['client_base_staleness_norms'][j])
                    if variant != 'original' else None),
                admitted_original=(bool(history['original_admission_mask'][j])
                                   if variant != 'original'
                                   else client_id in admitted),
                admitted_after_trust_gate=(
                    bool(history['original_admission_mask'][j] and
                         history['trusted_gate_pass'][j])
                    if variant != 'original' else None),
                admitted_final=float(final_weight) > 0.,
                detector_pass=bool(history['defense_mask'][j]),
                original_SI_detector_pass=bool(history['defense_mask'][j]),
                original_SI_admitted=(
                    bool(history['original_admission_mask'][j])
                    if variant != 'original' else client_id in admitted),
                trust_pass=(bool(history['trusted_gate_pass'][j])
                            if variant != 'original' else None),
                original_SI_weight_before_trust=float(original_weights[j]),
                raw_update_norm=_finite(raw_norm),
                post_original_SI_clip_norm=_finite(original_norm),
                invalid_client_update=(
                    bool(history['invalid_client_updates'][j])
                    if variant != 'original' else False))
            if variant == 'trust_soft_rescue':
                row.update(
                    sample_count=int(experiment.n_i[client_id]),
                    Phi=final_phi[j],
                    positive_contribution=float(
                        history['positive_contributions'][j]),
                    psi=float(history['psi_values'][j]),
                    original_detector_pass=bool(history['defense_mask'][j]),
                    original_admitted=bool(history['original_admission_mask'][j]),
                    validator_weighted_support=float(
                        history['validator_weighted_support'][j]),
                    admission_score=float(history['admission_score'][j]),
                    admission_threshold=float(history['admission_threshold']),
                    admission_margin=float(history['admission_margin'][j]),
                    admission_ratio=float(history['admission_ratio'][j]),
                    original_si_raw_score=float(
                        history['original_si_raw_scores'][j]),
                    original_si_weight=float(original_weights[j]),
                    trust_pass=bool(history['rescue_trust_gate_mask'][j]),
                    rescue_candidate=bool(history['rescue_candidate_mask'][j]),
                    rescue_raw_score=float(history['rescue_raw_scores'][j]),
                    rescue_weight=float(history['rescue_weights'][j]),
                    final_weight=float(final_weight))
                if root_gain_active:
                    gain_rows = history['root_validation_gain_diagnostics']
                    if len(gain_rows) != n:
                        raise RuntimeError('Root-gain diagnostic length mismatch')
                    gain = gain_rows[j]
                    expected = (int(history['round']) in (2, 6, 8) and
                                row['rescue_candidate'])
                    if (gain is not None) != expected:
                        raise RuntimeError(
                            'Root gain must exist only for target-round '
                            'rescue candidates')
                    row['root_subset_hash'] = root_hash
                    for name in ROOT_GAIN_FIELDS[10:-1]:
                        row[name] = gain[name] if gain is not None else None
            elif variant == 'trust_soft_gain_rescue':
                gain_rows = history['root_validation_gain_diagnostics']
                if len(gain_rows) != n:
                    raise RuntimeError('Gain-rescue diagnostic length mismatch')
                gain = gain_rows[j]
                pre_gain = bool(history['pre_gain_rescue_candidate_mask'][j])
                if (gain is not None) != pre_gain:
                    raise RuntimeError('Gain evaluated outside pre-gain candidates')
                row.update(
                    sample_count=int(experiment.n_i[client_id]),
                    Phi=final_phi[j],
                    positive_contribution=float(
                        history['positive_contributions'][j]),
                    psi=float(history['psi_values'][j]),
                    original_detector_pass=bool(history['defense_mask'][j]),
                    original_admitted=bool(history['original_admission_mask'][j]),
                    original_si_raw_score=float(
                        history['original_si_raw_scores'][j]),
                    original_si_weight=float(original_weights[j]),
                    gain_candidate=pre_gain,
                    root_validation_loss_before=(
                        gain['root_validation_loss_before'] if gain else None),
                    root_validation_loss_after=(
                        gain['root_validation_loss_after'] if gain else None),
                    root_validation_gain=(
                        gain['root_validation_gain'] if gain else None),
                    root_validation_relative_gain=(
                        gain['root_validation_relative_gain'] if gain else None),
                    root_validation_improves=(
                        gain['root_validation_improves'] if gain else None),
                    gain_rescue_candidate=bool(
                        history['gain_rescue_candidate_mask'][j]),
                    gain_rescue_raw_score=float(
                        history['gain_rescue_raw_scores'][j]),
                    gain_rescue_weight=float(
                        history['gain_rescue_weights'][j]),
                    final_weight=float(final_weight),
                    root_subset_hash=root_hash)
            elif variant == 'trust_soft_gain_gate':
                gain_rows = history['root_validation_gain_diagnostics']
                if len(gain_rows) != n:
                    raise RuntimeError('Unified gain-gate diagnostic length mismatch')
                gain = gain_rows[j]
                candidate = bool(history['gain_candidate_mask'][j])
                if (gain is not None) != candidate:
                    raise RuntimeError('Unified gain evaluated outside candidates')
                row.update(
                    sample_count=int(experiment.n_i[client_id]),
                    Phi=final_phi[j],
                    positive_contribution=float(
                        history['positive_contributions'][j]),
                    psi=float(history['psi_values'][j]),
                    original_detector_pass=bool(history['defense_mask'][j]),
                    original_admitted=bool(history['original_admission_mask'][j]),
                    original_si_raw_score=float(
                        history['original_si_raw_scores'][j]),
                    original_si_weight=float(original_weights[j]),
                    trust_soft_raw_weight=float(
                        history['trust_soft_raw_weights'][j]),
                    gain_candidate=candidate,
                    root_validation_loss_before=(
                        gain['root_validation_loss_before'] if gain else None),
                    root_validation_loss_after=(
                        gain['root_validation_loss_after'] if gain else None),
                    root_validation_gain=(
                        gain['root_validation_gain'] if gain else None),
                    root_validation_relative_gain=(
                        gain['root_validation_relative_gain'] if gain else None),
                    root_validation_improves=(
                        gain['root_validation_improves'] if gain else None),
                    gain_gate_pass=bool(history['gain_gate_pass_mask'][j]),
                    zero_mass_rescue_candidate=bool(
                        history['zero_mass_rescue_candidate_mask'][j]),
                    pre_gain_weight=float(history['pre_gain_weights'][j]),
                    final_raw_weight=float(history['final_raw_weights'][j]),
                    final_weight=float(final_weight),
                    effective_aggregation_client=float(final_weight) > 0.,
                    root_subset_hash=root_hash)
            current.append(row)
        clients.extend(current)
        malicious = [row for row in current if row['is_malicious']]
        honest = [row for row in current if not row['is_malicious']]
        mal_weight = sum(row['final_aggregation_weight'] for row in malicious)
        honest_weight = sum(row['final_aggregation_weight'] for row in honest)
        rounds.append(dict(
            seed=int(experiment.cfg.seed),
            round=int(history['round']), n_selected=n,
            n_selected_malicious=len(malicious),
            n_selected_honest=len(honest),
            n_trust_pass=(history['n_trust_pass']
                          if variant != 'original' else None),
            n_honest_trust_pass=sum(bool(row['trusted_gate_pass'])
                                    for row in honest),
            n_malicious_trust_pass=sum(bool(row['trusted_gate_pass'])
                                       for row in malicious),
            n_effective=sum(row['final_aggregation_weight'] > 0.
                            for row in current),
            malicious_trust_pass_rate=_fraction(
                current, 'trusted_gate_pass', lambda row: row['is_malicious']),
            honest_trust_pass_rate=_fraction(
                current, 'trusted_gate_pass', lambda row: not row['is_malicious']),
            malicious_positive_shapley_rate=_fraction(
                current, 'positive_shapley', lambda row: row['is_malicious']),
            honest_positive_shapley_rate=_fraction(
                current, 'positive_shapley', lambda row: not row['is_malicious']),
            malicious_weight_mass=mal_weight,
            honest_weight_mass=honest_weight,
            effective_malicious_weight_fraction=(
                mal_weight / (mal_weight + honest_weight + 1e-12)),
            mean_malicious_root_cosine=_mean(
                [row['root_cosine'] for row in malicious]),
            mean_honest_root_cosine=_mean(
                [row['root_cosine'] for row in honest]),
            mean_malicious_trust=_mean(
                [row['trust_score'] for row in malicious]),
            mean_honest_trust=_mean(
                [row['trust_score'] for row in honest]),
            trust_pass_ratio=(history['trust_pass_ratio']
                              if variant != 'original' else None),
            trusted_weight_mass=(history['trusted_weight_mass']
                                 if variant != 'original' else None),
            mean_trust=(history['mean_trust']
                        if variant != 'original' else None),
            median_trust=(history['median_trust']
                          if variant != 'original' else None),
            sum_trust=(history['sum_trust']
                       if variant != 'original' else None),
            root_reference_valid=(history['root_reference_valid']
                                  if variant != 'original' else None),
            root_update_norm=(history['root_update_norm']
                              if variant != 'original' else None),
            ESS=float(history['ess']), ess=float(history['ess']),
            rho_raw=float(history['rho_raw']),
            rho_calibrated=float(history['rho_calibrated']),
            rho0=float(history['rho0']),
            safe_mode_triggered=(bool(history['safe_mode_triggered'])
                                 if variant != 'original' else False),
            safe_mode_reason=(history['safe_mode_reason']
                              if variant != 'original' else ''),
            fallback_root_weight=(history['fallback_root_weight']
                                  if variant != 'original' else None),
            decision_reason=history['decision_reason'],
            **{name: float(history[name]) for name in clean.METRICS}))
        rounds[-1].update(audit_round(current, rounds[-1], variant))
        if variant == 'trust_soft_rescue':
            rescue_clients = [row for row in current if row['rescue_weight'] > 0.]
            rescue_malicious = sum(row['rescue_weight'] for row in rescue_clients
                                   if row['is_malicious'])
            rescue_honest = sum(row['rescue_weight'] for row in rescue_clients
                                if not row['is_malicious'])
            rounds[-1].update(
                original_si_raw_mass=history['original_si_raw_mass'],
                original_si_zero_mass=history['original_si_zero_mass'],
                rescue_triggered=history['rescue_triggered'],
                rescue_succeeded=history['rescue_succeeded'],
                rescue_failed=history['rescue_failed'],
                rescue_reason=history['rescue_reason'],
                rescue_candidate_count=history['rescue_candidate_count'],
                rescue_positive_contribution_count=(
                    history['rescue_positive_contribution_count']),
                rescue_positive_trust_count=(
                    history['rescue_positive_trust_count']),
                rescue_raw_mass=history['rescue_raw_mass'],
                n_effective_aggregation_clients=(
                    history['n_effective_aggregation_clients']),
                original_admitted_count=history['original_admitted_count'],
                rescue_client_count=history['rescue_client_count'],
                original_admitted_client_ids=(
                    history['original_admitted_client_ids']),
                rescue_client_ids=history['rescue_client_ids'],
                effective_aggregation_client_ids=(
                    history['effective_aggregation_client_ids']),
                malicious_rescue_client_count=sum(
                    row['is_malicious'] for row in rescue_clients),
                honest_rescue_client_count=sum(
                    not row['is_malicious'] for row in rescue_clients),
                malicious_rescue_weight_mass=rescue_malicious,
                honest_rescue_weight_mass=rescue_honest,
                final_malicious_weight_mass=mal_weight,
                final_honest_weight_mass=honest_weight,
                zero_weight_after_rescue=history['zero_weight_after_rescue'])
        elif variant == 'trust_soft_gain_rescue':
            gain_clients = [row for row in current
                            if row['gain_rescue_weight'] > 0.]
            gain_malicious = sum(row['gain_rescue_weight'] for row in gain_clients
                                 if row['is_malicious'])
            gain_honest = sum(row['gain_rescue_weight'] for row in gain_clients
                              if not row['is_malicious'])
            rounds[-1].update(
                original_si_raw_mass=float(history['original_si_raw_mass']),
                original_si_zero_mass=bool(history['original_si_zero_mass']),
                pre_gain_rescue_candidate_count=int(
                    history['pre_gain_rescue_candidate_count']),
                gain_evaluated_client_count=int(
                    history['gain_evaluated_client_count']),
                positive_gain_client_count=int(
                    history['positive_gain_client_count']),
                gain_rescue_triggered=bool(history['gain_rescue_triggered']),
                gain_rescue_succeeded=bool(history['gain_rescue_succeeded']),
                gain_rescue_failed=bool(history['gain_rescue_failed']),
                gain_rescue_reason=history['gain_rescue_reason'],
                gain_rescue_client_count=int(
                    history['gain_rescue_client_count']),
                gain_rescue_client_ids=history['gain_rescue_client_ids'],
                original_admitted_client_ids=(
                    history['original_admitted_client_ids']),
                effective_aggregation_client_ids=(
                    history['effective_aggregation_client_ids']),
                n_effective_aggregation_clients=int(
                    history['n_effective_aggregation_clients']),
                malicious_gain_rescue_client_count=sum(
                    row['is_malicious'] for row in gain_clients),
                honest_gain_rescue_client_count=sum(
                    not row['is_malicious'] for row in gain_clients),
                malicious_gain_rescue_weight_mass=gain_malicious,
                honest_gain_rescue_weight_mass=gain_honest,
                gain_rescue_raw_mass=float(history['gain_rescue_raw_mass']),
                final_malicious_weight_mass=mal_weight,
                final_honest_weight_mass=honest_weight,
                zero_weight_after_gain_rescue=bool(
                    history['zero_weight_after_gain_rescue']))
        elif variant == 'trust_soft_gain_gate':
            reason = history['gain_gate_reason']
            if history['zero_weight_final']:
                if reason in ('NORMAL_GAIN_GATE_REJECT_ALL',
                              'NORMAL_GAIN_GATE_NUMERICAL_ZERO'):
                    rounds[-1]['zero_weight_cause'] = reason
                elif reason.startswith('GAIN_RESCUE_'):
                    previous = rounds[-1]['zero_weight_cause']
                    rounds[-1]['zero_weight_cause'] = (
                        reason if previous == 'OTHER' else previous + '|' + reason)
                elif reason == 'ORIGINAL_SI_NONFINITE_MASS':
                    rounds[-1]['zero_weight_cause'] = reason
            rounds[-1].update(
                original_si_raw_mass=float(history['original_si_raw_mass']),
                original_si_zero_mass=bool(history['original_si_zero_mass']),
                trust_candidate_count=int(history['trust_candidate_count']),
                gain_evaluated_client_count=int(
                    history['gain_evaluated_client_count']),
                positive_gain_client_count=int(
                    history['positive_gain_client_count']),
                normal_gain_gate_active=bool(
                    history['normal_gain_gate_active']),
                normal_gain_gate_survivor_count=int(
                    history['normal_gain_gate_survivor_count']),
                normal_gain_gate_reject_all=bool(
                    history['normal_gain_gate_reject_all']),
                gain_rescue_triggered=bool(history['gain_rescue_triggered']),
                gain_rescue_candidate_count=int(
                    history['gain_rescue_candidate_count']),
                gain_rescue_survivor_count=int(
                    history['gain_rescue_survivor_count']),
                gain_rescue_succeeded=bool(history['gain_rescue_succeeded']),
                gain_rescue_failed=bool(history['gain_rescue_failed']),
                gain_gate_reason=reason,
                original_admitted_client_ids=(
                    history['original_admitted_client_ids']),
                trust_soft_candidate_ids=history['trust_soft_candidate_ids'],
                gain_verified_client_ids=history['gain_verified_client_ids'],
                rescue_client_ids=history['rescue_client_ids'],
                effective_aggregation_client_ids=(
                    history['effective_aggregation_client_ids']),
                n_effective_aggregation_clients=int(
                    history['n_effective_aggregation_clients']),
                gain_verified_malicious_client_count=sum(
                    row['gain_gate_pass'] for row in malicious),
                gain_verified_honest_client_count=sum(
                    row['gain_gate_pass'] for row in honest),
                final_malicious_weight_mass=mal_weight,
                final_honest_weight_mass=honest_weight,
                zero_weight_final=bool(history['zero_weight_final']))
        elif variant == 'trust_soft_task_gate':
            # These are the frozen class's post-consensus logs. In
            # particular, surviving_weight_mass is intentionally not one.
            rounds[-1].update(
                task_candidate_count=int(history['task_candidate_count']),
                task_pass_count=int(history['task_pass_count']),
                honest_task_pass_count=int(
                    history['honest_task_pass_count']),
                malicious_task_pass_count=int(
                    history['malicious_task_pass_count']),
                pre_gate_weight_mass=float(
                    history['pre_gate_weight_mass']),
                surviving_weight_mass=float(
                    history['surviving_weight_mass']),
                effective_malicious_weight_mass=float(
                    history['effective_malicious_weight_mass']),
                effective_honest_weight_mass=float(
                    history['effective_honest_weight_mass']),
                zero_update_round=bool(history['zero_update_round']),
                zero_mass_task_rescue=bool(
                    history['zero_mass_task_rescue']))
    return clients, rounds


def _task_gate_candidate_rows(result):
    """Serialize the existing task-gate records; never recompute its gate."""
    rows = []
    for history in result['history']:
        round_number = int(history['round'])
        selected = list(map(int, history['selected_client_ids']))
        records = history['task_gate_client_diagnostics']
        if len(records) != int(history['task_candidate_count']):
            raise RuntimeError('Task-gate candidate count differs from log')
        if sum(bool(record['task_pass']) for record in records) != int(
                history['task_pass_count']):
            raise RuntimeError('Task-gate pass count differs from log')
        if history['safe_mode_triggered'] or history['fallback_root_weight']:
            raise RuntimeError('Frozen task gate unexpectedly used a fallback')
        if (float(history['surviving_weight_mass']) >
                float(history['pre_gate_weight_mass']) + 1e-6):
            raise RuntimeError('Task gate unexpectedly amplified survivor mass')
        for record in records:
            position = int(record['position'])
            client_id = int(record['client_id'])
            if (position < 0 or position >= len(selected) or
                    selected[position] != client_id):
                raise RuntimeError('Task-gate client position differs')
            if bool(record['task_pass']) != (
                    float(record['task_utility_gain']) > 0.):
                raise RuntimeError('Task-gate decision differs from gain > 0')
            final_weight = float(record['final_weight'])
            if not math.isclose(
                    final_weight,
                    float(history['aggregation_weights'][position]),
                    rel_tol=1e-6, abs_tol=1e-8):
                raise RuntimeError('Task-gate client weight differs from aggregation')
            if (final_weight < 0. or final_weight >
                    float(record['pre_gain_weight']) + 1e-6):
                raise RuntimeError('Task gate unexpectedly renormalized mass')
            row = {'round': round_number,
                   **{name: record[name] for name in TASK_GATE_CLIENT_FIELDS
                      if name != 'round'}}
            rows.append(row)
    return rows


def _normal_path_gain_outputs(clients, result, root_hash):
    """Post-run, read-only counterfactual; never feeds weights into training."""
    by_client = {(row['round'], row['client_id']): row for row in clients}
    gain_rows, hypothetical = [], []
    histories = {int(row['round']): row for row in result['history']}
    for round_number in NORMAL_GAIN_ROUNDS:
        if round_number not in histories:
            raise RuntimeError(f'Missing normal-gain target round {round_number}')
        history = histories[round_number]
        selected = list(map(int, history['selected_client_ids']))
        gains = history.get('normal_path_validation_gain_diagnostics')
        mask = history.get('normal_path_gain_candidate_mask')
        weights = history.get('normal_path_pre_gain_final_weights')
        if not all(isinstance(item, list) and len(item) == len(selected)
                   for item in (gains, mask, weights)):
            raise RuntimeError(f'Incomplete normal-path gain log in round {round_number}')
        # The trigger is logged by the training path; never infer it from a
        # hypothetical weight distribution or from malicious identities.
        normal_path = bool(history['normal_path_gain_is_normal_mass'])
        current = []
        for position, client_id in enumerate(selected):
            client = by_client[(round_number, client_id)]
            weight = float(weights[position])
            if weight != float(client['final_weight']):
                raise RuntimeError('Normal-path diagnostic changed final weights')
            if bool(mask[position]) != (normal_path and weight > 0.):
                raise RuntimeError('Normal-path gain candidate mask differs from effective weights')
            gain = gains[position]
            if (gain is not None) != bool(mask[position]):
                raise RuntimeError('Normal-path gain missing or evaluated on an ineligible client')
            if gain is None:
                continue
            row = {name: client[name] for name in NORMAL_GAIN_FIELDS
                   if name in client}
            row.update(
                pre_gain_final_weight=weight,
                root_subset_hash=root_hash,
                **{name: gain[name] for name in (
                    'root_validation_loss_before',
                    'root_validation_loss_after', 'root_validation_gain',
                    'root_validation_relative_gain',
                    'root_validation_improves')})
            if row['root_subset_hash'] != client['root_subset_hash']:
                raise RuntimeError('Normal-path gain used a different root subset')
            current.append(row)
            gain_rows.append(row)
        baselines = {row['root_validation_loss_before'] for row in current}
        if len(baselines) > 1:
            raise RuntimeError(f'Round {round_number} candidates used different baseline losses')
        positive = [row for row in current if row['root_validation_gain'] > 0.]
        raw_mass = sum(row['pre_gain_final_weight'] for row in positive)
        if raw_mass > 0.:
            malicious_mass = sum(
                row['pre_gain_final_weight'] for row in positive
                if row['is_malicious']) / raw_mass
            honest_mass = sum(
                row['pre_gain_final_weight'] for row in positive
                if not row['is_malicious']) / raw_mass
            fraction = malicious_mass / (malicious_mass + honest_mass + 1e-12)
            status = 'HYPOTHETICAL_NONZERO'
        else:
            malicious_mass = honest_mass = 0.
            fraction = None
            status = ('FAIL_CLOSED' if normal_path else
                      'NOT_NORMAL_POSITIVE_MASS')
        all_selected = [by_client[(round_number, client_id)]
                        for client_id in selected]
        hypothetical.append(dict(
            round=round_number, status=status,
            original_si_raw_mass=float(history['original_si_raw_mass']),
            original_malicious_weight_mass=sum(
                float(row['final_weight']) for row in all_selected
                if row['is_malicious']),
            original_honest_weight_mass=sum(
                float(row['final_weight']) for row in all_selected
                if not row['is_malicious']),
            evaluated_client_count=len(current),
            positive_gain_client_count=len(positive),
            hypothetical_positive_gain_raw_mass=raw_mass,
            hypothetical_malicious_weight_mass=malicious_mass,
            hypothetical_honest_weight_mass=honest_mass,
            hypothetical_effective_malicious_weight_fraction=fraction))
    gain_rows.sort(key=lambda row: (
        row['round'], -row['pre_gain_final_weight'], row['client_id']))
    distributions = {}
    for label, malicious in (('malicious', True), ('honest', False)):
        values = [row['root_validation_gain'] for row in gain_rows
                  if row['is_malicious'] == malicious]
        distributions[label] = dict(
            count=len(values), positive_gain_count=sum(value > 0. for value in values),
            positive_gain_fraction=(
                sum(value > 0. for value in values) / len(values)
                if values else None),
            mean=_mean(values),
            median=statistics.median(values) if values else None,
            minimum=min(values) if values else None,
            maximum=max(values) if values else None)
    distributions['by_round'] = {}
    for round_number in NORMAL_GAIN_ROUNDS:
        distributions['by_round'][str(round_number)] = {}
        for label, malicious in (('malicious', True), ('honest', False)):
            values = [row['root_validation_gain'] for row in gain_rows
                      if row['round'] == round_number and
                      row['is_malicious'] == malicious]
            distributions['by_round'][str(round_number)][label] = dict(
                count=len(values),
                positive_gain_count=sum(value > 0. for value in values),
                mean=_mean(values),
                median=statistics.median(values) if values else None)
    return gain_rows, hypothetical, distributions


def _round4_scaling_outputs(experiment, result, manifest):
    """Format an isolated round-4 diagnostic; no training state is changed."""
    round4 = [row for row in result['history'] if int(row['round']) == 4]
    if len(round4) != 1 or 'round4_weight_scaling_diagnostic' not in round4[0]:
        raise RuntimeError('Missing round-4 scaling diagnostic from this execution')
    diagnostic = round4[0]['round4_weight_scaling_diagnostic']
    root = np.asarray(diagnostic['root_indices'], dtype=np.int64)
    independent = np.asarray(diagnostic['independent_val_indices'],
                             dtype=np.int64)
    realized_root = np.asarray(experiment.root, dtype=np.int64)
    expected_independent = np.setdiff1d(
        np.arange(experiment.d.n['val'], dtype=np.int64), realized_root,
        assume_unique=True)
    if (not np.array_equal(root, realized_root) or
            not np.array_equal(independent, expected_independent)):
        raise RuntimeError('Round-4 diagnostic used different validation indices')
    overlap = int(np.intersect1d(root, independent).size)
    if overlap != 0 or diagnostic['overlap_count'] != 0:
        raise RuntimeError('Trusted root and independent validation overlap')
    root_hash = clean._realized_hash(root)
    if root_hash != manifest['root_subset_hash']:
        raise RuntimeError('Round-4 trusted root hash differs from manifest')
    independent_hash = clean._realized_hash(independent)
    survivors = diagnostic['survivors']
    if not survivors or len({int(item['client_id']) for item in survivors}) != len(survivors):
        raise RuntimeError('Round-4 survivor list is empty or has duplicate clients')
    order = {'trusted_root': 0, 'independent_validation': 1}
    state_order = {'baseline': 0, 'full_weight_1': 1,
                   'scaled_pre_gain_weight': 2}
    rows, summaries = [], []
    for survivor in survivors:
        client_id = int(survivor['client_id'])
        raw = float(survivor['trust_soft_raw_weight'])
        raw_mass = float(survivor['trust_soft_raw_mass'])
        pre_gain_weight = float(survivor['pre_gain_weight'])
        if (raw_mass <= 0. or
                not math.isclose(pre_gain_weight, raw / raw_mass,
                                 rel_tol=1e-5, abs_tol=1e-8)):
            raise RuntimeError(
                f'Client {client_id} pre-gain weight is not normalized '
                'pre-gate trust-soft mass')
        common = {name: survivor[name] for name in (
            'client_id', 'original_si_weight', 'trust_soft_raw_weight',
            'trust_soft_raw_mass', 'pre_gain_weight', 'final_weight',
            'renorm_amplification', 'server_lr', 'client_update_norm')}
        common.update(round=4, is_malicious=(client_id in experiment.mal),
                      root_subset_hash=root_hash,
                      independent_val_hash=independent_hash,
                      overlap_count=overlap)
        client_rows = [{**common, **row} for row in survivor['rows']]
        client_rows.sort(key=lambda row: (order[row['evaluation_set']],
                                          state_order[row['model_state']]))
        keys = [(row['evaluation_set'], row['model_state'])
                for row in client_rows]
        if (len(client_rows) != 6 or len(set(keys)) != 6 or
                any(set(row) != set(ROUND4_SCALING_FIELDS)
                    for row in client_rows)):
            raise RuntimeError(
                f'Client {client_id} diagnostic does not contain six complete rows')
        rows.extend(client_rows)
        by_state = {(row['evaluation_set'], row['model_state']): row
                    for row in client_rows}
        gains = {}
        for evaluation_set in order:
            baseline = by_state[(evaluation_set, 'baseline')]
            gains[evaluation_set] = {}
            for state in ('full_weight_1', 'scaled_pre_gain_weight'):
                candidate = by_state[(evaluation_set, state)]
                gains[evaluation_set][state] = {
                    name + '_gain': (
                        baseline[name] - candidate[name]
                        if baseline[name] is not None and
                        candidate[name] is not None else None)
                    for name in ('loss', 'mae', 'event_mae_all',
                                 'event_mae_onset', 'event_mae_continuation')}
        independent_gains = gains['independent_validation']
        full = independent_gains['full_weight_1']
        scaled = independent_gains['scaled_pre_gain_weight']
        amplification = any(
            full[name] is not None and scaled[name] is not None and
            full[name] < 0. <= scaled[name]
            for name in ('loss_gain', 'mae_gain',
                         'event_mae_continuation_gain'))
        root_mismatch = {
            state: (gains['trusted_root'][state]['loss_gain'] > 0. and
                    gains['independent_validation'][state]['loss_gain'] < 0.)
            for state in ('full_weight_1', 'scaled_pre_gain_weight')}
        loss_metric_mismatch = {}
        for evaluation_set in order:
            loss_metric_mismatch[evaluation_set] = {}
            for state in ('full_weight_1', 'scaled_pre_gain_weight'):
                item = gains[evaluation_set][state]
                loss_metric_mismatch[evaluation_set][state] = (
                    item['loss_gain'] > 0. and any(
                        item[name] is not None and item[name] < 0.
                        for name in ('mae_gain', 'event_mae_all_gain',
                                     'event_mae_onset_gain',
                                     'event_mae_continuation_gain')))
        classification = dict(
            renormalization_amplification=(
                'RENORMALIZATION_AMPLIFICATION_SUPPORTED'
                if amplification else 'INCONCLUSIVE_REVIEW_MAGNITUDES'),
            root_generalization_mismatch={
                state: ('ROOT_GENERALIZATION_MISMATCH_SUPPORTED' if mismatch
                        else 'NOT_SHOWN_BY_LOSS_SIGN')
                for state, mismatch in root_mismatch.items()},
            loss_metric_mismatch={
                evaluation_set: {
                    state: ('LOSS_METRIC_MISMATCH_SUPPORTED' if mismatch
                            else 'NOT_SHOWN_BY_SIGN')
                    for state, mismatch in states.items()}
                for evaluation_set, states in loss_metric_mismatch.items()})
        state_metrics = {
            evaluation_set: {
                state: {name: by_state[(evaluation_set, state)][name]
                        for name in ('n_samples', 'n_event', 'n_onset',
                                     'n_continuation', 'loss', 'mae',
                                     'event_mae_all', 'event_mae_onset',
                                     'event_mae_continuation')}
                for state in state_order}
            for evaluation_set in order}
        for evaluation_set in order:
            state_metrics[evaluation_set].update(
                full_loss_gain=gains[evaluation_set]['full_weight_1']['loss_gain'],
                scaled_loss_gain=gains[evaluation_set]['scaled_pre_gain_weight']['loss_gain'],
                full_mae_gain=gains[evaluation_set]['full_weight_1']['mae_gain'],
                scaled_mae_gain=gains[evaluation_set]['scaled_pre_gain_weight']['mae_gain'])
        summaries.append(dict(
            client_id=client_id, is_malicious=common['is_malicious'],
            original_si_weight=common['original_si_weight'],
            trust_soft_raw_weight=raw, trust_soft_raw_mass=raw_mass,
            pre_gain_weight=pre_gain_weight,
            final_weight=common['final_weight'],
            renorm_amplification=common['renorm_amplification'],
            pre_gain_formula_exact='raw / (sum_raw + 1e-12)',
            client_update_norm=common['client_update_norm'],
            full_applied_update_norm=survivor['full_applied_update_norm'],
            scaled_applied_update_norm=survivor['scaled_applied_update_norm'],
            full_to_scaled_norm_ratio=survivor['full_to_scaled_norm_ratio'],
            trusted_root=state_metrics['trusted_root'],
            independent_validation=state_metrics['independent_validation'],
            root_subset_hash=root_hash,
            independent_val_hash=independent_hash,
            overlap_count=overlap,
            gains=gains, classification=classification))
    rows.sort(key=lambda row: (row['client_id'],
                               order[row['evaluation_set']],
                               state_order[row['model_state']]))
    summary = dict(
        diagnostic_only=True, round=4, survivor_count=len(summaries),
        client_id=(summaries[0]['client_id'] if len(summaries) == 1 else None),
        survivors=summaries,
        root_subset_hash=root_hash,
        independent_val_hash=independent_hash,
        overlap_count=overlap,
        validation_sets=dict(
            root_n_samples=len(root), independent_val_size=len(independent),
            root_subset_hash=root_hash,
            independent_val_hash=independent_hash, overlap_count=overlap,
            event_count_semantics=(
                'n_event uses validation target s; onset and continuation '
                'use existing forecasting event-type masks')))
    if len(summaries) == 1:
        summary.update({name: value for name, value in summaries[0].items()
                        if name not in ('client_id', 'is_malicious')})
    indices = dict(root_indices=root.tolist(),
                   independent_val_indices=independent.tolist(),
                   root_subset_hash=root_hash,
                   independent_val_hash=independent_hash,
                   overlap_count=overlap)
    return rows, summary, indices


def _print_round4_scaling_summary(summary):
    """Print all survivor counterfactuals from validation sets only."""
    def fmt(value):
        return 'NA' if value is None else f'{float(value):.6f}'

    for survivor in summary['survivors']:
        print('[ROUND4 SCALING DIAGNOSTIC]', flush=True)
        print('client_id = ' + str(survivor['client_id']) +
              ' pre_gain_weight = ' + fmt(survivor['pre_gain_weight']) +
              ' final_weight = ' + fmt(survivor['final_weight']) +
              ' renorm_amplification = ' +
              fmt(survivor['renorm_amplification']), flush=True)
        for evaluation_set in ('trusted_root', 'independent_validation'):
            print(evaluation_set.upper() + ' baseline / full / scaled',
                  flush=True)
            states = survivor[evaluation_set]
            for field in ('loss', 'mae', 'event_mae_continuation'):
                print(f'  {field}: ' + ' / '.join(
                    fmt(states[state][field]) for state in
                    ('baseline', 'full_weight_1',
                     'scaled_pre_gain_weight')), flush=True)
            print('  full/scaled gains: loss=' +
                  fmt(states['full_loss_gain']) + '/' +
                  fmt(states['scaled_loss_gain']) + ' mae=' +
                  fmt(states['full_mae_gain']) + '/' +
                  fmt(states['scaled_mae_gain']), flush=True)
        print('UPDATE NORMS client=' + fmt(survivor['client_update_norm']) +
              ' full=' + fmt(survivor['full_applied_update_norm']) +
              ' scaled=' + fmt(survivor['scaled_applied_update_norm']) +
              ' ratio=' + fmt(survivor['full_to_scaled_norm_ratio']),
              flush=True)
        print('overlap_count = ' + str(survivor['overlap_count']) +
              ' classification=' + str(survivor['classification']),
              flush=True)


def _round4_reference_check(manifest, payload):
    """Read-only comparison with the exact prior seed-0 gain-gate run, if saved."""
    reference = (Path('results/pems03_trust_anchored_ablation') /
                 'trust_soft_gain_gate' / 'pa_0.90' / 'seed_0')
    manifest_path = reference / 'experiment_config.json'
    metrics_path = reference / 'metrics.json'
    if not manifest_path.is_file() or not metrics_path.is_file():
        return dict(status='UNAVAILABLE', reference_dir=str(reference),
                    reason='prior gain-gate manifest or metrics file is absent')
    previous_manifest = clean._read(manifest_path)
    previous_payload = clean._read(metrics_path)
    checks = {}
    for field in FAIRNESS_FIELDS:
        old, new = previous_manifest.get(field), manifest.get(field)
        checks[field] = ('UNAVAILABLE' if old is None or new is None else
                         'PASS' if old == new else 'FAIL')
    completed_rounds = int(payload.get('rounds_completed', 0))
    for field in ('selected_client_ids_by_round', 'round_identity'):
        old, new = previous_payload.get(field), payload.get(field)
        checks[field + '_first_four_rounds'] = (
            'UNAVAILABLE' if old is None or new is None else
            'PASS' if old[:completed_rounds] == new and
            len(new) == completed_rounds else 'FAIL')
    checks['full_run_final_model_checksum'] = 'NOT_APPLICABLE_VAL_ONLY'
    status = ('FAIL' if 'FAIL' in checks.values() else
              'PARTIAL' if 'UNAVAILABLE' in checks.values() else 'PASS')
    return dict(status=status, reference_dir=str(reference), checks=checks)


def _task_gain_outputs(experiment, records, manifest):
    """Offline-only tables; labels are attached after all evaluations."""
    actual_hash = clean._fingerprints(experiment.d)['eval_subset_hash']
    if actual_hash != manifest['eval_subset_hash']:
        raise RuntimeError('Fixed validation/evaluation subset hash changed')
    if experiment.d.n['val'] != len(experiment.d.S['val'][0]):
        raise RuntimeError('Diagnostic val indices do not span the fixed subset')
    rows = []
    for record in records:
        if record['eval_n_samples'] != experiment.d.n['val']:
            raise RuntimeError('Candidate did not use every fixed validation sample')
        row = {name: record[name] for name in (
            'round', 'client_id', 'path_type', 'sample_count', 'Phi',
            'psi', 'original_detector_pass', 'original_si_weight',
            'root_cosine', 'trust_score', 'trust_pass',
            'trust_soft_raw_weight', 'rescue_raw_weight',
            'pre_gain_weight', 'server_lr', 'client_update_norm',
            'full_update_norm', 'scaled_update_norm',
            'eval_n_samples', 'eval_n_event', 'eval_n_onset',
            'eval_n_continuation')}
        row['is_malicious'] = int(record['client_id']) in experiment.mal
        row['eval_subset_hash'] = actual_hash
        for state in ('baseline', 'full', 'scaled'):
            row.update({f'{state}_{metric}': record[state][metric]
                        for metric in TASK_STATE_METRICS})
        for component in ('overall', 'rare', 'task'):
            for suffix in ('before', 'after_full', 'after_scaled'):
                name = f'{component}_utility_{suffix}'
                row[name] = record[name]
        for metric in TASK_GAIN_METRICS:
            for scale in ('full', 'scaled'):
                if metric in ('overall_utility', 'rare_utility',
                              'task_utility'):
                    before = row[f'{metric}_before']
                    after = row[f'{metric}_after_{scale}']
                    gain = after - before
                else:
                    before = row[f'baseline_{metric}']
                    after = row[f'{scale}_{metric}']
                    gain = (None if before is None or after is None else
                            after - before if metric.startswith(
                                ('auprc_', 'mcc_')) else before - after)
                row[f'{metric}_gain_{scale}'] = gain
        for scale in ('full', 'scaled'):
            row[f'loss_gate_{scale}'] = row[f'loss_gain_{scale}'] > 0.
            row[f'mae_gate_{scale}'] = row[f'mae_gain_{scale}'] > 0.
            event_gain = row[f'event_mae_continuation_gain_{scale}']
            row[f'event_mae_gate_{scale}'] = (
                event_gain is not None and event_gain > 0.)
            row[f'task_utility_gate_{scale}'] = (
                row[f'task_utility_gain_{scale}'] > 0.)
        row['mae_and_event_gate_scaled'] = (
            row['mae_gate_scaled'] and row['event_mae_gate_scaled'])
        row['mae_and_task_utility_gate_scaled'] = (
            row['mae_gate_scaled'] and row['task_utility_gate_scaled'])
        if set(row) != set(TASK_GAIN_FIELDS):
            raise RuntimeError('Task-aligned CSV row does not match schema')
        rows.append(row)
    rows.sort(key=lambda row: (row['round'], row['client_id']))
    round_rows = []
    for round_number in sorted({row['round'] for row in rows}):
        candidates = [row for row in rows if row['round'] == round_number]
        paths = {row['path_type'] for row in candidates}
        if len(paths) != 1:
            raise RuntimeError('Normal and rescue candidates mixed in one round')
        honest = [row for row in candidates if not row['is_malicious']]
        malicious = [row for row in candidates if row['is_malicious']]
        for signal in ('loss', 'mae', 'event_mae', 'task_utility'):
            for scale in ('full', 'scaled'):
                gate = f'{signal}_gate_{scale}'
                positive = [row for row in candidates if row[gate]]
                honest_pos = sum(not row['is_malicious'] for row in positive)
                malicious_pos = sum(row['is_malicious'] for row in positive)
                round_rows.append(dict(
                    round=round_number, path_type=next(iter(paths)),
                    signal=signal, scale=scale,
                    candidate_count=len(candidates),
                    positive_count=len(positive),
                    honest_positive_count=honest_pos,
                    malicious_positive_count=malicious_pos,
                    honest_positive_fraction=(
                        honest_pos / len(honest) if honest else None),
                    malicious_positive_fraction=(
                        malicious_pos / len(malicious) if malicious else None),
                    surviving_pre_gain_mass=sum(
                        row['pre_gain_weight'] for row in positive)))

    label_summary = {}
    for label, group in (
            ('honest', [row for row in rows if not row['is_malicious']]),
            ('malicious', [row for row in rows if row['is_malicious']])):
        item = {'n': len(group), 'gain_distributions': {},
                'positive_gate_fractions': {}}
        for signal in ('loss', 'mae', 'event_mae_continuation',
                       'task_utility'):
            for scale in ('full', 'scaled'):
                field = f'{signal}_gain_{scale}'
                values = [float(row[field]) for row in group
                          if row[field] is not None]
                item['gain_distributions'][field] = dict(
                    n=len(values), mean=statistics.mean(values)
                    if values else None,
                    median=statistics.median(values) if values else None)
        for signal in ('loss', 'mae', 'event_mae', 'task_utility'):
            for scale in ('full', 'scaled'):
                gate = f'{signal}_gate_{scale}'
                item['positive_gate_fractions'][gate] = (
                    sum(row[gate] for row in group) / len(group)
                    if group else None)
        label_summary[label] = item
    summary = dict(
        diagnostic_only=True, test_evaluation_executed=False,
        candidate_count=len(rows),
        rounds_with_candidates=sorted({row['round'] for row in rows}),
        eval_subset_hash=actual_hash,
        eval_n_samples=experiment.d.n['val'],
        eval_seed=experiment.cfg.eval_seed,
        val_size=experiment.cfg.val_size,
        rare_utility_source='predictable_rare_utility.py:PredictableRareValuer',
        task_utility_formula=(
            '(1 - rare_lambda) * overall_utility + '
            'rare_lambda * rare_utility; rare_utility = '
            'rare_event_mae_weight * event_mae_utility + '
            'rare_auprc_weight * auprc_utility + '
            'rare_mcc_weight * mcc_utility'),
        utility_config=dict(
            rare_lambda=experiment.cfg.rare_lambda,
            rare_event_mae_weight=experiment.cfg.rare_event_mae_weight,
            rare_auprc_weight=experiment.cfg.rare_auprc_weight,
            rare_mcc_weight=experiment.cfg.rare_mcc_weight,
            rare_utility=experiment.cfg.rare_utility),
        mcc_threshold_source=(
            'RareEventFL._event_threshold: validation MCC-max 201-grid, '
            'reestimated per candidate state; descriptive only'),
        label_summary=label_summary,
        round_gate_summary=round_rows,
        mechanism_rounds={str(round_number): [
            row for row in rows if row['round'] == round_number]
            for round_number in (1, 2, 4)})
    return rows, round_rows, summary


def _summary(seed, variant, clients, rounds, result):
    malicious = [row for row in clients if row['is_malicious']]
    honest = [row for row in clients if not row['is_malicious']]
    values = dict(
        total_selected_malicious=len(malicious),
        total_selected_honest=len(honest),
        malicious_trust_pass_fraction=_fraction(
            clients, 'trusted_gate_pass', lambda row: row['is_malicious']),
        honest_trust_pass_fraction=_fraction(
            clients, 'trusted_gate_pass', lambda row: not row['is_malicious']),
        malicious_positive_shapley_fraction=_fraction(
            clients, 'positive_shapley', lambda row: row['is_malicious']),
        honest_positive_shapley_fraction=_fraction(
            clients, 'positive_shapley', lambda row: not row['is_malicious']),
        malicious_weight_mass=_mean(
            [row['malicious_weight_mass'] for row in rounds]),
        honest_weight_mass=_mean(
            [row['honest_weight_mass'] for row in rounds]),
        ess=_mean([row['ess'] for row in rounds]),
        rho_raw=_mean([row['rho_raw'] for row in rounds]),
        rho_calibrated=_mean([row['rho_calibrated'] for row in rounds]),
        safe_mode_rounds=sum(row['safe_mode_triggered'] for row in rounds),
        rounds_with_no_honest_selected_clients=sum(
            row['n_selected_honest'] == 0 for row in rounds),
        rounds_with_honest_selected_but_zero_honest_effective_weight=sum(
            row['n_selected_honest'] > 0 and row['honest_weight_mass'] <= 0.
            for row in rounds),
        malicious_final_weight_mass=_mean(
            [row['malicious_weight_mass'] for row in rounds]),
        honest_final_weight_mass=_mean(
            [row['honest_weight_mass'] for row in rounds]))
    values['effective_malicious_weight_fraction'] = (
        _effective_malicious_fraction(values))
    if variant == 'trust_soft_rescue':
        triggered = sum(row['rescue_triggered'] for row in rounds)
        succeeded = sum(row['rescue_succeeded'] for row in rounds)
        failed = sum(row['rescue_failed'] for row in rounds)
        nonzero = [row['ess'] for row in rounds
                   if not row['zero_weight_after_rescue']]
        values.update(
            zero_weight_rounds_before_rescue=sum(
                row['original_si_zero_mass'] for row in rounds),
            zero_weight_rounds_after_rescue=sum(
                row['zero_weight_after_rescue'] for row in rounds),
            rescue_triggered_rounds=triggered,
            rescue_success_rounds=succeeded,
            rescue_failed_rounds=failed,
            rescue_success_rate=succeeded / triggered if triggered else None,
            mean_rescue_candidate_count=_mean(
                [row['rescue_candidate_count'] for row in rounds]),
            malicious_rescue_weight_mass=_mean(
                [row['malicious_rescue_weight_mass'] for row in rounds]),
            honest_rescue_weight_mass=_mean(
                [row['honest_rescue_weight_mass'] for row in rounds]),
            ess_all_rounds=_mean([row['ess'] for row in rounds]),
            ess_nonzero_rounds=_mean(nonzero))
    elif variant == 'trust_soft_gain_rescue':
        triggered = sum(row['gain_rescue_triggered'] for row in rounds)
        succeeded = sum(row['gain_rescue_succeeded'] for row in rounds)
        nonzero = [row['ess'] for row in rounds
                   if not row['zero_weight_after_gain_rescue']]
        values.update(
            zero_weight_rounds_before_gain_rescue=sum(
                row['original_si_zero_mass'] for row in rounds),
            zero_weight_rounds_after_gain_rescue=sum(
                row['zero_weight_after_gain_rescue'] for row in rounds),
            gain_rescue_triggered_rounds=triggered,
            gain_rescue_success_rounds=succeeded,
            gain_rescue_failed_rounds=sum(
                row['gain_rescue_failed'] for row in rounds),
            gain_rescue_nonzero_recovery_rate=(
                succeeded / triggered if triggered else None),
            mean_pre_gain_candidate_count=_mean(
                [row['pre_gain_rescue_candidate_count'] for row in rounds]),
            mean_positive_gain_candidate_count=_mean(
                [row['positive_gain_client_count'] for row in rounds]),
            malicious_gain_rescue_weight_mass=_mean(
                [row['malicious_gain_rescue_weight_mass'] for row in rounds]),
            honest_gain_rescue_weight_mass=_mean(
                [row['honest_gain_rescue_weight_mass'] for row in rounds]),
            ess_all_rounds=_mean([row['ess'] for row in rounds]),
            ess_nonzero_rounds=_mean(nonzero))
    elif variant == 'trust_soft_gain_gate':
        nonzero = [row['ess'] for row in rounds
                   if not row['zero_weight_final']]
        values.update(
            normal_gain_gate_rounds=sum(
                row['normal_gain_gate_active'] for row in rounds),
            normal_gain_gate_reject_all_rounds=sum(
                row['normal_gain_gate_reject_all'] for row in rounds),
            total_gain_evaluated_clients=sum(
                row['gain_evaluated_client_count'] for row in rounds),
            total_positive_gain_clients=sum(
                row['positive_gain_client_count'] for row in rounds),
            total_gain_verified_honest_clients=sum(
                row['gain_verified_honest_client_count'] for row in rounds),
            total_gain_verified_malicious_clients=sum(
                row['gain_verified_malicious_client_count'] for row in rounds),
            total_effective_honest_clients=sum(
                row['effective_aggregation_client'] for row in honest),
            total_effective_malicious_clients=sum(
                row['effective_aggregation_client'] for row in malicious),
            zero_mass_rescue_triggered_rounds=sum(
                row['gain_rescue_triggered'] for row in rounds),
            zero_mass_rescue_recovered_rounds=sum(
                row['gain_rescue_succeeded'] for row in rounds),
            zero_mass_rescue_fail_closed_rounds=sum(
                row['gain_rescue_failed'] for row in rounds),
            zero_weight_rounds_final=sum(
                row['zero_weight_final'] for row in rounds),
            ess_all_rounds=_mean([row['ess'] for row in rounds]),
            ess_nonzero_rounds=_mean(nonzero))
    elif variant == 'trust_soft_task_gate':
        values.update(
            task_candidates=sum(row['task_candidate_count']
                                for row in rounds),
            task_pass=sum(row['task_pass_count'] for row in rounds),
            zero_update_rounds=sum(row['zero_update_round']
                                   for row in rounds),
            surviving_weight_mass=_mean(
                [row['surviving_weight_mass'] for row in rounds]),
            effective_malicious_weight_mass=_mean(
                [row['effective_malicious_weight_mass'] for row in rounds]),
            effective_honest_weight_mass=_mean(
                [row['effective_honest_weight_mass'] for row in rounds]),
            task_gate_ess=_mean([row['ess'] for row in rounds]),
            ESS=_mean([row['ess'] for row in rounds]))
    values.update(_cosine_summary(clients))
    values.update({name: float(result['final'][name])
                   for name in clean.METRICS})
    summary = dict(schema=SCHEMA, completed=True, seed=seed,
                   variant=variant, source='new_run',
                   result_source='new_run', training_executed=True,
                   cosine_distribution={name: values[name]
                                        for name in COSINE_FIELDS},
                   values=values)
    summary.update(values)
    return summary


def _historical_original(args, seed, *, write_output):
    """Reuse the completed benchmark, without model/data construction."""
    cfg = _config(args, 'original', seed)
    directory, old_manifest, old_result, comparison, checks = (
        _checked_historical(args, cfg))
    source_path = str(directory)
    manifest = dict(old_manifest)
    manifest.update(schema=SCHEMA, variant='original',
                    source='historical_reuse', training_executed=False,
                    historical_result_path=source_path,
                    historical_manifest_sha256=clean._hash_parts(old_manifest))
    manifest['ablation_output_dir'] = str(_directory(args, 'original', seed))
    metrics = dict(old_result['metrics'])
    diagnostics = old_result.get('method_diagnostics') or {}
    averages = diagnostics.get('averages') or {}
    values = {name: None for name in SUMMARY_FIELDS}
    values.update(metrics)
    values.update(ess=averages.get('avg_ess'),
                  rho_raw=averages.get('avg_rho_raw'),
                  rho_calibrated=averages.get('avg_rho_calibrated'),
                  safe_mode_rounds=0)
    summary = dict(schema=SCHEMA, completed=True, seed=seed,
                   variant='original', source='historical_reuse',
                   result_source='historical_reuse', training_executed=False,
                   historical_result_path=source_path,
                   config_comparison=comparison, fairness_checks=checks,
                   manifest_sha256=clean._hash_parts(manifest),
                   values=values)
    summary.update(values)
    payload = dict(
        schema=SCHEMA, completed=True, variant='original', seed=seed,
        attack=args.attack, mal_frac=args.mal_frac,
        source='historical_reuse', result_source='historical_reuse',
        training_executed=False, historical_result_path=source_path,
        historical_manifest_sha256=clean._hash_parts(old_manifest),
        manifest_sha256=clean._hash_parts(manifest), metrics=metrics,
        round_metrics=old_result['round_metrics'],
        method_diagnostics=diagnostics,
        selected_client_ids_by_round=old_result.get(
            'selected_client_ids_by_round'))
    if write_output:
        output = _directory(args, 'original', seed)
        paths = (output / 'experiment_config.json',
                 output / 'metrics.json',
                 output / 'diagnostic_summary.json')
        existing = all(path.is_file() for path in paths)
        same = (existing and clean._read(paths[0]) == manifest and
                clean._read(paths[1]) == payload and
                clean._read(paths[2]) == summary)
        if not same:
            # Old retrained-control diagnostics must never masquerade as the
            # historical control; archive only this ablation's own artifacts.
            for name in ('experiment_config.json', 'metrics.json',
                         'diagnostic_summary.json',
                         'client_round_diagnostics.csv',
                         'round_diagnostics.csv', 'round_metrics.csv'):
                clean._archive(output / name)
            clean._json(paths[0], manifest)
            clean._json(paths[2], summary)
            clean._json(paths[1], payload)  # Completion marker written last.
    print(f'[HISTORICAL REUSE] original seed={seed} from {directory}; '
          'training_executed=false', flush=True)
    print('[HISTORICAL FAIRNESS] ' + ' '.join(
        f'{name}={item["status"]}' for name, item in checks.items()),
        flush=True)
    return manifest, payload, summary


def _repair_fraction_summary(summary):
    """Correct only the stored fraction using the stored summary masses."""
    summary = dict(summary)
    values = dict(summary.get('values') or {})
    fraction = _effective_malicious_fraction(values)
    if fraction is None:
        raise RuntimeError('Saved summary lacks malicious/honest weight masses')
    values['effective_malicious_weight_fraction'] = fraction
    summary['values'] = values
    summary['effective_malicious_weight_fraction'] = fraction
    return summary


def _enrich_saved_summary(directory, summary):
    """Fill table-only cosine diagnostics from saved CSVs."""
    summary = dict(summary)
    values = dict(summary.get('values') or {})
    if any(name not in values for name in COSINE_FIELDS):
        with (directory / 'client_round_diagnostics.csv').open(
                newline='', encoding='utf-8-sig') as stream:
            clients = list(csv.DictReader(stream))
        for name, value in _cosine_summary(clients).items():
            values.setdefault(name, value)
    summary['values'] = values
    summary.setdefault('result_source', 'new_run')
    return summary


def _validate_saved(args, variant, seed, source_hash, strict=True,
                    repair_summary=False):
    directory = _directory(args, variant, seed)
    mp, rp, sp = (directory / 'experiment_config.json',
                  directory / 'metrics.json',
                  directory / 'diagnostic_summary.json')
    if not all(path.is_file() for path in (mp, rp, sp)):
        return None
    manifest, payload, summary = (clean._read(mp), clean._read(rp),
                                  clean._read(sp))
    expected_cfg = _config(args, variant, seed)
    expected = clean._scientific_config(expected_cfg)
    clean_manifest, _ = attack_runner._clean_reference(
        _attack_args(args), 'sichainfl', seed)
    good = (manifest.get('schema') == SCHEMA and
            manifest.get('variant') == variant and
            manifest.get('scientific_config') == expected and
            manifest.get('dataset_sha256') == clean._dataset_sha256(args.data_dir) and
            manifest.get('clean_manifest_sha256') ==
            clean._hash_parts(clean_manifest) and
            all(isinstance(manifest.get(name), str) and
                len(manifest[name]) == 64 for name in FAIRNESS_FIELDS) and
            payload.get('completed') is True and
            payload.get('manifest_sha256') == clean._hash_parts(manifest) and
            summary.get('completed') is True and
            summary.get('manifest_sha256') == clean._hash_parts(manifest) and
            (not getattr(expected_cfg, 'trusted_root_gain_diagnostic', False) or
             (directory / 'trusted_root_validation_gain_seed0.csv').is_file()) and
            (not getattr(expected_cfg, 'normal_path_gain_diagnostic', False) or
             all((directory / name).is_file() for name in (
                 'normal_path_validation_gain_seed0.csv',
                 'normal_path_hypothetical_gate_seed0.csv',
                 'normal_path_validation_gain_summary_seed0.json'))) and
            all((directory / name).is_file() for name in (
                'client_round_diagnostics.csv', 'round_diagnostics.csv',
                'round_metrics.csv')) and
            (variant != 'trust_soft_task_gate' or
             (all((directory / name).is_file() for name in (
                 'summary.json', 'per_round.csv',
                 'task_gate_client_diagnostics.csv')) and
              clean._read(directory / 'summary.json').get(
                  'manifest_sha256') == clean._hash_parts(manifest))))
    if not good:
        if strict:
            raise RuntimeError(f'Completed or partial output is incompatible: {directory}')
        return None
    _, _, _, _, checks = _checked_historical(
        args, _config(args, variant, seed), current=manifest)
    print(f'[HISTORICAL FAIRNESS] {variant} seed={seed} ' + ' '.join(
        f'{name}={item["status"]}' for name, item in checks.items()),
        flush=True)
    repaired = _repair_fraction_summary(summary)
    if repair_summary and repaired != summary:
        clean._archive(sp)
        clean._json(sp, repaired)
        print(f'[SUMMARY REPAIRED] {sp}: '
              f'effective_malicious_weight_fraction='
              f'{repaired["effective_malicious_weight_fraction"]}',
              flush=True)
    return manifest, payload, _enrich_saved_summary(directory, repaired)


def _revalidate_original(args, seed):
    """Read-only validation of the canonical benchmark, never a retrained V0."""
    return _historical_original(args, seed, write_output=False)


def _run_round4_scaling_only(args, source_hash):
    """Recreate four training rounds, then inspect val only; never use test."""
    variant, seed = 'trust_soft_gain_gate', 0
    directory = _directory(args, variant, seed)
    marker = directory / 'round4_weight_scaling_complete.json'
    manifest_path = directory / 'experiment_config.json'
    expected_files = (
        manifest_path, directory / 'round4_weight_scaling_diagnostic.csv',
        directory / 'round4_weight_scaling_summary.json',
        directory / 'round4_weight_scaling_indices.json', marker)
    if marker.is_file() and args.resume and not args.force:
        if not all(path.is_file() for path in expected_files):
            raise RuntimeError(f'{directory}: incomplete diagnostic; do not resume')
        previous = clean._read(manifest_path)
        expected = clean._scientific_config(_config(args, variant, seed))
        if (previous.get('schema') != SCHEMA or
                previous.get('scientific_config') != expected or
                previous.get('dataset_sha256') !=
                clean._dataset_sha256(args.data_dir)):
            raise RuntimeError(f'{directory}: incompatible diagnostic; do not resume')
        print(f'[SKIP] completed Round-4 diagnostic: {directory}', flush=True)
        return
    if directory.is_dir() and any(directory.iterdir()) and not args.force:
        raise RuntimeError(f'{directory}: output is not empty; use a fresh --out '
                           'or --force to archive and replace its known files')
    if args.force:
        for path in expected_files:
            clean._archive(path)

    cfg = _config(args, variant, seed)
    clean_manifest, _ = attack_runner._clean_reference(
        _attack_args(args), 'sichainfl', seed)
    cfg.rho0_fixed = float(clean_manifest['rho0'])
    experiment = TrustAnchoredSIChainFL(cfg)
    manifest = _manifest(args, cfg, variant, experiment,
                         clean_manifest, source_hash)
    _, _, _, _, checks = _checked_historical(args, cfg, current=manifest)
    print('[HISTORICAL FAIRNESS] trust_soft_gain_gate seed=0 ' + ' '.join(
        f'{name}={item["status"]}' for name, item in checks.items()),
        flush=True)
    print('EXPERIMENT_CONFIG=' + clean._canonical(manifest), flush=True)
    print('[RUN] PA=90% seed=0: four rounds, validation-only diagnostic',
          flush=True)
    history = []
    for round_idx in range(4):
        info = experiment.round(round_idx)
        history.append({'round': round_idx + 1, **info})
        print(f'[ROUND] {round_idx + 1}/4 selected='
              f'{info["selected_client_ids"]}', flush=True)
    result = {'history': history}
    rows, summary, indices = _round4_scaling_outputs(
        experiment, result, manifest)
    payload = dict(
        diagnostic_only=True, test_evaluation_executed=False,
        rounds_completed=4,
        selected_client_ids_by_round=[row['selected_client_ids']
                                      for row in history],
        round_identity=_identity_rows(history, experiment.mal))
    summary['reference_trajectory_check'] = (
        _round4_reference_check(manifest, payload))
    summary['test_evaluation_executed'] = False
    clean._json(manifest_path, manifest)
    clean._csv(directory / 'round4_weight_scaling_diagnostic.csv',
               rows, ROUND4_SCALING_FIELDS)
    clean._json(directory / 'round4_weight_scaling_summary.json', summary)
    clean._json(directory / 'round4_weight_scaling_indices.json', indices)
    clean._json(marker, payload)  # Completion marker is written last.
    if not all(path.is_file() for path in expected_files):
        raise RuntimeError(f'Round-4 diagnostic artifacts were not written: {directory}')
    _print_round4_scaling_summary(summary)
    print('[ROUND4 REFERENCE TRAJECTORY] ' +
          str(summary['reference_trajectory_check']), flush=True)
    print(f'[COMPLETE] {directory}', flush=True)


def _run_task_aligned_gain_only(args, source_hash):
    """Run the unchanged ten-round defense, observing validation only."""
    if not hasattr(TrustAnchoredSIChainFL, '_task_aligned_gain_diagnostic'):
        raise RuntimeError(
            'Task-aligned diagnostic implementation is missing from '
            'trust_anchored_sichainfl.py; upload both updated Python files '
            'before rerunning on the server.')
    variant, seed = 'trust_soft_gain_gate', 0
    directory = _directory(args, variant, seed)
    manifest_path = directory / 'experiment_config.json'
    csv_path = directory / 'task_aligned_validation_gain_seed0.csv'
    round_path = directory / 'task_aligned_validation_gain_round_summary.csv'
    summary_path = directory / 'task_aligned_validation_gain_summary.json'
    marker = directory / 'task_aligned_validation_gain_complete.json'
    expected_files = (manifest_path, csv_path, round_path,
                      summary_path, marker)
    if marker.is_file() and args.resume and not args.force:
        if not all(path.is_file() for path in expected_files):
            raise RuntimeError(
                f'{directory}: completion marker exists but task-aligned '
                'artifacts are missing; --resume cannot recover intermediate '
                'client updates. Rerun here with --force and without '
                '--resume; existing diagnostic files will be archived.')
        previous = clean._read(manifest_path)
        expected = clean._scientific_config(_config(args, variant, seed))
        if (previous.get('schema') != SCHEMA or
                previous.get('scientific_config') != expected or
                previous.get('dataset_sha256') !=
                clean._dataset_sha256(args.data_dir)):
            raise RuntimeError(f'{directory}: incompatible diagnostic; do not resume')
        print(f'[SKIP] completed task-aligned diagnostic: {csv_path}',
              flush=True)
        return
    if directory.is_dir() and any(directory.iterdir()) and not args.force:
        raise RuntimeError(
            f'{directory}: existing output has no complete task-aligned '
            'diagnostic. --resume cannot reconstruct intermediate client '
            'updates. Rerun here with --force and without --resume; '
            'existing diagnostic files will be archived.')
    if args.force:
        for path in expected_files:
            clean._archive(path)

    cfg = _config(args, variant, seed)
    if (cfg.rounds != 10 or cfg.val_size != 1000 or cfg.eval_seed != 2025 or
            cfg.rare_utility != 'full'):
        raise RuntimeError('Task diagnostic requires fixed rounds=10, '
                           'val_size=1000, eval_seed=2025, '
                           'rare_utility=full')
    clean_manifest, _ = attack_runner._clean_reference(
        _attack_args(args), 'sichainfl', seed)
    cfg.rho0_fixed = float(clean_manifest['rho0'])
    experiment = TrustAnchoredSIChainFL(cfg)
    manifest = _manifest(args, cfg, variant, experiment,
                         clean_manifest, source_hash)
    _, _, _, _, checks = _checked_historical(args, cfg, current=manifest)
    print('[HISTORICAL FAIRNESS] trust_soft_gain_gate seed=0 ' + ' '.join(
        f'{name}={item["status"]}' for name, item in checks.items()),
        flush=True)
    print('EXPERIMENT_CONFIG=' + clean._canonical(manifest), flush=True)
    print('[RUN] task-aligned gain: PA=90%, seed=0, '
          'fixed validation only, all ten rounds', flush=True)
    records, selected_by_round = [], []
    for round_idx in range(cfg.rounds):
        info = experiment.round(round_idx)
        if 'task_aligned_gain_diagnostic' not in info:
            raise RuntimeError(
                f'Round {round_idx + 1} did not emit task-aligned diagnostics')
        selected_by_round.append(info['selected_client_ids'])
        records.extend(info['task_aligned_gain_diagnostic'])
        print(f'[ROUND] {round_idx + 1}/{cfg.rounds} '
              f'candidates={len(info["task_aligned_gain_diagnostic"])}',
              flush=True)
    rows, round_rows, summary = _task_gain_outputs(
        experiment, records, manifest)
    missing = {1, 2, 4} - {row['round'] for row in rows}
    if missing:
        raise RuntimeError(
            'Expected mechanism-critical rounds have no candidates: '
            f'{sorted(missing)}; inspect the seed-0 trajectory')
    summary['reference_fairness_checks'] = checks
    summary['selected_client_ids_by_round'] = selected_by_round
    clean._json(manifest_path, manifest)
    clean._csv(csv_path, rows, TASK_GAIN_FIELDS)
    clean._csv(round_path, round_rows, TASK_ROUND_FIELDS)
    clean._json(summary_path, summary)
    clean._json(marker, dict(
        completed=True, diagnostic_only=True,
        test_evaluation_executed=False,
        rounds_completed=cfg.rounds, candidate_count=len(rows),
        eval_subset_hash=manifest['eval_subset_hash'],
        csv_path=str(csv_path), summary_path=str(summary_path)))
    if not all(path.is_file() for path in expected_files):
        raise RuntimeError(f'Task diagnostic artifacts were not written: {directory}')
    print('[TASK-ALIGNED GAIN DIAGNOSTIC] '
          f'candidates={len(rows)} eval_subset_hash='
          f'{manifest["eval_subset_hash"]}', flush=True)
    for round_number in (1, 2, 4):
        print(f'[ROUND {round_number} MECHANISM]', flush=True)
        for row in summary['mechanism_rounds'][str(round_number)]:
            print(f'  client={row["client_id"]} '
                  f'honest={not row["is_malicious"]} '
                  f'path={row["path_type"]} '
                  f'alpha={row["pre_gain_weight"]:.6g} '
                  f'loss_gain(full/scaled)='
                  f'{row["loss_gain_full"]:.6g}/'
                  f'{row["loss_gain_scaled"]:.6g} '
                  f'mae_gain(full/scaled)='
                  f'{row["mae_gain_full"]:.6g}/'
                  f'{row["mae_gain_scaled"]:.6g} '
                  f'event_cont_gain(full/scaled)='
                  f'{row["event_mae_continuation_gain_full"]}/'
                  f'{row["event_mae_continuation_gain_scaled"]} '
                  f'task_gain(full/scaled)='
                  f'{row["task_utility_gain_full"]:.6g}/'
                  f'{row["task_utility_gain_scaled"]:.6g}',
                  flush=True)
    for label, item in summary['label_summary'].items():
        print(f'[LABEL SUMMARY] {label} n={item["n"]} '
              f'positive_gate_fractions='
              f'{item["positive_gate_fractions"]}', flush=True)
        for signal, distribution in item['gain_distributions'].items():
            print(f'  {signal}: mean={distribution["mean"]} '
                  f'median={distribution["median"]} '
                  f'n={distribution["n"]}', flush=True)
    print(f'[ROUND GATE TABLE] {round_path} '
          f'rows={len(round_rows)}', flush=True)
    print(f'[COMPLETE] {csv_path}', flush=True)


def _run_one(args, variant, seed, source_hash):
    if variant == 'original':
        return _historical_original(
            args, seed, write_output=not (args.summary_only or args.resume))
    directory = _directory(args, variant, seed)
    mp, rp, sp = (directory / 'experiment_config.json',
                  directory / 'metrics.json',
                  directory / 'diagnostic_summary.json')
    complete = False
    if rp.is_file():
        try:
            complete = clean._read(rp).get('completed') is True
        except (ValueError, json.JSONDecodeError):
            pass
    if complete and not args.force:
        if mp.is_file():
            previous = clean._read(mp)
            if (previous.get('schema') != SCHEMA or
                    previous.get('variant') != variant or
                    previous.get('scientific_config') !=
                    clean._scientific_config(_config(args, variant, seed)) or
                    previous.get('dataset_sha256') !=
                    clean._dataset_sha256(args.data_dir)):
                raise RuntimeError(
                    f'{directory}: completed result has incompatible '
                    'manifest; use --force only if replacement is intended')
        saved = _validate_saved(
            args, variant, seed, source_hash,
            repair_summary=args.summary_only and
            variant not in ('trust_soft', 'trust_soft_rescue',
                            'trust_soft_task_gate'))
        if saved is not None:
            if args.summary_only:
                return saved
            if args.resume:
                print(f'[SKIP] {variant} {args.attack} seed={seed}', flush=True)
                return saved
            raise RuntimeError(f'{directory}: completed; use --resume or --force')
    if args.summary_only:
        saved = _validate_saved(
            args, variant, seed, source_hash,
            repair_summary=variant != 'trust_soft_task_gate')
        if saved is None:
            raise RuntimeError(f'No complete matching result: {directory}')
        return saved

    cfg = _config(args, variant, seed)
    clean_manifest, _ = attack_runner._clean_reference(
        _attack_args(args), 'sichainfl', seed)
    cfg.rho0_fixed = float(clean_manifest['rho0'])
    experiment = TrustAnchoredSIChainFL(cfg)
    manifest = _manifest(args, cfg, variant, experiment,
                         clean_manifest, source_hash)
    _, _, _, _, checks = _checked_historical(args, cfg, current=manifest)
    print(f'[HISTORICAL FAIRNESS] {variant} seed={seed} ' + ' '.join(
        f'{name}={item["status"]}' for name, item in checks.items()),
        flush=True)
    for previous_variant in args.variants:
        if previous_variant == variant:
            continue
        other_path = (_directory(args, previous_variant, seed) /
                      'experiment_config.json')
        if other_path.is_file():
            other = clean._read(other_path)
            if other.get('dataset_sha256') == manifest['dataset_sha256']:
                for name in FAIRNESS_FIELDS:
                    if (other.get(name) is not None and
                            manifest.get(name) is not None and
                            other[name] != manifest[name]):
                        raise RuntimeError(
                            f'[FAIRNESS FAIL] seed={seed} {variant}: {name}')
    for name in ('experiment_config.json', 'metrics.json',
                 'diagnostic_summary.json', 'client_round_diagnostics.csv',
                 'round_diagnostics.csv', 'round_metrics.csv'):
        clean._archive(directory / name)
    if variant == 'trust_soft_task_gate':
        for name in ('summary.json', 'per_round.csv',
                     'task_gate_client_diagnostics.csv'):
            clean._archive(directory / name)
    if getattr(cfg, 'trusted_root_gain_diagnostic', False):
        clean._archive(directory / 'trusted_root_validation_gain_seed0.csv')
    if getattr(cfg, 'normal_path_gain_diagnostic', False):
        for name in ('normal_path_validation_gain_seed0.csv',
                     'normal_path_hypothetical_gate_seed0.csv',
                     'normal_path_validation_gain_summary_seed0.json'):
            clean._archive(directory / name)
    clean._json(mp, manifest)
    print('EXPERIMENT_CONFIG=' + clean._canonical(manifest), flush=True)
    print(f'[RUN] {variant} {args.attack} {args.mal_frac:.2f} seed={seed}',
          flush=True)
    result = experiment.run(log=lambda row: print(
        f'{variant} seed={seed} round={row["round"]} '
        f'mae={row["mae"]} event_mae_continuation='
        f'{row["event_mae_continuation"]}', flush=True))
    clients, rounds = _diagnostics(experiment, result, variant)
    if variant in ('trust_soft_gain_rescue', 'trust_soft_gain_gate'):
        if any(row['root_subset_hash'] != manifest['root_subset_hash']
               for row in clients):
            raise RuntimeError('Gain evaluation used a different trusted-root subset')
        for round_number in {row['round'] for row in clients}:
            baselines = {row['root_validation_loss_before'] for row in clients
                         if row['round'] == round_number and
                         row['root_validation_loss_before'] is not None}
            if len(baselines) > 1:
                raise RuntimeError(
                    f'Round {round_number} gain candidates used different baseline losses')
    root_gain_rows = []
    if getattr(cfg, 'trusted_root_gain_diagnostic', False):
        root_gain_rows = [
            {name: row[name] for name in ROOT_GAIN_FIELDS}
            for row in clients if row['root_validation_gain'] is not None]
        if any(row['root_subset_hash'] != manifest['root_subset_hash']
               for row in root_gain_rows):
            raise RuntimeError('Root-gain candidate used a different root subset')
        for round_number in (2, 6, 8):
            baselines = {row['root_validation_loss_before']
                         for row in root_gain_rows
                         if row['round'] == round_number}
            if len(baselines) > 1:
                raise RuntimeError(
                    f'Round {round_number} candidates have different base loss')
    normal_gain_rows, normal_hypothetical, normal_distributions = [], [], {}
    if getattr(cfg, 'normal_path_gain_diagnostic', False):
        normal_gain_rows, normal_hypothetical, normal_distributions = (
            _normal_path_gain_outputs(
                clients, result, manifest['root_subset_hash']))
    summary = _summary(seed, variant, clients, rounds, result)
    summary['manifest_sha256'] = clean._hash_parts(manifest)
    metrics = {name: float(result['final'][name]) for name in clean.METRICS}
    if any(not math.isfinite(value) for value in metrics.values()):
        raise RuntimeError(f'{directory}: non-finite final metric')
    if variant == 'trust_soft_task_gate':
        summary['final_metrics'] = metrics
    payload = dict(
        schema=SCHEMA, completed=True, variant=variant, seed=seed,
        source='new_run', result_source='new_run', training_executed=True,
        attack=args.attack, mal_frac=args.mal_frac,
        manifest_sha256=clean._hash_parts(manifest),
        metrics=metrics, averages=result['averages'],
        selected_client_ids_by_round=[row['selected_client_ids']
                                      for row in result['history']],
        round_identity=_identity_rows(result['history'], experiment.mal),
        final_model_checksum=clean._realized_hash(experiment.theta))
    if variant in NEW_VARIANTS:
        payload['selected_client_ids_by_round_hash'] = clean._realized_hash(
            np.asarray(payload['selected_client_ids_by_round'],
                       dtype=np.int64))
    if getattr(cfg, 'trusted_root_gain_diagnostic', False):
        payload['trusted_root_gain_row_count'] = len(root_gain_rows)
    if getattr(cfg, 'normal_path_gain_diagnostic', False):
        payload['normal_path_gain_row_count'] = len(normal_gain_rows)
    clean._csv(directory / 'client_round_diagnostics.csv', clients,
               tuple(clients[0]))
    clean._csv(directory / 'round_diagnostics.csv', rounds,
               tuple(rounds[0]))
    clean._csv(directory / 'round_metrics.csv', [
        {'round': row['round'], **{name: row[name] for name in clean.METRICS}}
        for row in rounds], ('round', *clean.METRICS))
    if variant == 'trust_soft_task_gate':
        candidate_rows = _task_gate_candidate_rows(result)
        clean._csv(directory / 'task_gate_client_diagnostics.csv',
                   candidate_rows, TASK_GATE_CLIENT_FIELDS)
        clean._csv(directory / 'per_round.csv', rounds,
                   tuple(rounds[0]))
    if getattr(cfg, 'trusted_root_gain_diagnostic', False):
        clean._csv(directory / 'trusted_root_validation_gain_seed0.csv',
                   root_gain_rows, ROOT_GAIN_FIELDS)
    if getattr(cfg, 'normal_path_gain_diagnostic', False):
        clean._csv(directory / 'normal_path_validation_gain_seed0.csv',
                   normal_gain_rows, NORMAL_GAIN_FIELDS)
        clean._csv(directory / 'normal_path_hypothetical_gate_seed0.csv',
                   normal_hypothetical, NORMAL_HYPOTHETICAL_FIELDS)
        clean._json(directory / 'normal_path_validation_gain_summary_seed0.json',
                    dict(diagnostic_only=True, seed=seed,
                         root_subset_hash=manifest['root_subset_hash'],
                         target_rounds=list(NORMAL_GAIN_ROUNDS),
                         gain_distributions=normal_distributions,
                         hypothetical_rounds=normal_hypothetical))
        for row in normal_hypothetical:
            print(f'[NORMAL GAIN] round={row["round"]} '
                  f'evaluated={row["evaluated_client_count"]} '
                  f'positive={row["positive_gain_client_count"]} '
                  f'hypothetical={row["status"]} '
                  f'malicious_weight='
                  f'{row["hypothetical_malicious_weight_mass"]}', flush=True)
    clean._json(sp, summary)
    if variant == 'trust_soft_task_gate':
        clean._json(directory / 'summary.json', summary)
    clean._json(rp, payload)  # The completion marker is written last.
    print(f'[COMPLETE] {directory}', flush=True)
    return manifest, payload, summary


def _assert_fairness(group, condition, seed):
    checked, unavailable = [], []
    for name in FAIRNESS_FIELDS:
        present = [manifest[name] for manifest, _, _ in group
                   if manifest.get(name) is not None]
        if len(present) < len(group) or len(group) < 2:
            unavailable.append(name)
        if len(set(present)) > 1:
            raise RuntimeError(
                f'[FAIRNESS FAIL] {condition} seed={seed}: {name}')
        if len(present) == len(group) and len(group) > 1:
            checked.append(name)
    sampled = [payload.get('selected_client_ids_by_round')
               for _, payload, _ in group]
    available_sampling = [item for item in sampled if item is not None]
    if any(item != available_sampling[0] for item in available_sampling[1:]):
        raise RuntimeError(
            f'[FAIRNESS FAIL] {condition} seed={seed}: client sampling')
    if len(available_sampling) < len(group) or len(group) < 2:
        unavailable.append('selected_client_ids_by_round')
    elif len(available_sampling) > 1:
        checked.append('selected_client_ids_by_round')
    sampling_hashes = [payload.get('selected_client_ids_by_round_hash')
                       for _, payload, _ in group]
    present_hashes = [value for value in sampling_hashes if value is not None]
    if len(set(present_hashes)) > 1:
        raise RuntimeError(
            f'[FAIRNESS FAIL] {condition} seed={seed}: '
            'selected_client_ids_by_round_hash')
    if len(present_hashes) < len(group) or len(group) < 2:
        unavailable.append('selected_client_ids_by_round_hash')
    elif len(present_hashes) > 1:
        checked.append('selected_client_ids_by_round_hash')
    print(f'[FAIRNESS] {condition} seed={seed} PASS={checked} '
          f'UNAVAILABLE={unavailable}', flush=True)


def _summaries(args, data):
    condition = f'{args.attack}_{args.mal_frac:.2f}'
    task_gate_selected = 'trust_soft_task_gate' in args.variants
    table_fields = (TABLE_FIELDS + TASK_GATE_SUMMARY_FIELDS
                    if task_gate_selected else TABLE_FIELDS)
    summary_fields = (SUMMARY_FIELDS + TASK_GATE_SUMMARY_FIELDS
                      if task_gate_selected else SUMMARY_FIELDS)
    if args.seeds == [0]:
        rows = []
        for variant in args.variants:
            summary = data[(variant, 0)][2]
            values = summary['values']
            rows.append({'variant': variant,
                         'result_source': summary.get(
                             'result_source', 'new_run'), **{
                field: values.get(field) for field in table_fields[2:]}})
        table_name = ('seed0_gain_gate_ablation_table.csv'
                      if 'trust_soft_gain_gate' in args.variants
                      else 'seed0_ablation_table.csv')
        clean._csv(args.out / condition / table_name,
                   rows, table_fields)
    if set(args.seeds) == {0, 1, 2, 3, 4}:
        rows = []
        for variant in args.variants:
            for metric in summary_fields:
                values = [data[(variant, seed)][2]['values'].get(metric)
                          for seed in args.seeds]
                finite = [float(value) for value in values
                          if value is not None]
                rows.append(dict(
                    variant=variant,
                    result_source=data[(variant, args.seeds[0])][2].get(
                        'result_source', 'new_run'), metric=metric,
                    mean=statistics.mean(finite) if finite else None,
                    std=(statistics.stdev(finite)
                         if len(finite) > 1 else None),
                    n=len(finite),
                    per_seed={str(seed): value
                              for seed, value in zip(args.seeds, values)}))
        out = args.out / condition
        stem = ('gain_gate_ablation_5seed_summary'
                if 'trust_soft_gain_gate' in args.variants
                else 'ablation_5seed_summary')
        clean._csv(out / f'{stem}.csv', [
            {key: row[key] for key in (
                'variant', 'result_source', 'metric', 'mean', 'std', 'n')}
            for row in rows],
            ('variant', 'result_source', 'metric', 'mean', 'std', 'n'))
        clean._json(out / f'{stem}.json', dict(
            schema=SCHEMA, attack=args.attack, mal_frac=args.mal_frac,
            seeds=args.seeds, rows=rows))


def main(argv=None):
    args = arguments(argv)
    if args.revalidate_original_only:
        for seed in args.seeds:
            _revalidate_original(args, seed)
        return
    source_hash = _source_hash()
    if args.round4_scaling_diagnostic:
        _run_round4_scaling_only(args, source_hash)
        return
    if args.task_aligned_gain_diagnostic:
        _run_task_aligned_gain_only(args, source_hash)
        return
    data = {}
    for seed in args.seeds:
        group = []
        for variant in args.variants:
            result = _run_one(args, variant, seed, source_hash)
            data[(variant, seed)] = result
            group.append(result)
        if len(group) > 1:
            _assert_fairness(group, f'{args.attack}_{args.mal_frac:.2f}', seed)
    _summaries(args, data)
    print(f'Ablation outputs: {args.out}', flush=True)


if __name__ == '__main__':
    main()
