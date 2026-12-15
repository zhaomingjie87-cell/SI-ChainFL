"""Experiment 6: adversarial PEMS03 rare-event baseline comparison.

Only orchestrates existing FR/PA, RareEventFL, and CalibratedRareEventFL.
No attack, aggregation, data-generation, or evaluation rule is changed here.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np
import torch

import run_rare_event_baseline_comparison as clean
from rare_event_calibration import CalibratedRareEventFL
from rare_event_experiment import RareEventFL


ATTACKS = ('fr', 'pa')
RATIOS = (0.10, 0.50, 0.90)
SCHEMA = 'pems03_rare_attack_baseline_comparison_v1'
PRIMARY = ('mae', 'event_mae_continuation',
           'auprc_continuation', 'mcc_continuation')
EPS = 1e-12


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        description='FR/PA robustness benchmark on predictable rare PEMS03')
    parser.add_argument('--methods', nargs='+', choices=clean.METHODS_REQUESTED,
                        default=list(clean.METHODS_REQUESTED))
    parser.add_argument('--attacks', nargs='+', choices=ATTACKS,
                        default=list(ATTACKS))
    parser.add_argument('--mal-fracs', nargs='+', type=float,
                        default=list(RATIOS))
    parser.add_argument('--seeds', nargs='+', type=int,
                        default=[0, 1, 2, 3, 4])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--amp', dest='amp', action='store_true')
    parser.add_argument('--no_amp', dest='amp', action='store_false')
    parser.set_defaults(amp=True)
    parser.add_argument('--data_dir', default='data')
    parser.add_argument('--artifact_dir', default='rare_event_artifacts')
    parser.add_argument('--clean-out', type=Path,
                        default=Path('results/pems03_rare_baseline_comparison'))
    parser.add_argument('--out', type=Path,
                        default=Path('results/pems03_rare_attack_baseline_comparison'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args(argv)
    for name in ('methods', 'attacks', 'mal_fracs', 'seeds'):
        values = getattr(args, name)
        if not values or len(values) != len(set(values)):
            parser.error(f'--{name.replace("_", "-")} needs distinct values')
    if any(not math.isfinite(value) or value not in RATIOS
           for value in args.mal_fracs):
        parser.error('--mal-fracs must be selected from 0.10 0.50 0.90')
    if args.resume and args.force:
        parser.error('--resume and --force are mutually exclusive')
    if args.summary_only and args.force:
        parser.error('--summary-only cannot use --force')
    return args


def _ratio_name(ratio):
    return f'mal_{ratio:.2f}'


def _directory(args, attack, ratio, method, seed):
    return args.out / attack / _ratio_name(ratio) / method / f'seed_{seed}'


def _clean_args(args):
    return argparse.Namespace(
        out=args.clean_out, device=args.device, amp=args.amp,
        data_dir=args.data_dir, artifact_dir=args.artifact_dir)


def _config(args, attack, ratio, method, seed):
    cfg = clean._config(_clean_args(args), method, seed)
    cfg.attack = attack
    cfg.mal_frac = float(ratio)
    cfg.out = str(_directory(args, attack, ratio, method, seed))
    return cfg


def _source_hash():
    digest = hashlib.sha256()
    digest.update(clean._source_sha256().encode('ascii'))
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def _historical_world_matches(args, method, seed, manifest, fingerprints):
    path = args.clean_out / f'fairness_reference_seed{seed}.json'
    if not path.is_file():
        return False
    reference = clean._read(path)
    historical = reference.get('historical_results', {}).get(method, {})
    return bool(
        reference.get('seed') == seed and
        reference.get('existing_results_verified') is True and
        historical.get('status') == 'PASS' and
        historical.get('manifest_sha256') == clean._hash_parts(manifest) and
        all(reference.get(name) == value and
            historical.get('fingerprints', {}).get(name) == value
            for name, value in fingerprints.items()))


def _clean_reference(args, method, seed, fingerprints=None):
    directory = args.clean_out / method / f'seed_{seed}'
    manifest_path = directory / 'experiment_config.json'
    metrics_path = directory / 'metrics.json'
    if not manifest_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(
            f'No complete clean reference for {method} seed={seed}: {directory}')
    manifest, result = clean._read(manifest_path), clean._read(metrics_path)
    expected_cfg = clean._config(_clean_args(args), method, seed)
    requested = clean._scientific_config(expected_cfg)
    fields = (
        'dataset', 'method', 'seed', 'rounds', 'local_epochs', 'n_clients',
        'frac', 'batch', 'val_size', 'event_source', 'event_predictable',
        'event_ratio', 'event_severity', 'event_duration',
        'event_precursor_steps', 'event_min_precursor_steps',
        'event_type_mode', 'continuation_ratio',
        'continuation_ratio_target', 'event_partition',
        'event_seed', 'partition_seed', 'eval_seed')
    for name in fields:
        if manifest.get(name) != getattr(expected_cfg, name):
            raise RuntimeError(
                f'{manifest_path}: clean reference mismatch: {name}')
    for name, value in (('attack', 'none'), ('mal_frac', 0.0),
                        ('byz_frac', 0.0), ('dp', 'none')):
        if manifest.get(name) != value:
            raise RuntimeError(
                f'{manifest_path}: clean reference mismatch: {name}')
    if method == 'sichainfl':
        for name in ('rare_lambda', 'rare_event_mae_weight',
                     'rare_auprc_weight', 'rare_mcc_weight'):
            if manifest.get(name) != getattr(expected_cfg, name):
                raise RuntimeError(
                    f'{manifest_path}: clean SI-ChainFL mismatch: {name}')
        if manifest.get('frozen_defense') is not False:
            raise RuntimeError(f'{manifest_path}: clean defense was frozen')
    if (manifest.get('scientific_config') != requested or
            manifest.get('dataset_sha256') !=
            clean._dataset_sha256(args.data_dir)):
        raise RuntimeError(
            f'{manifest_path}: clean configuration or PEMS03 files differ')
    clean._validate_metrics(result, method, seed, manifest, expected_cfg.rounds)
    if not (directory / 'metrics.csv').is_file() or not (
            directory / 'round_metrics.csv').is_file():
        raise RuntimeError(f'{directory}: incomplete clean output artifacts')
    if fingerprints is not None:
        old_world = manifest.get('world_identity')
        present = [name for name in fingerprints if name in manifest]
        if old_world is not None:
            # The original world hash was bound to metrics.json by its
            # manifest_sha256; the new hashes require a verified sidecar or
            # existing top-level hashes for a cross-experiment comparison.
            if len(present) != len(fingerprints) and not _historical_world_matches(
                    args, method, seed, manifest, fingerprints):
                raise RuntimeError(
                    f'{manifest_path}: run clean --verify-fairness-only first')
        elif len(present) != len(fingerprints):
            raise RuntimeError(
                f'{manifest_path}: clean event/partition/eval identity '
                'was not bound to the historical result')
        for name in present:
            if manifest[name] != fingerprints[name]:
                raise RuntimeError(f'{manifest_path}: {name} differs')
    if method == 'sichainfl':
        calibration_path = directory / 'rho0_calibration.json'
        if not calibration_path.is_file():
            raise RuntimeError(f'{calibration_path}: missing clean rho0')
        calibration = clean._read(calibration_path)
        value = calibration.get('rho0')
        if (not isinstance(value, (int, float)) or
                not math.isfinite(value) or not 0 <= value < 1 or
                manifest.get('rho0') != value):
            raise RuntimeError(f'{calibration_path}: invalid/mismatched rho0')
    return manifest, result


def _malicious(experiment):
    ids = sorted(map(int, experiment.mal))
    return ids, clean._realized_hash(np.asarray(ids, dtype=np.int64))


def _manifest(cfg, world, fingerprints, malicious_ids, malicious_hash,
              clean_manifest, source_hash):
    item = dict(
        schema=SCHEMA, method=cfg.method, seed=cfg.seed,
        dataset=cfg.dataset, rounds=cfg.rounds,
        local_epochs=cfg.local_epochs, n_clients=cfg.n_clients,
        frac=cfg.frac, batch=cfg.batch, val_size=cfg.val_size,
        attack=cfg.attack, mal_frac=cfg.mal_frac,
        byz_frac=cfg.byz_frac, dp=cfg.dp,
        event_source=cfg.event_source,
        event_predictable=cfg.event_predictable,
        event_ratio=cfg.event_ratio,
        event_severity=cfg.event_severity,
        event_duration=cfg.event_duration,
        event_precursor_steps=cfg.event_precursor_steps,
        event_min_precursor_steps=cfg.event_min_precursor_steps,
        event_type_mode=cfg.event_type_mode,
        continuation_ratio=cfg.continuation_ratio,
        continuation_ratio_target=cfg.continuation_ratio_target,
        event_partition=cfg.event_partition,
        event_seed=cfg.event_seed,
        partition_seed=cfg.partition_seed,
        eval_seed=cfg.eval_seed,
        calibration_rounds=3,
        malicious_client_ids=malicious_ids,
        malicious_client_hash=malicious_hash,
        number_of_malicious_clients=len(malicious_ids),
        world_identity=world,
        scientific_config=clean._scientific_config(cfg),
        source_sha256=source_hash,
        dataset_sha256=clean._dataset_sha256(cfg.data_dir),
        clean_manifest_sha256=clean._hash_parts(clean_manifest),
        execution=dict(device=cfg.device, amp=cfg.amp,
                       data_dir=cfg.data_dir, output_dir=cfg.out))
    item.update(fingerprints)
    if cfg.method == 'sichainfl':
        item.update(
            rare_lambda=cfg.rare_lambda,
            rare_event_mae_weight=cfg.rare_event_mae_weight,
            rare_auprc_weight=cfg.rare_auprc_weight,
            rare_mcc_weight=cfg.rare_mcc_weight,
            rho0=float(cfg.rho0_fixed),
            frozen_defense=False)
    return item


def _validate_result(result, manifest):
    if (result.get('completed') is not True or
            result.get('schema') != SCHEMA or
            result.get('method') != manifest['method'] or
            result.get('seed') != manifest['seed'] or
            result.get('attack') != manifest['attack'] or
            result.get('mal_frac') != manifest['mal_frac'] or
            result.get('manifest_sha256') != clean._hash_parts(manifest)):
        raise RuntimeError('Incomplete attack result or manifest binding mismatch')
    for name in clean.METRICS:
        value = result.get('metrics', {}).get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise RuntimeError(f'Invalid final metric {name}: {value}')
    history = result.get('round_metrics', [])
    if (len(history) != manifest['rounds'] or
            [row.get('round') for row in history] !=
            list(range(1, manifest['rounds'] + 1))):
        raise RuntimeError('Incomplete round metrics')
    for row in history:
        for name in clean.METRICS:
            value = row.get(name)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise RuntimeError(f'Invalid round {row["round"]} {name}')


def _same_group_identity(rows, label):
    for name in ('event_realization_hash', 'partition_hash',
                 'eval_subset_hash', 'malicious_client_hash'):
        values = {row[name] for row in rows}
        if len(values) != 1:
            raise RuntimeError(f'[FAIRNESS FAIL] {label}: {name} differs')
    names = (
        ('event realization', 'event_realization_hash'),
        ('client partition', 'partition_hash'),
        ('eval subset', 'eval_subset_hash'),
        ('malicious clients', 'malicious_client_hash'))
    print(f'{label}\n' + '\n'.join(
        f'  {title:<19}: PASS' for title, _ in names) +
        '\n  OVERALL            : PASS', flush=True)


def _load_completed(args, attack, ratio, method, seed, source_hash):
    directory = _directory(args, attack, ratio, method, seed)
    manifest_path, metrics_path = (directory / 'experiment_config.json',
                                   directory / 'metrics.json')
    if not manifest_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(f'PARTIAL run: {directory}')
    manifest, result = clean._read(manifest_path), clean._read(metrics_path)
    requested = clean._scientific_config(
        _config(args, attack, ratio, method, seed))
    if (manifest.get('schema') != SCHEMA or
            manifest.get('scientific_config') != requested or
            manifest.get('source_sha256') != source_hash or
            manifest.get('dataset_sha256') !=
            clean._dataset_sha256(args.data_dir) or
            manifest.get('method') != method or
            manifest.get('seed') != seed or
            manifest.get('attack') != attack or
            manifest.get('mal_frac') != ratio or
            any(not isinstance(manifest.get(name), str) or
                len(manifest[name]) != 64 for name in (
                    'event_realization_hash', 'partition_hash',
                    'eval_subset_hash', 'malicious_client_hash'))):
        raise RuntimeError(f'{manifest_path}: configuration/fingerprints mismatch')
    actual_ids = sorted(map(int, manifest.get('malicious_client_ids', [])))
    if (actual_ids != manifest.get('malicious_client_ids') or
            len(actual_ids) != int(round(ratio * manifest['n_clients'])) or
            clean._realized_hash(np.asarray(actual_ids, dtype=np.int64)) !=
            manifest['malicious_client_hash']):
        raise RuntimeError(f'{manifest_path}: malicious IDs/hash inconsistent')
    if not (directory / 'metrics.csv').is_file() or not (
            directory / 'round_metrics.csv').is_file():
        raise RuntimeError(f'PARTIAL run: {directory} lacks CSV files')
    _validate_result(result, manifest)
    return manifest, result


def _run(args, attack, ratio, method, seed, source_hash):
    directory = _directory(args, attack, ratio, method, seed)
    manifest_path, metrics_path = (directory / 'experiment_config.json',
                                   directory / 'metrics.json')
    if args.resume and manifest_path.is_file() and metrics_path.is_file():
        try:
            manifest, result = _load_completed(
                args, attack, ratio, method, seed, source_hash)
            clean_manifest, _ = _clean_reference(args, method, seed)
            if manifest['clean_manifest_sha256'] != clean._hash_parts(clean_manifest):
                raise RuntimeError('Clean reference changed')
        except (ValueError, RuntimeError, FileNotFoundError, json.JSONDecodeError) as error:
            # A completed run with a different config is not a PARTIAL run.
            # Never replace it without explicit --force.
            if _appears_complete(metrics_path):
                raise RuntimeError(
                    f'{directory}: completed result differs; use --force '
                    'to replace it') from error
            print(f'[PARTIAL] {directory}: {error}; rerunning', flush=True)
        else:
            print(f'[SKIP] {attack} {ratio:.2f} {method} seed={seed}', flush=True)
            return manifest, result
    elif not args.force and metrics_path.is_file() and _appears_complete(metrics_path):
        raise RuntimeError(
            f'{metrics_path}: completed result exists; use --resume or --force')
    elif not args.force and (manifest_path.is_file() or metrics_path.is_file()):
        print(f'[PARTIAL] {directory}: stale incomplete output; rerunning',
              flush=True)

    cfg = _config(args, attack, ratio, method, seed)
    clean_manifest, _ = _clean_reference(args, method, seed)
    if method == 'sichainfl':
        cfg.rho0_fixed = float(clean_manifest['rho0'])
    experiment = (CalibratedRareEventFL(cfg) if method == 'sichainfl'
                  else RareEventFL(cfg))
    fingerprints = clean._fingerprints(experiment.d)
    world = clean._world(experiment.d)
    _clean_reference(args, method, seed, fingerprints)
    malicious_ids, malicious_hash = _malicious(experiment)
    expected_count = int(round(ratio * cfg.n_clients))
    if len(malicious_ids) != expected_count:
        raise RuntimeError(
            f'{attack} {ratio:.2f}: expected {expected_count} malicious '
            f'clients, realized {len(malicious_ids)}')
    manifest = _manifest(
        cfg, world, fingerprints, malicious_ids, malicious_hash,
        clean_manifest, source_hash)
    for other_method in clean.METHODS_REQUESTED:
        if other_method == method:
            continue
        other_path = _directory(
            args, attack, ratio, other_method, seed) / 'experiment_config.json'
        if other_path.is_file() and _appears_complete(
                other_path.parent / 'metrics.json'):
            other = clean._read(other_path)
            for name in (*fingerprints, 'malicious_client_hash'):
                if other.get(name) != manifest[name]:
                    raise RuntimeError(
                        f'[FAIRNESS FAIL] {other_path}: {name} differs')

    # Archive only the exact files for this run. A completed run needs --force.
    for path in (metrics_path, manifest_path):
        clean._archive(path)
    clean._json(manifest_path, manifest)
    print('EXPERIMENT_CONFIG=' + clean._canonical(manifest), flush=True)
    print(f'[RUN] {attack} {ratio:.2f} {method} seed={seed} '
          f'malicious_client_ids={malicious_ids}', flush=True)

    def progress(row):
        values = ' '.join(
            f'{name}={row.get(name)}' for name in PRIMARY)
        print(f'{attack} {ratio:.2f} {method} seed={seed} '
              f'round={row["round"]} {values}', flush=True)

    result = experiment.run(log=progress)
    final = {name: result['final'].get(name) for name in clean.METRICS}
    rounds = [dict(round=row['round'],
                   **{name: row.get(name) for name in clean.METRICS})
              for row in result['history']]
    diagnostics = {}
    if method == 'sichainfl':
        diagnostics = dict(
            rho0=result['rho0_final'], averages=result['averages'],
            event_shapley=experiment.contribution_relationship())
    payload = dict(
        schema=SCHEMA, completed=True, method=method,
        seed=seed, attack=attack, mal_frac=ratio,
        manifest_sha256=clean._hash_parts(manifest),
        metrics=final, round_metrics=rounds,
        malicious_client_ids=malicious_ids,
        method_diagnostics=diagnostics,
        evaluation_rule=dict(
            event_score='sigmoid(STGCN event-head logit)',
            auprc='continuous event score',
            mcc_threshold_source=result['final']['mcc_threshold_source'],
            mcc_threshold=result['final']['mcc_threshold']))
    _validate_result(payload, manifest)
    clean._csv(directory / 'metrics.csv', [dict(
        attack=attack, mal_frac=ratio, method=method, seed=seed,
        **final)], ('attack', 'mal_frac', 'method', 'seed', *clean.METRICS))
    clean._csv(directory / 'round_metrics.csv', rounds,
               ('round', *clean.METRICS))
    if clean._read(manifest_path) != manifest:
        raise RuntimeError(f'{manifest_path} changed during training')
    clean._json(metrics_path, payload)  # Completion marker is written last.
    print(f'[COMPLETE] {directory}', flush=True)
    return manifest, payload


def _appears_complete(path):
    if not path.is_file():
        return False
    try:
        return clean._read(path).get('completed') is True
    except (ValueError, json.JSONDecodeError):
        return False


def _mean_std(values):
    values = [float(value) for value in values]
    return (statistics.mean(values),
            statistics.stdev(values) if len(values) > 1 else 0.)


def _slope(xs, ys):
    xmean, ymean = statistics.mean(xs), statistics.mean(ys)
    denominator = sum((x - xmean) ** 2 for x in xs)
    return sum((x - xmean) * (y - ymean) for x, y in zip(xs, ys)) / denominator


def _summary(args, source_hash):
    clean_results = {}
    attacked = {}
    for method in args.methods:
        for seed in args.seeds:
            _, result = _clean_reference(args, method, seed)
            clean_results[method, seed] = result['metrics']
    for attack in args.attacks:
        for ratio in args.mal_fracs:
            for seed in args.seeds:
                manifests = []
                for method in args.methods:
                    manifest, result = _load_completed(
                        args, attack, ratio, method, seed, source_hash)
                    clean_manifest, _ = _clean_reference(
                        args, method, seed, {
                            name: manifest[name] for name in (
                                'event_realization_hash', 'partition_hash',
                                'eval_subset_hash')})
                    if manifest['clean_manifest_sha256'] != clean._hash_parts(
                            clean_manifest):
                        raise RuntimeError('Clean reference changed')
                    manifests.append(manifest)
                    attacked[attack, ratio, method, seed] = result['metrics']
                _same_group_identity(
                    manifests,
                    f'seed={seed} attack={attack.upper()} mal_frac={ratio:.2f}')

    summary = []
    for attack in args.attacks:
        for ratio in args.mal_fracs:
            for method in args.methods:
                for metric in clean.METRICS:
                    values = [attacked[attack, ratio, method, seed][metric]
                              for seed in args.seeds]
                    mean, std = _mean_std(values)
                    summary.append(dict(
                        attack=attack, mal_frac=ratio,
                        method=method, metric=metric,
                        mean=mean, std=std, n=len(values),
                        per_seed=dict(zip(args.seeds, values))))
    summary_fields = ('attack', 'mal_frac', 'method', 'metric',
                      'mean', 'std', 'n')
    clean._csv(args.out / 'attack_summary.csv', [
        {name: item[name] for name in summary_fields} for item in summary],
        summary_fields)
    clean._json(args.out / 'attack_summary.json', dict(
        schema=SCHEMA, seeds=args.seeds, rows=summary))
    lookup = {(row['attack'], row['mal_frac'], row['method'], row['metric']): row
              for row in summary}

    wide_metrics = (*PRIMARY, 'rmse', 'normal_mae')
    wide_fields = ('attack', 'mal_frac', 'method',
                   *(name for metric in wide_metrics
                     for name in (f'{metric}_mean', f'{metric}_std')))
    wide_rows = []
    for attack in args.attacks:
        for ratio in args.mal_fracs:
            for method in args.methods:
                row = dict(attack=attack, mal_frac=ratio, method=method)
                for metric in wide_metrics:
                    value = lookup[attack, ratio, method, metric]
                    row[f'{metric}_mean'] = value['mean']
                    row[f'{metric}_std'] = value['std']
                wide_rows.append(row)
    clean._csv(args.out / 'attack_main_table.csv', wide_rows, wide_fields)

    degradation = []
    for attack in args.attacks:
        for ratio in args.mal_fracs:
            for method in args.methods:
                row = dict(attack=attack, mal_frac=ratio,
                           method=method, n=len(args.seeds))
                per_seed = {}
                for metric, short in (
                        ('mae', 'mae'),
                        ('event_mae_continuation', 'event_mae'),
                        ('auprc_continuation', 'auprc'),
                        ('mcc_continuation', 'mcc')):
                    reference = [clean_results[method, seed][metric]
                                 for seed in args.seeds]
                    target = [attacked[attack, ratio, method, seed][metric]
                              for seed in args.seeds]
                    signs = 1 if metric in clean.LOWER else -1
                    differences = [signs * (new - old)
                                   for old, new in zip(reference, target)]
                    relatives = [delta / max(abs(old), EPS)
                                 for delta, old in zip(differences, reference)]
                    row[f'{short}_clean_mean'] = statistics.mean(reference)
                    row[f'{short}_attack_mean'] = statistics.mean(target)
                    row[f'{short}_absolute_degradation'] = statistics.mean(differences)
                    row[f'{short}_relative_degradation'] = statistics.mean(relatives)
                    per_seed[short] = dict(
                        clean=dict(zip(args.seeds, reference)),
                        attack=dict(zip(args.seeds, target)),
                        absolute=dict(zip(args.seeds, differences)),
                        relative=dict(zip(args.seeds, relatives)))
                degradation.append(dict(row, per_seed=per_seed))
    degradation_fields = ('attack', 'mal_frac', 'method', 'n',
                          *(name for short in ('mae', 'event_mae',
                                               'auprc', 'mcc')
                            for name in (
                                f'{short}_clean_mean',
                                f'{short}_attack_mean',
                                f'{short}_absolute_degradation',
                                f'{short}_relative_degradation')))
    clean._csv(args.out / 'degradation_vs_clean.csv', [
        {name: row[name] for name in degradation_fields}
        for row in degradation], degradation_fields)
    clean._json(args.out / 'degradation_vs_clean.json', dict(
        schema=SCHEMA, seeds=args.seeds, rows=degradation))

    curve_fields = ('attack', 'method', 'mal_frac',
                    *(name for metric in PRIMARY
                      for name in (f'{metric}_mean', f'{metric}_std')))
    curves = []
    for attack in args.attacks:
        for method in args.methods:
            for ratio in (0.0, *sorted(args.mal_fracs)):
                row = dict(attack=attack, method=method, mal_frac=ratio)
                for metric in PRIMARY:
                    if ratio == 0:
                        values = [clean_results[method, seed][metric]
                                  for seed in args.seeds]
                        mean, std = _mean_std(values)
                    else:
                        item = lookup[attack, ratio, method, metric]
                        mean, std = item['mean'], item['std']
                    row[f'{metric}_mean'] = mean
                    row[f'{metric}_std'] = std
                curves.append(row)
    clean._csv(args.out / 'robustness_curves.csv', curves, curve_fields)

    slopes = []
    if set(RATIOS).issubset(args.mal_fracs):
        for attack in args.attacks:
            for method in args.methods:
                points = [row for row in curves if row['attack'] == attack
                          and row['method'] == method]
                points.sort(key=lambda row: row['mal_frac'])
                xs = [row['mal_frac'] for row in points]
                clean_mae = points[0]['mae_mean']
                clean_event = points[0]['event_mae_continuation_mean']
                slopes.append(dict(
                    attack=attack, method=method, n=len(args.seeds),
                    mae_slope=_slope(xs, [row['mae_mean'] for row in points]),
                    event_mae_continuation_slope=_slope(
                        xs, [row['event_mae_continuation_mean']
                             for row in points]),
                    mae_degradation_90_vs_clean=(
                        points[-1]['mae_mean'] - clean_mae),
                    event_mae_degradation_90_vs_clean=(
                        points[-1]['event_mae_continuation_mean'] -
                        clean_event)))
    slope_fields = ('attack', 'method', 'n', 'mae_slope',
                    'event_mae_continuation_slope',
                    'mae_degradation_90_vs_clean',
                    'event_mae_degradation_90_vs_clean')
    clean._csv(args.out / 'robustness_slope_summary.csv', slopes, slope_fields)
    clean._json(args.out / 'robustness_slope_summary.json', dict(
        schema=SCHEMA, seeds=args.seeds,
        note='Empirical least-squares diagnostic, not a theorem',
        rows=slopes))

    pairwise, paired_degradation = [], []
    if 'sichainfl' in args.methods:
        for attack in args.attacks:
            for ratio in args.mal_fracs:
                for baseline in args.methods:
                    if baseline == 'sichainfl':
                        continue
                    for metric in clean.METRICS:
                        si = [attacked[attack, ratio, 'sichainfl', seed][metric]
                              for seed in args.seeds]
                        base = [attacked[attack, ratio, baseline, seed][metric]
                                for seed in args.seeds]
                        differences = [a - b for a, b in zip(si, base)]
                        wins = sum((a < b if metric in clean.LOWER else a > b)
                                   for a, b in zip(si, base))
                        losses = sum((a > b if metric in clean.LOWER else a < b)
                                     for a, b in zip(si, base))
                        pairwise.append(dict(
                            attack=attack, mal_frac=ratio, baseline=baseline,
                            metric=metric, n=len(args.seeds),
                            baseline_mean=statistics.mean(base),
                            sichainfl_mean=statistics.mean(si),
                            per_seed_baseline=dict(zip(args.seeds, base)),
                            per_seed_sichainfl=dict(zip(args.seeds, si)),
                            per_seed_paired_differences=dict(
                                zip(args.seeds, differences)),
                            mean_paired_delta=statistics.mean(differences),
                            wins=wins, losses=losses,
                            ties=len(si) - wins - losses))
                    for metric in ('mae', 'event_mae_continuation'):
                        si_delta = [
                            attacked[attack, ratio, 'sichainfl', seed][metric] -
                            clean_results['sichainfl', seed][metric]
                            for seed in args.seeds]
                        base_delta = [
                            attacked[attack, ratio, baseline, seed][metric] -
                            clean_results[baseline, seed][metric]
                            for seed in args.seeds]
                        wins = sum(a < b for a, b in zip(si_delta, base_delta))
                        losses = sum(a > b for a, b in zip(si_delta, base_delta))
                        paired_degradation.append(dict(
                            attack=attack, mal_frac=ratio,
                            baseline=baseline, metric=metric,
                            n=len(args.seeds),
                            sichainfl_mean_degradation=statistics.mean(si_delta),
                            baseline_mean_degradation=statistics.mean(base_delta),
                            per_seed_sichainfl_degradation=dict(
                                zip(args.seeds, si_delta)),
                            per_seed_baseline_degradation=dict(
                                zip(args.seeds, base_delta)),
                            wins=wins, losses=losses,
                            ties=len(args.seeds) - wins - losses))

    pair_fields = ('attack', 'mal_frac', 'baseline', 'metric', 'n',
                   'baseline_mean', 'sichainfl_mean', 'mean_paired_delta',
                   'wins', 'losses', 'ties',
                   *(field for seed in args.seeds for field in (
                       f'baseline_seed_{seed}', f'sichainfl_seed_{seed}',
                       f'delta_seed_{seed}')))
    pair_csv = []
    for item in pairwise:
        row = {name: item[name] for name in pair_fields
               if name in item}
        for seed in args.seeds:
            row[f'baseline_seed_{seed}'] = item['per_seed_baseline'][seed]
            row[f'sichainfl_seed_{seed}'] = item['per_seed_sichainfl'][seed]
            row[f'delta_seed_{seed}'] = item['per_seed_paired_differences'][seed]
        pair_csv.append(row)
    clean._csv(args.out / 'pairwise_vs_sichainfl_attack.csv',
               pair_csv, pair_fields)
    clean._json(args.out / 'pairwise_vs_sichainfl_attack.json', dict(
        schema=SCHEMA, seeds=args.seeds, rows=pairwise))
    degradation_pair_fields = (
        'attack', 'mal_frac', 'baseline', 'metric', 'n',
        'sichainfl_mean_degradation', 'baseline_mean_degradation',
        'wins', 'losses', 'ties',
        *(field for seed in args.seeds for field in (
            f'sichainfl_degradation_seed_{seed}',
            f'baseline_degradation_seed_{seed}')))
    degradation_pair_csv = []
    for item in paired_degradation:
        row = {name: item[name] for name in degradation_pair_fields
               if name in item}
        for seed in args.seeds:
            row[f'sichainfl_degradation_seed_{seed}'] = (
                item['per_seed_sichainfl_degradation'][seed])
            row[f'baseline_degradation_seed_{seed}'] = (
                item['per_seed_baseline_degradation'][seed])
        degradation_pair_csv.append(row)
    clean._csv(args.out / 'pairwise_degradation_vs_sichainfl.csv',
               degradation_pair_csv, degradation_pair_fields)
    print(f'Summaries saved to {args.out}', flush=True)


def main(argv=None):
    args = arguments(argv)
    source_hash = _source_hash()
    if args.summary_only:
        _summary(args, source_hash)
        return
    if str(args.device).startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError(f'CUDA unavailable: {args.device}')
        print(f'GPU: {torch.cuda.get_device_name(torch.device(args.device))} '
              f'| AMP: {args.amp}', flush=True)
    for attack in args.attacks:
        for ratio in args.mal_fracs:
            for seed in args.seeds:
                for method in args.methods:
                    _run(args, attack, ratio, method, seed, source_hash)
    if set(args.methods) == set(clean.METHODS_REQUESTED):
        _summary(args, source_hash)
    else:
        print('Selected methods completed. Use --summary-only after all '
              'paired methods finish.', flush=True)


if __name__ == '__main__':
    main()
