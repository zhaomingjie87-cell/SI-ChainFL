"""Clean PEMS03 rare-event comparison using the repository's existing FL methods.

This is orchestration only: baseline methods use RareEventFL, while
SI-ChainFL uses the existing null-calibrated end-to-end implementation.
"""
import argparse
import csv
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np
import torch

from config import METHODS
from data import load_data
from rare_event_calibration import CalibratedRareEventFL
from rare_event_data import prepare_rare_event_data
from rare_event_experiment import RareEventFL
from run_pems03_rare_events import parse_args as parse_rare_args


METHODS_REQUESTED = (
    'fedavg', 'fedprox', 'fededge', 'fedsage',
    'fltrust', 'raga', 'p2fms', 'sichainfl')
LOWER = ('mae', 'rmse', 'normal_mae', 'event_mae_all',
         'event_mae_onset', 'event_mae_continuation')
HIGHER = ('auprc_all', 'auprc_onset', 'auprc_continuation',
          'mcc_all', 'mcc_onset', 'mcc_continuation')
METRICS = LOWER + HIGHER
MAIN_METRICS = ('mae', 'event_mae_continuation',
                'auprc_continuation', 'mcc_continuation')
SOURCE_FILES = (
    'run_rare_event_baseline_comparison.py', 'config.py', 'data.py',
    'models.py', 'fl.py', 'chain.py', 'shapley.py',
    'rare_event_data.py', 'rare_event_experiment.py',
    'rare_event_calibration.py', 'predictable_rare_utility.py')
SCHEMA = 'pems03_rare_baseline_comparison_v1'
EPS = 1e-12
_WARNED_MISSING_WORLD = set()


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        description='Clean predictable rare-event comparison on PEMS03')
    parser.add_argument('--methods', nargs='+', choices=METHODS_REQUESTED,
                        default=list(METHODS_REQUESTED))
    parser.add_argument('--seeds', nargs='+', type=int,
                        default=[0, 1, 2, 3, 4])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--amp', dest='amp', action='store_true')
    parser.add_argument('--no_amp', dest='amp', action='store_false')
    parser.set_defaults(amp=True)
    parser.add_argument('--data_dir', default='data')
    parser.add_argument('--artifact_dir', default='rare_event_artifacts')
    parser.add_argument('--out', type=Path,
                        default=Path('results/pems03_rare_baseline_comparison'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--summary-only', action='store_true')
    parser.add_argument('--verify-fairness-only', action='store_true',
                        help='Rebuild data only; do not initialize a model or train')
    args = parser.parse_args(argv)
    if len(args.methods) != len(set(args.methods)):
        parser.error('--methods must not contain duplicates')
    if len(args.seeds) != len(set(args.seeds)):
        parser.error('--seeds must not contain duplicates')
    if args.resume and args.force:
        parser.error('--resume and --force are mutually exclusive')
    if args.summary_only and args.force:
        parser.error('--summary-only cannot be combined with --force')
    if args.verify_fairness_only and (args.summary_only or args.force):
        parser.error('--verify-fairness-only cannot be combined with --summary-only or --force')
    missing = set(METHODS_REQUESTED) - set(METHODS)
    if missing:
        parser.error(f'Requested methods unavailable in config.METHODS: {sorted(missing)}')
    return args


def _config(args, method, seed, *, calibration=False):
    run_dir = args.out / method / f'seed_{seed}'
    tokens = [
        '--dataset', 'pems03', '--method', method,
        '--device', args.device, '--amp' if args.amp else '--no_amp',
        '--data_dir', args.data_dir, '--artifact_dir', args.artifact_dir,
        '--no_save_event_artifacts', '--out', str(run_dir),
        '--attack', 'none', '--mal_frac', '0', '--byz_frac', '0',
        '--dp', 'none', '--rounds', '3' if calibration else '10',
        '--local_epochs', '1', '--n_clients', '20', '--frac', '0.5',
        '--batch', '256', '--val_size', '1000', '--seed', str(seed),
        '--eval_every', '1',
        '--event_source', 'synthetic', '--event_predictable', 'true',
        '--event_ratio', '0.03', '--event_severity', '3.0',
        '--event_duration', '6', '--event_precursor_steps', '3',
        '--event_min_precursor_steps', '2', '--event_type_mode', 'mixed',
        '--continuation_ratio', '0.8',
        '--continuation_ratio_target', '0.7', '--event_partition', 'severe',
        '--event_seed', '2025', '--partition_seed', '2025',
        '--eval_seed', '2025',
    ]
    if method == 'sichainfl':
        tokens += [
            '--rare_lambda', '0.5',
            '--rare_event_mae_weight', '0.75',
            '--rare_auprc_weight', '0.20',
            '--rare_mcc_weight', '0.05',
        ]
        if calibration:
            tokens += ['--rare_utility', 'without_rare']
    cfg = parse_rare_args(tokens)
    if method == 'sichainfl':
        cfg.rho0_mode = 'estimate' if calibration else 'fixed'
        cfg.rho0_fixed = 0.0
        cfg.rho0_estimator = 'mean'
        cfg.rho0_quantile = 0.9
        cfg.rho0_max = 0.95
    return cfg


def _source_sha256():
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for filename in SOURCE_FILES:
        digest.update(filename.encode('utf-8'))
        digest.update((root / filename).read_bytes())
    return digest.hexdigest()


@lru_cache(maxsize=4)
def _dataset_sha256(data_dir):
    root = Path(data_dir)
    digest = hashlib.sha256()
    for name in ('PEMS03.npz', 'PEMS03.csv', 'PEMS03.txt'):
        path = root / name
        digest.update(name.encode('utf-8'))
        if not path.is_file():
            if name == 'PEMS03.npz':
                raise FileNotFoundError(path)
            digest.update(b'absent')
            continue
        digest.update(b'present')
        with path.open('rb') as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
    return digest.hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False)


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False,
                  allow_nan=False)
    temporary.replace(path)


def _read(path):
    with Path(path).open('r', encoding='utf-8') as handle:
        return json.load(handle)


def _csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields),
                                extrasaction='raise')
        writer.writeheader()
        writer.writerows(rows)
    with path.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(fields) or len(list(reader)) != len(rows):
            raise RuntimeError(f'Malformed CSV: {path}')


def _hash_parts(*parts):
    digest = hashlib.sha256()
    def add(part):
        if isinstance(part, torch.Tensor):
            part = part.detach().cpu().numpy()
        if isinstance(part, np.ndarray):
            contiguous = np.ascontiguousarray(part)
            digest.update(b'array:')
            digest.update(str(contiguous.shape).encode('ascii'))
            digest.update(contiguous.dtype.str.encode('ascii'))
            digest.update(contiguous.tobytes())
        elif isinstance(part, (list, tuple)):
            digest.update(f'list:{len(part)}:'.encode('ascii'))
            for member in part:
                add(member)
        else:
            digest.update(b'json:')
            digest.update(_canonical(part).encode('utf-8'))
    for part in parts:
        add(part)
    return digest.hexdigest()


def _realized_hash(value):
    """Canonical, type-delimited SHA256 for realized data, never repr(value)."""
    digest = hashlib.sha256()

    def add_bytes(tag, content):
        digest.update(tag)
        digest.update(len(content).to_bytes(8, 'big'))
        digest.update(content)

    def add(item):
        if isinstance(item, torch.Tensor):
            item = item.detach().cpu().numpy()
        if isinstance(item, np.ndarray):
            array = np.ascontiguousarray(item)
            header = _canonical(dict(dtype=array.dtype.str,
                                     shape=list(array.shape))).encode('utf-8')
            add_bytes(b'A', header)
            add_bytes(b'B', array.tobytes(order='C'))
        elif isinstance(item, np.generic):
            add(item.item())
        elif isinstance(item, dict):
            keys = sorted(item)
            add_bytes(b'D', str(len(keys)).encode('ascii'))
            for key in keys:
                add(str(key))
                add(item[key])
        elif isinstance(item, (list, tuple)):
            add_bytes(b'L', str(len(item)).encode('ascii'))
            for member in item:
                add(member)
        else:
            add_bytes(b'J', _canonical(item).encode('utf-8'))

    add(value)
    return digest.hexdigest()


def _fingerprints(data):
    """Hash the generated world, not its three seed values."""
    splits = ('train', 'val', 'test')
    event = dict(
        masks=data.rare_event_labels,
        events=data.event_metadata,
        sample_event_assignment_id=np.fromiter(
            (int(row['event_id']) if row['event_id'] != '' else -1
             for row in data.event_sample_metadata),
            dtype=np.int64, count=len(data.event_sample_metadata)),
        forecasting_labels={split: data.rare_event_sample_labels[split]
                            for split in splits},
        event_types={split: data.event_type_masks[split]
                     for split in splits},
        realized_normalized_flow=data.flow)
    partition = [dict(
        client_id=client_id,
        sensors=np.sort(np.asarray(data.client_sensors[client_id],
                                   dtype=np.int64)),
        samples=np.sort(np.asarray(data.clients[client_id],
                                   dtype=np.int64)))
        for client_id in range(len(data.clients))]
    evaluation = dict(
        validation_center_sensor=data.S['val'][0],
        validation_target_time=data.S['val'][1],
        validation_sample_id=np.arange(data.n['val'], dtype=np.int64),
        validation_member=data.val_member,
        validation_positive_member=data.val_pos,
        test_center_sensor=data.S['test'][0],
        test_target_time=data.S['test'][1])
    return dict(
        event_realization_hash=_realized_hash(event),
        partition_hash=_realized_hash(dict(
            clients=partition,
            event_rich_client_ids=np.sort(np.asarray(
                data.event_rich_clients, dtype=np.int64)))),
        eval_subset_hash=_realized_hash(evaluation))


def _world(data):
    splits = ('train', 'val', 'test')
    diagnostics = {item['split']: dict(item)
                   for item in data.event_predictability_diagnostics}
    test = diagnostics['test']
    world = dict(
        temporal_split_sha256=_hash_parts(
            *(data.temporal_split[split] for split in splits)),
        event_realization_sha256=_hash_parts(
            data.rare_event_labels, data.event_metadata, data.flow),
        client_partition_sha256=_hash_parts(
            data.client_sensors, data.clients),
        evaluation_subset_sha256=_hash_parts(
            data.S['val'][0], data.S['val'][1], data.val_pos),
        forecasting_labels_sha256=_hash_parts(
            *(data.rare_event_sample_labels[split] for split in splits),
            *(data.event_type_masks[split][kind] for split in splits
              for kind in ('normal', 'onset', 'continuation'))),
        event_rich_clients_sha256=_hash_parts(data.event_rich_clients),
        test_num_samples=int(test['n_samples']),
        test_num_event_samples=int(test['n_event']),
        test_event_prevalence=float(test['event_prevalence']),
        test_onset_prevalence=float(test['n_onset'] / test['n_samples']),
        test_continuation_prevalence=float(
            test['n_continuation'] / test['n_samples']),
        event_diagnostics=diagnostics)
    world['world_sha256'] = _hash_parts(world)
    return world


def _scientific_config(cfg):
    # Device index and output locations are execution details; all remaining
    # parser values, including method-specific hyperparameters, are checked.
    excluded = {'device', 'out', 'artifact_dir', 'rho0_fixed'}
    return {name: value for name, value in vars(cfg).items()
            if name not in excluded}


def _manifest(cfg, world, source_hash, fingerprints):
    item = dict(
        schema=SCHEMA, method=cfg.method, seed=cfg.seed,
        dataset=cfg.dataset, rounds=cfg.rounds,
        local_epochs=cfg.local_epochs, n_clients=cfg.n_clients,
        frac=cfg.frac, batch=cfg.batch, val_size=cfg.val_size,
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
        attack=cfg.attack, mal_frac=cfg.mal_frac,
        byz_frac=cfg.byz_frac, dp=cfg.dp,
        calibration_rounds=3,
        scientific_config=_scientific_config(cfg),
        source_sha256=source_hash,
        dataset_sha256=_dataset_sha256(cfg.data_dir),
        world_identity=world,
        **fingerprints,
        execution=dict(device=cfg.device, amp=cfg.amp,
                       data_dir=cfg.data_dir,
                       artifact_dir=cfg.artifact_dir,
                       output_dir=cfg.out))
    if cfg.method == 'sichainfl':
        item.update(
            rare_lambda=cfg.rare_lambda,
            rare_event_mae_weight=cfg.rare_event_mae_weight,
            rare_auprc_weight=cfg.rare_auprc_weight,
            rare_mcc_weight=cfg.rare_mcc_weight,
            rho0=float(cfg.rho0_fixed),
            frozen_defense=False)
    return item


def _check_world(root, expected):
    # Compare only the known experiment paths. This also catches a stale or
    # incompatible result left by another process before any new training.
    for method in METHODS_REQUESTED:
        for path in (root / method).glob('seed_*/experiment_config.json'):
            saved = _read(path)
            actual = saved.get('world_identity')
            if actual is None:
                # Legacy runs cannot be certified from their manifest alone.
                # Verification-only mode reports this explicitly.
                if path not in _WARNED_MISSING_WORLD:
                    print(f'[UNVERIFIED LEGACY WORLD] {path}', flush=True)
                    _WARNED_MISSING_WORLD.add(path)
                continue
            if actual != expected:
                first = next((key for key in expected
                              if not isinstance(actual, dict) or
                              actual.get(key) != expected[key]), 'world_identity')
                raise RuntimeError(
                    f'[FAIRNESS FAIL] {path}: {first} differs. '
                    'Do not aggregate these runs; choose a new --out.')


def _check_fingerprints(root, expected):
    for method in METHODS_REQUESTED:
        for path in (root / method).glob('seed_*/experiment_config.json'):
            saved = _read(path)
            for name, value in expected.items():
                if name in saved and saved[name] != value:
                    raise RuntimeError(
                        f'[FAIRNESS FAIL] {path}: {name} differs')


def _archive(path):
    path = Path(path)
    if path.is_file():
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        path.replace(path.with_name(f'{path.stem}.previous-{stamp}{path.suffix}'))


def _validate_metrics(payload, method, seed, manifest, rounds):
    if (payload.get('complete') is not True or
            payload.get('method') != method or
            payload.get('seed') != seed or
            payload.get('schema') != SCHEMA or
            payload.get('manifest_sha256') != _hash_parts(manifest)):
        raise RuntimeError(f'Incomplete or mismatched metrics: {method} seed={seed}')
    final = payload.get('metrics', {})
    for name in METRICS:
        value = final.get(name)
        if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise RuntimeError(f'{method} seed={seed}: non-finite {name}={value}')
    history = payload.get('round_metrics', [])
    if (len(history) != rounds or
            [row.get('round') for row in history] != list(range(1, rounds + 1))):
        raise RuntimeError(f'{method} seed={seed}: invalid round history')
    for row in history:
        for name in METRICS:
            value = row.get(name)
            if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise RuntimeError(
                    f'{method} seed={seed} round={row["round"]}: invalid {name}')


def _calibration(args, seed, source_hash):
    path = args.out / 'sichainfl' / f'seed_{seed}' / 'rho0_calibration.json'
    cfg = _config(args, 'sichainfl', seed, calibration=True)
    expected = dict(schema=SCHEMA, config=_scientific_config(cfg),
                    source_sha256=source_hash,
                    dataset_sha256=_dataset_sha256(cfg.data_dir))
    if path.is_file() and not args.force:
        saved = _read(path)
        if saved.get('identity') != expected:
            raise RuntimeError(f'{path} calibration manifest differs; use --force or new --out')
        rho0 = saved.get('rho0')
        if not isinstance(rho0, (int, float)) or not math.isfinite(rho0) or not 0 <= rho0 < 1:
            raise RuntimeError(f'{path} contains invalid rho0')
        return float(rho0)
    if args.force:
        _archive(path)
    print(f'[CALIBRATION] seed={seed} rounds=3', flush=True)
    experiment = CalibratedRareEventFL(cfg)
    _check_world(args.out, _world(experiment.d))
    result = experiment.run(log=lambda row: print(
        f'CALIBRATION seed={seed} round={row["round"]} '
        f'rho_raw={row["rho_raw"]:.6g}', flush=True))
    rho0 = float(result['rho0_final'])
    if not math.isfinite(rho0) or not 0 <= rho0 < 1:
        raise RuntimeError(f'Invalid rho0 for seed={seed}: {rho0}')
    _json(path, dict(identity=expected, rho0=rho0,
                     observations=result['rho0_observations'],
                     averages=result['averages']))
    return rho0


def _validated_rho0(args, seed, source_hash):
    path = args.out / 'sichainfl' / f'seed_{seed}' / 'rho0_calibration.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing SI-ChainFL calibration: {path}')
    cfg = _config(args, 'sichainfl', seed, calibration=True)
    expected = dict(schema=SCHEMA, config=_scientific_config(cfg),
                    source_sha256=source_hash,
                    dataset_sha256=_dataset_sha256(cfg.data_dir))
    saved = _read(path)
    rho0 = saved.get('rho0')
    if (saved.get('identity') != expected or
            not isinstance(rho0, (int, float)) or
            not math.isfinite(rho0) or not 0 <= rho0 < 1):
        raise RuntimeError(f'Invalid or mismatched calibration: {path}')
    return float(rho0)


def _verified_legacy_source(args, method, seed, manifest):
    """Allow a pre-patch result only after data-only verification bound it."""
    path = args.out / f'fairness_reference_seed{seed}.json'
    if not path.is_file():
        return False
    reference = _read(path)
    historical = reference.get('historical_results', {}).get(method, {})
    return bool(
        reference.get('seed') == seed and
        reference.get('existing_results_verified') is True and
        historical.get('status') == 'PASS' and
        historical.get('manifest_sha256') == _hash_parts(manifest) and
        all(historical.get('fingerprints', {}).get(name) == reference.get(name)
            for name in ('event_realization_hash', 'partition_hash',
                         'eval_subset_hash')))


def _run(args, method, seed, source_hash):
    run_dir = args.out / method / f'seed_{seed}'
    manifest_path = run_dir / 'experiment_config.json'
    metrics_path = run_dir / 'metrics.json'
    cfg = _config(args, method, seed)
    requested = _scientific_config(cfg)
    if manifest_path.is_file() and not args.force:
        saved_manifest = _read(manifest_path)
        if (saved_manifest.get('schema') != SCHEMA or
                saved_manifest.get('method') != method or
                saved_manifest.get('seed') != seed or
                saved_manifest.get('dataset') != 'pems03' or
                saved_manifest.get('scientific_config') != requested or
                (saved_manifest.get('source_sha256') != source_hash and
                 not _verified_legacy_source(args, method, seed, saved_manifest)) or
                saved_manifest.get('dataset_sha256') != _dataset_sha256(cfg.data_dir)):
            raise RuntimeError(
                f'{manifest_path} does not match requested configuration; '
                'use a new --out or --force')
        if args.resume and metrics_path.is_file():
            try:
                payload = _read(metrics_path)
                _validate_metrics(payload, method, seed, saved_manifest, cfg.rounds)
                if not (run_dir / 'metrics.csv').is_file() or not (run_dir / 'round_metrics.csv').is_file():
                    raise RuntimeError('missing required CSV artifacts')
                if method == 'sichainfl' and saved_manifest.get('rho0') != _validated_rho0(
                        args, seed, saved_manifest['source_sha256']):
                    raise RuntimeError('rho0 calibration differs')
            except (ValueError, RuntimeError, FileNotFoundError) as error:
                print(f'[INCOMPLETE] {method} seed={seed}: {error}; rerunning',
                      flush=True)
                _archive(metrics_path)
            else:
                _check_world(args.out, saved_manifest['world_identity'])
                print(f'[SKIP] {method} seed={seed}', flush=True)
                return payload
    elif metrics_path.is_file() and not args.force:
        raise RuntimeError(f'{metrics_path} exists without a valid manifest')
    if metrics_path.is_file() and not args.force:
        raise RuntimeError(f'{metrics_path} already exists; pass --resume or --force')

    if method == 'sichainfl':
        cfg.rho0_fixed = _calibration(args, seed, source_hash)
    experiment = (CalibratedRareEventFL(cfg) if method == 'sichainfl'
                  else RareEventFL(cfg))
    world = _world(experiment.d)
    fingerprints = _fingerprints(experiment.d)
    _check_world(args.out, world)
    _check_fingerprints(args.out, fingerprints)
    manifest = _manifest(cfg, world, source_hash, fingerprints)
    if manifest_path.is_file() and not args.force:
        previous = _read(manifest_path)
        if previous != manifest:
            raise RuntimeError(
                f'{manifest_path} differs from constructed experiment; '
                'use a new --out or --force')
    if args.force:
        _archive(metrics_path)
        _archive(manifest_path)
    # A manifest is written after data construction but before any FL round.
    _json(manifest_path, manifest)
    print('EXPERIMENT_CONFIG=' + _canonical(manifest), flush=True)
    print(f'[RUN] {method} seed={seed}', flush=True)
    def progress(row):
        def fmt(name):
            value = row.get(name)
            return f'{value:.6g}' if value is not None else 'NA'
        print(f'{method} seed={seed} round={row["round"]} '
              f'MAE={fmt("mae")} '
              f'EventMAE-Cont={fmt("event_mae_continuation")} '
              f'AUPRC-Cont={fmt("auprc_continuation")} '
              f'MCC-Cont={fmt("mcc_continuation")}', flush=True)
    result = experiment.run(log=progress)
    final = {name: result['final'].get(name) for name in METRICS}
    round_rows = [dict(round=row['round'],
                       **{name: row.get(name) for name in METRICS})
                  for row in result['history']]
    diagnostics = {}
    if method == 'sichainfl':
        diagnostics = dict(
            rho0=result['rho0_final'], averages=result['averages'],
            event_shapley=experiment.contribution_relationship(),
            event_score=experiment.event_score_diagnostics())
    payload = dict(
        schema=SCHEMA, complete=True, method=method, seed=seed,
        manifest_sha256=_hash_parts(manifest),
        metrics=final, round_metrics=round_rows,
        evaluation_rule=dict(
            event_score='sigmoid(STGCN event-head logit)',
            auprc='continuous event score',
            mcc_threshold_source=result['final']['mcc_threshold_source'],
            mcc_threshold=result['final']['mcc_threshold']),
        method_diagnostics=diagnostics)
    _validate_metrics(payload, method, seed, manifest, cfg.rounds)
    _csv(run_dir / 'round_metrics.csv', round_rows, ('round', *METRICS))
    _csv(run_dir / 'metrics.csv', [dict(method=method, seed=seed, **final)],
         ('method', 'seed', *METRICS))
    if _read(manifest_path) != manifest:
        raise RuntimeError(f'{manifest_path} changed during training')
    _check_world(args.out, world)
    _json(metrics_path, payload)  # Complete marker written last.
    print(f'[COMPLETE] {method} seed={seed}: {run_dir}', flush=True)
    return payload


def _load_completed(args, method, seed, source_hash):
    run_dir = args.out / method / f'seed_{seed}'
    manifest_path = run_dir / 'experiment_config.json'
    metrics_path = run_dir / 'metrics.json'
    if not manifest_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(f'Incomplete run: {run_dir}')
    manifest = _read(manifest_path)
    expected = _scientific_config(_config(args, method, seed))
    if (manifest.get('schema') != SCHEMA or
            manifest.get('method') != method or
            manifest.get('seed') != seed or
            manifest.get('dataset') != 'pems03' or
            manifest.get('scientific_config') != expected or
            (manifest.get('source_sha256') != source_hash and
             not _verified_legacy_source(args, method, seed, manifest)) or
            manifest.get('dataset_sha256') != _dataset_sha256(args.data_dir)):
        raise RuntimeError(f'{manifest_path} does not match requested experiment')
    if method == 'sichainfl' and manifest.get('rho0') != _validated_rho0(
            args, seed, manifest['source_sha256']):
        raise RuntimeError(f'{manifest_path}: rho0 calibration differs')
    if not (run_dir / 'metrics.csv').is_file() or not (run_dir / 'round_metrics.csv').is_file():
        raise RuntimeError(f'{run_dir} lacks required CSV artifacts')
    payload = _read(metrics_path)
    _validate_metrics(payload, method, seed, manifest, 10)
    return manifest, payload


def _verify_fairness_only(args):
    """Rebuild only GraphData and rare-event data; never create an FL model."""
    for seed in args.seeds:
        reference = None
        reconstructed = {}
        historical = {}
        for method in args.methods:
            cfg = _config(args, method, seed)
            requested = _scientific_config(cfg)
            # Device is not part of data construction. CPU avoids a CUDA
            # requirement and does not change any training RNG state.
            cfg.device = 'cpu'
            data = prepare_rare_event_data(
                load_data(cfg, np.random.default_rng(cfg.seed)), cfg)
            fingerprints = _fingerprints(data)
            legacy_world = _world(data)
            reconstructed[method] = fingerprints
            if reference is None:
                reference = fingerprints

            run_dir = args.out / method / f'seed_{seed}'
            manifest_path = run_dir / 'experiment_config.json'
            metrics_path = run_dir / 'metrics.json'
            status = 'UNVERIFIED'
            reason = 'Original run has no bound realized-data fingerprints'
            manifest = None
            if manifest_path.is_file() and metrics_path.is_file():
                manifest = _read(manifest_path)
                result = _read(metrics_path)
                if (manifest.get('method') != method or
                        manifest.get('seed') != seed or
                        manifest.get('scientific_config') != requested or
                        manifest.get('dataset_sha256') != _dataset_sha256(args.data_dir)):
                    raise RuntimeError(
                        f'{manifest_path}: historical configuration or dataset differs')
                _validate_metrics(result, method, seed, manifest, cfg.rounds)
                old_world = manifest.get('world_identity')
                present = [name for name in fingerprints if name in manifest]
                if old_world is not None:
                    if old_world != legacy_world:
                        raise RuntimeError(
                            f'{manifest_path}: historical world_identity differs '
                            'from reconstructed data')
                    status, reason = 'PASS', 'Bound legacy world_identity matches'
                elif len(present) == len(fingerprints):
                    status, reason = 'PASS', 'Bound realized fingerprints match'
                for name in present:
                    if manifest[name] != fingerprints[name]:
                        raise RuntimeError(
                            f'{manifest_path}: saved {name} differs')
            elif manifest_path.is_file() or metrics_path.is_file():
                reason = 'Original manifest or canonical metrics is missing'
            else:
                reason = 'No completed result exists for this method/seed'
            historical[method] = dict(
                status=status, reason=reason, fingerprints=fingerprints,
                manifest_sha256=(_hash_parts(manifest)
                                 if manifest is not None else None))

        checks = {name: all(item[name] == reference[name]
                            for item in reconstructed.values())
                  for name in ('event_realization_hash', 'partition_hash',
                               'eval_subset_hash')}
        all_reconstructed = all(checks.values())
        all_historical = all(item['status'] == 'PASS'
                             for item in historical.values())
        reference_path = args.out / f'fairness_reference_seed{seed}.json'
        _json(reference_path, dict(
            seed=seed, event_seed=2025, partition_seed=2025, eval_seed=2025,
            **reference, reconstructed_consistent=all_reconstructed,
            existing_results_verified=all_historical,
            reconstructed_by_method=reconstructed,
            historical_results=historical))
        print(f'seed {seed}:')
        for label, name in (
                ('event realization', 'event_realization_hash'),
                ('client partition', 'partition_hash'),
                ('eval subset', 'eval_subset_hash')):
            print(f'  {label:<18}: {"PASS" if checks[name] else "FAIL"}')
        print('  existing results  : ' +
              ('PASS' if all_historical else 'UNVERIFIED'))
        print('  OVERALL           : ' +
              ('PASS' if all_reconstructed and all_historical
               else 'UNVERIFIED' if all_reconstructed else 'FAIL'))
        print(f'  reference file    : {reference_path}', flush=True)
        if not all_reconstructed:
            raise RuntimeError(f'seed {seed}: reconstructed worlds differ')
        if not all_historical:
            details = {method: item['reason'] for method, item in
                       historical.items() if item['status'] != 'PASS'}
            raise RuntimeError(
                f'seed {seed}: existing training results cannot be certified '
                f'without bound world fingerprints: {details}')


def _aggregate(args, source_hash):
    records = {}
    reference_world = None
    for method in args.methods:
        for seed in args.seeds:
            manifest, payload = _load_completed(args, method, seed, source_hash)
            world = manifest['world_identity']
            if reference_world is None:
                reference_world = world
            elif world != reference_world:
                raise RuntimeError(
                    f'[FAIRNESS FAIL] {method} seed={seed} has a different '
                    'event realization, client partition or evaluation subset')
            records[method, seed] = payload['metrics']
    summary = []
    for method in args.methods:
        for metric in METRICS:
            values = [records[method, seed][metric] for seed in args.seeds]
            summary.append(dict(
                method=method, metric=metric,
                mean=statistics.mean(values),
                std=statistics.stdev(values) if len(values) > 1 else 0.,
                n=len(values), per_seed=dict(zip(args.seeds, values))))
    _csv(args.out / 'baseline_summary.csv', [
        {key: item[key] for key in ('method', 'metric', 'mean', 'std', 'n')}
        for item in summary], ('method', 'metric', 'mean', 'std', 'n'))
    _json(args.out / 'baseline_summary.json', dict(
        schema=SCHEMA, methods=args.methods, seeds=args.seeds,
        world_identity=reference_world, rows=summary))

    lookup = {(item['method'], item['metric']): item for item in summary}
    wide_fields = ('method', *(field for metric in (*MAIN_METRICS, 'rmse', 'normal_mae')
                                for field in (f'{metric}_mean', f'{metric}_std')))
    wide = []
    for method in args.methods:
        row = {'method': method}
        for metric in (*MAIN_METRICS, 'rmse', 'normal_mae'):
            row[f'{metric}_mean'] = lookup[method, metric]['mean']
            row[f'{metric}_std'] = lookup[method, metric]['std']
        wide.append(row)
    _csv(args.out / 'baseline_main_table.csv', wide, wide_fields)

    pairs = []
    if 'sichainfl' in args.methods:
        for baseline in args.methods:
            if baseline == 'sichainfl':
                continue
            for metric in METRICS:
                si = [records['sichainfl', seed][metric] for seed in args.seeds]
                base = [records[baseline, seed][metric] for seed in args.seeds]
                # Signed delta is always SI minus baseline; improvement is
                # direction-aware. Near-zero denominators omit a misleading %.
                deltas = [a - b for a, b in zip(si, base)]
                improvements = [((b - a) if metric in LOWER else (a - b)) /
                                abs(b) if abs(b) > EPS else None
                                for a, b in zip(si, base)]
                wins = sum((a < b if metric in LOWER else a > b)
                           for a, b in zip(si, base))
                losses = sum((a > b if metric in LOWER else a < b)
                             for a, b in zip(si, base))
                pairs.append(dict(
                    baseline=baseline, metric=metric, n=len(si),
                    sichainfl_mean=statistics.mean(si),
                    baseline_mean=statistics.mean(base),
                    per_seed_sichainfl=dict(zip(args.seeds, si)),
                    per_seed_baseline=dict(zip(args.seeds, base)),
                    per_seed_differences=dict(zip(args.seeds, deltas)),
                    per_seed_relative_improvement=dict(zip(args.seeds, improvements)),
                    mean_paired_delta=statistics.mean(deltas),
                    mean_absolute_delta=statistics.mean(map(abs, deltas)),
                    mean_relative_difference=(statistics.mean(
                        value for value in improvements if value is not None)
                        if any(value is not None for value in improvements)
                        else None),
                    wins=wins, losses=losses, ties=len(si) - wins - losses))
        pair_fields = ('baseline', 'metric', 'n', 'sichainfl_mean',
                       'baseline_mean', 'per_seed_sichainfl',
                       'per_seed_baseline', 'per_seed_differences',
                       'per_seed_relative_improvement', 'mean_paired_delta',
                       'mean_absolute_delta', 'mean_relative_difference',
                       'wins', 'losses', 'ties')
        csv_rows = []
        for item in pairs:
            row = dict(item)
            for name in ('per_seed_sichainfl', 'per_seed_baseline',
                         'per_seed_differences',
                         'per_seed_relative_improvement'):
                row[name] = _canonical(row[name])
            csv_rows.append(row)
        _csv(args.out / 'pairwise_vs_sichainfl.csv', csv_rows, pair_fields)
        _json(args.out / 'pairwise_vs_sichainfl.json', dict(
            schema=SCHEMA, seeds=args.seeds, rows=pairs))
    else:
        print('SI-ChainFL not selected; pairwise file not generated.', flush=True)

    print('\nMethod       MAE              EventMAE-Cont    AUPRC-Cont       MCC-Cont')
    for method in args.methods:
        values = [lookup[method, metric] for metric in MAIN_METRICS]
        cells = [f'{item["mean"]:.5g} ± {item["std"]:.3g}' for item in values]
        print(f'{method:<12} ' + '    '.join(cells))
    for baseline in args.methods:
        if baseline != 'sichainfl' and pairs:
            wins = {item['metric']: item['wins'] for item in pairs
                    if item['baseline'] == baseline}
            print(f'vs {baseline}: ' + ', '.join(
                f'{metric} {wins[metric]}/{len(args.seeds)}'
                for metric in MAIN_METRICS))
    print(f'Summaries saved to {args.out}', flush=True)


def main(argv=None):
    args = arguments(argv)
    if args.verify_fairness_only:
        _verify_fairness_only(args)
        return
    source_hash = _source_sha256()
    if args.summary_only:
        _aggregate(args, source_hash)
        return
    if str(args.device).startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError(f'CUDA unavailable: {args.device}')
        print(f'GPU: {torch.cuda.get_device_name(torch.device(args.device))} '
              f'| AMP: {args.amp}', flush=True)
    for method in args.methods:
        for seed in args.seeds:
            _run(args, method, seed, source_hash)
    if set(args.methods) == set(METHODS_REQUESTED):
        _aggregate(args, source_hash)
    else:
        print('Selected methods finished. Run --summary-only with the desired '
              '--methods list after independent jobs complete.', flush=True)


if __name__ == '__main__':
    main()
