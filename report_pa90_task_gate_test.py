"""Read-only PA90 test report for the frozen task gate and eight baselines.

Only completed metrics.json artifacts from the ordinary experiment runners are
accepted. In particular, validation-only run_trust_soft_task_gate.py outputs
cannot be used as a substitute for held-out test metrics.
"""

import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import pa90_metric_provenance as provenance

ROOT = Path(__file__).resolve().parent
GATE_SCHEMA = 'pems03_trust_anchored_sichainfl_ablation_v1'
HISTORICAL_SCHEMA = 'pems03_rare_attack_baseline_comparison_v1'
METHODS = ('sichainfl', 'fltrust', 'fedavg', 'fedprox', 'fededge',
           'fedsage', 'raga', 'p2fms')
METRICS = ('mae', 'rmse', 'event_mae_all', 'event_mae_onset',
           'event_mae_continuation', 'auprc_continuation',
           'mcc_continuation')
PROTOCOL = ('dataset_sha256', 'event_seed', 'partition_seed', 'eval_seed',
            'event_source', 'event_predictable', 'event_ratio',
            'event_severity', 'event_duration', 'event_precursor_steps',
            'event_min_precursor_steps', 'event_type_mode',
            'continuation_ratio', 'continuation_ratio_target',
            'event_partition', 'rounds', 'n_clients', 'frac', 'batch',
            'local_epochs', 'attack', 'mal_frac')
WORLD = ('temporal_split_sha256', 'forecasting_labels_sha256',
         'test_num_samples', 'test_num_event_samples',
         'test_event_prevalence', 'test_onset_prevalence',
         'test_continuation_prevalence')
FINGERPRINTS = ('event_realization_hash', 'partition_hash',
                'eval_subset_hash')


def _read(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing required saved artifact: {path}')
    with path.open(encoding='utf-8') as handle:
        return json.load(handle)


def _manifest_hash(manifest):
    canonical = json.dumps(manifest, sort_keys=True, separators=(',', ':'),
                           ensure_ascii=False, allow_nan=False)
    digest = hashlib.sha256()
    digest.update(b'json:')
    digest.update(canonical.encode('utf-8'))
    return digest.hexdigest()


def _shared_evaluator():
    classes = {}
    for file in ('rare_event_experiment.py', 'rare_event_calibration.py',
                 'trust_anchored_sichainfl.py'):
        tree = ast.parse((ROOT / file).read_text(encoding='utf-8'))
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                classes[node.name] = node
    expected = (
        ('RareEventFL', None, True),
        ('CalibratedRareEventFL', 'RareEventFL', False),
        ('TrustAnchoredSIChainFL', 'CalibratedRareEventFL', False))
    for name, parent, has_evaluate in expected:
        node = classes.get(name)
        if node is None:
            return False
        if parent is not None and not any(
                isinstance(base, ast.Name) and base.id == parent
                for base in node.bases):
            return False
        if any(isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
               and item.name == 'evaluate' for item in node.body) != has_evaluate:
            return False
    return True


def _number(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{where}: expected a finite saved test metric, got {value!r}')
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f'{where}: non-finite saved test metric: {value!r}')
    return number


def _same_metrics(left, right, where):
    for name in METRICS:
        a = _number(left.get(name), f'{where} first {name}')
        b = _number(right.get(name), f'{where} second {name}')
        if a != b:
            raise ValueError(f'{where}: {name} differs ({a} != {b})')


def _last_csv_metrics(path, rounds):
    if not path.is_file():
        raise FileNotFoundError(f'Missing saved round metrics: {path}')
    with path.open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != rounds or [int(row['round']) for row in rows] != list(
            range(1, rounds + 1)):
        raise ValueError(f'{path}: incomplete or nonsequential rounds')
    return {name: _number(float(rows[-1][name]), f'{path} {name}')
            for name in METRICS}


def _load_gate(root, seed, condition='pa_0.90'):
    directory = root / 'trust_soft_task_gate' / condition / f'seed_{seed}'
    manifest = _read(directory / 'experiment_config.json')
    result = _read(directory / 'metrics.json')
    summary = _read(directory / 'diagnostic_summary.json')
    if (manifest.get('schema') != GATE_SCHEMA or
            manifest.get('variant') != 'trust_soft_task_gate' or
            manifest.get('seed') != seed or
            result.get('completed') is not True or
            result.get('variant') != 'trust_soft_task_gate' or
            result.get('seed') != seed or
            result.get('source') != 'new_run' or
            result.get('training_executed') is not True or
            summary.get('completed') is not True):
        raise ValueError(f'{directory}: not a completed five-seed ablation run')
    binding = _manifest_hash(manifest)
    if (result.get('manifest_sha256') != binding or
            summary.get('manifest_sha256') != binding):
        raise ValueError(f'{directory}: saved manifest binding mismatch')
    if (summary.get('test_evaluation_executed') is False or
            result.get('test_evaluation_executed') is False or
            result.get('eval_split') == 'val'):
        raise ValueError(f'{directory}: validation-only metrics cannot be used')
    metrics = result.get('metrics')
    if not isinstance(metrics, dict):
        raise ValueError(f'{directory}: missing final test metrics')
    _same_metrics(metrics, _last_csv_metrics(
        directory / 'round_metrics.csv', manifest['rounds']), directory)
    _same_metrics(metrics, summary.get('final_metrics', {}), directory)
    if (not (directory / 'per_round.csv').is_file() or
            not (directory / 'task_gate_client_diagnostics.csv').is_file()):
        raise ValueError(f'{directory}: incomplete frozen-variant output')
    return manifest, metrics, directory


def _load_historical(root, method, seed):
    directory = root / 'pa' / 'mal_0.90' / method / f'seed_{seed}'
    manifest = _read(directory / 'experiment_config.json')
    result = _read(directory / 'metrics.json')
    if (manifest.get('schema') != HISTORICAL_SCHEMA or
            manifest.get('method') != method or
            manifest.get('seed') != seed or
            result.get('completed') is not True or
            result.get('method') != method or
            result.get('seed') != seed):
        raise ValueError(f'{directory}: not a completed historical PA90 run')
    if result.get('manifest_sha256') != _manifest_hash(manifest):
        raise ValueError(f'{directory}: saved manifest binding mismatch')
    rule = result.get('evaluation_rule', {})
    if (rule.get('event_score') != 'sigmoid(STGCN event-head logit)' or
            rule.get('auprc') != 'continuous event score' or
            rule.get('mcc_threshold_source') !=
            'validation_mcc_max_201_grid'):
        raise ValueError(f'{directory}: historical test metric rule differs')
    _number(rule.get('mcc_threshold'), f'{directory} MCC threshold')
    metrics = result.get('metrics')
    if not isinstance(metrics, dict):
        raise ValueError(f'{directory}: missing final test metrics')
    _same_metrics(metrics, _last_csv_metrics(
        directory / 'round_metrics.csv', manifest['rounds']), directory)
    history = result.get('round_metrics', [])
    if len(history) != manifest['rounds']:
        raise ValueError(f'{directory}: incomplete JSON round metrics')
    _same_metrics(metrics, history[-1], directory)
    return manifest, metrics, directory


def _verify_world(entries):
    reference = entries[0][0]
    malicious_by_seed = {}
    for manifest, _, directory in entries:
        if manifest.get('attack') != 'pa' or manifest.get('mal_frac') != .90:
            raise ValueError(f'{directory}: not PA90')
        for name in (*PROTOCOL, *FINGERPRINTS):
            if manifest.get(name) is None or manifest[name] != reference.get(name):
                raise ValueError(f'{directory}: different or missing {name}')
        seed = manifest['seed']
        malicious_hash = manifest.get('malicious_client_hash')
        if not malicious_hash:
            raise ValueError(f'{directory}: missing malicious_client_hash')
        if seed in malicious_by_seed and malicious_by_seed[seed] != malicious_hash:
            raise ValueError(f'{directory}: different malicious clients within seed {seed}')
        malicious_by_seed[seed] = malicious_hash
        world = manifest.get('world_identity', {})
        old_world = reference.get('world_identity', {})
        for name in WORLD:
            if world.get(name) is None or world[name] != old_world.get(name):
                raise ValueError(f'{directory}: different or missing world_identity.{name}')
    print('[TEST SPLIT / EVENT REALIZATION] PASS: temporal split, test '
          'sample/event counts, forecasting labels, event realization, '
          'partition and evaluation-subset hashes match every saved run')


def _verify_metric_source(entries, args):
    """Return True only when strict metric-implementation identity holds."""
    if not _shared_evaluator():
        raise ValueError('Current gate and historical classes do not share RareEventFL.evaluate')
    runs = []
    for manifest, _, directory in entries:
        gate = manifest.get('variant') == 'trust_soft_task_gate'
        runs.append(dict(
            kind=('trust_soft_task_gate' if gate else 'sichainfl'
                  if manifest.get('method') == 'sichainfl' else 'baseline'),
            label=manifest.get('variant') if gate else manifest.get('method'),
            seed=manifest.get('seed'),
            source_sha256=manifest.get('source_sha256'),
            directory=str(directory)))
    result = provenance.audit(runs, args.candidate_source,
                              (args.gate_out, args.historical_out))
    out_dir = provenance.write(result, args.audit_out)
    print(f'[METRIC PROVENANCE] audit written to {out_dir}')
    classification = result['classification']
    if result['whole_source_hash'] == 'IDENTICAL':
        print('[METRIC IMPLEMENTATION] PASS: both runners inherit '
              'RareEventFL.evaluate; saved source hashes match current code')
    elif classification == provenance.IDENTICAL:
        print('WHOLE_SOURCE_HASH_DIFFERENT')
        print(provenance.IDENTICAL)
        print('[METRIC IMPLEMENTATION] PASS: the saved source hashes were '
              'reproduced from recovered file versions and every '
              'metric-critical function is identical; source drift is '
              'outside the TEST metric path')
    else:
        print('WHOLE_SOURCE_HASH_DIFFERENT')
        print(classification)
        print('[METRIC IMPLEMENTATION] strict metric-implementation identity '
              'not verified; saved historical metrics are not an '
              'apples-to-apples comparison')
        print(f"[RECOMMENDED] {result['recommended_comparison_path']}")
    print('[TEST METRICS] PASS: final metrics match last-round test metric CSVs; '
          'validation-only summaries were not used')
    return classification == provenance.IDENTICAL


def _print_means(rows, seeds, labels):
    print('method\t' + '\t'.join(METRICS))
    for method in labels:
        cells = []
        for name in METRICS:
            values = [rows[(method, seed)][name] for seed in seeds]
            cells.append(f'{statistics.mean(values):.9g} ± '
                         f'{statistics.stdev(values):.9g}')
        print(method + '\t' + '\t'.join(cells))


def _print_report(rows, seeds, strict):
    print('\n[PA90 TEST: TRUST_SOFT_TASK_GATE BY SEED]')
    print('seed\t' + '\t'.join(METRICS))
    for seed in seeds:
        metrics = rows[('trust_soft_task_gate', seed)]
        print(str(seed) + '\t' + '\t'.join(f'{metrics[name]:.9g}'
                                           for name in METRICS))
    if strict:
        print('\n[PA90 TEST: MEAN ± SAMPLE STD, n=5]')
        _print_means(rows, seeds, ('trust_soft_task_gate', *METHODS))
    else:
        print('\n[PA90 TEST: TRUST_SOFT_TASK_GATE MEAN ± SAMPLE STD, n=5]')
        _print_means(rows, seeds, ('trust_soft_task_gate',))
        print('\n[HISTORICAL REFERENCE (non-uniform evaluator provenance): '
              'MEAN ± SAMPLE STD, n=5]')
        print('strict metric-implementation identity not verified; '
              'not an exact apples-to-apples comparison')
        _print_means(rows, seeds, METHODS)
    print('\nNo composite score was computed.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate-out', type=Path,
                        default=Path('results/pems03_trust_soft_task_gate_pa90_5seeds'))
    parser.add_argument('--historical-out', type=Path,
                        default=Path('results/pems03_rare_attack_baseline_comparison'))
    parser.add_argument('--candidate-source', type=Path, nargs='*', default=[],
                        help='Directories or .zip archives holding possible '
                             'historical source versions; used only if they '
                             'reproduce the saved source_sha256 exactly')
    parser.add_argument('--audit-out', type=Path,
                        default=Path('results/pems03_pa90_metric_provenance'))
    args = parser.parse_args(argv)
    seeds = tuple(range(5))
    entries, rows = [], {}
    for seed in seeds:
        gate = _load_gate(args.gate_out, seed)
        entries.append(gate)
        rows[('trust_soft_task_gate', seed)] = gate[1]
        for method in METHODS:
            historical = _load_historical(args.historical_out, method, seed)
            entries.append(historical)
            rows[(method, seed)] = historical[1]
    _verify_world(entries)
    strict = _verify_metric_source(entries, args)
    _print_report(rows, seeds, strict)
    # Exit status 2 marks a report without a strict historical comparison.
    return 0 if strict else 2


if __name__ == '__main__':
    raise SystemExit(main())
