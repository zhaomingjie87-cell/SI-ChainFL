"""Strict current-code PA90 benchmark: eight methods vs trust_soft_task_gate.

Every baseline is trained and evaluated by the unchanged
run_rare_event_attack_baseline_comparison._run (RareEventFL, or
CalibratedRareEventFL for sichainfl). Only the completed
trust_soft_task_gate runs are reused. Before each method x seed trains, a
fresh experiment is built (no training) and its realized world is checked
against the gate run of the same seed; a critical mismatch stops.
Historical results are never read as metric sources.
"""
import argparse
import csv
import gc
from pathlib import Path
import statistics
import time

import numpy as np
import torch

import pa90_metric_provenance as provenance
import report_pa90_task_gate_test as gate_report
import run_rare_event_attack_baseline_comparison as attack_runner
import run_rare_event_baseline_comparison as clean
from rare_event_calibration import CalibratedRareEventFL
from rare_event_experiment import RareEventFL
from run_trust_anchored_sichainfl_ablation import HARD_CONFIG_FIELDS

ATTACK, RATIO = 'pa', 0.90
GATE = 'trust_soft_task_gate'
METHODS = ('fedavg', 'fedprox', 'fededge', 'fedsage', 'fltrust', 'raga',
           'p2fms', 'sichainfl')
METRICS = gate_report.METRICS
LOWER = ('mae', 'rmse', 'event_mae_all', 'event_mae_onset',
         'event_mae_continuation')
CRITICAL = ('event_realization_hash', 'partition_hash', 'eval_subset_hash',
            'malicious_client_hash', 'dataset_sha256')
# Read only by PredictableRareShapleyEstimator, which only SI-ChainFL builds;
# the existing runner leaves them at parser defaults for other methods.
SI_ONLY = ('rare_lambda', 'rare_event_mae_weight', 'rare_auprc_weight',
           'rare_mcc_weight')
PROTECTED = ('results/pems03_rare_attack_baseline_comparison',
             'results/pems03_pa90_current_code_original_si')
_TIMING = {}


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--methods', nargs='+', choices=METHODS,
                   default=list(METHODS))
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--amp', dest='amp', action='store_true')
    p.add_argument('--no_amp', dest='amp', action='store_false')
    p.set_defaults(amp=True)
    p.add_argument('--data_dir', default='data')
    p.add_argument('--artifact_dir', default='rare_event_artifacts')
    p.add_argument('--clean-out', type=Path,
                   default=Path('results/pems03_rare_baseline_comparison'))
    p.add_argument('--gate-out', type=Path,
                   default=Path('results/pems03_trust_soft_task_gate_pa90_5seeds'))
    p.add_argument('--out', type=Path,
                   default=Path('results/pems03_pa90_current_code_full_benchmark'))
    p.add_argument('--resume', action='store_true')
    p.add_argument('--compare-only', action='store_true')
    args = p.parse_args(argv)
    for name in ('methods', 'seeds'):
        values = getattr(args, name)
        if len(set(values)) != len(values):
            p.error(f'--{name} must be distinct')
    if len(args.seeds) < 2:
        p.error('--seeds needs at least two seeds for a sample std')
    if args.out.resolve() in {Path(path).resolve() for path in
                              (*PROTECTED, args.gate_out)}:
        p.error('--out must be a new directory')
    return args


def _runner_args(args):
    return argparse.Namespace(
        out=args.out, clean_out=args.clean_out, device=args.device,
        amp=args.amp, data_dir=args.data_dir, artifact_dir=args.artifact_dir,
        resume=args.resume, force=False)


def _timed(base):
    """Time run() only (training plus per-round evaluation); no other change."""
    class Timed(base):
        def run(self, log=print):
            if self.dev.type == 'cuda':
                torch.cuda.synchronize(self.dev)
            started = time.perf_counter()
            result = super().run(log=log)
            if self.dev.type == 'cuda':
                torch.cuda.synchronize(self.dev)
            elapsed = time.perf_counter() - started
            _TIMING.update(total_seconds=elapsed, rounds=self.cfg.rounds,
                           seconds_per_round=elapsed / self.cfg.rounds)
            return result
    Timed.__name__ = Timed.__qualname__ = base.__name__
    return Timed


def _check_gate_source(gate_manifests):
    current_gate, _ = provenance.composite_hashes(provenance.current_reader)
    if all(m.get('source_sha256') == current_gate for m in gate_manifests):
        return 'WHOLE_SOURCE_IDENTICAL'
    result = provenance.audit([dict(
        kind=GATE, label=GATE, seed=m['seed'],
        source_sha256=m.get('source_sha256'), directory='')
        for m in gate_manifests])
    if result['classification'] != provenance.IDENTICAL:
        raise RuntimeError(
            f'{GATE} was not produced by the current code '
            f"({result['classification']}); retrain it before benchmarking")
    return 'WHOLE_SOURCE_DIFFERENT_METRIC_IMPLEMENTATION_IDENTICAL'


def _preflight(args, method, seed, gate, attack=ATTACK, ratio=RATIO):
    runner = _runner_args(args)
    cfg = attack_runner._config(runner, attack, ratio, method, seed)
    clean_manifest, _ = attack_runner._clean_reference(runner, method, seed)
    if method == 'sichainfl':
        cfg.rho0_fixed = float(clean_manifest['rho0'])
        experiment = CalibratedRareEventFL(cfg)
    else:
        experiment = RareEventFL(cfg)
    fingerprints = clean._fingerprints(experiment.d)
    world = clean._world(experiment.d)
    malicious_ids, malicious_hash = attack_runner._malicious(experiment)
    current = dict(fingerprints, malicious_client_hash=malicious_hash,
                   dataset_sha256=clean._dataset_sha256(cfg.data_dir))
    critical = {name: (current[name], gate.get(name)) for name in CRITICAL}
    for name in gate_report.WORLD:
        critical[f'world_identity.{name}'] = (
            world.get(name), gate.get('world_identity', {}).get(name))
    critical['malicious_client_ids'] = (malicious_ids,
                                        gate.get('malicious_client_ids'))
    config = {}
    for name in HARD_CONFIG_FIELDS:
        if method != 'sichainfl' and name in SI_ONLY:
            continue
        config[f'config.{name}'] = (getattr(cfg, name, None), gate.get(name))
    for name in ('device', 'amp'):
        config[f'execution.{name}'] = (
            getattr(cfg, name), gate.get('execution', {}).get(name))
    if method == 'sichainfl':
        config['rho0'] = (float(cfg.rho0_fixed), gate.get('rho0'))
        config['clean_manifest_sha256'] = (
            clean._hash_parts(clean_manifest), gate.get('clean_manifest_sha256'))
    own = clean._scientific_config(cfg)
    gate_config = gate.get('scientific_config', {})
    exempt = {'method', *(SI_ONLY if method != 'sichainfl' else ())}
    for name in sorted(set(own) & set(gate_config) - exempt):
        config[f'scientific_config.{name}'] = (own[name], gate_config[name])

    def status(name, pair):
        a, b = pair
        present = a is not None or name.startswith('scientific_config.')
        return dict(value=a, gate=b, status='PASS' if a == b and present
                    else 'FAIL')

    initial = clean._realized_hash(experiment.theta)
    root = clean._realized_hash(np.asarray(experiment.root, dtype=np.int64))
    result = dict(
        method=method, seed=seed,
        critical={name: status(name, pair) for name, pair in critical.items()},
        config={name: status(name, pair) for name, pair in config.items()},
        method_only_config_keys=sorted(set(own) - set(gate_config)),
        unused_si_only_settings=({name: getattr(cfg, name) for name in SI_ONLY}
                                 if method != 'sichainfl' else {}),
        initial_model_hash=dict(value=initial,
                                gate=gate.get('initial_model_hash'),
                                match=initial == gate.get('initial_model_hash')),
        root_subset_hash=dict(value=root, gate=gate.get('root_subset_hash'),
                              match=root == gate.get('root_subset_hash')),
        fingerprints=current)
    del experiment
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    failures = [name for group in ('critical', 'config')
                for name, item in result[group].items()
                if item['status'] != 'PASS']
    failures += [f'method-only config key {name}'
                 for name in result['method_only_config_keys']]
    result['passed'] = not failures
    return result, failures


def _completed(args, method, seed):
    directory = attack_runner._directory(
        _runner_args(args), ATTACK, RATIO, method, seed)
    return attack_runner._appears_complete(directory / 'metrics.json')


def train(args, gates):
    status = _check_gate_source(list(gates.values()))
    print(f'[GATE SOURCE] {status}', flush=True)
    attack_runner.RareEventFL = _timed(RareEventFL)
    attack_runner.CalibratedRareEventFL = _timed(CalibratedRareEventFL)
    runner = _runner_args(args)
    source_hash = attack_runner._source_hash()
    for seed in args.seeds:
        for method in args.methods:
            fairness_path = args.out / 'fairness' / method / f'seed_{seed}.json'
            if (args.resume and fairness_path.is_file() and
                    clean._read(fairness_path).get('passed') is True and
                    _completed(args, method, seed)):
                print(f'[SKIP] {method} seed={seed}', flush=True)
                continue
            preflight, failures = _preflight(args, method, seed, gates[seed])
            preflight['gate_source'] = status
            clean._json(fairness_path, preflight)
            print(f"[FAIRNESS] {method} seed={seed} critical="
                  f"{'PASS' if not failures else 'FAIL'} initial_model_hash_match="
                  f"{preflight['initial_model_hash']['match']}", flush=True)
            if failures:
                raise RuntimeError(f'[FAIRNESS FAIL] {method} seed={seed}: {failures}')
            _TIMING.clear()
            manifest, _ = attack_runner._run(
                runner, ATTACK, RATIO, method, seed, source_hash)
            for name in CRITICAL[:4]:
                if manifest[name] != preflight['fingerprints'][name]:
                    raise RuntimeError(
                        f'{method} seed={seed}: trained {name} differs from pre-flight')
            if _TIMING:
                clean._json(args.out / 'timing' / method / f'seed_{seed}.json',
                            dict(_TIMING, method=method, seed=seed,
                                 scope='experiment.run(): training plus '
                                       'per-round test evaluation'))


def _mean_std(values):
    return statistics.mean(values), statistics.stdev(values)


def _fmt(pair):
    return f'{pair[0]:.6g} ± {pair[1]:.6g}'


def compare(args, gates):
    runner = _runner_args(args)
    source_hash = attack_runner._source_hash()
    labels = (*args.methods, GATE)
    values, fairness, timing = {}, {}, {}
    for seed in args.seeds:
        _, gate_metrics, _ = gate_report._load_gate(args.gate_out, seed)
        values[GATE, seed] = {name: float(gate_metrics[name]) for name in METRICS}
        for method in args.methods:
            manifest, result = attack_runner._load_completed(
                runner, ATTACK, RATIO, method, seed, source_hash)
            for name in CRITICAL[:4]:
                if manifest[name] != gates[seed][name]:
                    raise RuntimeError(f'{method} seed={seed}: {name} differs from gate')
            values[method, seed] = {name: float(result['metrics'][name])
                                    for name in METRICS}
            path = args.out / 'fairness' / method / f'seed_{seed}.json'
            item = clean._read(path) if path.is_file() else {}
            fairness[f'{method}/seed_{seed}'] = dict(
                passed=item.get('passed'),
                critical={k: v['status'] for k, v in item.get('critical', {}).items()},
                initial_model_hash_match=item.get('initial_model_hash', {}).get('match'),
                root_subset_hash_match=item.get('root_subset_hash', {}).get('match'),
                unused_si_only_settings=item.get('unused_si_only_settings'))
    for method in args.methods:
        rows = [args.out / 'timing' / method / f'seed_{seed}.json'
                for seed in args.seeds]
        if all(path.is_file() for path in rows):
            data = [clean._read(path) for path in rows]
            timing[method] = dict(
                total_seconds=_mean_std([d['total_seconds'] for d in data]),
                seconds_per_round=_mean_std([d['seconds_per_round'] for d in data]),
                scope=data[0]['scope'])
        else:
            timing[method] = 'unavailable'
    timing[GATE] = 'unavailable (no timing saved by the gate runner; not rerun)'

    summary = {method: {name: _mean_std([values[method, seed][name]
                                         for seed in args.seeds])
                        for name in METRICS} for method in labels}
    best = {name: (min if name in LOWER else max)(
        labels, key=lambda method: summary[method][name][0]) for name in METRICS}
    order = sorted(labels, key=lambda method: summary[method]['mae'][0])
    paired = {}
    for baseline in args.methods:
        paired[baseline] = {}
        for name in METRICS:
            gate = [values[GATE, seed][name] for seed in args.seeds]
            base = [values[baseline, seed][name] for seed in args.seeds]
            diff = [g - b for g, b in zip(gate, base)]
            better = sum((d < 0) if name in LOWER else (d > 0) for d in diff)
            item = dict(per_seed_gate_minus_baseline=diff,
                        mean=statistics.mean(diff), std=statistics.stdev(diff),
                        gate_better_seeds=better,
                        gate_worse_seeds=sum((d > 0) if name in LOWER else (d < 0)
                                             for d in diff))
            if name in LOWER:
                relative = [(b - g) / b for g, b in zip(gate, base)]
                item.update(relative_reduction_per_seed=relative,
                            relative_reduction_mean_of_seeds=statistics.mean(relative),
                            relative_reduction_of_means=(
                                statistics.mean(base) - statistics.mean(gate)) /
                            statistics.mean(base))
            paired[baseline][name] = item

    out = dict(
        attack=ATTACK, mal_frac=RATIO, seeds=args.seeds, n=len(args.seeds),
        reused_without_training=[GATE],
        per_seed=[dict(method=method, seed=seed, **values[method, seed])
                  for method in labels for seed in args.seeds],
        summary_mean_std=summary, best_by_mean=best, table_order_by_mae=order,
        paired_gate_minus_baseline=paired, fairness=fairness, timing=timing,
        note=('Descriptive only: n=5 paired seeds, no significance test, '
              'no composite score; MAE ordering is not an overall rank.'))
    clean._json(args.out / 'pa90_current_code_full_benchmark.json', out)
    with (args.out / 'pa90_current_code_full_benchmark_by_seed.csv').open(
            'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('method', 'seed', *METRICS))
        for method in labels:
            for seed in args.seeds:
                writer.writerow((method, seed, *(values[method, seed][name]
                                                 for name in METRICS)))
    with (args.out / 'pa90_current_code_full_benchmark_summary.csv').open(
            'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('method', 'n', *(f'{name}_{stat}' for name in METRICS
                                          for stat in ('mean', 'std'))))
        for method in order:
            writer.writerow((method, len(args.seeds), *(
                value for name in METRICS for value in summary[method][name])))

    lines = ['PA90 CURRENT-CODE FULL BENCHMARK (PEMS03, n=5 seeds)', '',
             'Mean ± sample std. Rows ordered by MAE (not an overall rank). '
             '**bold** = best mean per metric (lower for MAE/RMSE/EventMAE, '
             'higher for AUPRC/MCC).', '',
             '| method | ' + ' | '.join(METRICS) + ' |',
             '|' + '---|' * (len(METRICS) + 1)]
    for method in order:
        cells = [f'**{_fmt(summary[method][name])}**' if best[name] == method
                 else _fmt(summary[method][name]) for name in METRICS]
        lines.append(f'| {method} | ' + ' | '.join(cells) + ' |')
    lines += ['', f'PAIRED: {GATE} − baseline: mean (std) '
              '[gate better/worse seeds]; error metrics also relative '
              'reduction of means', '',
              '| baseline | ' + ' | '.join(METRICS) + ' |',
              '|' + '---|' * (len(METRICS) + 1)]
    for baseline in args.methods:
        cells = []
        for name in METRICS:
            item = paired[baseline][name]
            cell = (f"{item['mean']:.4g} ({item['std']:.3g}) "
                    f"[{item['gate_better_seeds']}/{item['gate_worse_seeds']}]")
            if name in LOWER:
                cell += f" {item['relative_reduction_of_means']:.1%}"
            cells.append(cell)
        lines.append(f'| {baseline} | ' + ' | '.join(cells) + ' |')
    lines += ['', 'TIMING (experiment.run wall-clock, mean ± std over seeds)']
    for method, item in timing.items():
        lines.append(f'  {method}: ' + (item if isinstance(item, str) else
                     f"total {_fmt(item['total_seconds'])} s, "
                     f"{_fmt(item['seconds_per_round'])} s/round"))
    lines += ['', 'FAIRNESS: ' + ('all critical checks PASS' if all(
        item['passed'] for item in fairness.values()) else
        'see JSON: some runs lack a passing pre-flight record'),
        'initial_model_hash matches gate: ' + ', '.join(
            f"{key}={item['initial_model_hash_match']}"
            for key, item in fairness.items()), '', out['note']]
    text = '\n'.join(lines) + '\n'
    (args.out / 'pa90_current_code_full_benchmark.txt').write_text(
        text, encoding='utf-8')
    print(text)
    return out


def main(argv=None):
    args = arguments(argv)
    gates = {seed: gate_report._load_gate(args.gate_out, seed)[0]
             for seed in args.seeds}
    if not args.compare_only:
        if str(args.device).startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError(f'CUDA unavailable: {args.device}')
        train(args, gates)
    compare(args, gates)


if __name__ == '__main__':
    main()
