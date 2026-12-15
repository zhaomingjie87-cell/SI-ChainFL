"""Current-code PEMS03 robustness matrix: eight methods + trust_soft_task_gate.

Training is delegated unchanged to the existing runners:
  * trust_soft_task_gate: run_trust_anchored_sichainfl_ablation.main
    (--variants trust_soft_task_gate), the runner that produced PA90;
  * baselines: run_rare_event_attack_baseline_comparison._run
    (RareEventFL, or CalibratedRareEventFL for sichainfl). CLEAN uses the same
    function with attack='none', mal_frac=0, which the attack CLI does not
    expose.
Per scenario the gate trains first; its world must equal the PA90 gate of
the same seed. Every baseline is then pre-flight checked against the gate of
the same scenario and seed (world, malicious IDs, initial model) before it
trains. PA90 is reused, never retrained. Historical results are read only by
the gate runner's own configuration/fairness checks, never as metrics.
"""
import argparse
import csv
import json
from pathlib import Path
import statistics
import time

import torch

import report_pa90_task_gate_test as gate_report
import run_pa90_current_code_full_benchmark as benchmark
import run_rare_event_attack_baseline_comparison as attack_runner
import run_rare_event_baseline_comparison as clean
import run_trust_anchored_sichainfl_ablation as ablation
from rare_event_calibration import CalibratedRareEventFL
from rare_event_experiment import RareEventFL
from trust_anchored_sichainfl import TrustAnchoredSIChainFL

GATE = benchmark.GATE
METHODS = benchmark.METHODS
METRICS = benchmark.METRICS
LOWER = benchmark.LOWER
SCENARIOS = {'clean': ('none', 0.0), 'pa_0.10': ('pa', .10),
             'pa_0.50': ('pa', .50), 'fr_0.10': ('fr', .10),
             'fr_0.50': ('fr', .50), 'fr_0.90': ('fr', .90)}
REFERENCE = {'pa_0.90': ('pa', .90)}
ORDER = ('clean', 'pa_0.10', 'pa_0.50', 'pa_0.90',
         'fr_0.10', 'fr_0.50', 'fr_0.90')
# Realized before the malicious draw, hence identical across scenarios.
CROSS_SCENARIO = ('event_realization_hash', 'partition_hash',
                  'eval_subset_hash', 'dataset_sha256', 'initial_model_hash')
_TIMING_DIR = {}


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenarios', nargs='+', choices=tuple(SCENARIOS),
                   default=list(SCENARIOS))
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
    p.add_argument('--attack-out', type=Path,
                   default=Path('results/pems03_rare_attack_baseline_comparison'),
                   help='historical runs; read only by the gate runner checks')
    p.add_argument('--pa90-benchmark-out', type=Path,
                   default=Path('results/pems03_pa90_current_code_full_benchmark'))
    p.add_argument('--pa90-gate-out', type=Path,
                   default=Path('results/pems03_trust_soft_task_gate_pa90_5seeds'))
    p.add_argument('--out', type=Path,
                   default=Path('results/pems03_current_code_full_robustness_matrix'))
    p.add_argument('--resume', action='store_true')
    p.add_argument('--plan', action='store_true',
                   help='print commands, remaining jobs and prerequisites only')
    p.add_argument('--compare-only', action='store_true')
    args = p.parse_args(argv)
    for name in ('scenarios', 'methods', 'seeds'):
        if len(set(getattr(args, name))) != len(getattr(args, name)):
            p.error(f'--{name} must be distinct')
    if len(args.seeds) < 2:
        p.error('--seeds needs at least two seeds for a sample std')
    protected = {Path(path).resolve() for path in (
        *benchmark.PROTECTED, args.pa90_benchmark_out, args.pa90_gate_out,
        args.attack_out, args.clean_out)}
    if args.out.resolve() in protected:
        p.error('--out must be a new directory')
    return args


def _condition(attack, ratio):
    return f'{attack}_{ratio:.2f}'


def _runner(args, out):
    return argparse.Namespace(
        out=out, clean_out=args.clean_out, device=args.device, amp=args.amp,
        data_dir=args.data_dir, artifact_dir=args.artifact_dir,
        resume=args.resume, force=False)


def _paths(args, scenario):
    """(gate root, gate condition, baseline root) of one scenario."""
    attack, ratio = {**SCENARIOS, **REFERENCE}[scenario]
    if scenario in REFERENCE:
        return args.pa90_gate_out, _condition(attack, ratio), args.pa90_benchmark_out
    return args.out / scenario, _condition(attack, ratio), args.out / scenario


def _gate_argv(args, scenario):
    attack, ratio = SCENARIOS[scenario]
    return ['--variants', GATE, '--attack', attack, '--mal-frac', f'{ratio:.2f}',
            '--seeds', *map(str, args.seeds), '--device', args.device,
            '--amp' if args.amp else '--no-amp', '--data-dir', args.data_dir,
            '--artifact-dir', args.artifact_dir,
            '--clean-out', str(args.clean_out),
            '--attack-out', str(args.attack_out),
            '--out', str(args.out / scenario),
            *(['--resume'] if args.resume else [])]


def _gate_done(args, scenario, seed):
    root, condition, _ = _paths(args, scenario)
    return attack_runner._appears_complete(
        root / GATE / condition / f'seed_{seed}' / 'metrics.json')


def _baseline_done(args, scenario, method, seed):
    attack, ratio = {**SCENARIOS, **REFERENCE}[scenario]
    _, _, root = _paths(args, scenario)
    return attack_runner._appears_complete(attack_runner._directory(
        _runner(args, root), attack, ratio, method, seed) / 'metrics.json')


def plan(args):
    print('[RUNNERS]')
    print('  gate     : run_trust_anchored_sichainfl_ablation.main(argv) '
          '(in-process, equivalent CLI below)')
    print('  baselines: run_rare_event_attack_baseline_comparison._run '
          '(in-process, after a pre-flight check against the gate)')
    gate_jobs = baseline_jobs = 0
    for scenario in args.scenarios:
        gates = [seed for seed in args.seeds if not _gate_done(args, scenario, seed)]
        bases = [(m, s) for s in args.seeds for m in args.methods
                 if not _baseline_done(args, scenario, m, s)]
        gate_jobs += len(gates)
        baseline_jobs += len(bases)
        print(f'\n[{scenario}] remaining: gate {len(gates)}/{len(args.seeds)}, '
              f'baselines {len(bases)}/{len(args.seeds) * len(args.methods)}')
        print('  python run_trust_anchored_sichainfl_ablation.py ' +
              ' '.join(_gate_argv(args, scenario)))
        attack, ratio = SCENARIOS[scenario]
        print(f'  then per seed x method: attack_runner._run(out={args.out / scenario}, '
              f'attack={attack!r}, mal_frac={ratio}, method, seed)')
    print(f'\n[TOTAL REMAINING] gate {gate_jobs} + baselines {baseline_jobs} = '
          f'{gate_jobs + baseline_jobs} training jobs (PA90 reused, not counted)')
    missing = []
    for seed in args.seeds:
        for method in (*args.methods, 'sichainfl'):
            directory = args.clean_out / method / f'seed_{seed}'
            if not (directory / 'metrics.json').is_file():
                missing.append(f'clean reference {directory}')
        for scenario in args.scenarios:
            attack, ratio = SCENARIOS[scenario]
            directory = (args.clean_out / 'sichainfl' / f'seed_{seed}'
                         if attack == 'none' else
                         args.attack_out / attack / f'mal_{ratio:.2f}' /
                         'sichainfl' / f'seed_{seed}')
            if not (directory / 'experiment_config.json').is_file():
                missing.append(f'gate-runner fairness reference {directory}')
        if not _gate_done(args, 'pa_0.90', seed):
            missing.append(f'PA90 gate seed {seed}')
        for method in args.methods:
            if not _baseline_done(args, 'pa_0.90', method, seed):
                missing.append(f'PA90 {method} seed {seed}')
    missing = sorted(set(missing))
    print('\n[PREREQUISITES] ' + ('all present' if not missing else
                                  f'{len(missing)} missing:'))
    for item in missing:
        print('  ' + item)
    timing = sorted((args.pa90_benchmark_out / 'timing').glob('*/seed_*.json'))
    if timing:
        seconds = [clean._read(path)['total_seconds'] for path in timing]
        mean = statistics.mean(seconds)
        print(f'\n[ESTIMATE] PA90 baseline run() mean {mean:.0f} s/job -> '
              f'~{mean * (gate_jobs + baseline_jobs) / 3600:.1f} h of training '
              '(gate is slower per round; data prep and pre-flight not included)')
    return missing


def _timed(base):
    """Write run() wall-clock (training + per-round evaluation); no other change."""
    class Timed(base):
        def run(self, log=print):
            if self.dev.type == 'cuda':
                torch.cuda.synchronize(self.dev)
            started = time.perf_counter()
            result = super().run(log=log)
            if self.dev.type == 'cuda':
                torch.cuda.synchronize(self.dev)
            elapsed = time.perf_counter() - started
            label = getattr(self.cfg, 'trust_variant', None) or self.cfg.method
            clean._json(_TIMING_DIR['path'] / label / f'seed_{self.cfg.seed}.json',
                        dict(method=label, seed=self.cfg.seed,
                             total_seconds=elapsed, rounds=self.cfg.rounds,
                             seconds_per_round=elapsed / self.cfg.rounds,
                             scope='experiment.run(): training plus '
                                   'per-round test evaluation'))
            return result
    Timed.__name__ = Timed.__qualname__ = base.__name__
    return Timed


def _check_gate_world(args, scenario, seed, reference):
    root, condition, _ = _paths(args, scenario)
    manifest = gate_report._load_gate(root, seed, condition)[0]
    attack, ratio = {**SCENARIOS, **REFERENCE}[scenario]
    failures = [name for name in CROSS_SCENARIO
                if manifest.get(name) is None or manifest[name] != reference.get(name)]
    failures += [f'world_identity.{name}' for name in gate_report.WORLD
                 if manifest.get('world_identity', {}).get(name) !=
                 reference.get('world_identity', {}).get(name)]
    if manifest.get('attack') != attack or manifest.get('mal_frac') != ratio:
        failures.append('attack/mal_frac')
    if len(manifest.get('malicious_client_ids', [])) != round(ratio * manifest['n_clients']):
        failures.append('malicious client count')
    if failures:
        raise RuntimeError(f'[FAIRNESS FAIL] {GATE} {scenario} seed={seed} '
                           f'differs from PA90 gate: {failures}')
    return manifest


def train(args):
    references = {seed: gate_report._load_gate(args.pa90_gate_out, seed)[0]
                  for seed in args.seeds}
    attack_runner.RareEventFL = _timed(RareEventFL)
    attack_runner.CalibratedRareEventFL = _timed(CalibratedRareEventFL)
    ablation.TrustAnchoredSIChainFL = _timed(TrustAnchoredSIChainFL)
    source_hash = attack_runner._source_hash()
    for scenario in args.scenarios:
        attack, ratio = SCENARIOS[scenario]
        out = args.out / scenario
        _TIMING_DIR['path'] = out / 'timing'
        print(f'\n===== {scenario}: {GATE} =====', flush=True)
        ablation.main(_gate_argv(args, scenario))
        gates = {seed: _check_gate_world(args, scenario, seed, references[seed])
                 for seed in args.seeds}
        print(f'[GATE WORLD] {scenario}: identical to PA90 gate for all seeds',
              flush=True)
        runner = _runner(args, out)
        for seed in args.seeds:
            for method in args.methods:
                fairness_path = out / 'fairness' / method / f'seed_{seed}.json'
                if (args.resume and fairness_path.is_file() and
                        clean._read(fairness_path).get('passed') is True and
                        _baseline_done(args, scenario, method, seed)):
                    print(f'[SKIP] {scenario} {method} seed={seed}', flush=True)
                    continue
                preflight, failures = benchmark._preflight(
                    runner, method, seed, gates[seed], attack, ratio)
                if not preflight['initial_model_hash']['match']:
                    failures.append('initial_model_hash')
                preflight['passed'] = not failures
                clean._json(fairness_path, preflight)
                print(f"[FAIRNESS] {scenario} {method} seed={seed} "
                      f"{'PASS' if not failures else 'FAIL'}", flush=True)
                if failures:
                    raise RuntimeError(f'[FAIRNESS FAIL] {scenario} {method} '
                                       f'seed={seed}: {failures}')
                manifest, _ = attack_runner._run(
                    runner, attack, ratio, method, seed, source_hash)
                for name in benchmark.CRITICAL[:4]:
                    if manifest[name] != preflight['fingerprints'][name]:
                        raise RuntimeError(f'{scenario} {method} seed={seed}: '
                                           f'trained {name} differs from pre-flight')


def _timing(args, scenario, label):
    root = (args.pa90_benchmark_out / 'timing' if scenario in REFERENCE
            else args.out / scenario / 'timing')
    paths = [root / label / f'seed_{seed}.json' for seed in args.seeds]
    if not all(path.is_file() for path in paths):
        return None
    data = [clean._read(path) for path in paths]
    return dict(total_seconds=benchmark._mean_std([d['total_seconds'] for d in data]),
                seconds_per_round=benchmark._mean_std(
                    [d['seconds_per_round'] for d in data]))


def compare(args):
    scenarios = [name for name in ORDER if name in args.scenarios or name in REFERENCE]
    labels = (*args.methods, GATE)
    source_hash = attack_runner._source_hash()
    values, gate_manifests, fairness = {}, [], {}
    for scenario in scenarios:
        attack, ratio = {**SCENARIOS, **REFERENCE}[scenario]
        gate_root, condition, base_root = _paths(args, scenario)
        runner = _runner(args, base_root)
        for seed in args.seeds:
            gate_manifest, gate_metrics, _ = gate_report._load_gate(
                gate_root, seed, condition)
            if scenario not in REFERENCE:
                _check_gate_world(args, scenario, seed, gate_report._load_gate(
                    args.pa90_gate_out, seed)[0])
            gate_manifests.append(gate_manifest)
            values[scenario, GATE, seed] = {n: float(gate_metrics[n]) for n in METRICS}
            for method in args.methods:
                manifest, result = attack_runner._load_completed(
                    runner, attack, ratio, method, seed, source_hash)
                for name in benchmark.CRITICAL[:4]:
                    if manifest[name] != gate_manifest[name]:
                        raise RuntimeError(f'{scenario} {method} seed={seed}: '
                                           f'{name} differs from gate')
                values[scenario, method, seed] = {
                    n: float(result['metrics'][n]) for n in METRICS}
                path = base_root / 'fairness' / method / f'seed_{seed}.json'
                item = clean._read(path) if path.is_file() else {}
                fairness[f'{scenario}/{method}/seed_{seed}'] = dict(
                    passed=item.get('passed'),
                    initial_model_hash_match=item.get(
                        'initial_model_hash', {}).get('match'),
                    root_subset_hash_match=item.get(
                        'root_subset_hash', {}).get('match'))
    gate_source = benchmark._check_gate_source(gate_manifests)

    tables, paired, timing = {}, {}, {}
    for scenario in scenarios:
        summary = {label: {n: benchmark._mean_std(
            [values[scenario, label, seed][n] for seed in args.seeds])
            for n in METRICS} for label in labels}
        best = {n: (min if n in LOWER else max)(
            labels, key=lambda label: summary[label][n][0]) for n in METRICS}
        tables[scenario] = dict(
            summary=summary, best=best,
            order_by_mae=sorted(labels, key=lambda label: summary[label]['mae'][0]))
        paired[scenario] = {}
        for baseline in args.methods:
            paired[scenario][baseline] = {}
            for n in METRICS:
                gate = [values[scenario, GATE, s][n] for s in args.seeds]
                base = [values[scenario, baseline, s][n] for s in args.seeds]
                diff = [g - b for g, b in zip(gate, base)]
                item = dict(per_seed=diff, mean=statistics.mean(diff),
                            std=statistics.stdev(diff),
                            gate_better_seeds=sum((d < 0) if n in LOWER else (d > 0)
                                                  for d in diff),
                            gate_worse_seeds=sum((d > 0) if n in LOWER else (d < 0)
                                                 for d in diff))
                if n in LOWER:
                    relative = [(b - g) / b for g, b in zip(gate, base)]
                    item.update(relative_reduction_per_seed=relative,
                                relative_reduction_of_means=(
                                    statistics.mean(base) - statistics.mean(gate)) /
                                statistics.mean(base))
                paired[scenario][baseline][n] = item
        timing[scenario] = {label: _timing(args, scenario, label) or 'unavailable'
                            for label in labels}

    out = dict(scenarios=scenarios, seeds=args.seeds, n=len(args.seeds),
               reused=dict(pa_0_90_baselines=str(args.pa90_benchmark_out),
                           pa_0_90_gate=str(args.pa90_gate_out)),
               gate_source=gate_source,
               per_seed=[dict(scenario=s, method=label, seed=seed,
                              **values[s, label, seed])
                         for s in scenarios for label in labels for seed in args.seeds],
               tables=tables, paired_gate_minus_baseline=paired,
               fairness=fairness, timing=timing,
               note=('Descriptive only: n=5 paired seeds, no significance test, '
                     'no composite score; MAE ordering is not an overall rank.'))
    args.out.mkdir(parents=True, exist_ok=True)
    clean._json(args.out / 'robustness_matrix.json', out)
    with (args.out / 'robustness_matrix_by_seed.csv').open(
            'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('scenario', 'method', 'seed', *METRICS))
        for row in out['per_seed']:
            writer.writerow((row['scenario'], row['method'], row['seed'],
                             *(row[n] for n in METRICS)))
    with (args.out / 'robustness_matrix_summary.csv').open(
            'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('scenario', 'method', 'n', *(f'{n}_{stat}' for n in METRICS
                                                      for stat in ('mean', 'std'))))
        for s in scenarios:
            for label in tables[s]['order_by_mae']:
                writer.writerow((s, label, len(args.seeds), *(
                    v for n in METRICS for v in tables[s]['summary'][label][n])))
    with (args.out / 'robustness_matrix_paired.csv').open(
            'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('scenario', 'baseline', 'metric', 'mean_gate_minus_baseline',
                         'std', 'gate_better_seeds', 'gate_worse_seeds',
                         'relative_error_reduction_of_means'))
        for s in scenarios:
            for baseline, rows in paired[s].items():
                for n, item in rows.items():
                    writer.writerow((s, baseline, n, item['mean'], item['std'],
                                     item['gate_better_seeds'],
                                     item['gate_worse_seeds'],
                                     item.get('relative_reduction_of_means', '')))

    head = '| method | ' + ' | '.join(METRICS) + ' |'
    rule = '|' + '---|' * (len(METRICS) + 1)
    lines = ['PEMS03 CURRENT-CODE ROBUSTNESS MATRIX (n=5 seeds, mean ± sample std)',
             'Rows ordered by MAE (not an overall rank). **bold** = best mean '
             '(lower: MAE/RMSE/EventMAE; higher: AUPRC/MCC).',
             f'{GATE} source provenance: {gate_source}']
    for s in scenarios:
        table = tables[s]
        lines += ['', f'## {s}' + (' (reused PA90 benchmark)' if s in REFERENCE else ''),
                  head, rule]
        for label in table['order_by_mae']:
            cells = [benchmark._fmt(table['summary'][label][n]) for n in METRICS]
            cells = [f'**{c}**' if table['best'][n] == label else c
                     for c, n in zip(cells, METRICS)]
            lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
        lines += ['', f'{GATE} − baseline: mean (std) [better/worse seeds], '
                  'error metrics + relative reduction of means', head, rule]
        for baseline, rows in paired[s].items():
            cells = []
            for n in METRICS:
                item = rows[n]
                cell = (f"{item['mean']:.4g} ({item['std']:.3g}) "
                        f"[{item['gate_better_seeds']}/{item['gate_worse_seeds']}]")
                if n in LOWER:
                    cell += f" {item['relative_reduction_of_means']:.1%}"
                cells.append(cell)
            lines.append(f'| {baseline} | ' + ' | '.join(cells) + ' |')
    for n in METRICS:
        lines += ['', f'## compact matrix: {n} mean (best per scenario bold)',
                  '| method | ' + ' | '.join(scenarios) + ' |',
                  '|' + '---|' * (len(scenarios) + 1)]
        for label in labels:
            cells = [f"{tables[s]['summary'][label][n][0]:.4g}" for s in scenarios]
            cells = [f'**{c}**' if tables[s]['best'][n] == label else c
                     for c, s in zip(cells, scenarios)]
            lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## run() wall-clock seconds per round (mean over seeds)',
              '| method | ' + ' | '.join(scenarios) + ' |',
              '|' + '---|' * (len(scenarios) + 1)]
    for label in labels:
        cells = [f"{timing[s][label]['seconds_per_round'][0]:.3g}"
                 if isinstance(timing[s][label], dict) else 'n/a' for s in scenarios]
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    lines += ['', 'FAIRNESS: ' + ('all baseline pre-flight checks PASS' if all(
        item['passed'] for item in fairness.values()) else
        'see JSON: some runs lack a passing pre-flight record'), out['note']]
    text = '\n'.join(lines) + '\n'
    (args.out / 'robustness_matrix.txt').write_text(text, encoding='utf-8')
    print(text)
    return out


def main(argv=None):
    args = arguments(argv)
    if args.plan:
        plan(args)
        return
    if not args.compare_only:
        if str(args.device).startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError(f'CUDA unavailable: {args.device}')
        if plan(args):
            raise RuntimeError('missing prerequisites; see [PREREQUISITES]')
        train(args)
    compare(args)


if __name__ == '__main__':
    main()
