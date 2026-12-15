"""Single-run entry point for PEMS03 rare-event federated experiments."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import torch

from config import get_args
from experiments import key
from rare_event_experiment import RareEventFL


def boolean_value(value):
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in ('1', 'true', 'yes', 'on'):
        return True
    if normalized in ('0', 'false', 'no', 'off'):
        return False
    raise argparse.ArgumentTypeError('布尔值必须是 true/false。')


def merge_records(*records):
    """Merge mappings left-to-right without duplicate-key call semantics."""
    merged = {}
    for record in records:
        merged.update(record)
    return merged


def parse_args(argv=None):
    custom = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add = custom.add_argument
    add('--event_source', choices=['natural', 'synthetic'], default='natural')
    add('--natural_threshold', choices=['fixed', 'quantile'], default='fixed')
    add('--tau_z', type=float, default=3.)
    add('--event_quantile', type=float, default=.99)
    add('--slots_per_day', type=int, default=288)
    add('--persistence_l', type=int, default=3)
    add('--persistence_k', type=int, default=3)
    add('--event_horizon', type=int, default=1)
    add('--rare_utility', choices=['full', 'without_rare'], default='full')

    add('--event_ratio', type=float, default=.03)
    add('--event_duration', type=int, choices=[3, 6, 12], default=6)
    add('--event_severity', type=float, default=3.)
    add('--spatial_lambda', type=float, default=1.)
    add('--event_max_hops', type=int, default=3)
    add('--event_label_strength', type=float, default=1.)
    add('--event_seed', type=int, default=2025)
    add('--partition_seed', type=int, default=2025)
    add('--eval_seed', type=int, default=2025)
    add('--synthetic_include_natural', action='store_true')
    add('--event_predictable', nargs='?', const=True, type=boolean_value,
        default=True)
    add('--no_event_predictable', dest='event_predictable', action='store_false')
    add('--event_precursor_steps', type=int, default=3)
    add('--event_min_precursor_steps', type=int, default=2)
    add('--event_type_mode', choices=['mixed', 'onset', 'continuation'],
        default='mixed')
    add('--continuation_ratio', type=float, default=.8)
    add('--continuation_ratio_target', type=float, default=.7)

    add('--rare_lambda', type=float, default=.5)
    add('--rare_event_mae_weight', type=float, default=.6)
    add('--rare_auprc_weight', type=float, default=.3)
    add('--rare_mcc_weight', type=float, default=.1)
    add('--freeze_defense_for_utility_ablation', action='store_true',
        help='归因控制：全部准入、rho=0、样本量 FedAvg；不测试训练效应。')
    add('--freeze_defense_keep_shapley_aggregation', action='store_true',
        help='训练效应消融：回放 without_rare 防御轨迹，但保留各自的 Shapley 聚合。')

    add('--event_partition',
        choices=['original', 'iid', 'moderate', 'severe', 'conflict'],
        default='iid')
    add('--event_rich_frac', type=float, default=.2)
    add('--event_concentration', type=float, default=-1.,
        help='负数表示 moderate=0.5、severe=0.8；IID 忽略此项')
    add('--conflict_large_samples', type=int, default=10000)
    add('--conflict_small_samples', type=int, default=2000)
    add('--conflict_small_events', type=int, default=300)

    add('--artifact_dir', default='rare_event_artifacts')
    add('--save_event_artifacts', dest='save_event_artifacts', action='store_true')
    add('--no_save_event_artifacts', dest='save_event_artifacts', action='store_false')
    custom.set_defaults(save_event_artifacts=True, event_predictable=True)

    raw = list(sys.argv[1:] if argv is None else argv)
    extra, remaining = custom.parse_known_args(raw)
    cfg = get_args(remaining)
    vars(cfg).update(vars(extra))
    if cfg.dataset != 'pems03':
        raise ValueError('稀有事件实验入口仅支持 --dataset pems03。')
    if cfg.rare_utility == 'without_rare' and cfg.method not in ('si', 'sichainfl'):
        raise ValueError('--rare_utility without_rare 只适用于 si/sichainfl。')
    if cfg.rare_utility == 'without_rare' and cfg.shapley_est != 'pos':
        raise ValueError('--rare_utility without_rare 目前只支持 --shapley_est pos。')
    if cfg.event_predictable and cfg.shapley_est != 'pos':
        raise ValueError('可预测稀有效用目前只支持 --shapley_est pos。')
    if (cfg.freeze_defense_for_utility_ablation and
            cfg.freeze_defense_keep_shapley_aggregation):
        raise ValueError('两个冻结防御模式互斥，不能同时启用。')
    if cfg.event_partition in ('moderate', 'severe') and cfg.n_clients < 2:
        raise ValueError('moderate/severe 事件分区至少需要两个客户端。')
    if not 0 < cfg.event_quantile < 1:
        raise ValueError('--event_quantile 必须位于 (0,1)。')
    if cfg.tau_z <= 0 or cfg.slots_per_day <= 0:
        raise ValueError('--tau_z 和 --slots_per_day 必须为正数。')
    if not 1 <= cfg.persistence_k <= cfg.persistence_l:
        raise ValueError('必须满足 1 <= persistence_k <= persistence_l。')
    if cfg.event_horizon != 1:
        raise ValueError('当前 STGCN 只预测下一时刻，请保持 --event_horizon 1。')
    if not 0 < cfg.event_ratio < 1:
        raise ValueError('--event_ratio 必须位于 (0,1)。')
    if cfg.event_severity <= 0 or cfg.spatial_lambda <= 0:
        raise ValueError('--event_severity 和 --spatial_lambda 必须为正数。')
    if cfg.event_max_hops < 0 or cfg.event_label_strength <= 0:
        raise ValueError('--event_max_hops 必须非负，--event_label_strength 必须为正。')
    if cfg.event_precursor_steps < cfg.event_min_precursor_steps:
        raise ValueError('必须满足 event_precursor_steps >= event_min_precursor_steps。')
    if cfg.event_min_precursor_steps < 1:
        raise ValueError('--event_min_precursor_steps 必须至少为 1。')
    for name in ('continuation_ratio', 'continuation_ratio_target',
                 'rare_lambda', 'rare_event_mae_weight',
                 'rare_auprc_weight', 'rare_mcc_weight'):
        value = getattr(cfg, name)
        if not 0 <= value <= 1:
            raise ValueError(f'--{name} 必须位于 [0,1]。')
    rare_weight_sum = (cfg.rare_event_mae_weight + cfg.rare_auprc_weight +
                       cfg.rare_mcc_weight)
    if abs(rare_weight_sum - 1.) > 1e-9:
        raise ValueError('rare_event_mae_weight、rare_auprc_weight 和 '
                         'rare_mcc_weight 之和必须为 1。')
    if not 0 < cfg.event_rich_frac < 1:
        raise ValueError('--event_rich_frac 必须位于 (0,1)。')
    if cfg.event_concentration >= 0 and not 0 <= cfg.event_concentration <= 1:
        raise ValueError('--event_concentration 必须位于 [0,1]，或使用负数自动选择。')
    if cfg.event_partition in ('moderate', 'severe'):
        default = .5 if cfg.event_partition == 'moderate' else .8
        cfg.event_concentration = (default if cfg.event_concentration < 0
                                   else cfg.event_concentration)
    for name in ('conflict_large_samples', 'conflict_small_samples',
                 'conflict_small_events'):
        if getattr(cfg, name) < 0:
            raise ValueError(f'--{name} 不能为负数。')
    return cfg


def _write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        return
    columns = fieldnames or list(rows[0])
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    cfg = parse_args(argv)
    if str(cfg.device).startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError('指定了 CUDA，但 PyTorch 未检测到 GPU。')
        print(f'GPU: {torch.cuda.get_device_name(torch.device(cfg.device))} | AMP: {cfg.amp}')
    print(f'Rare events: source={cfg.event_source}, partition={cfg.event_partition}, '
          f'event_seed={cfg.event_seed}, partition_seed={cfg.partition_seed}, '
          f'eval_seed={cfg.eval_seed}, training_seed={cfg.seed}')

    started = time.time()
    experiment = RareEventFL(cfg)
    result = experiment.run(
        log=lambda row: print(json.dumps(row, ensure_ascii=False), flush=True))
    result.update(
        cfg=vars(cfg), wall_time=time.time() - started,
        method_label=cfg.method,
        event_artifact_root=experiment.d.event_artifact_root,
        event_concentration_achieved=experiment.d.event_concentration_achieved,
        client_contribution=experiment.contribution_rows(),
        phi_history=experiment.phi_history,
        event_score_diagnostics=experiment.event_score_diagnostics(),
        **experiment.contribution_relationship())

    run_dir = Path(cfg.out) / f'rare_event_{key(cfg)}'
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / 'result.json').open('w', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)

    identifiers = {
        'dataset': 'pems03', 'method': cfg.method, 'seed': cfg.seed,
        'event_seed': cfg.event_seed, 'partition_seed': cfg.partition_seed,
        'eval_seed': cfg.eval_seed, 'event_source': cfg.event_source,
        'event_partition': cfg.event_partition,
        'requested_event_ratio': cfg.event_ratio,
        'event_severity': cfg.event_severity,
        'event_duration': cfg.event_duration,
        'event_concentration': cfg.event_concentration,
        'rare_utility': cfg.rare_utility,
    }
    overall_columns = ('mae', 'rmse', 'acc', 'auprc', 'surge_acc')
    rare_columns = (
        'normal_mae', 'event_mae_all', 'event_mae_onset',
        'event_mae_continuation', 'auprc_all', 'auprc_onset',
        'auprc_continuation', 'mcc_all', 'mcc_onset',
        'mcc_continuation', 'mcc_threshold', 'event_count')
    overall_values = {name: result['final'].get(name) for name in overall_columns}
    rare_values = {name: result['final'].get(name) for name in rare_columns}
    rare_values['observed_event_ratio'] = result['final'].get('event_ratio')
    _write_csv(run_dir / 'overall_metrics.csv', [
        merge_records(identifiers, overall_values)])
    _write_csv(run_dir / 'rare_event_metrics.csv', [
        merge_records(identifiers, rare_values)])
    contribution_rows = []
    for row in result['client_contribution']:
        client_values = dict(row)
        client_values['client_event_ratio'] = client_values.pop('event_ratio')
        contribution_rows.append(merge_records(identifiers, client_values))
    _write_csv(run_dir / 'client_contribution.csv', contribution_rows)
    _write_csv(run_dir / 'contribution_metrics.csv', contribution_rows)
    _write_csv(run_dir / 'event_predictability_diagnostics.csv',
               experiment.d.event_predictability_diagnostics)
    _write_csv(run_dir / 'round_metrics.csv', result['history'])
    print(f'Results saved to {run_dir}')
    result['run_dir'] = str(run_dir)
    return result


if __name__ == '__main__':
    main()
