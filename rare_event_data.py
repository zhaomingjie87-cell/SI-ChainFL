"""PEMS03 rare-event construction and event-heterogeneous partitions.

This module only creates new in-memory tensors and artifacts.  It never writes
to, renames, or replaces the original PEMS03.npz file.
"""
from collections import deque
from pathlib import Path
import csv
import hashlib
import json

import numpy as np
import torch


EPS = 1e-9


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Cannot serialize {type(value)!r}')


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2,
                  allow_nan=False, default=_jsonable)


def _write_csv(path, rows):
    path = Path(path)
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for name in row:
            if name not in fieldnames:
                fieldnames.append(name)
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def config_fingerprint(cfg):
    fields = {
        name: getattr(cfg, name) for name in (
            'event_source', 'natural_threshold', 'tau_z', 'event_quantile',
            'persistence_l', 'persistence_k', 'event_ratio', 'event_duration',
            'event_severity', 'spatial_lambda', 'event_max_hops',
            'event_label_strength', 'event_partition', 'event_rich_frac',
            'event_concentration', 'event_seed', 'event_predictable',
            'event_precursor_steps', 'event_min_precursor_steps',
            'event_type_mode', 'continuation_ratio', 'partition_seed',
            'eval_seed')
    }
    if fields['event_source'] != 'synthetic':
        fields['event_seed'] = None
    raw = json.dumps(fields, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()[:12]


def load_raw_pems03(data_dir):
    path = Path(data_dir) / 'PEMS03.npz'
    if not path.is_file():
        raise FileNotFoundError(f'未找到 {path}')
    with np.load(path) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    if 'data' not in arrays or arrays['data'].ndim < 3:
        raise ValueError('PEMS03.npz 必须包含形状为 (T,N,C) 的 data 数组。')
    return path, arrays, arrays['data'][..., 0].astype(np.float64, copy=True)


def train_context_statistics(flow, train_times, threshold_mode='fixed',
                             tau_z=3., quantile=.99, slots_per_day=288):
    """Estimate context medians, MAD scales and thresholds from train only."""
    flow = np.asarray(flow, dtype=np.float64)
    train_times = np.unique(np.asarray(train_times, dtype=np.int64))
    if not len(train_times):
        raise ValueError('训练时间集合为空。')
    T, n_sensors = flow.shape
    context_count = 7 * slots_per_day
    all_times = np.arange(T)
    contexts = ((all_times // slots_per_day) % 7) * slots_per_day + all_times % slots_per_day
    train_contexts = contexts[train_times]
    fallback = np.median(flow[train_times], axis=0)
    context_baseline = np.repeat(fallback[None], context_count, axis=0)
    for context in np.unique(train_contexts):
        rows = train_times[train_contexts == context]
        context_baseline[context] = np.median(flow[rows], axis=0)
    baseline = context_baseline[contexts]
    residual = flow - baseline
    residual_center = np.median(residual[train_times], axis=0)
    mad = np.median(np.abs(residual[train_times] - residual_center), axis=0)
    robust_scale = 1.4826 * mad
    # Constant sensors remain numerically stable without inventing variance.
    z = residual / (robust_scale[None] + EPS)
    if threshold_mode == 'fixed':
        thresholds = np.full(n_sensors, float(tau_z))
    elif threshold_mode == 'quantile':
        thresholds = np.quantile(z[train_times], quantile, axis=0)
    else:
        raise ValueError(f'未知阈值模式: {threshold_mode}')
    return dict(
        baseline=baseline, residual=residual, z=z,
        context_baseline=context_baseline, residual_center=residual_center,
        mad=mad, robust_scale=robust_scale, thresholds=thresholds,
        train_times=train_times)


def persistence_filter(exceedance, length=3, minimum=3):
    """Implement sum_{tau=t}^{t+L-1} I[z>tau] >= k exactly."""
    exceedance = np.asarray(exceedance, dtype=bool)
    if length < 1 or minimum < 1 or minimum > length:
        raise ValueError('必须满足 1 <= persistence_k <= persistence_l。')
    T = exceedance.shape[0]
    output = np.zeros_like(exceedance)
    if T < length:
        return output
    cumulative = np.concatenate(
        [np.zeros((1, exceedance.shape[1]), dtype=np.int64),
         np.cumsum(exceedance, axis=0, dtype=np.int64)], axis=0)
    window_counts = cumulative[length:] - cumulative[:-length]
    output[:T - length + 1] = window_counts >= minimum
    return output


def natural_event_labels(flow, train_times, cfg):
    stats = train_context_statistics(
        flow, train_times, cfg.natural_threshold, cfg.tau_z,
        cfg.event_quantile, cfg.slots_per_day)
    exceedance = stats['z'] > stats['thresholds'][None]
    labels = persistence_filter(exceedance, cfg.persistence_l, cfg.persistence_k)
    return labels, stats


def graph_distances_from_ego(ego):
    """Unweighted all-pairs shortest paths over the PEMS ego-neighbor graph."""
    ego = np.asarray(ego, dtype=np.int64)
    n = ego.shape[0]
    neighbors = [set() for _ in range(n)]
    for center, row in enumerate(ego):
        for node in row:
            if node != center:
                neighbors[center].add(int(node))
                neighbors[int(node)].add(center)
    distances = np.full((n, n), np.inf, dtype=np.float32)
    for source in range(n):
        distances[source, source] = 0
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for neighbor in neighbors[node]:
                if not np.isfinite(distances[source, neighbor]):
                    distances[source, neighbor] = distances[source, node] + 1
                    queue.append(neighbor)
    return distances


def sample_event_mask(labels, samples, horizon=1):
    """Map sensor-time labels to forecasting samples (current model predicts one sensor)."""
    centers, times = samples
    result = np.zeros(len(centers), dtype=bool)
    for step in range(horizon):
        target = np.minimum(times + step, labels.shape[0] - 1)
        result |= labels[target, centers]
    return result


def inject_synthetic_events(flow, robust_scale, split_samples, distances, cfg,
                            sensor_ids=None):
    """Inject reproducible Gaussian-in-time, graph-decayed surges per split."""
    rng = np.random.default_rng(cfg.event_seed)
    injected = np.asarray(flow, dtype=np.float64).copy()
    labels = np.zeros_like(injected, dtype=bool)
    events = []
    half_left = (cfg.event_duration - 1) // 2
    offsets = np.arange(cfg.event_duration) - half_left
    sigma_t = max(cfg.event_duration / 4., .5)
    temporal = np.exp(-(offsets.astype(float) ** 2) / (2 * sigma_t ** 2))

    for split_name in ('train', 'val', 'test'):
        centers, times = split_samples[split_name]
        candidates = rng.permutation(len(centers))
        target_count = int(np.ceil(cfg.event_ratio * len(centers)))
        used = 0
        for candidate in candidates:
            if sample_event_mask(labels, (centers, times), cfg.event_horizon).sum() >= target_count:
                break
            center_sensor, center_time = int(centers[candidate]), int(times[candidate])
            distance = distances[center_sensor]
            spatial = np.exp(-distance / cfg.spatial_lambda)
            spatial[(~np.isfinite(distance)) | (distance > cfg.event_max_hops)] = 0.
            valid_times = center_time + offsets
            valid = (valid_times >= 0) & (valid_times < injected.shape[0])
            valid_times = valid_times[valid]
            time_profile = temporal[valid]
            strength = cfg.event_severity * time_profile[:, None] * spatial[None]
            injected[valid_times] += strength * robust_scale[None]
            event_cells = strength >= cfg.event_label_strength
            labels[valid_times] |= event_cells
            affected = np.where(event_cells.any(axis=0))[0]
            center_sensor_id = (str(sensor_ids[center_sensor])
                                if sensor_ids is not None else str(center_sensor))
            affected_sensor_ids = ([str(sensor_ids[index]) for index in affected]
                                   if sensor_ids is not None else
                                   [str(index) for index in affected])
            events.append(dict(
                event_id=len(events), split=split_name, center_sensor=center_sensor,
                center_sensor_id=center_sensor_id,
                center_time=center_time, start_time=int(valid_times.min()),
                end_time=int(valid_times.max()), duration=cfg.event_duration,
                severity=cfg.event_severity, spatial_lambda=cfg.spatial_lambda,
                affected_sensors=affected.tolist(),
                affected_sensor_ids=affected_sensor_ids))
            used += 1
        achieved = float(sample_event_mask(
            labels, (centers, times), cfg.event_horizon).mean())
        events.append(dict(split_summary=split_name, requested_ratio=cfg.event_ratio,
                           achieved_ratio=achieved, injected_centers=used))
    return injected, labels, events


def classify_forecasting_events(labels, samples, input_steps, horizon=1):
    """Classify samples by event visibility in input and forecast windows."""
    centers, times = samples
    input_has_event = np.zeros(len(centers), dtype=bool)
    future_has_event = np.zeros(len(centers), dtype=bool)
    for offset in range(1, input_steps + 1):
        input_has_event |= labels[np.maximum(times - offset, 0), centers]
    for offset in range(horizon):
        future_has_event |= labels[
            np.minimum(times + offset, labels.shape[0] - 1), centers]
    onset = ~input_has_event & future_has_event
    continuation = input_has_event & future_has_event
    return dict(
        input_has_event=input_has_event,
        future_has_event=future_has_event,
        normal=~future_has_event, onset=onset, continuation=continuation)


def inject_predictable_synthetic_events(flow, robust_scale, split_samples,
                                        distances, input_steps, cfg,
                                        sensor_ids=None):
    """Inject events whose rising stage is observable before the target."""
    if cfg.event_precursor_steps > input_steps:
        raise ValueError('--event_precursor_steps 不能超过模型输入窗口长度。')
    if (cfg.event_type_mode != 'onset' and
            cfg.event_duration <= cfg.event_precursor_steps):
        raise ValueError('continuation 事件要求 event_duration > '
                         'event_precursor_steps。')
    if cfg.event_severity <= cfg.event_label_strength:
        raise ValueError('可预测事件要求 event_severity > event_label_strength。')

    rng = np.random.default_rng(cfg.event_seed)
    injected = np.asarray(flow, dtype=np.float64).copy()
    labels = np.zeros_like(injected, dtype=bool)
    owner = np.full(labels.shape, -1, dtype=np.int64)
    events = []
    min_sigma = (cfg.event_precursor_steps /
                 np.sqrt(2 * np.log(
                     cfg.event_severity / cfg.event_label_strength)))
    sigma_t = max(cfg.event_duration / 4., min_sigma * 1.001)

    for split_name in ('train', 'val', 'test'):
        centers, times = split_samples[split_name]
        candidates = rng.permutation(len(centers))
        target_count = int(np.ceil(cfg.event_ratio * len(centers)))
        target_continuation = int(round(
            cfg.continuation_ratio * target_count))
        injected_centers = 0
        state = classify_forecasting_events(
            labels, (centers, times), input_steps, cfg.event_horizon)
        future_seen = state['future_has_event'].copy()
        continuation_seen = state['continuation'].copy()
        event_count = int(future_seen.sum())
        continuation_count = int(continuation_seen.sum())
        sample_lookup = {
            (int(target_time), int(sensor)): index
            for index, (sensor, target_time) in enumerate(
                zip(centers, times))}
        for candidate in candidates:
            if event_count >= target_count:
                break
            if future_seen[candidate]:
                continue

            center_sensor = int(centers[candidate])
            target_time = int(times[candidate])
            if cfg.event_type_mode == 'continuation':
                requested_type = 'continuation'
            elif cfg.event_type_mode == 'onset':
                requested_type = 'onset'
            else:
                requested_type = ('continuation'
                                  if continuation_count < target_continuation
                                  else 'onset')
            precursor = (cfg.event_precursor_steps
                         if requested_type == 'continuation' else 0)
            start_time = target_time - precursor
            peak_time = target_time
            end_time = start_time + cfg.event_duration - 1
            event_times = np.arange(start_time, end_time + 1)
            event_times = event_times[
                (event_times >= 0) & (event_times < injected.shape[0])]
            if not len(event_times):
                continue
            temporal = np.exp(
                -((event_times - peak_time).astype(float) ** 2) /
                (2 * sigma_t ** 2))
            distance = distances[center_sensor]
            spatial = np.exp(-distance / cfg.spatial_lambda)
            spatial[(~np.isfinite(distance)) |
                    (distance > cfg.event_max_hops)] = 0.
            spatial[np.asarray(robust_scale) <= EPS] = 0.
            strength = (cfg.event_severity * temporal[:, None] *
                        spatial[None])
            event_cells = strength >= cfg.event_label_strength
            if requested_type == 'continuation':
                precursor_counts = event_cells[
                    event_times < target_time].sum(axis=0)
                future_visible = event_cells[
                    event_times >= target_time].any(axis=0)
                predictable_sensor = (
                    (precursor_counts >= cfg.event_min_precursor_steps) &
                    future_visible)
                event_cells[:, ~predictable_sensor] = False
                strength[:, ~predictable_sensor] = 0.
                visible = precursor_counts[center_sensor]
                if visible < cfg.event_min_precursor_steps:
                    continue
            elif labels[max(0, target_time - input_steps):target_time,
                        center_sensor].any():
                continue

            event_id = len([item for item in events
                            if isinstance(item.get('event_id'), int)])
            injected[event_times] += strength * robust_scale[None]
            labels[event_times] |= event_cells
            owner_slice = owner[event_times]
            owner_slice[event_cells] = event_id
            owner[event_times] = owner_slice
            affected = np.where(event_cells.any(axis=0))[0]
            for time_offset, event_time in enumerate(event_times):
                for sensor in np.where(event_cells[time_offset])[0]:
                    sample_index = sample_lookup.get(
                        (int(event_time), int(sensor)))
                    if sample_index is None:
                        continue
                    if not future_seen[sample_index]:
                        event_count += 1
                    future_seen[sample_index] = True
                    has_precursor = labels[
                        max(0, int(event_time) - input_steps):int(event_time),
                        int(sensor)].any()
                    if has_precursor and not continuation_seen[sample_index]:
                        continuation_seen[sample_index] = True
                        continuation_count += 1
            center_sensor_id = (str(sensor_ids[center_sensor])
                                if sensor_ids is not None
                                else str(center_sensor))
            affected_ids = ([str(sensor_ids[index]) for index in affected]
                            if sensor_ids is not None
                            else [str(index) for index in affected])
            events.append(dict(
                event_id=event_id, split=split_name,
                requested_event_type=requested_type,
                center_sensor=center_sensor,
                center_sensor_id=center_sensor_id,
                event_start=int(event_times.min()),
                event_peak=peak_time, event_end=int(event_times.max()),
                event_duration=cfg.event_duration,
                event_severity=cfg.event_severity,
                precursor_steps=precursor, sigma_t=float(sigma_t),
                spatial_lambda=cfg.spatial_lambda,
                affected_sensors=';'.join(map(str, affected.tolist())),
                affected_sensor_ids=';'.join(affected_ids)))
            injected_centers += 1

        state = classify_forecasting_events(
            labels, (centers, times), input_steps, cfg.event_horizon)
        event_count = int(state['future_has_event'].sum())
        continuation_count = int(state['continuation'].sum())
        events.append(dict(
            event_id=f'{split_name}_summary', split=split_name,
            requested_event_type='summary', center_sensor='',
            center_sensor_id='', event_start='', event_peak='',
            event_end='', event_duration=cfg.event_duration,
            event_severity=cfg.event_severity, precursor_steps='',
            sigma_t=float(sigma_t), spatial_lambda=cfg.spatial_lambda,
            affected_sensors='', affected_sensor_ids='',
            requested_ratio=cfg.event_ratio,
            achieved_ratio=(event_count / len(centers)
                            if len(centers) else 0.),
            continuation_ratio=(continuation_count / event_count
                                if event_count else 0.),
            injected_centers=injected_centers))
    return injected, labels, events, owner


def forecasting_event_metadata(labels, owner, samples_by_split, input_steps,
                               horizon, events):
    """Build reproducible onset/continuation metadata for every sample."""
    event_by_id = {
        event['event_id']: event for event in events
        if isinstance(event.get('event_id'), int)}
    rows, masks, diagnostics = [], {}, []
    global_sample_id = 0
    for split_name in ('train', 'val', 'test'):
        centers, times = samples_by_split[split_name]
        state = classify_forecasting_events(
            labels, (centers, times), input_steps, horizon)
        masks[split_name] = state
        for local_id, (center, target_time) in enumerate(zip(centers, times)):
            event_type = ('continuation' if state['continuation'][local_id]
                          else 'onset' if state['onset'][local_id]
                          else 'normal')
            event_id = -1
            if state['future_has_event'][local_id]:
                for offset in range(horizon):
                    event_id = int(owner[
                        min(int(target_time) + offset, owner.shape[0] - 1),
                        int(center)])
                    if event_id >= 0:
                        break
            event = event_by_id.get(event_id, {})
            rows.append(dict(
                sample_id=global_sample_id, split=split_name,
                split_sample_id=local_id, center_sensor=int(center),
                target_time=int(target_time),
                input_has_event=int(state['input_has_event'][local_id]),
                future_has_event=int(state['future_has_event'][local_id]),
                event_type=event_type,
                event_id=event_id if event_id >= 0 else '',
                event_center_sensor=event.get('center_sensor', ''),
                event_start=event.get('event_start', ''),
                event_peak=event.get('event_peak', ''),
                event_end=event.get('event_end', ''),
                event_severity=event.get('event_severity', '')))
            global_sample_id += 1
        normal = int(state['normal'].sum())
        onset = int(state['onset'].sum())
        continuation = int(state['continuation'].sum())
        event_count = onset + continuation
        diagnostics.append(dict(
            split=split_name, n_samples=len(centers), n_normal=normal,
            n_onset=onset, n_continuation=continuation,
            n_event=event_count,
            event_prevalence=(event_count / len(centers)
                              if len(centers) else 0.),
            continuation_ratio=(continuation / event_count
                                if event_count else 0.)))
    return rows, masks, diagnostics


def _round_robin(indices, clients, rng):
    indices = np.asarray(indices, dtype=np.int64).copy()
    rng.shuffle(indices)
    output = {int(client): [] for client in clients}
    for offset, index in enumerate(indices):
        output[int(clients[offset % len(clients)])].append(int(index))
    return output


def event_heterogeneous_partition(original_clients, event_mask, mode, rng,
                                  rich_fraction=.2, concentration=None,
                                  conflict_large=10000, conflict_small=2000,
                                  conflict_events=300):
    """Redistribute event samples while retaining original normal ownership."""
    n_clients = len(original_clients)
    all_indices = np.concatenate(original_clients)
    if len(np.unique(all_indices)) != len(all_indices):
        raise ValueError('原客户端分区包含重复训练样本，无法安全重分配。')
    event_indices = all_indices[event_mask[all_indices]]
    normal_indices = all_indices[~event_mask[all_indices]]
    clients = [np.asarray(client[~event_mask[client]], dtype=np.int64).tolist()
               for client in original_clients]
    rich_count = max(1, int(round(rich_fraction * n_clients)))
    if mode in ('moderate', 'severe'):
        rich_count = min(rich_count, n_clients - 1)
    rich_clients = np.sort(rng.choice(n_clients, rich_count, replace=False))

    if mode == 'original':
        return [np.asarray(client, dtype=np.int64) for client in original_clients], rich_clients
    if mode == 'conflict':
        if n_clients < 2:
            raise ValueError('quantity-conflict 至少需要两个客户端。')
        shuffled_event = event_indices.copy(); rng.shuffle(shuffled_event)
        shuffled_normal = normal_indices.copy(); rng.shuffle(shuffled_normal)
        small_event_count = min(conflict_events, len(shuffled_event), conflict_small)
        small_normal_count = min(conflict_small - small_event_count, len(shuffled_normal))
        small = np.r_[shuffled_event[:small_event_count], shuffled_normal[:small_normal_count]]
        remaining_event = shuffled_event[small_event_count:]
        remaining_normal = shuffled_normal[small_normal_count:]
        large_count = min(conflict_large, len(remaining_normal))
        large = remaining_normal[:large_count]
        leftovers = np.r_[remaining_event, remaining_normal[large_count:]]
        result = [large.tolist(), small.tolist()] + [[] for _ in range(n_clients - 2)]
        if n_clients > 2:
            assigned = _round_robin(leftovers, np.arange(2, n_clients), rng)
            for client, values in assigned.items():
                result[client].extend(values)
        else:
            result[0].extend(leftovers.tolist())
        output = [np.asarray(values, dtype=np.int64) for values in result]
        recovered = np.concatenate(output)
        if len(recovered) != len(all_indices) or not np.array_equal(
                np.sort(recovered), np.sort(all_indices)):
            raise AssertionError('数量—价值冲突分区没有保持训练样本的一一对应关系。')
        return output, np.array([1])

    if mode == 'iid':
        recipients = np.arange(n_clients)
        assigned = _round_robin(event_indices, recipients, rng)
    else:
        if concentration is None:
            concentration = .5 if mode == 'moderate' else .8
        ordinary = np.setdiff1d(np.arange(n_clients), rich_clients)
        shuffled = event_indices.copy(); rng.shuffle(shuffled)
        n_rich_events = int(round(concentration * len(shuffled)))
        assigned = _round_robin(shuffled[:n_rich_events], rich_clients, rng)
        ordinary_assigned = _round_robin(shuffled[n_rich_events:], ordinary, rng)
        assigned.update(ordinary_assigned)
    for client, values in assigned.items():
        clients[client].extend(values)
    output = [np.asarray(sorted(values), dtype=np.int64) for values in clients]
    recovered = np.concatenate(output)
    if len(recovered) != len(all_indices) or not np.array_equal(
            np.sort(recovered), np.sort(all_indices)):
        raise AssertionError('事件异质分区没有保持训练样本的一一对应关系。')
    return output, rich_clients


def client_statistics(clients, event_mask, rich_clients):
    rich = set(map(int, rich_clients))
    rows = []
    for client_id, indices in enumerate(clients):
        count = int(len(indices))
        event_count = int(event_mask[indices].sum()) if count else 0
        rows.append(dict(
            client_id=client_id, num_samples=count,
            num_event_samples=event_count,
            event_ratio=event_count / count if count else 0.,
            event_rich_client=client_id in rich))
    return rows


def prepare_rare_event_data(data, cfg):
    """Mutate only the freshly loaded GraphData instance and save new artifacts."""
    source_path, source_arrays, raw_flow = load_raw_pems03(cfg.data_dir)
    train_target_times = np.unique(data.S['train'][1])
    statistics_fit_times = np.arange(int(train_target_times.max()) + 1)
    natural_labels, stats = natural_event_labels(
        raw_flow, statistics_fit_times, cfg)
    event_metadata = []
    working_flow = raw_flow
    event_owner = np.full(raw_flow.shape, -1, dtype=np.int64)
    if cfg.event_source == 'natural':
        labels = natural_labels
    else:
        distances = graph_distances_from_ego(data.ego.detach().cpu().numpy())
        sensor_ids_path = Path(cfg.data_dir) / 'PEMS03.txt'
        sensor_ids = None
        if sensor_ids_path.is_file():
            with sensor_ids_path.open('r', encoding='utf-8-sig') as handle:
                sensor_ids = [line.strip().split(',')[0] for line in handle if line.strip()]
            if len(sensor_ids) != raw_flow.shape[1]:
                raise ValueError(
                    f'{sensor_ids_path} 含 {len(sensor_ids)} 个ID，但数据含 '
                    f'{raw_flow.shape[1]} 个传感器。')
        if cfg.event_predictable:
            working_flow, labels, event_metadata, event_owner = (
                inject_predictable_synthetic_events(
                    raw_flow, stats['robust_scale'], data.S, distances,
                    data.w, cfg, sensor_ids))
        else:
            working_flow, labels, event_metadata = inject_synthetic_events(
                raw_flow, stats['robust_scale'], data.S, distances, cfg,
                sensor_ids)
        if cfg.synthetic_include_natural:
            labels = labels | natural_labels

    sample_metadata, event_type_masks, predictability_diagnostics = (
        forecasting_event_metadata(
            labels, event_owner, data.S, data.w, cfg.event_horizon,
            event_metadata))

    # Recreate GraphData's train-only min-max normalization after injection.
    train_min = working_flow[train_target_times].min(axis=0)
    train_max = working_flow[train_target_times].max(axis=0)
    normalized = (working_flow - train_min) / (train_max - train_min + EPS)
    data.flow = torch.as_tensor(normalized, dtype=torch.float32, device=data.flow.device)
    data.feats = data.feats.clone()
    data.feats[..., 0] = data.flow
    data.surge = torch.as_tensor(labels, dtype=torch.float32, device=data.flow.device)

    train_sample_events = sample_event_mask(labels, data.S['train'], cfg.event_horizon)
    partition_rng = np.random.default_rng(cfg.partition_seed + 1000003)
    concentration = cfg.event_concentration
    if concentration < 0:
        concentration = None
    data.clients, rich_clients = event_heterogeneous_partition(
        data.clients, train_sample_events, cfg.event_partition, partition_rng,
        cfg.event_rich_frac, concentration, cfg.conflict_large_samples,
        cfg.conflict_small_samples, cfg.conflict_small_events)

    # GraphData samples predict one central sensor at one target time.
    val_centers, val_times = data.S['val']
    val_event = sample_event_mask(labels, data.S['val'], cfg.event_horizon)
    data.val_pos = data.val_member & val_event[:, None]
    prevalence = max(float(train_sample_events.mean()), 1e-6)
    data.pos_weight = torch.tensor((1 - prevalence) / prevalence, device=data.flow.device)

    stats_rows = client_statistics(data.clients, train_sample_events, rich_clients)
    total_client_events = sum(row['num_event_samples'] for row in stats_rows)
    rich_set = set(map(int, rich_clients))
    rich_client_events = sum(
        row['num_event_samples'] for row in stats_rows
        if row['client_id'] in rich_set)
    achieved_concentration = (rich_client_events / total_client_events
                              if total_client_events else 0.)
    train_centers, train_targets = data.S['train']
    missing_time = raw_flow.sum(axis=1) == 0
    missing_window = np.asarray([
        missing_time[max(0, target - data.w):target + 1].any()
        for target in range(raw_flow.shape[0])])
    train_mean = raw_flow[train_target_times].mean(axis=0)
    train_std = raw_flow[train_target_times].std(axis=0) + EPS
    outlier_z = np.abs(raw_flow - train_mean[None]) / train_std[None]
    summaries, qualities = [], []
    for row, indices in zip(stats_rows, data.clients):
        if len(indices):
            values = normalized[train_targets[indices], train_centers[indices]]
            histogram = np.histogram(np.clip(values, 0, 1), 8, (0, 1))[0] / len(values)
            summaries.append(np.r_[values.mean(), values.std(), row['event_ratio'], histogram])
            qualities.append([
                missing_window[train_targets[indices]].mean(),
                (outlier_z[train_targets[indices], train_centers[indices]] > 3).mean(),
                0.])
        else:
            summaries.append(np.zeros(11, dtype=float))
            qualities.append(np.zeros(3, dtype=float))
    data.summary = np.asarray(summaries)
    data.quality = np.asarray(qualities)

    fingerprint = config_fingerprint(cfg)
    root = Path(cfg.artifact_dir) / fingerprint
    if cfg.save_event_artifacts:
        label_dir = root / 'data' / 'PEMS03' / 'rare_event'
        label_dir.mkdir(parents=True, exist_ok=True)
        np.save(label_dir / f'{cfg.event_source}_event_labels.npy', labels)
        np.savez_compressed(
            label_dir / 'forecast_sample_labels.npz',
            train=train_sample_events,
            val=val_event,
            test=sample_event_mask(labels, data.S['test'], cfg.event_horizon))
        if cfg.event_source == 'synthetic':
            synthetic_dir = (root / 'data' / 'PEMS03' / 'synthetic' /
                             f'ratio_{int(round(cfg.event_ratio * 1000)):03d}' /
                             f'alpha_{cfg.event_severity:g}' /
                             f'seed_{cfg.event_seed}')
            synthetic_dir.mkdir(parents=True, exist_ok=True)
            saved_arrays = dict(source_arrays)
            saved_arrays['data'] = saved_arrays['data'].copy()
            saved_arrays['data'][..., 0] = working_flow.astype(saved_arrays['data'].dtype)
            saved_arrays['event_labels'] = labels.astype(np.uint8)
            np.savez_compressed(synthetic_dir / 'PEMS03.npz', **saved_arrays)
        _write_json(root / 'partitions' / f'event_{cfg.event_partition}.json', {
            'source_dataset': str(source_path), 'fingerprint': fingerprint,
            'event_rich_clients': rich_clients.tolist(),
            'clients': [indices.tolist() for indices in data.clients]})
        _write_json(root / 'metadata' / 'event_metadata.json', {
            'fingerprint': fingerprint, 'event_source': cfg.event_source,
            'events': event_metadata,
            'natural_event_count': int(natural_labels.sum()),
            'final_event_count': int(labels.sum()),
            'event_concentration_achieved': achieved_concentration})
        _write_json(root / 'metadata' / 'sensor_statistics.json', {
            'mad': stats['mad'], 'robust_scale': stats['robust_scale'],
            'thresholds': stats['thresholds'],
            'statistics_fit_times': statistics_fit_times,
            'normalization_fit_times': train_target_times})
        _write_json(root / 'metadata' / 'client_event_statistics.json', stats_rows)
        _write_csv(root / 'event_metadata.csv', event_metadata)
        _write_csv(root / 'forecasting_event_labels.csv', sample_metadata)
        _write_csv(root / 'continuation_event_samples.csv', [
            row for row in sample_metadata
            if row['event_type'] == 'continuation'])
        _write_csv(root / 'onset_event_samples.csv', [
            row for row in sample_metadata if row['event_type'] == 'onset'])
        _write_csv(root / 'event_predictability_diagnostics.csv',
                   predictability_diagnostics)

    data.rare_event_labels = torch.as_tensor(labels, dtype=torch.bool, device=data.flow.device)
    data.rare_event_sample_labels = {
        split: sample_event_mask(labels, data.S[split], cfg.event_horizon)
        for split in ('train', 'val', 'test')}
    data.event_type_masks = event_type_masks
    data.event_metadata = event_metadata
    data.event_sample_metadata = sample_metadata
    data.event_predictability_diagnostics = predictability_diagnostics
    data.event_client_statistics = stats_rows
    data.event_rich_clients = rich_clients
    data.event_concentration_achieved = achieved_concentration
    data.event_artifact_root = str(root)
    return data
