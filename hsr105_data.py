"""HSR-105 (Chengdu East, 2023-01-01..2024-12-31) data for the existing GraphData / STGCN pipeline.

NEW module on purpose: data.py / fl.py / config.py / models.py are hashed by the accepted PEMS03 protocol
(run_rare_event_baseline_comparison.SOURCE_FILES) and must not change. HSR105Data subclasses the existing
GraphData and only replaces its `_hsr` loader; everything downstream (ego subgraphs, adjacency
normalization, surge labels, station-group clients, quality/summary vectors, get/loss/flip/metrics) is the
existing GraphData code.

Changes relative to GraphData._hsr (all required by the HSR-105 task, everything else preserved):
  * flow file: data/ChengduEast_daily_2023_2024_calendar_synthetic.csv (731 days x 105 stations);
    node count is derived from the data (no 108 anywhere);
  * split: CHRONOLOGICAL 70/15/15 over target days (the old loader permuted target days at random);
    ratios, history window w = 7 and next-day horizon are unchanged;
  * graph: the provided proxy graph data/ChengduEast_adj_corr_top4.csv (observed 2023-01-01..03-31 only)
    instead of recomputing correlations; it is RAW (self-loop 1, symmetrized top-4) because GraphData
    normalizes every ego subgraph itself (D^-1/2 (A+I) D^-1/2) -> the *_norm.csv file is NOT used;
  * calendar: chunyun / holiday flags from data/ChengduEast_daily_2023_2024_metadata.csv
    (is_spring_transport / is_holiday) instead of the hard-coded 2023-only date lists; same 4 features
    [sin dow, cos dow, spring transport, holiday] and the same scenario rule;
  * weather: WEATHER_FEATURES from data/ChengduEast_weather_daily_2023_2024.csv, min-max normalized with
    TRAIN target days only, broadcast to all nodes as extra input channels (GraphData concatenates the
    regional `cal` matrix to every node); never part of the targets.
Flow normalization (train-only min-max), the missing-day rule (all-zero day -> NaN -> linear interpolation),
the surge definition (0.5, 0.1) and MAE in normalized space are the existing GraphData behaviour.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from data import GraphData

FILES = dict(flow='ChengduEast_daily_2023_2024_calendar_synthetic.csv',
             metadata='ChengduEast_daily_2023_2024_metadata.csv',
             weather='ChengduEast_weather_daily_2023_2024.csv',
             adjacency='ChengduEast_adj_corr_top4.csv',
             adjacency_norm='ChengduEast_adj_corr_top4_norm.csv',
             station_order='ChengduEast_station_order.csv')
START, END, N_DAYS, N_NODES = '2023-01-01', '2024-12-31', 731, 105
WINDOW, SPLIT = 7, (0.70, 0.15, 0.15)          # existing GraphData._hsr values (w = 7, 70/15/15)
SURGE = (0.5, 0.1)                             # existing GraphData._hsr surge rule
WEATHER_FEATURES = ('temperature_2m_mean', 'temperature_2m_max', 'temperature_2m_min', 'relative_humidity_2m_mean',
                    'precipitation_sum', 'rain_sum', 'precipitation_hours', 'wind_speed_10m_mean',
                    'wind_speed_10m_max', 'wind_gusts_10m_max', 'shortwave_radiation_sum')
WIND_DIRECTION = 'wind_direction_10m_dominant'  # circular (degrees) -> sin/cos channels
GRAPH_SOURCE_END = '2023-03-31'


def paths(data_dir):
    return {k: Path(data_dir) / v for k, v in FILES.items()}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(data_dir='data'):
    """Critical checks fail loudly (ValueError listing every failure); returns a report dict."""
    p, fail, info = paths(data_dir), [], {}
    missing = [str(v) for v in p.values() if not v.is_file()]
    if missing:
        raise ValueError(f'HSR-105 files missing: {missing}')
    flow = pd.read_csv(p['flow'])
    weather = pd.read_csv(p['weather'])
    meta = pd.read_csv(p['metadata'])
    order = pd.read_csv(p['station_order'])
    adj = pd.read_csv(p['adjacency'], index_col=0)
    adjn = pd.read_csv(p['adjacency_norm'], index_col=0)
    expected = pd.date_range(START, END, freq='D')
    for name, df in (('flow', flow), ('weather', weather), ('metadata', meta)):
        d = pd.to_datetime(df['date'], errors='coerce')
        info[f'{name}_rows'] = len(df)
        info[f'{name}_range'] = f'{d.min().date()}..{d.max().date()}'
        if d.isna().any():
            fail.append(f'{name}: unparsable dates')
        if d.duplicated().any():
            fail.append(f'{name}: duplicate dates {d[d.duplicated()].dt.date.tolist()[:5]}')
        exact = len(df) == N_DAYS and bool((d.values == expected.values).all())
        if not exact:
            gaps = sorted(set(expected.date) - set(d.dt.date))
            fail.append(f'{name}: dates are not exactly {START}..{END} daily ({len(df)} rows, missing {gaps[:5]})')
    for name, df in (('weather', weather), ('metadata', meta)):
        aligned = len(df) == len(flow) and bool((df['date'].values == flow['date'].values).all())
        if not aligned:
            fail.append(f'flow/{name} dates not aligned row by row')
    stations = list(flow.columns[1:])
    info['nodes'] = len(stations)
    if len(stations) != N_NODES:
        fail.append(f'flow has {len(stations)} station columns, expected {N_NODES}')
    if len(set(stations)) != len(stations):
        fail.append('duplicate station names in flow header')
    info['station_order_len'] = len(order)
    if order['station'].tolist() != stations:
        fail.append('station_order.csv differs from flow column order')
    if order['node_id'].tolist() != list(range(len(order))):
        fail.append('station_order node_id is not 0..N-1')
    X = flow.iloc[:, 1:].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    info['flow_nan'], info['flow_inf'] = int(np.isnan(X).sum()), int(np.isinf(X).sum())
    info['flow_negative'] = int((X < 0).sum())
    info['flow_all_zero_days'] = flow['date'][np.nansum(X, 1) == 0].tolist()
    if info['flow_nan'] or info['flow_inf'] or info['flow_negative']:
        fail.append(f"flow NaN/Inf/negative: {info['flow_nan']}/{info['flow_inf']}/{info['flow_negative']}")
    wcols = list(WEATHER_FEATURES) + [WIND_DIRECTION]
    absent = [c for c in wcols if c not in weather.columns]
    if absent:
        fail.append(f'weather columns missing: {absent}')
    else:
        W = weather[wcols].apply(pd.to_numeric, errors='coerce')
        info['weather_missing'] = {c: int(v) for c, v in W.isna().sum().items() if v}
        info['weather_inf'] = int(np.isinf(W.to_numpy(float)).sum())
        if info['weather_missing'] or info['weather_inf']:
            fail.append(f"weather missing/Inf: {info['weather_missing']} / {info['weather_inf']}")
    info['weather_source'] = sorted(weather['weather_source'].dropna().unique().tolist()) if 'weather_source' in weather else []
    info['metadata_source_type'] = meta['source_type'].value_counts().to_dict()
    for name, a in (('adjacency', adj), ('adjacency_norm', adjn)):
        A = a.to_numpy(float)
        info[f'{name}_shape'] = list(A.shape)
        if A.shape != (N_NODES, N_NODES):
            fail.append(f'{name} shape {A.shape}, expected ({N_NODES}, {N_NODES})')
            continue
        if a.index.tolist() != stations or a.columns.tolist() != stations:
            fail.append(f'{name} row/column labels differ from the station order')
        if not np.isfinite(A).all():
            fail.append(f'{name} has NaN/Inf')
        info[f'{name}_symmetric'] = bool(np.allclose(A, A.T, atol=1e-8))
        if not info[f'{name}_symmetric']:
            fail.append(f'{name} is not symmetric')
        info[f'{name}_diagonal'] = sorted(set(np.round(np.diag(A), 8).tolist()))[:5]
        info[f'{name}_min'] = float(A.min())
        info[f'{name}_offdiag_nonzero_per_row'] = [int(v) for v in np.percentile(((A - np.diag(np.diag(A))) > 0).sum(1),
                                                                                 (0, 50, 100))]
    if 'adjacency_diagonal' in info and info['adjacency_diagonal'] != [1.0]:
        fail.append(f"raw adjacency diagonal is {info['adjacency_diagonal']} (expected self-loop 1)")
    if info.get('adjacency_min', 0) < 0:
        fail.append('raw adjacency has negative weights')
    info['sha256'] = {k: sha256(v) for k, v in p.items()}
    info['passed'] = not fail
    if fail:
        raise ValueError('HSR-105 validation FAILED:\n  - ' + '\n  - '.join(fail))
    return info


def chronological_split(T, w=WINDOW, ratios=SPLIT):
    ts = np.arange(w, T)                       # target days (a full w-day history exists)
    a, b = int(ratios[0] * len(ts)), int((ratios[0] + ratios[1]) * len(ts))
    return dict(train=ts[:a], val=ts[a:b], test=ts[b:])


def load(data_dir='data'):
    """Raw arrays for HSR105Data; inputs are validated first."""
    validate(data_dir)
    p = paths(data_dir)
    df = pd.read_csv(p['flow'], parse_dates=['date'])
    stations = list(df.columns[1:])
    X = df.iloc[:, 1:].astype(float)
    miss = (X.sum(axis=1) == 0).values                 # existing rule: all-zero day = missing day
    X[miss] = np.nan
    X = X.interpolate(limit_direction='both').fillna(0).values
    T = len(X)
    split = chronological_split(T)
    tr = split['train']
    meta = pd.read_csv(p['metadata'], parse_dates=['date'])
    dow = df['date'].dt.dayofweek.values
    chunyun = meta['is_spring_transport'].astype(bool).values
    holiday = meta['is_holiday'].astype(bool).values
    cal = np.stack([np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7), chunyun, holiday], 1)
    scen = np.where(chunyun | holiday, 2, (dow >= 5).astype(int))
    wdf = pd.read_csv(p['weather'], parse_dates=['date'])
    W = wdf[list(WEATHER_FEATURES)].astype(float).values
    lo, hi = W[tr].min(0), W[tr].max(0)                # TRAIN target days only
    Wn = (W - lo) / (hi - lo + 1e-9)
    rad = np.deg2rad(wdf[WIND_DIRECTION].astype(float).values)
    weather = np.concatenate([Wn, np.sin(rad)[:, None], np.cos(rad)[:, None]], 1)
    adj = pd.read_csv(p['adjacency'], index_col=0)
    A = adj.loc[stations, stations].to_numpy(float)    # raw proxy graph; GraphData normalizes ego subgraphs
    features = ['sin_dow', 'cos_dow', 'is_spring_transport', 'is_holiday', *WEATHER_FEATURES,
                f'sin({WIND_DIRECTION})', f'cos({WIND_DIRECTION})']
    return dict(X=X, miss=miss, cal=np.concatenate([cal, weather], 1).astype(float), scen=scen, A=A, split=split,
                stations=stations, dates=df['date'].dt.strftime('%Y-%m-%d').tolist(), regional_features=features,
                weather_train_min=lo.tolist(), weather_train_max=hi.tolist())


class HSR105Data(GraphData):
    """GraphData with the HSR-105 loader (cfg.dataset must be 'hsr')."""

    def __init__(s, cfg, rng, k=4):
        if cfg.dataset != 'hsr':
            raise ValueError('HSR105Data requires cfg.dataset == "hsr"')
        s.raw = load(cfg.data_dir)
        super().__init__(cfg, rng, k)
        X, tr = s.raw['X'], s.raw['split']['train']
        s.flow_min, s.flow_max = X[tr].min(0), X[tr].max(0)   # same statistics GraphData used (for reporting)
        s.num_nodes = X.shape[1]

    def _hsr(s, cfg, rng):                                    # replaces GraphData._hsr (instance call s._hsr(cfg, rng))
        r = s.raw
        return r['X'], r['miss'], r['cal'], r['scen'], r['A'], WINDOW, r['split'], SURGE
