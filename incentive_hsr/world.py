"""HSR-105 world for the PEMS03 rare-event pipeline (CalibratedRareEventFL / controlled_contribution / incentive_v3).

Nothing existing is modified. For the duration of `hsr_world()` three module-level names are swapped and restored
in `finally` (the same pattern as sample_dp_privacy.world):
  rare_event_experiment.load_data        -> HSR105Data (hsr105_data.py: validated HSR-105 files, chronological
                                            70/15/15 split, proxy graph, calendar + weather channels)
  rare_event_data.load_raw_pems03        -> the HSR-105 flow matrix (731 days x 105 stations) as "raw" flow
  controlled_contribution.load_raw_pems03   (TrainView statistics for z_i / r_i; same matrix)
prepare_rare_event_data then runs UNCHANGED on that flow with its existing 'natural' branch.

Frozen HSR event rule (user decision 2026-11-10, before any HSR incentive run):
  event_source natural; robust z on the day-of-week context (slots_per_day = 1, train-only median / MAD);
  tau_z = 3 (fixed); persistence 3 of 3 consecutive days; event_horizon 1 (next day).
  Measured prevalence (train / val / test samples): 2.07 % / 0.92 % / 2.58 %. The GraphData surge rule (11.8 %)
  was rejected as not rare.
  Validation: the WHOLE chronological validation pool (val_size = 10**9 -> 11445 samples, about 105 events) instead
  of a 1000-sample subset (rare_ordinary_harmful uses the whole pool too).
Data disclosure (must accompany every HSR result): the HSR-105 flow is calendar-aware SEMI-SYNTHETIC after
2023-03-31 (metadata source_type: 641 synthetic, 85 observed, 5 observed_gap_imputed days); the graph is a
correlation proxy built from 2023-01-01..03-31 (see run_hsr105_table2.py).
"""
import contextlib
import hashlib
import json

import numpy as np

import controlled_contribution as cc
import hsr105_data as hd
import rare_event_data as red
import rare_event_experiment as rex

HSR_EVENT = dict(event_source='natural', natural_threshold='fixed', tau_z=3., event_quantile=.99, slots_per_day=1,
                 persistence_l=3, persistence_k=3, event_horizon=1)
HSR_VAL_SIZE = 10 ** 9
EXPECTED_PREVALENCE = dict(train=.0207, val=.0092, test=.0258)   # measured 2026-11-10 (CPU count, before any run)


def hsr_raw(data_dir):
    """Drop-in for rare_event_data.load_raw_pems03: (path, arrays, raw flow T x N float64)."""
    r = hd.load(data_dir)
    if r['miss'].any():
        # prepare_rare_event_data detects missing days as all-zero raw rows, HSR105Data interpolates them: with a
        # missing day the two would disagree, so refuse instead of silently mixing conventions.
        raise ValueError(f'HSR-105 has {int(r["miss"].sum())} all-zero days: missing-day convention not supported here')
    X = np.asarray(r['X'], dtype=np.float64)
    return hd.paths(data_dir)['flow'], {'data': X[..., None].copy()}, X.copy()


def _hsr_load_data(cfg, rng):
    if cfg.dataset != 'hsr':
        raise ValueError(f'hsr_world() needs cfg.dataset == "hsr", got {cfg.dataset}')
    return hd.HSR105Data(cfg, rng)


@contextlib.contextmanager
def hsr_world():
    saved = rex.load_data, red.load_raw_pems03, cc.load_raw_pems03
    rex.load_data, red.load_raw_pems03, cc.load_raw_pems03 = _hsr_load_data, hsr_raw, hsr_raw
    try:
        yield
    finally:
        rex.load_data, red.load_raw_pems03, cc.load_raw_pems03 = saved


def to_hsr(cfg, artifact_dir='rare_event_artifacts_hsr'):
    """Formal PEMS03 SI-ChainFL config -> the same config on HSR-105 (only data / event / validation fields change)."""
    cfg.dataset = 'hsr'
    cfg.hsr_csv = str(hd.paths(cfg.data_dir)['flow'])
    for k, v in HSR_EVENT.items():
        setattr(cfg, k, v)
    cfg.val_size = HSR_VAL_SIZE
    cfg.artifact_dir = artifact_dir
    return cfg


def data_identity(data_dir='data'):
    v = hd.validate(data_dir)
    return dict(dataset='HSR-105 (Chengdu East, 2023-01-01..2024-12-31, 105 stations, daily)',
                files_sha256=v['sha256'], metadata_source_type=v['metadata_source_type'],
                identity=hashlib.sha256(json.dumps(v['sha256'], sort_keys=True).encode()).hexdigest()[:16])


def check_world(exp, log=print, tol=.002):
    """Hard checks on a constructed world: HSR data, natural events, whole validation pool, prevalence as measured."""
    d = exp.d
    cc.check(isinstance(d, hd.HSR105Data), f'world data is {type(d).__name__}, expected HSR105Data')
    cc.check(exp.cfg.event_source == 'natural' and exp.cfg.slots_per_day == 1, 'event rule is not the frozen HSR rule')
    prev = {sp: float(np.mean(d.rare_event_sample_labels[sp])) for sp in ('train', 'val', 'test')}
    cc.check(all(abs(prev[sp] - EXPECTED_PREVALENCE[sp]) <= tol for sp in prev),
             f'event prevalence {prev} differs from the measured {EXPECTED_PREVALENCE}')
    full_val = len(hd.chronological_split(d.raw['X'].shape[0])['val']) * d.raw['X'].shape[1]
    cc.check(d.n['val'] == full_val, f'validation set has {d.n["val"]} samples, expected the whole pool {full_val}')
    info = dict(prevalence=prev, n_val=int(d.n['val']), n_val_events=int(np.sum(d.rare_event_sample_labels['val'])),
                n_train=int(d.n['train']), features=int(d.F))
    log(f'[HSR] world ok: {json.dumps(info)}')
    return info
