"""HSR-105 world with the SAME event processing as the PEMS03 v3 incentive runs (post-hoc sensitivity analysis).

Status: decided 2026-11-11, AFTER the natural-event HSR results (incentive_hsr) were known. Those natural-event
results remain the primary HSR result; this world is reported only as an additional, clearly labelled analysis.

What is matched to PEMS03 (run_rare_event_baseline_comparison._config, used unchanged by run_incentive_properties_v3):
  event_source synthetic, event_predictable true (inject_predictable_synthetic_events), event_ratio 0.03,
  event_severity 3.0, event_duration 6, event_precursor_steps 3, event_min_precursor_steps 2, event_type_mode mixed,
  continuation_ratio 0.8 (target 0.7), event_partition severe, event_seed 1000 + seed, val_size 1000 and every
  other field of that config. These values are asserted, never set, so a drift in the PEMS03 config is refused.
Only two things differ from PEMS03, both forced by the data:
  * slots_per_day = 1: HSR-105 is daily. The robust scale that sets the injection amplitude is estimated per
    (day-of-week x slot) context; with the PEMS03 value 288 on daily data every context would hold a single train
    day, the MAD would be 0 and no event could be injected. 1 = day-of-week context (same as the natural HSR rule).
  * the data directory: a private copy of the six HSR-105 files (sha256 checked against the originals).
    prepare_rare_event_data reads <data_dir>/PEMS03.txt for sensor ids when that file exists; next to the HSR
    files it would describe the 358 PEMS03 sensors, not the 105 HSR stations, and stop the run.
Units: one step = one day, so an event lasts 6 days with 3 visible precursor days (HSR input window 7 days).
The flow is still the calendar-aware semi-synthetic HSR-105 flow (641 of 731 days synthetic) - disclose it.
Nothing existing is modified; the loaders are swapped by incentive_hsr.world.hsr_world() exactly as in incentive_hsr.
"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

import controlled_contribution as cc
import hsr105_data as hd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = 'rare_event_artifacts_hsr_matched'
VIEW_DIR = ROOT / ARTIFACT_DIR / 'data_view'
PEMS03_EVENT = dict(event_source='synthetic', event_predictable=True, event_ratio=.03, event_severity=3.,
                    event_duration=6, event_precursor_steps=3, event_min_precursor_steps=2, event_type_mode='mixed',
                    continuation_ratio=.8, continuation_ratio_target=.7, event_partition='severe', val_size=1000)
ADAPTED = dict(slots_per_day=1)


def ensure_view(data_dir='data'):
    """Copy the six HSR-105 files into VIEW_DIR (once) and check that they are byte-identical to the originals."""
    src = hd.paths(data_dir)
    dst = hd.paths(VIEW_DIR)
    VIEW_DIR.mkdir(parents=True, exist_ok=True)
    for k, p in src.items():
        if not p.is_file():
            raise FileNotFoundError(f'HSR-105 file missing: {p}')
        if not dst[k].is_file() or hd.sha256(dst[k]) != hd.sha256(p):
            shutil.copyfile(p, dst[k])
        cc.check(hd.sha256(dst[k]) == hd.sha256(p), f'data view copy of {p.name} differs from the original')
    extra = sorted(f.name for f in VIEW_DIR.iterdir() if f.name not in hd.FILES.values())
    cc.check(not extra, f'unexpected files in the data view {VIEW_DIR}: {extra}')
    return VIEW_DIR


def to_matched(cfg, view_dir):
    """Formal PEMS03 SI-ChainFL config -> HSR-105 with the PEMS03 event processing (asserted, not set)."""
    bad = {k: getattr(cfg, k, None) for k, v in PEMS03_EVENT.items() if getattr(cfg, k, None) != v}
    cc.check(not bad, f'PEMS03 event configuration changed: {bad} (expected {PEMS03_EVENT}); refusing')
    cfg.dataset = 'hsr'
    cfg.data_dir = str(view_dir)
    cfg.hsr_csv = str(hd.paths(view_dir)['flow'])
    for k, v in ADAPTED.items():
        setattr(cfg, k, v)
    cfg.artifact_dir = ARTIFACT_DIR
    return cfg


def processing():
    return dict(matched_to='PEMS03 v3 formal event processing (run_rare_event_baseline_comparison._config)',
                asserted_pems03_fields=PEMS03_EVENT, adapted_fields=ADAPTED,
                adaptation_reason='daily data: slots_per_day 288 would give one train day per context (MAD 0, no '
                                  'injection); 1 = day-of-week context',
                data_view='private sha256-checked copy of the six HSR-105 files (no PEMS03.txt next to them)',
                units='1 step = 1 day: events last 6 days with 3 visible precursor days (input window 7 days)',
                status='post-hoc sensitivity analysis decided 2026-11-11 after the natural-event HSR results; the '
                       'natural-event run (incentive_hsr) remains the primary HSR result')


def event_report(d):
    """Per split: samples, events, prevalence, onset / continuation, continuation ratio (from the prepared data)."""
    out = {}
    for row in d.event_predictability_diagnostics:
        sp = row['split']
        out[sp] = dict(n_samples=int(d.n[sp]), n_event=int(row['n_event']),
                       prevalence=float(np.mean(d.rare_event_sample_labels[sp])),
                       n_onset=int(row.get('n_onset', 0)), n_continuation=int(row['n_continuation']),
                       continuation_ratio=float(row['continuation_ratio']))
    return out


def check_world(exp, log=print):
    """Hard checks on a constructed world: HSR data, PEMS03 event processing, events in every split."""
    d, cfg = exp.d, exp.cfg
    cc.check(isinstance(d, hd.HSR105Data), f'world data is {type(d).__name__}, expected HSR105Data')
    cc.check(Path(cfg.data_dir).resolve() == VIEW_DIR.resolve(), f'data_dir {cfg.data_dir} is not the data view')
    for k, v in {**PEMS03_EVENT, **ADAPTED}.items():
        cc.check(getattr(cfg, k) == v, f'{k} = {getattr(cfg, k)}, expected {v}')
    rep = event_report(d)
    cc.check(all(r['n_event'] > 0 and r['n_continuation'] > 0 for r in rep.values()), f'split without events: {rep}')
    info = dict(n_val=int(d.n['val']), n_train=int(d.n['train']), events=rep)
    log(f'[HSR-matched] world ok: {json.dumps(info)}')
    return info


def code_sha256():
    files = ('incentive_hsr_matched/__init__.py', 'incentive_hsr_matched/world.py', 'incentive_hsr_matched/run_v3.py',
             'incentive_hsr/__init__.py', 'incentive_hsr/world.py', 'incentive_hsr/run_v3.py', 'hsr105_data.py')
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}
