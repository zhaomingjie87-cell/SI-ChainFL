"""Configurations and worlds of the v2 experiment, for HSR-105 and PEMS03.

  HSR-105  hsr_taskgate_matrix.world (calibration_cfg / train_cfg for trust_soft_task_gate), i.e. the exact
           configuration of the formal HSR matrix; construction inside incentive_hsr.world.hsr_world().
  PEMS03   run_rare_event_baseline_comparison._config / run_rare_event_attack_baseline_comparison._config for
           'sichainfl' + fair_efficiency.methods.apply_frozen + rho0_fixed, i.e. the configuration of the formal
           PEMS03 robustness matrix gate (run_trust_anchored_sichainfl_ablation._config for trust_soft_task_gate).
  v2       the same configuration + taskgate_v2.method.configure(variant) -> TaskGateV2.
  v3       the same configuration + taskgate_v2.v3.configure_v3 -> TaskGateV3 (validated root fallback).
  control  trust_soft_task_gate (original TaskGate, TrustAnchoredSIChainFL), same configuration.
rho0: clean 3-round calibration of the same (dataset, seed) (CalibratedRareEventFL, as both formal matrices).
"""
import argparse
from contextlib import nullcontext
from pathlib import Path

from hsr_taskgate_matrix import world as HW
from taskgate_v2.method import VARIANTS, configure
from taskgate_v2.v3 import V3, configure_v3

GATE = HW.GATE
SCENARIOS = HW.SCENARIOS
METHODS = (GATE, *VARIANTS, V3)
DATASETS = ('hsr', 'pems03')
ARTIFACT_DIR = {'hsr': 'rare_event_artifacts_hsr_matched', 'pems03': 'rare_event_artifacts'}
DISPLAY = {GATE: 'SI-ChainFL (TaskGate, original)', 'tg_v2_abc': 'SI-ChainFL v2 (A+B+C)',
           'tg_v2_c': 'v2 ablation C', 'tg_v2_ac': 'v2 ablation A+C', 'tg_v2_bc': 'v2 ablation B+C',
           V3: 'SI-ChainFL v3 (validated root fallback)'}
DATASET_DISPLAY = {'hsr': 'HSR-105', 'pems03': 'PEMS03'}


def _ns(a, work):
    return argparse.Namespace(out=Path(work), clean_out=Path(work), device=a.device, amp=a.amp, data_dir=a.data_dir,
                              artifact_dir=a.artifact_dir)


def calibration_cfg(a, dataset, seed, work, rounds=None):
    if dataset == 'hsr':
        return HW.calibration_cfg(a, seed, work, rounds)
    import run_rare_event_baseline_comparison as clean
    cfg = clean._config(_ns(a, work), 'sichainfl', seed, calibration=True)
    if rounds is not None:
        cfg.rounds = min(rounds, cfg.rounds)
    cfg.out = str(work)
    return cfg


def train_cfg(a, dataset, method, scenario, seed, work, rounds=None, rho0=None):
    if rho0 is None:
        raise ValueError('TaskGate needs the clean rho0 of the same seed')
    if dataset == 'hsr':
        cfg = HW.train_cfg(a, GATE, scenario, seed, work, rounds, rho0)
    else:
        import run_rare_event_attack_baseline_comparison as attack_runner
        import run_rare_event_baseline_comparison as clean
        from fair_efficiency.methods import apply_frozen
        attack, ratio = SCENARIOS[scenario]
        cfg = (clean._config(_ns(a, work), 'sichainfl', seed) if attack == 'none'
               else attack_runner._config(_ns(a, work), attack, ratio, 'sichainfl', seed))
        cfg = apply_frozen(cfg)
        cfg.rho0_fixed = float(rho0)
        if rounds is not None:
            cfg.rounds = rounds
        cfg.out = str(work)
    if method == V3:
        configure_v3(cfg)
    elif method != GATE:
        configure(cfg, method)
    return cfg


def construct(dataset, method, cfg, calibration=False):
    if dataset == 'hsr':
        from incentive_hsr.world import hsr_world
        ctx = hsr_world()
    else:
        ctx = nullcontext()
    with ctx:
        if calibration:
            from rare_event_calibration import CalibratedRareEventFL
            return CalibratedRareEventFL(cfg)
        if method == GATE:
            from trust_anchored_sichainfl import TrustAnchoredSIChainFL
            return TrustAnchoredSIChainFL(cfg)
        if method == V3:
            from taskgate_v2.v3 import TaskGateV3
            return TaskGateV3(cfg)
        from taskgate_v2.method import TaskGateV2
        return TaskGateV2(cfg)


world_identity = HW.world_identity
