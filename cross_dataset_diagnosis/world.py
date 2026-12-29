"""Configurations / worlds: exactly the formal TaskGate matrices (via taskgate_v2.world, already checked against them).

  PEMS03   run_rare_event_baseline_comparison._config / run_rare_event_attack_baseline_comparison._config('sichainfl')
           + fair_efficiency.methods.apply_frozen + rho0_fixed (clean 3-round calibration of the same seed)
  HSR-105  hsr_taskgate_matrix.world (same protocol, matched synthetic events) inside incentive_hsr.world.hsr_world()
Only cfg.xd_variant / cfg.xd_params are added (variants.configure); data split, preprocessing, model, attacks,
attack strength, rounds, clients, Shapley, committee and calibration settings are inherited unchanged.
"""
from contextlib import nullcontext

from taskgate_v2 import world as TW

GATE = TW.GATE
SCENARIOS = TW.SCENARIOS
DATASETS = ('pems03', 'hsr')
OUT_NAME = {'pems03': 'pems03', 'hsr': 'hsr105'}
DATASET_DISPLAY = {'pems03': 'PEMS03', 'hsr': 'HSR-105'}
ARTIFACT_DIR = TW.ARTIFACT_DIR
DEV_SCENARIOS = ('clean', 'fr_0.50', 'pa_0.50', 'pa_0.90')
world_identity = TW.world_identity


def calibration_cfg(a, dataset, seed, work, rounds=None):
    return TW.calibration_cfg(a, dataset, seed, work, rounds)


def train_cfg(a, dataset, variant, scenario, seed, work, rounds, rho0):
    from cross_dataset_diagnosis.variants import configure
    cfg = TW.train_cfg(a, dataset, GATE, scenario, seed, work, rounds, rho0)
    return configure(cfg, variant)


def construct(dataset, cfg, calibration=False):
    if dataset == 'hsr':
        from incentive_hsr.world import hsr_world
        ctx = hsr_world()
    else:
        ctx = nullcontext()
    with ctx:
        if calibration:
            from rare_event_calibration import CalibratedRareEventFL
            return CalibratedRareEventFL(cfg)
        from cross_dataset_diagnosis.method import DiagnosticSIChainFL
        return DiagnosticSIChainFL(cfg)
