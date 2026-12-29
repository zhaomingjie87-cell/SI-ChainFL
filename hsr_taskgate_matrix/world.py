"""Configurations and worlds of the HSR-105 robustness matrix.

Every configuration is the PEMS03 robustness-matrix configuration, unchanged except for the data:
  baselines            run_rare_event_attack_baseline_comparison._config(args, attack, ratio, method, seed)
                       (= run_rare_event_baseline_comparison._config + attack / mal_frac) -> RareEventFL
  trust_soft_task_gate the same config for 'sichainfl' + the frozen TaskGate fields (fair_efficiency.methods.
                       apply_frozen, identical to run_trust_anchored_sichainfl_ablation._config for this variant)
                       + rho0_fixed from the CLEAN 3-round calibration of the same seed
                       (run_rare_event_baseline_comparison._calibration: _config(..., calibration=True),
                       CalibratedRareEventFL) -> TrustAnchoredSIChainFL
  data                 incentive_hsr_matched.world.to_matched (PEMS03 synthetic predictable event processing asserted,
                       slots_per_day = 1, sha-checked HSR data view) inside incentive_hsr.world.hsr_world()
                       (HSR105Data loader + HSR flow as raw flow; swapped during construction only).
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ('fedavg', 'fedprox', 'fededge', 'fedsage', 'fltrust', 'raga', 'p2fms')
GATE = 'trust_soft_task_gate'
METHODS = (*BASELINES, GATE)
SCENARIOS = {'clean': ('none', 0.0), 'fr_0.10': ('fr', .10), 'fr_0.50': ('fr', .50), 'fr_0.90': ('fr', .90),
             'pa_0.10': ('pa', .10), 'pa_0.50': ('pa', .50), 'pa_0.90': ('pa', .90)}
DISPLAY = dict(fedavg='FedAvg', fedprox='FedProx', fededge='FedEdge', fedsage='FedSage', fltrust='FLTrust',
               raga='RAGA', p2fms='P2FMS', trust_soft_task_gate='SI-ChainFL')


def _ns(a, work):
    return argparse.Namespace(out=Path(work), clean_out=Path(work), device=a.device, amp=a.amp, data_dir=a.data_dir,
                              artifact_dir=a.artifact_dir)


def _matched(cfg, a, work, rounds):
    from incentive_hsr_matched.world import ensure_view, to_matched
    view = ensure_view(a.data_dir)
    cfg = to_matched(cfg, view)
    if rounds is not None:
        cfg.rounds = rounds
    cfg.out = str(work)
    return cfg


def calibration_cfg(a, seed, work, rounds=None):
    import run_rare_event_baseline_comparison as clean
    cfg = clean._config(_ns(a, work), 'sichainfl', seed, calibration=True)
    return _matched(cfg, a, work, None if rounds is None else min(rounds, cfg.rounds))


def train_cfg(a, method, scenario, seed, work, rounds=None, rho0=None):
    import run_rare_event_attack_baseline_comparison as attack_runner
    import run_rare_event_baseline_comparison as clean
    attack, ratio = SCENARIOS[scenario]
    if attack == 'none':
        cfg = clean._config(_ns(a, work), 'sichainfl' if method == GATE else method, seed)
    else:
        cfg = attack_runner._config(_ns(a, work), attack, ratio, 'sichainfl' if method == GATE else method, seed)
    if method == GATE:
        from fair_efficiency.methods import apply_frozen
        cfg = apply_frozen(cfg)
        if rho0 is None:
            raise ValueError('TaskGate needs the clean rho0 of the same seed')
        cfg.rho0_fixed = float(rho0)
    return _matched(cfg, a, work, rounds)


def construct(method, cfg, calibration=False):
    """build the world inside the HSR loader swap (construction only)."""
    from incentive_hsr.world import hsr_world
    with hsr_world():
        if calibration:
            from rare_event_calibration import CalibratedRareEventFL
            return CalibratedRareEventFL(cfg)
        if method == GATE:
            from trust_anchored_sichainfl import TrustAnchoredSIChainFL
            return TrustAnchoredSIChainFL(cfg)
        from rare_event_experiment import RareEventFL
        return RareEventFL(cfg)


def world_identity(exp):
    """hashes that must be identical for every method of one (scenario, seed)."""
    import hashlib
    import numpy as np
    h = lambda b: hashlib.sha256(b).hexdigest()[:16]
    return dict(partition=h(b''.join(np.asarray(c, np.int64).tobytes() for c in exp.d.clients)),
                malicious=sorted(int(i) for i in exp.mal),
                initial_model=h(exp.theta.detach().float().cpu().numpy().tobytes()) if hasattr(exp, 'theta') else None,
                event_labels=h(np.asarray(exp.d.rare_event_sample_labels['train'], bool).tobytes()))
