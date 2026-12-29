"""PEMS03 baseline configurations and worlds for the mean-candidate validation stage.

Every baseline configuration is the PEMS03 robustness-matrix configuration, unchanged:
  clean     run_rare_event_baseline_comparison._config(args, method, seed)
  attacked  run_rare_event_attack_baseline_comparison._config(args, attack, ratio, method, seed)
            (= the clean _config + cfg.attack / cfg.mal_frac)
  model     rare_event_experiment.RareEventFL (as in the PEMS03 main table and the HSR matrix baselines)
These are the same _config functions from which P3C / P6F build their PEMS03 configuration
(taskgate_v2.world.train_cfg with method 'sichainfl'); only the method differs. Baseline hyper-parameters are the
defaults of those functions, exactly as in every earlier table. Nothing here is tuned.
"""
import argparse
from pathlib import Path

from hsr_taskgate_matrix.world import BASELINES, DISPLAY, SCENARIOS, world_identity

DATASET = 'pems03'
ARTIFACT_DIR = 'rare_event_artifacts'
WORLD_KEYS = ('partition', 'malicious', 'initial_model', 'event_labels')
__all__ = ['BASELINES', 'DISPLAY', 'SCENARIOS', 'world_identity', 'train_cfg', 'construct', 'WORLD_KEYS']


def _ns(a, work):
    return argparse.Namespace(out=Path(work), clean_out=Path(work), device=a.device, amp=a.amp, data_dir=a.data_dir,
                              artifact_dir=a.artifact_dir)


def train_cfg(a, method, scenario, seed, work, rounds=None):
    """the unchanged PEMS03 matrix configuration of one baseline (rounds=None = accepted protocol, 10 rounds)."""
    import run_rare_event_attack_baseline_comparison as attack_runner
    import run_rare_event_baseline_comparison as clean
    if method not in BASELINES:
        raise ValueError(f'{method} is not a baseline {BASELINES}')
    attack, ratio = SCENARIOS[scenario]
    cfg = (clean._config(_ns(a, work), method, seed) if attack == 'none'
           else attack_runner._config(_ns(a, work), attack, ratio, method, seed))
    if rounds is not None:
        cfg.rounds = rounds
    cfg.out = str(work)
    return cfg


def construct(cfg):
    from rare_event_experiment import RareEventFL
    return RareEventFL(cfg)
