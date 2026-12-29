"""Controlled-ablation variants V0-V5 (Phase 1 cross-dataset diagnosis).

Each variant is fully defined by four parameters, stored in configs/cross_dataset_diagnosis/<V>.json and checked
against the table below at every load (a run never silently uses an edited config):
  root_trust_beta    trust factor = (1 - beta) + beta * max(0, cos(update, root update))^gamma_T  (beta = 1: original)
  task_gate_enabled  omega_i = alpha_i * 1[g_i > 0]  (False: omega_i = alpha_i, gains still computed and logged)
  gate_renorm_power  omega_i <- omega_i / S^p with S = sum(omega)  (p = 0: original, rejected mass discarded;
                     p = 1: full renormalisation; S <= eps keeps the original zero update)
  lambda_gate        task-gate utility U_gate = (1 - lambda_gate) U_all + lambda_gate U_rare; equal to the Shapley
                     lambda_rare (0.5) = original. Shapley, committee votes and every other utility are unchanged.
V0 = all original values; V0 runs the unmodified TrustAnchoredSIChainFL._trust_transform (super), so V0 is the
original algorithm with read-only logging. V1-V5 change exactly one parameter each.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / 'configs' / 'cross_dataset_diagnosis'
KEYS = ('root_trust_beta', 'task_gate_enabled', 'gate_renorm_power', 'lambda_gate')
ORIGINAL = dict(root_trust_beta=1.0, task_gate_enabled=True, gate_renorm_power=0.0, lambda_gate=0.5)
EXPECTED = {
    'V0': dict(ORIGINAL),
    'V1': dict(ORIGINAL, root_trust_beta=0.0),
    'V2': dict(ORIGINAL, task_gate_enabled=False),
    'V3': dict(ORIGINAL, gate_renorm_power=1.0),
    'V4': dict(ORIGINAL, lambda_gate=0.1),
    'V5': dict(ORIGINAL, root_trust_beta=0.5),
}
VARIANTS = tuple(EXPECTED)
DISPLAY = {'V0': 'V0 original', 'V1': 'V1 no root trust', 'V2': 'V2 no TaskGate', 'V3': 'V3 full renorm',
           'V4': 'V4 gate lambda 0.1', 'V5': 'V5 soft root trust 0.5'}


def load(variant):
    """parameters of one variant from its JSON config, verified against EXPECTED."""
    if variant not in EXPECTED:
        raise KeyError(f'unknown variant {variant}; known {VARIANTS}')
    cfg = json.loads((CONFIG_DIR / f'{variant}.json').read_text())
    params = {k: cfg[k] for k in KEYS}
    if cfg.get('variant') != variant or params != EXPECTED[variant]:
        raise RuntimeError(f'{CONFIG_DIR / (variant + ".json")} differs from the registered definition '
                           f'{EXPECTED[variant]}: {params}')
    return params


def is_original(params):
    return all(params[k] == ORIGINAL[k] for k in KEYS)


def configure(cfg, variant):
    """attach the variant to a frozen TaskGate config (no other field is changed)."""
    if getattr(cfg, 'trust_variant', None) != 'trust_soft_task_gate':
        raise RuntimeError('the diagnosis variants need the frozen trust_soft_task_gate configuration')
    if getattr(cfg, 'dp', 'none') != 'none':
        raise RuntimeError('differential privacy is not part of the accepted TaskGate protocol; refusing')
    params = load(variant)
    if params['lambda_gate'] != ORIGINAL['lambda_gate'] and float(cfg.rare_lambda) != ORIGINAL['lambda_gate']:
        raise RuntimeError(f'expected the frozen rare_lambda 0.5, got {cfg.rare_lambda}')
    cfg.xd_variant = variant
    cfg.xd_params = params
    return cfg
