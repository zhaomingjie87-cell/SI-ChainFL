"""Phase 2 step 2: 2 x 2 dev sweep of the broadcast rule and the task-gate utility weight lambda_gate
(directions 2 and 1 of cross_dataset_diagnosis/phase2_recommendation_reviewed.md).

  broadcast  'admitted' = original FL.round / TrustAnchoredSIChainFL rule: the new global model goes to ALL clients
             only when rho_calibrated == 0 (and consensus succeeded) or in safe mode, otherwise ONLY to the admitted
             clients (weight > 0); everyone else keeps an older base model and trains from it next time.
             'all' = the new global model (unchanged when the round is a no-op) is sent to every client every round.
             Nothing else changes: free-riders still return last_global, PA clients still flip labels, the committee,
             Shapley values, root trust, clipping, consensus and the aggregate itself are untouched.
  lambda_gate as in gate_lambda_sweep: U_gate = (1 - lambda) U_all + lambda U_rare in the final TaskGate only.

B0 = original (core _trust_transform, original broadcast). B1 = core _trust_transform + broadcast to all. B2 = L010 of
gate_lambda_sweep (Phase 1 V4 path). B3 = B2 + broadcast to all.
Configs: configs/broadcast_sweep/<V>.json, checked against EXPECTED at every load.
"""
import json
from pathlib import Path

from cross_dataset_diagnosis.variants import KEYS as XD_KEYS, ORIGINAL as XD_ORIGINAL, is_original

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / 'configs' / 'broadcast_sweep'
BROADCASTS = ('admitted', 'all')
KEYS = (*XD_KEYS, 'broadcast')
ORIGINAL = dict(XD_ORIGINAL, broadcast='admitted')
EXPECTED = {
    'B0': dict(ORIGINAL),
    'B1': dict(ORIGINAL, broadcast='all'),
    'B2': dict(ORIGINAL, lambda_gate=0.1),
    'B3': dict(ORIGINAL, lambda_gate=0.1, broadcast='all'),
}
VARIANTS = tuple(EXPECTED)
CONTROL = 'B0'
DISPLAY = {'B0': 'B0 original', 'B1': 'B1 broadcast all', 'B2': 'B2 lambda_gate 0.1',
           'B3': 'B3 lambda_gate 0.1 + broadcast all'}


def n_changes(variant):
    return sum(EXPECTED[variant][k] != ORIGINAL[k] for k in KEYS)


def load(variant):
    if variant not in EXPECTED:
        raise KeyError(f'unknown variant {variant}; known {VARIANTS}')
    cfg = json.loads((CONFIG_DIR / f'{variant}.json').read_text())
    params = {k: cfg[k] for k in KEYS}
    if cfg.get('variant') != variant or params != EXPECTED[variant]:
        raise RuntimeError(f'{CONFIG_DIR / (variant + ".json")} differs from the registered definition '
                           f'{EXPECTED[variant]}: {params}')
    return params


def configure(cfg, variant):
    """attach the variant to a frozen TaskGate config (no other field is changed)."""
    if getattr(cfg, 'trust_variant', None) != 'trust_soft_task_gate':
        raise RuntimeError('the sweep needs the frozen trust_soft_task_gate configuration')
    if getattr(cfg, 'method', 'sichainfl') != 'sichainfl':
        raise RuntimeError('the broadcast rule exists only for method sichainfl (FL.round uses info["A"])')
    if getattr(cfg, 'dp', 'none') != 'none':
        raise RuntimeError('differential privacy is not part of the accepted TaskGate protocol; refusing')
    if float(getattr(cfg, 'rare_lambda', -1.)) != XD_ORIGINAL['lambda_gate']:
        raise RuntimeError(f'expected the frozen rare_lambda 0.5, got {getattr(cfg, "rare_lambda", None)}')
    params = load(variant)
    cfg.xd_variant = variant
    cfg.xd_params = params
    return cfg


__all__ = ['BROADCASTS', 'CONTROL', 'DISPLAY', 'EXPECTED', 'KEYS', 'ORIGINAL', 'VARIANTS', 'configure',
           'is_original', 'load', 'n_changes']
