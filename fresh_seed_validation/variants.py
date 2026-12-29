"""Fresh-seed validation variants (registered here, mirrored in configs/fresh_seed_validation/<V>.json, checked at every
load). Nothing is defined anew:
  P0   V4-matched control           = guard_budget P0  (= Phase 2 P0, guard rows 'extra' for its logged shadow guard)
  P3   frozen unified algorithm     = guard_budget P3  (= Phase 2 / Phase 3 P3, guard on the 5000 extra D_guard rows)
  P3C  P3, guard on the original 1000 validation rows = guard_budget P3C (no data beyond the original budget)
  V0S  original V0                  = Phase 2 V0S (guard logged only), with guard_source 'extra' (the Phase 2A shadow
                                      rows; no behavioural effect because its guard is never applied)
All four run on guard_budget.method.GuardBudgetSIChainFL, which for guard_source 'extra' is the unchanged Phase2SIChainFL.
"""
import json
from pathlib import Path

from cross_dataset_diagnosis.variants import ORIGINAL as XD_ORIGINAL
from cross_dataset_phase2 import variants as P2V
from guard_budget import variants as GBV

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / 'configs' / 'fresh_seed_validation'
KEYS = GBV.KEYS
VARIANTS = ('P0', 'P3', 'P3C', 'V0S')
FROM_GUARD_BUDGET = ('P0', 'P3', 'P3C')
EXPECTED = {v: dict(GBV.EXPECTED[v]) for v in FROM_GUARD_BUDGET}
EXPECTED['V0S'] = dict(P2V.EXPECTED['V0S'], guard_source='extra')
DISPLAY = {'P0': 'P0 V4-matched control', 'P3': 'P3 frozen (guard on 5000 extra rows)',
           'P3C': 'P3C guard on original 1000 val rows', 'V0S': 'V0S original V0 (guard logged only)'}
_norm = P2V._norm


def load(variant):
    if variant not in EXPECTED:
        raise KeyError(f'unknown variant {variant}; known {VARIANTS}')
    cfg = json.loads((CONFIG_DIR / f'{variant}.json').read_text())
    params = {k: cfg[k] for k in KEYS}
    if cfg.get('variant') != variant or _norm(params) != _norm(EXPECTED[variant]):
        raise RuntimeError(f'{CONFIG_DIR / (variant + ".json")} differs from the registered definition')
    if variant in FROM_GUARD_BUDGET:
        if _norm(EXPECTED[variant]) != _norm(GBV.EXPECTED[variant]):
            raise RuntimeError(f'{variant} differs from the guard_budget definition it must reuse unchanged')
    else:
        base = {k: x for k, x in EXPECTED[variant].items() if k != 'guard_source'}
        if _norm(base) != _norm(P2V.EXPECTED[variant]):
            raise RuntimeError(f'{variant} differs from the Phase 2 definition it must reuse unchanged')
    GBV.check_definition(EXPECTED[variant])
    return _norm(EXPECTED[variant])


def configure(cfg, variant):
    """same checks and fields as guard_budget.variants.configure, with this registry."""
    if getattr(cfg, 'trust_variant', None) != 'trust_soft_task_gate':
        raise RuntimeError('defined on the frozen trust_soft_task_gate configuration')
    if getattr(cfg, 'method', 'sichainfl') != 'sichainfl':
        raise RuntimeError('method must be sichainfl')
    if getattr(cfg, 'dp', 'none') != 'none':
        raise RuntimeError('the frozen robustness protocol has dp = none; refusing a DP configuration')
    if float(getattr(cfg, 'rare_lambda', -1.)) != XD_ORIGINAL['lambda_gate']:
        raise RuntimeError('the Shapley contribution utility must keep lambda_rare = 0.5')
    params = load(variant)
    cfg.xd_variant = variant
    cfg.xd_params = {k: params[k] for k in (*P2V.XD_KEYS, 'broadcast')}
    cfg.p2_params = params
    return cfg


def write_configs():
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for v, p in EXPECTED.items():
        (CONFIG_DIR / f'{v}.json').write_text(json.dumps(dict(variant=v, display=DISPLAY[v], **_norm(p)), indent=1),
                                              encoding='utf-8')
