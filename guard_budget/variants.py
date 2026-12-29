"""Guard-budget ablation variants (registered here, mirrored in configs/guard_budget/<V>.json, checked at every load).

All four reuse the Phase 2 definitions UNCHANGED (verified at every load against cross_dataset_phase2.variants) and add
one key, guard_source (guard_budget/sources.py):
  P0   V4-matched control (no guard; its shadow guard is logged on the extra rows, as in Phase 2A / Phase 3)
  P3   frozen P3, guard on the 5000 extra D_guard rows (= Phase 2A / Phase 3 P3)
  P3C  P3 with the guard on the original 1000 validation rows (no data beyond the original budget)
  P3R  P3 with the guard on the original trusted root rows (no data beyond the original budget; smallest set)
P3C / P3R are ablations of the frozen P3. They can never replace it without their own fresh-seed validation.
"""
import json
from pathlib import Path

from cross_dataset_diagnosis.variants import ORIGINAL as XD_ORIGINAL
from cross_dataset_phase2 import variants as P2V
from guard_budget.sources import SOURCES

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / 'configs' / 'guard_budget'
KEYS = (*P2V.KEYS, 'guard_source')
PARENT = {'P0': 'P0', 'P3': 'P3', 'P3C': 'P3', 'P3R': 'P3'}
EXPECTED = {
    'P0': dict(P2V.EXPECTED['P0'], guard_source='extra'),
    'P3': dict(P2V.EXPECTED['P3'], guard_source='extra'),
    'P3C': dict(P2V.EXPECTED['P3'], guard_source='contrib'),
    'P3R': dict(P2V.EXPECTED['P3'], guard_source='root'),
}
VARIANTS = ('P0', 'P3', 'P3C', 'P3R')
TESTED = ('P3C', 'P3R')
DISPLAY = {'P0': 'P0 V4-matched control', 'P3': 'P3 frozen (guard on 5000 extra rows)',
           'P3C': 'P3C guard on original 1000 val rows', 'P3R': 'P3R guard on trusted root'}
_norm = P2V._norm


def check_definition(params):
    P2V.check_definition({k: v for k, v in params.items() if k != 'guard_source'})
    if params['guard_source'] not in SOURCES:
        raise RuntimeError(f'unknown guard source {params["guard_source"]}')
    if params['guard'] == 'none' and params['guard_source'] != 'extra':
        raise RuntimeError('an unguarded variant keeps the Phase 2A shadow-guard rows (extra)')
    return True


def load(variant):
    if variant not in EXPECTED:
        raise KeyError(f'unknown variant {variant}; known {VARIANTS}')
    cfg = json.loads((CONFIG_DIR / f'{variant}.json').read_text())
    params = {k: cfg[k] for k in KEYS}
    if cfg.get('variant') != variant or _norm(params) != _norm(EXPECTED[variant]):
        raise RuntimeError(f'{CONFIG_DIR / (variant + ".json")} differs from the registered definition')
    base = {k: v for k, v in EXPECTED[variant].items() if k != 'guard_source'}
    if _norm(base) != _norm(P2V.EXPECTED[PARENT[variant]]):
        raise RuntimeError(f'{variant} differs from Phase 2 {PARENT[variant]} beyond guard_source')
    check_definition(EXPECTED[variant])
    return _norm(EXPECTED[variant])


def configure(cfg, variant):
    """same checks and fields as cross_dataset_phase2.variants.configure, plus guard_source in p2_params."""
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
