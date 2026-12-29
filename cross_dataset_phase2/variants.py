"""Phase 2 variants (registered here, mirrored in configs/cross_dataset_phase2/<V>.json and checked at every load).

Every variant = the Phase 1 parameters of the base aggregation (cross_dataset_diagnosis.variants.KEYS) + the broadcast
rule of broadcast_sweep + the Phase 2 aggregate-level parameters:
  broadcast        'admitted' (original rule) | 'all' (P1: every client receives the latest global model every round)
  guard            'none' | 'mae' (P2/P3: D_guard MAE must not increase) | 'mae_rare' (P4/P5: + Event-MAE constraint)
  candidates       ((name, root_trust_beta, lambda_gate), ...) evaluated on the SAME round state
  detector_cand    add candidate E = B restricted to detector-admitted clients (no renormalisation, no rescue bypass)
  step_sizes       eta values tried in order; eta <= 1 only (never amplifies)
  norm_ref         'clip': aggregate-norm bound = kappa_norm * C, C = the frozen defensive clip threshold (cfg.clip,
                   1.0 for both datasets). Decided by the user on 2026-11-30 after the local smoke showed that the
                   originally specified kappa * ||root update|| rejects every normal aggregate (the 100-sample root
                   update is ~1 SGD step; normal aggregates are 1.3-25x its norm). The root ratio is still logged.
  kappa_norm       pre-registered {1, 2, 4}, default 2
  delta_rare       allowed relative Event-MAE increase on D_guard (P4/P5)
  shadow_guard     evaluate the guard on the applied aggregate WITHOUT acting on it (V0S replay substitute; P0/P1 log it
                   too, see method.py)
Final algorithm hyper-parameters are identical for both datasets (no dataset-specific value exists anywhere).
"""
import json
from pathlib import Path

from cross_dataset_diagnosis.variants import KEYS as XD_KEYS, ORIGINAL as XD_ORIGINAL

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / 'configs' / 'cross_dataset_phase2'
CANDIDATES = {'A': ('A', 1.0, 0.5), 'B': ('B', 1.0, 0.1), 'C': ('C', 0.5, 0.5), 'D': ('D', 0.5, 0.1)}
ALL4 = tuple(CANDIDATES[k] for k in 'ABCD')
P2_KEYS = ('broadcast', 'guard', 'candidates', 'detector_cand', 'step_sizes', 'norm_ref', 'kappa_norm', 'delta_rare',
           'shadow_guard')
KEYS = (*XD_KEYS, *P2_KEYS)
V4_BASE = dict(XD_ORIGINAL, lambda_gate=0.1)              # root_trust_beta 1, hard gate, no renormalisation
P_COMMON = dict(V4_BASE, broadcast='admitted', guard='none', candidates=(CANDIDATES['B'],), detector_cand=False,
                step_sizes=(1.0,), norm_ref='clip', kappa_norm=2.0, delta_rare=0.02, shadow_guard=True)
EXPECTED = {
    'P0': dict(P_COMMON),
    'P1': dict(P_COMMON, broadcast='all'),
    'P2': dict(P_COMMON, broadcast='all', guard='mae', shadow_guard=False),
    'P3': dict(P_COMMON, broadcast='all', guard='mae', candidates=ALL4, shadow_guard=False),
    'P4': dict(P_COMMON, broadcast='all', guard='mae_rare', candidates=ALL4, shadow_guard=False),
    'P5': dict(P_COMMON, broadcast='all', guard='mae_rare', candidates=ALL4, step_sizes=(1.0, 0.5, 0.25),
               shadow_guard=False),
    # separate ablation (not part of the 96-run main matrix)
    'P3D': dict(P_COMMON, broadcast='all', guard='mae', candidates=ALL4, detector_cand=True, shadow_guard=False),
    # replay substitute: original V0 (lambda_gate 0.5, original broadcast) with the guard evaluated but NOT applied
    'V0S': dict(P_COMMON, lambda_gate=0.5, candidates=(CANDIDATES['A'],)),
    # sensitivity (separate; only after the screening, never mixed into the main matrix)
    'S_K1': dict(P_COMMON, broadcast='all', guard='mae_rare', candidates=ALL4, step_sizes=(1.0, 0.5, 0.25),
                 kappa_norm=1.0, shadow_guard=False),
    'S_K4': dict(P_COMMON, broadcast='all', guard='mae_rare', candidates=ALL4, step_sizes=(1.0, 0.5, 0.25),
                 kappa_norm=4.0, shadow_guard=False),
    'S_D0': dict(P_COMMON, broadcast='all', guard='mae_rare', candidates=ALL4, step_sizes=(1.0, 0.5, 0.25),
                 delta_rare=0.0, shadow_guard=False),
    'S_D5': dict(P_COMMON, broadcast='all', guard='mae_rare', candidates=ALL4, step_sizes=(1.0, 0.5, 0.25),
                 delta_rare=0.05, shadow_guard=False),
}
MAIN = ('P0', 'P1', 'P2', 'P3', 'P4', 'P5')
EXTRA = ('P3D', 'V0S')
SENSITIVITY = ('S_K1', 'S_K4', 'S_D0', 'S_D5')
VARIANTS = tuple(EXPECTED)
DISPLAY = {'P0': 'P0 V4-matched', 'P1': 'P1 fresh global sync', 'P2': 'P2 aggregate MAE guard',
           'P3': 'P3 adaptive candidates', 'P4': 'P4 rare-event constrained', 'P5': 'P5 bounded step search',
           'P3D': 'P3-detector ablation', 'V0S': 'V0 shadow-guard replay', 'S_K1': 'P5 kappa 1', 'S_K4': 'P5 kappa 4',
           'S_D0': 'P5 delta_rare 0', 'S_D5': 'P5 delta_rare 0.05'}
GUARDS = ('none', 'mae', 'mae_rare')


def _norm(params):
    """JSON round-trip form (tuples -> lists) used for comparisons and records."""
    return json.loads(json.dumps(params))


def check_definition(params):
    """structural invariants of the registered definitions (selftest + every load)."""
    if params['broadcast'] not in ('admitted', 'all') or params['guard'] not in GUARDS:
        raise RuntimeError(f'bad broadcast / guard {params}')
    if params['gate_renorm_power'] != 0.0:
        raise RuntimeError('full renormalisation is forbidden in Phase 2')
    if any(not (0 < float(s) <= 1.0) for s in params['step_sizes']) or float(params['step_sizes'][0]) != 1.0:
        raise RuntimeError('step sizes must start at 1.0 and lie in (0, 1]')
    if params['norm_ref'] != 'clip' or float(params['kappa_norm']) not in (1.0, 2.0, 4.0):
        raise RuntimeError('norm bound must be kappa * C with the pre-registered kappa in {1, 2, 4}')
    if any(not (0.0 <= float(b) <= 1.0) for _, b, _ in params['candidates']):
        raise RuntimeError('beta outside [0, 1]')
    if params['guard'] == 'none' and (len(params['candidates']) != 1 or params['detector_cand']
                                      or len(params['step_sizes']) != 1):
        raise RuntimeError('without a guard only a single candidate at eta 1 is defined')
    if not params['task_gate_enabled']:
        raise RuntimeError('the client-level TaskGate is kept in every Phase 2 variant')
    c0 = params['candidates'][0] if len(params['candidates']) == 1 else None
    if c0 is not None and (float(c0[1]) != params['root_trust_beta'] or float(c0[2]) != params['lambda_gate']):
        raise RuntimeError('single-candidate variant: candidate must equal the base parameters')
    return True


def load(variant):
    if variant not in EXPECTED:
        raise KeyError(f'unknown variant {variant}; known {VARIANTS}')
    cfg = json.loads((CONFIG_DIR / f'{variant}.json').read_text())
    params = {k: cfg[k] for k in KEYS}
    if cfg.get('variant') != variant or _norm(params) != _norm(EXPECTED[variant]):
        raise RuntimeError(f'{CONFIG_DIR / (variant + ".json")} differs from the registered definition')
    check_definition(EXPECTED[variant])
    return _norm(EXPECTED[variant])


def configure(cfg, variant):
    """attach a Phase 2 variant to the frozen TaskGate configuration (no other field is changed)."""
    if getattr(cfg, 'trust_variant', None) != 'trust_soft_task_gate':
        raise RuntimeError('Phase 2 is defined on the frozen trust_soft_task_gate configuration')
    if getattr(cfg, 'method', 'sichainfl') != 'sichainfl':
        raise RuntimeError('method must be sichainfl')
    if getattr(cfg, 'dp', 'none') != 'none':
        raise RuntimeError('the frozen robustness protocol has dp = none; refusing a DP configuration')
    if float(getattr(cfg, 'rare_lambda', -1.)) != XD_ORIGINAL['lambda_gate']:
        raise RuntimeError('the Shapley contribution utility must keep lambda_rare = 0.5')
    params = load(variant)
    cfg.xd_variant = variant
    cfg.xd_params = {k: params[k] for k in (*XD_KEYS, 'broadcast')}      # Phase 1 + broadcast_sweep parent classes
    cfg.p2_params = params
    return cfg


def write_configs():
    """(re)generate the JSON mirrors from the registry (used once when the package is created)."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for v, p in EXPECTED.items():
        (CONFIG_DIR / f'{v}.json').write_text(json.dumps(dict(variant=v, display=DISPLAY[v], **_norm(p)), indent=1),
                                              encoding='utf-8')
