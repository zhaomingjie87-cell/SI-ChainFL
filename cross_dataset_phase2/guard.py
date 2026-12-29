"""Aggregate-level safety check and candidate selection (pure functions; no model, no data, no true identities).

For a candidate c with weights omega_c (client TaskGate already applied, NEVER renormalised) and step eta <= 1:
    delta_c = eta * sum_i omega_c,i * clipped_delta_i                    (clipped = rho-calibrated clip, unchanged)
evaluated as theta_t + server_lr * delta_c on D_guard:
    overall_gain = (MAE_before - MAE_after) / max(MAE_before, eps)
    rare_gain    = (EventMAE_before - EventMAE_after) / max(EventMAE_before, eps)
Feasible iff (reasons are recorded, the first failing ones all listed):
    finite update and finite metrics                                       else 'nonfinite'
    weight mass > eps                                                       else 'empty_update'
    ||server_lr * delta_c|| <= kappa_norm * C (frozen defensive clip)       else 'norm_bound'
      (the ratio to ||root_update|| is logged only; see variants.py 'norm_ref' for why)
    MAE_after <= MAE_before + MAE_TOL                                       else 'overall_mae_worse'
    guard 'mae_rare' only:
      D_guard event samples >= MIN_GUARD_EVENTS:  rare_gain >= -delta_rare else 'rare_event_worse'
      otherwise (constraint NOT evaluable; never treated as 0 / passed):   pre-declared conservative fallback -
      only candidates with lambda_gate == 0.5 (the rare-weighted client gate of the original algorithm) remain
      eligible                                                              else 'rare_unevaluable_fallback'
Selection: guard 'mae' -> lowest MAE_after; guard 'mae_rare' -> largest overall_gain (same order); ties -> candidate
order of the variant. Step search: all candidates at eta = 1 first; the next eta is tried only if NO candidate is
feasible at the current one. Nothing feasible -> no-op (theta unchanged, no block is committed).
MAE_TOL is a pre-declared float tolerance only (1e-7 in normalised MAE units); it cannot accept a visible degradation.
"""
import hashlib
import json
import math

EPS = 1e-12
MAE_TOL = 1e-7
FALLBACK_LAMBDA = 0.5


def rel_gain(before, after):
    if before is None or after is None or not (math.isfinite(before) and math.isfinite(after)):
        return float('nan')
    return (before - after) / max(before, EPS)


def assess(cand, base, params, rare_evaluable):
    """reasons why a candidate is infeasible ([] = feasible). cand / base: metric dicts (see method.py)."""
    reasons = []
    finite = bool(cand.get('finite')) and all(
        isinstance(cand.get(k), (int, float)) and math.isfinite(cand[k]) for k in ('mae', 'norm'))
    if not finite:
        return ['nonfinite']
    if not cand['weight_sum'] > EPS:
        reasons.append('empty_update')
    bound = float(params['kappa_norm']) * max(float(cand['norm_ref']), EPS)
    if not cand['norm'] <= bound:
        reasons.append('norm_bound')
    if not cand['mae'] <= base['mae'] + MAE_TOL:
        reasons.append('overall_mae_worse')
    if params['guard'] == 'mae_rare':
        if rare_evaluable:
            rg = rel_gain(base.get('event_mae'), cand.get('event_mae'))
            if not (math.isfinite(rg) and rg >= -float(params['delta_rare'])):
                reasons.append('rare_event_worse')
        elif float(cand['lambda_gate']) != FALLBACK_LAMBDA:
            reasons.append('rare_unevaluable_fallback')
    return reasons


def select(evaluated, base, params, rare_evaluable):
    """evaluated: list (in variant order, grouped by step size) of candidate metric dicts with 'step' and 'name'.
    Returns (index or None, per-candidate reasons list). Implements the step-size order rule."""
    reasons = [assess(c, base, params, rare_evaluable) for c in evaluated]
    for step in params['step_sizes']:
        idx = [i for i, c in enumerate(evaluated) if float(c['step']) == float(step) and not reasons[i]]
        if idx:
            if params['guard'] == 'mae':
                return min(idx, key=lambda i: (evaluated[i]['mae'], i)), reasons
            return max(idx, key=lambda i: (rel_gain(base['mae'], evaluated[i]['mae']), -i)), reasons
    return None, reasons


def steps_to_evaluate(params, feasible_at):
    """lazy step order: evaluate step k only when no candidate was feasible at every earlier step."""
    out = []
    for step in params['step_sizes']:
        out.append(float(step))
        if feasible_at.get(float(step)):
            break
    return out


def commit_record(round_idx, base_hash, accepted, weights, candidate, step, aggregate_sha):
    return dict(round=int(round_idx), base_model_sha256=base_hash, accepted_clients=[int(a) for a in accepted],
                weights=[round(float(w), 12) for w in weights], selected_candidate=candidate,
                selected_step_size=float(step), aggregate_sha256=aggregate_sha)


def bind_digest(record, core_digest):
    """bytes appended to the core update digest; the committee signs H(t | A | core_digest + this)."""
    blob = json.dumps(record, sort_keys=True).encode() + bytes(core_digest)
    return hashlib.sha256(blob).digest()
