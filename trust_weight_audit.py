"""Read-only SI/trust weight diagnostics for completed ablation rounds.

All fields are derived from saved client and round logs. This module never
participates in client selection, admission, weighting, or model updates.
"""

import math


EPS = 1e-12


def _first(row, *names):
    for name in names:
        value = row.get(name)
        if value is not None and value != '':
            return value
    return None


def _number(value, name):
    if value is None or value == '':
        raise ValueError(f'Missing diagnostic field: {name}')
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f'Non-finite diagnostic field: {name}={value}')
    return result


def _flag(value, name):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        if value.lower() in ('true', '1'):
            return True
        if value.lower() in ('false', '0'):
            return False
    if value in (0, 1):
        return bool(value)
    raise ValueError(f'Missing or invalid diagnostic flag: {name}={value}')


def client_weight_projection(row, variant):
    """Recover exact logged weights, or the legacy gate's exact raw formula."""
    base = _number(_first(row, 'original_SI_weight_before_trust',
                          'original_aggregation_weight'), 'original SI weight')
    trust_pass = _flag(_first(row, 'trust_pass', 'trusted_gate_pass'),
                       'trust pass')
    multiplier_value = _first(row, 'trust_multiplier', 'trust_shapley_factor')
    if multiplier_value is None and variant in (
            'trust_gate', 'trust_gate_minimal_safe', 'trust_clip'):
        multiplier = 1.0
    else:
        multiplier = _number(multiplier_value, 'trust multiplier')
    raw_value = _first(row, 'final_unnormalized_weight')
    if raw_value is None:
        # This is the exact legacy transform: eligible = gate & (base > 0).
        raw = base * multiplier if trust_pass and base > 0. else 0.0
        if not math.isfinite(raw):
            raw = 0.0  # Mirrors the existing torch.where(isfinite, ..., 0).
    else:
        raw = _number(raw_value, 'final unnormalized weight')
    return dict(
        client_id=int(row['client_id']),
        is_malicious=_flag(row['is_malicious'], 'is_malicious'),
        original_detector_pass=_flag(
            _first(row, 'original_SI_detector_pass', 'detector_pass'),
            'original SI detector pass'),
        original_admitted=_flag(
            _first(row, 'original_SI_admitted', 'admitted_original'),
            'original SI admitted'),
        shapley_final=_number(row.get('shapley_final'), 'final Shapley'),
        contribution_score=_number(row.get('contribution_score'),
                                   'contribution score'),
        original_SI_weight_before_trust=base,
        root_cosine=(None if _first(row, 'root_cosine') is None else
                     _number(row['root_cosine'], 'root cosine')),
        trust_multiplier=multiplier,
        trust_pass=trust_pass,
        final_unnormalized_weight=raw,
        final_weight=_number(_first(row, 'final_normalized_weight',
                                    'final_aggregation_weight'),
                             'final normalized weight'))


def audit_round(client_rows, round_row, variant):
    """Return a causal breakdown; labels require observed intermediate facts."""
    if not client_rows:
        raise ValueError('Cannot diagnose a round without selected clients')
    clients = [client_weight_projection(row, variant) for row in client_rows]
    original_positive = sum(
        row['original_SI_weight_before_trust'] > 0. for row in clients)
    posttrust_positive = sum(
        row['final_unnormalized_weight'] > 0. for row in clients)
    original_sum = sum(
        row['original_SI_weight_before_trust'] for row in clients)
    posttrust_sum = sum(
        row['final_unnormalized_weight'] for row in clients)
    final_sum = sum(row['final_weight'] for row in clients)
    n_shapley = sum(row['shapley_final'] > 0. for row in clients)
    n_contribution = sum(row['contribution_score'] > 0. for row in clients)
    n_detector = sum(row['original_detector_pass'] for row in clients)
    rho_raw = _number(round_row.get('rho_raw'), 'rho_raw')
    rho = _number(round_row.get('rho_calibrated'), 'rho_calibrated')
    decision = round_row.get('decision_reason', '')
    causes = []
    zero = final_sum <= EPS
    if zero:
        if original_positive == 0:
            if n_shapley == 0:
                causes.append('NO_POSITIVE_SHAPLEY')
            if n_contribution == 0:
                causes.append('NO_POSITIVE_CONTRIBUTION')
            if n_detector == 0:
                causes.append('ORIGINAL_DETECTOR_REJECT_ALL')
            if rho >= 1. - EPS and n_detector == 0:
                causes.append('RHO_SUPPRESSION')
        if original_positive > 0 and posttrust_positive == 0:
            causes.append('TRUST_REJECT_ALL')
        if posttrust_positive > 0 and decision == 'consensus_failed':
            causes.append('CONSENSUS_REJECT_ALL')
        if posttrust_positive > 0 and decision != 'consensus_failed':
            fallback = _first(round_row, 'safe_mode_triggered')
            if fallback is not None and _flag(fallback, 'safe mode'):
                causes.append('OTHER')  # Explicit fallback, not numerical loss.
            elif posttrust_sum <= EPS:
                causes.append('NUMERICAL_ZERO')
            else:
                causes.append('OTHER')
        if not causes:
            causes.append('OTHER')
    return dict(
        n_selected=len(clients),
        n_original_detector_pass=n_detector,
        n_original_admitted=sum(row['original_admitted'] for row in clients),
        n_positive_shapley=n_shapley,
        n_positive_contribution=n_contribution,
        n_trust_pass=sum(row['trust_pass'] for row in clients),
        n_positive_pretrust_weight=original_positive,
        n_positive_posttrust_weight=posttrust_positive,
        n_positive_final_weight=sum(row['final_weight'] > 0. for row in clients),
        sum_original_SI_weight=original_sum,
        sum_after_trust_weight=posttrust_sum,
        final_weight_sum_before_normalization=posttrust_sum,
        sum_final_normalized_weight=final_sum,
        rho_raw=rho_raw,
        rho_calibrated=rho,
        rho0=_number(round_row.get('rho0'), 'rho0'),
        zero_final_client_weight=zero,
        zero_weight_cause='|'.join(causes) if causes else 'NONE')
