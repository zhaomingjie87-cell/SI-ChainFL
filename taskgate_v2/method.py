"""SI-ChainFL v2 = TaskGate (trust_soft_task_gate) + three targeted changes (opt-in, new class; no core file edited).

Diagnosed on HSR-105 (hsr_taskgate_diag, 2026-11-28):
  A  the rho-calibrated blend gives every DETECTOR-REJECTED client the share (1 - rho) * n_i
     (rare_event_calibration.calibrated_weights; inline original_si_raw_scores in TrustAnchoredSIChainFL.si_round),
     so many rejected malicious clients can dominate the aggregate (PA 50 / 90 %: malicious mass 0.73-1.00).
     -> for rho > 0 the blend is restricted to detector-admitted clients:
        raw_i = n_i * d_i * ((1 - rho) + rho * psi_i), normalised over admitted clients.
        rho == 0 keeps the original sample-size FedAvg branch unchanged.
  B  ZERO_MASS_RESCUE re-admits clients by root cosine and psi only, bypassing the detector.
     -> rescue candidates must also be detector-admitted (psi is masked by d before the rescue).
        Note: with the existing formulas zero SI mass arises only when the detector rejects every selected
        client, so B in effect disables the rescue path.
  C  when no client weight survives (sum <= EPS) the round applied a zero update and, with the detector
     rejecting all clients next round as well, the model stayed frozen for the rest of training.
     -> the trusted-root update (the same local_train(theta, root, 'val') vector FLTrust uses, already
        computed every round as self._root_update) is applied instead, exactly as the existing
        trust_gate_minimal_safe fallback does (safe_mode_triggered -> fallback_delta, broadcast to all clients).
        Such a round commits no client update on chain (admitted set empty), as in trust_gate_minimal_safe.

Everything else (quality, grouped Shapley, Phi, validator votes / admission, rho calibration and clipping,
soft trust max(0, cos)^gamma, task gate, consensus) is the unchanged TrustAnchoredSIChainFL code.
The detector mask is captured exactly by wrapping this instance's chain.admit (detector = (psi > 0) & admit,
as in si_round); every round logs it so it can be checked against the logged defense_mask.
"""
import numpy as np
import torch

from trust_anchored_sichainfl import EPS, TrustAnchoredSIChainFL

VARIANTS = {                      # (A bound blend, B rescue needs detector, C root fallback)
    'tg_v2_abc': (True, True, True),
    'tg_v2_c': (False, False, True),
    'tg_v2_ac': (True, False, True),
    'tg_v2_bc': (False, True, True),
}
FLAGS = ('v2_bound_blend', 'v2_rescue_detector', 'v2_root_fallback')


def configure(cfg, variant):
    """set the v2 flags on a frozen TaskGate config (fair_efficiency.methods.apply_frozen already applied)."""
    if getattr(cfg, 'trust_variant', None) != 'trust_soft_task_gate':
        raise RuntimeError('v2 needs the frozen trust_soft_task_gate configuration')
    for name, value in zip(FLAGS, VARIANTS[variant]):
        setattr(cfg, name, bool(value))
    cfg.v2_variant = variant
    return cfg


def bounded_blend(sizes, psi, detector, rho):
    """change A: unnormalised and normalised weights, blend restricted to detector-admitted clients (rho > 0)."""
    det = detector.to(psi.dtype)
    raw = sizes * det * ((1. - rho) + rho * psi)
    raw = torch.where(torch.isfinite(raw), raw, torch.zeros_like(raw))
    mass = float(raw.sum().item())
    weights = raw / mass if mass > EPS else torch.zeros_like(raw)
    return raw, weights


class TaskGateV2(TrustAnchoredSIChainFL):
    def __init__(self, cfg):
        missing = [name for name in (*FLAGS, 'v2_variant') if not hasattr(cfg, name)]
        if missing:
            raise RuntimeError(f'v2 flags missing: {missing} (use taskgate_v2.method.configure)')
        super().__init__(cfg)
        self._v2_admit = None
        chain_admit = self.chain.admit

        def admit(*args, **kwargs):              # observe only; the returned mask is unchanged
            out = chain_admit(*args, **kwargs)
            self._v2_admit = np.asarray(out, dtype=bool).copy()
            return out
        self.chain.admit = admit

    def _trust_transform(self, round_idx, selected, updates, original_weights, accumulated, rho,
                         original_clip_bound, *, psi=None, original_si_raw_scores=None, task_quality=None):
        cfg = self.cfg
        if psi is None or self._v2_admit is None or len(self._v2_admit) != len(selected):
            raise RuntimeError('v2: detector mask of this round not captured')
        detector = torch.as_tensor(self._v2_admit, device=psi.device) & (psi > 0.)
        self._v2_admit = None
        sizes = torch.as_tensor(self.n_i[selected], dtype=psi.dtype, device=psi.device)
        v2 = dict(v2_variant=cfg.v2_variant, v2_detector_mask=detector.detach().cpu().tolist(),
                  v2_bound_blend_applied=False, v2_rescue_masked=False, v2_root_fallback=False)
        if cfg.v2_bound_blend and rho > 0.:
            original_si_raw_scores, original_weights = bounded_blend(sizes, psi, detector, rho)
            v2['v2_bound_blend_applied'] = True
        if cfg.v2_rescue_detector:
            psi = psi * detector.to(psi.dtype)   # psi enters the task-gate path only through the rescue
            v2['v2_rescue_masked'] = True
        weights, after_root, ctx = super()._trust_transform(
            round_idx, selected, updates, original_weights, accumulated, rho, original_clip_bound,
            psi=psi, original_si_raw_scores=original_si_raw_scores, task_quality=task_quality)
        root = self._root_update
        root_ok = (root is not None and bool(torch.isfinite(root).all().item())
                   and float(root.norm().item()) > EPS)
        if cfg.v2_root_fallback and float(weights.sum().item()) <= EPS and root_ok:
            ctx['fallback_delta'] = root.detach().clone()
            ctx['safe_mode_triggered'] = True
            ctx['decision'] = 'v2_root_fallback'
            ctx['logs']['safe_mode_triggered'] = True
            ctx['logs']['safe_mode_reason'] = 'v2_no_surviving_client_weight'
            ctx['logs']['fallback_mode'] = 'v2_root'
            ctx['logs']['fallback_root_weight'] = 1.
            ctx['logs']['fallback_root_delta_norm'] = float(root.norm().item())
            v2['v2_root_fallback'] = True
        ctx['logs'].update(v2)
        return weights, after_root, ctx
