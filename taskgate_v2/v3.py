"""SI-ChainFL v3 = original TaskGate (trust_soft_task_gate) + VALIDATED trusted-root fallback (new class; no core
file edited). Designed 2026-11-29 from the POST-HOC dev-seed analysis of v2 (analyze_taskgate_v2_dev.py):
  - the unconditional root fallback (v2 change C) improved MAE in 86-100 % of HSR fallback rounds but only in
    25-56 % of PEMS03 fallback rounds; change A (detector-only blend) excluded ~70 % of honest clients even in
    clean runs and multiplied fallback rounds, removing the client aggregation that drives PEMS03 progress.
  -> v3 keeps every TaskGate step unchanged (no A, no B) and only changes the rounds in which no client weight
     survives (the original applies a zero update there):
       1. the 100-sample trusted root is split once per seed into a FIT half and a CHECK half (fixed RNG);
       2. a candidate update is trained on the FIT half with the same local_train(theta, idx, 'val') call FLTrust
          uses, inside the core's _isolated_root_randomness (FL training RNG and AMP scaler state untouched);
       3. it is applied (broadcast to all clients, nothing committed on chain, as trust_gate_minimal_safe) only if
          the data loss on the CHECK half strictly decreases; otherwise the round keeps the original zero update.
     The independent validation subset (val minus the whole root) is never touched, so the pre-registered
     selection metric stays independent of the fallback check.
"""
import math

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector as p2v
from torch.nn.utils import vector_to_parameters as v2p

from trust_anchored_sichainfl import EPS, TrustAnchoredSIChainFL

V3 = 'tg_v3_vc'
V3_FLAG = 'v3_validated_fallback'
SPLIT_SEED_OFFSET = 31                    # split RNG: default_rng(seed * 7919 + 31)
ROUND_SEED_OFFSET = 7_000_003             # candidate training seed differs from the core root update's seed


def configure_v3(cfg):
    if getattr(cfg, 'trust_variant', None) != 'trust_soft_task_gate':
        raise RuntimeError('v3 needs the frozen trust_soft_task_gate configuration')
    setattr(cfg, V3_FLAG, True)
    cfg.v3_variant = V3
    return cfg


def split_root(root, seed):
    """fixed per-seed split of the trusted root into (fit, check) halves; disjoint, union = root."""
    root = np.unique(np.asarray(root, dtype=np.int64))
    if len(root) < 2:
        raise RuntimeError('trusted root too small to split')
    perm = np.random.default_rng(int(seed) * 7919 + SPLIT_SEED_OFFSET).permutation(len(root))
    half = len(root) // 2
    return np.sort(root[perm[:half]]), np.sort(root[perm[half:]])


def accept(before, after):
    """candidate accepted iff both losses are finite and the CHECK loss strictly decreases."""
    return (before is not None and after is not None and math.isfinite(before) and math.isfinite(after)
            and after < before)


class TaskGateV3(TrustAnchoredSIChainFL):
    def __init__(self, cfg):
        if not getattr(cfg, V3_FLAG, False):
            raise RuntimeError('v3 flag missing (use taskgate_v2.v3.configure_v3)')
        super().__init__(cfg)
        self._v3_fit, self._v3_check = split_root(self.root, cfg.seed)

    @torch.no_grad()
    def _v3_loss(self, theta):
        total = 0.
        for start in range(0, len(self._v3_check), self.cfg.batch):
            batch = self._v3_check[start:start + self.cfg.batch]
            inputs, target = self.d.get('val', batch)
            v2p(theta, self.model.parameters())
            self.model.eval()
            total += float(self.d.loss(self.model(*inputs), target).item()) * len(batch)
        return total / len(self._v3_check)

    def _trust_transform(self, round_idx, selected, updates, original_weights, accumulated, rho,
                         original_clip_bound, *, psi=None, original_si_raw_scores=None, task_quality=None):
        weights, after_root, ctx = super()._trust_transform(
            round_idx, selected, updates, original_weights, accumulated, rho, original_clip_bound,
            psi=psi, original_si_raw_scores=original_si_raw_scores, task_quality=task_quality)
        v3 = dict(v3_variant=V3, v3_fallback_checked=False, v3_fallback_accepted=False,
                  v3_check_loss_before=None, v3_check_loss_after=None, v3_candidate_norm=None,
                  v3_n_fit=int(len(self._v3_fit)), v3_n_check=int(len(self._v3_check)))
        if float(weights.sum().item()) <= EPS and not ctx['safe_mode_triggered']:
            saved = p2v(self.model.parameters()).detach().clone()
            was_training = self.model.training
            try:
                with self._isolated_root_randomness(round_idx + ROUND_SEED_OFFSET):
                    cand = self.local_train(self.theta, self._v3_fit, split='val')
                before = self._v3_loss(self.theta)
                after = (self._v3_loss(self.theta + cand) if bool(torch.isfinite(cand).all().item())
                         else float('nan'))
            finally:
                v2p(saved, self.model.parameters())
                self.model.train(was_training)
            v3.update(v3_fallback_checked=True, v3_check_loss_before=before, v3_check_loss_after=after,
                      v3_candidate_norm=float(cand.norm().item()))
            if accept(before, after) and float(cand.norm().item()) > EPS:
                ctx['fallback_delta'] = cand.detach().clone()
                ctx['safe_mode_triggered'] = True
                ctx['decision'] = 'v3_validated_root_fallback'
                ctx['logs']['safe_mode_triggered'] = True
                ctx['logs']['safe_mode_reason'] = 'v3_no_surviving_client_weight_check_passed'
                ctx['logs']['fallback_mode'] = 'v3_root_half'
                ctx['logs']['fallback_root_weight'] = 1.
                ctx['logs']['fallback_root_delta_norm'] = float(cand.norm().item())
                v3['v3_fallback_accepted'] = True
        ctx['logs'].update(v3)
        return weights, after_root, ctx
