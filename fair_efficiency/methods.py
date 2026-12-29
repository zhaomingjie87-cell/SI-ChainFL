"""SI-ChainFL + TaskGate world for the fair-efficiency comparison (timing hooks only; every override calls super()).

TrustAnchoredSIChainFL(trust_variant = 'trust_soft_task_gate') is the frozen TaskGate implementation
(trust_anchored_sichainfl.py). Its si_round is a variant copy of the calibrated SI round with, in addition:
  trusted-root update  : local_train(theta, root, split='val') under isolated RNG (FLTrust root subset, 100 val rows)
  root cosine / trust  : trust = max(0, cos(update, root update)), soft factor trust^gamma (gamma = 1)
  task gate            : one forward pass over the validation set per candidate + one baseline pass; candidates with
                         task-utility gain <= 0 lose their weight (rejected mass discarded, never renormalised).
Phase mapping (same exclusive timer as SI-ChainFL):
  contribution = FL.quality + grouped Shapley estimator (as SI-ChainFL) + trusted-root update + task-gate utility
                 (the latter two also as informational sub-timings `trusted_root_update`, `task_gate_utility`)
  consensus    = validator votes + Committee.admit / commit (as SI-ChainFL)
  aggregation  = the remainder of si_round (Phi, psi, rho, root cosine / trust transform, weights, clipping, sum)
"""
import time

from runtime_scalability.methods import _Timed

# frozen TaskGate configuration (run_trust_soft_task_gate._configuration / run_trust_anchored_sichainfl_ablation._config)
FROZEN = dict(trust_variant='trust_soft_task_gate', trust_soft_gamma=1.0, trust_threshold=0.0, rescue_weight_eps=1e-12)
FROZEN_UTILITY = dict(rare_lambda=.5, rare_event_mae_weight=.75, rare_auprc_weight=.20, rare_mcc_weight=.05)


def apply_frozen(cfg):
    """set the frozen TaskGate fields on a clean SI-ChainFL config; refuse if the frozen utility differs."""
    for k, v in FROZEN.items():
        setattr(cfg, k, v)
    bad = {k: getattr(cfg, k, None) for k, v in FROZEN_UTILITY.items() if getattr(cfg, k, None) != v}
    if bad or getattr(cfg, 'rare_utility', None) != 'full' or cfg.dp != 'none' or cfg.rho0_mode != 'fixed':
        raise RuntimeError(f'frozen TaskGate prerequisites differ: utility {bad}, rare_utility={cfg.rare_utility}, '
                           f'dp={cfg.dp}, rho0_mode={cfg.rho0_mode}')
    return cfg


def make_taskgate_class():
    from trust_anchored_sichainfl import TrustAnchoredSIChainFL

    class TimedTaskGate(TrustAnchoredSIChainFL):
        def __init__(self, cfg, timer):
            super().__init__(cfg)
            self.timer = timer
            self.shap = _Timed(self.shap, timer, 'contribution', count='estimator_calls')
            self.chain = _Timed(self.chain, timer, 'consensus', methods=('admit', 'commit'))

        def quality(self, i):
            with self.timer.phase('contribution'):
                self.timer.add_count('quality_calls')
                return super().quality(i)

        def votes(self, valuer, updates):
            with self.timer.phase('consensus'):
                self.timer.add_count('votes_calls')
                return super().votes(valuer, updates)

        def local_train(self, *a, **k):
            if self.timer.active is not None:          # client updates (phase 'local' open): pass through
                return super().local_train(*a, **k)
            with self.timer.phase('contribution'), self.timer.subphase('trusted_root_update'):
                self.timer.add_count('trusted_root_updates')
                return super().local_train(*a, **k)

        def _scaled_task_gate_gains(self, selected, used_updates, pre_weights, candidate_mask, quality):
            n = int(candidate_mask.sum().item())
            with self.timer.phase('contribution'), self.timer.subphase('task_gate_utility'):
                self.timer.add_count('task_gate_candidates', n)
                self.timer.add_count('task_gate_forward_passes', n + 1 if n else 0)
                return super()._scaled_task_gate_gains(selected, used_updates, pre_weights, candidate_mask, quality)

        def si_round(self, round_idx, selected, updates):
            before = self.timer.t['contribution'] + self.timer.t['consensus']
            self.timer.sync()
            t0 = time.perf_counter()
            out = super().si_round(round_idx, selected, updates)
            self.timer.sync()
            total = time.perf_counter() - t0
            inner = self.timer.t['contribution'] + self.timer.t['consensus'] - before
            self.timer.t['aggregation'] += total - inner           # never clipped: closure is checked per round
            return out

    return TimedTaskGate
