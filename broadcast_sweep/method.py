"""BroadcastSIChainFL: DiagnosticSIChainFL (Phase 1, unchanged) + the broadcast rule of broadcast_sweep.variants.

The ONLY behavioural change is the client list returned in info['A'], which FL.round (fl.py, unchanged) uses as
    for i in info['A']: base[i] = theta          # after theta <- theta + server_lr * delta
  'admitted'  info['A'] is left exactly as the core si_round computed it (original rule);
  'all'       info['A'] = every client, every round (also no-op / consensus-failed rounds, where theta is unchanged,
              i.e. the last committed model is re-sent).
The aggregate delta, weights, Shapley values, committee, consensus and every logged core field are produced by the
unchanged parent classes before info['A'] is replaced.

Read-only diagnostics (keys prefixed bs_), measured BEFORE the round's training uses the bases:
  base age      rounds since the client last received the global model (0 = it trains from the current theta)
  base gap      || base_i - theta ||
  stale         age > 0
for the selected clients, and separately for honest / malicious ones (self.mal is read only here, never in a decision).
Invariant checked every round: a client with age 0 has base_i identical to theta (otherwise the age bookkeeping or the
broadcast did not happen as recorded) -> RuntimeError.
"""
import numpy as np
import torch

from cross_dataset_diagnosis.method import NAN, DiagnosticSIChainFL, _mean, _rate
from broadcast_sweep.variants import BROADCASTS

BS_KEYS = ('bs_broadcast_mode', 'bs_core_broadcast_count', 'bs_broadcast_count', 'bs_selected_base_age_mean',
           'bs_selected_base_age_max', 'bs_selected_stale_fraction', 'bs_selected_base_gap_mean',
           'bs_honest_base_age_mean', 'bs_honest_stale_fraction', 'bs_honest_base_gap_mean',
           'bs_malicious_base_age_mean', 'bs_malicious_stale_fraction')


def broadcast_mode(params):
    mode = (params or {}).get('broadcast')
    if mode not in BROADCASTS:
        raise RuntimeError(f'broadcast mode {mode!r} not in {BROADCASTS} (broadcast_sweep.variants.configure)')
    return mode


class BroadcastSIChainFL(DiagnosticSIChainFL):
    def __init__(self, cfg):
        mode = broadcast_mode(getattr(cfg, 'xd_params', None))     # refuse before any data is loaded
        super().__init__(cfg)
        self.bs_mode = mode
        self._bs_age = np.zeros(int(self.cfg.n_clients), dtype=np.int64)

    def _bs_before(self, selected):
        sel = [int(c) for c in selected]
        age = [int(self._bs_age[c]) for c in sel]
        gap = [float((self.base[c] - self.theta).norm().item()) for c in sel]
        for c, a, g in zip(sel, age, gap):
            if a == 0 and not torch.equal(self.base[c], self.theta):
                raise RuntimeError(f'client {c}: base age 0 but base != theta (gap {g:.3g}); broadcast bookkeeping '
                                   'broken')
        mal = [c in self.mal for c in sel]
        hon = [i for i in range(len(sel)) if not mal[i]]
        bad = [i for i in range(len(sel)) if mal[i]]
        return dict(
            bs_selected_base_age_mean=_mean(age), bs_selected_base_age_max=max(age) if age else NAN,
            bs_selected_stale_fraction=_rate(a > 0 for a in age), bs_selected_base_gap_mean=_mean(gap),
            bs_honest_base_age_mean=_mean(age[i] for i in hon), bs_honest_stale_fraction=_rate(age[i] > 0 for i in hon),
            bs_honest_base_gap_mean=_mean(gap[i] for i in hon),
            bs_malicious_base_age_mean=_mean(age[i] for i in bad),
            bs_malicious_stale_fraction=_rate(age[i] > 0 for i in bad))

    def broadcast_list(self, core_list):
        """the client list FL.round broadcasts to; 'admitted' returns the core list unchanged."""
        if self.bs_mode == 'all':
            return list(range(int(self.cfg.n_clients)))
        return list(core_list)

    def si_round(self, round_idx, selected, updates):
        before = self._bs_before(selected)
        delta, info = super().si_round(round_idx, selected, updates)
        core = [int(c) for c in info['A']]
        out = self.broadcast_list(core)
        info['A'] = out
        self._bs_age += 1                       # FL.round sets base[i] = theta exactly for i in info['A']
        self._bs_age[np.asarray(out, dtype=np.int64)] = 0
        info.update(before, bs_broadcast_mode=self.bs_mode, bs_core_broadcast_count=len(set(core)),
                    bs_broadcast_count=len(set(out)), bs_core_broadcast_clients=sorted(set(core)))
        return delta, info
