"""FedEdgeFixFL = rare_event_experiment.RareEventFL (unchanged) + FedEdge free-rider handling + read-only instrumentation.

Why (fl.py, unchanged): FL.fededge runs cfg.edge_iters (= 2) edge aggregations per round and calls client_update for
every client of the edge in EACH of them; a free-rider (fl.py:108-109) returns the full previous global update g every
time. Per edge e with free-rider weight share p_e the edge model therefore gains K * p_e * g, and the cloud average gains
K * p_t * g with p_t = free-rider sample-weight share of the round's selected clients (exact, see fr_coefficient).
FedAvg gains p_t * g. With K = 2 the free-rider component is multiplied by 2 p_t per round (FR 90%: about 1.8).

fr_mode (cfg.fededge_fr_mode; used ONLY when cfg.method == 'fededge' and cfg.attack == 'fr'):
  original  FL.fededge unchanged (reference / reproduction)
  first     a free-rider submits g in the FIRST edge aggregation of the round and a zero update (Delta = 0, its sample
            weight kept) in the later ones: it copies the previous global update once per round, as in FedAvg
  split     a free-rider submits g / K in each of the K edge aggregations
Both make the round's free-rider component p_t * g (same as FedAvg). They differ only in WHERE the shift enters: with
'first' the honest clients of edge iteration 2 start from a model that already contains p_e * g, with 'split' from one
that contains p_e * g / 2. Honest clients are called in the same order with the same RNG stream in all three modes;
every other method (and FedEdge without FR) runs FL.round / FL.fededge unchanged.

Instrumentation (all methods): per round, local_train calls, local SGD steps, local-training time and round time
(CUDA-synchronised), selected clients, free-rider weight share p_t, the global update norm ||Delta_t||, its ratio to
||Delta_{t-1}|| and the projection coefficient <Delta_t, Delta_{t-1}> / ||Delta_{t-1}||^2. True free-rider identities
(self.mal) are read only for these statistics, never in a training or aggregation decision beyond fl.py's own attack.
"""
import time

import numpy as np
import torch

from rare_event_experiment import RareEventFL

MODES = ('original', 'first', 'split')


def fr_coefficient(n_i, sel, mal, edges, edge_iters, mode):
    """exact coefficient of g in the cloud update contributed by free-riders (pure numpy; used by the selftest)."""
    sel = np.asarray(sel)
    w = np.asarray(n_i, dtype=float)
    total, coef = w[sel].sum(), 0.
    for e in np.unique(edges[sel]):
        cl = sel[edges[sel] == e]
        we = w[cl].sum()
        pe = sum(w[i] for i in cl if i in mal) / we
        per_round = edge_iters * pe if mode == 'original' else pe
        coef += we / total * per_round
    return coef


class FedEdgeFixFL(RareEventFL):
    def __init__(self, cfg):
        mode = getattr(cfg, 'fededge_fr_mode', 'original')
        if mode not in MODES:
            raise ValueError(f'fededge_fr_mode {mode!r} not in {MODES}')
        if mode != 'original' and cfg.method != 'fededge':
            raise ValueError('fededge_fr_mode applies to FedEdge only')
        super().__init__(cfg)
        self.ff_mode = mode
        self.ff_rounds = []
        self._ff_reset()

    # ---------------------------------------------------------------- instrumentation
    def _sync(self):
        if self.dev.type == 'cuda':
            torch.cuda.synchronize(self.dev)

    def _ff_reset(self):
        self._ff = dict(local_calls=0, local_steps=0, local_seconds=0., clients=set())

    def local_train(self, start, idx, *a, **k):
        self._sync()
        t0 = time.perf_counter()
        out = super().local_train(start, idx, *a, **k)
        self._sync()
        self._ff['local_seconds'] += time.perf_counter() - t0
        self._ff['local_calls'] += 1
        self._ff['local_steps'] += self.cfg.local_epochs * max(1, len(idx) // self.cfg.batch)
        return out

    def client_update(self, i, start):
        self._ff['clients'].add(int(i))
        return super().client_update(i, start)

    def round(self, round_idx):
        self._ff_reset()
        g_prev = self.last_global.detach().clone()
        theta0 = self.theta.detach().clone()
        self._sync()
        t0 = time.perf_counter()
        info = super().round(round_idx)
        self._sync()
        seconds = time.perf_counter() - t0
        delta = (self.theta - theta0).float()
        sel = sorted(self._ff['clients'])
        w = self.n_i
        fr = self.cfg.attack == 'fr'
        p = float(sum(w[i] for i in sel if i in self.mal) / max(1e-12, sum(w[i] for i in sel))) if fr and sel else 0.
        gn = float(g_prev.float().norm())
        dn = float(delta.norm())
        row = dict(round=round_idx + 1, n_selected=len(sel), n_fr_selected=sum(1 for i in sel if i in self.mal) if fr
                   else 0, fr_weight_share=p, update_norm=dn, prev_update_norm=gn,
                   norm_ratio=dn / gn if gn > 0 else None,
                   proj_coef=float(delta @ g_prev.float()) / gn ** 2 if gn > 0 else None,
                   fr_coef_expected=(fr_coefficient(w, np.asarray(sel), self.mal, self.edges, self.cfg.edge_iters,
                                                    self.ff_mode) if self.cfg.method == 'fededge'
                                     else p) if fr and sel else 0.,
                   local_calls=self._ff['local_calls'], local_steps=self._ff['local_steps'],
                   local_seconds=self._ff['local_seconds'], round_seconds=seconds, finite=bool(torch.isfinite(delta).all()))
        self.ff_rounds.append(row)
        return info

    # ---------------------------------------------------------------- FedEdge with per-round free-riding
    def fededge(self, sel):
        if self.ff_mode == 'original' or self.cfg.attack != 'fr':
            return super().fededge(sel)
        K = self.cfg.edge_iters
        new, tot = torch.zeros_like(self.theta), 0.
        for e in np.unique(self.edges[sel]):                     # same loop and order as FL.fededge
            cl = sel[self.edges[sel] == e]
            we = torch.as_tensor(self.n_i[cl], device=self.dev)
            th = self.theta
            for k in range(K):
                U = torch.stack([self._edge_update(i, th, k, K) for i in cl])
                th = th + (we[:, None] * U).sum(0) / we.sum()
            new, tot = new + we.sum() * th, tot + we.sum()
        return new / tot - self.theta

    def _edge_update(self, i, th, k, K):
        if i in self.mal and self.cfg.attack == 'fr':
            self._ff['clients'].add(int(i))
            g = self.last_global
            if self.ff_mode == 'first':
                return g.clone() if k == 0 else torch.zeros_like(g)
            return g / K                                         # 'split'
        return self.client_update(i, th)
