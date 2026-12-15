"""HSR-105 wrapper around the existing FL class (fl.py, unchanged).

HSR105FL only (1) swaps in HSR105Data and (2) RECORDS what the existing methods do: per-client training
loss, selected / malicious clients, aggregation weights, and for SI-ChainFL the Shapley scores, admitted
clients, malicious aggregation weight and clip statistics. No aggregation rule, attack or training step is
re-implemented: client_update, round, si_round and evaluate are the fl.py methods, called via super().
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import vector_to_parameters as v2p

import fl as flmod
from hsr105_data import HSR105Data


class HSR105FL(flmod.FL):
    def __init__(s, cfg):
        original = flmod.load_data
        flmod.load_data = lambda c, r: HSR105Data(c, r)   # FL.__init__ resolves load_data in fl's namespace
        try:
            super().__init__(cfg)
        finally:
            flmod.load_data = original
        s._losses, s._round = None, None
        base_loss = s.d.loss

        def loss(out, t):                                   # same loss; only the value is recorded
            value = base_loss(out, t)
            if s._losses is not None:
                s._losses.append(value.detach().float())
            return value
        s.d.loss = loss

    # ---------------------------------------------------------------- recording hooks (no behaviour change)
    def client_update(s, i, start):
        s._losses = []
        U = super().client_update(i, start)
        losses, s._losses = s._losses, None
        if s._round is not None and i not in s._round['clients']:          # FedEdge calls a client edge_iters times
            s._round['clients'][i] = dict(train_loss=float(torch.stack(losses).mean()) if losses else None,
                                          update_norm=float(U.norm()))
            s._round['updates'][i] = U.detach()
        return U

    def si_round(s, t, sel, U):
        cfg = s.cfg
        before = s.Phi[sel].clone()
        norms = U.norm(dim=1)
        delta, info = super().si_round(t, sel, U)
        Phi = s.Phi[sel].clamp_min(0)
        psi = Phi / Phi.max().clamp_min(1e-12)
        admitted = torch.as_tensor(np.isin(sel, info['A']), device=s.dev)
        w = psi * admitted
        w = w / (w.sum() + 1e-12)                                           # = fl.py si_round weights (Eq. 30)
        s._round['si'] = dict(shapley_phi=((s.Phi[sel] - cfg.gamma * before) / (1 - cfg.gamma)).tolist(),
                              shapley_Phi=s.Phi[sel].tolist(), weights=w.tolist(), admitted=info['A'],
                              clip=dict(C=cfg.clip, mean_norm_before_dp=float(norms.mean()),
                                        max_norm_before_dp=float(norms.max()),
                                        frac_clipped_before_dp=float((norms > cfg.clip).float().mean())),
                              dp=cfg.dp, noise_mult=cfg.noise_mult if cfg.dp == 'local' else 0.)
        return delta, info

    @torch.no_grad()
    def val_mse(s):
        v2p(s.theta, s.model.parameters()); s.model.eval()
        total, n = 0., s.d.n['val']
        for b in np.array_split(np.arange(n), max(1, n // 2048)):
            inp, t = s.d.get('val', b)
            total += float(F.mse_loss(s.model(*inp)[0].float(), t['y'].float(), reduction='sum'))
        return total / n

    def _round_record(s, t, info, seconds):
        r, cfg = s._round, s.cfg
        sel = sorted(int(i) for i in r['clients'])
        mal = sorted(int(i) for i in set(sel) & s.mal)
        n_i = s.n_i[sel]
        if cfg.method in ('si', 'sichainfl'):
            weights = r['si']['weights']
        elif cfg.method in ('fedavg', 'fedprox', 'fedsage'):
            weights = (n_i / n_i.sum()).tolist()                              # sample-size FedAvg weights
        else:
            weights = None                                  # FedEdge / P2FMS / FLTrust / RAGA: rule-internal weights
        hon = [r['clients'][i]['train_loss'] for i in sel if i not in s.mal and r['clients'][i]['train_loss'] is not None]
        bad = [r['clients'][i]['train_loss'] for i in mal if r['clients'][i]['train_loss'] is not None]
        U = r['updates']
        honest_mean = torch.stack([U[i] for i in sel if i not in s.mal]).mean(0) if len(sel) > len(mal) else None
        cos = lambda ids: (float(torch.stack([F.cosine_similarity(U[i], honest_mean, dim=0) for i in ids]).mean())
                           if ids and honest_mean is not None else None)
        rec = dict(round=t + 1, seconds=seconds, selected_clients=sel, malicious_selected=mal,
                   train_loss=float(np.mean([v for v in (hon + bad)])) if hon + bad else None,
                   train_loss_honest=float(np.mean(hon)) if hon else None,
                   train_loss_malicious=float(np.mean(bad)) if bad else None,
                   cos_to_honest_mean_honest=cos([i for i in sel if i not in s.mal]),
                   cos_to_honest_mean_malicious=cos(mal),
                   aggregation_weights=weights,
                   malicious_weight=(float(sum(w for i, w in zip(sel, weights) if i in s.mal)) if weights else None),
                   fedavg_malicious_weight=float(s.n_i[mal].sum() / n_i.sum()) if sel else None,
                   theta_finite=bool(torch.isfinite(s.theta).all()))
        rec.update({k: info[k] for k in ('n_admit', 'mal_admit', 'shapley_time') if k in info})
        if 'si' in r:
            rec['si'] = r['si']
        return rec

    def run_logged(s, log=print):
        rounds = []
        for t in range(s.cfg.rounds):
            s._round = dict(clients={}, updates={})
            if s.dev.type == 'cuda':
                torch.cuda.synchronize(s.dev)
            started = time.perf_counter()
            info = s.round(t)
            if s.dev.type == 'cuda':
                torch.cuda.synchronize(s.dev)
            seconds = time.perf_counter() - started
            rec = s._round_record(t, info, seconds)
            s._round = None
            rec.update({f'test_{k}': v for k, v in s.evaluate().items()}, val_mse=s.val_mse())
            rounds.append(rec)
            log(rec)
            if not rec['theta_finite']:
                raise FloatingPointError(f'non-finite global model after round {t + 1}')
        return rounds
