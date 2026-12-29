"""Phase2SIChainFL = BroadcastSIChainFL (broadcast_sweep, unchanged) + aggregate-level guard / candidate selection.

Inheritance (nothing is copied or edited): TrustAnchoredSIChainFL (core) <- DiagnosticSIChainFL (Phase 1: V0-V5 gate,
read-only diagnostics) <- BroadcastSIChainFL (broadcast rule 'admitted' | 'all') <- Phase2SIChainFL.

Per round, the core si_round computes ONCE: client updates, the isolated root update, Shapley phi, Phi (EMA), psi,
committee votes, detector, rho, calibrated weights and clipped updates. Phase2SIChainFL overrides only _trust_transform,
which the core calls exactly once per round BEFORE consensus:
  1. every candidate (name, beta, lambda_gate) runs the Phase 1 client-level TaskGate (_variant_task_gate) on that same
     shared state with its own pre-gate weights alpha and gains g_i: omega_i = alpha_i 1[g_i > 0] (no renormalisation);
     trust_i = (1 - beta) + beta max(0, cos_i) for valid updates, 0 for non-finite ones (Phase 1 trust_factor).
     Optional candidate E (P3D) = B restricted to detector-admitted clients (omega * detector; no renormalisation; the
     zero-mass rescue path of B cannot bypass the detector because rejected clients get weight 0).
  2. guard.py evaluates delta_c = eta * sum omega_c,i clipped_i on D_guard and selects (or no-op) BEFORE the block;
     without a guard (P0, P1, V0S) the single candidate is applied and the same metrics are logged as a SHADOW only.
  3. the returned weights are the selected omega_c * eta; the unchanged core then forms the delta, commits it through
     the committee (consensus thresholds unchanged) and broadcasts per the variant's rule.
Block binding: chain.commit is wrapped (observe + extend the digest, never the vote): the signed digest is
core_digest + H(record) with record = round, base-model hash, accepted clients, final weights, selected candidate, step
size, aggregate hash; the wrapper refuses a commit whose client set or proposed model differs from the record.
self.mal (true identities) is read only in _p2_offline (statistics after the decision), never in a decision path.
"""
import hashlib
import math
import time

import numpy as np
import torch

import rare_event_data as red
from broadcast_sweep.method import BroadcastSIChainFL
from cross_dataset_diagnosis.method import NAN, DiagnosticSIChainFL, _mean, _rate
from cross_dataset_phase2 import guard as G
from cross_dataset_phase2 import splits as SP
from shapley import ap_score
from trust_anchored_sichainfl import EPS


def tensor_sha(x):
    return hashlib.sha256(x.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()[:16]


P2_ROUND_KEYS = (
    'p2_variant', 'base_model_hash', 'rng_fingerprint', 'selected_base_equals_theta_fraction',
    'honest_base_equals_theta_fraction', 'malicious_base_equals_theta_fraction', 'honest_base_staleness_norm',
    'malicious_base_staleness_norm', 'guard_mae_before', 'guard_event_mae_before', 'guard_n_event', 'rare_evaluable',
    'guard_mode', 'guard_eval_count', 'guard_rejection_rate', 'all_candidates_rejected', 'selected_candidate',
    'selected_step_size', 'selected_overall_gain', 'selected_rare_gain', 'selected_update_norm', 'selected_norm_ratio',
    'selected_guard_pass', 'selected_rejection_reason', 'selected_detector_rejected_mass', 'candidate_eval_runtime',
    'shadow_guard_pass', 'shadow_rejection_reason', 'commit_bound_digest', 'commit_called', 'commit_ok_bound',
    'final_nonpositive_phi_mass', 'final_positive_phi_excluded', 'honest_weight_mass_zero_filled',
    'malicious_weight_mass_zero_filled', 'honest_weight_share', 'malicious_weight_share', 'dev_mae', 'dev_event_mae',
    'dev_event_mae_continuation', 'dev_auprc', 'dev_mcc', 'total_runtime')


class Phase2SIChainFL(BroadcastSIChainFL):
    def __init__(self, cfg):
        p2 = getattr(cfg, 'p2_params', None)
        if p2 is None:
            raise RuntimeError('Phase 2 parameters missing (cross_dataset_phase2.variants.configure)')
        super().__init__(cfg)
        self.p2 = dict(p2)
        self._p2_base_xd = dict(self.xd)
        self._p2_round = None
        self._p2_commit_record = None
        self._p2_commit_seen = None
        self._p2_info_keys = set()
        self._p2_infos = []
        self._p2_build_splits()
        commit = self.chain.commit

        def bound_commit(t, A, digest, theta_fp):
            rec = self._p2_commit_record
            if rec is None:
                raise RuntimeError('commit without a Phase 2 selection record')
            if [int(a) for a in A] != rec['accepted_clients']:
                raise RuntimeError(f'committed client set {list(A)} != selected {rec["accepted_clients"]}')
            if hashlib.sha256(bytes(theta_fp)).hexdigest() != rec['proposed_fp_sha256']:
                raise RuntimeError('proposed model fingerprint differs from the selected aggregate')
            extra = G.bind_digest({k: v for k, v in rec.items() if k != 'proposed_fp_sha256'}, digest)
            ok = commit(t, A, digest + extra, theta_fp)
            self._p2_commit_seen = dict(bound=extra.hex()[:32], ok=bool(ok))
            return ok
        self.chain.commit = bound_commit

    # ------------------------------------------------------------------ data partition
    def _p2_build_splits(self):
        d = self.d
        vc, vt = (np.asarray(x.cpu() if hasattr(x, 'cpu') else x) for x in d.S['val'])
        n_nodes = int(d.flow.shape[1])
        horizon = int(getattr(self.cfg, 'event_horizon', 1) or 1)
        sp = SP.build(vc, vt, n_nodes, d.w, horizon, int(self.cfg.seed))
        labels = d.surge.detach().cpu().numpy() > 0.5
        self._p2_cont = {}
        audit = {}
        for name in ('guard', 'dev'):
            c, t = sp[name]['c'], sp[name]['t']
            if name in d.S:
                raise RuntimeError(f'split {name} already exists')
            d.S[name] = (c, t)
            d.n[name] = int(len(c))
            cls = red.classify_forecasting_events(labels, (c, t), d.w, horizon)
            self._p2_cont[name] = torch.as_tensor(np.asarray(cls['continuation'], dtype=bool), device=self.dev)
            audit[name] = dict(SP.describe(name, c, t, labels[t, c], cls['continuation']),
                               pool_size=sp[name]['pool_size'], requested=sp[name]['requested'],
                               taken=sp[name]['taken'])
        root = np.unique(np.asarray(self.root, dtype=np.int64))
        audit['contrib'] = SP.describe('contrib (original val rows incl. root)', vc, vt, labels[vt, vc])
        audit['root'] = SP.describe('root', vc[root], vt[root], labels[vt[root], vc[root]])
        tc, tt = (np.asarray(x.cpu() if hasattr(x, 'cpu') else x) for x in d.S['test'])
        audit['test_time_overlap'] = dict(
            guard=int(len(set(np.unique(sp['guard']['t'])) & set(np.unique(tt)))),
            dev=int(len(set(np.unique(sp['dev']['t'])) & set(np.unique(tt)))))
        tr = np.asarray(d.S['train'][1].cpu() if hasattr(d.S['train'][1], 'cpu') else d.S['train'][1])
        audit['train_time_overlap'] = dict(guard=int(len(set(np.unique(sp['guard']['t'])) & set(np.unique(tr)))),
                                           dev=int(len(set(np.unique(sp['dev']['t'])) & set(np.unique(tr)))))
        audit['sample_overlap'] = SP.overlaps({'contrib': (vc, vt), 'guard': (sp['guard']['c'], sp['guard']['t']),
                                               'dev': (sp['dev']['c'], sp['dev']['t'])})
        audit['purge'] = sp['purge']
        audit['min_guard_events'] = SP.MIN_GUARD_EVENTS
        bad = [k for k, v in audit['sample_overlap'].items() if v] + \
              [f'test:{k}' for k, v in audit['test_time_overlap'].items() if v] + \
              [f'train:{k}' for k, v in audit['train_time_overlap'].items() if v]
        if bad:
            raise RuntimeError(f'Phase 2 split overlap: {bad} ({audit})')
        self.p2_split_audit = audit

    # ------------------------------------------------------------------ evaluation (no RNG, model restored by caller)
    @torch.no_grad()
    def _p2_metrics(self, theta, split, full=True):
        from torch.nn.utils import vector_to_parameters as v2p
        n = int(self.d.n[split])
        v2p(theta, self.model.parameters())
        self.model.eval()
        preds, scores, ys, ss = [], [], [], []
        for b in np.array_split(np.arange(n), max(1, n // 2048)):
            inp, tg = self.d.get(split, b)
            out = self.model(*inp)
            preds.append(out[0].float().reshape(-1))
            scores.append(out[1].float().reshape(-1))
            ys.append(tg['y'].float().reshape(-1))
            ss.append(tg['s'].bool().reshape(-1))
        pred, score, y, ev = torch.cat(preds), torch.cat(scores), torch.cat(ys), torch.cat(ss)
        finite = bool(torch.isfinite(pred).all().item() and torch.isfinite(score).all().item())
        err = (pred - y).abs()
        cont = self._p2_cont[split]
        out = dict(finite=finite, mae=float(err.mean().item()), n_event=int(ev.sum().item()),
                   event_mae=float(err[ev].mean().item()) if ev.any() else NAN,
                   event_mae_continuation=float(err[cont].mean().item()) if cont.any() else NAN,
                   auprc=NAN, mcc=NAN)
        if full and ev.any() and finite:
            prob = score.sigmoid()
            out['auprc'] = float(ap_score(prob, ev, torch.ones_like(ev)).item())
            if not ev.all():
                best = -float('inf')
                for th in torch.linspace(1., 0., 201, device=self.dev):          # same grid as Phase 1 / core
                    best = max(best, self._mcc(prob, ev, float(th.item())))
                out['mcc'] = best if math.isfinite(best) else NAN
        return out

    def _p2_eval(self, theta, split, full=True):
        return self._xd_restore(self._p2_metrics, theta, split, full)

    # ------------------------------------------------------------------ the aggregate-level decision
    def _trust_transform(self, round_idx, selected, updates, original_weights, accumulated, rho, original_clip_bound,
                         *, psi=None, original_si_raw_scores=None, task_quality=None):
        t0 = time.perf_counter()
        p2, lr = self.p2, float(self.cfg.server_lr)
        kw = dict(psi=psi, original_si_raw_scores=original_si_raw_scores, task_quality=task_quality)
        args = (round_idx, selected, updates, original_weights, accumulated, rho, original_clip_bound)
        if self._xd_committee is None:
            raise RuntimeError('committee mask not captured before the trust transform')
        detector = (accumulated.clamp_min(0.) > 0.).detach().cpu().numpy() & np.asarray(self._xd_committee, bool)
        det_t = torch.as_tensor(detector, device=self.dev)
        root = self._root_update
        root_norm = float(root.norm().item()) if root is not None else NAN
        base = self._p2_eval(self.theta, 'guard')
        rare_eval = base['n_event'] >= SP.MIN_GUARD_EVENTS
        gated = []
        if p2['guard'] == 'none':
            name, beta, lam = p2['candidates'][0]
            self.xd = dict(self._p2_base_xd)
            self._xd_rows = []
            w, upd, ctx = super()._trust_transform(*args, **kw)          # Phase 1: core for V0S, variant for V4 base
            gated.append(dict(name=name, beta=float(beta), lam=float(lam), w=w, upd=upd, ctx=ctx,
                              rows=list(self._xd_rows), detector_only=False))
        else:
            for name, beta, lam in p2['candidates']:
                self.xd = dict(self._p2_base_xd, root_trust_beta=float(beta), lambda_gate=float(lam))
                self._xd_rows = []
                w, upd, ctx = DiagnosticSIChainFL._variant_task_gate(self, *args, **kw)
                gated.append(dict(name=name, beta=float(beta), lam=float(lam), w=w, upd=upd, ctx=ctx,
                                  rows=list(self._xd_rows), detector_only=False))
            if p2['detector_cand']:
                b = next(g for g in gated if g['name'] == 'B')
                gated.append(dict(b, name='E', w=b['w'] * det_t.to(b['w'].dtype), detector_only=True))
        upd = gated[0]['upd']
        for g in gated[1:]:
            if not torch.equal(g['upd'], upd):
                raise RuntimeError('candidates must share the same clipped client updates')
        phi_pos = (accumulated > 0.).detach()

        def evaluate(g, step):
            w = g['w'] * float(step)
            delta = (w[:, None] * upd).sum(0)
            finite = bool(torch.isfinite(delta).all().item())
            norm = float((lr * delta).norm().item()) if finite else NAN
            m = self._p2_eval(self.theta + lr * delta, 'guard') if finite else dict(
                finite=False, mae=NAN, event_mae=NAN, event_mae_continuation=NAN, auprc=NAN, mcc=NAN, n_event=0)
            row = dict(name=g['name'], beta=g['beta'], lambda_gate=g['lam'], step=float(step),
                       detector_only=g['detector_only'], weight_sum=float(w.sum().item()), norm=norm,
                       norm_ref=float(self.cfg.clip), norm_bound=float(p2['kappa_norm']) * float(self.cfg.clip),
                       root_norm=root_norm, norm_ratio=norm / max(root_norm, EPS) if math.isfinite(norm) else NAN,
                       finite=finite and m['finite'], mae=m['mae'], event_mae=m['event_mae'],
                       event_mae_continuation=m['event_mae_continuation'], auprc=m['auprc'], mcc=m['mcc'],
                       overall_gain=G.rel_gain(base['mae'], m['mae']),
                       rare_gain=G.rel_gain(base['event_mae'], m['event_mae']),
                       detector_rejected_mass=float((w * (~det_t).to(w.dtype)).sum().item()),
                       nonpositive_phi_mass=float((w * (~phi_pos).to(w.dtype)).sum().item()),
                       n_accepted=int((w > 0).sum().item()), weights=[float(x) for x in w.detach().cpu().tolist()])
            return row, w, delta

        evaluated, store = [], []
        steps = [1.0] if p2['guard'] == 'none' else [float(s) for s in p2['step_sizes']]
        for step in steps:
            for g in gated:
                row, w, delta = evaluate(g, step)
                evaluated.append(row)
                store.append((g, w, delta))
            if p2['guard'] == 'none':
                break
            if any(not G.assess(r, base, p2, rare_eval) for r in evaluated if r['step'] == step):
                break
        if p2['guard'] == 'none':
            reasons = [G.assess(r, base, dict(p2, guard='mae'), rare_eval) for r in evaluated]     # shadow verdict
            chosen = 0
        else:
            chosen, reasons = G.select(evaluated, base, p2, rare_eval)
        for r, why in zip(evaluated, reasons):
            r['guard_pass'] = not why
            r['rejection_reason'] = '|'.join(why)
        primary = next((i for i, (g, _, _) in enumerate(store) if g['name'] == 'B'), 0)
        if chosen is None:
            g, w_final, step = store[primary][0], torch.zeros_like(store[primary][1]), 0.0
        else:
            g, w_final, _ = store[chosen]
            step = evaluated[chosen]['step']
        self.xd = dict(self._p2_base_xd, root_trust_beta=g['beta'], lambda_gate=g['lam'])
        self._xd_rows = list(g['rows'])
        logs = dict(g['ctx']['logs'])
        wl = [float(x) for x in w_final.detach().cpu().tolist()]
        logs.update(effective_weight_values_before_consensus=wl, n_effective=int(sum(x > 0 for x in wl)),
                    surviving_weight_mass=float(sum(wl)),
                    task_gate_client_diagnostics=[dict(r, final_weight=wl[r['position']])
                                                  for r in logs['task_gate_client_diagnostics']])
        decision = g['ctx']['decision'] if chosen is not None else 'p2_all_candidates_rejected'
        if chosen is not None and sum(wl) <= EPS:
            decision = 'trust_no_effective_weight'
        ctx = dict(g['ctx'], decision=decision, logs=logs)
        delta_final = (w_final[:, None] * upd).sum(0)
        accepted = np.asarray(selected)[(w_final > 0).detach().cpu().numpy()]
        rec = G.commit_record(round_idx, tensor_sha(self.theta), accepted.tolist(),
                              [x for x in wl if x > 0], g['name'] if chosen is not None else None, step,
                              tensor_sha(delta_final))
        proposed = self.theta + lr * delta_final
        rec['proposed_fp_sha256'] = hashlib.sha256(proposed[self.fp_idx].cpu().numpy().tobytes()).hexdigest()
        self._p2_commit_record = rec
        runtime = time.perf_counter() - t0
        if p2['guard'] == 'none':                        # shadow evaluation is diagnostic, not part of P0 / P1 / V0S
            self._xd_overhead += runtime
        self._p2_round = dict(base=base, rare_evaluable=rare_eval, candidates=evaluated, chosen=chosen, step=step,
                              selected=g['name'] if chosen is not None else None, runtime=runtime,
                              phi_pos=phi_pos.detach().cpu().tolist(), detector=detector.tolist())
        return w_final, upd, ctx

    # ------------------------------------------------------------------ round wrappers
    def round(self, round_idx):
        info = super().round(round_idx)
        self._p2_info_keys |= set(info)
        # the exact round info (before the core loop merges the test evaluation into its history row)
        self._p2_infos.append(dict(round=round_idx + 1, **{k: v for k, v in info.items() if k != 'A'}))
        return info

    def si_round(self, round_idx, selected, updates):
        t_start = time.perf_counter()
        sel = [int(c) for c in selected]
        theta_hash = tensor_sha(self.theta)
        base_eq = [bool(torch.equal(self.base[c], self.theta)) for c in sel]
        base_gap = [float((self.base[c] - self.theta).norm().item()) for c in sel]
        rng_fp = hashlib.sha256(repr(self.rng.bit_generator.state).encode()).hexdigest()[:12]
        self._p2_round = None
        self._p2_commit_record = None
        self._p2_commit_seen = None
        self._xd_overhead += time.perf_counter() - t_start
        delta, info = super().si_round(round_idx, selected, updates)
        t1 = time.perf_counter()
        r = self._p2_round
        if r is None:
            raise RuntimeError('Phase 2 decision record missing (trust transform not called)')
        dev = self._p2_eval(self.theta + float(self.cfg.server_lr) * delta, 'dev')
        cands = r['candidates']
        sel_row = cands[r['chosen']] if r['chosen'] is not None else None
        shadow = cands[0] if self.p2['guard'] == 'none' else None
        weights = [float(x) for x in info.get('aggregation_weights') or [0.] * len(sel)]
        off = self._p2_offline(sel, weights, base_eq, base_gap, cands)
        seen = self._p2_commit_seen
        info.update(
            p2_variant=getattr(self.cfg, 'xd_variant', None), base_model_hash=theta_hash, rng_fingerprint=rng_fp,
            selected_base_equals_theta_fraction=_rate(base_eq), guard_mae_before=r['base']['mae'],
            guard_event_mae_before=r['base']['event_mae'], guard_n_event=r['base']['n_event'],
            rare_evaluable=r['rare_evaluable'], guard_mode=self.p2['guard'], guard_eval_count=len(cands),
            guard_rejection_rate=_rate(not c['guard_pass'] for c in cands) if self.p2['guard'] != 'none' else NAN,
            all_candidates_rejected=r['chosen'] is None, selected_candidate=r['selected'],
            selected_step_size=r['step'],
            selected_overall_gain=sel_row['overall_gain'] if sel_row else NAN,
            selected_rare_gain=sel_row['rare_gain'] if sel_row else NAN,
            selected_update_norm=sel_row['norm'] if sel_row else 0.,
            selected_norm_ratio=sel_row['norm_ratio'] if sel_row else 0.,
            selected_guard_pass=sel_row['guard_pass'] if sel_row else False,
            selected_rejection_reason=sel_row['rejection_reason'] if sel_row else 'all_candidates_rejected',
            selected_detector_rejected_mass=sel_row['detector_rejected_mass'] if sel_row else 0.,
            candidate_eval_runtime=r['runtime'],
            shadow_guard_pass=shadow['guard_pass'] if shadow else NAN,
            shadow_rejection_reason=shadow['rejection_reason'] if shadow else '',
            commit_bound_digest=seen['bound'] if seen else '', commit_called=seen is not None,
            commit_ok_bound=seen['ok'] if seen else NAN,
            final_nonpositive_phi_mass=float(sum(w for w, p in zip(weights, r['phi_pos']) if not p)),
            final_positive_phi_excluded=int(sum(1 for w, p in zip(weights, r['phi_pos']) if p and w <= 0)),
            dev_mae=dev['mae'], dev_event_mae=dev['event_mae'], dev_event_mae_continuation=dev['event_mae_continuation'],
            dev_auprc=dev['auprc'], dev_mcc=dev['mcc'], p2_candidates=cands, **off)
        self._xd_overhead += time.perf_counter() - t1
        info['total_runtime'] = time.perf_counter() - t_start
        return delta, info

    def _p2_offline(self, sel, weights, base_eq, base_gap, cands):
        """statistics with the TRUE identities, computed after the decision (never fed back)."""
        mal = [c in self.mal for c in sel]
        hon = [i for i in range(len(sel)) if not mal[i]]
        bad = [i for i in range(len(sel)) if mal[i]]
        total = sum(weights)
        hm = sum(weights[i] for i in hon)
        mm = sum(weights[i] for i in bad)
        for c in cands:
            w = c['weights']
            c['honest_mass'] = sum(w[i] for i in hon)
            c['malicious_mass'] = sum(w[i] for i in bad)
        return dict(honest_base_equals_theta_fraction=_rate(base_eq[i] for i in hon),
                    malicious_base_equals_theta_fraction=_rate(base_eq[i] for i in bad),
                    honest_base_staleness_norm=_mean(base_gap[i] for i in hon),
                    malicious_base_staleness_norm=_mean(base_gap[i] for i in bad),
                    honest_weight_mass_zero_filled=hm, malicious_weight_mass_zero_filled=mm,
                    honest_weight_share=hm / total if total > EPS else NAN,
                    malicious_weight_share=mm / total if total > EPS else NAN)
