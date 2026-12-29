"""DiagnosticSIChainFL: V0-V5 of the Phase 1 cross-dataset diagnosis (new class; no core file is edited).

V0      -> the unmodified TrustAnchoredSIChainFL._trust_transform (super), i.e. the original TaskGate.
V1-V5   -> _variant_task_gate: a line-by-line copy of the trust_soft_task_gate path of the core _trust_transform
           with the four parameters of variants.py inserted. With the original parameters it is checked against the
           core implementation in selftest.py (weights, updates, decision and every shared log field).
V4      -> only the value returned to the task gate by _task_utility_values is re-weighted; the Shapley estimator,
           committee votes and everything else use their own (unchanged) utility code paths.

Read-only diagnostics added to every round (keys prefixed xd_):
  committee mask (captured from this instance's chain.admit), per-client root cosine / trust factor / gate gain and
  its components (U_all, U_eMAE, U_AP, U_MCC), weight sums before / after the gate, honest / malicious statistics
  (self.mal is read ONLY in _xd_diagnostics, never in a decision path), FedAvg / final update norms, the joint
  aggregate task-utility gain, and validation metrics before / after the round on the INDEPENDENT validation subset
  (val minus the 100-sample trusted root). All evaluations run under no_grad, consume no RNG and restore the model.
"""
import math
import statistics
import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector as p2v
from torch.nn.utils import vector_to_parameters as v2p

from predictable_rare_utility import PredictableRareValuer
from rare_event_calibration import calibrated_updates
from shapley import ap_score
from trust_anchored_sichainfl import EPS, TrustAnchoredSIChainFL
from cross_dataset_diagnosis.variants import ORIGINAL, is_original

NAN = float('nan')


def _mean(xs):
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return sum(xs) / len(xs) if xs else NAN


def _std(xs):
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return statistics.pstdev(xs) if len(xs) > 1 else (0. if xs else NAN)


def _median(xs):
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return statistics.median(xs) if xs else NAN


def _rate(flags):
    flags = list(flags)
    return sum(map(bool, flags)) / len(flags) if flags else NAN


def effective_count(weights):
    """1 / sum(p^2) of the normalised weights; 0 when the weight mass is 0."""
    w = np.asarray([max(0., float(x)) for x in weights], dtype=float)
    mass = w.sum()
    if not np.isfinite(mass) or mass <= 0:
        return 0.
    p = w / mass
    return float(1. / np.square(p).sum())


def variant_weights(pre_weights, candidates, gains, gate_enabled, renorm_power):
    """omega of V0-V5 from alpha (pre_weights), candidate mask and gains. Returns (kept, weights, gate_pass)."""
    gate_pass = candidates & (gains > 0.)
    applied = gate_pass if gate_enabled else candidates
    kept = pre_weights * applied.to(pre_weights.dtype)
    mass = float(kept.sum().item())
    if renorm_power != 0. and math.isfinite(mass) and mass > EPS:
        weights = kept / (mass ** renorm_power)
    else:
        weights = kept
    return kept, weights, applied


def trust_factor(cosine, valid, beta, gamma):
    """(1 - beta) + beta * max(0, cos)^gamma for valid updates, 0 for invalid ones; beta = 1 is the original."""
    trust = cosine.clamp_min(0.)
    original = trust.pow(gamma)
    factor = original if beta == 1. else (1. - beta) + beta * original
    return trust, torch.where(valid, factor, torch.zeros_like(factor))


class DiagnosticSIChainFL(TrustAnchoredSIChainFL):
    def __init__(self, cfg):
        params = getattr(cfg, 'xd_params', None)
        if params is None:
            raise RuntimeError('variant parameters missing (cross_dataset_diagnosis.variants.configure)')
        super().__init__(cfg)
        self.xd = dict(params)
        self.xd_original = is_original(self.xd)
        self._xd_rows = []
        self._xd_committee = None
        self._xd_overhead = 0.
        root = np.unique(np.asarray(self.root, dtype=np.int64))
        self._xd_val_idx = np.setdiff1d(np.arange(self.d.n['val'], dtype=np.int64), root)
        chain_admit = self.chain.admit

        def admit(*args, **kwargs):                       # observe only; the mask returned is unchanged
            out = chain_admit(*args, **kwargs)
            self._xd_committee = np.asarray(out, dtype=bool).copy()
            return out
        self.chain.admit = admit

    # ------------------------------------------------------------------ V4 hook + component logging
    def _task_utility_values(self, baseline, candidate, summary, quality):
        values = super()._task_utility_values(baseline, candidate, summary, quality)
        valuer = PredictableRareValuer(
            self.cfg, baseline['score'], (candidate['score'] - baseline['score'])[None], baseline['regression'],
            (candidate['regression'] - baseline['regression'])[None], baseline['target'], baseline['event'],
            baseline['continuation'], summary[None], quality[None])
        coal = torch.as_tensor([[0.], [1.]], device=self.dev, dtype=baseline['score'].dtype)
        comp = {name: valuer.__getattribute__(fn)(coal).detach().cpu().tolist() for name, fn in (
            ('emae', 'event_mae_utility'), ('ap', 'auprc_utility'), ('mcc', 'mcc_utility'))}
        lam_r = 0. if self.cfg.rare_utility == 'without_rare' else float(self.cfg.rare_lambda)
        overall, rare, task = values['overall'], values['rare'], values['task']
        recon = [(1 - lam_r) * o + lam_r * r for o, r in zip(overall, rare)]
        used = task
        lam_g = float(self.xd['lambda_gate'])
        if lam_g != ORIGINAL['lambda_gate']:
            used = [(1 - lam_g) * o + lam_g * r for o, r in zip(overall, rare)]
            values = dict(values, task=used)
        self._xd_rows.append(dict(
            overall_gain=overall[1] - overall[0], rare_gain=rare[1] - rare[0],
            emae_gain=comp['emae'][1] - comp['emae'][0], ap_gain=comp['ap'][1] - comp['ap'][0],
            mcc_gain=comp['mcc'][1] - comp['mcc'][0], task_gain_shapley_lambda=task[1] - task[0],
            task_gain_used=used[1] - used[0],
            task_reconstruction_error=max(abs(a - b) for a, b in zip(recon, task))))
        return values

    # ------------------------------------------------------------------ variants
    def _trust_transform(self, round_idx, selected, updates, original_weights, accumulated, rho,
                         original_clip_bound, *, psi=None, original_si_raw_scores=None, task_quality=None):
        if self.xd_original:
            return super()._trust_transform(
                round_idx, selected, updates, original_weights, accumulated, rho, original_clip_bound,
                psi=psi, original_si_raw_scores=original_si_raw_scores, task_quality=task_quality)
        return self._variant_task_gate(
            round_idx, selected, updates, original_weights, accumulated, rho, original_clip_bound,
            psi=psi, original_si_raw_scores=original_si_raw_scores, task_quality=task_quality)

    def _variant_task_gate(self, round_idx, selected, updates, original_weights, accumulated, rho,
                           original_clip_bound, *, psi=None, original_si_raw_scores=None, task_quality=None):
        """trust_soft_task_gate path of TrustAnchoredSIChainFL._trust_transform with the V1-V5 parameters."""
        cfg, p = self.cfg, self.xd
        if cfg.trust_variant != 'trust_soft_task_gate':
            raise RuntimeError('variants are defined on trust_soft_task_gate only')
        if psi is None or original_si_raw_scores is None or task_quality is None:
            raise ValueError('Task gate requires existing SI scores and quality')
        root = self._root_update
        n = len(selected)
        root_norm = float(root.norm().item())
        root_valid = bool(torch.isfinite(root).all().item() and math.isfinite(root_norm) and root_norm > EPS)
        invalid = self._invalid_update_mask
        norms = updates.norm(dim=1)
        valid_clients = (~invalid) & torch.isfinite(norms) & (norms > EPS)
        cosine = torch.zeros(n, dtype=updates.dtype, device=self.dev)
        if root_valid:
            candidate = (updates * root[None, :]).sum(dim=1) / ((norms + EPS) * (root_norm + EPS))
            candidate = torch.where(torch.isfinite(candidate), candidate, torch.zeros_like(candidate))
            cosine = torch.where(valid_clients, candidate.clamp(-1., 1.), torch.zeros_like(candidate))
        trust, factor = trust_factor(cosine, valid_clients, float(p['root_trust_beta']), cfg.trust_soft_gamma)
        gate = valid_clients & (factor > 0.)
        original_admitted = original_weights > 0
        eligible = gate & original_admitted
        after_root = calibrated_updates(updates, original_clip_bound, rho)
        weighted = torch.where(eligible, original_weights * factor, torch.zeros_like(original_weights))
        weighted = torch.where(torch.isfinite(weighted), weighted, torch.zeros_like(weighted))

        original_mass = float(original_si_raw_scores.sum().item())
        normal_path = math.isfinite(original_mass) and original_mass > cfg.rescue_weight_eps
        zero_mass = math.isfinite(original_mass) and original_mass <= cfg.rescue_weight_eps
        soft_raw = weighted.clone()
        rescue_candidates = torch.zeros(n, dtype=torch.bool, device=self.dev)
        if normal_path:
            pre_raw, path_type = soft_raw, 'NORMAL'
        elif zero_mass:
            rescue_candidates = valid_clients & (factor > 0.) & (psi > 0.) & torch.isfinite(psi)
            sizes = torch.as_tensor(self.n_i[selected], dtype=psi.dtype, device=psi.device)
            rescue_scores = sizes * psi * factor
            pre_raw = torch.where(rescue_candidates & torch.isfinite(rescue_scores), rescue_scores,
                                  torch.zeros_like(rescue_scores))
            path_type = 'ZERO_MASS_RESCUE'
        else:
            pre_raw, path_type = torch.zeros_like(soft_raw), 'NONFINITE_SI_MASS'
        pre_mass = float(pre_raw.sum().item())
        if not math.isfinite(pre_mass):
            raise RuntimeError('Non-finite task-gate pre-gain mass')
        pre_weights = pre_raw / (pre_mass + EPS) if pre_mass > 0. else torch.zeros_like(pre_raw)
        candidates = pre_raw > 0.
        gains, utility_rows = self._scaled_task_gate_gains(selected, after_root, pre_weights, candidates,
                                                           task_quality)
        kept, weights, task_pass = variant_weights(pre_weights, candidates, gains, bool(p['task_gate_enabled']),
                                                   float(p['gate_renorm_power']))
        total = float(weights.sum().item())
        decision = ('invalid_root_reference' if not root_valid
                    else 'trust_no_effective_weight' if total <= EPS else cfg.trust_variant)

        def nullable(value, index):
            return float(value[index].item()) if bool(valid_clients[index].item()) else None

        logs = dict(
            trust_variant=cfg.trust_variant, trusted_root_split='val', root_reference_valid=root_valid,
            root_update_norm=root_norm if root_valid else None,
            root_cosines=[nullable(cosine, i) if root_valid else None for i in range(n)],
            trust_scores=[float(v) for v in trust.detach().cpu().tolist()],
            trusted_gate_pass=gate.detach().cpu().tolist(),
            original_aggregation_weights=original_weights.detach().cpu().tolist(),
            trust_multipliers=factor.detach().cpu().tolist(),
            final_unnormalized_weights=[float(v) if math.isfinite(float(v)) else None   # core: post-gate weights
                                        for v in kept.detach().cpu().tolist()],
            original_admission_mask=original_admitted.detach().cpu().tolist(),
            invalid_client_updates=invalid.detach().cpu().tolist(),
            raw_client_update_norms=self._raw_update_norms,
            n_effective=int((weights > 0).sum().item()),
            safe_mode_triggered=False, safe_mode_reason='', fallback_mode=None,
            fallback_client_aggregation_weights=[0.] * n, fallback_root_weight=0., fallback_root_delta_norm=None,
            effective_weight_values_before_consensus=weights.detach().cpu().tolist(),
            original_si_raw_mass=original_mass, normal_task_path=normal_path, zero_mass_task_rescue=zero_mass,
            task_path_type=path_type, trust_soft_raw_weights=soft_raw.detach().cpu().tolist(),
            task_pre_raw_weights=pre_raw.detach().cpu().tolist(), task_pre_raw_mass=pre_mass,
            task_pre_gain_weights=pre_weights.detach().cpu().tolist(),
            task_candidate_mask=candidates.detach().cpu().tolist(),
            task_pass_mask=task_pass.detach().cpu().tolist(),
            task_candidate_count=int(candidates.sum().item()), task_pass_count=int(task_pass.sum().item()),
            pre_gate_weight_mass=float(pre_weights.sum().item()), surviving_weight_mass=total,
            task_gate_client_diagnostics=[dict(
                client_id=row['client_id'], position=row['position'], path_type=path_type,
                pre_gain_weight=float(pre_weights[row['position']].item()),
                root_cosine=float(cosine[row['position']].item()),
                task_utility_before=row['task_utility_before'], task_utility_after=row['task_utility_after'],
                task_utility_gain=row['task_utility_gain'], task_pass=bool(task_pass[row['position']].item()),
                final_weight=float(weights[row['position']].item())) for row in utility_rows],
            xd_kept_before_renorm=kept.detach().cpu().tolist())
        return weights, after_root, dict(fallback_delta=torch.zeros_like(self.theta), safe_mode_triggered=False,
                                         decision=decision, logs=logs)

    # ------------------------------------------------------------------ read-only evaluation
    @torch.no_grad()
    def _xd_val_metrics(self, theta):
        """MAE / event MAE / AUPRC / MCC on the independent validation subset (val minus the trusted root).
        MCC uses the threshold maximising validation MCC on the same 201-point grid as the core test metrics."""
        idx = self._xd_val_idx
        v2p(theta, self.model.parameters())
        self.model.eval()
        outputs, targets = [], []
        for batch in np.array_split(idx, max(1, len(idx) // 2048)):
            inp, target = self.d.get('val', batch)
            outputs.append(self.model(*inp))
            targets.append(target)
        m = self.d.metrics(outputs, targets)
        pred = torch.cat([o[0] for o in outputs])
        score = torch.cat([o[1] for o in outputs]).sigmoid()
        truth = torch.cat([t['y'] for t in targets])
        event = torch.cat([t['s'] for t in targets]).bool()
        cont = torch.as_tensor(self.d.event_type_masks['val']['continuation'], dtype=torch.bool,
                               device=self.dev)[torch.as_tensor(idx, device=self.dev)]
        err = (pred - truth).abs()
        out = dict(mae=float(m['mae']),
                   event_mae=float(err[event].mean().item()) if event.any() else NAN,
                   event_mae_continuation=float(err[cont].mean().item()) if cont.any() else NAN,
                   auprc=float(ap_score(score, event, torch.ones_like(event)).item()) if event.any() else NAN)
        best = -float('inf')
        if event.any() and not event.all():
            for th in torch.linspace(1., 0., 201, device=self.dev):
                best = max(best, self._mcc(score, event, float(th.item())))
        out['mcc'] = best if math.isfinite(best) else NAN
        return out

    @torch.no_grad()
    def _xd_joint_gain(self, delta):
        """task utility (and its overall part) of the applied aggregate vs the current model, on the gate's
        validation rows; core _task_utility_values is called directly so no gate row is recorded."""
        def predict(theta):
            v2p(theta, self.model.parameters())
            self.model.eval()
            return self._task_gate_predictions(self.model)
        base = predict(self.theta)
        cand = predict(self.theta + self.cfg.server_lr * delta)
        summary = self.z[0]
        quality = torch.ones((), device=self.dev, dtype=base['score'].dtype)
        v = TrustAnchoredSIChainFL._task_utility_values(self, base, cand, summary, quality)
        lam_g = float(self.xd['lambda_gate'])
        used = (1 - lam_g) * (v['overall'][1] - v['overall'][0]) + lam_g * (v['rare'][1] - v['rare'][0])
        return dict(joint_task_gain=v['task'][1] - v['task'][0], joint_gate_utility_gain=used,
                    joint_overall_gain=v['overall'][1] - v['overall'][0])

    def _xd_restore(self, fn, *args):
        saved = p2v(self.model.parameters()).detach().clone()
        was_training = self.model.training
        try:
            return fn(*args)
        finally:
            v2p(saved, self.model.parameters())
            self.model.train(was_training)

    # ------------------------------------------------------------------ round wrappers
    def round(self, round_idx):
        if self.dev.type == 'cuda':
            torch.cuda.synchronize(self.dev)
        t0 = time.perf_counter()
        self._xd_overhead = 0.
        info = super().round(round_idx)
        if self.dev.type == 'cuda':
            torch.cuda.synchronize(self.dev)
        info['xd_round_runtime'] = time.perf_counter() - t0 - self._xd_overhead
        info['xd_diagnostic_overhead'] = self._xd_overhead
        return info

    def si_round(self, round_idx, selected, updates):
        t0 = time.perf_counter()
        self._xd_rows = []
        self._xd_committee = None
        finite = torch.isfinite(updates).all(dim=1)
        sizes = torch.as_tensor(self.n_i[selected], dtype=updates.dtype, device=updates.device)
        safe = torch.where(finite[:, None], updates, torch.zeros_like(updates))
        fw = sizes * finite.to(sizes.dtype)
        fedavg = (fw[:, None] * safe).sum(0) / fw.sum().clamp_min(EPS)
        pre = dict(fedavg_update_norm=float((self.cfg.server_lr * fedavg).norm().item()),
                   client_norms=[float(v) for v in updates.norm(dim=1).detach().cpu().tolist()],
                   val_before=self._xd_restore(self._xd_val_metrics, self.theta))
        self._xd_overhead += time.perf_counter() - t0
        delta, info = super().si_round(round_idx, selected, updates)
        t1 = time.perf_counter()
        after = self._xd_restore(self._xd_val_metrics, self.theta + self.cfg.server_lr * delta)
        joint = (self._xd_restore(self._xd_joint_gain, delta) if float(delta.norm().item()) > EPS
                 else dict(joint_task_gain=0., joint_gate_utility_gain=0., joint_overall_gain=0.))
        info.update(self._xd_diagnostics(selected, delta, info, pre, after, joint))
        self._xd_overhead += time.perf_counter() - t1
        return delta, info

    def _xd_diagnostics(self, selected, delta, info, pre, after, joint):
        """statistics only: the ONLY place where self.mal (true identities) is read."""
        sel = [int(c) for c in selected]
        mal = [c in self.mal for c in sel]
        n = len(sel)
        rows = info.get('task_gate_client_diagnostics') or []
        comps = self._xd_rows
        if len(comps) != len(rows):
            raise RuntimeError(f'gate rows {len(rows)} != utility component rows {len(comps)}')
        cos = info.get('root_cosines') or [None] * n
        factor = info.get('trust_multipliers') or [NAN] * n
        weights = [float(w) for w in (info.get('aggregation_weights') or [0.] * n)]
        pre_w = info.get('task_pre_gain_weights') or [0.] * n
        applied = info.get('task_pass_mask') or [False] * n
        hon_idx = [i for i in range(n) if not mal[i]]
        mal_idx = [i for i in range(n) if mal[i]]
        cand_rows = [(r, c) for r, c in zip(rows, comps)]
        hon_c = [(r, c) for r, c in cand_rows if not mal[r['position']]]
        mal_c = [(r, c) for r, c in cand_rows if mal[r['position']]]
        final_norm = float((self.cfg.server_lr * delta).norm().item())
        mass = sum(weights)
        committee = self._xd_committee
        cnorms = pre['client_norms']
        conflict = [c['overall_gain'] > 0 and c['task_gain_used'] <= 0 for _, c in cand_rows]
        tiny_negative = [(-1e-6 < r['task_utility_gain'] <= 0.) for r, _ in cand_rows]
        positives = [r['task_utility_gain'] > 0 for r, _ in cand_rows]
        d = dict(
            xd_variant=self.cfg.xd_variant, xd_selected_clients=sel, xd_malicious_mask=mal,
            xd_n_selected=n, xd_n_honest=len(hon_idx), xd_n_malicious=len(mal_idx),
            xd_committee_mask=None if committee is None else committee.tolist(),
            committee_acceptance_rate=NAN if committee is None or not len(committee) else float(committee.mean()),
            detector_acceptance_rate=_rate(info.get('defense_mask') or []),
            honest_cosine_mean=_mean(cos[i] for i in hon_idx), honest_cosine_std=_std(cos[i] for i in hon_idx),
            honest_cosine_median=_median(cos[i] for i in hon_idx),
            honest_nonpositive_cosine_ratio=_rate(cos[i] <= 0 for i in hon_idx if cos[i] is not None),
            malicious_cosine_mean=_mean(cos[i] for i in mal_idx), malicious_cosine_std=_std(cos[i] for i in mal_idx),
            malicious_nonpositive_cosine_ratio=_rate(cos[i] <= 0 for i in mal_idx if cos[i] is not None),
            honest_trust_mean=_mean(factor[i] for i in hon_idx), malicious_trust_mean=_mean(factor[i] for i in mal_idx),
            honest_raw_trust_mean=_mean((info.get('trust_scores') or [NAN] * n)[i] for i in hon_idx),
            all_trust_zero=all(float(f) <= 0 for f in factor) if n else False,
            all_phi_nonpositive=all(float(v) <= 0 for v in (info.get('phi_round') or [0.])),
            root_update_norm=info.get('root_update_norm'),
            xd_candidates=len(cand_rows), xd_honest_candidates=len(hon_c), xd_malicious_candidates=len(mal_c),
            honest_gate_acceptance_rate=_rate(r['task_utility_gain'] > 0 for r, _ in hon_c),
            malicious_gate_acceptance_rate=_rate(r['task_utility_gain'] > 0 for r, _ in mal_c),
            honest_gate_gain_mean=_mean(r['task_utility_gain'] for r, _ in hon_c),
            malicious_gate_gain_mean=_mean(r['task_utility_gain'] for r, _ in mal_c),
            overall_mae_gain=_mean(c['overall_gain'] for _, c in cand_rows),
            event_mae_gain=_mean(c['emae_gain'] for _, c in cand_rows),
            auprc_gain=_mean(c['ap_gain'] for _, c in cand_rows),
            mcc_gain=_mean(c['mcc_gain'] for _, c in cand_rows),
            rare_gain=_mean(c['rare_gain'] for _, c in cand_rows),
            objective_conflict_rate=_rate(conflict),
            tiny_negative_rejection_count=sum(tiny_negative),
            task_reconstruction_error=max([c['task_reconstruction_error'] for c in comps], default=0.),
            joint_negative_all_single_positive=bool(cand_rows) and all(positives) and joint['joint_gate_utility_gain'] <= 0
            and final_norm > EPS,
            pre_gate_weight_sum=float(sum(pre_w)),
            post_gate_weight_sum=float(sum(w for w, a in zip(pre_w, applied) if a)),
            final_weight_sum=mass,
            honest_weight_mass=sum(weights[i] for i in hon_idx) if hon_idx else NAN,
            malicious_weight_mass=sum(weights[i] for i in mal_idx) if mal_idx else NAN,
            honest_acceptance_rate=_rate(weights[i] > 0 for i in hon_idx),
            malicious_acceptance_rate=_rate(weights[i] > 0 for i in mal_idx),
            effective_client_count=effective_count(weights), max_client_weight=max(weights) if weights else NAN,
            mean_client_update_norm=_mean(cnorms), median_client_update_norm=_median(cnorms),
            fedavg_update_norm=pre['fedavg_update_norm'], final_update_norm=final_norm,
            update_norm_ratio=final_norm / (pre['fedavg_update_norm'] + EPS),
            noop_round=final_norm <= EPS, zero_mass_round=mass <= EPS,
            rescue_path_used=info.get('task_path_type') == 'ZERO_MASS_RESCUE',
            consensus_success=bool(info.get('commit_ok')),
            shapley_players=int(getattr(self.shap, 'n_players', 0) or 0),
            validation_mae_before=pre['val_before']['mae'], validation_mae_after=after['mae'],
            validation_event_mae=after['event_mae'], validation_event_mae_continuation=after['event_mae_continuation'],
            validation_auprc=after['auprc'], validation_mcc=after['mcc'],
            honest_phi_round_mean=_mean((info.get('phi_round') or [NAN] * n)[i] for i in hon_idx),
            malicious_phi_round_mean=_mean((info.get('phi_round') or [NAN] * n)[i] for i in mal_idx),
            honest_Phi_mean=_mean(float(self.Phi[sel[i]].item()) for i in hon_idx),
            malicious_Phi_mean=_mean(float(self.Phi[sel[i]].item()) for i in mal_idx),
            xd_gate_rows=[dict(r, **c, is_malicious=mal[r['position']]) for r, c in cand_rows],
            **joint)
        return d
