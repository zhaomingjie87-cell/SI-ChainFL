"""Validation-based predictive rare-event Shapley utility.

Client event frequency is never used by this module.  Contributions depend
only on changes in validation forecasting and event-classification metrics.
"""
import numpy as np
import torch
import torch.nn.functional as F

from shapley import ap_score, mcc_star, perm_shapley


EPS = 1e-12


class PredictableRareValuer:
    """Overall-MAE plus continuation-event predictive utility."""

    def __init__(self, cfg, event0, event_delta, reg0, reg_delta,
                 reg_target, event_label, continuation, summaries, quality):
        self.cfg = cfg
        self.event0 = event0
        self.event_delta = event_delta
        self.reg0 = reg0
        self.reg_delta = reg_delta
        self.reg_target = reg_target
        self.event_label = event_label.bool()
        self.continuation = continuation.bool()
        self.normal = ~self.event_label
        # Exclude onset positives when evaluating continuation-only AP/MCC.
        self.rare_eval_mask = self.normal | self.continuation
        self.mask = torch.ones_like(self.event_label, dtype=torch.bool)
        # rare_event_data summaries store event_ratio in column 2.  Exclude it
        # from diversity similarity so frequency remains diagnostic-only.
        similarity_features = torch.cat(
            [summaries[:, :2], summaries[:, 3:]], dim=1)
        normalized = F.normalize(similarity_features, dim=1)
        self.similarity = (1 + normalized @ normalized.T) / 2
        self.log_quality = torch.log1p(-quality.clamp(max=1 - 1e-6))

    def _aggregate(self, coalition, delta):
        aggregate = torch.einsum('cn,nl->cl', coalition, delta)
        if self.cfg.coal_agg == 'mean':
            aggregate = aggregate / coalition.sum(1).clamp_min(1)[:, None]
        return aggregate

    def predictions(self, coalition):
        event = (self.event0 + self._aggregate(
            coalition, self.event_delta)).clamp(0, 1)
        regression = self.reg0 + self._aggregate(
            coalition, self.reg_delta)
        return event, regression

    @staticmethod
    def _masked_mae(prediction, target, mask):
        count = mask.sum().clamp_min(1)
        return ((prediction - target).abs() * mask).sum(-1) / count

    def overall_utility(self, coalition, sub=None):
        active = self.mask if sub is None else self.mask & sub
        _, prediction = self.predictions(coalition)
        reference = self._masked_mae(
            self.reg0[None], self.reg_target[None], active)
        value = self._masked_mae(
            prediction, self.reg_target[None], active)
        return ((reference - value) / reference.clamp_min(EPS)).clamp(-1, 1)

    def event_mae_utility(self, coalition, sub=None):
        active = self.continuation
        if sub is not None:
            active = active & sub
        _, prediction = self.predictions(coalition)
        reference = self._masked_mae(
            self.reg0[None], self.reg_target[None], active)
        value = self._masked_mae(
            prediction, self.reg_target[None], active)
        utility = ((reference - value) /
                   reference.clamp_min(EPS)).clamp(-1, 1)
        return torch.where(active.any(), utility, torch.zeros_like(utility))

    def auprc_utility(self, coalition, sub=None):
        active = self.rare_eval_mask
        if sub is not None:
            active = active & sub
        event, _ = self.predictions(coalition)
        labels = self.continuation.expand_as(event)
        mask = active.expand_as(event)
        value = ap_score(event, labels, mask)
        reference = ap_score(
            self.event0[None].expand_as(event), labels, mask)
        gain = (value - reference) / (1 - reference).clamp_min(EPS)
        return torch.where(
            (active & self.continuation).any(), gain.clamp(-1, 1),
            torch.zeros_like(gain))

    def mcc_utility(self, coalition, sub=None):
        active = self.rare_eval_mask
        if sub is not None:
            active = active & sub
        event, _ = self.predictions(coalition)
        labels = self.continuation.expand_as(event)
        mask = active.expand_as(event)
        value = mcc_star(
            event, labels, mask, self.cfg.fpr_budget)
        reference = mcc_star(
            self.event0[None].expand_as(event), labels, mask,
            self.cfg.fpr_budget)
        gain = (value - reference) / (1 - reference).clamp_min(EPS)
        return torch.where(
            (active & self.continuation).any(), gain.clamp(-1, 1),
            torch.zeros_like(gain))

    def rare_utility(self, coalition, sub=None):
        cfg = self.cfg
        return (cfg.rare_event_mae_weight *
                self.event_mae_utility(coalition, sub) +
                cfg.rare_auprc_weight * self.auprc_utility(coalition, sub) +
                cfg.rare_mcc_weight * self.mcc_utility(coalition, sub))

    def acc(self, coalition, sub=None):
        rare_lambda = (0. if self.cfg.rare_utility == 'without_rare'
                       else self.cfg.rare_lambda)
        return ((1 - rare_lambda) * self.overall_utility(coalition, sub) +
                rare_lambda * self.rare_utility(coalition, sub))

    def div_qua(self, coalition):
        count = coalition.sum(1)
        similarity = (
            torch.einsum('cn,nm,cm->c', coalition, self.similarity,
                         coalition) - count)
        average = similarity / (count * (count - 1)).clamp_min(1)
        diversity = torch.where(
            count >= 2, 1 - average, torch.zeros_like(count))
        quality = 1 - torch.exp(coalition @ self.log_quality)
        return diversity, quality

    def __call__(self, coalition, scores=None, chunk=128):
        outputs = []
        for block in coalition.split(chunk):
            predictive = self.acc(block)
            diversity, quality = self.div_qua(block)
            outputs.append(
                self.cfg.lam[0] * predictive +
                self.cfg.lam[1] * diversity +
                self.cfg.lam[2] * quality)
        return torch.cat(outputs)


class PredictableRareShapleyEstimator:
    """Approximate Shapley using actual validation forecasting benefits."""

    def __init__(self, cfg, data, rng):
        self.cfg = cfg
        self.data = data
        self.rng = rng
        self.n_players = 0
        self.last_event_mae_gain = None

    def __call__(self, theta, updates, predict, summaries, quality):
        cfg, device = self.cfg, updates.device
        rows = np.arange(self.data.n['val'])
        event0_all, reg0 = predict(theta, rows)
        event0 = event0_all[:, 0]
        event_predictions, regression_predictions = [], []
        for update in updates:
            event, regression = predict(theta + update, rows)
            event_predictions.append(event[:, 0])
            regression_predictions.append(regression)
        event_delta = torch.stack(event_predictions) - event0
        regression_delta = torch.stack(regression_predictions) - reg0
        _, target = self.data.get('val', rows)
        continuation = torch.as_tensor(
            self.data.event_type_masks['val']['continuation'],
            device=device)
        valuer = PredictableRareValuer(
            cfg, event0, event_delta, reg0, regression_delta,
            target['y'], target['s'].bool(), continuation, summaries, quality)

        singleton = torch.eye(len(updates), device=device)
        event_gain = valuer.event_mae_utility(singleton)
        self.last_event_mae_gain = event_gain.detach()
        # Use the common overall forecasting benefit for grouping/allocation;
        # only coalition valuation changes between without_rare and full.
        # This prevents event frequency or an implicit rare-only heuristic from
        # leaking into the without_rare reference.
        allocation_gain = valuer.overall_utility(singleton)
        order = allocation_gain.argsort(descending=True).tolist()
        vectors = F.normalize(regression_delta, dim=1)
        groups = [[client] for client in order[:cfg.topk]]
        leaders, null = [], []
        for client in order[cfg.topk:]:
            if vectors[client].abs().sum() == 0:
                null.append(client)
                continue
            group = next((group for group, leader in leaders
                          if vectors[client] @ vectors[leader] >= cfg.kappa),
                         None)
            if group is None:
                leaders.append((len(groups), client))
                groups.append([client])
            else:
                groups[group].append(client)
        if null:
            groups.append(null)
        membership = torch.zeros(
            len(groups), len(updates), device=device)
        for player, clients in enumerate(groups):
            membership[player, clients] = 1
        group_phi = perm_shapley(
            valuer, membership, cfg.n_perm, self.rng)
        positive_gain = allocation_gain.clamp_min(0)
        group_gain = (membership @ positive_gain)[:, None]
        allocation = torch.where(
            group_gain > 0,
            membership * positive_gain / group_gain.clamp_min(EPS),
            membership / membership.sum(1, keepdim=True))
        self.n_players = len(groups)
        return (allocation * group_phi[:, None]).sum(0), valuer

    def perm_baseline(self, theta, updates, predict, summaries, quality):
        # The predictive estimator already uses sampled permutation Shapley;
        # keep one implementation so all utility variants consume identical
        # random streams in controlled ablations.
        return self(theta, updates, predict, summaries, quality)[0]
