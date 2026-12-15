"""Regression-aware utility for an isolated SI-ChainFL ablation.

No legacy module is modified.  The rare-event utility still uses the original
hard examples, while the regression term is measured on the complete PEMS03
validation set so that it represents the reported MAE objective.
"""
import numpy as np
import torch
import torch.nn.functional as F

from shapley import Valuer, perm_shapley


class RegressionValuer(Valuer):
    """Blend the original utility with a bounded relative-MAE utility."""

    def __init__(self, cfg, s0, ds, lab, mask, z, q, reg0, reg_ds, reg_target):
        super().__init__(cfg, s0, ds, lab, mask, z, q)
        self.reg0 = reg0
        self.reg_ds = reg_ds
        self.reg_target = reg_target
        self.reg_mae0 = (reg0 - reg_target).abs().mean().clamp_min(1e-12)

    def regression(self, C):
        """Clipped relative MAE gain: zero at the current global model."""
        aggregate = torch.einsum('cn,nl->cl', C, self.reg_ds)
        if self.cfg.coal_agg == 'mean':
            aggregate = aggregate / C.sum(1).clamp_min(1)[:, None]
        mae = (self.reg0 + aggregate - self.reg_target).abs().mean(-1)
        relative_gain = (self.reg_mae0 - mae) / self.reg_mae0
        return relative_gain.clamp(-1, 1)

    def __call__(self, C, sc=None, chunk=128):
        output = []
        old_weights = self.cfg.lam
        for offset, Cb in enumerate(C.split(chunk)):
            event = (self.acc(Cb) if sc is None else
                     self.acc_from_scores(sc[offset * chunk: offset * chunk + len(Cb)], self.mask))
            div, quality = self.div_qua(Cb)
            old = (old_weights[0] * event + old_weights[1] * div +
                   old_weights[2] * quality)
            reg = self.regression(Cb)
            output.append(old + self.cfg.lambda_reg * reg)
        return torch.cat(output)


class RegressionShapleyEstimator:
    """Original positive-driven estimator with a full-validation MAE term."""

    def __init__(self, cfg, data, rng, base_estimator):
        # Reuse the already-created sampling sets.  This consumes no additional
        # NumPy/Torch randomness, preserving client selection and batch order.
        self.cfg = cfg
        self.data = data
        self.rng = rng
        self.sets = base_estimator.sets
        self.union = base_estimator.union
        self.n_players = 0

    def _pad(self, lists, n_pos):
        L = max(len(items) for items in lists)
        idx, lab, mask = (np.zeros((len(lists), L), dtype) for dtype in (int, bool, bool))
        for scenario, (items, positives) in enumerate(zip(lists, n_pos)):
            idx[scenario, :len(items)] = items
            lab[scenario, :positives] = True
            mask[scenario, :len(items)] = True
        return idx, lab, mask

    def hard_set(self, base_scores):
        lists, n_positive, thresholds = [], [], []
        for scenario, (positives, negatives) in enumerate(self.sets):
            positive_scores = base_scores[np.searchsorted(self.union, positives), scenario]
            negative_scores = base_scores[np.searchsorted(self.union, negatives), scenario]
            hard_positive = positives[np.argsort(positive_scores)[:self.cfg.M]]
            hard_negative = negatives[np.argsort(-negative_scores)[:self.cfg.H]]
            lists.append(np.r_[hard_positive, hard_negative])
            n_positive.append(len(hard_positive))
            thresholds.append(np.quantile(negative_scores, 1 - self.cfg.delta_q)
                              if len(negative_scores) else .5)
        return (*self._pad(lists, n_positive), np.asarray(thresholds))

    @staticmethod
    def gather(values, rows, idx):
        positions = torch.as_tensor(np.searchsorted(rows, idx), device=values.device)
        scenarios = torch.arange(idx.shape[0], device=values.device)[:, None]
        return values[..., positions, scenarios]

    def __call__(self, theta, updates, predict, summaries, quality):
        cfg, device = self.cfg, updates.device
        validation_rows = np.arange(self.data.n['val'])

        base_event_all, base_reg = predict(theta, validation_rows)
        base_union = base_event_all[torch.as_tensor(self.union, device=device)]
        idx, labels, mask, threshold = self.hard_set(base_union.cpu().numpy())
        rows = np.unique(idx[mask])
        row_tensor = torch.as_tensor(rows, device=device)
        base_event = self.gather(base_event_all[row_tensor], rows, idx)

        event_predictions, regression_predictions = [], []
        for update in updates:
            event, regression = predict(theta + update, validation_rows)
            event_predictions.append(event[row_tensor])
            regression_predictions.append(regression)
        event_delta = self.gather(torch.stack(event_predictions), rows, idx) - base_event
        regression_delta = torch.stack(regression_predictions) - base_reg

        _, targets = self.data.get('val', validation_rows)
        reg_target = targets['y']
        labels = torch.as_tensor(labels, device=device)
        mask = torch.as_tensor(mask, device=device)
        valuer = RegressionValuer(
            cfg, base_event, event_delta, labels, mask, summaries, quality,
            base_reg, regression_delta, reg_target)

        # Preserve Eq.19/Eq.24 for grouping; only coalition value and therefore
        # the final Shapley allocation receive the new regression objective.
        hinge = ((base_event + event_delta).clamp(0, 1) -
                 torch.as_tensor(threshold, device=device, dtype=torch.float)[:, None]).clamp_min(0)
        positive_mask = (labels & mask).float()
        negative_mask = (~labels & mask).float()
        impact = ((hinge * positive_mask).sum(-1) / positive_mask.sum(-1).clamp_min(1) -
                  cfg.lam_fp * (hinge * negative_mask).sum(-1) /
                  negative_mask.sum(-1).clamp_min(1))
        eta = (valuer.beta * impact.clamp_min(0)).sum(-1)

        order = eta.argsort(descending=True).tolist()
        vectors = F.normalize((event_delta * mask).flatten(1), dim=1)
        groups = [[client] for client in order[:cfg.topk]]
        leaders, null = [], []
        for client in order[cfg.topk:]:
            if vectors[client].abs().sum() == 0:
                null.append(client)
                continue
            group = next((group for group, leader in leaders
                          if vectors[client] @ vectors[leader] >= cfg.kappa), None)
            if group is None:
                leaders.append((len(groups), client))
                groups.append([client])
            else:
                groups[group].append(client)
        if null:
            groups.append(null)

        membership = torch.zeros(len(groups), len(updates), device=device)
        for player, clients in enumerate(groups):
            membership[player, clients] = 1
        group_phi = perm_shapley(valuer, membership, cfg.n_perm, self.rng)
        group_eta = (membership @ eta)[:, None]
        allocation = torch.where(
            group_eta > 0, membership * eta / group_eta.clamp_min(1e-12),
            membership / membership.sum(1, keepdim=True))
        self.n_players = len(groups)
        return (allocation * group_phi[:, None]).sum(0), valuer
