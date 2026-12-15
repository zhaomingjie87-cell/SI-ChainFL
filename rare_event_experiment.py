"""Federated training support for the independent PEMS03 rare-event study."""
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector as p2v, vector_to_parameters as v2p

from chain import Committee
from data import load_data
from fl import FL, noise_for_eps, rdp_eps
from models import build_model
from predictable_rare_utility import PredictableRareShapleyEstimator
from rare_event_data import prepare_rare_event_data
from shapley import ShapleyEstimator, ap_score
from shapley_regression import RegressionShapleyEstimator


class RareEventFL(FL):
    """Original FL algorithms on a separately prepared rare-event dataset."""

    def __init__(self, cfg):
        # This mirrors FL.__init__, but prepares event data before constructing
        # Shapley validation sets, the model and client-size weights.
        self.cfg = cfg
        self.dev = torch.device(cfg.device)
        cfg.device = str(self.dev)
        if self.dev.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('指定了 CUDA，但 PyTorch 未检测到 GPU。')
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision('high')
            if getattr(cfg, 'freeze_defense_for_utility_ablation', False):
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True
        self.use_amp = bool(cfg.amp and self.dev.type == 'cuda')
        try:
            self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        except (AttributeError, TypeError):
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        self.rng = np.random.default_rng(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.d = prepare_rare_event_data(load_data(cfg, self.rng), cfg)
        if cfg.event_source == 'synthetic' and cfg.event_predictable:
            for diagnostic in self.d.event_predictability_diagnostics:
                if diagnostic['n_event'] <= 0:
                    raise RuntimeError(
                        f"{diagnostic['split']} 没有合成事件，拒绝训练。")
                if (cfg.event_type_mode != 'onset' and
                        diagnostic['n_continuation'] <= 0):
                    raise RuntimeError(
                        f"{diagnostic['split']} 没有 continuation 事件，"
                        '拒绝训练。')
                if (cfg.event_type_mode == 'mixed' and
                        diagnostic['continuation_ratio'] <
                        cfg.continuation_ratio_target):
                    raise RuntimeError(
                        f"{diagnostic['split']} continuation_ratio="
                        f"{diagnostic['continuation_ratio']:.4f} 低于 "
                        f"{cfg.continuation_ratio_target:.4f}，拒绝训练。")
        self.model = build_model(cfg, self.d).to(self.dev)
        self.theta = p2v(self.model.parameters()).detach()
        n = cfg.n_clients
        self.n_i = np.asarray([len(client) for client in self.d.clients], dtype=np.float32)
        self.mal = (set(self.rng.choice(n, int(round(cfg.mal_frac * n)), replace=False).tolist())
                    if cfg.attack != 'none' else set())
        self.base = [self.theta] * n
        self.last_global = torch.zeros_like(self.theta)
        self.Phi = torch.zeros(n, device=self.dev)
        self.trend = torch.zeros_like(self.theta)
        self.edges = self.rng.integers(0, cfg.n_edges, n)
        self.root = self.rng.choice(
            self.d.n['val'], min(cfg.root_size, self.d.n['val']), replace=False)
        if cfg.target_eps:
            cfg.noise_mult = noise_for_eps(cfg.target_eps, cfg.rounds, cfg.dp_delta)
        self.eps = rdp_eps(cfg.noise_mult, cfg.rounds, cfg.dp_delta)
        if cfg.method in ('si', 'sichainfl'):
            if cfg.event_predictable:
                self.shap = PredictableRareShapleyEstimator(
                    cfg, self.d, self.rng)
            else:
                base_shapley = ShapleyEstimator(cfg, self.d, self.rng)
            if not cfg.event_predictable and cfg.rare_utility == 'without_rare':
                # Replace lambda_Acc * rare-event accuracy by the same weight
                # times full-validation relative MAE gain. Diversity and data
                # quality terms remain unchanged.
                cfg.lambda_reg = float(cfg.lam[0])
                cfg.lam = [0., float(cfg.lam[1]), float(cfg.lam[2])]
                self.shap = RegressionShapleyEstimator(
                    cfg, self.d, self.rng, base_shapley)
            elif not cfg.event_predictable:
                self.shap = base_shapley
            self.chain = Committee(cfg, self.rng)
            self.z = torch.as_tensor(self.d.summary, dtype=torch.float32, device=self.dev)
            self.vshard = self.rng.choice(
                self.d.n['val'], min(512, self.d.n['val']), replace=False)
            self.vmask = torch.as_tensor(
                self.rng.random((cfg.n_validators, len(self.vshard))) < .7,
                device=self.dev)
            self.fp_idx = torch.as_tensor(
                self.rng.choice(len(self.theta), min(1024, len(self.theta)), replace=False),
                device=self.dev)
        self.phi_history = []
        self.event_mae_benefit = torch.zeros(n, device=self.dev)

    def autocast(self):
        return (torch.autocast(device_type='cuda', dtype=torch.float16)
                if self.use_amp else nullcontext())

    @torch.no_grad()
    def pred(self, theta, idx, split='val'):
        if self.cfg.rare_utility == 'full' and not self.cfg.event_predictable:
            return super().pred(theta, idx, split)
        v2p(theta, self.model.parameters())
        self.model.eval()
        event_scores, regression = [], []
        for batch in np.array_split(np.asarray(idx), max(1, len(idx) // 1024)):
            output = self.model(*self.d.get(split, batch)[0])
            event_scores.append(self.d.scores(output))
            regression.append(output[0])
        return torch.cat(event_scores), torch.cat(regression)

    @torch.no_grad()
    def votes(self, valuer, updates):
        if self.cfg.event_predictable or self.cfg.rare_utility == 'full':
            return super().votes(valuer, updates)
        n = len(updates)
        coalitions = torch.cat([
            torch.zeros(1, n, device=self.dev), torch.eye(n, device=self.dev)])
        regression_utility = valuer.regression(coalitions)
        inp, target = self.d.get('val', self.vshard)

        def loss_for(theta):
            v2p(theta, self.model.parameters())
            self.model.eval()
            return self.d.sq_err(self.model(*inp), target)

        base_loss = loss_for(self.theta)
        client_loss = torch.stack([loss_for(self.theta + update) for update in updates])
        votes = []
        for validator in range(self.cfg.n_validators):
            mask = self.vmask[validator]
            accepted = ((regression_utility[1:] > regression_utility[0]) &
                        (client_loss[:, mask].mean(1) <= base_loss[mask].mean()))
            votes.append(accepted.cpu().numpy())
        return np.stack(votes)

    def round(self, round_idx):
        info = super().round(round_idx)
        if self.cfg.method in ('si', 'sichainfl'):
            self.phi_history.append(self.Phi.detach().cpu().tolist())
        return info

    @staticmethod
    def _mcc(score, label, threshold, mask=None):
        mask = (torch.ones_like(label, dtype=torch.bool)
                if mask is None else mask.bool())
        prediction = (score >= threshold) & mask
        positive = label & mask
        negative = ~label & mask
        tp = (prediction & positive).sum().float()
        tn = (~prediction & negative).sum().float()
        fp = (prediction & negative).sum().float()
        fn = (~prediction & positive).sum().float()
        denominator = ((tp + fp) * (tp + fn) *
                       (tn + fp) * (tn + fn)).sqrt()
        return (((tp * tn - fp * fn) / denominator).item()
                if denominator > 0 else 0.)

    @torch.no_grad()
    def _event_threshold(self):
        """Select the MCC threshold on validation data only."""
        v2p(self.theta, self.model.parameters())
        self.model.eval()
        scores, labels = [], []
        for batch in np.array_split(
                np.arange(self.d.n['val']),
                max(1, self.d.n['val'] // 2048)):
            inputs, target = self.d.get('val', batch)
            output = self.model(*inputs)
            scores.append(output[1].sigmoid())
            labels.append(target['s'].bool())
        score, label = torch.cat(scores), torch.cat(labels)
        if not label.any() or label.all():
            return .5
        best_threshold, best_mcc = .5, -float('inf')
        # Descending order makes ties prefer the more conservative threshold.
        for threshold in torch.linspace(1., 0., 201, device=self.dev):
            value = self._mcc(score, label, float(threshold.item()))
            if value > best_mcc:
                best_mcc = value
                best_threshold = float(threshold.item())
        return best_threshold

    @staticmethod
    def _subset_classification(score, all_event, subset_event, threshold):
        evaluation_mask = (~all_event) | subset_event
        if not subset_event.any():
            return None, None
        auprc = ap_score(score, subset_event, evaluation_mask).item()
        mcc = RareEventFL._mcc(
            score, subset_event, threshold, evaluation_mask)
        return float(auprc), float(mcc)

    @torch.no_grad()
    def evaluate(self):
        v2p(self.theta, self.model.parameters())
        self.model.eval()
        outputs, targets = [], []
        for batch in np.array_split(
                np.arange(self.d.n['test']), max(1, self.d.n['test'] // 2048)):
            inp, target = self.d.get('test', batch)
            outputs.append(self.model(*inp))
            targets.append(target)
        metrics = self.d.metrics(outputs, targets)
        prediction = torch.cat([output[0] for output in outputs])
        logits = torch.cat([output[1] for output in outputs])
        truth = torch.cat([target['y'] for target in targets])
        event = torch.cat([target['s'] for target in targets]).bool()
        score = logits.sigmoid()
        absolute_error = (prediction - truth).abs()
        onset = torch.as_tensor(
            self.d.event_type_masks['test']['onset'], device=self.dev)
        continuation = torch.as_tensor(
            self.d.event_type_masks['test']['continuation'], device=self.dev)
        threshold = self._event_threshold()
        event_mae_all = (absolute_error[event].mean().item()
                         if event.any() else None)
        metrics['event_mae'] = event_mae_all
        metrics['event_mae_all'] = event_mae_all
        metrics['event_mae_onset'] = (
            absolute_error[onset].mean().item() if onset.any() else None)
        metrics['event_mae_continuation'] = (
            absolute_error[continuation].mean().item()
            if continuation.any() else None)
        metrics['normal_mae'] = (absolute_error[~event].mean().item()
                                 if (~event).any() else None)
        metrics['event_count'] = int(event.sum().item())
        metrics['event_ratio'] = float(event.float().mean().item())

        metrics['auprc_all'] = float(ap_score(
            score, event, torch.ones_like(event)).item())
        metrics['mcc_all'] = self._mcc(score, event, threshold)
        metrics['auprc_onset'], metrics['mcc_onset'] = (
            self._subset_classification(score, event, onset, threshold))
        (metrics['auprc_continuation'],
         metrics['mcc_continuation']) = self._subset_classification(
            score, event, continuation, threshold)
        metrics['auprc'] = metrics['auprc_all']
        metrics['mcc'] = metrics['mcc_all']
        metrics['mcc_threshold'] = threshold
        metrics['mcc_threshold_source'] = 'validation_mcc_max_201_grid'
        return metrics

    @torch.no_grad()
    def event_score_diagnostics(self):
        """Describe final test-set event scores without changing evaluation.

        This is deliberately separate from ``evaluate``: it is a diagnostic
        snapshot and does not participate in training, Shapley utility,
        admission, aggregation, or model selection.
        """
        v2p(self.theta, self.model.parameters())
        self.model.eval()
        logits, labels = [], []
        for batch in np.array_split(
                np.arange(self.d.n['test']),
                max(1, self.d.n['test'] // 2048)):
            inputs, target = self.d.get('test', batch)
            output = self.model(*inputs)
            logits.append(output[1])
            labels.append(target['s'])
        logits = torch.cat(logits)
        event = torch.cat(labels).bool()
        score = logits.sigmoid()
        event_score = score[event]
        normal_score = score[~event]

        def scalar(values, operation):
            if not values.numel():
                return None
            return float(operation(values).item())

        threshold = self._event_threshold()
        mcc = self._mcc(score, event, threshold)
        event_mean = scalar(event_score, torch.mean)
        normal_mean = scalar(normal_score, torch.mean)
        prevalence = float(event.float().mean().item())
        auprc = float(ap_score(
            score, event, torch.ones_like(event)).item())
        return dict(
            num_samples=int(event.numel()),
            num_event_samples=int(event.sum().item()),
            event_prevalence=prevalence,
            mean_event_score_on_true_events=event_mean,
            mean_event_score_on_normal_samples=normal_mean,
            median_event_score_on_true_events=scalar(event_score, torch.median),
            median_event_score_on_normal_samples=scalar(normal_score, torch.median),
            q25_event_score=scalar(
                event_score, lambda values: torch.quantile(values, .25)),
            q75_event_score=scalar(
                event_score, lambda values: torch.quantile(values, .75)),
            q25_normal_score=scalar(
                normal_score, lambda values: torch.quantile(values, .25)),
            q75_normal_score=scalar(
                normal_score, lambda values: torch.quantile(values, .75)),
            min_event_score=scalar(event_score, torch.min),
            max_event_score=scalar(event_score, torch.max),
            min_normal_score=scalar(normal_score, torch.min),
            max_normal_score=scalar(normal_score, torch.max),
            score_gap=(event_mean - normal_mean
                       if event_mean is not None and normal_mean is not None
                       else None),
            auprc=auprc,
            auprc_random_baseline=prevalence,
            auprc_above_prevalence=bool(auprc > prevalence),
            mcc=float(mcc),
            mcc_threshold=threshold,
            mcc_threshold_space='event_probability',
            mcc_threshold_operator='>=',
            mcc_threshold_source='validation_mcc_max_201_grid',
            event_score_definition='sigmoid(STGCN event-head logit)')

    def contribution_rows(self):
        has_shapley = self.cfg.method in ('si', 'sichainfl')
        phi = self.Phi.detach().cpu().numpy() if has_shapley else np.full(self.cfg.n_clients, np.nan)
        positive = np.clip(phi, 0, None)
        normalized = positive / positive.max() if has_shapley and positive.max() > 0 else np.zeros_like(phi)
        rows = []
        for statistics in self.d.event_client_statistics:
            client = statistics['client_id']
            rows.append(dict(
                **statistics,
                shapley_value=float(phi[client]) if has_shapley else None,
                normalized_shapley_value=float(normalized[client]) if has_shapley else None,
                event_mae_validation_benefit=(
                    float(self.event_mae_benefit[client].item())
                    if has_shapley else None)))
        return rows

    def contribution_relationship(self):
        if self.cfg.method not in ('si', 'sichainfl'):
            return dict(
                event_shapley_pearson=None, event_shapley_spearman=None,
                event_benefit_shapley_pearson=None,
                event_benefit_shapley_spearman=None)
        ratios = np.asarray([row['event_ratio'] for row in self.d.event_client_statistics])
        phi = self.Phi.detach().cpu().numpy()
        benefit = self.event_mae_benefit.detach().cpu().numpy()
        def correlations(left, right):
            if np.std(left) <= 0 or np.std(right) <= 0:
                return 0., 0.
            left_rank = np.argsort(np.argsort(left)).astype(float)
            right_rank = np.argsort(np.argsort(right)).astype(float)
            return (float(np.corrcoef(left, right)[0, 1]),
                    float(np.corrcoef(left_rank, right_rank)[0, 1]))
        ratio_pearson, ratio_spearman = correlations(ratios, phi)
        benefit_pearson, benefit_spearman = correlations(benefit, phi)
        return dict(
            event_shapley_pearson=ratio_pearson,
            event_shapley_spearman=ratio_spearman,
            event_benefit_shapley_pearson=benefit_pearson,
            event_benefit_shapley_spearman=benefit_spearman)
