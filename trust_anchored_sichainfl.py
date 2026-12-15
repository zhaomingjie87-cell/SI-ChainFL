"""Opt-in trusted-direction variants of calibrated rare-event SI-ChainFL.

The original CalibratedRareEventFL path does not instantiate this class.
Neither malicious identities nor the configured attack fraction enter a
defense decision; they remain evaluation metadata in the runner.
"""
from contextlib import contextmanager
import copy
import hashlib
import math
import statistics
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector as p2v, vector_to_parameters as v2p

from rare_event_calibration import (
    CalibratedRareEventFL, calibrated_updates, calibrated_weights,
    calibrate_rho)
from rare_event_experiment import RareEventFL
from predictable_rare_utility import PredictableRareValuer


EPS = 1e-12
VARIANTS = ('trust_gate', 'trust_clip', 'trust_shapley', 'trust_safe',
            'trust_soft', 'trust_gate_minimal_safe', 'trust_soft_rescue',
            'trust_soft_gain_rescue', 'trust_soft_gain_gate',
            'trust_soft_task_gate')


class TrustAnchoredSIChainFL(CalibratedRareEventFL):
    """Add a root gate, then optional root clip, weighting and fallback."""

    def __init__(self, cfg):
        if cfg.method != 'sichainfl' or cfg.trust_variant not in VARIANTS:
            raise ValueError('TrustAnchoredSIChainFL requires a trust variant')
        if getattr(cfg, 'freeze_defense_for_utility_ablation', False):
            raise ValueError('Trust variants require active defense')
        if cfg.dp != 'none' or cfg.rho0_mode != 'fixed':
            raise ValueError('Trust variants currently require dp=none and fixed rho0')
        super().__init__(cfg)
        self._root_update = None
        self._invalid_update_mask = None
        self._raw_update_norms = None
        self._base_staleness_norms = None

    @contextmanager
    def _isolated_root_randomness(self, round_idx):
        """FLTrust-compatible training, without consuming FL training RNG."""
        training_rng = self.rng
        scaler_state = copy.deepcopy(self.scaler.state_dict())
        previous_parameters = p2v(self.model.parameters()).detach().clone()
        root_seed = (int(self.cfg.seed) * 1000003 + round_idx + 918273) % (2 ** 63 - 1)
        devices = (list(range(torch.cuda.device_count()))
                   if self.dev.type == 'cuda' else [])
        try:
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(root_seed)
                self.rng = np.random.default_rng(root_seed)
                yield
        finally:
            self.rng = training_rng
            self.scaler.load_state_dict(scaler_state)
            v2p(previous_parameters, self.model.parameters())

    @torch.no_grad()
    def _trusted_root_validation_loss(self, model):
        """Existing GraphData loss on the existing FLTrust val/root indices."""
        root_indices = np.asarray(self.root)
        if not len(root_indices):
            raise RuntimeError('Trusted root subset is empty')
        total = 0.
        for start in range(0, len(root_indices), self.cfg.batch):
            batch = root_indices[start:start + self.cfg.batch]
            inputs, target = self.d.get('val', batch)
            total += float(self.d.loss(model(*inputs), target).item()) * len(batch)
        return total / len(root_indices)

    def _diagnose_trusted_root_gains(self, round_idx, selected, used_updates,
                                     rescue_candidates, *, for_gain_gate=False):
        """Isolated root evaluation, optionally used by the new gain gate."""
        results = [None] * len(selected)
        if not for_gain_gate and (
                not getattr(self.cfg, 'trusted_root_gain_diagnostic', False) or
                self.cfg.seed != 0 or self.cfg.trust_variant != 'trust_soft_rescue' or
                self.cfg.attack != 'pa' or self.cfg.mal_frac != .90 or
                round_idx + 1 not in (2, 6, 8)):
            return results
        candidate_positions = [position for position, candidate in
                               enumerate(rescue_candidates) if candidate]
        if not candidate_positions:
            return results

        theta_before = self.theta.detach().clone()
        model_before = {name: value.detach().clone() for name, value in
                        self.model.state_dict().items()}
        modes_before = [module.training for module in self.model.modules()]
        numpy_rng_before = copy.deepcopy(self.rng.bit_generator.state)
        cuda_devices = (list(range(torch.cuda.device_count()))
                        if self.dev.type == 'cuda' else [])
        try:
            # Deepcopy keeps candidate parameter/buffer writes away from the
            # actual model. fork_rng restores CPU/CUDA RNG even on exceptions.
            with torch.random.fork_rng(devices=cuda_devices):
                with torch.no_grad():
                    temporary_model = copy.deepcopy(self.model)
                    temporary_model.eval()
                    v2p(theta_before.clone(), temporary_model.parameters())
                    before = self._trusted_root_validation_loss(temporary_model)
                    if not math.isfinite(before):
                        raise RuntimeError('Non-finite trusted-root baseline loss')
                    for position in candidate_positions:
                        if for_gain_gate:
                            # Reset buffers too, so even an eval-mode model
                            # with stateful forward logic starts from theta_t.
                            temporary_model.load_state_dict(model_before)
                            temporary_model.eval()
                        candidate_theta = (
                            theta_before + self.cfg.server_lr *
                            used_updates[position])
                        v2p(candidate_theta, temporary_model.parameters())
                        after = self._trusted_root_validation_loss(temporary_model)
                        if not math.isfinite(after):
                            raise RuntimeError('Non-finite trusted-root candidate loss')
                        gain = before - after
                        results[position] = dict(
                            root_validation_loss_before=before,
                            root_validation_loss_after=after,
                            root_validation_gain=gain,
                            root_validation_relative_gain=(
                                gain / (abs(before) + EPS)),
                            root_validation_improves=bool(gain > 0.))
        finally:
            self.rng.bit_generator.state = numpy_rng_before
            drift = not torch.equal(self.theta, theta_before)
            drift |= any(not torch.equal(value, model_before[name])
                         for name, value in self.model.state_dict().items())
            drift |= any(module.training != old for module, old in
                         zip(self.model.modules(), modes_before))
            if drift:
                with torch.no_grad():
                    self.model.load_state_dict(model_before)
                    self.theta.copy_(theta_before)
                for module, old in zip(self.model.modules(), modes_before):
                    module.training = old
                raise RuntimeError('Trusted-root diagnostic changed training state')
        return results

    @torch.no_grad()
    def _round4_validation_metrics(self, model, indices, *, trusted_root=False):
        """Diagnostic-only val loss and forecasting errors; never use test."""
        indices = np.asarray(indices, dtype=np.int64)
        if not len(indices):
            raise RuntimeError('Round-4 validation subset is empty')
        loss = (self._trusted_root_validation_loss(model)
                if trusted_root else None)
        loss_sum = 0.
        errors, events = [], []
        for start in range(0, len(indices), self.cfg.batch):
            batch = indices[start:start + self.cfg.batch]
            inputs, target = self.d.get('val', batch)
            output = model(*inputs)
            if not trusted_root:
                loss_sum += float(self.d.loss(output, target).item()) * len(batch)
            errors.append((output[0] - target['y']).abs())
            events.append(target['s'].bool())
        if not trusted_root:
            loss = loss_sum / len(indices)
        error = torch.cat(errors)
        event = torch.cat(events)
        onset = torch.as_tensor(
            np.asarray(self.d.event_type_masks['val']['onset'])[indices],
            dtype=torch.bool, device=self.dev)
        continuation = torch.as_tensor(
            np.asarray(self.d.event_type_masks['val']['continuation'])[indices],
            dtype=torch.bool, device=self.dev)
        return dict(
            n_samples=len(indices), n_event=int(event.sum().item()),
            n_onset=int(onset.sum().item()),
            n_continuation=int(continuation.sum().item()),
            loss=float(loss), mae=float(error.mean().item()),
            event_mae_all=(float(error[event].mean().item())
                           if bool(event.any().item()) else None),
            event_mae_onset=(float(error[onset].mean().item())
                             if bool(onset.any().item()) else None),
            event_mae_continuation=(
                float(error[continuation].mean().item())
                if bool(continuation.any().item()) else None))

    def _round4_weight_scaling_diagnostic(self, selected, used_updates,
                                          final_weights, logs):
        """Read-only counterfactuals for actual round-4 gain-gate survivors."""
        if not logs['normal_gain_gate_active']:
            raise RuntimeError('Round 4 is not a positive-mass normal path')
        selected = np.asarray(selected, dtype=np.int64)
        if len(np.unique(selected)) != len(selected):
            raise RuntimeError('Round-4 selected client IDs are not unique')
        final_weight_values = final_weights.detach().cpu().numpy()
        gain_pass = np.asarray(logs['gain_gate_pass_mask'], dtype=bool)
        positions = np.flatnonzero(gain_pass & (final_weight_values > 0.))
        if not len(positions):
            raise RuntimeError('Round 4 has no positive-weight gain-gate survivor')
        raw_weights = logs['trust_soft_raw_weights']
        raw_mass = float(sum(raw_weights))
        if raw_mass <= EPS or not math.isfinite(raw_mass):
            raise RuntimeError('Round-4 trust-soft raw mass is not positive and finite')

        root_indices = np.asarray(self.root, dtype=np.int64)
        all_val_indices = np.arange(self.d.n['val'], dtype=np.int64)
        if (not len(root_indices) or
                len(np.unique(root_indices)) != len(root_indices) or
                np.any(root_indices < 0) or
                np.any(root_indices >= len(all_val_indices))):
            raise RuntimeError('Trusted-root validation indices are invalid')
        independent_indices = np.setdiff1d(
            all_val_indices, root_indices, assume_unique=True)
        overlap_count = len(np.intersect1d(root_indices, independent_indices))
        if overlap_count or not len(independent_indices):
            raise RuntimeError('Independent validation complement is not disjoint/nonempty')

        theta_before = self.theta.detach().clone()
        model_before = {name: value.detach().clone() for name, value in
                        self.model.state_dict().items()}
        modes_before = [module.training for module in self.model.modules()]
        base_before = [value.detach().clone() for value in self.base]
        phi_before = self.Phi.detach().clone()
        root_before = self._root_update.detach().clone()
        numpy_rng_before = copy.deepcopy(self.rng.bit_generator.state)
        cuda_devices = (list(range(torch.cuda.device_count()))
                        if self.dev.type == 'cuda' else [])
        survivors = []
        try:
            with torch.random.fork_rng(devices=cuda_devices):
                with torch.no_grad():
                    temporary_model = copy.deepcopy(self.model)
                    for position in positions:
                        position = int(position)
                        client_id = int(selected[position])
                        raw = float(raw_weights[position])
                        pre_gain_weight = float(
                            logs['pre_gain_weights'][position])
                        if (raw <= 0. or pre_gain_weight <= 0. or
                                not math.isclose(
                                    pre_gain_weight, raw / (raw_mass + EPS),
                                    rel_tol=1e-5, abs_tol=1e-8) or
                                not math.isclose(
                                    pre_gain_weight, raw / raw_mass,
                                    rel_tol=1e-5, abs_tol=1e-8)):
                            raise RuntimeError(
                                f'Client {client_id} pre-gain weight differs '
                                'from normalized pre-gate trust-soft mass')
                        final_weight = float(final_weight_values[position])
                        update = used_updates[position]
                        applied_full = self.cfg.server_lr * update
                        applied_scaled = (
                            self.cfg.server_lr * pre_gain_weight * update)
                        full_norm = float(applied_full.norm().item())
                        scaled_norm = float(applied_scaled.norm().item())
                        norm_ratio = full_norm / (scaled_norm + EPS)
                        if (not math.isfinite(norm_ratio) or
                                not math.isclose(norm_ratio,
                                                 1. / pre_gain_weight,
                                                 rel_tol=1e-5, abs_tol=1e-5)):
                            raise RuntimeError(
                                f'Client {client_id} full/scaled update '
                                'norm ratio differs from inverse pre-gain mass')
                        states = (
                            ('baseline', theta_before, 0.),
                            ('full_weight_1', theta_before + applied_full,
                             full_norm),
                            ('scaled_pre_gain_weight',
                             theta_before + applied_scaled, scaled_norm))
                        rows = []
                        for state_name, candidate_theta, applied_norm in states:
                            temporary_model.load_state_dict(model_before)
                            temporary_model.eval()
                            # v2p installs views; clone to keep theta_t and
                            # the three independent candidates immutable.
                            v2p(candidate_theta.clone(),
                                temporary_model.parameters())
                            for set_name, indices in (
                                    ('trusted_root', root_indices),
                                    ('independent_validation', independent_indices)):
                                metrics = self._round4_validation_metrics(
                                    temporary_model, indices,
                                    trusted_root=(set_name == 'trusted_root'))
                                rows.append(dict(
                                    evaluation_set=set_name,
                                    model_state=state_name,
                                    applied_update_norm=applied_norm,
                                    **metrics))
                        root_rows = {row['model_state']: row for row in rows
                                     if row['evaluation_set'] == 'trusted_root'}
                        previous_gain = (
                            logs['root_validation_gain_diagnostics'][position])
                        if (previous_gain is None or
                                not math.isclose(
                                    root_rows['baseline']['loss'],
                                    previous_gain['root_validation_loss_before'],
                                    rel_tol=1e-5, abs_tol=1e-5) or
                                not math.isclose(
                                    root_rows['full_weight_1']['loss'],
                                    previous_gain['root_validation_loss_after'],
                                    rel_tol=1e-5, abs_tol=1e-5)):
                            raise RuntimeError(
                                f'Client {client_id} root loss differs '
                                'from existing gain-gate helper')
                        survivors.append(dict(
                            client_id=client_id,
                            original_si_weight=float(
                                logs['original_aggregation_weights'][position]),
                            trust_soft_raw_weight=raw,
                            trust_soft_raw_mass=raw_mass,
                            pre_gain_weight=pre_gain_weight,
                            final_weight=final_weight,
                            renorm_amplification=(
                                final_weight / (pre_gain_weight + EPS)),
                            server_lr=float(self.cfg.server_lr),
                            client_update_norm=float(update.norm().item()),
                            full_applied_update_norm=full_norm,
                            scaled_applied_update_norm=scaled_norm,
                            full_to_scaled_norm_ratio=norm_ratio,
                            rows=rows))
        finally:
            self.rng.bit_generator.state = numpy_rng_before
            drift = not torch.equal(self.theta, theta_before)
            drift |= any(not torch.equal(value, model_before[name])
                         for name, value in self.model.state_dict().items())
            drift |= any(module.training != old for module, old in
                         zip(self.model.modules(), modes_before))
            drift |= any(not torch.equal(value, old) for value, old in
                         zip(self.base, base_before))
            drift |= not torch.equal(self.Phi, phi_before)
            drift |= not torch.equal(self._root_update, root_before)
            if drift:
                with torch.no_grad():
                    self.model.load_state_dict(model_before)
                    self.theta.copy_(theta_before)
                for module, old in zip(self.model.modules(), modes_before):
                    module.training = old
                raise RuntimeError('Round-4 diagnostic changed training state')
        return dict(
            round=4,
            root_indices=root_indices.tolist(),
            independent_val_indices=independent_indices.tolist(),
            overlap_count=overlap_count,
            survivors=survivors)

    @torch.no_grad()
    def _task_validation_state(self, temporary_model, candidate_theta):
        """Existing validation subset and metric helpers, never test data."""
        indices = np.arange(self.d.n['val'], dtype=np.int64)
        outputs, targets = [], []
        total_loss = 0.
        for start in range(0, len(indices), self.cfg.batch):
            batch = indices[start:start + self.cfg.batch]
            inputs, target = self.d.get('val', batch)
            output = temporary_model(*inputs)
            total_loss += float(self.d.loss(output, target).item()) * len(batch)
            outputs.append(output)
            targets.append(target)
        base_metrics = self.d.metrics(outputs, targets)
        prediction = torch.cat([out[0] for out in outputs])
        score = torch.cat([out[1] for out in outputs]).sigmoid()
        truth = torch.cat([target['y'] for target in targets])
        event = torch.cat([target['s'] for target in targets]).bool()
        onset = torch.as_tensor(
            self.d.event_type_masks['val']['onset'],
            device=self.dev, dtype=torch.bool)
        continuation = torch.as_tensor(
            self.d.event_type_masks['val']['continuation'],
            device=self.dev, dtype=torch.bool)
        if (len(onset) != len(indices) or len(continuation) != len(indices)):
            raise RuntimeError('Validation event-type masks have wrong length')
        # Reuse the existing validation-only MCC threshold helper. This is
        # descriptive, not a training gate; each state gets its own threshold.
        proxy = SimpleNamespace(
            theta=candidate_theta.clone(), model=temporary_model,
            d=self.d, dev=self.dev, _mcc=RareEventFL._mcc)
        threshold = RareEventFL._event_threshold(proxy)
        auprc_onset, mcc_onset = RareEventFL._subset_classification(
            score, event, onset, threshold)
        auprc_cont, mcc_cont = RareEventFL._subset_classification(
            score, event, continuation, threshold)
        error = (prediction - truth).abs()

        def event_mae(mask):
            return float(error[mask].mean().item()) if bool(mask.any()) else None

        metrics = dict(
            loss=total_loss / len(indices),
            mae=float(base_metrics['mae']),
            rmse=float(base_metrics['rmse']),
            event_mae_all=event_mae(event),
            event_mae_onset=event_mae(onset),
            event_mae_continuation=event_mae(continuation),
            auprc_all=float(base_metrics['auprc']),
            auprc_onset=auprc_onset,
            auprc_continuation=auprc_cont,
            mcc_all=RareEventFL._mcc(score, event, threshold),
            mcc_onset=mcc_onset,
            mcc_continuation=mcc_cont,
            mcc_threshold=float(threshold),
            n_samples=len(indices), n_event=int(event.sum().item()),
            n_onset=int(onset.sum().item()),
            n_continuation=int(continuation.sum().item()))
        predictions = dict(score=score, regression=prediction,
                           target=truth, event=event,
                           continuation=continuation)
        return metrics, predictions

    @torch.no_grad()
    def _task_utility_values(self, baseline, candidate, summary, quality):
        """Exact PredictableRareValuer predictive components for one update."""
        valuer = PredictableRareValuer(
            self.cfg, baseline['score'],
            (candidate['score'] - baseline['score'])[None],
            baseline['regression'],
            (candidate['regression'] - baseline['regression'])[None],
            baseline['target'], baseline['event'],
            baseline['continuation'], summary[None], quality[None])
        coalitions = torch.as_tensor(
            [[0.], [1.]], device=self.dev, dtype=baseline['score'].dtype)
        overall = valuer.overall_utility(coalitions).detach().cpu().tolist()
        rare = valuer.rare_utility(coalitions).detach().cpu().tolist()
        task = valuer.acc(coalitions).detach().cpu().tolist()
        return dict(overall=overall, rare=rare, task=task)

    @torch.no_grad()
    def _task_gate_predictions(self, model):
        """Predict on the already-fixed validation subset, without sampling."""
        rows = np.arange(self.d.n['val'], dtype=np.int64)
        continuation = torch.as_tensor(
            self.d.event_type_masks['val']['continuation'],
            dtype=torch.bool, device=self.dev)
        if len(continuation) != len(rows):
            raise RuntimeError('Validation continuation mask has wrong length')
        scores, regression, targets, events = [], [], [], []
        for start in range(0, len(rows), self.cfg.batch):
            inputs, target = self.d.get('val', rows[start:start + self.cfg.batch])
            output = model(*inputs)
            scores.append(output[1].sigmoid())
            regression.append(output[0])
            targets.append(target['y'])
            events.append(target['s'].bool())
        return dict(
            score=torch.cat(scores), regression=torch.cat(regression),
            target=torch.cat(targets), event=torch.cat(events),
            continuation=continuation)

    def _scaled_task_gate_gains(self, selected, used_updates,
                                pre_weights, candidate_mask, quality):
        """Evaluate only pre-gate-scaled updates; preserve all training state."""
        positions = torch.nonzero(candidate_mask).flatten().tolist()
        gains = torch.zeros(len(selected), dtype=pre_weights.dtype,
                            device=self.dev)
        if not positions:
            return gains, []
        theta_before = self.theta.detach().clone()
        model_before = {name: value.detach().clone()
                        for name, value in self.model.state_dict().items()}
        modes_before = [module.training for module in self.model.modules()]
        base_before = [value.detach().clone() for value in self.base]
        phi_before = self.Phi.detach().clone()
        root_before = self._root_update.detach().clone()
        numpy_rng_before = copy.deepcopy(self.rng.bit_generator.state)
        cuda_devices = (list(range(torch.cuda.device_count()))
                        if self.dev.type == 'cuda' else [])
        records = []
        try:
            with torch.random.fork_rng(devices=cuda_devices):
                with torch.no_grad():
                    temporary_model = copy.deepcopy(self.model)

                    def predict(candidate_theta):
                        temporary_model.load_state_dict(model_before)
                        temporary_model.eval()
                        v2p(candidate_theta.clone(),
                            temporary_model.parameters())
                        return self._task_gate_predictions(temporary_model)

                    baseline = predict(theta_before)
                    for position in positions:
                        client_id = int(selected[position])
                        alpha = pre_weights[position]
                        candidate = predict(
                            theta_before + self.cfg.server_lr * alpha *
                            used_updates[position])
                        values = self._task_utility_values(
                            baseline, candidate, self.z[client_id],
                            quality[position])
                        before = float(values['task'][0])
                        after = float(values['task'][1])
                        gain = after - before
                        if not math.isfinite(gain):
                            raise RuntimeError(
                                f'Non-finite task utility gain for client '
                                f'{client_id}')
                        gains[position] = gain
                        records.append(dict(
                            position=int(position), client_id=client_id,
                            task_utility_before=before,
                            task_utility_after=after,
                            task_utility_gain=gain))
        finally:
            self.rng.bit_generator.state = numpy_rng_before
            drift = not torch.equal(self.theta, theta_before)
            drift |= any(not torch.equal(value, model_before[name])
                         for name, value in self.model.state_dict().items())
            drift |= any(module.training != old for module, old in
                         zip(self.model.modules(), modes_before))
            drift |= any(not torch.equal(value, old) for value, old in
                         zip(self.base, base_before))
            drift |= not torch.equal(self.Phi, phi_before)
            drift |= not torch.equal(self._root_update, root_before)
            if drift:
                with torch.no_grad():
                    self.model.load_state_dict(model_before)
                    self.theta.copy_(theta_before)
                for module, old in zip(self.model.modules(), modes_before):
                    module.training = old
                raise RuntimeError('Task gate evaluation changed training state')
        return gains, records

    def _task_aligned_gain_diagnostic(self, round_idx, selected, used_updates,
                                      logs, psi, detector, quality):
        """Observe pre-gate candidates without changing any defense decision."""
        normal = bool(logs['normal_gain_gate_active'])
        rescue = bool(logs['gain_rescue_triggered'])
        if normal:
            raw_scores = logs['trust_soft_raw_weights']
            positions = [j for j, value in enumerate(raw_scores)
                         if float(value) > 0.]
            path_type = 'NORMAL'
        elif rescue:
            raw_scores = logs['diagnostic_pre_gain_raw_weights']
            positions = [j for j, selected_candidate in enumerate(
                logs['zero_mass_rescue_candidate_mask'])
                if selected_candidate]
            path_type = 'ZERO_MASS_RESCUE'
        else:
            return []
        if not positions:
            return []
        raw_mass = float(sum(raw_scores))
        if raw_mass <= 0. or not math.isfinite(raw_mass):
            raise RuntimeError('Task diagnostic has candidate but no pre-gate mass')
        selected = np.asarray(selected, dtype=np.int64)
        theta_before = self.theta.detach().clone()
        model_before = {name: value.detach().clone()
                        for name, value in self.model.state_dict().items()}
        modes_before = [module.training for module in self.model.modules()]
        base_before = [value.detach().clone() for value in self.base]
        phi_before = self.Phi.detach().clone()
        root_before = self._root_update.detach().clone()
        numpy_rng_before = copy.deepcopy(self.rng.bit_generator.state)
        cuda_devices = (list(range(torch.cuda.device_count()))
                        if self.dev.type == 'cuda' else [])
        records = []
        try:
            with torch.random.fork_rng(devices=cuda_devices):
                with torch.no_grad():
                    temporary_model = copy.deepcopy(self.model)

                    def evaluate(candidate_theta):
                        temporary_model.load_state_dict(model_before)
                        temporary_model.eval()
                        v2p(candidate_theta.clone(),
                            temporary_model.parameters())
                        return self._task_validation_state(
                            temporary_model, candidate_theta)

                    baseline_metrics, baseline_predictions = evaluate(
                        theta_before)
                    for position in positions:
                        client_id = int(selected[position])
                        raw = float(raw_scores[position])
                        alpha = float(logs['pre_gain_weights'][position])
                        expected = (raw / (raw_mass + EPS)
                                    if normal else raw / raw_mass)
                        if (raw <= 0. or alpha <= 0. or
                                not math.isclose(alpha, expected,
                                                 rel_tol=1e-5, abs_tol=1e-8)):
                            raise RuntimeError(
                                f'Round {round_idx + 1} client {client_id}: '
                                'pre-gain mass does not match raw scores')
                        update = used_updates[position]
                        full_delta = self.cfg.server_lr * update
                        scaled_delta = self.cfg.server_lr * alpha * update
                        full_metrics, full_predictions = evaluate(
                            theta_before + full_delta)
                        scaled_metrics, scaled_predictions = evaluate(
                            theta_before + scaled_delta)
                        full_utility = self._task_utility_values(
                            baseline_predictions, full_predictions,
                            self.z[client_id], quality[position])
                        scaled_utility = self._task_utility_values(
                            baseline_predictions, scaled_predictions,
                            self.z[client_id], quality[position])
                        for component in ('overall', 'rare', 'task'):
                            if not math.isclose(
                                    full_utility[component][0],
                                    scaled_utility[component][0],
                                    rel_tol=1e-6, abs_tol=1e-6):
                                raise RuntimeError(
                                    'Baseline utility changed between '
                                    'independent client counterfactuals')
                        records.append(dict(
                            round=round_idx + 1, client_id=client_id,
                            path_type=path_type,
                            sample_count=int(self.n_i[client_id]),
                            Phi=float(self.Phi[client_id].item()),
                            psi=float(psi[position].item()),
                            original_detector_pass=bool(detector[position]),
                            original_si_weight=float(
                                logs['original_aggregation_weights'][position]),
                            root_cosine=logs['root_cosines'][position],
                            trust_score=float(
                                logs['trust_scores'][position]),
                            trust_pass=bool(
                                logs['trusted_gate_pass'][position]),
                            trust_soft_raw_weight=float(
                                logs['trust_soft_raw_weights'][position]),
                            rescue_raw_weight=(raw if rescue else 0.),
                            pre_gain_weight=alpha,
                            server_lr=float(self.cfg.server_lr),
                            client_update_norm=float(update.norm().item()),
                            full_update_norm=float(full_delta.norm().item()),
                            scaled_update_norm=float(scaled_delta.norm().item()),
                            eval_n_samples=baseline_metrics['n_samples'],
                            eval_n_event=baseline_metrics['n_event'],
                            eval_n_onset=baseline_metrics['n_onset'],
                            eval_n_continuation=(
                                baseline_metrics['n_continuation']),
                            baseline=baseline_metrics,
                            full=full_metrics, scaled=scaled_metrics,
                            overall_utility_before=full_utility['overall'][0],
                            overall_utility_after_full=full_utility['overall'][1],
                            overall_utility_after_scaled=(
                                scaled_utility['overall'][1]),
                            rare_utility_before=full_utility['rare'][0],
                            rare_utility_after_full=full_utility['rare'][1],
                            rare_utility_after_scaled=(
                                scaled_utility['rare'][1]),
                            task_utility_before=full_utility['task'][0],
                            task_utility_after_full=full_utility['task'][1],
                            task_utility_after_scaled=(
                                scaled_utility['task'][1])))
        finally:
            self.rng.bit_generator.state = numpy_rng_before
            drift = not torch.equal(self.theta, theta_before)
            drift |= any(not torch.equal(value, model_before[name])
                         for name, value in self.model.state_dict().items())
            drift |= any(module.training != old for module, old in
                         zip(self.model.modules(), modes_before))
            drift |= any(not torch.equal(value, old) for value, old in
                         zip(self.base, base_before))
            drift |= not torch.equal(self.Phi, phi_before)
            drift |= not torch.equal(self._root_update, root_before)
            if drift:
                with torch.no_grad():
                    self.model.load_state_dict(model_before)
                    self.theta.copy_(theta_before)
                for module, old in zip(self.model.modules(), modes_before):
                    module.training = old
                raise RuntimeError(
                    'Task-aligned diagnostic changed training state')
        return records

    def si_round(self, round_idx, selected, updates):
        """Variant-only copy of the calibrated SI round with trust inserted.

        No original class or module is patched. Only the fixed-rho0,
        non-replayed, active-defense path used by this ablation is supported.
        """
        cfg = self.cfg
        if self.defense_replay is not None:
            raise RuntimeError('Trust variants do not support defense replay')
        # Reject non-finite updates before they contaminate Shapley or a
        # matrix product. Their trust gate is forced closed below.
        update_norms = updates.norm(dim=1)
        self._invalid_update_mask = ~(
            torch.isfinite(updates).all(dim=1) &
            torch.isfinite(update_norms))
        self._raw_update_norms = [
            float(value) if math.isfinite(float(value)) else None
            for value in update_norms.detach().cpu().tolist()]
        self._base_staleness_norms = [
            float((self.base[int(client)] - self.theta).norm().item())
            for client in selected]
        safe_updates = torch.where(~self._invalid_update_mask[:, None], updates,
                                   torch.zeros_like(updates))
        try:
            with self._isolated_root_randomness(round_idx):
                # Exactly FLTrust's existing local_train(theta, root, val)
                # call, but with isolated RNG and scaler state in this class.
                self._root_update = self.local_train(
                    self.theta, self.root, split='val')

            quality = torch.as_tensor(
                [self.quality(client) for client in selected],
                dtype=torch.float32, device=self.dev)
            started = time.time()
            phi, valuer = self.shap(
                self.theta, safe_updates, self.pred,
                self.z[selected], quality)
            if cfg.shapley_est == 'perm':
                phi = self.shap.perm_baseline(
                    self.theta, safe_updates, self.pred,
                    self.z[selected], quality)
            if self.dev.type == 'cuda':
                torch.cuda.synchronize(self.dev)
            elapsed = time.time() - started
            if getattr(self.shap, 'last_event_mae_gain', None) is not None:
                self.event_mae_benefit[selected] = (
                    cfg.gamma * self.event_mae_benefit[selected] +
                    (1. - cfg.gamma) *
                    self.shap.last_event_mae_gain.to(self.dev))

            self.Phi[selected] = (
                cfg.gamma * self.Phi[selected] + (1. - cfg.gamma) * phi)
            accumulated = self.Phi[selected]
            positive = accumulated.clamp_min(0.)
            psi = positive / positive.max().clamp_min(EPS)
            detector = (positive > 0.).cpu().numpy()
            validator_votes = self.votes(valuer, safe_updates)
            psi_for_committee = psi.cpu().numpy()
            detector &= self.chain.admit(
                validator_votes, psi_for_committee)
            validator_diagnostics = None
            if cfg.trust_variant in ('trust_soft_rescue',
                                     'trust_soft_gain_rescue',
                                     'trust_soft_gain_gate'):
                # Mirror Committee.admit's Byzantine vote inversion exactly;
                # this observes its inputs and does not affect admission.
                effective_votes = np.where(
                    self.chain.byz[:, None], ~validator_votes,
                    validator_votes)
                weighted_support = (
                    (self.chain.stake[:, None] * effective_votes).sum(0) /
                    (self.chain.W + EPS))
                admission_score = psi_for_committee * weighted_support
                admission_threshold = float(cfg.zeta)
                validator_diagnostics = dict(
                    validator_weighted_support=weighted_support.tolist(),
                    admission_score=admission_score.tolist(),
                    admission_threshold=admission_threshold,
                    admission_margin=(admission_score - admission_threshold).tolist(),
                    admission_ratio=(admission_score /
                                     (admission_threshold + EPS)).tolist())
            rho_raw = 1. - float(np.mean(detector))
            rho_calibrated = calibrate_rho(rho_raw, self.rho0)
            clip_threshold = float(cfg.clip)
            original_weights = calibrated_weights(
                self.n_i[selected], psi, detector, rho_calibrated)
            original_si_raw_scores = None
            if cfg.trust_variant in ('trust_soft_rescue',
                                     'trust_soft_gain_rescue',
                                     'trust_soft_gain_gate',
                                     'trust_soft_task_gate'):
                sample_sizes = torch.as_tensor(
                    self.n_i[selected], dtype=psi.dtype, device=psi.device)
                detector_scores = torch.as_tensor(
                    detector, dtype=psi.dtype, device=psi.device)
                original_si_raw_scores = sample_sizes * (
                    (1. - rho_calibrated) +
                    rho_calibrated * psi * detector_scores)
            weights, trust_updates, trust_context = self._trust_transform(
                round_idx, selected, safe_updates, original_weights,
                accumulated, rho_calibrated, clip_threshold,
                psi=psi, original_si_raw_scores=original_si_raw_scores,
                task_quality=(quality if cfg.trust_variant ==
                              'trust_soft_task_gate' else None))
            if (cfg.trust_variant == 'trust_soft_rescue' and
                    getattr(cfg, 'trusted_root_gain_diagnostic', False)):
                # trust_updates is the very tensor used below in delta;
                # trust_soft_rescue has no root-relative clipping.
                trust_context['logs']['root_validation_gain_diagnostics'] = (
                    self._diagnose_trusted_root_gains(
                        round_idx, selected, trust_updates,
                        trust_context['logs']['rescue_candidate_mask']))
            effective = weights > 0.
            if weights.sum() <= EPS:
                delta = (trust_context['fallback_delta']
                         if trust_context['safe_mode_triggered']
                         else torch.zeros_like(self.theta))
                effective = torch.zeros_like(effective)
            else:
                delta = (weights[:, None] * trust_updates).sum(0)
            decision = trust_context['decision']

            effective_np = effective.detach().cpu().numpy()
            admitted_clients = selected[effective_np].tolist()
            commit_ok = True
            if admitted_clients:
                digest = safe_updates[effective][
                    :, self.fp_idx].cpu().numpy().tobytes()
                proposed = self.theta + cfg.server_lr * delta
                commit_ok = self.chain.commit(
                    round_idx, admitted_clients, digest,
                    proposed[self.fp_idx].cpu().numpy().tobytes())
                if not commit_ok:
                    delta = torch.zeros_like(delta)
                    weights = torch.zeros_like(weights)
                    effective_np = np.zeros_like(effective_np)
                    admitted_clients = []
                    decision = 'consensus_failed'

            selected_set = set(map(int, selected))
            honest_selected = selected_set - self.mal
            detector_clients = set(map(int, selected[detector]))
            effective_clients = set(map(int, admitted_clients))
            honest_count = len(honest_selected)
            honest_reject = len(honest_selected - effective_clients)
            detector_honest_reject = len(honest_selected - detector_clients)
            squared_weight = float(weights.square().sum().item())
            ess = 1. / squared_weight if squared_weight > 0. else 0.
            broadcast_clients = (
                list(range(cfg.n_clients))
                if (rho_calibrated == 0. and commit_ok) or
                trust_context['safe_mode_triggered']
                else admitted_clients)
            rejected_clients = sorted(
                selected_set - set(map(int, admitted_clients)))
            logs = trust_context['logs']
            if (cfg.trust_variant == 'trust_soft_gain_rescue' and
                    getattr(cfg, 'normal_path_gain_diagnostic', False) and
                    round_idx + 1 in (1, 4, 5, 7, 9)):
                # Diagnostic only: use post-consensus effective weights, but
                # the pre-global-update theta and the normal clipped updates.
                normal_path = (logs['original_si_raw_mass'] >
                               cfg.rescue_weight_eps)
                logs['normal_path_gain_is_normal_mass'] = bool(normal_path)
                candidate_mask = (weights > 0.).detach().cpu().tolist()
                if not normal_path:
                    candidate_mask = [False] * len(selected)
                logs['normal_path_gain_candidate_mask'] = candidate_mask
                logs['normal_path_pre_gain_final_weights'] = (
                    weights.detach().cpu().tolist())
                logs['normal_path_validation_gain_diagnostics'] = (
                    self._diagnose_trusted_root_gains(
                        round_idx, selected, trust_updates, candidate_mask,
                        for_gain_gate=True))
            if cfg.trust_variant == 'trust_soft_rescue':
                logs.update(validator_diagnostics)
                if logs['rescue_triggered'] and not commit_ok:
                    logs['rescue_succeeded'] = False
                    logs['rescue_failed'] = True
                    logs['rescue_reason'] = 'RESCUE_CONSENSUS_FAILED'
                logs['n_effective_aggregation_clients'] = len(admitted_clients)
                logs['effective_aggregation_client_ids'] = list(admitted_clients)
                logs['zero_weight_after_rescue'] = bool(weights.sum() <= EPS)
            elif cfg.trust_variant == 'trust_soft_gain_rescue':
                if logs['gain_rescue_triggered'] and not commit_ok:
                    logs['gain_rescue_succeeded'] = False
                    logs['gain_rescue_failed'] = True
                    logs['gain_rescue_reason'] = 'GAIN_RESCUE_CONSENSUS_FAILED'
                    logs['gain_rescue_weights'] = [0.] * len(selected)
                    logs['gain_rescue_client_ids'] = []
                    logs['gain_rescue_client_count'] = 0
                logs['n_effective_aggregation_clients'] = len(admitted_clients)
                logs['effective_aggregation_client_ids'] = list(admitted_clients)
                logs['zero_weight_after_gain_rescue'] = bool(weights.sum() <= EPS)
            elif cfg.trust_variant == 'trust_soft_gain_gate':
                if not commit_ok:
                    logs['gain_gate_reason'] = 'CONSENSUS_FAILED'
                    logs['normal_gain_gate_survivor_count'] = 0
                    logs['gain_rescue_survivor_count'] = 0
                    logs['rescue_client_ids'] = []
                    if logs['gain_rescue_triggered']:
                        logs['gain_rescue_succeeded'] = False
                        logs['gain_rescue_failed'] = True
                logs['effective_aggregation_client_ids'] = list(admitted_clients)
                logs['n_effective_aggregation_clients'] = len(admitted_clients)
                logs['zero_weight_final'] = bool(weights.sum() <= EPS)
                if (getattr(cfg, 'round4_scaling_diagnostic', False) and
                        round_idx + 1 == 4):
                    logs['round4_weight_scaling_diagnostic'] = (
                        self._round4_weight_scaling_diagnostic(
                            selected, trust_updates, weights, logs))
                if getattr(cfg, 'task_aligned_gain_diagnostic', False):
                    logs['task_aligned_gain_diagnostic'] = (
                        self._task_aligned_gain_diagnostic(
                            round_idx, selected, trust_updates, logs,
                            psi, detector, quality))
            elif cfg.trust_variant == 'trust_soft_task_gate':
                # Labels are attached only after weighting and consensus;
                # none entered the task utility or aggregation calculation.
                final_mass = float(weights.sum().item())
                final_squared_mass = float(weights.square().sum().item())
                ess = (final_mass * final_mass / final_squared_mass
                       if final_squared_mass > 0. else 0.)
                task_pass_ids = {
                    int(client) for client, passed in zip(
                        selected, logs['task_pass_mask']) if passed}
                logs['honest_task_pass_count'] = len(task_pass_ids - self.mal)
                logs['malicious_task_pass_count'] = len(task_pass_ids & self.mal)
                logs['effective_malicious_weight_mass'] = sum(
                    float(weight) for client, weight in zip(
                        selected, weights.detach().cpu().tolist())
                    if int(client) in self.mal)
                logs['effective_honest_weight_mass'] = sum(
                    float(weight) for client, weight in zip(
                        selected, weights.detach().cpu().tolist())
                    if int(client) not in self.mal)
                logs['surviving_weight_mass'] = final_mass
                logs['zero_update_round'] = bool(delta.norm().item() <= EPS)
                logs['task_gate_client_diagnostics'] = [
                    dict(row,
                         is_malicious=(row['client_id'] in self.mal),
                         final_weight=float(weights[row['position']].item()))
                    for row in logs['task_gate_client_diagnostics']]
            fallback_weights = logs['fallback_client_aggregation_weights']
            logs['n_effective'] = (
                sum(weight > 0. for weight in fallback_weights)
                if trust_context['safe_mode_triggered']
                else len(admitted_clients))
            info = dict(
                A=broadcast_clients,
                selected_client_ids=list(map(int, selected)),
                admitted_client_ids=list(map(int, admitted_clients)),
                rejected_client_ids=rejected_clients,
                detector_admitted_client_ids=(
                    selected[detector].astype(int).tolist()),
                defense_mask=detector.astype(bool).tolist(),
                admission_mask=effective_np.astype(bool).tolist(),
                client_update_fingerprint=hashlib.sha256(
                    safe_updates.detach().cpu().numpy().tobytes()).hexdigest(),
                client_update_norms=(
                    safe_updates.norm(dim=1).detach().cpu().tolist()),
                clip_threshold=clip_threshold,
                clipping_threshold=clip_threshold,
                clip_thresholds=[clip_threshold] * len(selected),
                defense_frozen=False,
                defense_replayed=False,
                phi_round=phi.detach().cpu().tolist(),
                aggregation_weights=weights.detach().cpu().tolist(),
                n_participating=len(selected),
                n_selected=len(selected),
                n_admit=len(admitted_clients),
                n_admitted=len(admitted_clients),
                n_rejected=len(rejected_clients),
                n_selected_honest=honest_count,
                n_rejected_honest=honest_reject,
                detector_n_admit=int(np.sum(detector)),
                raw_rejection_count=int(len(selected) - np.sum(detector)),
                honest_reject=honest_reject,
                honest_reject_ratio=(honest_reject / honest_count
                                     if honest_count else 0.),
                detector_honest_reject=detector_honest_reject,
                detector_honest_reject_ratio=(
                    detector_honest_reject / honest_count
                    if honest_count else 0.),
                mal_admit=len(effective_clients & self.mal),
                rho_raw=rho_raw, rho0=self.rho0,
                rho0_estimate=self.rho0,
                rho_calibrated=rho_calibrated,
                ess=ess, calibrating=False,
                calibration_active=False,
                calibration_round=None,
                calibration_observations=list(map(
                    float, self.rho0_observations)),
                decision_reason=decision,
                commit_ok=commit_ok,
                shapley_time=elapsed)
            info.update(logs)
            return delta, info
        finally:
            self._root_update = None
            self._invalid_update_mask = None
            self._raw_update_norms = None
            self._base_staleness_norms = None

    def _trust_transform(self, round_idx, selected, updates, original_weights,
                         accumulated, rho, original_clip_bound, *, psi=None,
                         original_si_raw_scores=None, task_quality=None):
        cfg = self.cfg
        variant = cfg.trust_variant
        root = self._root_update
        n = len(selected)
        root_norm = float(root.norm().item())
        root_valid = bool(torch.isfinite(root).all().item() and
                          math.isfinite(root_norm) and root_norm > EPS)
        invalid = self._invalid_update_mask
        norms = updates.norm(dim=1)
        valid_clients = (~invalid) & torch.isfinite(norms) & (norms > EPS)
        cosine = torch.zeros(n, dtype=updates.dtype, device=self.dev)
        if root_valid:
            candidate = (updates * root[None, :]).sum(dim=1) / (
                (norms + EPS) * (root_norm + EPS))
            candidate = torch.where(torch.isfinite(candidate), candidate,
                                    torch.zeros_like(candidate))
            cosine = torch.where(valid_clients, candidate.clamp(-1., 1.),
                                 torch.zeros_like(candidate))
        trust = cosine.clamp_min(0.)
        if variant in ('trust_soft', 'trust_soft_rescue',
                       'trust_soft_gain_rescue', 'trust_soft_gain_gate',
                       'trust_soft_task_gate'):
            # No hard threshold in the soft variant: only T_i=0 removes mass.
            gate = valid_clients & root_valid & (trust > 0.)
        else:
            gate = valid_clients & root_valid & (cosine > cfg.trust_threshold)
        original_admitted = original_weights > 0
        eligible = gate & original_admitted

        # The existing rho-calibrated SI clip is always first. Only the
        # legacy clip/shapley/safe variants add a root-relative clip.
        after_original = calibrated_updates(updates, original_clip_bound, rho)
        original_norms = after_original.norm(dim=1)
        after_root = after_original
        if variant in ('trust_clip', 'trust_shapley', 'trust_safe'):
            root_bound = cfg.root_clip_kappa * root_norm if root_valid else 0.
            scale = (root_bound / (original_norms + EPS)).clamp(max=1.)
            after_root = after_original * scale[:, None]
        root_clipped_norms = after_root.norm(dim=1)

        factor = torch.ones_like(trust)
        if variant in ('trust_soft', 'trust_soft_rescue',
                       'trust_soft_gain_rescue', 'trust_soft_gain_gate',
                       'trust_soft_task_gate'):
            # original_weights already contain SI-ChainFL's Shapley logic.
            factor = trust.pow(cfg.trust_soft_gamma)
        elif variant in ('trust_shapley', 'trust_safe'):
            factor = (trust.pow(cfg.trust_gamma) *
                      (cfg.epsilon_phi + accumulated.clamp_min(0.)).pow(
                          cfg.shapley_beta))
            factor = torch.where(torch.isfinite(factor), factor,
                                 torch.zeros_like(factor))
        weighted = torch.where(eligible, original_weights * factor,
                               torch.zeros_like(original_weights))
        weighted = torch.where(torch.isfinite(weighted), weighted,
                               torch.zeros_like(weighted))
        total = float(weighted.sum().item())
        rescue_logs = None
        if variant == 'trust_soft_rescue':
            if psi is None or original_si_raw_scores is None:
                raise ValueError('Rescue requires pre-suppression SI scores')
            original_mass = float(original_si_raw_scores.sum().item())
            zero_mass = math.isfinite(original_mass) and (
                original_mass <= cfg.rescue_weight_eps)
            rescue_candidate = torch.zeros(n, dtype=torch.bool, device=self.dev)
            rescue_gate = (valid_clients & root_valid &
                           (cosine > cfg.trust_threshold) & (trust > 0.))
            rescue_raw = torch.zeros_like(original_weights)
            rescue_weights = torch.zeros_like(original_weights)
            rescue_mass = 0.
            rescue_succeeded = False
            reason = 'NOT_TRIGGERED'
            if zero_mass:
                # Deliberately do not require detector or original_weights here.
                rescue_candidate = (rescue_gate & (psi > 0.) &
                                    torch.isfinite(psi))
                sample_sizes = torch.as_tensor(
                    self.n_i[selected], dtype=psi.dtype, device=psi.device)
                candidate_scores = sample_sizes * psi * factor
                rescue_raw = torch.where(
                    rescue_candidate & torch.isfinite(candidate_scores),
                    candidate_scores, torch.zeros_like(candidate_scores))
                rescue_mass = float(rescue_raw.sum().item())
                if math.isfinite(rescue_mass) and rescue_mass > cfg.rescue_weight_eps:
                    rescue_weights = rescue_raw / rescue_mass
                    weighted = rescue_raw
                    total = rescue_mass
                    rescue_succeeded = True
                    reason = 'RESCUE_SUCCESS'
                elif not bool((psi > 0.).any().item()):
                    reason = 'RESCUE_NO_POSITIVE_CONTRIBUTION'
                elif not bool(rescue_gate.any().item()):
                    reason = 'RESCUE_NO_POSITIVE_TRUST'
                else:
                    reason = 'RESCUE_NUMERICAL_ZERO'
            rescue_logs = dict(
                positive_contributions=accumulated.clamp_min(0.).detach().cpu().tolist(),
                psi_values=psi.detach().cpu().tolist(),
                original_si_raw_scores=original_si_raw_scores.detach().cpu().tolist(),
                original_si_raw_mass=original_mass,
                original_si_zero_mass=zero_mass,
                original_admitted_client_ids=selected[original_admitted.detach().cpu().numpy()].astype(int).tolist(),
                original_admitted_count=int(original_admitted.sum().item()),
                rescue_triggered=zero_mass,
                rescue_succeeded=rescue_succeeded,
                rescue_failed=zero_mass and not rescue_succeeded,
                rescue_reason=reason,
                rescue_candidate_mask=rescue_candidate.detach().cpu().tolist(),
                rescue_trust_gate_mask=rescue_gate.detach().cpu().tolist(),
                rescue_candidate_count=int(rescue_candidate.sum().item()),
                rescue_positive_contribution_count=int((psi > 0.).sum().item()),
                rescue_positive_trust_count=int(rescue_gate.sum().item()),
                rescue_raw_scores=rescue_raw.detach().cpu().tolist(),
                rescue_raw_mass=rescue_mass,
                rescue_weights=rescue_weights.detach().cpu().tolist(),
                rescue_client_ids=selected[(rescue_weights > 0.).detach().cpu().numpy()].astype(int).tolist(),
                rescue_client_count=int((rescue_weights > 0.).sum().item()))
        gain_rescue_logs = None
        if variant == 'trust_soft_gain_rescue':
            if psi is None or original_si_raw_scores is None:
                raise ValueError('Gain rescue requires pre-suppression SI scores')
            original_mass = float(original_si_raw_scores.sum().item())
            zero_mass = (math.isfinite(original_mass) and
                         original_mass <= cfg.rescue_weight_eps)
            pre_gain = torch.zeros(n, dtype=torch.bool, device=self.dev)
            gain_pass = torch.zeros_like(pre_gain)
            gain_rows = [None] * n
            gain_raw = torch.zeros_like(original_weights)
            gain_weights = torch.zeros_like(original_weights)
            gain_mass = 0.
            gain_succeeded = False
            reason = 'NOT_TRIGGERED'
            if zero_mass:
                # calibrated_weights also suppresses this mass; make the
                # failure path explicitly zero even at the numerical boundary.
                weighted = torch.zeros_like(weighted)
                total = 0.
                # Detector/admission and original weights are deliberately not
                # required: they are precisely what collapsed in this branch.
                pre_gain = (valid_clients & root_valid &
                            (cosine > cfg.trust_threshold) &
                            (trust > 0.) & (psi > 0.) & torch.isfinite(psi))
                if bool(pre_gain.any().item()):
                    gain_rows = self._diagnose_trusted_root_gains(
                        round_idx, selected, after_root,
                        pre_gain.detach().cpu().tolist(), for_gain_gate=True)
                    gain_pass = torch.as_tensor(
                        [item is not None and
                         item['root_validation_gain'] > 0. for item in gain_rows],
                        dtype=torch.bool, device=self.dev)
                gain_candidates = pre_gain & gain_pass
                sample_sizes = torch.as_tensor(
                    self.n_i[selected], dtype=psi.dtype, device=psi.device)
                candidate_scores = sample_sizes * psi * factor
                gain_raw = torch.where(
                    gain_candidates & torch.isfinite(candidate_scores),
                    candidate_scores, torch.zeros_like(candidate_scores))
                gain_mass = float(gain_raw.sum().item())
                if math.isfinite(gain_mass) and gain_mass > cfg.rescue_weight_eps:
                    gain_weights = gain_raw / gain_mass
                    weighted = gain_raw
                    total = gain_mass
                    gain_succeeded = True
                    reason = 'GAIN_RESCUE_SUCCESS'
                elif not bool((psi > 0.).any().item()):
                    reason = 'GAIN_RESCUE_NO_POSITIVE_CONTRIBUTION'
                elif not bool(pre_gain.any().item()):
                    reason = 'GAIN_RESCUE_NO_POSITIVE_TRUST'
                elif not bool(gain_pass.any().item()):
                    reason = 'GAIN_RESCUE_NO_POSITIVE_GAIN'
                else:
                    reason = 'GAIN_RESCUE_NUMERICAL_ZERO'
            elif not bool((weighted > 0.).any().item()):
                # A positive original SI mass rejected by root trust is not a
                # zero-mass SI failure and must remain fail-closed.
                reason = 'TRUST_REJECT_ALL'
            gain_client_mask = gain_weights > 0.
            gain_rescue_logs = dict(
                positive_contributions=accumulated.clamp_min(0.).detach().cpu().tolist(),
                psi_values=psi.detach().cpu().tolist(),
                original_si_raw_scores=original_si_raw_scores.detach().cpu().tolist(),
                original_si_raw_mass=original_mass,
                original_si_zero_mass=zero_mass,
                original_admitted_client_ids=selected[
                    original_admitted.detach().cpu().numpy()].astype(int).tolist(),
                original_admitted_count=int(original_admitted.sum().item()),
                pre_gain_rescue_candidate_mask=pre_gain.detach().cpu().tolist(),
                pre_gain_rescue_candidate_count=int(pre_gain.sum().item()),
                root_validation_gain_diagnostics=gain_rows,
                gain_pass_mask=gain_pass.detach().cpu().tolist(),
                gain_rescue_candidate_mask=(pre_gain & gain_pass).detach().cpu().tolist(),
                gain_evaluated_client_count=sum(item is not None for item in gain_rows),
                positive_gain_client_count=int(gain_pass.sum().item()),
                gain_rescue_triggered=zero_mass,
                gain_rescue_succeeded=gain_succeeded,
                gain_rescue_failed=zero_mass and not gain_succeeded,
                gain_rescue_reason=reason,
                gain_rescue_raw_scores=gain_raw.detach().cpu().tolist(),
                gain_rescue_raw_mass=gain_mass,
                gain_rescue_weights=gain_weights.detach().cpu().tolist(),
                gain_rescue_client_ids=selected[
                    gain_client_mask.detach().cpu().numpy()].astype(int).tolist(),
                gain_rescue_client_count=int(gain_client_mask.sum().item()))
        unified_logs = None
        if variant == 'trust_soft_gain_gate':
            if psi is None or original_si_raw_scores is None:
                raise ValueError('Unified gain gate requires pre-suppression SI scores')
            original_mass = float(original_si_raw_scores.sum().item())
            normal_path = math.isfinite(original_mass) and (
                original_mass > cfg.rescue_weight_eps)
            zero_mass = math.isfinite(original_mass) and (
                original_mass <= cfg.rescue_weight_eps)
            soft_raw = weighted.clone()  # Exact existing trust_soft raw weights.
            trust_candidates = soft_raw > 0.
            rescue_candidates = torch.zeros(n, dtype=torch.bool, device=self.dev)
            if zero_mass:
                # Unlike the normal path, zero-mass rescue needs positive psi;
                # neither detector admission nor original weight is required.
                rescue_candidates = (
                    valid_clients & root_valid &
                    (cosine > cfg.trust_threshold) & (trust > 0.) &
                    (psi > 0.) & torch.isfinite(psi))
                sizes = torch.as_tensor(
                    self.n_i[selected], dtype=psi.dtype, device=psi.device)
                rescue_scores = sizes * psi * factor
                pre_gain_raw = torch.where(
                    rescue_candidates & torch.isfinite(rescue_scores),
                    rescue_scores, torch.zeros_like(rescue_scores))
                gain_candidates = rescue_candidates
            elif normal_path:
                pre_gain_raw = soft_raw
                gain_candidates = trust_candidates
            else:
                pre_gain_raw = torch.zeros_like(soft_raw)
                gain_candidates = torch.zeros_like(trust_candidates)
            pre_gain_mass = float(pre_gain_raw.sum().item())
            if normal_path and math.isfinite(pre_gain_mass):
                # Mirror the existing trust_soft normalizer for this log.
                pre_gain_weights = pre_gain_raw / (pre_gain_mass + EPS)
            elif math.isfinite(pre_gain_mass) and pre_gain_mass > EPS:
                pre_gain_weights = pre_gain_raw / pre_gain_mass
            else:
                pre_gain_weights = torch.zeros_like(pre_gain_raw)
            gain_rows = [None] * n
            if bool(gain_candidates.any().item()):
                gain_rows = self._diagnose_trusted_root_gains(
                    round_idx, selected, after_root,
                    gain_candidates.detach().cpu().tolist(),
                    for_gain_gate=True)
            gain_pass = torch.as_tensor(
                [item is not None and item['root_validation_gain'] > 0.
                 for item in gain_rows], dtype=torch.bool, device=self.dev)
            verified = gain_candidates & gain_pass
            final_raw = torch.where(
                verified & torch.isfinite(pre_gain_raw), pre_gain_raw,
                torch.zeros_like(pre_gain_raw))
            final_mass = float(final_raw.sum().item())
            final_nonzero = (math.isfinite(final_mass) and
                             final_mass > cfg.rescue_weight_eps)
            unified_weights = (final_raw / final_mass if final_nonzero
                               else torch.zeros_like(final_raw))
            weighted = final_raw
            total = final_mass if math.isfinite(final_mass) else 0.
            if normal_path:
                if not bool(trust_candidates.any().item()):
                    reason = 'TRUST_REJECT_ALL'
                elif not bool(gain_pass.any().item()):
                    reason = 'NORMAL_GAIN_GATE_REJECT_ALL'
                elif not final_nonzero:
                    reason = 'NORMAL_GAIN_GATE_NUMERICAL_ZERO'
                else:
                    reason = 'NORMAL_GAIN_GATE_SUCCESS'
            elif zero_mass:
                if not bool((psi > 0.).any().item()):
                    reason = 'GAIN_RESCUE_NO_POSITIVE_CONTRIBUTION'
                elif not bool(rescue_candidates.any().item()):
                    reason = 'GAIN_RESCUE_NO_POSITIVE_TRUST'
                elif not bool(gain_pass.any().item()):
                    reason = 'GAIN_RESCUE_NO_POSITIVE_GAIN'
                elif not final_nonzero:
                    reason = 'GAIN_RESCUE_NUMERICAL_ZERO'
                else:
                    reason = 'GAIN_RESCUE_SUCCESS'
            else:
                reason = 'ORIGINAL_SI_NONFINITE_MASS'
            effective_mask = unified_weights > 0.
            unified_logs = dict(
                positive_contributions=accumulated.clamp_min(0.).detach().cpu().tolist(),
                psi_values=psi.detach().cpu().tolist(),
                original_si_raw_scores=original_si_raw_scores.detach().cpu().tolist(),
                original_si_raw_mass=original_mass,
                original_si_zero_mass=zero_mass,
                original_admitted_client_ids=selected[
                    original_admitted.detach().cpu().numpy()].astype(int).tolist(),
                original_admitted_count=int(original_admitted.sum().item()),
                trust_soft_raw_weights=soft_raw.detach().cpu().tolist(),
                trust_soft_candidate_mask=trust_candidates.detach().cpu().tolist(),
                trust_soft_candidate_ids=selected[
                    trust_candidates.detach().cpu().numpy()].astype(int).tolist(),
                trust_candidate_count=int(trust_candidates.sum().item()),
                zero_mass_rescue_candidate_mask=rescue_candidates.detach().cpu().tolist(),
                gain_candidate_mask=gain_candidates.detach().cpu().tolist(),
                root_validation_gain_diagnostics=gain_rows,
                gain_gate_pass_mask=gain_pass.detach().cpu().tolist(),
                pre_gain_weights=pre_gain_weights.detach().cpu().tolist(),
                final_raw_weights=final_raw.detach().cpu().tolist(),
                gain_verified_client_ids=selected[
                    verified.detach().cpu().numpy()].astype(int).tolist(),
                gain_evaluated_client_count=sum(item is not None for item in gain_rows),
                positive_gain_client_count=int(gain_pass.sum().item()),
                normal_gain_gate_active=normal_path,
                normal_gain_gate_survivor_count=(
                    int(effective_mask.sum().item()) if normal_path else 0),
                normal_gain_gate_reject_all=(
                    normal_path and bool(trust_candidates.any().item())
                    and not final_nonzero),
                gain_rescue_triggered=zero_mass,
                gain_rescue_candidate_count=int(rescue_candidates.sum().item()),
                gain_rescue_survivor_count=(
                    int(effective_mask.sum().item()) if zero_mass else 0),
                gain_rescue_succeeded=zero_mass and final_nonzero,
                gain_rescue_failed=zero_mass and not final_nonzero,
                rescue_client_ids=(selected[
                    effective_mask.detach().cpu().numpy()].astype(int).tolist()
                    if zero_mass else []),
                gain_gate_reason=reason)
        task_gate_logs = None
        if variant == 'trust_soft_task_gate':
            if (psi is None or original_si_raw_scores is None or
                    task_quality is None):
                raise ValueError('Task gate requires existing SI scores and quality')
            original_mass = float(original_si_raw_scores.sum().item())
            normal_path = (math.isfinite(original_mass) and
                           original_mass > cfg.rescue_weight_eps)
            zero_mass = (math.isfinite(original_mass) and
                         original_mass <= cfg.rescue_weight_eps)
            soft_raw = weighted.clone()  # original SI weight * trust^gamma
            rescue_candidates = torch.zeros(
                n, dtype=torch.bool, device=self.dev)
            if normal_path:
                pre_raw = soft_raw
                path_type = 'NORMAL'
            elif zero_mass:
                rescue_candidates = (
                    valid_clients & root_valid & (trust > 0.) &
                    (psi > 0.) & torch.isfinite(psi))
                sizes = torch.as_tensor(
                    self.n_i[selected], dtype=psi.dtype, device=psi.device)
                rescue_scores = sizes * psi * factor
                pre_raw = torch.where(
                    rescue_candidates & torch.isfinite(rescue_scores),
                    rescue_scores, torch.zeros_like(rescue_scores))
                path_type = 'ZERO_MASS_RESCUE'
            else:
                pre_raw = torch.zeros_like(soft_raw)
                path_type = 'NONFINITE_SI_MASS'
            pre_mass = float(pre_raw.sum().item())
            if not math.isfinite(pre_mass):
                raise RuntimeError('Non-finite task-gate pre-gain mass')
            pre_weights = (pre_raw / (pre_mass + EPS) if pre_mass > 0.
                           else torch.zeros_like(pre_raw))
            candidates = pre_raw > 0.
            gains, utility_rows = self._scaled_task_gate_gains(
                selected, after_root, pre_weights, candidates,
                task_quality)
            task_pass = candidates & (gains > 0.)
            task_weights = pre_weights * task_pass.to(pre_weights.dtype)
            # Frozen rule: rejected mass is discarded, never renormalized.
            weighted = task_weights
            total = float(task_weights.sum().item())
            task_gate_logs = dict(
                original_si_raw_mass=original_mass,
                normal_task_path=normal_path,
                zero_mass_task_rescue=zero_mass,
                task_path_type=path_type,
                trust_soft_raw_weights=soft_raw.detach().cpu().tolist(),
                task_pre_raw_weights=pre_raw.detach().cpu().tolist(),
                task_pre_raw_mass=pre_mass,
                task_pre_gain_weights=pre_weights.detach().cpu().tolist(),
                task_candidate_mask=candidates.detach().cpu().tolist(),
                task_pass_mask=task_pass.detach().cpu().tolist(),
                task_candidate_count=int(candidates.sum().item()),
                task_pass_count=int(task_pass.sum().item()),
                pre_gate_weight_mass=float(pre_weights.sum().item()),
                surviving_weight_mass=total,
                task_gate_client_diagnostics=[dict(
                    client_id=row['client_id'], position=row['position'],
                    path_type=path_type,
                    pre_gain_weight=float(
                        pre_weights[row['position']].item()),
                    root_cosine=float(
                        cosine[row['position']].item()),
                    task_utility_before=row['task_utility_before'],
                    task_utility_after=row['task_utility_after'],
                    task_utility_gain=row['task_utility_gain'],
                    task_pass=bool(task_pass[row['position']].item()),
                    final_weight=float(
                        task_weights[row['position']].item()))
                    for row in utility_rows])
        if variant == 'trust_soft_rescue' and rescue_logs['rescue_succeeded']:
            weights = rescue_weights
        elif (variant == 'trust_soft_gain_rescue' and
              gain_rescue_logs['gain_rescue_succeeded']):
            weights = gain_weights
        elif variant == 'trust_soft_gain_gate':
            weights = unified_weights
        elif variant == 'trust_soft_task_gate':
            weights = task_weights
        elif variant in ('trust_soft', 'trust_soft_rescue',
                         'trust_soft_gain_rescue'):
            weights = (weighted / (total + EPS) if math.isfinite(total)
                       else torch.zeros_like(weighted))
        else:
            weights = (weighted / total if math.isfinite(total) and total > EPS
                       else torch.zeros_like(weighted))
        squared = float(weights.square().sum().item())
        ess = ((float(weights.sum().item()) ** 2) / squared
               if squared > 0. else 0.) if variant == 'trust_soft_task_gate' else (
                   1. / squared if squared > 0. else 0.)
        n_trust_pass = int(gate.sum().item())
        trust_pass_ratio = n_trust_pass / max(n, 1)
        reasons = []
        if variant == 'trust_gate_minimal_safe':
            # Only genuinely unusable client aggregation triggers rescue.
            effective_count = int((weighted > 0.).sum().item())
            if effective_count == 0:
                safe_reason = 'NO_TRUSTED_CLIENT'
            elif total <= cfg.minimal_safe_weight_eps:
                safe_reason = 'ZERO_WEIGHT_MASS'
            else:
                safe_reason = 'NONE'
            safe_mode = safe_reason != 'NONE'
        else:
            if not root_valid:
                reasons.append('invalid_root_reference')
            if variant == 'trust_safe':
                if n_trust_pass < cfg.min_trusted_clients:
                    reasons.append('too_few_trusted_clients')
                if trust_pass_ratio < cfg.min_trust_pass_ratio:
                    reasons.append('low_trust_pass_ratio')
                if ess < cfg.min_ess:
                    reasons.append('low_ess')
                if total <= EPS or not math.isfinite(total):
                    reasons.append('zero_client_weight')
            elif total <= EPS or not math.isfinite(total):
                reasons.append('zero_client_weight')
            safe_mode = variant == 'trust_safe' and bool(reasons)
            safe_reason = ';'.join(reasons)
        fallback_delta = torch.zeros_like(self.theta)
        fallback_client_weights = torch.zeros_like(weights)
        fallback_root_weight = 0.
        if variant == 'trust_gate_minimal_safe' and safe_mode:
            # local_train(theta, root, val) is the same update representation
            # used by FLTrust; the outer FL round applies server_lr once.
            if root_valid:
                fallback_delta = root.clone()
                fallback_root_weight = 1.
            weights = torch.zeros_like(weights)
        elif safe_mode:
            if root_valid:
                trusted_delta = cfg.eta_root * root
                if cfg.fallback_mode == 'root':
                    fallback_delta = trusted_delta
                    fallback_root_weight = 1.
                else:
                    client_delta = (weights[:, None] * after_root).sum(0)
                    fallback_delta = ((1. - cfg.lambda_safe) * client_delta +
                                      cfg.lambda_safe * trusted_delta)
                    fallback_client_weights = (1. - cfg.lambda_safe) * weights
                    fallback_root_weight = cfg.lambda_safe
                if not bool(torch.isfinite(fallback_delta).all().item()):
                    fallback_delta = torch.zeros_like(self.theta)
                    fallback_client_weights = torch.zeros_like(weights)
                    fallback_root_weight = 0.
                    reasons.append('invalid_fallback_update')
            # No trustworthy root means no update, never an untrusted client
            # aggregate. Safe mode has no admitted client weights.
            weights = torch.zeros_like(weights)
        if variant == 'trust_gate_minimal_safe':
            decision = ('trust_gate_minimal_safe_root' if safe_mode and root_valid
                        else 'invalid_root_reference' if not root_valid
                        else variant)
        else:
            decision = ('trust_safe_' + cfg.fallback_mode if safe_mode and root_valid
                        else 'invalid_root_reference' if not root_valid
                        else 'trust_no_effective_weight' if total <= EPS
                        else variant)

        def nullable(value, index):
            return (float(value[index].item())
                    if bool(valid_clients[index].item()) else None)

        def finite_values(tensor):
            return [float(value) if math.isfinite(float(value)) else None
                    for value in tensor.detach().cpu().tolist()]

        root_cosines = [nullable(cosine, i) if root_valid else None
                        for i in range(n)]
        original_weight_values = original_weights.detach().cpu().tolist()
        final_weight_values = weights.detach().cpu().tolist()
        logs = dict(
            trust_variant=variant,
            trusted_root_split='val',
            root_reference_valid=root_valid,
            root_update_norm=root_norm if root_valid else None,
            root_cosines=root_cosines,
            trust_scores=[float(v) for v in trust.detach().cpu().tolist()],
            trusted_gate_pass=gate.detach().cpu().tolist(),
            original_aggregation_weights=original_weight_values,
            trust_shapley_factors=factor.detach().cpu().tolist(),
            trust_multipliers=factor.detach().cpu().tolist(),
            final_unnormalized_weights=finite_values(weighted),
            original_admission_mask=original_admitted.detach().cpu().tolist(),
            invalid_client_updates=invalid.detach().cpu().tolist(),
            raw_client_update_norms=self._raw_update_norms,
            client_base_staleness_norms=self._base_staleness_norms,
            norm_after_original_clipping=finite_values(original_norms),
            norm_after_root_clipping=(
                None if variant in ('trust_soft', 'trust_soft_rescue',
                                    'trust_soft_gain_rescue',
                                    'trust_soft_gain_gate',
                                    'trust_soft_task_gate',
                                    'trust_gate_minimal_safe')
                else finite_values(root_clipped_norms)),
            root_clip_bound=(cfg.root_clip_kappa * root_norm
                             if root_valid and variant in (
                                 'trust_clip', 'trust_shapley', 'trust_safe')
                             else None),
            n_trust_pass=n_trust_pass,
            n_effective=int((weights > 0).sum().item()),
            trust_pass_ratio=trust_pass_ratio,
            trusted_weight_mass=float(original_weights[gate].sum().item()),
            mean_trust=float(trust.mean().item()),
            median_trust=float(statistics.median(
                trust.detach().cpu().tolist())),
            sum_trust=float(trust.sum().item()),
            trust_weight_sum_before_normalizing=total,
            trust_ess_before_fallback=ess,
            safe_mode_triggered=safe_mode,
            safe_mode_reason=safe_reason,
            fallback_mode=('root' if safe_mode and variant ==
                           'trust_gate_minimal_safe' else
                           cfg.fallback_mode if safe_mode else None),
            fallback_client_aggregation_weights=(
                fallback_client_weights.detach().cpu().tolist()),
            fallback_root_weight=fallback_root_weight,
            fallback_root_delta_norm=(float(fallback_delta.norm().item())
                                      if safe_mode else None),
            effective_weight_values_before_consensus=final_weight_values)
        if rescue_logs is not None:
            logs.update(rescue_logs)
        if gain_rescue_logs is not None:
            logs.update(gain_rescue_logs)
        if unified_logs is not None:
            logs.update(unified_logs)
            if getattr(cfg, 'task_aligned_gain_diagnostic', False):
                # Expose already-computed pre-gate scores; no new decision or
                # random operation is introduced by the diagnostic switch.
                logs['diagnostic_pre_gain_raw_weights'] = (
                    pre_gain_raw.detach().cpu().tolist())
                logs['diagnostic_pre_gain_raw_mass'] = pre_gain_mass
        if task_gate_logs is not None:
            logs.update(task_gate_logs)
        return weights, after_root, dict(
            fallback_delta=fallback_delta, safe_mode_triggered=safe_mode,
            decision=decision, logs=logs)
