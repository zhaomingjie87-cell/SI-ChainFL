"""Null-calibrated admission for the independent rare-event experiment.

This module intentionally leaves the legacy FL and rare-event implementations
unchanged.  A calibrated intensity continuously interpolates between exact
sample-size FedAvg (rho=0) and Shapley/admission aggregation (rho=1).  Frozen
reference collection does not alter this normal training path.
"""
import base64
import copy
import hashlib
import math
import time

import numpy as np
import torch

from fl import clip
from rare_event_experiment import RareEventFL


EPS = 1e-12


def calibrate_rho(rho_raw, rho0):
    """Return clip((rho_raw-rho0)/(1-rho0), 0, 1)."""
    rho_raw = float(rho_raw)
    rho0 = float(rho0)
    if not math.isfinite(rho_raw) or not 0. <= rho_raw <= 1.:
        raise ValueError('rho_raw 必须是 [0,1] 内的有限数。')
    if not math.isfinite(rho0) or not 0. <= rho0 < 1.:
        raise ValueError('rho0 必须是 [0,1) 内的有限数。')
    return min(1., max(0., (rho_raw - rho0) / (1. - rho0)))


def estimate_rho0(values, estimator='mean', quantile=.9, maximum=.95):
    """Estimate the clean-condition false-rejection baseline."""
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('rho0 校准样本为空或含非有限值。')
    if estimator == 'mean':
        estimate = values.mean()
    elif estimator == 'median':
        estimate = np.median(values)
    elif estimator == 'quantile':
        if not 0. <= quantile <= 1.:
            raise ValueError('--rho0_quantile 必须位于 [0,1]。')
        estimate = np.quantile(values, quantile)
    else:
        raise ValueError(f'未知 rho0 估计器: {estimator}')
    return min(float(maximum), max(0., float(estimate)))


def calibrated_weights(sample_sizes, psi, detector_admit, rho):
    """Blend FedAvg and defensive scores without retaining a hard mask."""
    sizes = torch.as_tensor(sample_sizes, dtype=psi.dtype, device=psi.device)
    detector = torch.as_tensor(
        detector_admit, dtype=psi.dtype, device=psi.device)
    if rho == 0.:
        # Keep this as a direct branch: it is the closest possible expression
        # of standard sample-size FedAvg in the current architecture.
        return sizes / sizes.sum().clamp_min(EPS)
    defensive_score = psi * detector
    raw = sizes * ((1. - rho) + rho * defensive_score)
    if not torch.isfinite(raw).all() or raw.sum() <= EPS:
        return torch.zeros_like(raw)
    return raw / raw.sum()


def calibrated_updates(updates, clip_bound, rho):
    """Disable clipping at rho=0 and introduce it continuously thereafter."""
    if rho == 0.:
        return updates
    clipped = clip(updates, clip_bound)
    return (1. - rho) * updates + rho * clipped


class CalibratedRareEventFL(RareEventFL):
    """RareEventFL with attack-free admission calibration diagnostics."""

    def __init__(self, cfg, defense_replay=None):
        super().__init__(cfg)
        self.rho0_observations = []
        self.rho0 = (float(cfg.rho0_fixed)
                     if cfg.rho0_mode == 'fixed' else 0.)
        self.defense_replay = defense_replay
        self.defense_trace = []
        if defense_replay is not None and len(defense_replay) != cfg.rounds:
            raise ValueError(
                '冻结防御参考轨迹轮数与 --rounds 不一致：'
                f'{len(defense_replay)} != {cfg.rounds}')

    @staticmethod
    def _encode_torch_rng(state):
        return base64.b64encode(
            state.detach().cpu().numpy().tobytes()).decode('ascii')

    @staticmethod
    def _decode_torch_rng(encoded):
        values = np.frombuffer(
            base64.b64decode(encoded.encode('ascii')),
            dtype=np.uint8).copy()
        return torch.from_numpy(values)

    def _capture_round_rng(self):
        state = dict(
            numpy=copy.deepcopy(self.rng.bit_generator.state),
            torch_cpu=self._encode_torch_rng(torch.get_rng_state()))
        if self.dev.type == 'cuda':
            state['torch_cuda'] = self._encode_torch_rng(
                torch.cuda.get_rng_state(self.dev))
        return state

    def _restore_round_rng(self, state):
        if not state or 'numpy' not in state or 'torch_cpu' not in state:
            raise ValueError(
                '冻结防御参考缺少轮开始 RNG 状态，无法保证客户端与训练随机性对齐。')
        self.rng.bit_generator.state = copy.deepcopy(state['numpy'])
        torch.set_rng_state(self._decode_torch_rng(state['torch_cpu']))
        if self.dev.type == 'cuda':
            if 'torch_cuda' not in state:
                raise ValueError('CUDA 回放缺少 torch_cuda RNG 状态。')
            torch.cuda.set_rng_state(
                self._decode_torch_rng(state['torch_cuda']), self.dev)

    def _current_rho0(self):
        if self.cfg.rho0_mode == 'fixed':
            return self.rho0
        return estimate_rho0(
            self.rho0_observations, self.cfg.rho0_estimator,
            self.cfg.rho0_quantile, self.cfg.rho0_max)

    def si_round(self, round_idx, selected, updates):
        cfg = self.cfg
        replay = (self.defense_replay[round_idx]
                  if self.defense_replay is not None else None)
        if replay is not None:
            expected_selected = list(map(int, replay['selected_client_ids']))
            if list(map(int, selected)) != expected_selected:
                raise AssertionError(
                    f'round={round_idx + 1} 客户端选择与参考轨迹不一致：'
                    f'{list(map(int, selected))} != {expected_selected}')
        if cfg.dp == 'local':
            updates = (clip(updates, cfg.clip) +
                       torch.randn_like(updates) * cfg.noise_mult * cfg.clip)

        quality = torch.as_tensor(
            [self.quality(client) for client in selected],
            dtype=torch.float32, device=self.dev)
        started = time.time()
        phi, valuer = self.shap(
            self.theta, updates, self.pred, self.z[selected], quality)
        if cfg.shapley_est == 'perm':
            phi = self.shap.perm_baseline(
                self.theta, updates, self.pred, self.z[selected], quality)
        if self.dev.type == 'cuda':
            torch.cuda.synchronize(self.dev)
        elapsed = time.time() - started
        if getattr(self.shap, 'last_event_mae_gain', None) is not None:
            self.event_mae_benefit[selected] = (
                cfg.gamma * self.event_mae_benefit[selected] +
                (1 - cfg.gamma) *
                self.shap.last_event_mae_gain.to(self.dev))

        self.Phi[selected] = (
            cfg.gamma * self.Phi[selected] + (1. - cfg.gamma) * phi)
        accumulated = self.Phi[selected]
        positive = accumulated.clamp_min(0)
        psi = positive / positive.max().clamp_min(EPS)
        frozen = bool(getattr(
            cfg, 'freeze_defense_for_utility_ablation', False))
        detector = (positive > 0).cpu().numpy()
        if replay is not None:
            detector = np.asarray(replay['defense_mask'], dtype=bool)
            if detector.shape != (len(selected),):
                raise ValueError(
                    f'round={round_idx + 1} 的 defense_mask 长度错误。')
        elif frozen:
            # Contribution-only ablation: Shapley is still recomputed, but it
            # cannot change admission, clipping, rho, or the FedAvg trajectory.
            detector = np.ones(len(selected), dtype=bool)
        elif cfg.method == 'sichainfl':
            detector &= self.chain.admit(
                self.votes(valuer, updates), psi.cpu().numpy())

        rho_raw = 1. - float(np.mean(detector))
        calibrating = cfg.rho0_mode == 'estimate' and not frozen
        if replay is not None:
            rho_raw = float(replay['rho_raw'])
            rho_calibrated = float(replay['rho_calibrated'])
            self.rho0 = float(replay.get('rho0', self.rho0))
            calibrating = bool(replay.get('calibrating', False))
        elif frozen:
            self.rho0 = 0.
            rho_raw = 0.
            rho_calibrated = 0.
        elif calibrating:
            self.rho0_observations.append(rho_raw)
            self.rho0 = self._current_rho0()
            # The clean calibration stage observes the detector, but must not
            # let the uncalibrated detector alter model aggregation.
            rho_calibrated = 0.
        else:
            rho_calibrated = calibrate_rho(rho_raw, self.rho0)

        clip_threshold = (float(replay['clip_threshold'])
                          if replay is not None else float(cfg.clip))
        weights = calibrated_weights(
            self.n_i[selected], psi, detector, rho_calibrated)
        if replay is not None:
            admitted_set = set(map(int, replay['admitted_client_ids']))
            effective = torch.as_tensor(
                [int(client) in admitted_set for client in selected],
                dtype=torch.bool, device=self.dev)
            weights = weights * effective.to(weights.dtype)
            if weights.sum() > EPS:
                weights = weights / weights.sum()
        else:
            effective = weights > 0
        if weights.sum() <= EPS:
            delta = torch.zeros_like(self.theta)
            if replay is None:
                effective = torch.zeros_like(effective)
            decision = 'skip_no_effective_weight'
        else:
            effective_updates = calibrated_updates(
                updates, clip_threshold, rho_calibrated)
            delta = (weights[:, None] * effective_updates).sum(0)
            if replay is not None:
                decision = 'replayed_defense_active_shapley'
            elif frozen:
                decision = 'frozen_defense_fedavg'
            elif calibrating:
                decision = 'clean_calibration_fedavg'
            elif rho_calibrated == 0.:
                decision = 'null_calibrated_fedavg'
            else:
                decision = 'null_calibrated_shrink'

        effective_np = effective.detach().cpu().numpy()
        admitted_clients = selected[effective_np].tolist()
        if replay is not None and admitted_clients != list(map(
                int, replay['admitted_client_ids'])):
            raise AssertionError(
                f'round={round_idx + 1} 准入集合无法按参考轨迹回放。')
        commit_ok = True
        if cfg.method == 'sichainfl' and admitted_clients:
            digest = updates[effective][:, self.fp_idx].cpu().numpy().tobytes()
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
        if replay is not None:
            expected_commit = bool(replay.get('commit_ok', True))
            if expected_commit and not commit_ok:
                raise AssertionError(
                    f'round={round_idx + 1} 共识结果与参考轨迹不一致。')
            if not expected_commit:
                commit_ok = False
                delta = torch.zeros_like(delta)
                weights = torch.zeros_like(weights)
                effective_np = np.zeros_like(effective_np)
                admitted_clients = []
                decision = 'replayed_consensus_failed'
            expected_admitted = list(map(
                int, replay['admitted_client_ids']))
            if admitted_clients != expected_admitted:
                raise AssertionError(
                    f'round={round_idx + 1} 回放后的最终准入集合不一致：'
                    f'{admitted_clients} != {expected_admitted}')

        selected_set = set(map(int, selected))
        honest_selected = selected_set - self.mal
        detector_clients = set(map(int, selected[detector]))
        effective_clients = set(map(int, admitted_clients))
        detector_honest_reject = len(honest_selected - detector_clients)
        honest_reject = len(honest_selected - effective_clients)
        honest_count = len(honest_selected)
        squared_weight = weights.square().sum()
        ess = (float(1. / squared_weight.item())
               if squared_weight.item() > 0. else 0.)

        # Standard FedAvg broadcasts the new global model to every client.
        # Preserve SI-ChainFL's admitted-only broadcast only while calibrated
        # defense is actually active.
        broadcast_clients = (list(range(cfg.n_clients))
                             if rho_calibrated == 0. and commit_ok
                             else admitted_clients)
        rejected_clients = sorted(
            set(map(int, selected)) - set(map(int, admitted_clients)))
        calibration_round = (
            replay.get('calibration_round') if replay is not None else
            len(self.rho0_observations) if calibrating else None)
        return delta, dict(
            A=broadcast_clients,
            selected_client_ids=list(map(int, selected)),
            admitted_client_ids=list(map(int, admitted_clients)),
            rejected_client_ids=rejected_clients,
            detector_admitted_client_ids=(
                selected[detector].astype(int).tolist()),
            defense_mask=detector.astype(bool).tolist(),
            admission_mask=effective_np.astype(bool).tolist(),
            client_update_fingerprint=hashlib.sha256(
                updates.detach().cpu().numpy().tobytes()).hexdigest(),
            client_update_norms=(
                updates.norm(dim=1).detach().cpu().tolist()),
            clip_threshold=clip_threshold,
            clipping_threshold=clip_threshold,
            clip_thresholds=[clip_threshold] * len(selected),
            defense_frozen=frozen,
            defense_replayed=replay is not None,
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
                detector_honest_reject / honest_count if honest_count else 0.),
            mal_admit=len(effective_clients & self.mal),
            rho_raw=rho_raw,
            rho0=self.rho0,
            rho0_estimate=self.rho0,
            rho_calibrated=rho_calibrated,
            ess=ess,
            calibrating=calibrating,
            calibration_active=calibrating,
            calibration_round=calibration_round,
            calibration_observations=list(map(
                float, self.rho0_observations)),
            decision_reason=decision,
            commit_ok=commit_ok,
            shapley_time=elapsed)

    def run(self, log=print):
        """Log calibration and task metrics on every communication round."""
        history, times = [], []
        for round_idx in range(self.cfg.rounds):
            if self.defense_replay is not None:
                self._restore_round_rng(
                    self.defense_replay[round_idx].get(
                        'rng_state_before_round'))
            rng_state = self._capture_round_rng()
            info = self.round(round_idx)
            times.append(info['shapley_time'])
            row = dict(
                round=round_idx + 1,
                **{name: value for name, value in info.items()
                   if name not in ('A', 'shapley_time')})
            # This controlled experiment intentionally evaluates every round
            # so the admission diagnostics and task metrics stay aligned.
            row.update(self.evaluate())
            # Logging only: expose contribution alignment at every round for
            # the long-run observation suite. No model or defense state changes.
            row.update(self.contribution_relationship())
            history.append(row)
            self.defense_trace.append(dict(
                round=round_idx + 1,
                selected_client_ids=row['selected_client_ids'],
                admitted_client_ids=row['admitted_client_ids'],
                rejected_client_ids=row['rejected_client_ids'],
                detector_admitted_client_ids=(
                    row['detector_admitted_client_ids']),
                admission_mask=row['admission_mask'],
                n_selected=row['n_selected'],
                n_admitted=row['n_admitted'],
                n_rejected=row['n_rejected'],
                n_selected_honest=row['n_selected_honest'],
                n_rejected_honest=row['n_rejected_honest'],
                detector_honest_reject=row['detector_honest_reject'],
                client_update_norms=row['client_update_norms'],
                shapley_values=row['phi_round'],
                raw_rejection_count=row['raw_rejection_count'],
                rho_raw=row['rho_raw'], rho0=row['rho0'],
                rho_calibrated=row['rho_calibrated'],
                clip_threshold=row['clip_threshold'],
                clipping_threshold=row['clipping_threshold'],
                clip_thresholds=row['clip_thresholds'],
                defense_mask=row['defense_mask'],
                calibrating=row['calibrating'],
                calibration_active=row['calibration_active'],
                calibration_round=row['calibration_round'],
                calibration_observations=row['calibration_observations'],
                commit_ok=row['commit_ok'],
                rng_state_before_round=rng_state))
            log(row)

        averages = {}
        for source, target in (
                ('honest_reject_ratio', 'avg_honest_rejection_ratio'),
                ('detector_honest_reject_ratio',
                 'avg_detector_honest_rejection_ratio'),
                ('ess', 'avg_ess'), ('rho_raw', 'avg_rho_raw'),
                ('rho_calibrated', 'avg_rho_calibrated')):
            averages[target] = float(np.mean([row[source] for row in history]))
        maes = [float(row['mae']) for row in history]
        stability = dict(
            min_mae=min(maes), final_mae=maes[-1],
            mae_degradation_abs=maes[-1] - min(maes),
            mae_degradation_rel=(
                (maes[-1] - min(maes)) / max(abs(min(maes)), EPS)))
        return dict(
            history=history, final=history[-1],
            defense_trace=self.defense_trace,
            rho0_final=self.rho0, rho0_observations=self.rho0_observations,
            averages=averages, stability=stability,
            shapley_time=float(np.mean(times)) if times else None,
            eps=self.eps, noise_mult=self.cfg.noise_mult)
