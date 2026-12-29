"""Method worlds. Original classes are subclassed only to add timing hooks; every override calls super().

fedavg / fedprox : rare_event_experiment.RareEventFL (cfg.method decides FL.client_update's prox term)
sichainfl        : rare_event_calibration.CalibratedRareEventFL
mcshapley        : CalibratedRareEventFL whose contribution estimator is McShapleyEstimator (below)

Inside si_round: FL.quality + the estimator call -> contribution; votes + Committee.admit + Committee.commit ->
consensus; the remainder of si_round (Phi update, psi, rho, weights, calibrated clipping, weighted sum, logging) ->
aggregation (si_round total minus the inner phases, computed with no overlap).
"""
import time

import numpy as np
import torch


def cuda_sync_fn(device):
    dev = torch.device(device)
    if dev.type == 'cuda':
        return lambda: torch.cuda.synchronize(dev)
    return lambda: None


class _Timed:
    """composition proxy timing calls of a component (estimator / committee) in one phase."""

    def __init__(self, inner, timer, phase, methods=None, count=None):
        object.__setattr__(self, '_i', inner)
        object.__setattr__(self, '_t', timer)
        object.__setattr__(self, '_p', phase)
        object.__setattr__(self, '_m', methods)
        object.__setattr__(self, '_c', count)

    def __call__(self, *a, **k):
        with self._t.phase(self._p):
            if self._c:
                self._t.add_count(self._c)
            return self._i(*a, **k)

    def __getattr__(self, name):
        attr = getattr(self._i, name)
        if self._m and name in self._m and callable(attr):
            def timed(*a, **k):
                with self._t.phase(self._p):
                    self._t.add_count(f'{name}_calls')
                    return attr(*a, **k)
            return timed
        return attr

    def __setattr__(self, name, value):
        setattr(self._i, name, value)


class McShapleyEstimator:
    """MC-Shapley contribution-estimator control (this experiment's code).

    utility        : the SAME PredictableRareValuer as SI-ChainFL, built from the same inputs as
                     PredictableRareShapleyEstimator.__call__ (predictable_rare_utility.py L160-177): lambda-weighted
                     accuracy (overall MAE + rare utility) + diversity + quality on the same validation set.
    estimator      : plain permutation Monte-Carlo Shapley over INDIVIDUAL clients, `budget` permutations
                     (default = cfg.n_perm, the SI-ChainFL budget); every permutation evaluates all m + 1 prefixes.
                     SI-ChainFL instead groups (top-k individual, cosine-merged rest), runs perm_shapley on G groups and
                     allocates group values by positive singleton gain.
    cache          : 'off' (default, same evaluation style as SI-ChainFL's perm_shapley: every prefix is evaluated)
                     or 'on' (identical prefix coalitions within one call are evaluated once; requests, cache hits
                     and executed evaluations are counted). The Shapley values are identical either way.
    downstream     : unchanged si_round (Phi, admission, committee, aggregation).
    """

    def __init__(self, cfg, data, rng, budget, cache='off'):
        self.cfg, self.data, self.rng, self.budget, self.cache = cfg, data, rng, int(budget), cache
        self.n_players, self.last_event_mae_gain, self.last_counts = 0, None, {}

    def __call__(self, theta, updates, predict, summaries, quality):
        from predictable_rare_utility import PredictableRareValuer
        device = updates.device
        rows = np.arange(self.data.n['val'])
        event0_all, reg0 = predict(theta, rows)
        event0 = event0_all[:, 0]
        ev, rg = [], []
        for update in updates:
            e, r = predict(theta + update, rows)
            ev.append(e[:, 0])
            rg.append(r)
        _, target = self.data.get('val', rows)
        continuation = torch.as_tensor(self.data.event_type_masks['val']['continuation'], device=device)
        valuer = PredictableRareValuer(self.cfg, event0, torch.stack(ev) - event0, reg0, torch.stack(rg) - reg0,
                                       target['y'], target['s'].bool(), continuation, summaries, quality)
        n = len(updates)
        self.last_event_mae_gain = valuer.event_mae_utility(torch.eye(n, device=device)).detach()
        phi, counts = mc_shapley(valuer, n, self.budget, self.rng, self.cache, device)
        self.n_players = n
        self.last_counts = dict(utility_requests=counts['requests'] + n, utility_cache_hits=counts['hits'],
                                utility_executed=counts['executed'] + n, permutations=self.budget, cache=self.cache)
        return phi, valuer


def mc_shapley(value, n, budget, rng, cache='off', device='cpu'):
    """shapley.perm_shapley (L73-90, identity membership) with optional within-call coalition de-duplication.
    Draws permutations from `rng` exactly as perm_shapley does ([rng.permutation(n) for _ in range(budget)])."""
    import torch.nn.functional as F
    perms = torch.as_tensor(np.stack([rng.permutation(n) for _ in range(budget)]), device=device)
    pref = torch.cat([torch.zeros(budget, 1, n, device=device), F.one_hot(perms, n).float().cumsum(1)], 1)
    flat = pref.reshape(-1, n)
    requests = flat.shape[0]
    if cache == 'on':
        uniq, inv = torch.unique(flat, dim=0, return_inverse=True)
        vals = value(uniq)[inv]
        executed = uniq.shape[0]
    else:
        vals = value(flat)
        executed = requests
    v = vals.view(budget, n + 1)
    phi = torch.zeros(n, device=device).scatter_add_(0, perms.flatten(), (v[:, 1:] - v[:, :-1]).flatten()) / budget
    return phi, dict(requests=requests, hits=requests - executed, executed=executed)


def make_classes():
    from rare_event_calibration import CalibratedRareEventFL
    from rare_event_experiment import RareEventFL

    class TimedBaseline(RareEventFL):
        def __init__(self, cfg, timer):
            super().__init__(cfg)
            self.timer = timer

    class TimedSI(CalibratedRareEventFL):
        def __init__(self, cfg, timer):
            super().__init__(cfg)
            self.timer = timer
            self.shap = _Timed(self.shap, timer, 'contribution', count='estimator_calls')
            self.chain = _Timed(self.chain, timer, 'consensus', methods=('admit', 'commit'))

        def quality(self, i):
            with self.timer.phase('contribution'):
                self.timer.add_count('quality_calls')
                return super().quality(i)

        def votes(self, valuer, updates):
            with self.timer.phase('consensus'):
                self.timer.add_count('votes_calls')
                return super().votes(valuer, updates)

        def si_round(self, round_idx, selected, updates):
            before = self.timer.t['contribution'] + self.timer.t['consensus']
            self.timer.sync()
            t0 = time.perf_counter()
            out = super().si_round(round_idx, selected, updates)
            self.timer.sync()
            total = time.perf_counter() - t0
            inner = self.timer.t['contribution'] + self.timer.t['consensus'] - before
            self.timer.t['aggregation'] += total - inner           # never clipped: closure is checked per round
            return out

    class TimedMC(TimedSI):
        def __init__(self, cfg, timer):
            super().__init__(cfg, timer)
            est = McShapleyEstimator(cfg, self.d, self.rng, cfg.mc_permutations, cfg.mc_cache)
            self.shap = _Timed(est, timer, 'contribution', count='estimator_calls')

    return dict(fedavg=TimedBaseline, fedprox=TimedBaseline, sichainfl=TimedSI, mcshapley=TimedMC)


def utility_counts(method, world, m):
    """utility evaluations of the contribution estimator in the last call (coalition evaluations).
    SI-ChainFL (code path of PredictableRareShapleyEstimator): perm_shapley n_perm x (G + 1) prefixes + 2 x m singleton
    evaluations, no cache. MC: counted by the estimator itself."""
    if method == 'sichainfl':
        G = int(getattr(world.shap, 'n_players', 0) or 0)
        n = int(world.cfg.n_perm) * (G + 1) + 2 * m
        return dict(utility_requests=n, utility_cache_hits=0, utility_executed=n, permutations=int(world.cfg.n_perm),
                    cache='none (original estimator)', groups=G, top_k_actual=min(int(world.cfg.topk), m),
                    merged_clients_actual=m - G, count_source='code path of predictable_rare_utility L179-218')
    if method == 'mcshapley':
        return dict(world.shap.last_counts, groups=m, top_k_actual='not_applicable', merged_clients_actual=0,
                    count_source='counted by McShapleyEstimator')
    return dict(utility_requests='not_applicable', utility_cache_hits='not_applicable', utility_executed='not_applicable',
                permutations='not_applicable', cache='not_applicable')
