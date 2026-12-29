"""Controlled-client contribution experiments on the existing PEMS03 rare-event pipeline.

NEW module; no hashed core file is touched (config/data/models/fl/chain/shapley/rare_event_* /
predictable_rare_utility/run_rare_event_baseline_comparison stay unchanged).

What is reused unchanged
  * world: the formal PEMS03 SI-ChainFL config (run_rare_event_baseline_comparison._config) and
    CalibratedRareEventFL -> identical data, split, synthetic predictable events (event_seed 2025),
    model, optimizer, validation set, quality score fl.FL.quality (Eq. 11-12);
  * contribution: the formal estimator self.shap (PredictableRareShapleyEstimator) and its valuer
    (accuracy / diversity / quality utilities, Eq. 14); the Phi update and stake rule of
    CalibratedRareEventFL.si_round (Phi <- gamma Phi + (1-gamma) phi;  stake = max(Phi, 0));
  * attacks: the existing PA label flip (FL.local_train(flip=True)) for the harmful probe.
Controlled (property-validation) settings, recorded in every metrics.json
  * every client participates in every round (frac = 1) -> identical participation pattern;
  * cfg.freeze_defense_for_utility_ablation = True: the EXISTING contribution-only mode of
    CalibratedRareEventFL.si_round. Shapley / Phi are computed every round with the formal rule, but
    admission, clipping and rho cannot feed back into training (sample-size FedAvg trajectory), so
    contribution differences come from the client data only;
  * clients = fixed background coalition + property-specific probe clients (one property per run).
What is new (necessarily, because the clients are new)
  * client sample construction from the training pool, and their summary z_i / (r_miss, r_out, r_sync)
    computed with the formulas of prepare_rare_event_data (verified against the original partition);
  * per-sample quality corruption for the quality probes (missing block, outlier spike, time shift),
    served through a `get` that is verified to equal GraphData.get on uncorrupted samples.
"""
import copy
import hashlib

import numpy as np
import torch
import torch.nn.functional as F

from rare_event_calibration import CalibratedRareEventFL
from rare_event_data import load_raw_pems03
from shapley import perm_shapley

EPS = 1e-12
PROPERTIES = ('same_size', 'rare_value', 'diversity', 'quality', 'timeliness', 'fairness', 'null_reward')
# rare-value dose-response: RareClient (fixed size) with event ratio r, 30% precursors, rest normal; one run per r.
SWEEP_RATIOS = (.05, .10, .20, .40, .70)
SWEEP_PROPS = tuple(f'rare_sweep_{r:.2f}' for r in SWEEP_RATIOS)
# PRE-REGISTERED (2026-10-20, before any sweep result): for each tier in SWEEP_JUDGED, the mean over seeds of
# Phi_rare must exceed the mean over seeds of Phi_normal. 0.05 and 0.70 are reported but not judged.
SWEEP_JUDGED = (.10, .20, .40)
SWEEP_PRECURSOR = .30
ALL_PROPERTIES = PROPERTIES + SWEEP_PROPS
PROPERTY_TAG = {p: 0x5EED00 + i for i, p in enumerate(PROPERTIES)}
PROPERTY_TAG.update({p: 0x5EED00 + 100 for p in SWEEP_PROPS})   # same background / NormalLarge for every tier
QUALITY_LEVELS = dict(Q0=(0., 0., 0.), Q1=(.10, .05, .025), Q2=(.20, .10, .05), Q3=(.40, .20, .10))  # miss/out/sync


def sha(values):
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def spearman(x, y):
    """Spearman rank correlation with average ranks for ties; NaN if undefined."""
    def rank(v):
        v = np.asarray(v, float)
        order = v.argsort(kind='mergesort')
        r = np.empty(len(v))
        r[order] = np.arange(len(v), dtype=float)
        for value in np.unique(v):
            tie = v == value
            r[tie] = r[tie].mean()
        return r
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float('nan')
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


class SanityError(RuntimeError):
    pass


def check(condition, message):
    if not condition:
        raise SanityError(message)


# ====================================================================== data view
class TrainView:
    """Per-train-sample statistics + virtual (corrupted) samples for the existing GraphData object."""

    def __init__(self, d, cfg):
        self.d, self.cfg = d, cfg
        c, t = d.S['train']
        self.c0, self.t0 = np.asarray(c), np.asarray(t)
        self.n0 = len(self.c0)
        flow = d.flow.detach().cpu().numpy()
        labels = d.surge.detach().cpu().numpy() > .5
        self.flow, self.labels = flow, labels
        self.event = labels[self.t0, self.c0]
        masks = d.event_type_masks['train']
        self.onset, self.continuation = np.asarray(masks['onset'], bool), np.asarray(masks['continuation'], bool)
        T = flow.shape[0]
        ahead = np.zeros_like(labels)                      # an event at the same sensor within the next w steps
        for k in range(1, d.w + 1):
            ahead[:T - k] |= labels[k:]
        self.precursor = ~self.event & ahead[self.t0, self.c0]
        win = np.stack([flow[self.t0 - k, self.c0] for k in range(1, d.w + 1)], 1)
        self.variation = win.std(1) + np.abs(flow[self.t0, self.c0] - win[:, 0])
        self.level = flow[self.t0, self.c0]
        # statistics used by prepare_rare_event_data for z_i and (r_miss, r_out, r_sync)
        _, _, raw = load_raw_pems03(cfg.data_dir)
        train_times = np.unique(self.t0)
        missing_time = raw.sum(axis=1) == 0
        self.missing_window = np.asarray([missing_time[max(0, x - d.w):x + 1].any() for x in range(raw.shape[0])])
        mean, std = raw[train_times].mean(0), raw[train_times].std(0) + EPS
        self.outlier_z = np.abs(raw - mean[None]) / std[None]
        self.norm_std = flow[train_times].std(0)            # per-sensor std of the normalized flow
        # virtual samples (index >= n0): base sample id + corruption
        self.base = np.arange(self.n0)
        self.shift = np.zeros(self.n0, np.int64)
        self.miss_start = np.full(self.n0, -1, np.int64)
        self.spike = np.zeros(self.n0, np.float32)
        self._orig_get = d.get

    # ---------------------------------------------------------------- virtual samples
    def add_virtual(self, base_ids, shift, miss_start, spike):
        start = len(self.base)
        self.base = np.r_[self.base, base_ids]
        self.shift = np.r_[self.shift, shift]
        self.miss_start = np.r_[self.miss_start, miss_start]
        self.spike = np.r_[self.spike, spike].astype(np.float32)
        return np.arange(start, len(self.base))

    def install(self):
        """Serve train samples through `get` (identical to GraphData.get when uncorrupted)."""
        d, view = self.d, self
        dev = d.feats.device
        c_all = np.r_[self.c0, self.c0[self.base[self.n0:]]]
        t_all = np.r_[self.t0, self.t0[self.base[self.n0:]]]
        d.S['train'] = (c_all, t_all)
        d.n['train'] = len(c_all)
        shift = torch.as_tensor(self.shift, device=dev)
        miss = torch.as_tensor(self.miss_start, device=dev)
        spike = torch.as_tensor(self.spike, device=dev)
        half = max(1, d.w // 2)

        def get(split, idx):
            if split != 'train':
                return view._orig_get(split, idx)
            idx = torch.as_tensor(np.asarray(idx), device=dev)
            c = torch.as_tensor(c_all, device=dev)[idx]
            t = torch.as_tensor(t_all, device=dev)[idx]
            tw = (t - shift[idx])[:, None] + torch.arange(-d.w, 0, device=dev)       # GraphData.get + sync shift
            x = d.feats[tw[:, :, None], d.ego[c][:, None, :]]                            # (B, w, k+1, F)
            m = miss[idx]
            if (m >= 0).any():                                 # missing block: flow channel = 0 (raw-zero convention)
                steps = torch.arange(d.w, device=dev)[None]
                block = (m[:, None] >= 0) & (steps >= m[:, None]) & (steps < m[:, None] + half)
                x = x.clone()
                x[..., 0] = x[..., 0].masked_fill(block[:, :, None], 0.)
            return (x, d.adj[c]), {'y': d.flow[t, c] + spike[idx], 's': d.surge[t, c]}
        d.get = get

    def verify_get(self, rng):
        probe = np.sort(rng.choice(self.n0, min(256, self.n0), replace=False))
        (x0, a0), t0 = self._orig_get('train', probe)
        (x1, a1), t1 = self.d.get('train', probe)
        check(set(t0) == set(t1), f'get() target keys differ: {sorted(t0)} vs {sorted(t1)}')
        check(torch.equal(x0, x1) and torch.equal(a0, a1) and all(torch.equal(t0[k], t1[k]) for k in t0),
              'controlled get() differs from GraphData.get on uncorrupted samples')

    # ---------------------------------------------------------------- z_i and r_i (prepare_rare_event_data formulas)
    def client_stats(self, ids):
        ids = np.asarray(ids)
        base = self.base[ids]
        c, t = self.c0[base], self.t0[base]
        values = (self.flow[t, c] + self.spike[ids]).astype(np.float64)
        event = self.event[base]
        # prepare_rare_event_data bins float64 (x-min)/(max-min+1e-12): a value whose ratio is exactly k/8 lies
        # just BELOW the edge there, but float32 storage rounds it onto the edge -> put exact interior edges in
        # the lower bin to reproduce prepare's histogram.
        clipped = np.clip(values, 0, 1)
        on_edge = np.isin(clipped, np.arange(1, 8) / 8)
        clipped[on_edge] = np.nextafter(clipped[on_edge], 0)
        hist = np.histogram(clipped, 8, (0, 1))[0] / len(ids)
        summary = np.r_[values.mean(), values.std(), event.mean(), hist]
        spiked = self.spike[ids] != 0
        quality = np.array([(self.missing_window[t] | (self.miss_start[ids] >= 0)).mean(),
                            ((self.outlier_z[t, c] > 3) | spiked).mean(),
                            (self.shift[ids] != 0).mean()])
        return summary, quality, float(event.mean())

    def verify_stats(self, original_clients):
        for i, ids in enumerate(original_clients):
            if not len(ids):
                continue
            summary, quality, _ = self.client_stats(ids)
            # mean / std / event ratio and (r_miss, r_out, r_sync) must match; histogram bins allow 1e-4
            # (float32 storage of d.flow vs float64 in prepare; exact-edge values are handled in client_stats)
            exact = np.allclose(summary[:3], self.d.summary[i][:3], atol=1e-6)
            bins = np.abs(summary[3:] - self.d.summary[i][3:]).max() <= 1e-4
            check(exact and bins and np.allclose(quality, self.d.quality[i], atol=1e-9),
                  f'z_i / r_i mirror differs from prepare_rare_event_data for original client {i} (n={len(ids)}): '
                  f'summary |diff| = {np.round(np.abs(summary - self.d.summary[i]), 8).tolist()} '
                  f'quality mirror = {quality.tolist()} vs prepare = {np.asarray(self.d.quality[i]).tolist()}')


# ====================================================================== FL with controlled clients
class ControlledFL(CalibratedRareEventFL):
    """Formal CalibratedRareEventFL; clients replaced by `build(view, rng)` -> list of (name, ids, role)."""

    def __init__(self, cfg, build, construction_seed, warmup=0, twins=()):
        """warmup (design v2): background-only training rounds before the probes join; contributions are
        recorded only afterwards. twins (design v2): two client names trained / quality-scored with the SAME
        random stream, so their local updates are identical and any Phi gap comes from the estimator."""
        cfg.freeze_defense_for_utility_ablation = True
        super().__init__(cfg)                                 # formal world (20-client partition, events, model)
        self.view = view = TrainView(self.d, cfg)
        rng = np.random.default_rng(construction_seed)
        original = [np.asarray(c) for c in self.d.clients]
        view.verify_stats(original)
        clients = build(view, rng)
        view.install()
        view.verify_get(rng)
        self.names = [name for name, _, _ in clients]
        self.roles = {name: role for name, _, role in clients}
        self.d.clients = [np.asarray(ids, dtype=np.int64) for _, ids, _ in clients]
        stats = [view.client_stats(ids) for _, ids, _ in clients]
        self.d.summary = np.stack([s[0] for s in stats])
        self.d.quality = np.stack([s[1] for s in stats])
        self.rare_ratio = [s[2] for s in stats]
        n = len(clients)
        cfg.n_clients, cfg.frac = n, 1.0
        self.n_i = np.asarray([len(c) for c in self.d.clients], dtype=np.float32)
        self.mal = set()
        self.base = [self.theta] * n
        self.Phi = torch.zeros(n, device=self.dev)
        self.event_mae_benefit = torch.zeros(n, device=self.dev)
        self.edges = self.rng.integers(0, cfg.n_edges, n)
        self.z = torch.as_tensor(self.d.summary, dtype=torch.float32, device=self.dev)
        self.zero_ids = {i for i, (_, _, role) in enumerate(clients) if role == 'zero'}
        self.harmful_ids = {i for i, (_, _, role) in enumerate(clients) if role == 'harmful'}
        if self.harmful_ids:
            # canonical PA attacker of whatever fl.py / rare-event code is installed: malicious id + attack='pa'
            # (FL.client_update poisons its training labels; FL.quality evaluates its poisoned labels)
            self.mal = set(self.harmful_ids)
            cfg.attack = 'pa'
        self.component_perms = int(getattr(cfg, 'component_perms', 200))
        self.records, self._updates, self._q = [], {}, {}
        self.n_background = sum(role == 'background' for _, _, role in clients)
        check(all(role == 'background' for _, _, role in clients[:self.n_background]),
              'background clients must come first (warm-up selects indices 0..n_bg-1)')
        self.warmup = int(warmup)
        self.twin_ids = tuple(self.names.index(t) for t in twins)
        check(len(self.twin_ids) in (0, 2) and (not self.twin_ids or self.twin_ids[0] < self.twin_ids[1]),
              'twins must be two clients in index order')
        self._twin_state = {}
        self.twin_update_max_abs_diff = []
        shap = self.shap

        class Capture:                                        # records the valuer; forwards everything else
            last = None

            def __call__(self, *a, **k):
                phi, valuer = shap(*a, **k)
                Capture.last = valuer
                return phi, valuer

            def __getattr__(self, name):
                return getattr(shap, name)
        self.shap = Capture()

    def _twin(self, kind, i, fn):
        """Run fn for twin #2 from the numpy RNG state twin #1 started with (no-op for other clients)."""
        if not self.twin_ids or i not in self.twin_ids:
            return fn()
        if i == self.twin_ids[0]:
            self._twin_state[kind] = copy.deepcopy(self.rng.bit_generator.state)
            return fn()
        after = copy.deepcopy(self.rng.bit_generator.state)
        self.rng.bit_generator.state = self._twin_state.pop(kind)
        try:
            return fn()
        finally:
            self.rng.bit_generator.state = after

    def client_update(self, i, start):
        if i in self.zero_ids:                                # zero contribution: submits an exactly-zero update
            U = torch.zeros_like(start)
        else:                                                 # harmful ids are in self.mal with cfg.attack == 'pa'
            U = self._twin('update', i, lambda: super(ControlledFL, self).client_update(i, start))
        self._updates[i] = U.detach()
        if self.twin_ids and i == self.twin_ids[1] and self.twin_ids[0] in self._updates:
            self.twin_update_max_abs_diff.append(float((U - self._updates[self.twin_ids[0]]).abs().max()))
        return U

    def quality(self, i):
        q = self._twin('quality', i, lambda: super(ControlledFL, self).quality(i))
        self._q[i] = float(q)
        return q

    @torch.no_grad()
    def component_shapley(self, valuer, n, seed):
        """Shapley of each lambda-weighted utility term with identical permutations (so they sum)."""
        lam = self.cfg.lam
        eye = torch.eye(n, device=self.dev)

        def chunked(fn):
            return lambda C: torch.cat([fn(b) for b in C.split(128)])
        terms = dict(accuracy=chunked(lambda C: lam[0] * valuer.acc(C)),
                     diversity=chunked(lambda C: lam[1] * valuer.div_qua(C)[0]),
                     quality=chunked(lambda C: lam[2] * valuer.div_qua(C)[1]))
        return {k: perm_shapley(fn, eye, self.component_perms, np.random.default_rng(seed)).cpu().numpy()
                for k, fn in terms.items()}

    def run_controlled(self, log=print, warmup_log=print):
        n = self.cfg.n_clients
        if self.warmup:                                       # design v2: background-only rounds (same formal rules)
            self.cfg.n_clients = self.n_background            # frac = 1 -> selects background indices 0..n_bg-1
            try:
                for w in range(self.warmup):
                    self._updates, self._q = {}, {}
                    info = self.round(w)
                    check(list(info['selected_client_ids']) == list(range(self.n_background)),
                          'warm-up must train the background clients only')
                    warmup_log(w + 1)
            finally:
                self.cfg.n_clients = n
            self.base = [self.theta] * n                      # probes join with the current global model
            self.Phi.zero_()                                  # contributions are measured from the joining round
            self.event_mae_benefit.zero_()
        for r in range(self.cfg.rounds):
            self._updates, self._q = {}, {}
            info = self.round(self.warmup + r)                # training: gradients required (no no_grad here)
            valuer = self.shap.last
            check(valuer is not None, 'contribution valuer was not produced (method must be sichainfl)')
            sel = np.asarray(info['selected_client_ids'])
            check(list(sel) == list(range(n)), 'controlled run requires every client every round')
            with torch.no_grad():
                rec = self._record(r, info, valuer, n)
            for i in range(n):
                if i in self.zero_ids:
                    check(rec['update_norm'][i] == 0., f'ZeroClient update norm {rec["update_norm"][i]} != 0')
                else:                                         # e.g. an AMP-skipped step would silently give 0
                    check(rec['update_norm'][i] > 0., f'round {r + 1}: {self.names[i]} produced an exactly-zero '
                                                         'update (skipped optimizer step?)')
            self.records.append(rec)
            log(rec)
        return self.records

    def _record(self, r, info, valuer, n):
        comps = self.component_shapley(valuer, n, seed=int(self.cfg.seed) * 1000 + r)
        eye = torch.eye(n, device=self.dev)
        U = torch.stack([self._updates[i] for i in range(n)]).float()
        Un = F.normalize(U, dim=1)
        return dict(round=r + 1, training_round=self.warmup + r + 1,
                    phi=list(map(float, info['phi_round'])), Phi=self.Phi.detach().cpu().tolist(),
                       accuracy=comps['accuracy'].tolist(), diversity=comps['diversity'].tolist(),
                       quality_component=comps['quality'].tolist(),
                       quality_score=[self._q[i] for i in range(n)],
                       kernel=valuer.similarity.detach().cpu().tolist(),
                       update_kernel=((1 + Un @ Un.T) / 2).cpu().tolist(),
                       update_norm=U.norm(dim=1).cpu().tolist(),
                       overall_gain=valuer.overall_utility(eye).cpu().tolist(),
                       event_mae_gain=valuer.event_mae_utility(eye).cpu().tolist(),
                       auprc_gain=valuer.auprc_utility(eye).cpu().tolist(),
                       mcc_gain=valuer.mcc_utility(eye).cpu().tolist(),
                       aggregation_weights=list(map(float, info['aggregation_weights'])))


# ====================================================================== probe constructions
def _take(rng, pool, k, label):
    pool = np.asarray(pool)
    check(len(pool) >= k, f'{label}: only {len(pool)} candidate samples for {k}')
    return np.sort(rng.choice(pool, k, replace=False))


def background(view, rng, n_bg, bg_size):
    """n_bg uniform random disjoint subsets of the training pool (natural event rate)."""
    order = rng.permutation(view.n0)
    clients = [(f'B{j:02d}', np.sort(order[j * bg_size:(j + 1) * bg_size]), 'background') for j in range(n_bg)]
    used = np.zeros(view.n0, bool)
    used[order[:n_bg * bg_size]] = True
    return clients, used


def _level_bins(view, ids):
    return np.minimum((np.clip(view.level[ids], 0, 1) * 8).astype(int), 7)


def _quota(weights, k):
    """Largest-remainder split of k samples over bins proportional to weights."""
    raw = np.asarray(weights, float) / max(np.sum(weights), EPS) * k
    q = np.floor(raw).astype(int)
    q[np.argsort(-(raw - q))[:k - q.sum()]] += 1
    return q


def builder(prop, sizes, n_bg, bg_size, info, design='v1'):
    """Returns build(view, rng) for one property; `info` receives construction details."""
    def build(view, rng):
        bg, used = background(view, rng, n_bg, bg_size)
        free = ~used
        normal = free & ~view.event & ~view.precursor
        probes = []
        p = sizes
        if prop == 'same_size' and design == 'v2':
            # both probes follow the background flow-level distribution (so redundancy / diversity is matched);
            # within each level bin C_high takes high-variation samples, C_low low-variation normal samples at
            # sensors heavily covered by the background -> they differ in information content only
            bg_ids = np.concatenate([ids for _, ids, _ in bg])
            counts = np.bincount(view.c0[bg_ids], minlength=view.c0.max() + 1)
            covered = counts[view.c0] >= np.median(counts[counts > 0])
            quota = _quota(np.bincount(_level_bins(view, bg_ids), minlength=8), p['probe'])
            bins_all = _level_bins(view, np.arange(view.n0))
            high, low = [], []
            for b in range(8):
                if not quota[b]:
                    continue
                cand_h = np.where(free & (bins_all == b))[0]
                cand_l = np.where(normal & covered & (bins_all == b))[0]
                check(len(cand_h) and len(cand_l), f'same_size v2: level bin {b} has no candidates')
                hi_cut = np.quantile(view.variation[cand_h], .8)
                lo_cut = np.quantile(view.variation[cand_l], .3)
                high.append(_take(rng, cand_h[view.variation[cand_h] >= hi_cut], quota[b], f'C_high bin {b}'))
                low.append(_take(rng, cand_l[view.variation[cand_l] <= lo_cut], quota[b], f'C_low bin {b}'))
            high, low = np.sort(np.concatenate(high)), np.sort(np.concatenate(low))
            probes = [('C_high', high, 'probe'), ('C_low', low, 'probe')]
            check(len(high) == len(low) == p['probe'], 'same_size: |C_high| != |C_low|')
            info.update(design='v2', level_quota=quota.tolist(),
                        rule_high='per background flow-level bin: top-20% temporal variation samples',
                        rule_low='per background flow-level bin: bottom-30% variation normal samples at sensors '
                                 'heavily covered by background')
        elif prop == 'same_size':
            hi_cut = np.quantile(view.variation, .9)
            lo_cut = np.quantile(view.variation[~view.event], .3)
            bg_ids = np.concatenate([ids for _, ids, _ in bg])
            counts = np.bincount(view.c0[bg_ids], minlength=view.c0.max() + 1)
            covered = counts[view.c0] >= np.median(counts[counts > 0])
            high = _take(rng, np.where(free & (view.variation >= hi_cut))[0], p['probe'], 'C_high')
            low = _take(rng, np.where(normal & (view.variation <= lo_cut) & covered)[0], p['probe'], 'C_low')
            probes = [('C_high', high, 'probe'), ('C_low', low, 'probe')]
            check(len(high) == len(low), 'same_size: |C_high| != |C_low|')
            info.update(rule_high='top-10% temporal variation (window std + last-step jump) of the training pool',
                        rule_low='bottom-30% variation normal samples at sensors heavily covered by background')
        elif prop == 'rare_value':
            n_ev = int(round(.7 * p['rare']))
            ev = _take(rng, np.where(free & view.event)[0], n_ev, 'RareClient events')
            pre = _take(rng, np.where(free & view.precursor)[0], p['rare'] - n_ev, 'RareClient precursors')
            rare = np.sort(np.r_[ev, pre])
            big = _take(rng, np.where(normal)[0], p['normal'], 'NormalLargeClient')
            probes = [('RareClient', rare, 'probe'), ('NormalLargeClient', big, 'probe')]
            check(len(rare) < len(big), 'rare_value: size_rare >= size_normal')
            info.update(rule_rare='70% event targets (onset + continuation) + 30% precursor normals',
                        rule_normal='normal targets only (no event, no precursor), uniform like background')
        elif prop in SWEEP_PROPS:
            ratio = float(prop.rsplit('_', 1)[1])
            # NormalLarge is drawn BEFORE the rare client, so it is identical for every tier of a seed
            big = _take(rng, np.where(normal)[0], p['normal'], 'NormalLargeClient')
            n_ev = int(round(ratio * p['rare']))
            n_pre = int(round(SWEEP_PRECURSOR * p['rare']))
            n_norm = p['rare'] - n_ev - n_pre
            check(n_norm >= 0, f'{prop}: event + precursor > rare size')
            tier_rng = np.random.default_rng(rng.integers(2 ** 63))
            ev = _take(tier_rng, np.where(free & view.event)[0], n_ev, 'RareClient events')
            pre = _take(tier_rng, np.where(free & view.precursor)[0], n_pre, 'RareClient precursors')
            fill = _take(tier_rng, np.setdiff1d(np.where(normal)[0], big), n_norm, 'RareClient normal fill')
            rare = np.sort(np.r_[ev, pre, fill])
            probes = [('RareClient', rare, 'probe'), ('NormalLargeClient', big, 'probe')]
            check(len(rare) == p['rare'] and len(rare) < len(big), f'{prop}: rare client size')
            info.update(event_ratio=ratio, n_event=n_ev, n_precursor=n_pre, n_normal_fill=n_norm,
                        rule='RareClient: event targets + 30% precursor normals + normal fill; NormalLarge: '
                             'normal-only, identical across tiers of a seed', normal_sha256=sha(big),
                        preregistered=dict(judged_tiers=SWEEP_JUDGED, rule='per judged tier: mean_seeds(Phi_rare) > '
                                                                           'mean_seeds(Phi_normal)'))
        elif prop == 'diversity':
            low_cut = np.quantile(view.level, .1)
            tail = np.where(normal & (view.level <= low_cut))[0]
            uni = np.where(normal & (view.level > low_cut))[0]
            k = p['probe']
            high = _take(rng, uni, k, 'D_high')
            rest_u, rest_t = np.setdiff1d(uni, high), tail
            mid = np.sort(np.r_[_take(rng, rest_u, k // 2, 'D_mid uniform'), _take(rng, rest_t, k - k // 2, 'D_mid tail')])
            low = _take(rng, np.setdiff1d(tail, mid), k, 'D_low')
            probes = [('D_high_similarity', high, 'probe'), ('D_mid_similarity', mid, 'probe'),
                      ('D_low_similarity', low, 'probe')]
            check(len({len(x) for _, x, _ in probes}) == 1, 'diversity: probe sizes differ')
            info.update(rule='normal-only samples; high = uniform (like background), low = lowest-10% flow level, '
                             'mid = 50/50 mixture; redundancy measured afterwards with the project kernel')
        elif prop == 'quality':
            base = _take(rng, np.where(free & (view.t0 >= view.d.w + 2))[0], p['probe'], 'quality base')  # room for a 2-step shift
            u = rng.random((len(base), 3))                     # one draw per sample -> nested corruption sets
            shift_size = rng.integers(1, 3, len(base))
            miss_start = rng.integers(0, max(1, view.d.w - max(1, view.d.w // 2) + 1), len(base))
            spike = (6. * view.norm_std[view.c0[base]]).astype(np.float32)
            for name, (m, o, s) in QUALITY_LEVELS.items():
                ids = view.add_virtual(base, np.where(u[:, 2] < s, shift_size, 0),
                                       np.where(u[:, 0] < m, miss_start, -1), np.where(u[:, 1] < o, spike, 0.))
                probes.append((name, ids, 'probe'))
            check(len({sha(view.base[ids]) for _, ids, _ in probes}) == 1, 'quality: Q0-Q3 base sample IDs differ')
            info.update(base_sample_sha256=sha(base), levels=QUALITY_LEVELS,
                        corruption='missing: flow channel of a contiguous w/2 input block set to 0 (raw-zero convention); '
                                   'outlier: target + 6 x per-sensor normalized std; sync: input window shifted '
                                   'back 1-2 steps; one uniform draw per sample and type -> nested levels')
        elif prop == 'timeliness':
            probes = [('P_source', _take(rng, np.where(free)[0], p['probe'], 'timeliness source'), 'probe')]
            info.update(rule='one uniform probe; its first rounds of measured phi are replayed at different times')
        elif prop == 'fairness':
            ids = _take(rng, np.where(free)[0], p['probe'], 'fairness')
            probes = [('F1', ids, 'probe'), ('F2', ids.copy(), 'probe')]
            info.update(rule='F1 and F2 hold the identical sample IDs (data twins)')
        elif prop == 'null_reward':
            order = rng.permutation(np.where(free)[0])
            k = p['probe']
            check(len(order) >= 3 * k, 'null_reward: not enough samples')
            probes = [('PositiveClient', np.sort(order[:k]), 'probe'),
                      ('ZeroClient', np.sort(order[k:2 * k]), 'zero'),
                      ('HarmfulClient', np.sort(order[2 * k:3 * k]), 'harmful')]
            info.update(rule='disjoint uniform samples; ZeroClient submits an exactly-zero update; HarmfulClient is '
                             'the canonical PA attacker (malicious id, cfg.attack = pa) on its own data')
        info['background'] = dict(n=n_bg, size=bg_size, sha256=sha(np.concatenate([ids for _, ids, _ in bg])))
        info['probes'] = {name: dict(size=int(len(ids)), sha256=sha(view.base[np.asarray(ids)]))
                          for name, ids, _ in probes}
        return bg + probes
    return build


# ====================================================================== timeliness replay
def replay_phi(sequence, rounds, gamma, participate_every_round=True):
    """Exact CalibratedRareEventFL.si_round rule Phi <- gamma Phi + (1-gamma) phi, applied in rounds where the
    client participates. sequence: {round (1-based): phi}. Not-listed rounds contribute phi = 0 (if the client
    participates every round) or leave Phi unchanged (if it does not participate)."""
    phi = 0.
    for r in range(1, rounds + 1):
        if r in sequence or participate_every_round:
            phi = gamma * phi + (1. - gamma) * sequence.get(r, 0.)
    return phi
