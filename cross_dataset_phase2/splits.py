"""Phase 2 validation-data partition (pure numpy; CPU-testable).

Audit of the ORIGINAL usage (Phase 1 code audit item 11, source-checked):
  d.S['val'] = cfg.val_size (1000) random (station, time) samples of the validation period. The trusted root (100) is a
  random subset of these rows; the Shapley valuer, the client-level TaskGate (ALL val rows) and the committee shard
  (512 val rows) use them too. Phase 1 reported "validation MAE" on val minus root, which therefore overlaps the rows the
  aggregation decisions were made on.
Phase 2 roles:
  D_contrib  the original 1000 val rows (unchanged: Shapley, client TaskGate, committee; contains the root as before)
  root       the original 100-row trusted root (unchanged)
  D_guard    NEW, aggregate safety check / candidate selection
  D_dev      NEW, external development evaluation (selection of Phase 2 variants / parameters)
  D_test     the original test split, untouched (not stored during Phase 2A)
Construction of D_guard / D_dev (keeps the original trusted budget, so P0 == V4 exactly):
  pool   = every (station, time) with time in the validation target times observed in d.S['val'], minus the 1000
           original val rows (so no overlap with D_contrib / root); validation times only (never train / test).
  times  sorted; first half -> guard block, second half -> dev block. Purge: dev times t with t - w <= last guard time
         are dropped (a dev input window never contains a guard target); guard times t with t + horizon - 1 >= first
         dev time are dropped. The guard block precedes the dev block, so no future dev information enters the guard.
  sample GUARD_SIZE / DEV_SIZE rows uniformly without replacement (numpy default_rng(seed + offsets)); if a pool is
         smaller, all its rows are used (recorded).
Caveat (recorded in every run): D_guard / D_dev share the calendar period of D_contrib, because the original 1000 rows
span the whole validation period; they are disjoint from it at the sample level and from each other in time.
"""
import hashlib

import numpy as np

GUARD_SIZE = 5000          # whole pool when smaller (HSR); events in the unused val rows are sparse
DEV_SIZE = 5000
MIN_GUARD_EVENTS = 20            # fewer event samples on D_guard -> the rare-event constraint is "not evaluable"
GUARD_SEED_OFFSET = 7_310_001
DEV_SEED_OFFSET = 7_320_001


def index_hash(c, t):
    a = np.stack([np.asarray(c, dtype=np.int64), np.asarray(t, dtype=np.int64)], 1)
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def build(val_c, val_t, n_nodes, w, horizon, seed, guard_size=GUARD_SIZE, dev_size=DEV_SIZE):
    val_c = np.asarray(val_c, dtype=np.int64)
    val_t = np.asarray(val_t, dtype=np.int64)
    times = np.unique(val_t)
    if len(times) < 4:
        raise RuntimeError(f'only {len(times)} validation times; cannot build D_guard / D_dev')
    half = len(times) // 2
    g_times, d_times = times[:half], times[half:]
    d_times = d_times[d_times - int(w) > g_times.max()]                 # purge: dev windows exclude guard targets
    if len(d_times):
        g_times = g_times[g_times + int(horizon) - 1 < d_times.min()]    # purge: guard label horizon before dev
    if not len(g_times) or not len(d_times):
        raise RuntimeError('validation period too short for a purged guard / dev split')
    used = set(zip(val_c.tolist(), val_t.tolist()))

    def pool(ts):
        c, t = np.meshgrid(np.arange(int(n_nodes), dtype=np.int64), ts)
        c, t = c.ravel(), t.ravel()
        keep = np.fromiter(((a, b) not in used for a, b in zip(c.tolist(), t.tolist())), dtype=bool, count=len(c))
        return c[keep], t[keep]

    out = {}
    for name, ts, size, off in (('guard', g_times, guard_size, GUARD_SEED_OFFSET),
                                ('dev', d_times, dev_size, DEV_SEED_OFFSET)):
        c, t = pool(ts)
        rng = np.random.default_rng(int(seed) + off)
        k = min(int(size), len(c))
        pick = np.sort(rng.choice(len(c), k, replace=False))
        out[name] = dict(c=c[pick], t=t[pick], pool_size=int(len(c)), requested=int(size), taken=int(k),
                         times=[int(ts.min()), int(ts.max())], n_times=int(len(ts)))
    out['purge'] = dict(w=int(w), horizon=int(horizon), guard_times=[int(g_times.min()), int(g_times.max())],
                        dev_times=[int(d_times.min()), int(d_times.max())],
                        dropped_dev_times=int(len(times) - half - len(d_times)),
                        dropped_guard_times=int(half - len(g_times)))
    return out


def describe(name, c, t, event, continuation=None):
    c, t = np.asarray(c), np.asarray(t)
    d = dict(role=name, n=int(len(c)), n_event=int(np.sum(event)), event_ratio=float(np.mean(event)) if len(c) else
             float('nan'), n_stations=int(len(np.unique(c))), n_times=int(len(np.unique(t))),
             time_min=int(t.min()) if len(t) else None, time_max=int(t.max()) if len(t) else None,
             index_sha256_16=index_hash(c, t))
    if continuation is not None:
        d['n_continuation_event'] = int(np.sum(continuation))
    return d


def overlaps(parts):
    """pairwise sample overlap counts of {name: (c, t)} (must all be 0 except the original root c contrib)."""
    keys = {k: set(zip(np.asarray(c).tolist(), np.asarray(t).tolist())) for k, (c, t) in parts.items()}
    names = sorted(keys)
    return {f'{a}&{b}': len(keys[a] & keys[b]) for i, a in enumerate(names) for b in names[i + 1:]}
