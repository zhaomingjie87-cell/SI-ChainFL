"""Which rows the aggregate guard is evaluated on (pure numpy; CPU-testable).

  extra    the Phase 2A D_guard: 5000 NEW server-held validation-period rows (or the whole pool), disjoint from the
           original 1000 validation rows. This is the frozen P3 and an ADDITIONAL data budget vs the original algorithm.
  contrib  the original 1000 validation rows (D_contrib) that the original algorithm already uses for Shapley, the
           client-level TaskGate and the committee shard. No data beyond the original budget.
  root     the original trusted root (positions into the validation rows, de-duplicated). No data beyond the original
           budget; the smallest trusted set (FLTrust-style).
D_dev is built exactly as in Phase 2A for every source and is never used by a guard. It is sample-disjoint from all
three sources (it excludes the original validation rows by construction).
"""
import numpy as np

SOURCES = ('extra', 'contrib', 'root')


def guard_rows(source, val_c, val_t, root, extra):
    """(c, t, info) of the guard rows for `source`; extra = the Phase 2A (c, t) of D_guard."""
    if source == 'extra':
        c, t = extra
    elif source == 'contrib':
        c, t = val_c, val_t
    elif source == 'root':
        idx = np.unique(np.asarray(root, dtype=np.int64))
        c, t = np.asarray(val_c)[idx], np.asarray(val_t)[idx]
    else:
        raise ValueError(f'unknown guard source {source!r}; known {SOURCES}')
    c, t = np.asarray(c, dtype=np.int64), np.asarray(t, dtype=np.int64)
    if len(c) == 0 or len(c) != len(t):
        raise RuntimeError(f'guard source {source}: empty or malformed rows')
    return c, t, dict(guard_source=source, n_rows=int(len(c)), n_unique=int(len(set(zip(c.tolist(), t.tolist())))))
