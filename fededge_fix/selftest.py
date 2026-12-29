"""CPU selftest (no data, no training): python scripts/run_fededge_fix.py selftest

test_free_rider_arithmetic is also the CPU-only minimal reproduction of the mechanism: FL.fededge (unchanged, called
through FedEdgeFixFL in mode 'original') on a fake world whose honest clients return a zero update, so the global
update is exactly c * g; c must be edge_iters * p for the unchanged FedEdge and p for both fixes.
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _fake(mode, mal, honest=lambda th: torch.zeros_like(th)):
    from fededge_fix.method import FedEdgeFixFL
    s = object.__new__(FedEdgeFixFL)
    s.cfg = SimpleNamespace(edge_iters=2, attack='fr', method='fededge', n_edges=3)
    s.dev = torch.device('cpu')
    s.theta = torch.zeros(4, dtype=torch.float64)
    s.n_i = np.array([1., 2., 1., 3., 1., 2., 1., 1., 2., 1.], dtype=np.float32)
    s.edges = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    s.mal = set(mal)
    s.last_global = torch.tensor([1., -2., .5, 3.], dtype=torch.float64)
    s.ff_mode = mode
    s._ff = dict(local_calls=0, local_steps=0, local_seconds=0., clients=set())
    s.client_update = lambda i, th: s.last_global.clone() if i in s.mal else honest(th)   # = FL.client_update for FR
    return s


def test_free_rider_arithmetic():
    from fededge_fix.method import fr_coefficient
    sel = np.arange(10)
    mal = [0, 1, 2, 3, 4, 5, 6, 7, 8]                           # FR 90% of the clients
    w = _fake('original', mal).n_i.astype(np.float64)
    p = float(sum(w[i] for i in mal) / w.sum())
    for mode, factor in (('original', 2.), ('first', 1.), ('split', 1.)):
        s = _fake(mode, mal)
        g = s.last_global.clone()
        delta = s.fededge(sel)
        c = float(delta @ g) / float(g @ g)
        exp = fr_coefficient(s.n_i, sel, s.mal, s.edges, 2, mode)
        assert abs(c - exp) < 1e-9 and abs(exp - factor * p) < 1e-9, (mode, c, exp, p)
        assert torch.allclose(delta, c * g)
        norms = []                                            # ten rounds: growth (2p)^t vs p^t
        for _ in range(10):
            s.last_global = s.fededge(sel)
            norms.append(float(s.last_global.norm()))
        assert abs(norms[-1] / norms[-2] - factor * p) < 1e-6
    print(f'  FR weight share p = {p:.3f}: unchanged FedEdge multiplies g by {2 * p:.3f} per round, '
          f'fixes by {p:.3f}')
    # with honest clients the two fixes differ only through the start point of the second edge aggregation
    hon = lambda th: -.1 * th + torch.tensor([.01, .01, .01, .01], dtype=torch.float64)
    d1, d2 = _fake('first', mal, hon).fededge(sel), _fake('split', mal, hon).fededge(sel)
    assert not torch.allclose(d1, d2) and torch.isfinite(d1).all() and torch.isfinite(d2).all()
    s = _fake('first', [], hon)                                # no free-rider -> identical to the unchanged FedEdge
    s.cfg.attack = 'none'
    assert torch.equal(s.fededge(sel), _fake('original', [], hon).fededge(sel))


def test_runner_design_and_refusal():
    import run_fededge_fix as M
    assert len(M.design('repro')) == 4 and len(M.design('smoke')) == 4 and len(M.design('formal')) == 90
    assert {(j[1], j[2]) for j in M.design('formal')} == {('fededge', 'first'), ('fededge', 'split'),
                                                          ('fedavg', 'original')}
    a = argparse.Namespace(resume=False, data_dir='data', amp=True, device='cuda:0', retry_failed=False)
    try:
        M.run(a, 'formal', Path(tempfile.gettempdir()) / 'elsewhere', 10)
    except SystemExit as e:
        assert 'outside' in str(e)
    else:
        raise AssertionError('run outside OUT not refused')
    for f in M.CODE:
        if f.startswith('fededge_fix') or f.startswith('scripts/run_fededge'):
            assert (ROOT / f).is_file(), f


def _rec(run, ds, m, mode, sc, s, mae, world):
    from run_fededge_fix import OUT_NAME
    d = run / OUT_NAME[ds] / f'{m}_{mode}' / sc / f'seed_{s}'
    d.mkdir(parents=True, exist_ok=True)
    pr = [dict(round=t + 1, n_selected=10, n_fr_selected=9, fr_weight_share=.9, fr_coef_expected=.9 if mode != 'original'
               or m == 'fedavg' else 1.8, update_norm=1. + t, prev_update_norm=float(t), norm_ratio=None if t == 0 else
               (1. + t) / t, proj_coef=None if t == 0 else .9, local_calls=2 if m == 'fededge' else 1,
               local_steps=20 if m == 'fededge' else 10, local_seconds=.2 if m == 'fededge' else .1, round_seconds=.5,
               finite=True) for t in range(10)]
    (d / 'record.json').write_text(json.dumps(dict(
        status='ok', phase='fededge_fix', dataset=ds, method=m, mode=mode, scenario=sc, seed=s, rounds=10,
        n_rounds_logged=10, n_clients=20, frac=.5, dp='none', test=dict(mae=mae, rmse=mae * 1.3), per_round=pr,
        world=world, fingerprint='f')))


def test_check_and_summarize():
    import run_fededge_fix as M
    from fededge_fix import summarize as S
    tmp = Path(tempfile.mkdtemp())
    old, old_ref = dict(S.MATRIX), dict(M.REFERENCE)
    try:
        W = dict(partition='p', malicious=[1], initial_model='i', event_labels='e')
        formal = tmp / 'formal'
        M.REFERENCE.update(hsr=tmp / 'ref_hsr', pems03=tmp / 'ref_pems03')
        for ds in M.DATASETS:
            rows = ['scenario,method,seed,mae,rmse']
            for sc in M.FR:
                for s in (0, 1):
                    for m, mode in (('fededge', 'first'), ('fededge', 'split'), ('fedavg', 'original')):
                        _rec(formal, ds, m, mode, sc, s, .2 + .01 * s, W)
                    rows += [f'{sc},fededge,{s},{5e7 if sc == "fr_0.90" else .2},1.0',
                             f'{sc},fedavg,{s},{.2 + .01 * s!r},0.3']
            (tmp / f'{ds}.csv').write_text('\n'.join(rows) + '\n')
            S.MATRIX[ds] = tmp / f'{ds}.csv'
        design = [[ds, m, mode, sc, s] for ds in M.DATASETS for s in (0, 1) for sc in M.FR
                  for m, mode in (('fededge', 'first'), ('fededge', 'split'), ('fedavg', 'original'))]
        (formal / 'protocol.json').write_text(json.dumps(dict(fingerprint='f', rounds=10, design=design)))
        assert M.check(formal)
        _rec(formal, 'hsr', 'fededge', 'split', 'fr_0.10', 1, .3, dict(W, malicious=[2]))
        assert not M.check(formal)
        _rec(formal, 'hsr', 'fededge', 'split', 'fr_0.10', 1, .21, W)
        _rec(tmp / 'repro', 'hsr', 'fededge', 'original', 'fr_0.90', 0, 5e7, W)
        out = S.summarize(tmp)
        md = (out / 'summary.md').read_text(encoding='utf-8')
        assert 'expected FR coef' in md and '| 1.800 |' in md
        assert 'FedEdge (unchanged) (main matrix): fr_0.10 0/2; fr_0.50 0/2; fr_0.90 2/2 (seeds [0, 1])' in md, md
        assert 'FedAvg rerun vs main matrix, per-run |test MAE diff| over 6 runs: max 0.000e+00' in md
        assert '| 2.00 | 2.00 |' in md                                       # calls / local-time ratio to FedAvg
        assert '0.2050 ± 0.0071 (n=2)' in md
        out2 = S.summarize(tmp)
        assert out2 != out and out.is_dir()
    finally:
        S.MATRIX.clear()
        S.MATRIX.update(old)
        M.REFERENCE.update(old_ref)
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    failed = 0
    for t in tests:
        try:
            t()
            print(f'ok   {t.__name__}')
        except Exception as e:                    # noqa: BLE001 - report every failure
            failed += 1
            print(f'FAIL {t.__name__}: {type(e).__name__}: {e}')
    print(f'{len(tests) - failed}/{len(tests)} passed')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
