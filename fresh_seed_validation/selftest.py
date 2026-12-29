"""CPU-only self-test of fresh_seed_validation (no data files, no training, no GPU).

  python scripts/run_fresh_seed_validation.py selftest
"""
import ast
import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def _runner():
    import importlib.util
    spec = importlib.util.spec_from_file_location('rfsv', ROOT / 'scripts' / 'run_fresh_seed_validation.py')
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    return R


@test
def registry_reuses_existing_definitions_unchanged():
    from cross_dataset_phase2 import variants as P2V
    from guard_budget import variants as GBV
    from fresh_seed_validation import variants as V
    assert V.VARIANTS == ('P0', 'P3', 'P3C', 'V0S')
    for v in ('P0', 'P3', 'P3C'):
        assert V.load(v) == GBV.load(v), v
    v0 = V.load('V0S')
    assert {k: x for k, x in v0.items() if k != 'guard_source'} == V._norm(P2V.EXPECTED['V0S'])
    assert v0['guard_source'] == 'extra' and v0['guard'] == 'none' and v0['lambda_gate'] == 0.5
    p3, p3c = V.load('P3'), V.load('P3C')
    assert sorted(k for k in V.KEYS if p3[k] != p3c[k]) == ['guard_source']
    assert p3['guard_source'] == 'extra' and p3c['guard_source'] == 'contrib'
    assert p3['candidates'] == [['A', 1.0, 0.5], ['B', 1.0, 0.1], ['C', 0.5, 0.5], ['D', 0.5, 0.1]]
    assert p3['kappa_norm'] == 2.0 and p3['guard'] == 'mae' and p3['broadcast'] == 'all'


@test
def configs_mirror_registry_and_refuse_edits():
    from fresh_seed_validation import variants as V
    for v in V.VARIANTS:
        assert json.loads((V.CONFIG_DIR / f'{v}.json').read_text())['variant'] == v
    tmp = Path(tempfile.mkdtemp())
    old = V.CONFIG_DIR
    try:
        shutil.copytree(V.CONFIG_DIR, tmp / 'c')
        for v, key, val in (('P3C', 'guard_source', 'extra'), ('V0S', 'lambda_gate', 0.1), ('P3', 'kappa_norm', 4.0)):
            shutil.rmtree(tmp / 'c')
            shutil.copytree(old, tmp / 'c')
            p = tmp / 'c' / f'{v}.json'
            cfg = json.loads(p.read_text())
            cfg[key] = val
            p.write_text(json.dumps(cfg))
            V.CONFIG_DIR = tmp / 'c'
            try:
                V.load(v)
                raise AssertionError(f'edited config accepted: {v} {key}')
            except RuntimeError:
                pass
            finally:
                V.CONFIG_DIR = old
    finally:
        V.CONFIG_DIR = old
        shutil.rmtree(tmp)


@test
def configure_sets_fields_and_refuses_bad_configs():
    from fresh_seed_validation import variants as V
    ok = dict(trust_variant='trust_soft_task_gate', method='sichainfl', dp='none', rare_lambda=0.5)
    cfg = V.configure(SimpleNamespace(**ok), 'P3C')
    assert cfg.p2_params['guard_source'] == 'contrib' and cfg.xd_params['broadcast'] == 'all'
    assert 'guard_source' not in cfg.xd_params and cfg.xd_variant == 'P3C'
    cfg = V.configure(SimpleNamespace(**ok), 'V0S')
    assert cfg.xd_params['broadcast'] == 'admitted' and cfg.p2_params['guard'] == 'none'
    for bad in (dict(dp='local'), dict(rare_lambda=0.1), dict(trust_variant='x'), dict(method='fedavg')):
        try:
            V.configure(SimpleNamespace(**dict(ok, **bad)), 'P3')
            raise AssertionError(f'accepted {bad}')
        except RuntimeError:
            pass


@test
def task_stores_final_test_and_uses_guard_budget_model():
    src = (ROOT / 'fresh_seed_validation' / 'task.py').read_text(encoding='utf-8')
    assert 'from guard_budget.task import construct' in src
    assert 'from fresh_seed_validation.variants import configure' in src
    assert "test = {k: result['final'].get(k) for k in clean.METRICS}" in src and 'test=test' in src
    assert 'hist = list(exp._p2_infos)' in src                           # per-round info only (no per-round test)
    gb = (ROOT / 'guard_budget' / 'task.py').read_text(encoding='utf-8')
    assert 'GuardBudgetSIChainFL(cfg)' in gb


def _by(level, ds, sc, seeds, override=None):
    out = {(d, v, c, s): x + 0.001 * i for d in ds for v, x in level.items() for c in sc for i, s in enumerate(seeds)}
    out.update(override or {})
    return out


@test
def decision_rules_on_synthetic_records():
    from fresh_seed_validation import decision as D
    ds, sc, seeds = ['hsr', 'pems03'], ['clean', 'pa_0.90'], [5, 6, 7]
    level = {'V0S': 0.20, 'P0': 0.15, 'P3': 0.10, 'P3C': 0.1005}            # P3C +0.5 % of P3: within the 1 % margin
    r = D.decide(_by(level, ds, sc, seeds), ds, sc, seeds)
    assert r['P3_replicated'] and r['P3C_can_replace_P3'], r['decision']
    assert r['decision'] == 'P3 REPLICATED; P3C CAN REPLACE P3'
    x = r['C3']['datasets']['hsr']
    assert abs(x['margin'] - 0.01 * x['reference_mean']) < 1e-12 and x['ci95'][1] <= x['margin']
    assert abs(r['retention']['hsr']['retained_share'] - (0.15 - 0.1005) / 0.05) < 1e-9
    # P3C 2 % worse than P3: still beats P0 / V0S, but fails non-inferiority
    r = D.decide(_by(dict(level, P3C=0.102), ds, sc, seeds), ds, sc, seeds)
    assert r['C1']['supported'] and r['C2']['supported'] and not r['C3']['supported']
    assert not r['P3C_can_replace_P3'] and 'failed C3' in r['decision']
    # one bad cell of P3C (> GUARD over P3) fails C3 through the cell guard as well as C2's cell guard
    bad = {('pems03', 'P3C', 'pa_0.90', s): 0.10 + 0.02 + 0.001 * i for i, s in enumerate(seeds)}
    r = D.decide(_by(level, ds, sc, seeds, bad), ds, sc, seeds)
    assert not r['C3']['datasets']['pems03']['guard_ok'] and not r['P3C_can_replace_P3']
    # P3 worse than P0 on one dataset: not replicated, R2 evaluated independently
    worse = {('hsr', 'P3', c, s): 0.16 for c in sc for s in seeds}
    r = D.decide(_by(level, ds, sc, seeds, worse), ds, sc, seeds)
    assert not r['P3_replicated'] and not r['R1b']['supported'] and r['R1a']['supported']
    assert 'P3 NOT REPLICATED' in r['decision']
    part = _by(level, ds, sc, seeds)
    part.pop(('hsr', 'P3C', 'clean', 5))
    r = D.decide(part, ds, sc, seeds)
    assert not r['applicable'] and r['missing'] == 1
    r = D.decide(_by(level, ds, sc, seeds), ds, sc, seeds, variants=('P0', 'P3', 'P3C'))
    assert not r['applicable']


@test
def decision_never_reads_test_or_identities():
    tree = ast.parse((ROOT / 'fresh_seed_validation' / 'decision.py').read_text(encoding='utf-8'))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
            {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert not ({'test', 'mal', 'malicious', 'attack'} & (names | strings))


@test
def runner_plan_job_list_and_fresh_seeds():
    R = _runner()
    from cross_dataset_diagnosis.world import SCENARIOS
    from fresh_seed_validation.variants import VARIANTS
    assert R.VAL_SEEDS == [5, 6, 7] and R.ROUNDS == 10 and R.OUT.name == 'fresh_seed_validation'
    assert not set(R.VAL_SEEDS) & set(R.USED_SEEDS) and R.USED_SEEDS == [0, 1, 2, 3, 4]
    jobs = R.jobs_for(Path('/tmp/x'), ['hsr', 'pems03'], list(VARIANTS), list(SCENARIOS), R.VAL_SEEDS, 10)
    assert sum(j[0][0] == 'train' for j in jobs) == 168 and sum(j[0][0] == 'calibrate' for j in jobs) == 6
    missing = [f for f in R.CODE + R.configs() if not (ROOT / f).is_file()]
    assert not missing, missing
    for f in ('fresh_seed_validation/task.py', 'guard_budget/method.py', 'cross_dataset_phase2/method.py',
              'guard_budget/decision.py'):
        assert f in R.CODE, f
    src = (ROOT / 'scripts' / 'run_fresh_seed_validation.py').read_text(encoding='utf-8')
    assert "'-m', 'fresh_seed_validation.task'" in src and 'guard_budget.task' not in src.split('CODE = [')[0]


@test
def runner_refuses_used_seeds_and_reserved_run_id():
    R = _runner()

    def attempt(**kw):
        a = SimpleNamespace(**dict(dict(run_id='val', seeds=[5, 6, 7], rounds=None, datasets=['hsr'], variants=['P3'],
                                        scenarios=['clean'], device='cuda:0', amp=True, data_dir='data', resume=False,
                                        dry_run=True, retry_failed=False), **kw))
        try:
            R.run(a, kw.pop('kind', 'val'))
        except SystemExit as e:
            return str(e)
        return None
    msg = attempt(run_id='val_x', seeds=[4, 5])
    assert msg and 'used before' in msg, msg
    msg = attempt(seeds=[5, 6])
    assert msg and 'reserved' in msg, msg
    msg = attempt(rounds=2)
    assert msg and 'reserved' in msg, msg


@test
def summarize_end_to_end_on_synthetic_run():
    from cross_dataset_diagnosis.world import OUT_NAME
    from fresh_seed_validation.summarize import SEED_DIR, summarize
    from fresh_seed_validation.variants import VARIANTS
    assert SEED_DIR.match('seed_5') and not SEED_DIR.match('seed_5_failed_17')
    ds, sc, seeds = ['hsr', 'pems03'], ['clean', 'pa_0.90'], [5, 6, 7]
    level = {'V0S': 0.20, 'P0': 0.15, 'P3': 0.10, 'P3C': 0.1005}
    src = {'P0': 'extra', 'P3': 'extra', 'P3C': 'contrib', 'V0S': 'extra'}
    tmp = Path(tempfile.mkdtemp())
    try:
        (tmp / 'protocol.json').write_text(json.dumps(dict(datasets=ds, variants=list(VARIANTS), scenarios=sc,
                                                           seeds=seeds, rounds=None, fingerprint='x')))
        for d in ds:
            for v in VARIANTS:
                for c in sc:
                    for i, s in enumerate(seeds):
                        out = tmp / OUT_NAME[d] / v / c / f'seed_{s}'
                        out.mkdir(parents=True)
                        x = level[v] + 0.001 * i
                        audit = dict(guard_source=src[v], guard=dict(n=1000, n_event=3), dev=dict(n=5000, n_event=2))
                        (out / 'record.json').write_text(json.dumps(dict(
                            status='ok', dataset=d, variant=v, scenario=c, seed=s, dev=dict(mae=x, event_mae=x),
                            validation=dict(mae=x), guard=dict(mae=x), split_audit=audit, seconds=1.0,
                            test=dict(mae=x + 0.01, event_mae_all=0.2, event_mae_continuation=0.2,
                                      auprc_continuation=0.03, mcc_continuation=0.01))))
                        (out / 'history.json').write_text(json.dumps(dict(history=[dict(
                            round=1, noop_round=False, malicious_weight_mass_zero_filled=0.1,
                            honest_weight_mass_zero_filled=0.5, xd_round_runtime=2.0, selected_candidate='D',
                            p2_candidates=[dict(name='D', rejection_reason='overall_mae_worse')])])))
        shutil.copytree(tmp / 'hsr105' / 'P3C' / 'clean' / 'seed_5', tmp / 'hsr105' / 'P3C' / 'clean' / 'seed_5_failed_1')
        res = summarize(tmp)
        assert res['applicable'] and res['decision'] == 'P3 REPLICATED; P3C CAN REPLACE P3', res['decision']
        assert res['n_records'] == 2 * 4 * 2 * 3 and len(res['ignored_paths']) == 1
        md = (tmp / 'summary' / 'summary.md').read_text(encoding='utf-8')
        for s in ('P3C - P3 (C3)', 'C3: P3C non-inferior', 'retained share', 'Test MAE (post-freeze',
                  'P3C candidate selection frequency'):
            assert s in md, s
        assert (tmp / 'fresh_seed_validation_export.tar.gz').is_file()
        assert json.loads((tmp / 'decision.json').read_text())['P3C_can_replace_P3'] is True
    finally:
        shutil.rmtree(tmp)


@test
def no_experiments_package():
    assert not (ROOT / 'experiments').exists()


def main():
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print(f'PASS {fn.__name__}')
        except Exception:
            failed += 1
            print(f'FAIL {fn.__name__}')
            traceback.print_exc()
    print(f'\n{len(TESTS) - failed}/{len(TESTS)} passed')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
