"""CPU selftest for p3c_main_table (no data, no training).
    python -m p3c_main_table.selftest"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

WORLD = dict(partition='p', malicious=[1, 2], initial_model='i', event_labels='e')


def _ns(**kw):
    d = dict(datasets=['pems03'], scenarios=['clean'], seeds=[0], rounds=None, run_id='main', dry_run=True,
             resume=False, retry_failed=False, device='cuda:0', amp=True, data_dir='data')
    d.update(kw)
    return argparse.Namespace(**d)


def test_constants_and_fingerprint_files():
    import run_p3c_main_table as M
    import run_fresh_seed_validation as R
    assert M.MAIN_SEEDS == [0, 1, 2, 3, 4] and M.VARIANT == 'P3C' and M.R is R
    for f in M.OWN:
        assert (ROOT / f).is_file(), f
    for f in ('p3c_main_table/summarize.py', 'p3c_main_table/selftest.py', 'p3c_main_table/README.md'):
        assert f not in M.OWN and f not in R.CODE
    assert (ROOT / 'configs' / 'fresh_seed_validation' / 'P3C.json').is_file()
    assert (ROOT / 'p3c_main_table' / 'README.md').is_file()


def test_refusals_before_any_write():
    import run_p3c_main_table as M
    for kw, msg in ((dict(seeds=[5]), 'refused'), (dict(seeds=[0, 8]), 'refused'),
                    (dict(rounds=2), '10 rounds'), (dict(run_id='../x'), 'outside')):
        try:
            M.refuse(_ns(**kw), 'main')
        except SystemExit as e:
            assert msg in str(e), e
        else:
            raise AssertionError(f'not refused: {kw}')
    for kind, rid in (('smoke', 'main'), ('main', 'smoke_1')):
        try:
            M.refuse(_ns(run_id=rid, rounds=2 if kind == 'smoke' else None), kind)
        except SystemExit:
            pass
        else:
            raise AssertionError(f'reserved run id accepted: {kind} {rid}')
    assert M.refuse(_ns(seeds=[0, 1, 2, 3, 4]), 'main') == (M.OUT / 'main').resolve()
    assert M.refuse(_ns(run_id='smoke_x', rounds=2), 'smoke') == (M.OUT / 'smoke_x').resolve()


def test_jobs_are_p3c_only():
    import run_fresh_seed_validation as R
    from cross_dataset_diagnosis.world import SCENARIOS
    jobs = R.jobs_for(Path('/tmp/x'), ['pems03'], ['P3C'], list(SCENARIOS), [0, 1, 2, 3, 4], 10)
    cal = [j for j in jobs if j[0][0] == 'calibrate']
    train = [j for j in jobs if j[0][0] == 'train']
    assert len(cal) == 5 and len(train) == 35, (len(cal), len(train))
    assert all(j[0][j[0].index('--variant') + 1] == 'P3C' for j in train)
    assert all(j[4]['guard_source'] == 'contrib' for j in train), train[0][4].get('guard_source')


def _record(run_dir, ds='pems03', sc='clean', seed=0, world=WORLD, dev=0.05, test=0.06, variant='P3C', name=None):
    d = Path(run_dir) / (name or {'pems03': 'pems03', 'hsr': 'hsr105'}[ds]) / variant / sc / f'seed_{seed}'
    d.mkdir(parents=True, exist_ok=True)
    (d / 'record.json').write_text(json.dumps(dict(
        status='ok', dataset=ds, variant=variant, scenario=sc, seed=seed, world=world, rho0=0.3,
        dev=dict(mae=dev), validation=dict(mae=dev + 0.001), seconds=1.0,
        test=dict(mae=test, rmse=test * 2, normal_mae=test, event_mae_all=None, auprc_all=0.2, mcc_all=0.1))))


def test_reference_check():
    import run_p3c_main_table as M
    tmp = Path(tempfile.mkdtemp())
    try:
        run, ref = tmp / 'run', tmp / 'ref'
        _record(run, seed=0, dev=0.0500)
        _record(run, seed=1, dev=0.0510)
        _record(ref, seed=0, dev=0.0500, name='pems03')                    # earlier P3C, same world
        _record(ref, seed=0, variant='P0', dev=0.07)                         # another variant, same world
        cal = ref / 'pems03' / 'calibration' / 'seed_0'
        cal.mkdir(parents=True)
        (cal / 'record.json').write_text(json.dumps(dict(status='ok', dataset='pems03', seed=0, world=WORLD)))
        assert M.reference_check(run, ref)
        _record(ref, seed=1, variant='P0', world=dict(WORLD, malicious=[3]))
        assert not M.reference_check(run, ref)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_summarize_end_to_end():
    from p3c_main_table.summarize import SCENARIOS, summarize
    tmp = Path(tempfile.mkdtemp())
    try:
        run = tmp / 'main'
        run.mkdir()
        (run / 'protocol.json').write_text(json.dumps(dict(
            kind='main', fingerprint='f', datasets=['pems03'], variants=['P3C'], scenarios=list(SCENARIOS),
            seeds=[0, 1])))
        for sc in SCENARIOS:
            for s in (0, 1):
                _record(run, sc=sc, seed=s, test=0.05 + 0.01 * s)
        _record(run, sc='clean', seed=2, test=float('nan'))
        res = summarize(run)
        assert res['n_records'] == 15 and res['duplicate_keys'] == 0 and res['nonfinite'] == 1
        md = (run / 'summary' / 'summary.md').read_text(encoding='utf-8')
        assert 'post-freeze report' in md and '0.0550 ± 0.0071' in md and '| mae |' in md
        assert '| event_mae_all | - |' in md                               # None metrics shown as '-'
        assert (run / 'p3c_main_table_export.tar.gz').is_file()
        assert sum(1 for _ in open(run / 'summary' / 'records.csv', encoding='utf-8')) == 16
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_compare_with_matrix():
    import subprocess
    tmp = Path(tempfile.mkdtemp())
    try:
        run = tmp / 'main_hsr'
        for sc in ('clean', 'pa_0.90'):
            for s in (0, 1):
                _record(run, ds='hsr', sc=sc, seed=s, test=0.16 + 0.01 * s)
        csv_path = tmp / 'by_seed.csv'
        rows = ['scenario,method,seed,mae']
        for sc in ('clean', 'pa_0.90'):
            for s in (0, 1, 2):                                   # seed 2 must be ignored (not in the P3C run)
                rows += [f'{sc},fedavg,{s},{0.15 if s < 2 else 9.0}', f'{sc},fltrust,{s},{0.30 if sc == "pa_0.90" else 0.14}']
        csv_path.write_text('\n'.join(rows) + '\n')
        raw = tmp / 'raw' / 'fedavg' / 'clean' / 'seed_0'
        raw.mkdir(parents=True)
        (raw / 'record.json').write_text(json.dumps(dict(status='ok', method='fedavg', scenario='clean', seed=0,
                                                         world=WORLD)))
        out = subprocess.run([sys.executable, '-m', 'p3c_main_table.compare', '--run', str(run), '--dataset', 'hsr',
                              '--matrix-csv', str(csv_path), '--world-root', str(tmp / 'raw')],
                             cwd=ROOT, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        md = (run / 'summary' / 'compare_hsr.md').read_text(encoding='utf-8')
        assert '1 comparisons, problems 0' in md, md
        assert '| fedavg | 0.1500 ± 0.0000 | 0.1500 ± 0.0000 | 0.1500 |' in md, md
        assert '| P3C | 0.1650 ± 0.0071 |' in md and 'pa_0.90: P3C rank 2/3' in md, md
        assert 'clean: P3C rank 3/3; lowest fltrust 0.1400' in md, md
        rows = ['scenario,method,seed,mae,rmse,event_mae_all']
        for sc in ('clean', 'pa_0.90'):
            for s in (0, 1):
                rows += [f'{sc},fedavg,{s},0.15,0.20,{0.25 if s == 0 else "None"}']
        csv_path.write_text('\n'.join(rows) + '\n')
        out = subprocess.run([sys.executable, '-m', 'p3c_main_table.compare', '--run', str(run), '--dataset', 'hsr',
                              '--matrix-csv', str(csv_path), '--metrics', 'mae', 'rmse', 'event_mae_all'],
                             cwd=ROOT, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        md = (run / 'summary' / 'compare_hsr.md').read_text(encoding='utf-8')
        assert '## RMSE, all test samples (`rmse`)' in md and '| P3C | 0.3300 ± 0.0141 |' in md, md
        assert '| fedavg | 0.2500 ± 0.0000 (n=1) |' in md, md          # 'None' in the CSV is missing, not zero
        assert '| P3C | - |' in md, md                                  # P3C event_mae_all None -> '-'
    finally:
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
