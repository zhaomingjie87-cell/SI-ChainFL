"""Function-level provenance audit for the PA90 TEST comparison.

The saved ``source_sha256`` binds whole files, so an edit anywhere in them
(training, aggregation, logging) changes it. This audit hashes only the
functions that produce the saved TEST metrics and compares them with the
historical functions. Historical source is used only when it is authenticated
by reproducing the saved ``source_sha256`` byte-for-byte from candidate file
versions; nothing is ever inferred from an unauthenticated copy.

Static and read-only: no module is imported, no model is built, nothing is
trained or evaluated.
"""

import ast
import hashlib
import json
from pathlib import Path
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parent
CLEAN_FILES = (
    'run_rare_event_baseline_comparison.py', 'config.py', 'data.py',
    'models.py', 'fl.py', 'chain.py', 'shapley.py',
    'rare_event_data.py', 'rare_event_experiment.py',
    'rare_event_calibration.py', 'predictable_rare_utility.py')
ATTACK_RUNNER = 'run_rare_event_attack_baseline_comparison.py'
GATE_FILES = ('trust_anchored_sichainfl.py',
              'run_trust_anchored_sichainfl_ablation.py')
HASHED_FILES = (*CLEAN_FILES, ATTACK_RUNNER, *GATE_FILES)
SOURCE_COMPOSITION = dict(
    historical=('sha256( hex(sha256(concat(name || bytes for name in '
                f'{list(CLEAN_FILES)}))) || bytes({ATTACK_RUNNER}) )'),
    trust_soft_task_gate=('sha256( hex(historical) || concat(name || bytes '
                          f'for name in {list(GATE_FILES)}) )'),
    clean_manifest_sha256=('_hash_parts(attack-free reference '
                           'experiment_config.json): configuration/data '
                           'identity of the clean run, no source code'))

IDENTICAL = 'METRIC_IMPLEMENTATION_IDENTICAL'
CHANGED = 'METRIC_IMPLEMENTATION_CHANGED'
UNVERIFIABLE = 'METRIC_IMPLEMENTATION_UNVERIFIABLE'

# Experiment classes used by each runner; methods reached through ``self``
# are resolved along this single-inheritance chain.
CLASS_FILES = {
    'FL': 'fl.py', 'RareEventFL': 'rare_event_experiment.py',
    'CalibratedRareEventFL': 'rare_event_calibration.py',
    'TrustAnchoredSIChainFL': 'trust_anchored_sichainfl.py'}
RUNNER_CLASSES = {
    'baseline': 'RareEventFL',               # fedavg ... p2fms, fltrust, raga
    'sichainfl': 'CalibratedRareEventFL',    # historical original SI-ChainFL
    'trust_soft_task_gate': 'TrustAnchoredSIChainFL'}
DISPATCHED = (
    # final metrics.json = history[-1] = evaluate() after the last round
    ('final_round_selection', 'run'),
    # MAE/RMSE via d.metrics; EventMAE-all/onset/continuation; event label
    # mask target['s']; onset/continuation masks d.event_type_masks['test'];
    # event score sigmoid(logit); mean reduction over all test samples
    ('evaluate_model', 'evaluate'),
    ('mcc_threshold_logic', '_event_threshold'),
    ('mcc', '_mcc'),
    ('auprc_mcc_subset_masks', '_subset_classification'))
SHARED = (
    ('test_loader', 'data.py', 'GraphData.get'),
    ('compute_mae_rmse', 'data.py', 'GraphData.metrics'),
    ('auprc', 'shapley.py', 'ap_score'),
    ('model_build', 'models.py', 'build_model'),
    # No denormalization exists: predictions o[:, 0] and targets flow[t, c]
    # are both in train min-max space, so the forward is the full postprocess.
    ('prediction_postprocess_forward', 'models.py', 'STGCN.forward'),
    ('prediction_model_init', 'models.py', 'STGCN.__init__'),
    ('prediction_stblock_init', 'models.py', 'STBlock.__init__'),
    ('prediction_stblock_forward', 'models.py', 'STBlock.forward'),
    ('prediction_tconv_init', 'models.py', 'TConv.__init__'),
    ('prediction_tconv_forward', 'models.py', 'TConv.forward'))
# Their realized outputs (normalized flow, labels, onset/continuation masks,
# test centers/times) are bound by the fatal event_realization_hash,
# eval_subset_hash and world_identity checks, so they are reported only.
DATA_IDENTITY = (
    ('data.py', 'GraphData._pems'),
    ('rare_event_data.py', 'prepare_rare_event_data'),
    ('rare_event_data.py', 'sample_event_mask'),
    ('rare_event_data.py', 'classify_forecasting_events'),
    ('rare_event_data.py', 'forecasting_event_metadata'))
CHECKPOINT_SUFFIXES = ('.pt', '.pth', '.ckpt', '.safetensors')
SEARCH_LIMIT = 1 << 20


def current_reader(name):
    path = ROOT / name
    return path.read_bytes() if path.is_file() else None


def composite_hashes(read):
    """(gate, historical) source hashes exactly as the runners compute them."""
    clean = hashlib.sha256()
    for name in CLEAN_FILES:
        clean.update(name.encode('utf-8'))
        clean.update(read(name))
    historical = hashlib.sha256(clean.hexdigest().encode('ascii'))
    historical.update(read(ATTACK_RUNNER))
    gate = hashlib.sha256(historical.hexdigest().encode('ascii'))
    for name in GATE_FILES:
        gate.update(name.encode('utf-8'))
        gate.update(read(name))
    return gate.hexdigest(), historical.hexdigest()


def _lf(data):
    return data.replace(b'\r\n', b'\n')


def _sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _parse(data):
    """Functions by qualified name and class bases of one module."""
    text = _lf(data).decode('utf-8')
    lines = text.split('\n')
    functions, bases = {}, {}

    def add(qualname, node):
        start = min([item.lineno for item in node.decorator_list] +
                    [node.lineno])
        source = textwrap.dedent('\n'.join(lines[start - 1:node.end_lineno]))
        function = ast.parse(source).body[0]
        body = function.body
        if (body and isinstance(body[0], ast.Expr) and
                isinstance(body[0].value, ast.Constant) and
                isinstance(body[0].value.value, str)):
            function.body = body[1:] or [ast.Pass()]
        functions[qualname] = dict(
            source_sha256=_sha(source),
            ast_sha256=_sha(ast.dump(function, include_attributes=False)))

    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node.name, node)
        elif isinstance(node, ast.ClassDef):
            bases[node.name] = [base.id for base in node.bases
                                if isinstance(base, ast.Name)]
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    add(f'{node.name}.{item.name}', item)
    return dict(functions=functions, bases=bases)


class _Source:
    """Parsed view of one source snapshot (current tree or recovered)."""

    def __init__(self, read):
        self.read, self.cache = read, {}

    def module(self, name):
        if name not in self.cache:
            data = self.read(name)
            self.cache[name] = None if data is None else _parse(data)
        return self.cache[name]

    def function(self, name, qualname):
        module = self.module(name)
        item = module and module['functions'].get(qualname)
        return dict(file=name, function=qualname,
                    **(item or dict(missing=True)))

    def resolve(self, cls, method):
        while cls in CLASS_FILES:
            module = self.module(CLASS_FILES[cls])
            if module is None or cls not in module['bases']:
                return None
            if f'{cls}.{method}' in module['functions']:
                return cls
            cls = next((base for base in module['bases'][cls]
                        if base in CLASS_FILES), None)
        return None

    def manifest(self, runner):
        entries = {}
        for role, method in DISPATCHED:
            owner = self.resolve(RUNNER_CLASSES[runner], method)
            entries[role] = (self.function(CLASS_FILES[owner],
                                           f'{owner}.{method}')
                             if owner else dict(function=method, missing=True))
        for role, name, qualname in SHARED:
            entries[role] = self.function(name, qualname)
        return entries


def manifest_sha256(manifest, key='source_sha256'):
    canonical = json.dumps(
        {role: [item.get('file'), item['function'], item.get(key)]
         for role, item in manifest.items()},
        sort_keys=True, separators=(',', ':'))
    return _sha(canonical)


def _compare(old, new):
    rows = {}
    for role in new:
        a, b = old.get(role, {}), new[role]
        if a.get('missing') or b.get('missing'):
            status = 'MISSING'
        elif (a.get('file'), a['function']) != (b['file'], b['function']):
            status = 'CHANGED'  # dispatch resolves to a different definition
        elif a['source_sha256'] == b['source_sha256']:
            status = 'IDENTICAL'
        elif a['ast_sha256'] == b['ast_sha256']:
            status = 'IDENTICAL_AST'  # comments/docstring/formatting only
        else:
            status = 'CHANGED'
        rows[role] = dict(status=status, historical=a, current=b)
    return rows


def _crlf(data):
    return _lf(data).replace(b'\n', b'\r\n')


def _copy_like(path, name):
    stem = name[:-3]
    rest = path.name[len(stem):]
    return (path.name != name and path.name.startswith(stem) and
            rest[:1] in (' ', '.', '(', '-'))


def candidate_versions(candidate_sources=(), search_roots=()):
    """Distinct byte versions of each hashed file, with their origin."""
    versions = {name: {} for name in HASHED_FILES}

    def add(name, data, label):
        for variant, suffix in ((data, ''), (_lf(data), ' [LF]'),
                                (_crlf(data), ' [CRLF]')):
            versions[name].setdefault(variant, label + suffix)

    def add_zip(path):
        try:
            archive = zipfile.ZipFile(path)
        except (OSError, zipfile.BadZipFile):
            return
        with archive:
            for entry in archive.namelist():
                name = entry.rsplit('/', 1)[-1]
                if name in versions:
                    add(name, archive.read(entry), f'{path}:{entry}')

    for name in HASHED_FILES:
        data = current_reader(name)
        if data is not None:
            add(name, data, 'current')
        for path in sorted(ROOT.iterdir()):
            if path.is_file() and _copy_like(path, name):
                add(name, path.read_bytes(), str(path))
    for path in sorted({*ROOT.glob('*.zip'), *ROOT.parent.glob('*.zip')}):
        add_zip(path)
    for source in map(Path, candidate_sources):
        if source.is_file() and source.suffix == '.zip':
            add_zip(source)
        elif source.is_dir():
            for path in sorted(source.rglob('*.py')):
                if path.name in versions:
                    add(path.name, path.read_bytes(), str(path))
    for root in map(Path, search_roots):
        if root.is_dir():
            for path in sorted(root.rglob('*.py')):
                if path.name in versions:
                    add(path.name, path.read_bytes(), str(path))
    return versions


def reconstruct(target, kind, versions, limit=SEARCH_LIMIT):
    """Find file versions reproducing a saved source_sha256, or None."""
    if not isinstance(target, str) or len(target) != 64:
        return None, 'saved source_sha256 missing or malformed'
    names = (*CLEAN_FILES, ATTACK_RUNNER,
             *(GATE_FILES if kind == 'trust_soft_task_gate' else ()))
    for name in names:
        if not versions[name]:
            return None, f'no candidate version of {name}'
    size = 1
    for name in names:
        size *= len(versions[name])
    if size > limit:
        return None, f'search space {size} exceeds limit {limit}'
    states = [(hashlib.sha256(), ())]
    for name in CLEAN_FILES:
        states = [(_extend(digest, name.encode('utf-8'), data),
                   chosen + ((name, label, data),))
                  for digest, chosen in states
                  for data, label in versions[name].items()]
    states = [(_extend(hashlib.sha256(digest.hexdigest().encode('ascii')),
                       data), chosen + ((ATTACK_RUNNER, label, data),))
              for digest, chosen in states
              for data, label in versions[ATTACK_RUNNER].items()]
    if kind == 'trust_soft_task_gate':
        states = [(hashlib.sha256(digest.hexdigest().encode('ascii')), chosen)
                  for digest, chosen in states]
        for name in GATE_FILES:
            states = [(_extend(digest, name.encode('utf-8'), data),
                       chosen + ((name, label, data),))
                      for digest, chosen in states
                      for data, label in versions[name].items()]
    for digest, chosen in states:
        if digest.hexdigest() == target:
            return {name: (label, data) for name, label, data in chosen}, None
    return None, (f'no combination of {size} candidate file versions '
                  'reproduces the saved source_sha256')


def _extend(digest, *parts):
    digest = digest.copy()
    for part in parts:
        digest.update(part)
    return digest


def _file_drift(snapshot):
    drift = {}
    for name, (label, data) in sorted(snapshot.items()):
        current = current_reader(name)
        if current == data:
            continue
        old = _parse(data)['functions']
        new = _parse(current)['functions'] if current is not None else {}
        drift[name] = dict(
            historical_version=label,
            added=sorted(set(new) - set(old)),
            removed=sorted(set(old) - set(new)),
            changed=sorted(qualname for qualname in set(old) & set(new)
                           if old[qualname]['ast_sha256'] !=
                           new[qualname]['ast_sha256']),
            comment_or_format_only=sorted(
                qualname for qualname in set(old) & set(new)
                if old[qualname]['source_sha256'] !=
                new[qualname]['source_sha256'] and
                old[qualname]['ast_sha256'] == new[qualname]['ast_sha256']))
    return drift


def find_checkpoints(directories):
    found = {}
    for key, directory in directories.items():
        directory = Path(directory)
        found[key] = sorted(
            str(path) for path in directory.rglob('*')
            if path.suffix in CHECKPOINT_SUFFIXES) if directory.is_dir() else []
    writers = sorted(name for name in HASHED_FILES
                     if b'torch.save(' in (current_reader(name) or b''))
    return dict(available=bool(found) and all(found.values()),
                runs_with_checkpoint=sum(bool(files) for files in found.values()),
                runs_searched=len(found), files=found,
                checkpoint_writer_in_current_runner_source=writers)


def audit(runs, candidate_sources=(), search_roots=()):
    """Audit saved runs: dicts with kind, label, seed, source_sha256, directory.

    ``kind`` is the runner class key: baseline, sichainfl or
    trust_soft_task_gate.
    """
    current = _Source(current_reader)
    current_gate, current_historical = composite_hashes(current_reader)
    current_manifests = {runner: current.manifest(runner)
                         for runner in RUNNER_CLASSES}
    versions = None
    groups = {}
    for run in runs:
        family = ('trust_soft_task_gate' if run['kind'] ==
                  'trust_soft_task_gate' else 'historical')
        groups.setdefault((family, run['source_sha256']), []).append(run)

    results, statuses = [], []
    for (family, saved), members in sorted(
            groups.items(), key=lambda item: (item[0][0], str(item[0][1]))):
        expected = (current_gate if family == 'trust_soft_task_gate'
                    else current_historical)
        group = dict(family=family, saved_source_sha256=saved,
                     current_source_sha256=expected,
                     runs=[f"{run['label']}/seed_{run['seed']}"
                           for run in members])
        if saved == expected:
            group.update(whole_source='IDENTICAL', recovered=True,
                         file_drift={})
            snapshot = None
        else:
            if versions is None:
                versions = candidate_versions(candidate_sources, search_roots)
            snapshot, reason = reconstruct(saved, family, versions)
            group.update(whole_source='DIFFERENT',
                         recovered=snapshot is not None,
                         recovery_failure=reason)
            if snapshot is not None:
                group['recovered_versions'] = {
                    name: label for name, (label, _) in snapshot.items()}
                group['file_drift'] = _file_drift(snapshot)
        kinds = sorted({run['kind'] for run in members})
        comparisons = {}
        for kind in kinds:
            if saved == expected:
                comparisons[kind] = _compare(current_manifests[kind],
                                             current_manifests[kind])
            elif snapshot is not None:
                old = _Source(lambda name: snapshot.get(name, (None, None))[1])
                comparisons[kind] = _compare(old.manifest(kind),
                                             current_manifests[kind])
        group['function_comparison'] = comparisons
        if not group['recovered']:
            status = UNVERIFIABLE
        elif any(row['status'] in ('CHANGED', 'MISSING')
                 for rows in comparisons.values() for row in rows.values()):
            status = CHANGED
        else:
            status = IDENTICAL
        group['classification'] = status
        statuses.append(status)
        results.append(group)

    classification = (CHANGED if CHANGED in statuses else
                      UNVERIFIABLE if UNVERIFIABLE in statuses else IDENTICAL)
    whole = ('IDENTICAL' if all(group['whole_source'] == 'IDENTICAL'
                                for group in results) else 'DIFFERENT')
    checkpoints = find_checkpoints({
        f"{run['label']}/seed_{run['seed']}": run['directory'] for run in runs
        if run['kind'] != 'trust_soft_task_gate'})
    if classification == IDENTICAL:
        path = 'DIRECT_SAVED_METRIC_COMPARISON'
    elif checkpoints['available']:
        path = ('UNIFORM_CHECKPOINT_REEVALUATION: re-evaluate every historical '
                'PA90 checkpoint and trust_soft_task_gate with the current '
                'RareEventFL.evaluate into a new directory')
    else:
        path = ('SEPARATE_REPORTING: current trust_soft_task_gate TEST results; '
                'historical PA90 metrics only as historical reference '
                '(non-uniform evaluator provenance). A strict comparison '
                'requires re-running historical PA90 methods with the '
                'current code (retraining; needs explicit approval).')
    return dict(
        schema='pa90_metric_provenance_audit_v1',
        whole_source_hash=whole,
        classification=classification,
        source_sha256_composition=SOURCE_COMPOSITION,
        current_source_sha256=dict(historical=current_historical,
                                   trust_soft_task_gate=current_gate),
        metric_implementation_manifest=current_manifests,
        metric_implementation_sha256={
            runner: manifest_sha256(manifest)
            for runner, manifest in current_manifests.items()},
        metric_implementation_ast_sha256={
            runner: manifest_sha256(manifest, 'ast_sha256')
            for runner, manifest in current_manifests.items()},
        data_identity_functions_reported_only=[
            current.function(name, qualname)
            for name, qualname in DATA_IDENTITY],
        groups=results,
        historical_checkpoints=checkpoints,
        recommended_comparison_path=path,
        notes=[
            'source_sha256 hashes whole files; per-function source hashes are '
            'over LF-normalized, dedented source text including decorators.',
            'IDENTICAL_AST means only comments, docstrings or formatting '
            'differ; ast hashes depend on the auditing Python version and are '
            'only compared within one audit run.',
            'Historical functions come only from file versions that reproduce '
            'the saved source_sha256 exactly; otherwise UNVERIFIABLE.',
            'Data-identity code is not in the metric manifest: its realized '
            'outputs are checked fatally by world/fingerprint hashes.',
            'Execution numerics (CUDA TF32/cuDNN flags set in '
            'RareEventFL.__init__) are not covered by source hashes.'])


def write(result, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / 'pa90_metric_provenance_audit.json').open(
            'w', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    (out_dir / 'pa90_metric_provenance_audit.txt').write_text(
        render(result), encoding='utf-8')
    return out_dir


def render(result):
    lines = ['PA90 METRIC PROVENANCE AUDIT', '',
             f"WHOLE_SOURCE_HASH: {result['whole_source_hash']}",
             f"CLASSIFICATION: {result['classification']}",
             f"RECOMMENDED COMPARISON PATH: {result['recommended_comparison_path']}",
             '', '[source_sha256 composition]']
    lines += [f'  {name}: {text}' for name, text in
              result['source_sha256_composition'].items()]
    lines += ['', '[current metric implementation]']
    for runner, manifest in result['metric_implementation_manifest'].items():
        lines.append(f"  {runner}: metric_implementation_sha256="
                     f"{result['metric_implementation_sha256'][runner]}")
        for role, item in manifest.items():
            lines.append(f"    {role:<32} {item.get('file')}::{item['function']}"
                         f"  {item.get('source_sha256', 'MISSING')}")
    for group in result['groups']:
        lines += ['', f"[group {group['family']}] {group['classification']}",
                  f"  saved   source_sha256: {group['saved_source_sha256']}",
                  f"  current source_sha256: {group['current_source_sha256']}",
                  f"  whole source: {group['whole_source']}; historical "
                  f"source recovered: {group['recovered']}",
                  f"  runs: {', '.join(group['runs'])}"]
        if group.get('recovery_failure'):
            lines.append(f"  recovery failure: {group['recovery_failure']}")
        for name, drift in group.get('file_drift', {}).items():
            lines.append(f"  drift {name} (historical={drift['historical_version']}):"
                         f" changed={drift['changed']} added={drift['added']}"
                         f" removed={drift['removed']}"
                         f" comment_or_format_only={drift['comment_or_format_only']}")
        for kind, rows in group['function_comparison'].items():
            lines.append(f'  {kind}:')
            for role, row in rows.items():
                lines.append(
                    f"    {row['status']:<14} {role:<32} "
                    f"historical={row['historical'].get('source_sha256')} "
                    f"current={row['current'].get('source_sha256')}")
    checkpoints = result['historical_checkpoints']
    lines += ['', f"[historical checkpoints] available={checkpoints['available']}"
              f" ({checkpoints['runs_with_checkpoint']}/{checkpoints['runs_searched']}"
              ' runs); checkpoint writer in runner source: '
              f"{checkpoints['checkpoint_writer_in_current_runner_source'] or 'none'}",
              '', '[notes]']
    lines += [f'  - {note}' for note in result['notes']]
    return '\n'.join(lines) + '\n'
