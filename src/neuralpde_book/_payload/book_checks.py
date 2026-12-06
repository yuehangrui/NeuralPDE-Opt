"""Run the fused book regression gates once per registered test selection.

Unittest discovery owns TestCase classes in payload tests/, including the
dynamic upstream-operator cases. Pytest-only functions are selected separately,
without rerunning those TestCase classes. Counts are framework execution counts, not
unique scientific claims; optimized-mode re-execution is reported separately.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent
PYTEST_OPTIONS = ['-q', '--color=no', '-p', 'no:cacheprovider']
FUSION_FUNCTIONS = (
    'test_default_weak_objective_retains_old_tuple_values_and_gradients',
    'test_weak_residual_loss_matches_independent_lumped_dual_matrix_formula',
    'test_optional_boundary_none_retains_historical_forward_and_state_dict',
    'test_neumann_helper_rejects_empty_resolution_before_edge_division',
    'test_strong_model_rejects_complex_inputs_before_real_cast',
    'test_strong_discretization_and_model_reject_integer_or_nonmapping_inputs',
)


def _test_counts(text, framework):
    """Parse the final framework summary; progress/discovery is not a result."""
    text = re.sub(r'\x1b\[[0-9;]*m', '', text)
    counts = dict(passed=0, failed=0, errors=0, skipped=0, xfailed=0, xpassed=0, deselected=0)
    if framework == 'pytest':
        lines = [line for line in text.splitlines()
                 if re.match(r'^\s*(?:=+\s*)?\d+\s+(?:passed|failed|errors?|skipped|xfailed|xpassed|deselected)\b', line)
                 and re.search(r'\bin\s+\d+(?:\.\d+)?s\b', line)]
        complete = bool(lines)
        if complete:
            for number, outcome in re.findall(r'(\d+)\s+(passed|failed|errors?|skipped|xfailed|xpassed|deselected)\b', lines[-1]):
                counts['errors' if outcome in {'error', 'errors'} else outcome] += int(number)
        collection_failed = bool(re.search(r'ERROR collecting |errors? during collection', text))
        collected = re.findall(r'collected\s+(\d+)\s+items?', text)
        registered = (int(collected[-1]) if collected else 0) if collection_failed else \
                     sum(value for outcome,value in counts.items() if outcome!='deselected')
    elif framework == 'unittest':
        numbers = re.findall(r'^Ran (\d+) tests? in ', text, re.MULTILINE)
        summaries = re.findall(r'^(OK|FAILED)(?: \(([^)]*)\))?\s*$', text, re.MULTILINE)
        registered = int(numbers[-1]) if numbers else 0
        complete = bool(numbers and summaries)
        collection_failed = False
        if complete:
            outcomes = dict((name.strip(), int(number)) for name, number in
                            re.findall(r'([\w ]+)=(\d+)', summaries[-1][1]))
            for source, target in [('failures', 'failed'), ('errors', 'errors'), ('skipped', 'skipped'),
                                   ('expected failures', 'xfailed'), ('unexpected successes', 'xpassed')]:
                counts[target] = outcomes.get(source, 0)
            counts['passed'] = max(0, registered - sum(counts.values()))
            # FAILED without a recognized count remains an explicit failure.
            if summaries[-1][0] == 'FAILED' and not (counts['failed'] or counts['errors'] or counts['xpassed']):
                counts['errors'] = 1
                counts['passed'] = max(0, registered - sum(counts.values()))
    else:
        raise ValueError('Unsupported test framework: ' + framework)
    return dict(tests=registered, registered=registered, summary_complete=complete,
                collection_failed=collection_failed, **counts)


def _suite_passed(exit_code, counts):
    return bool(exit_code == 0 and counts['summary_complete'] and counts['registered'] > 0
                and not counts['collection_failed'] and not counts['failed']
                and not counts['errors'] and not counts['xpassed'] and not counts['deselected'])


def suite_inventory(root=ROOT):
    """Pure declaration: no test import, collection, optimizer or training here."""
    root = Path(root)
    def unit(name, arguments, import_dir=None, covers=()):
        return dict(suite=name, framework='unittest', arguments=list(arguments),
                    import_dir=str(import_dir or root), covers=list(covers))
    def discover(name, directory, import_dir=None, covers=()):
        return unit(name, ['discover', '-s', directory, '-p', 'test*.py', '-v'], import_dir, covers)
    def py(name, targets, covers=()):
        return dict(suite=name, framework='pytest', arguments=PYTEST_OPTIONS+list(targets),
                    import_dir=str(root), covers=list(covers))
    suites = [unit('checkpoint_compat', ['test_checkpoint_compat', '-v']),
              discover('ch02', 'chapters/ch02/tests'),
              discover('ch03_core', 'tests', root/'tests',
                       ('root_unittest_tests', 'ch05_interface', 'ch05_obstacle',
                        'book_extensions', 'book_source', 'check_runner'))]
    for name in ('vi', 'wan', 'structured', 'adaptive', 'gpinn'):
        suites.append(discover('ch02_'+name, 'chapters/ch02_'+name+'/tests'))
    for name in ('ch03_pod_v1', 'ch03_physics_v1', 'ch03_varmion_v1', 'ch03_varmion_v2', 'ch03_hints_v1'):
        suites.append(discover(name, 'experiments/'+name, root/'experiments'/name))
    suites.append(unit('ch03_diagnostics', ['experiments.ch03_diagnostics_v1.'+name for name in
                  ('test_common', 'test_evidence', 'test_physics_checks', 'test_hints_traces',
                   'test_resolution', 'test_costs')]+['-v']))
    suites.append(discover('ch03_entry', 'chapters/ch03', root/'chapters/ch03'))
    ch04 = [('ch04', 'test_ch04'), ('ch04_adaptation', 'test_adaptation'),
            ('ch04_operator_learning', 'test_operators'), ('ch04_operator_adaptation', 'test_adaptation'),
            ('ch04_completion', 'test_completion'), ('ch04_delivery', 'test_delivery'),
            ('ch04_delivery', 'test_protocol_binding'), ('ch04_depth', 'test_depth'),
            ('ch04_delivery', 'test_audit_cache_regressions')]
    suites.append(unit('ch04', ['chapters.'+name+'.'+test for name, test in ch04]+['-v']))
    suites.append(unit('ch05', ['chapters.ch05.test_ch05', 'chapters.ch05_delivery.test_delivery',
                              'chapters.ch05_delivery.test_audit_protocol_regressions',
                              'chapters.ch05_delivery.test_training_data_contract', '-v']))
    suites.extend([unit('ch05_sparse', ['chapters.ch05_sparse.test_sparse', '-v'], covers=('ch05_sparse',)),
                   unit('ch05_state_admm', ['chapters.ch05_state_admm.test_state_admm', '-v'], covers=('ch05_state_admm',)),
                   discover('ch05_interface_control', 'chapters/ch05_interface_control/tests', covers=('ch05_interface_control',))])
    suites.extend([py('ch03_strong_operator', ['experiments/ch03_strong_operator/test_strong_operator.py', 'experiments/ch03_strong_operator/test_scientific.py']),
                   py('ch04_temporal', ['chapters/ch04_temporal']),
                   py('new_branch_regressions', ['tests/test_new_branch_regressions.py']),
                   py('new_scientific_contracts', ['tests/test_new_scientific_contracts.py']),
                   py('ch03_fusion_options', ['tests/test_ch03_fusion_options.py::'+name for name in FUSION_FUNCTIONS]),
                   py('ch02_vi_independent', ['chapters/ch02_vi/tests/test_independent_discrete_vi.py']),
                   py('ch02_structured_independent', ['chapters/ch02_structured/tests/test_independent_mathematics.py']),
                   py('ch02_adaptive_accuracy', ['chapters/ch02_adaptive/tests/test_accuracy_exit.py']),
                   py('ch02_gpinn_accuracy', ['chapters/ch02_gpinn/tests/test_accuracy_protocol.py']),
                   py('ch05_lbfgs_review', ['chapters/ch05_state_admm/test_ch05_review_20261205.py',
                                           'chapters/ch05_state_admm/test_selection_20261205.py',
                                           'chapters/ch05_state_admm/test_lbfgs_retention.py']),
                   py('dec05_lifecycle_accuracy', ['tests/test_extension_accuracy_integration.py',
                                                   'tests/test_strong_scientific_exit.py'])])
    names = [s['suite'] for s in suites]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate registered suite name')
    return suites


def _test_environment(import_dir, root=ROOT, parent=None):
    root = Path(root)
    env = dict(os.environ if parent is None else parent)
    preferred = [str(import_dir), str(root), str(root/'src'),
                 str(root/'experiments/ch03_varmion_v1'), str(root/'experiments/ch03_physics_v1')]
    # Retained external validation tools are the sole permitted inherited
    # helper path; an old project/src must not fill missing candidate imports.
    inherited = [p for p in env.get('PYTHONPATH', '').split(os.pathsep)
                 if p and Path(p).name.lower()=='validation_tools']
    paths = []
    for value in preferred + inherited:
        if value not in paths:
            paths.append(value)
    for name in ('PYTEST_ADDOPTS','PYTEST_PLUGINS','PYTHONOPTIMIZE'):
        env.pop(name,None)
    env.update(PYTHONPATH=os.pathsep.join(paths), PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1',
               PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    return env


def _run_suite(suite, root, output, optimized=False):
    log = output/(suite['suite']+'.log')
    command = [sys.executable] + (['-O'] if optimized else []) + ['-B']
    command += ([str(root/'chapters/ch03/test_release.py')] if optimized else
                ['-m', suite['framework'], *suite['arguments']])
    env = _test_environment(suite['import_dir'], root)
    with log.open('w', encoding='utf-8') as stream:
        code = subprocess.call(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
    counts = _test_counts(log.read_text(encoding='utf-8', errors='replace'), suite['framework'])
    report = dict(suite=suite['suite'], framework=suite['framework'], exit_code=code,
                  suite_passed=_suite_passed(code, counts), log=str(log.relative_to(root)), **counts)
    print(json.dumps(report, sort_keys=True), flush=True)
    return report


def run_checks(root=ROOT):
    root = Path(root).resolve()
    verification = root/'verification'
    verification.mkdir(parents=True, exist_ok=True)
    result = dict(schema='book-checks-fusion-v1', passed=False, state='starting',
                  payload_sha256=None, suites=[], suite_inventory=[])
    def save():
        temporary = verification/'CHECKS.json.tmp'
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        os.replace(temporary, verification/'CHECKS.json')
    # Publish the invalidation before inventory/manifest/log preflight. If this
    # atomic write itself is impossible, propagate that error without claiming
    # that the old receipt was invalidated.
    save()
    reports = result['suites']
    try:
        suites = suite_inventory(root)
        result['suite_inventory'] = suites
        digest = hashlib.sha256((root/'PAYLOAD_MANIFEST.json').read_bytes()).hexdigest()
        result['payload_sha256'] = digest
        output = verification/'check_runs'/(time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())+'-'+uuid.uuid4().hex[:10])
        output.mkdir(parents=True, exist_ok=False)
        result['state'] = 'running'
        save()
        for suite in suites:
            reports.append(_run_suite(suite, root, output))
            save()
        optimized = _run_suite(dict(suite='optimized_ch03', framework='unittest', arguments=[],
                                   import_dir=str(root/'chapters/ch03')), root, output, optimized=True)
        unchanged_manifest = hashlib.sha256((root/'PAYLOAD_MANIFEST.json').read_bytes()).hexdigest() == digest
        result.update(state='completed',
                      passed=all(r['suite_passed'] for r in reports) and optimized['suite_passed'] and unchanged_manifest,
                      manifest_unchanged=unchanged_manifest,
                      total_tests=sum(r['registered'] for r in reports),
                      total_test_executions=sum(r['registered'] for r in reports)+optimized['registered'],
                      optimized_mode_passed=optimized['suite_passed'], optimized_mode=optimized,
                      count_basis='Framework executions; root TestCase discovery once, explicit pytest function selections. Optimized-mode repeat is separate.')
        for key in ('passed', 'failed', 'errors', 'skipped', 'xfailed', 'xpassed', 'deselected'):
            result['total_'+key+'_outcomes'] = sum(r[key] for r in reports)
        save()
    except BaseException as error:
        result.update(state='failed', passed=False, failure_type=type(error).__name__, failure=str(error))
        save()
        raise
    print(json.dumps({key: result[key] for key in ('passed', 'total_tests', 'total_test_executions',
                                                'total_passed_outcomes', 'total_failed_outcomes',
                                                'total_errors_outcomes', 'total_skipped_outcomes',
                                                'optimized_mode_passed')}, sort_keys=True), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='show suite registration without collecting or running tests')
    args = parser.parse_args(argv)
    if args.list:
        print(json.dumps(suite_inventory(ROOT), indent=2));return
    raise SystemExit(0 if run_checks(ROOT)['passed'] else 1)


if __name__ == '__main__':
    main()
