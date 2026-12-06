"""Run the registered experiment matrix sequentially on one frozen server copy."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--payload', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    payload, output = args.payload.resolve(), args.output.resolve()
    if output == payload or output.is_relative_to(payload):
        raise ValueError('matrix output must be outside the numerical source tree')
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / '.serial-runner.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    sys.path[:0] = [str(payload), str(payload / 'src')]
    os.chdir(payload)
    import book_extensions as extensions
    # Verify exact source membership, safe paths and hashes before dispatch.
    from book_source import verify_current_profile
    profile = verify_current_profile(payload)
    if profile is None:
        raise RuntimeError('fresh current-source profile required for matrix execution')
    if output == payload or output.is_relative_to(payload):
        raise ValueError('matrix output must be outside the numerical source tree')
    manifest_path = payload / 'PAYLOAD_MANIFEST.json'
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    manifest = json.loads(manifest_path.read_text())
    for relative, expected in manifest['files'].items():
        if hashlib.sha256((payload / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError('source differs from frozen manifest: ' + relative)
    checks = json.loads((payload / 'verification/CHECKS.json').read_text())
    if checks.get('passed') is not True or checks.get('payload_sha256') != manifest_hash:
        raise RuntimeError('complete regression for this snapshot is required before training')
    rows = extensions.inventory()
    # Run the changed science-sensitive branches first; every registered case
    # remains required, and a failure stops with the remaining cases missing.
    order = ['gpinn', 'adaptive-sampling', 'strong-operator', 'temporal-fem-nn', 'state-admm']
    rows.sort(key=lambda row: order.index(row['id']) if row['id'] in order else len(order))
    cases = [(row['id'], seed) for row in rows for seed in row['seeds']]
    trace = (output / 'SERIAL_TRACE.jsonl').open('a', buffering=1)

    def event(**values):
        record = dict(utc=utc(), pid=os.getpid(), payload_manifest_sha256=manifest_hash, **values)
        extensions._write(output / 'SERIAL_PROGRESS.json', record)
        trace.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)

    started = time.monotonic()
    event(stage='started', expected=len(cases), completed=0)
    for index, (identifier, seed) in enumerate(cases):
        case_started = time.monotonic()
        event(stage='training', id=identifier, seed=seed, expected=len(cases), completed=index)
        try:
            record = extensions._record_path(output, identifier, seed, 'training')
            if record.exists() and args.resume:
                event(stage='resuming_verification', id=identifier, seed=seed, completed=index)
            else:
                extensions.train_case(output, identifier, seed)
            event(stage='verifying', id=identifier, seed=seed, expected=len(cases), completed=index)
            result = extensions.verify_case(output, identifier, seed)
            event(stage='case_finished', id=identifier, seed=seed, expected=len(cases),
                  completed=index + 1, seconds=time.monotonic() - case_started, result=result)
            if result.get('verified') is not True or result.get('accuracy_targets_met') is not True:
                summary = extensions.summarize(output, revalidate=False)
                extensions._write(output / 'BOOK_EXTENSIONS.json', summary)
                event(stage='stopped_on_failed_acceptance', id=identifier, seed=seed,
                      completed=index + 1, expected=len(cases), counts=summary['acceptance_counts'])
                return 2
        except Exception as error:
            event(stage='exception', id=identifier, seed=seed, completed=index, expected=len(cases),
                  error=str(error), traceback=traceback.format_exc())
            return 1
    # Each individual case was freshly re-evaluated above. The final summary
    # rechecks source/artifact identities and scientific gates from those records.
    summary = extensions.summarize(output, revalidate=False)
    extensions._write(output / 'BOOK_EXTENSIONS.json', summary)
    accepted = summary['all_verified'] and summary['all_accuracy_targets_met']
    event(stage='complete' if accepted else 'failed_summary', completed=len(cases), expected=len(cases),
          seconds=time.monotonic() - started, counts=summary['acceptance_counts'])
    return 0 if accepted else 2


if __name__ == '__main__':
    raise SystemExit(main())
