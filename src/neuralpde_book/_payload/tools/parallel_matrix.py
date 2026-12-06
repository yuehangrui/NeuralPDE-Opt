"""Resume one frozen matrix with independent CPU processes and one GPU process."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import datetime
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback


def initialize(payload):
    sys.path[:0] = [payload, str(Path(payload) / 'src')]
    os.chdir(payload)


def run_case(output_string, identifier, seed):
    import book_extensions as extensions
    output = Path(output_string)
    lock_path = output / '.book_extensions/locks' / identifier / f'seed-{seed}.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with lock_path.open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            training = extensions._record_path(output, identifier, seed, 'training')
            resumed = training.exists()
            if not resumed:
                extensions.train_case(output, identifier, seed)
            result = extensions.verify_case(output, identifier, seed)
            return dict(id=identifier, seed=seed, worker_pid=os.getpid(),
                        seconds=time.monotonic() - started, resumed_training=resumed, result=result)
        except Exception as error:
            return dict(id=identifier, seed=seed, worker_pid=os.getpid(),
                        seconds=time.monotonic() - started, error=str(error),
                        traceback=traceback.format_exc(),
                        result=dict(verified=False, accuracy_targets_met=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--payload', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpu-workers', type=int, default=8, choices=range(1, 17))
    args = parser.parse_args()
    payload, output = args.payload.resolve(), args.output.resolve()
    if output == payload or output.is_relative_to(payload):
        raise ValueError('matrix output must be outside the numerical source tree')
    output.mkdir(parents=True, exist_ok=True)
    locks = []
    for name in ('.serial-runner.lock', '.parallel-runner.lock'):
        lock = (output / name).open('a')
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
    initialize(str(payload))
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
        raise RuntimeError('full regression for this source is required')
    rows = extensions.inventory()
    priority = ['temporal-fem-nn', 'state-admm', 'interface-control', 'sparse-control']
    rows.sort(key=lambda row: priority.index(row['id']) if row['id'] in priority else len(priority))
    existing = extensions.summarize(output, revalidate=False)
    accepted = {(case['id'], case['seed']) for case in existing['cases']
                if case.get('verified') is True and case.get('accuracy_targets_met') is True}
    rejected = [case for case in existing['cases'] if case.get('accuracy_targets_met') is False]
    if rejected:
        raise RuntimeError('existing scientific failure requires investigation: ' + repr(rejected))
    expected = sum(len(row['seeds']) for row in rows)
    queues = {'cpu': [], 'gpu': []}
    for row in rows:
        lane = 'gpu' if row['parameters'].get('device') == 'cuda' else 'cpu'
        for seed in row['seeds']:
            if (row['id'], seed) not in accepted:
                queues[lane].append((row['id'], seed))
    trace = (output / 'PARALLEL_TRACE.jsonl').open('a', buffering=1)
    started = time.monotonic()
    completed = len(accepted)
    active = {}

    def event(stage, **values):
        record = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            pid=os.getpid(), stage=stage, expected=expected, completed=completed,
            payload_manifest_sha256=manifest_hash, cpu_workers=args.cpu_workers, gpu_workers=1,
            seconds=time.monotonic() - started,
            running=[dict(id=case[1], seed=case[2], lane=case[0]) for case in active.values()], **values)
        extensions._write(output / 'PARALLEL_PROGRESS.json', record)
        trace.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)

    event('started', resumed_accepted=sorted(accepted))
    context = multiprocessing.get_context('spawn')
    failed = False
    with ProcessPoolExecutor(args.cpu_workers, mp_context=context, initializer=initialize,
                             initargs=(str(payload),)) as cpu_pool, \
         ProcessPoolExecutor(1, mp_context=context, initializer=initialize,
                             initargs=(str(payload),)) as gpu_pool:
        pools = {'cpu': cpu_pool, 'gpu': gpu_pool}
        capacities = {'cpu': args.cpu_workers, 'gpu': 1}

        def submit_next(lane):
            if queues[lane] and not failed:
                identifier, seed = queues[lane].pop(0)
                future = pools[lane].submit(run_case, str(output), identifier, seed)
                active[future] = (lane, identifier, seed)
                event('case_started', id=identifier, seed=seed, lane=lane)

        for lane, capacity in capacities.items():
            for _ in range(capacity):
                submit_next(lane)
        while active:
            done, _ = wait(active, timeout=30, return_when=FIRST_COMPLETED)
            if not done:
                event('running')
                continue
            lanes = []
            for future in done:
                lane, identifier, seed = active.pop(future)
                try:
                    record = future.result()
                except Exception as error:
                    record = dict(id=identifier, seed=seed, error=str(error),
                                  result=dict(verified=False, accuracy_targets_met=None))
                okay = (record['result'].get('verified') is True
                        and record['result'].get('accuracy_targets_met') is True)
                if okay:
                    completed += 1
                else:
                    failed = True
                # Case duration is separate from scheduler wall time.
                record['case_seconds'] = record.pop('seconds', None)
                event('case_finished' if okay else 'case_failed', lane=lane, **record)
                lanes.append(lane)
            for lane in lanes:
                submit_next(lane)
    summary = extensions.summarize(output, revalidate=False)
    extensions._write(output / 'BOOK_EXTENSIONS.json', summary)
    okay = summary['all_verified'] and summary['all_accuracy_targets_met']
    event('complete' if okay else 'failed_summary', counts=summary['acceptance_counts'])
    return 0 if okay else 2


if __name__ == '__main__':
    raise SystemExit(main())
