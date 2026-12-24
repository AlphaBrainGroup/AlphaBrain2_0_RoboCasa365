"""Opt-in single-episode fault isolation for parameter sweeps.

Infrastructure failures are terminal records, never policy failures. Their
episodes remain visible and make complete=False while suite_finished means
every requested case was visited. Default benchmark runners do not use this.
"""
import importlib
import json
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import time
import uuid
from collections import Counter

from .diagnostics import logged_worker
from .results import totals


def _append(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    stream.flush()


def _tail(path):
    try:
        with Path(path).open('rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 8192))
            return stream.read().decode('utf-8', errors='replace')
    except OSError as error:
        return f'<stderr unavailable: {error}>'


def _last_worker_progress(directory, worker, now):
    sent = worker['sent']
    try:
        report = json.loads((directory / f'progress-worker-{worker["index"]}.json').read_text())
        if report['episode_id'] != worker['episode']['episode_id'] or report['pid'] != worker['process'].pid:
            return sent
        updated = report['updated_monotonic']
    except (OSError, ValueError, KeyError, TypeError):
        return sent
    if type(updated) not in (int, float) or not math.isfinite(updated):
        return sent
    return max(sent, min(now, updated))


def summarize(module, records, episodes):
    """Publish valid-policy counts and the requested-case denominator separately."""
    failed = [row for row in records if row.get('infrastructure_error') is not None]
    valid = [row for row in records if row.get('infrastructure_error') is None]
    result = module.summarize(valid)
    counts = totals(valid)
    if any(result.get(name) != counts[name] for name in ('successes', 'trials')):
        raise ValueError('Benchmark summary disagrees with valid policy episode counts')
    if counts['trials'] != len(valid):
        raise ValueError('Resilient sweeps require one trial per evaluation episode')
    requested_groups = Counter(str(row.get('task', row['group'])) for row in episodes)
    failed_groups = Counter(str(row.get('task', row['group'])) for row in failed)
    groups = result.setdefault('groups', {})
    for name, requested in requested_groups.items():
        group = groups.setdefault(name, {'successes': 0, 'trials': 0, 'success_rate': None})
        group['requested_trials'] = requested
        group['infrastructure_errors'] = failed_groups[name]
        group['complete'] = group['trials'] == requested and failed_groups[name] == 0
    suite_finished = len(records) == len(episodes)
    return {
        **result, **counts, 'episodes': len(records), 'requested_episodes': len(episodes),
        'valid_episodes': len(valid), 'infrastructure_errors': len(failed),
        'valid_episode_success_rate': counts['success_rate'],
        'conservative_success_rate': counts['successes'] / len(episodes) if episodes else None,
        'success_rate_denominator': 'valid_policy_trials_excluding_infrastructure_errors',
        'complete': suite_finished and not failed and result.get('complete', True),
        'complete_episodes': suite_finished and not failed and result.get('complete_episodes', True),
        'suite_finished': suite_finished,
        'infrastructure_failures': [
            {'episode_id': row['episode_id'], 'task': row.get('task'), **row['infrastructure_error']}
            for row in failed],
    }


def run(args):
    # Import at use time: the normal runner selects this module only explicitly.
    from .run import EpisodeQueue, _save, load_config, read_records, stop_workers, validate_record, validate_resume
    from .worker import main as worker_main

    retries = getattr(args, 'episode_retries', 2)
    if type(retries) is not int or not 0 <= retries <= 3:
        raise ValueError('--episode_retries must be an integer in [0,3]')
    if len(args.servers) != len(args.render_gpus):
        raise ValueError('--servers and --render_gpus must have the same length')
    if (args.workers_per_server <= 0 or not math.isfinite(args.episode_timeout_s)
            or args.episode_timeout_s <= 0):
        raise ValueError('--workers_per_server and --episode_timeout_s must be finite and positive')
    progress_timeout = getattr(args, 'worker_progress_timeout_s', None)
    if progress_timeout is not None:
        if not math.isfinite(progress_timeout) or progress_timeout <= 0:
            raise ValueError('--worker_progress_timeout_s must be finite and positive')
        directory = os.environ.get('RC_MEASUREMENT_LOCAL_OUTPUT')
        if not directory:
            raise ValueError('--worker_progress_timeout_s requires benchmark progress reporting')
        progress_directory = Path(directory)
    config = load_config(args.config, args.set)
    ctx = mp.get_context('forkserver')
    ctx.set_forkserver_preload([])
    render_locks = {gpu: ctx.Lock() for gpu in {0, *map(int, args.render_gpus)}}
    module = importlib.import_module(config['benchmark'])
    episodes = module.episodes(config)
    if len({episode['episode_id'] for episode in episodes}) != len(episodes):
        raise ValueError('benchmark returned duplicate episode_id values')
    episode_by_id = {episode['episode_id']: episode for episode in episodes}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config_path, records_path = output / 'config.json', output / 'episodes.jsonl'
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError('output contains results for a different config')
    elif records_path.exists():
        raise ValueError('episodes.jsonl exists without config.json; use a new output directory')
    else:
        _save(config_path, config)
    records = read_records(records_path)
    validate_resume(records, episodes, config, config)
    retry_video = getattr(module, 'retry_episode', lambda row: False)
    retry_infrastructure = getattr(args, 'retry_infrastructure_errors', False)
    retained = [row for row in records if not (
        (row.get('infrastructure_error') is not None and retry_infrastructure)
        or (row.get('infrastructure_error') is None and retry_video(row)))]
    if len(retained) != len(records):
        temporary = records_path.with_suffix('.jsonl.tmp')
        temporary.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in retained))
        temporary.replace(records_path)
    records = retained
    infrastructure_path = output / 'infrastructure_errors.jsonl'
    infrastructure_path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records
                                          if row.get('infrastructure_error') is not None))
    done = {row['episode_id'] for row in records}
    queue = EpisodeQueue([episode for episode in episodes if episode['episode_id'] not in done])
    log_directory = output / 'workers'
    log_directory.mkdir(exist_ok=True)
    launch_id = uuid.uuid4().hex
    failures, history, workers = Counter(), {}, []
    unavailable_gpus = set()

    def spawn(index, server, gpu, generation=0):
        host, port = server.rsplit(':', 1)
        parent, child = ctx.Pipe()
        suffix = '' if generation == 0 else f'-restart-{generation}'
        stderr = log_directory / f'{launch_id}-worker-{index}{suffix}.stderr.log'
        process = ctx.Process(target=logged_worker, args=(
            worker_main, str(stderr), child, config['benchmark'], config, index,
            host, int(port), int(gpu), str(output), render_locks), daemon=True)
        try:
            process.start()
        except BaseException:
            parent.close()
            child.close()
            raise
        child.close()
        return {'connection': parent, 'process': process, 'group': None, 'episode': None,
                'index': index, 'stderr': stderr, 'server': server, 'gpu': gpu, 'generation': generation}

    def retire(worker):
        process = worker['process']
        if process.is_alive():
            process.kill()
        process.join(timeout=5)
        worker['connection'].close()
        return not process.is_alive()

    def replacement(worker):
        group = worker['group']
        fresh = spawn(worker['index'], worker['server'], worker['gpu'], worker['generation'] + 1)
        worker.clear()
        worker.update(fresh)
        worker['group'] = group

    try:
        with records_path.open('a', encoding='utf-8') as stream, \
                infrastructure_path.open('a', encoding='utf-8') as error_stream, \
                (output / 'episode_attempts.jsonl').open('a', encoding='utf-8') as attempt_stream:

            def append(record):
                validate_record(record, episode_by_id[record['episode_id']])
                _append(stream, record)
                records.append(record)

            def send(worker, episode):
                worker.update(episode=episode, sent=time.monotonic())
                try:
                    worker['connection'].send(episode)
                except (EOFError, OSError) as error:
                    failed(worker, 'dispatch', f'{type(error).__name__}: {error}')

            def dispatch(worker):
                if worker['gpu'] in unavailable_gpus:
                    queue.release(worker['group'])
                    worker['group'] = None
                    return
                episode = queue.take(worker['group'])
                if episode is not None:
                    worker['group'] = episode['group']
                    send(worker, episode)
                else:
                    worker['episode'] = None

            def failed(worker, kind, reason):
                episode = worker['episode']
                identifier = episode['episode_id']
                process = worker['process']
                if kind not in ('timeout', 'progress_timeout'):
                    process.join(timeout=.2)
                event = {'episode_id': identifier, 'worker': worker['index'], 'pid': process.pid,
                         'kind': kind, 'attempt': failures[identifier] + 1, 'exitcode': process.exitcode,
                         'stderr': str(worker['stderr']), 'error': reason,
                         'stderr_tail': _tail(worker['stderr']), 'unix_time': time.time(),
                         'elapsed_seconds': time.monotonic() - worker['sent'],
                         'launch_id': launch_id, 'render_gpu': worker['gpu']}
                failures[identifier] += 1
                event['worker_reaped'] = retire(worker)
                if not event['worker_reaped']:
                    unavailable_gpus.add(worker['gpu'])
                    print('ROLLOUT_GPU_QUARANTINED', json.dumps({
                        'gpu': worker['gpu'], 'worker': worker['index'], 'pid': process.pid}), flush=True)
                can_replace = worker['gpu'] not in unavailable_gpus
                if not can_replace:
                    queue.release(worker['group'])
                    worker.update(group=None, episode=None)
                history.setdefault(identifier, []).append(event)
                _append(attempt_stream, event)
                if failures[identifier] <= retries:
                    print('EPISODE_INFRASTRUCTURE_RETRY', json.dumps(event), flush=True)
                    if can_replace:
                        replacement(worker)
                        send(worker, episode)
                    else:
                        queue.requeue(episode)
                    return
                failure = {'kind': kind, 'attempts': failures[identifier], 'stderr': event['stderr'],
                           'error': reason, 'exitcode': event['exitcode'], 'history': history[identifier]}
                record = {**episode, 'success': False, 'steps': 0, 'queries': 0,
                          'complete_episode': False, 'terminated': False, 'truncated': False,
                          'reason': 'infrastructure_error', 'episode_error': reason,
                          'error_phase': 'infrastructure', 'infrastructure_error': failure,
                          'worker': worker['index'], 'render_gpu': worker['gpu'], 'seconds': 0.0}
                append(record)
                _append(error_stream, record)
                print('EPISODE_INFRASTRUCTURE_EXHAUSTED', json.dumps({
                    'episode_id': identifier, 'attempts': failures[identifier], 'kind': kind}), flush=True)
                worker['episode'] = None

            # A single worker fault must not prevent others from being dispatched.
            wanted = min(len(queue), args.workers_per_server * len(args.servers))
            for index in range(wanted):
                server_index = index % len(args.servers)
                workers.append(spawn(index, args.servers[server_index], args.render_gpus[server_index]))
            next_progress_check = 0.0
            while True:
                for worker in workers:
                    if not queue:
                        break
                    if worker['episode'] is None and worker['gpu'] not in unavailable_gpus:
                        if worker['connection'].closed:
                            replacement(worker)
                        dispatch(worker)
                if all(worker['episode'] is None for worker in workers):
                    break
                now = time.monotonic()
                check_progress = progress_timeout is not None and now >= next_progress_check
                if check_progress:
                    next_progress_check = now + 5
                for worker in workers:
                    if worker['episode'] is None:
                        continue
                    if now - worker['sent'] > args.episode_timeout_s:
                        failed(worker, 'timeout', f'episode exceeded {args.episode_timeout_s} seconds')
                    elif not worker['process'].is_alive() and not worker['connection'].poll():
                        failed(worker, 'worker_exit', 'worker exited without a final episode record')
                    elif (check_progress and now - worker['sent'] >= progress_timeout
                          and not worker['connection'].poll()
                          and now - _last_worker_progress(progress_directory, worker, now) >= progress_timeout):
                        failed(worker, 'progress_timeout', f'no episode progress for {progress_timeout:g} seconds')
                active = {worker['connection']: worker for worker in workers if worker['episode'] is not None}
                if not active:
                    continue
                for connection in wait(list(active), timeout=.1):
                    worker = active[connection]
                    try:
                        record = connection.recv()
                    except (EOFError, OSError) as error:
                        failed(worker, 'worker_exit', f'pipe closed without record: {error}')
                        continue
                    if not isinstance(record, dict):
                        failed(worker, 'protocol', 'worker record must be a JSON object')
                        continue
                    if 'error' in record:
                        failed(worker, 'worker_error', str(record['error']))
                        continue
                    try:
                        validate_record(record, worker['episode'])
                        if type(record.get('success')) is not bool:
                            raise ValueError('Resilient sweeps require one trial per episode')
                        if record.get('complete_episode') is False or record.get('episode_error'):
                            raise ValueError(record.get('episode_error') or 'worker returned an incomplete episode')
                    except (ValueError, TypeError) as error:
                        failed(worker, 'protocol', str(error))
                        continue
                    append(record)
                    worker['episode'] = None
                    dispatch(worker)
    finally:
        unreaped = [worker for worker in workers
                    if worker['connection'].closed and worker['process'].is_alive()]
        unreaped.extend(stop_workers([worker for worker in workers if not worker['connection'].closed],
                                    kill_seconds=5))
    summary = summarize(module, records, episodes)
    if unavailable_gpus:
        summary['quarantined_gpus'] = sorted(unavailable_gpus)
    if unreaped:
        summary['unreaped_worker_pids'] = sorted(worker['process'].pid for worker in unreaped)
    _save(output / 'summary.json', summary)
    return summary
