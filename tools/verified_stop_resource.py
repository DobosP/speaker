"""Bounded local CPU worker launcher; no model loading or implicit experiment.

RSS is a sampled process-tree bound, not an address-space limit. Only a fresh
owned process group may be terminated. The child separately attests its model,
namespace, source, assets and corpus; this parent never prints child output.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

CPU_MASK = frozenset({0, 2})
RSS_LIMIT = 4 * 1024**3
ENV = {
    'PATH': os.defpath, 'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8',
    'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONHASHSEED': '0',
    'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
    'NUMEXPR_NUM_THREADS': '1', 'SPEAKER_TEST_LOG': '0', 'SPEAKER_LIVE': '0',
    'SPEAKER_NO_LOCAL_CONFIG': '1', 'CUDA_VISIBLE_DEVICES': '', 'CUDA_CACHE_DISABLE': '1',
    'GIT_CONFIG_NOSYSTEM': '1', 'GIT_CONFIG_GLOBAL': '/dev/null', 'GIT_OPTIONAL_LOCKS': '0',
    'GIT_CONFIG_COUNT': '1', 'GIT_CONFIG_KEY_0': 'core.fsmonitor', 'GIT_CONFIG_VALUE_0': 'false',
}


def readonly_mounts(root=Path('/')):
    """Bind top-level entries separately; the host has an unavailable /mnt mount."""
    values = []
    for path in sorted(Path(root).iterdir()):
        if path.name in {'mnt', 'dev', 'proc', 'tmp'}:
            continue
        if path.is_symlink():
            values.extend(('--symlink', os.readlink(path), '/' + path.name))
        else:
            values.extend(('--ro-bind', str(path), '/' + path.name))
    return values + ['--dir', '/mnt', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp']


def namespace_command(command, writable_dirs, *, bwrap=None, taskset=None, prlimit=None):
    if not command or any(type(value) is not str or not value or '\x00' in value for value in command):
        raise ValueError('invalid_CPU_worker_command')
    bwrap = bwrap or shutil.which('bwrap')
    taskset = taskset or shutil.which('taskset')
    prlimit = prlimit or shutil.which('prlimit')
    if not bwrap or not taskset or not prlimit:
        raise RuntimeError('CPU_worker_isolation_unavailable')
    bindings = []
    seen = set()
    for value in writable_dirs:
        path = Path(value).absolute()
        if path in seen:
            continue
        if (not path.is_dir() or path.resolve(strict=True) != path
            or path in {Path('/'), Path('/home'), Path('/tmp')}
            or len(path.parts) < 4):
            raise ValueError('invalid_CPU_worker_write_binding')
        seen.add(path)
        bindings.extend(('--bind', str(path), str(path)))
    return [bwrap, '--unshare-user', '--unshare-net', '--unshare-pid', '--die-with-parent',
            *readonly_mounts(), *bindings, '--', prlimit, '--core=0', '--', taskset, '-c', '0,2', *command]


def _tree_rows(pid, proc_root=Path('/proc')):
    """Read only the owned tree, including children forked by worker threads."""
    rows, pending = {}, [pid]
    while pending:
        child = pending.pop()
        if child in rows:
            continue
        if len(rows) >= 512:
            raise RuntimeError('CPU_worker_process_tree_limit')
        path = proc_root / str(child)
        try:
            # comm can contain spaces or ')'; the final parenthesis ends it.
            fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            row = (int(fields[1]), int(fields[19]), int(fields[21]))
            threads = tuple((path / 'task').iterdir())
        except (OSError, ValueError, IndexError):
            continue
        rows[child] = row
        for thread in threads:
            try:
                pending.extend(int(value) for value in (thread / 'children').read_text().split())
            except (OSError, ValueError):
                continue  # An exited thread cannot keep an entered model alive.
    return rows


def sample_tree(pid, *, rows=None, page_size=None):
    rows = _tree_rows(pid) if rows is None else rows
    if pid not in rows:
        return None
    children = {}
    for child, (parent, _started, _rss) in rows.items():
        children.setdefault(parent, []).append(child)
    pending, owned = [pid], set()
    while pending:
        child = pending.pop()
        if child in owned:
            continue
        owned.add(child)
        pending.extend(children.get(child, ()))
    page_size = os.sysconf('SC_PAGE_SIZE') if page_size is None else page_size
    return {'rss_bytes': sum(max(0, rows[child][2]) for child in owned) * page_size,
            'pids': tuple(sorted(owned))}


def _affinity_current(pids):
    observed, failures = 0, 0
    for pid in pids:
        try:
            threads = tuple((Path('/proc') / str(pid) / 'task').iterdir())
        except FileNotFoundError:
            continue
        for thread in threads:
            try:
                allowed = os.sched_getaffinity(int(thread.name))
            except ProcessLookupError:
                continue
            observed += 1
            if not allowed or not set(allowed) <= CPU_MASK:
                failures += 1
    return observed, failures


def _terminate_owned_group(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return process.wait(timeout=10)


def run_worker(command, *, writable_dirs, cwd, log_path, timeout_seconds=1200,
               max_rss_bytes=RSS_LIMIT):
    """Run one child; return compact evidence even on bounded worker failure."""
    if (type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds <= 3600
        or type(max_rss_bytes) is not int or not 0 < max_rss_bytes <= RSS_LIMIT):
        raise ValueError('invalid_CPU_worker_budget')
    if not CPU_MASK <= set(os.sched_getaffinity(0)):
        raise RuntimeError('fixed_CPU_mask_unavailable')
    wrapped = namespace_command(list(command), writable_dirs)
    log_path = Path(log_path)
    started = time.monotonic()
    peak = samples = unknown = affinity_samples = affinity_failures = 0
    max_interval = 0.
    previous = started
    failure = ''
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
    with os.fdopen(os.open(log_path, flags, 0o600), 'wb') as output:
        process = subprocess.Popen(wrapped, cwd=str(cwd), env=dict(ENV),
            stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
            start_new_session=True)
        try:
            # bwrap/taskset must establish the child mask before it is checked.
            # Only wrapper PIDs can exist before the exec'd interpreter appears.
            while process.poll() is None:
                now = time.monotonic()
                max_interval = max(max_interval, now - previous)
                previous = now
                if now - started > timeout_seconds:
                    failure = 'CPU_worker_wall_limit'; break
                tree = sample_tree(process.pid)
                if tree is None:
                    if process.poll() is None:
                        unknown += 1
                else:
                    samples += 1
                    peak = max(peak, tree['rss_bytes'])
                    if peak > max_rss_bytes:
                        failure = 'CPU_worker_tree_RSS_limit'; break
                    # Only the short-lived isolation/affinity wrappers inherit
                    # the parent's wider mask. All actual worker processes and
                    # their native threads must stay in the fixed CPU envelope.
                    pids = []
                    for pid in tree['pids']:
                        try:
                            executable = os.readlink(f'/proc/{pid}/exe')
                        except (FileNotFoundError, PermissionError):
                            continue
                        if Path(executable).name not in {'bwrap', 'taskset', 'prlimit'}:
                            pids.append(pid)
                    count, bad = _affinity_current(pids)
                    affinity_samples += count; affinity_failures += bad
                    if bad:
                        failure = 'CPU_worker_affinity_widened'; break
                time.sleep(.02)
            if failure:
                returncode = _terminate_owned_group(process)
            else:
                returncode = process.wait(timeout=10)
        except BaseException:
            failure = 'CPU_worker_monitor_failure'
            try:
                returncode = _terminate_owned_group(process)
            except BaseException:
                failure = 'CPU_worker_reap_failure'
                returncode = process.poll()
    if not failure and (samples < 2 or affinity_samples < 1 or unknown or max_interval > 1.0):
        failure = 'CPU_worker_monitor_coverage_incomplete'
    return {'status': 'complete' if not failure and returncode == 0 else 'failed',
            'failure': failure or ('' if returncode == 0 else 'CPU_worker_nonzero'),
            'child_returncode': returncode, 'process_reaped': process.poll() is not None,
            'max_sampled_tree_RSS_bytes': peak, 'RSS_samples': samples,
            'unknown_root_samples': unknown, 'thread_affinity_samples': affinity_samples,
            'thread_affinity_failures': affinity_failures, 'CPU_mask': sorted(CPU_MASK),
            'maximum_sample_interval_seconds': max_interval,
            'wall_seconds': time.monotonic() - started,
            'parent_network_namespace_inode': os.stat('/proc/self/ns/net').st_ino,
            'no_child_output_printed': True}
