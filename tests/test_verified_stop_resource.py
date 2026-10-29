"""Resource monitor geometry and write restrictions; no models or native audio."""
from pathlib import Path
import pytest
from tools import verified_stop_resource as resource


def test_tree_sample_includes_all_owned_descendants_and_excludes_other_owners():
    rows = {10:(1,100,8), 11:(10,101,4), 12:(11,102,2), 20:(1,200,999)}
    assert resource.sample_tree(10, rows=rows, page_size=100) == {'rss_bytes':1400, 'pids':(10,11,12)}
    assert resource.sample_tree(99, rows=rows, page_size=100) is None


def test_unavailable_mnt_is_not_recursively_bound(tmp_path):
    (tmp_path / 'home').mkdir()
    for name in ('mnt','dev','proc','tmp'): (tmp_path/name).mkdir()
    (tmp_path / 'bin').symlink_to('usr/bin')
    args = resource.readonly_mounts(tmp_path)
    assert ['--ro-bind', str(tmp_path/'home'), '/home'] == args[3:6]
    assert args[:3] == ['--symlink','usr/bin','/bin']
    assert str(tmp_path/'mnt') not in args
    assert args[-2:] == ['--tmpfs','/tmp']
    assert '--proc' in args and '--dev' in args


def test_namespace_preserves_argument_boundaries_and_fixes_mask(tmp_path, monkeypatch):
    monkeypatch.setattr(resource, 'readonly_mounts', lambda: [])
    cmd = resource.namespace_command(['/public/python','-c','a; literal $text'], [tmp_path,tmp_path], bwrap='/bin/bwrap', taskset='/bin/taskset')
    assert cmd.count('--bind') == 1
    assert cmd[-6:] == ['/bin/taskset','-c','0,2','/public/python','-c','a; literal $text']
    assert '--unshare-net' in cmd and '--unshare-pid' in cmd


@pytest.mark.parametrize('path', ['/', '/home', '/tmp'])
def test_namespace_refuses_broad_write_bindings(path):
    with pytest.raises(ValueError):
        resource.namespace_command(['/public/python'], [path], bwrap='/bin/bwrap', taskset='/bin/taskset')


def test_namespace_refuses_symlink_write_binding(tmp_path):
    child=tmp_path/'real';child.mkdir();alias=tmp_path/'alias';alias.symlink_to(child,target_is_directory=True)
    with pytest.raises(ValueError):
        resource.namespace_command(['/public/python'], [alias], bwrap='/bin/bwrap', taskset='/bin/taskset')


@pytest.mark.parametrize('timeout,maximum', [(0,resource.RSS_LIMIT),(float('nan'),resource.RSS_LIMIT),(3601,resource.RSS_LIMIT),(10,True),(10,resource.RSS_LIMIT+1)])
def test_bad_budget_refuses_before_process_or_log_creation(tmp_path, timeout, maximum):
    with pytest.raises(ValueError):
        resource.run_worker(['/public/python'],writable_dirs=[],cwd=tmp_path,log_path=tmp_path/'log',timeout_seconds=timeout,max_rss_bytes=maximum)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('mode', ['already_exited','monitor_exception'])
def test_incomplete_monitoring_never_claims_success_and_exception_retains_reap_receipt(tmp_path, monkeypatch, mode):
    import json
    class Process:
        def __init__(self): self.returncode=0 if mode=='already_exited' else None
        def poll(self): return self.returncode
        def wait(self, timeout): return self.returncode
    process=Process();reaped=[]
    monkeypatch.setattr(resource.os, 'sched_getaffinity', lambda _pid: {0,2})
    monkeypatch.setattr(resource, 'namespace_command', lambda *_: ['fixed-public-worker'])
    monkeypatch.setattr(resource.subprocess, 'Popen', lambda *a,**kw: process)
    def fail(_pid): raise RuntimeError('PRIVATE_EXCEPTION_MUST_NOT_ESCAPE')
    monkeypatch.setattr(resource, 'sample_tree', fail)
    def reap(child):
        child.returncode=-9;reaped.append(True);return -9
    monkeypatch.setattr(resource, '_terminate_owned_group', reap)
    receipt=resource.run_worker(['fixed'],writable_dirs=[],cwd=tmp_path,log_path=tmp_path/'private.log')
    assert receipt['status']=='failed' and receipt['process_reaped'] is True
    if mode=='already_exited':
        assert receipt['failure']=='CPU_worker_monitor_coverage_incomplete' and reaped==[]
    else:
        assert receipt['failure']=='CPU_worker_monitor_failure' and reaped==[True]
    assert 'PRIVATE_EXCEPTION' not in json.dumps(receipt)
