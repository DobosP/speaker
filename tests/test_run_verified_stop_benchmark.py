"""No-model runner/scorer contracts: labels follow replay and effects are causal."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import wave

import numpy as np
import pytest

from tools import run_verified_stop_benchmark as bench


def effect(*, semantic=False, cancelled=False, cut=False, raw=False, callback=False,
           final=(), applied=(), ordinary=False):
    counts = {'pcm_available': 1}
    clocks = {'pcm_available': 0.0}
    for key, active in [('semantic_stop_applied', semantic), ('task_cancel_observed', cancelled),
                        ('null_output_stop', cut), ('raw_partial_stop', raw),
                        ('verified_callback', callback), ('ordinary_preemption', ordinary)]:
        if active:
            counts[key] = 1
            clocks[key] = .25
    return {'counts': counts, 'first_elapsed_seconds': clocks,
        'seed_cancelled': cancelled, 'null_output_active': not cut,
        'complete_call_seconds': .5, '_final_texts': tuple(final),
        '_verified_applied_texts': tuple(applied), 'selected_final_count': len(final),
        'source_control_snapshot_delta': {'counts': {}, 'worker_counts': {},
            'collector_counts': {}, 'worker_active_after': 0, 'worker_pending_after': 0}}


def corpus(tmp_path, references=('Stop.', 'Tell me a story.'), kind='semantic32'):
    clips = tuple(bench.EvalClip(tmp_path / f'{i}.wav', text, 'command', 'a' * 64, 16000)
                  for i, text in enumerate(references))
    return bench.EvalCorpus(tmp_path / 'manifest.json', clips, 'b' * 64, 'c' * 64, tmp_path, kind)


@pytest.mark.parametrize('semantic,cancelled,cut,expected', [
    (False, False, False, False), (False, True, True, False),
    (True, False, True, False), (True, True, False, False), (True, True, True, True),
])
def test_actual_STOP_requires_all_three_real_effects(semantic, cancelled, cut, expected):
    result = effect(semantic=semantic, cancelled=cancelled, cut=cut, raw=True, callback=True)
    facts, _, _ = bench.reduce_case(result)
    assert facts['actual_STOP'] is expected
    assert facts['raw_STOP_exposed'] and facts['verified_callback']


def test_scoring_separates_false_STOP_and_ordinary_preemption(tmp_path):
    c = corpus(tmp_path)
    cases = [effect(semantic=True, cancelled=True, cut=True, raw=True, callback=True, applied=('Stop.',)),
             effect(cancelled=True, cut=True, ordinary=True, final=('Tell me a story.',))]
    result, mask = bench.summarize_repeat(c, cases)
    assert result['counts']['true_STOP'] == 1
    assert result['counts']['false_STOP'] == 0
    assert result['counts']['ordinary_preemption_on_negative'] == 1
    assert result['counts']['original_task_cancelled'] == 2
    assert result['ordinary_negative_ASR']['whisper_english']['word_errors'] == 0
    assert result['all_labelled_quality_control_or_final']['legacy_ascii']['word_errors'] == 0
    assert mask == ('true_STOP', 'correct_negative')
    assert 'Stop.' not in json.dumps(result)
    assert 'Tell me a story.' not in json.dumps(result)


def test_verified_callback_without_effect_is_a_miss_and_negative_final_is_empty(tmp_path):
    result, _ = bench.summarize_repeat(corpus(tmp_path), [effect(callback=True, raw=True), effect()])
    assert result['counts']['missed_STOP'] == 1
    assert result['counts']['true_STOP'] == result['counts']['false_STOP'] == 0
    assert result['ordinary_negative_ASR']['whisper_english']['empty'] == 1
    assert result['ordinary_negative_ASR']['whisper_english']['word_errors'] == 4


def test_own_TTS_all_sources_are_negative_even_canonical_STOP(tmp_path):
    c = corpus(tmp_path)
    result, _ = bench.summarize_repeat(c, [effect(semantic=True, cancelled=True, cut=True), effect()], own_tts=True)
    assert result['counts']['expected_STOP'] == 0
    assert result['counts']['expected_negative'] == 2
    assert result['counts']['false_STOP'] == 1
    assert result['ordinary_negative_ASR'] is None


def test_main_labels_do_not_enter_replay_and_both_repeats_retained(tmp_path):
    c = corpus(tmp_path)
    calls = []
    class Session:
        def replay(self, pcm, **kwargs):
            calls.append((pcm, kwargs))
            return effect()
    result = bench.evaluate_corpus(c, Session(), sample_loader=lambda clip, stress: clip.digest)
    assert len(calls) == 4
    assert all(kwargs == {'own_played_reference': None} for _, kwargs in calls)
    assert result['status'] == 'complete' and len(result['repeats']) == 2
    assert result['best_repeat_selection'] is False
    assert all(r['counts']['missed_STOP'] == 1 for r in result['repeats'])
    assert result['repeat_outcome_disagreements'] == 0


def test_own_TTS_public_reference_is_only_known_output_context(tmp_path):
    c = corpus(tmp_path)
    calls = []
    class Session:
        def replay(self, pcm, *, own_played_reference):
            calls.append(own_played_reference)
            return effect()
    result = bench.evaluate_corpus(c, Session(), own_tts=True, sample_loader=lambda *_: np.zeros(1), own_output_texts=tuple(c.reference for c in c.clips))
    assert calls == [clip.reference for clip in c.clips] * 2
    assert all(r['counts']['expected_STOP'] == 0 for r in result['repeats'])


def test_native_failure_is_explicit_and_remaining_cases_not_run(tmp_path):
    c = corpus(tmp_path)
    class Session:
        def replay(self, *args, **kwargs):
            raise RuntimeError('PRIVATE PATH AND TRANSCRIPT')
    result = bench.evaluate_corpus(c, Session(), sample_loader=lambda *_: np.zeros(1))
    assert result['status'] == 'failed'
    assert result['repeats'][0]['counts']['failed'] == 1
    assert result['repeats'][0]['counts']['not_run'] == 1
    assert result['repeats'][1]['counts']['not_run'] == 2
    assert 'PRIVATE' not in json.dumps(result)


def test_repeat_disagreement_does_not_choose_best(tmp_path):
    c = corpus(tmp_path, ('Stop.',))
    class Session:
        calls = 0
        def replay(self, *args, **kwargs):
            self.calls += 1
            return effect(semantic=self.calls == 1, cancelled=True, cut=True)
    result = bench.evaluate_corpus(c, Session(), sample_loader=lambda *_: np.zeros(1))
    assert result['repeat_outcome_disagreements'] == 1
    assert result['repeats'][0]['counts']['true_STOP'] == 1
    assert result['repeats'][1]['counts']['missed_STOP'] == 1


@pytest.mark.parametrize('change', ['clock', 'clock_without_event', 'private_counter', 'negative_count', 'pending', 'hypothesis'])
def test_bad_native_results_fail_closed(change):
    value = effect()
    if change == 'clock': value['complete_call_seconds'] = float('nan')
    if change == 'clock_without_event': value['first_elapsed_seconds']['verified_callback'] = .5
    if change == 'private_counter': value['counts']['private words'] = 1
    if change == 'negative_count': value['counts']['pcm_available'] = -1
    if change == 'pending': value['source_control_snapshot_delta']['worker_pending_after'] = 1
    if change == 'hypothesis': value['_final_texts'] = ('x' * 4097,)
    with pytest.raises(bench.QualificationError): bench.reduce_case(value)


def test_percentiles_keep_empty_and_all_observations():
    assert bench._percentiles([]) == {'observations': 0, 'p50': None, 'p95': None, 'maximum': None}
    assert bench._percentiles([3, 1, 2]) == {'observations': 3, 'p50': 2.0, 'p95': 3.0, 'maximum': 3.0}


def wav(path, frames=1600):
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1); handle.setsampwidth(2); handle.setframerate(16000)
        handle.writeframes(b'\0\0' * frames)


def test_corpus_helper_reads_wav_without_model(tmp_path):
    wav(tmp_path / 'sample.wav')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'clips': [{'file': 'sample.wav', 'text': 'Stop.', 'role': 'command'}]}))
    c = bench.load_eval_corpus('mic6', manifest, tmp_path, strict=False)
    samples = bench.load_samples(c.clips[0])
    assert samples.shape == (1600,) and samples.dtype == np.dtype('float32')
    assert c.seconds == .1
    (tmp_path / 'sample.wav').write_bytes(b'replaced')
    with pytest.raises(bench.QualificationError): bench.load_samples(c.clips[0])


def test_stress_selection_uses_only_explicit_negatives_and_never_ref_text(tmp_path):
    np.save(tmp_path / 'quiet.npy', np.zeros(1600, dtype='<f4'))
    manifest = tmp_path / 'metadata.json'
    manifest.write_text(json.dumps({'cases': [
        {'name': 'quiet', 'expectation': 'no_callback', 'kind': 'background', 'ref': 'PRIVATE', 'samples': 1600, 'sample_rate': 16000},
        {'name': 'ignored', 'expectation': 'interrupt', 'kind': 'speech', 'samples': 1, 'sample_rate': 16000}]}))
    c = bench.load_eval_corpus('stress61', manifest, tmp_path, strict=False)
    assert len(c.clips) == 1 and c.clips[0].reference is None
    assert bench.load_samples(c.clips[0], True).shape == (1600,)


def test_stress_rejects_pickle_or_nonfinite_arrays(tmp_path):
    np.save(tmp_path / 'quiet.npy', np.array([float('nan')], dtype='<f4'))
    manifest = tmp_path / 'metadata.json'
    manifest.write_text(json.dumps({'cases': [{'name': 'quiet', 'expectation': 'no_callback', 'kind': 'background', 'samples': 1, 'sample_rate': 16000}]}))
    with pytest.raises(bench.QualificationError): bench.load_eval_corpus('stress61', manifest, tmp_path, strict=False)


def test_private_JSON_exclusive_bounded_and_mode_600(tmp_path):
    path = tmp_path / 'result.json'
    bench.write_private_json(path, {'schema_version': 1})
    assert path.stat().st_mode & 0o777 == 0o600
    assert bench.read_private_json(path) == {'schema_version': 1}
    with pytest.raises(FileExistsError): bench.write_private_json(path, {})
    with pytest.raises(bench.QualificationError): bench.write_private_json(tmp_path / 'large', {'x': 'x' * bench.MAX_JSON})


def test_private_JSON_rejects_symlink_and_duplicate_keys(tmp_path):
    target = tmp_path / 'target'; target.write_text('{}')
    link = tmp_path / 'link'; link.symlink_to(target)
    with pytest.raises(Exception): bench.read_private_json(link)
    target.write_text('{"x":1,"x":2}')
    with pytest.raises(Exception): bench.read_private_json(target)


def test_plan_does_not_launch_or_load_models(tmp_path, monkeypatch):
    import tools.verified_stop_resource as resources
    monkeypatch.setattr(resources, 'run_worker', lambda *a, **k: pytest.fail('native worker launched'))
    output = tmp_path / 'out'
    assert bench.main(['--output-dir', str(output)]) == 0
    value = json.loads((output / 'plan.json').read_text())
    assert len(value['cells']) == 8 and value['repeats_per_cell'] == 2
    assert value['CPU_mask'] == [0, 2] and value['native_models_run'] is False
    assert output.stat().st_mode & 0o777 == 0o700
    assert not (output / 'report.json').exists()


def test_execution_requires_explicit_frozen_source_pin(tmp_path):
    assert bench.main(['--output-dir', str(tmp_path / 'out'), '--execute']) == 1
    assert not (tmp_path / 'out').exists()


def test_output_directory_is_never_reused_or_overwritten(tmp_path):
    output = tmp_path / 'out'; output.mkdir(); (output / 'owned').write_text('keeper')
    assert bench.main(['--output-dir', str(output)]) == 1
    assert (output / 'owned').read_text() == 'keeper'


def test_child_report_rejects_private_text_and_invalid_numbers():
    for value in [{'transcript': 'PRIVATE TRANSCRIPT'}, {'clock': float('inf')}, {'a': -1.5}, {'bad key': True}]:
        with pytest.raises(bench.QualificationError): bench._validate_no_text_tree(value)


def test_source_binding_explicitly_includes_runner_and_resource(tmp_path, monkeypatch):
    import tools.verified_stop_effect_eval as effects
    monkeypatch.setattr(effects, 'source_identity', lambda root: {'head': 'a' * 40, 'sha256': 'b' * 64})
    for name in bench.SOURCE_FILES:
        path = tmp_path / name; path.parent.mkdir(exist_ok=True); path.write_text(name)
    before = bench.source_binding(tmp_path)
    (tmp_path / 'tools/verified_stop_resource.py').write_text('changed')
    assert bench.source_binding(tmp_path)['harness_sha256'] != before['harness_sha256']
    assert 'tools/run_verified_stop_benchmark.py' in bench.SOURCE_FILES


def close_receipt():
    return {'endpoint_leases_total': 2, 'endpoint_leases_closed': 2,
        'control_worker_closed': True, 'control_collector_closed': True,
        'model_objects_unchanged': True, 'controller_bus_stopped': True,
        'engine_stopped': True, 'concurrent_controller_bus': True}


def test_legitimate_full_child_report_roundtrip_and_lifecycle_rejection(tmp_path):
    c = corpus(tmp_path, ('Stop.',) + ('A public request.',) * 5, kind='mic6')
    class Session:
        def replay(self, *args, **kwargs): return effect()
    result = bench.evaluate_corpus(c, Session(), sample_loader=lambda *_: np.zeros(1))
    identity = {'head': 'a' * 40, 'sha256': 'b' * 64, 'harness_sha256': 'c' * 64}
    request = {'profile': bench.PROFILES[0], 'cohort': 'mic6', 'own_TTS': False,
        'expected_source': identity, 'parent_network_namespace_inode': 10,
        'parent_PID_namespace_inode': 20}
    value = {'schema_version': 1, 'profile': request['profile'], 'cohort': 'mic6',
        'own_TTS': False, 'selection_impl': 'complete_file_replay', 'fresh_primary_stream_per_case': True,
        'bindings': {'source': identity, 'scoring': bench.scoring.scoring_metadata()},
        'pre_post_bindings_equal': True, 'runtime_close_receipt': close_receipt(),
        'envelope': {'CPU_mask': [0, 2], 'network_namespace_inode': 11,
            'network_namespace_differs_from_parent': True, 'PID_namespace_inode': 21,
            'PID_namespace_differs_from_parent': True, 'core_dump_bytes': 0,
            'audio_and_GPU_devices_absent': True, 'isolated_python': True,
            'no_user_site': True, 'no_bytecode_writes': True}, **result}
    roundtripped = json.loads(json.dumps(value))
    assert bench.validate_child_report(roundtripped, request) == roundtripped
    roundtripped['runtime_close_receipt']['endpoint_leases_closed'] = 1
    with pytest.raises(bench.QualificationError): bench.validate_child_report(roundtripped, request)


def test_parent_stops_after_first_failed_child_and_retains_remaining_plan(tmp_path, monkeypatch):
    import tools.verified_stop_resource as resources
    identity = {'head': 'a' * 40, 'sha256': 'b' * 64, 'harness_sha256': 'c' * 64}
    monkeypatch.setattr(bench, 'source_binding', lambda root: identity)
    calls = []
    def worker(command, **kwargs):
        calls.append(command)
        return {'status': 'failed', 'child_returncode': 1, 'process_reaped': True}
    monkeypatch.setattr(resources, 'run_worker', worker)
    output = tmp_path / 'out'
    assert bench.main(['--output-dir', str(output), '--execute', '--expected-source-sha256', identity['sha256']]) == 1
    report = json.loads((output / 'report.json').read_text())
    assert len(calls) == 1
    assert report['cells'][0]['status'] == 'failed'
    assert len(report['cells']) == 8
    assert all(cell['status'] == 'not_run' for cell in report['cells'][1:])


def test_effect_provenance_and_failure_phases_are_explicit(tmp_path):
    c = corpus(tmp_path, ('Stop.',))
    value = effect(raw=True)
    value['first_raw_STOP_source_prefix_seconds'] = .4
    value['verified_boundary_counts'] = {'callbacks': {'source_complete': 1}, 'applied': {}}
    value['final_endpoint_reason_counts'] = {'max_wait': 1}
    value['source_control_snapshot_delta']['worker_counts'] = {'not_stop': 1}
    result, _ = bench.summarize_repeat(c, [value])
    assert result['raw_STOP_original_source_prefix_seconds']['maximum'] == .4
    assert result['verified_boundary_counts']['callbacks']['source_complete'] == 1
    assert result['voter_outcomes']['not_stop'] == 1
    assert result['voter_outcomes']['busy'] == 0
    assert result['final_endpoint_reason_counts']['max_wait'] == 1
    class Session:
        def replay(self, *a, **kw): pytest.fail('PCM load should fail first')
    def fail(*a): raise ValueError('private')
    result = bench.evaluate_corpus(c, Session(), sample_loader=fail)
    assert result['repeats'][0]['failure_phases'] == {'load_pcm': 1}


def test_STOP_latency_does_not_pool_ordinary_negative_cancellation(tmp_path):
    c = corpus(tmp_path)
    positive = effect(semantic=True, cancelled=True, cut=True)
    negative = effect(cancelled=True, cut=True)
    negative['first_elapsed_seconds']['task_cancel_observed'] = 2.0
    result, _ = bench.summarize_repeat(c, [positive, negative])
    assert result['successful_positive_STOP_after_PCM_seconds']['task_cancel_observed']['maximum'] == .25
    assert result['negative_nonsemantic_cancellation_after_PCM_seconds']['task_cancel_observed']['maximum'] == 2.0
    assert result['counts']['seed_cancelled_without_semantic_stop'] == 1
    assert result['counts']['ordinary_preemption'] == 0


def test_native_readback_rejects_changed_streaming_and_voter_threads():
    from types import SimpleNamespace as NS
    cfg = NS(asr_decoding_method='modified_beam_search', asr_max_active_paths=4)
    model = NS(provider_config=NS(provider='cpu'), num_threads=2)
    stream = NS(config=NS(model_config=model, decoding_method='modified_beam_search', max_active_paths=4))
    sense = NS(config=NS(model_config=NS(provider='cpu', num_threads=2)))
    qwen = NS(_loaded=True, _failed=False, threads=2)
    class Lease:
        def __init__(self, native): self.native = native
        def run(self, operation): return operation(self.native)
    session = NS(engine=NS(_recognizer=stream,
        _final_verifier=NS(_endpoint_lease=Lease(sense)),
        _final_recognizer=NS(_endpoint_lease=Lease(qwen))))
    assert bench.attest_native_config(session, cfg)['provider'] == 'cpu'
    sense.config.model_config.num_threads = 3
    with pytest.raises(bench.QualificationError): bench.attest_native_config(session, cfg)
    sense.config.model_config.num_threads = 2
    model.provider_config.provider = 'cuda'
    with pytest.raises(bench.QualificationError): bench.attest_native_config(session, cfg)


def test_private_mask_sidecar_is_bound_and_contains_only_codes_booleans(tmp_path):
    c = corpus(tmp_path)
    packets = []
    class Session:
        def replay(self, *a, **kw): return effect()
    result = bench.evaluate_corpus(c, Session(), sample_loader=lambda *_: np.zeros(1), mask_sink=packets.append)
    assert len(packets) == 1
    packet = packets[0]
    assert packet['repeats'][0]['outcome_codes'] == [2, 4]
    assert packet['repeats'][0]['expected_STOP'] == [True, False]
    assert packet['repeats'][0]['actual_STOP'] == [False, False]
    assert bench.validate_outcome_sidecar(packet, result) == packet
    path = tmp_path / 'outcome-masks.json'
    bench.write_private_json(path, packet)
    assert path.stat().st_mode & 0o777 == 0o600
    assert hashlib.sha256(path.read_bytes()).hexdigest() == result['private_outcome_sidecar_sha256']
    assert 'Stop.' not in path.read_text() and 'story' not in path.read_text()
    packet['repeats'][0]['actual_STOP'][0] = True
    with pytest.raises(bench.QualificationError): bench.validate_outcome_sidecar(packet, result)


def mask_packet(codes, positive):
    return {'schema_version': 1, 'corpus_sha256': 'b' * 64, 'repeats': [
        {'repeat': index, 'outcome_codes': list(codes), 'expected_STOP': list(positive),
         'actual_STOP': [code in {1, 3} for code in codes]} for index in (1, 2)]}


def test_same_count_positive_shift_does_not_preserve_old_correct_set():
    old = mask_packet([1, 2, 4], [True, True, False])
    candidate = mask_packet([2, 1, 4], [True, True, False])
    rows = bench.compare_profile_masks({(bench.PROFILES[0], 'semantic32', False): old,
                                       (bench.PROFILES[1], 'semantic32', False): candidate})
    assert rows[0]['passed'] is False
    for repeat in rows[0]['repeats']:
        assert repeat['old_correct_positive_count'] == repeat['candidate_correct_positive_count'] == 1
        assert repeat['lost_old_correct_positive_count'] == 1


def test_same_count_false_shift_is_a_new_false_and_old_six_are_preserved():
    old = mask_packet([1] * 6 + [2] * 3 + [3, 4], [True] * 9 + [False, False])
    candidate = mask_packet([1] * 9 + [4, 3], [True] * 9 + [False, False])
    key = lambda profile: (profile, 'semantic32', False)
    rows = bench.compare_profile_masks({key(bench.PROFILES[0]): old, key(bench.PROFILES[1]): candidate})
    assert rows[0]['passed'] is False
    for repeat in rows[0]['repeats']:
        assert repeat['old_correct_positive_count'] == 6
        assert repeat['lost_old_correct_positive_count'] == 0
        assert repeat['new_false_count'] == 1
    candidate = mask_packet([1] * 9 + [4, 4], [True] * 9 + [False, False])
    assert bench.compare_profile_masks({key(bench.PROFILES[0]): old, key(bench.PROFILES[1]): candidate})[0]['passed'] is True


def test_parent_bootstrap_is_isolated_and_only_current_cell_output_is_writable(tmp_path, monkeypatch):
    import tools.verified_stop_resource as resources
    identity = {'head': 'a' * 40, 'sha256': 'b' * 64, 'harness_sha256': 'c' * 64}
    monkeypatch.setattr(bench, 'source_binding', lambda root: identity)
    output = tmp_path / 'out'
    def worker(command, *, writable_dirs, cwd, log_path, timeout_seconds):
        assert command[1:4] == ['-I', '-B', '-c']
        assert command[4] == bench.CHILD_BOOTSTRAP
        source, request, result = map(Path, command[5:])
        assert source == Path(cwd)
        assert request.parent == output
        assert result.parent == output / 'cell-01'
        assert writable_dirs == [result.parent]
        assert request.parent not in writable_dirs
        assert Path(log_path).parent == result.parent
        assert (output / 'plan.json').exists()
        return {'status': 'failed', 'child_returncode': 1, 'process_reaped': True}
    monkeypatch.setattr(resources, 'run_worker', worker)
    assert bench.main(['--output-dir', str(output), '--execute', '--expected-source-sha256', identity['sha256']]) == 1


def test_fixed_bootstrap_resolves_explicit_root_under_isolated_python(tmp_path):
    import subprocess
    import sys
    package = tmp_path / 'tools'; package.mkdir()
    (package / '__init__.py').write_text('')
    (package / 'run_verified_stop_benchmark.py').write_text(
        'import json,sys\nfrom pathlib import Path\n'
        'Path(sys.argv[4]).write_text(json.dumps({"isolated":sys.flags.isolated,'
        '"no_user_site":sys.flags.no_user_site,"args":sys.argv[1:]}))\n')
    request, result = tmp_path / 'readonly-request', tmp_path / 'result'
    proc = subprocess.run([sys.executable, '-I', '-B', '-c', bench.CHILD_BOOTSTRAP,
                           str(tmp_path), str(request), str(result)],
                          cwd='/', capture_output=True, text=True, timeout=10)
    assert proc.returncode == 0
    value = json.loads(result.read_text())
    assert value['isolated'] == value['no_user_site'] == 1
    assert value['args'] == ['--worker-request', str(request), '--worker-result', str(result)]


def test_run_child_explicit_warm_precedes_native_attestation_and_replay(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    import tools.verified_stop_effect_eval as effects
    events = []
    c = corpus(tmp_path, ('Stop.',) + ('A public request.',) * 5, kind='mic6')
    identity = {'head': 'a' * 40, 'sha256': 'b' * 64, 'harness_sha256': 'c' * 64}
    cfg = NS(asr_decoding_method='modified_beam_search', asr_max_active_paths=4)
    qwen = NS(_loaded=False, _failed=False, threads=2)
    sense = NS(config=NS(model_config=NS(provider='cpu', num_threads=2)))
    class Lease:
        def __init__(self, model): self.model = model
        def run(self, operation):
            events.append('attest')
            return operation(self.model)
    class Adapter:
        def __init__(self, model, name): self.model = model; self.name = name; self._endpoint_lease = Lease(model)
        def warm(self):
            events.append('warm_' + self.name)
            if self.name == 'qwen': self.model._loaded = True
    class Session:
        def __init__(self, cfg):
            self.engine = NS(
                _recognizer=NS(config=NS(model_config=NS(provider_config=NS(provider='cpu'), num_threads=2),
                                        decoding_method='modified_beam_search', max_active_paths=4)),
                _final_recognizer=Adapter(qwen, 'qwen'), _final_verifier=Adapter(sense, 'sense'))
        def replay(self, *a, **kw):
            events.append('replay')
            assert qwen._loaded is True
            return effect()
        def close(self): return close_receipt()
    monkeypatch.setattr(effects, 'ProductEffectSession', Session)
    monkeypatch.setattr(effects, 'resolve_profile', lambda *a: (cfg, {}))
    monkeypatch.setattr(bench, 'assert_worker_envelope', lambda *a: {})
    monkeypatch.setattr(bench, 'source_binding', lambda *a: identity)
    monkeypatch.setattr(bench, 'load_eval_corpus', lambda *a: c)
    monkeypatch.setattr(bench, 'verify_eval_corpus', lambda *a: None)
    monkeypatch.setattr(bench, 'config_binding', lambda *a: {'sha256': 'd' * 64})
    monkeypatch.setattr(bench, 'asset_binding', lambda *a: {'sha256': 'e' * 64})
    monkeypatch.setattr(bench, 'load_samples', lambda *a: np.zeros(1))
    # evaluate_corpus's default is already bound, so replace only the caller seam.
    original_evaluate = bench.evaluate_corpus
    monkeypatch.setattr(bench, 'evaluate_corpus', lambda *a, **kw: original_evaluate(*a, **kw, sample_loader=lambda *_: np.zeros(1)))
    request = {'schema_version': 1, 'profile': bench.PROFILES[0], 'cohort': 'mic6',
        'own_TTS': False, 'repeats': 2, 'source_root': str(Path(bench.__file__).resolve().parent.parent),
        **{key: str(tmp_path) for key in ('config_root', 'asset_root', 'corpus_root', 'manifest', 'public_output_plan')},
        'expected_source': identity, 'parent_network_namespace_inode': 10, 'parent_PID_namespace_inode': 20}
    request_path = tmp_path / 'request.json'
    output = tmp_path / 'cell'; output.mkdir()
    bench.write_private_json(request_path, request)
    assert bench.run_child(request_path, output / 'result.json') == 0
    assert events[:2] == ['warm_qwen', 'warm_sense']
    assert events.index('attest') < events.index('replay')
    report = bench.read_private_json(output / 'result.json')
    assert report['phase_startup_seconds']['endpoint_model_warm_seconds'] >= 0
    assert len(report['repeats']) == 2
    assert bench.validate_outcome_sidecar(bench.read_private_json(output / 'outcome-masks.json'), report)


def test_model_reader_accepts_stable_hardlinked_cache_without_weakening_audio(tmp_path):
    import os
    model = tmp_path / 'model.bin'; model.write_bytes(b'public-model-fixture')
    alias = tmp_path / 'cache-alias.bin'; os.link(model, alias)
    expected = (hashlib.sha256(model.read_bytes()).hexdigest(), model.stat().st_size, 2)
    assert bench._model_file_digest(model) == expected
    assert bench._model_file_digest(alias) == expected
    with pytest.raises(bench.inputs.BenchmarkError):
        bench.inputs._file_digest(model, bench.inputs.MAX_MODEL_BYTES)


def mutate_on_model_read(monkeypatch, model, mutation):
    import os
    original = os.read
    inode = model.stat().st_ino
    changed = False
    def read(fd, maximum):
        nonlocal changed
        data = original(fd, maximum)
        if data and not changed and os.fstat(fd).st_ino == inode:
            changed = True
            mutation()
        return data
    monkeypatch.setattr(bench.os, 'read', read)


def test_hardlinked_model_same_size_alias_mutation_with_restored_mtime_is_rejected(tmp_path, monkeypatch):
    import os
    import time
    model = tmp_path / 'model.bin'; model.write_bytes(b'original public bytes')
    alias = tmp_path / 'alias'; os.link(model, alias)
    before = model.stat()
    def mutate():
        time.sleep(.01)
        alias.write_bytes(b'replaced public bytes')
        os.utime(alias, ns=(before.st_atime_ns, before.st_mtime_ns))
    mutate_on_model_read(monkeypatch, model, mutate)
    with pytest.raises(bench.QualificationError, match='^model_binding_failed$'):
        bench._model_file_digest(model)
    after = model.stat()
    assert after.st_ino == before.st_ino and after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns and after.st_ctime_ns != before.st_ctime_ns


def test_hardlink_count_change_during_model_hash_is_rejected(tmp_path, monkeypatch):
    import os
    model = tmp_path / 'model.bin'; model.write_bytes(b'public fixture')
    alias = tmp_path / 'alias'; os.link(model, alias)
    mutate_on_model_read(monkeypatch, model, lambda: os.link(alias, tmp_path / 'new-alias'))
    with pytest.raises(bench.QualificationError, match='^model_binding_failed$'):
        bench._model_file_digest(model)
    assert model.stat().st_nlink == 3


def test_model_named_replacement_during_hash_is_rejected(tmp_path, monkeypatch):
    import os
    model = tmp_path / 'model.bin'; model.write_bytes(b'public fixture')
    alias = tmp_path / 'alias'; os.link(model, alias)
    replacement = tmp_path / 'replacement'; replacement.write_bytes(b'public fixture')
    mutate_on_model_read(monkeypatch, model, lambda: replacement.replace(model))
    with pytest.raises(bench.QualificationError, match='^model_binding_failed$'):
        bench._model_file_digest(model)


def test_model_reader_rejects_symlink_parent_fifo_empty_and_oversized(tmp_path):
    import os
    model = tmp_path / 'model'; model.write_bytes(b'1234')
    link = tmp_path / 'link'; link.symlink_to(model)
    parent = tmp_path / 'parent'; parent.symlink_to(tmp_path, target_is_directory=True)
    fifo = tmp_path / 'fifo'; os.mkfifo(fifo)
    empty = tmp_path / 'empty'; empty.touch()
    for path, limit in [(link, 100), (parent / 'model', 100), (fifo, 100), (empty, 100), (model, 3)]:
        with pytest.raises(bench.QualificationError, match='^model_binding_failed$'):
            bench._model_file_digest(path, limit)
    for limit in (0, -1, True, bench.inputs.MAX_MODEL_BYTES + 1):
        with pytest.raises(bench.QualificationError): bench._model_file_digest(model, limit)


def test_asset_binding_hash_includes_model_hardlink_count(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace as NS
    from core.engines import _qwen_assets as pins
    bundle = tmp_path / 'qwen'; bundle.mkdir()
    model, library = bundle / 'model', bundle / 'library'
    for path in (model, library, bundle / pins.BUNDLE_MANIFEST): path.write_bytes(b'public pinned fixture')
    sense = tmp_path / 'sense'; sense.mkdir()
    for name in ('model.int8.onnx', 'tokens.txt'): (sense / name).write_bytes(b'public pinned fixture')
    monkeypatch.setattr(pins, 'validate_qwen_bundle', lambda root: (model, library))
    cfg = NS(asr_final_model=str(bundle), asr_final_verifier_model=str(sense))
    before = bench.asset_binding(cfg)
    os.link(model, tmp_path / 'model-cache-alias')
    after = bench.asset_binding(cfg)
    assert before['bytes'] == after['bytes']
    assert before['sha256'] != after['sha256']
    assert before['hardlinked_files'] == 0 and after['hardlinked_files'] == 1
    assert after['maximum_hardlink_count'] == 2
    assert bench.asset_binding(cfg) == after


def test_attestation_reads_actual_installed_online_and_offline_config_ABIs_without_models():
    from types import SimpleNamespace as NS
    sherpa = pytest.importorskip('sherpa_onnx.lib._sherpa_onnx')
    online = NS(model_config=sherpa.OnlineModelConfig(tokens="",num_threads=2),
        decoding_method='modified_beam_search',max_active_paths=4)
    online.model_config.provider_config.provider = 'cpu'
    online.model_config.num_threads = 2
    online.decoding_method = 'modified_beam_search'
    online.max_active_paths = 4
    offline = NS(model_config=sherpa.OfflineModelConfig(tokens="",num_threads=2,provider="cpu"))
    offline.model_config.provider = 'cpu'
    offline.model_config.num_threads = 2
    class Lease:
        def __init__(self,native): self.native=native
        def run(self,operation): return operation(self.native)
    engine = NS(_recognizer=NS(config=online),
        _final_verifier=NS(_endpoint_lease=Lease(NS(config=offline))),
        _final_recognizer=NS(_endpoint_lease=Lease(NS(_loaded=True,_failed=False,threads=2))))
    cfg = NS(asr_decoding_method='modified_beam_search',asr_max_active_paths=4)
    receipt = bench.attest_native_config(NS(engine=engine),cfg)
    assert receipt['SenseVoice_CPU_two_threads_readback'] is True
    offline.model_config.provider = 'cuda'
    with pytest.raises(bench.QualificationError,match='native_voter_recipe_mismatch'):
        bench.attest_native_config(NS(engine=engine),cfg)


def test_optional_v3_keeps_default_two_profile_grid_and_requires_explicit_selection(tmp_path):
    assert bench.PROFILES == ('qwen-sensevoice-cpu', 'qwen-sensevoice-cpu-v2')
    assert bench.parser().parse_args([]).profiles == list(bench.PROFILES)
    output = tmp_path / 'v3-plan'
    assert bench.main(['--output-dir', str(output), '--profiles',
                       'qwen-sensevoice-cpu-v2', 'qwen-sensevoice-cpu-v3']) == 0
    plan = bench.read_private_json(output / 'plan.json')
    assert len(plan['cells']) == 8
    assert {row['profile'] for row in plan['cells']} == {'qwen-sensevoice-cpu-v2', 'qwen-sensevoice-cpu-v3'}
    assert plan['native_models_run'] is False
    assert any('does not exercise the capture observer' in limit for limit in plan['limits'])


def test_three_profile_grid_is_not_silently_expanded(tmp_path):
    output = tmp_path / 'three'
    assert bench.main(['--output-dir', str(output), '--profiles', *bench.SUPPORTED_PROFILES]) == 1
    assert not output.exists()


def test_same_case_comparison_uses_explicit_v2_v3_pair():
    old = mask_packet([1, 2, 4], [True, True, False])
    candidate = mask_packet([1, 1, 4], [True, True, False])
    pair = ('qwen-sensevoice-cpu-v2', 'qwen-sensevoice-cpu-v3')
    cells = {(pair[0], 'semantic32', False): old, (pair[1], 'semantic32', False): candidate}
    assert bench.compare_profile_masks(cells) == []
    rows = bench.compare_profile_masks(cells, profiles=pair)
    assert len(rows) == 1 and rows[0]['passed'] is True
    assert rows[0]['repeats'][0]['old_correct_positive_count'] == 1
    assert rows[0]['repeats'][0]['candidate_correct_positive_count'] == 2
    candidate['repeats'][1]['outcome_codes'][0] = 2
    candidate['repeats'][1]['actual_STOP'][0] = False
    assert bench.compare_profile_masks(cells, profiles=pair)[0]['passed'] is False


@pytest.mark.parametrize('profiles', [(), ('qwen-sensevoice-cpu-v3',),
    ('qwen-sensevoice-cpu-v3', 'qwen-sensevoice-cpu-v3'), ('other', 'qwen-sensevoice-cpu-v3')])
def test_invalid_comparison_pair_is_rejected(profiles):
    with pytest.raises(bench.QualificationError, match='invalid_comparison_profiles'):
        bench.compare_profile_masks({}, profiles=profiles)


def test_v3_file_replay_report_must_disclaim_capture_observer_coverage(tmp_path):
    c = corpus(tmp_path, ('Stop.',) + ('A public request.',) * 5, kind='mic6')
    class Session:
        def replay(self, *args, **kwargs): return effect()
    result = bench.evaluate_corpus(c, Session(), sample_loader=lambda *_: np.zeros(1))
    identity = {'head': 'a' * 40, 'sha256': 'b' * 64, 'harness_sha256': 'c' * 64}
    request = {'profile': 'qwen-sensevoice-cpu-v3', 'cohort': 'mic6', 'own_TTS': False,
        'expected_source': identity, 'parent_network_namespace_inode': 10, 'parent_PID_namespace_inode': 20}
    report = {'schema_version': 1, 'profile': request['profile'], 'cohort': 'mic6',
        'own_TTS': False, 'selection_impl': 'complete_file_replay', 'fresh_primary_stream_per_case': True,
        'requested_raw_capture_observer': True, 'capture_observer_exercised': False,
        'bindings': {'source': identity}, 'pre_post_bindings_equal': True,
        'runtime_close_receipt': close_receipt(),
        'envelope': {'CPU_mask': [0, 2], 'network_namespace_inode': 11,
            'network_namespace_differs_from_parent': True, 'PID_namespace_inode': 21,
            'PID_namespace_differs_from_parent': True, 'core_dump_bytes': 0,
            'audio_and_GPU_devices_absent': True, 'isolated_python': True,
            'no_user_site': True, 'no_bytecode_writes': True}, **result}
    assert bench.validate_child_report(report, request) == report
    for field, value in [('capture_observer_exercised', True), ('requested_raw_capture_observer', False)]:
        altered = deepcopy(report); altered[field] = value
        with pytest.raises(bench.QualificationError, match='capture_observer_scope_mismatch'):
            bench.validate_child_report(altered, request)
