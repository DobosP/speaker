"""Fixed explicit verified CPU recipe and pre-native asset refusal."""
import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from core.config import (
    add_qwen_sensevoice_profile, add_qwen_verified_stop_profile,
    apply_final_stt_profile, load_config,
)
from core.engines import _qwen_assets as assets
from core.engines._sherpa_models import build_recognizer
from core.engines.sherpa import SherpaConfig


def base_config():
    root = Path(__file__).resolve().parents[1]
    config = load_config(str(root / 'config.json'), local=str(root / 'not-present-local-test.json'))
    return add_qwen_sensevoice_profile(config, qwen_model_dir='/existing/qwen', sense_voice_dir='/existing/sense')


def add(config):
    return add_qwen_verified_stop_profile(config, qwen_model_dir='/existing/qwen',
        sense_voice_dir='/existing/sense', streaming_model_dir='/verified/giga')


def test_optional_recipe_keeps_every_existing_setting_profile_and_digest():
    original = base_config()
    original['unrelated_test_value'] = {'keep': [1, 'public']}
    before = copy.deepcopy(original)
    _, old = apply_final_stt_profile(original, 'qwen-sensevoice-cpu')
    updated = add(original)
    assert original == before
    assert updated.keys() == original.keys()
    assert {k: v for k, v in updated.items() if k != 'final_stt_profiles'} == {k: v for k, v in original.items() if k != 'final_stt_profiles'}
    assert {k: v for k, v in updated['final_stt_profiles'].items() if k != 'qwen-sensevoice-cpu-v2'} == original['final_stt_profiles']
    _, still_old = apply_final_stt_profile(updated, 'qwen-sensevoice-cpu')
    selected, new = apply_final_stt_profile(updated, 'qwen-sensevoice-cpu-v2')
    assert still_old == old and new.sha256 != old.sha256
    assert selected['sherpa']['provider'] == 'cpu'
    assert selected['sherpa']['asr_num_threads'] == 2
    assert selected['sherpa']['asr_stop_confirmation'] == 'complete_source_v1'
    assert selected['sherpa']['asr_final_min_sec'] == .5
    for role, (name, _size, _sha) in assets.GIGA_STREAMING_FILES.items():
        assert selected['sherpa']['asr_' + role] == '/verified/giga/' + name


@pytest.mark.parametrize('field,value', [
    ('provider', 'cuda'), ('asr_num_threads', True), ('asr_num_threads', 2.0),
    ('asr_decoding_method', 'greedy_search'), ('asr_max_active_paths', 8),
    ('asr_stop_confirmation', ''), ('asr_stop_confirmation', True),
    ('asr_encoder', ''), ('asr_tokens', 'bad\x00path'),
])
def test_recipe_rejects_policy_drift_and_incomplete_streaming_identity(field, value):
    config = add(base_config())
    config['final_stt_profiles']['qwen-sensevoice-cpu-v2']['sherpa'][field] = value
    with pytest.raises(ValueError):
        apply_final_stt_profile(config, 'qwen-sensevoice-cpu-v2')


def cfg(**overrides):
    return SherpaConfig(asr_encoder='/missing/encoder.onnx', asr_decoder='/missing/decoder.onnx',
        asr_joiner='/missing/joiner.onnx', asr_tokens='/missing/tokens.txt',
        asr_stop_confirmation='complete_source_v1', asr_num_threads=2,
        **overrides)


def test_bad_asset_tuple_cannot_reach_native_constructor(monkeypatch):
    def forbidden(**kwargs):
        raise AssertionError('native constructor entered for unverified weights')
    monkeypatch.setitem(sys.modules, 'sherpa_onnx', SimpleNamespace(OnlineRecognizer=SimpleNamespace(from_transducer=forbidden)))
    with pytest.raises(ValueError):
        build_recognizer(cfg())


@pytest.mark.parametrize('field,value', [
    ('provider', 'cuda'), ('asr_decoding_method', 'greedy_search'),
    ('asr_max_active_paths', 8), ('asr_hotwords', ['STOP']),
])
def test_recipe_policy_refuses_before_any_model_or_asset_native_work(monkeypatch, field, value):
    monkeypatch.setattr(assets, 'validate_giga_streaming_paths', lambda paths: pytest.fail('asset validation entered for wrong recipe'))
    build = cfg()
    setattr(build, field, value)
    with pytest.raises(ValueError, match='verified_stop_streaming_recipe_invalid'):
        build_recognizer(build)


@pytest.mark.parametrize('capture_rate', [16000, 48000])
def test_matching_all_four_roles_are_verified_then_exact_cpu_factory_arguments_pass(tmp_path, monkeypatch, capture_rate):
    pins = {}
    values = {}
    for role, (filename, _size, _checksum) in assets.GIGA_STREAMING_FILES.items():
        raw = ('public-' + role).encode()
        path = tmp_path / filename
        path.write_bytes(raw)
        pins[role] = (filename, len(raw), hashlib.sha256(raw).hexdigest())
        values['asr_' + role] = str(path)
    monkeypatch.setattr(assets, 'GIGA_STREAMING_FILES', pins)
    seen = []
    def construct(**kwargs):
        seen.append(kwargs)
        return 'public-native-marker'
    monkeypatch.setitem(sys.modules, 'sherpa_onnx', SimpleNamespace(OnlineRecognizer=SimpleNamespace(from_transducer=construct)))
    build = cfg(sample_rate=capture_rate)
    for key, value in values.items():
        setattr(build, key, value)
    assert build_recognizer(build) == 'public-native-marker'
    [native] = seen
    assert native['provider'] == 'cpu' and native['num_threads'] == 2
    assert native['sample_rate'] == 16000 and build.sample_rate == capture_rate
    assert native['decoding_method'] == 'modified_beam_search' and native['max_active_paths'] == 4
    assert {role: native[role] for role in pins} == {role: values['asr_' + role] for role in pins}
    Path(values['asr_joiner']).write_bytes(b'changed public bytes')
    with pytest.raises(ValueError):
        build_recognizer(build)
    assert len(seen) == 1


def test_installer_adds_only_explicit_v2_and_keeps_local_default_enrollment(tmp_path, monkeypatch):
    import json
    from tools import setup_portable_asr as setup
    original = base_config()
    (tmp_path / 'config.json').write_text(json.dumps(original))
    local = {'public_keep': {'nested': 17}, 'sherpa': {'speaker_enroll_embedding': 'public-test-reference'}, 'selected_test_profile': 'sense-voice'}
    (tmp_path / 'config.local.json').write_text(json.dumps(local))
    monkeypatch.setattr(assets, 'validate_qwen_bundle', lambda path: ('public-model', 'public-lib'))
    monkeypatch.setattr(assets, 'validate_sense_voice', lambda path: path)
    monkeypatch.setattr(assets, 'validate_giga_streaming_paths', lambda paths: None)
    result = setup.install_profile(tmp_path, tmp_path / 'qwen', tmp_path / 'sense', verified_stop_streaming_dir=tmp_path / 'giga')
    updated = json.loads((tmp_path / 'config.local.json').read_text())
    assert result == {'profile': 'qwen-sensevoice-cpu-v2', 'profile_installed': True, 'selection_changed': False}
    assert {k: v for k, v in updated.items() if k != 'final_stt_profiles'} == local
    assert {k: v for k, v in updated['final_stt_profiles'].items() if k != 'qwen-sensevoice-cpu-v2'} == original['final_stt_profiles']
    _, prior = apply_final_stt_profile(original, 'qwen-sensevoice-cpu')
    _, unchanged = apply_final_stt_profile(updated, 'qwen-sensevoice-cpu')
    assert unchanged.sha256 == prior.sha256


def test_verified_streaming_recipe_cannot_substitute_a_different_voter(tmp_path):
    from tools import setup_portable_asr as setup
    with pytest.raises(ValueError, match='verified_stop_requires_sense_voice'):
        setup.install_profile(tmp_path, tmp_path / 'qwen', verifier='parakeet', verified_stop_streaming_dir=tmp_path / 'giga')


@pytest.mark.parametrize('problem', ['tuple', 'vad', 'provider', 'hint'])
def test_selected_recipe_readiness_refuses_before_device_or_native_use(monkeypatch, problem):
    from core.readiness import check_sherpa_models
    selected, _ = apply_final_stt_profile(add(base_config()), 'qwen-sensevoice-cpu-v2')
    selected['sherpa']['vad_model'] = '/public/vad.onnx'
    monkeypatch.setattr(assets, 'validate_qwen_bundle', lambda path: ('public', 'public'))
    monkeypatch.setattr(assets, 'validate_sense_voice', lambda path: None)
    def validate_tuple(paths):
        if problem == 'tuple':
            raise ValueError('fixed public refusal')
    monkeypatch.setattr(assets, 'validate_giga_streaming_paths', validate_tuple)
    if problem == 'vad':
        selected['sherpa']['vad_model'] = ''
    elif problem == 'provider':
        selected['sherpa']['provider'] = 'cuda'
    elif problem == 'hint':
        selected['sherpa']['asr_hotwords'] = 'STOP'
    checked = check_sherpa_models(selected, exists=lambda path: True, include_tts=False, include_kws=False)
    assert not checked.ok and 'verified STOP' in checked.detail
