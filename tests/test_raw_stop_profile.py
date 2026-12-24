"""Opt-in raw-onset recipe selection, with no inference or audio devices."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from core.config import (
    add_qwen_raw_stop_profile, add_qwen_verified_stop_profile,
    apply_final_stt_profile, load_config,
)
from core.engines._sherpa_models import build_recognizer
from core.engines.sherpa import SherpaConfig


def base():
    root = Path(__file__).resolve().parents[1]
    config = load_config(str(root / "config.json"), local=str(root / "absent-test-local.json"))
    return add_qwen_verified_stop_profile(config, qwen_model_dir="/public/qwen",
        sense_voice_dir="/public/sense", streaming_model_dir="/public/giga")


def add(config):
    return add_qwen_raw_stop_profile(config, qwen_model_dir="/public/qwen",
        sense_voice_dir="/public/sense", streaming_model_dir="/public/giga")


def test_raw_profile_is_opt_in_preserving_all_old_profiles_and_settings():
    original = base()
    original["public_test_setting"] = {"keep": 17}
    original["sherpa"]["capture_samplerate"] = 48000
    before = copy.deepcopy(original)
    old = {name: apply_final_stt_profile(original, name)[1]
           for name in original["final_stt_profiles"]}
    updated = add(original)
    assert original == before
    assert {k: v for k, v in updated.items() if k != "final_stt_profiles"} == {
        k: v for k, v in original.items() if k != "final_stt_profiles"}
    assert {k: v for k, v in updated["final_stt_profiles"].items()
            if k != "qwen-sensevoice-cpu-v3"} == original["final_stt_profiles"]
    assert {name: apply_final_stt_profile(updated, name)[1] for name in old} == old
    selected, metadata = apply_final_stt_profile(updated, "qwen-sensevoice-cpu-v3")
    assert metadata.name == "qwen-sensevoice-cpu-v3"
    cfg = SherpaConfig.from_dict(selected["sherpa"])
    assert cfg.asr_stop_observer == "silero_raw_v4"
    assert cfg.asr_stop_confirmation == "complete_source_v1"
    assert cfg.sample_rate == 16000 and cfg.capture_samplerate == 48000
    assert cfg.provider == "cpu" and cfg.resolved_asr_threads == 2
    assert cfg.asr_max_active_paths == 4 and cfg.asr_final_min_sec == .5
    assert cfg.asr_final_backend == "qwen_cpu" and cfg.asr_final_verifier_backend == "sense_voice"


@pytest.mark.parametrize("field,value", [
    ("asr_stop_observer", ""), ("asr_stop_observer", True),
    ("asr_stop_observer", "other"), ("asr_stop_confirmation", ""),
    ("asr_max_active_paths", 8), ("asr_final_min_sec", .25),
    ("provider", "cuda"), ("asr_num_threads", 4),
])
def test_raw_profile_cannot_relax_any_declared_recipe_field(field, value):
    config = add(base())
    config["final_stt_profiles"]["qwen-sensevoice-cpu-v3"]["sherpa"][field] = value
    with pytest.raises(ValueError):
        apply_final_stt_profile(config, "qwen-sensevoice-cpu-v3")


@pytest.mark.parametrize("rate", [48000, 44100, True, 16000.0])
def test_raw_selection_refuses_instead_of_mutating_logical_capture_domain(rate):
    config = add(base())
    config["sherpa"]["sample_rate"] = rate
    before = copy.deepcopy(config)
    with pytest.raises(ValueError, match="logical 16000"):
        apply_final_stt_profile(config, "qwen-sensevoice-cpu-v3")
    assert config == before


@pytest.mark.parametrize("block", [.05, .2, True, "0.1", float("nan")])
def test_raw_selection_refuses_unqualified_chunk_timing_without_mutation(block):
    config = add(base())
    config["sherpa"]["block_sec"] = block
    with pytest.raises(ValueError, match="100 ms"):
        apply_final_stt_profile(config, "qwen-sensevoice-cpu-v3")
    if type(block) is not float or block == block:
        assert config["sherpa"]["block_sec"] == block


def test_native_v2_selection_clears_prior_raw_observer_without_changing_identity():
    config = add(base())
    _, expected = apply_final_stt_profile(config, "qwen-sensevoice-cpu-v2")
    raw, _ = apply_final_stt_profile(config, "qwen-sensevoice-cpu-v3")
    selected, actual = apply_final_stt_profile(raw, "qwen-sensevoice-cpu-v2")
    assert actual == expected and selected["sherpa"]["asr_stop_observer"] == ""
    assert selected["sherpa"]["asr_stop_confirmation"] == "complete_source_v1"
    assert SherpaConfig().asr_stop_observer == ""


@pytest.mark.parametrize("observer,mode,rate", [
    (True, "complete_source_v1", 16000), ("other", "complete_source_v1", 16000),
    ("silero_raw_v4", "", 16000), ("silero_raw_v4", "complete_source_v1", 48000),
    ("silero_raw_v4", "complete_source_v1", 16000.0),
])
def test_bad_raw_recipe_never_constructs_native_models(monkeypatch, observer, mode, rate):
    def forbidden(**kwargs):
        pytest.fail("native model constructor entered")
    monkeypatch.setitem(sys.modules, "sherpa_onnx",
        SimpleNamespace(OnlineRecognizer=SimpleNamespace(from_transducer=forbidden)))
    cfg = SherpaConfig(asr_encoder="/public/model", asr_stop_observer=observer,
        asr_stop_confirmation=mode, sample_rate=rate)
    with pytest.raises(ValueError, match="observer_recipe_invalid"):
        build_recognizer(cfg)


def test_raw_setup_requires_an_explicit_verified_streaming_tuple_before_assets(tmp_path, monkeypatch):
    from tools import setup_portable_asr as setup
    monkeypatch.setattr(setup.assets, "validate_qwen_bundle", lambda path: pytest.fail("asset entered"))
    with pytest.raises(ValueError, match="raw_stop_requires_verified_streaming_tuple"):
        setup.install_profile(tmp_path, tmp_path / "qwen", tmp_path / "sense", raw_stop_observer=True)


@pytest.mark.parametrize("problem", ["none", "model", "runtime", "rate", "block", "mode", "unknown"])
def test_raw_readiness_reports_failure_without_inference_or_device(monkeypatch, problem):
    # The unqualified-recipe refusal has its own tests; isolate asset checks.
    monkeypatch.setenv("SPEAKER_STOP_LIVE_TRIAL", "1")
    from core.engines import _qwen_assets as assets
    from core.readiness import check_sherpa_models
    selected, _ = apply_final_stt_profile(add(base()), "qwen-sensevoice-cpu-v3")
    selected["sherpa"]["vad_model"] = "/public/pinned-vad.onnx"
    monkeypatch.setattr(assets, "validate_qwen_bundle", lambda path: ("public", "public"))
    monkeypatch.setattr(assets, "validate_sense_voice", lambda path: None)
    monkeypatch.setattr(assets, "validate_giga_streaming_paths", lambda paths: None)
    called = []
    def model(path):
        called.append("model")
        assert path == "/public/pinned-vad.onnx"
        if problem == "model":
            raise ValueError("PRIVATE MODEL DETAIL")
    def runtime():
        called.append("runtime")
        if problem == "runtime":
            raise RuntimeError("PRIVATE RUNTIME DETAIL")
    if problem == "rate":
        selected["sherpa"]["sample_rate"] = 48000
    elif problem == "block":
        selected["sherpa"]["block_sec"] = .05
    elif problem == "mode":
        selected["sherpa"]["asr_stop_confirmation"] = ""
    elif problem == "unknown":
        selected["sherpa"]["asr_stop_observer"] = "other"
    result = check_sherpa_models(selected, exists=lambda path: True, include_tts=False,
        include_kws=False, raw_stop_model_validator=model, raw_stop_runtime_validator=runtime)
    assert "PRIVATE" not in result.detail
    if problem == "none":
        assert result.ok, result.detail
        assert called == ["model", "runtime"]
    else:
        assert not result.ok
        assert "STOP" in result.detail
    if problem == "unknown":
        assert called == []


def test_legacy_readiness_never_imports_or_validates_raw_observer(monkeypatch):
    # The unqualified-recipe refusal has its own tests; isolate asset checks.
    monkeypatch.setenv("SPEAKER_STOP_LIVE_TRIAL", "1")
    from core.engines import _qwen_assets as assets
    from core.readiness import check_sherpa_models
    selected, _ = apply_final_stt_profile(base(), "qwen-sensevoice-cpu-v2")
    selected["sherpa"]["vad_model"] = "/public/legacy-vad.onnx"
    monkeypatch.setattr(assets, "validate_qwen_bundle", lambda path: ("public", "public"))
    monkeypatch.setattr(assets, "validate_sense_voice", lambda path: None)
    monkeypatch.setattr(assets, "validate_giga_streaming_paths", lambda paths: None)
    def forbidden(*args):
        pytest.fail("raw dependency touched for unchanged v2")
    result = check_sherpa_models(selected, exists=lambda path: True, include_tts=False,
        include_kws=False, raw_stop_model_validator=forbidden, raw_stop_runtime_validator=forbidden)
    assert result.ok, result.detail


@pytest.mark.parametrize("failed_check", ["model", "runtime"])
def test_raw_dependency_refusal_precedes_native_asr_construction(monkeypatch, failed_check):
    from core.engines import _qwen_assets as assets, _silero_raw_v4 as raw
    monkeypatch.setattr(assets, "validate_giga_streaming_paths", lambda paths: None)
    def fail(*args):
        raise raw.RawVadError("fixed_preflight_refusal")
    monkeypatch.setattr(raw, "validate_raw_v4_model", fail if failed_check == "model" else lambda path: None)
    monkeypatch.setattr(raw, "validate_raw_v4_runtime", fail if failed_check == "runtime" else lambda: None)
    def forbidden(**kwargs):
        pytest.fail("native ASR constructor entered")
    monkeypatch.setitem(sys.modules, "sherpa_onnx",
        SimpleNamespace(OnlineRecognizer=SimpleNamespace(from_transducer=forbidden)))
    cfg = SherpaConfig(asr_encoder="/public/encoder", asr_stop_confirmation="complete_source_v1",
        asr_stop_observer="silero_raw_v4", asr_num_threads=2, asr_max_active_paths=4)
    with pytest.raises(raw.RawVadError, match="fixed_preflight_refusal"):
        build_recognizer(cfg)


def test_raw_installer_preserves_native_v2_and_every_selection(tmp_path, monkeypatch):
    import json
    from tools import setup_portable_asr as setup
    original = base()
    local = {"sherpa": {"speaker_enroll_embedding": "public-reference"},
             "public_selected_profile": "sense-voice"}
    (tmp_path / "config.json").write_text(json.dumps(original))
    (tmp_path / "config.local.json").write_text(json.dumps(local))
    monkeypatch.setattr(setup.assets, "validate_qwen_bundle", lambda path: ("public", "public"))
    monkeypatch.setattr(setup.assets, "validate_sense_voice", lambda path: None)
    monkeypatch.setattr(setup.assets, "validate_giga_streaming_paths", lambda paths: None)
    result = setup.install_profile(tmp_path, tmp_path / "qwen", tmp_path / "sense",
        verified_stop_streaming_dir=tmp_path / "giga", raw_stop_observer=True)
    assert result == {"profile": "qwen-sensevoice-cpu-v3", "profile_installed": True, "selection_changed": False}
    updated = json.loads((tmp_path / "config.local.json").read_text())
    assert {k: v for k, v in updated.items() if k != "final_stt_profiles"} == local
    assert {k: v for k, v in updated["final_stt_profiles"].items()
            if k != "qwen-sensevoice-cpu-v3"} == original["final_stt_profiles"]
