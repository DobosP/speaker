"""Spoken-STOP work stays off by default and cannot start while unqualified."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from always_on_agent.acoustic import AcousticLineage, AcousticSource, AcousticSpan
from always_on_agent.events import EventKind, Mode
from core import app
from core.app import build_runtime
from core.config import (
    add_qwen_raw_stop_profile, add_qwen_verified_stop_profile, apply_final_stt_profile, load_config,
)
from core.engine import EngineCallbacks, PartialTranscript
from core.engines import _sherpa_models as models
from core.engines.livekit import LiveKitEngine
from core.engines.scripted import ScriptedEngine
from core.engines.sherpa import SherpaConfig, SherpaOnnxEngine
from core.llm import EchoLLM
from core.runtime import VoiceRuntime

ROOT = Path(__file__).resolve().parents[1]
RECIPES = [("complete_source_v1", ""), ("complete_source_v1", "silero_raw_v4"), ("", "silero_raw_v4")]


@pytest.fixture(autouse=True)
def no_trial(monkeypatch):
    monkeypatch.delenv(models.STOP_LIVE_TRIAL_ENV, raising=False)


def public_config():
    return load_config(str(ROOT / "config.json"), local=str(ROOT / "absent-test-local.json"))


def acoustic(turn=1):
    return AcousticLineage.single(AcousticSpan(
        stream_id="stop-default-fixture", utterance_id=f"public-turn-{turn}",
        source=AcousticSource.SCRIPTED, turn_index=turn,
    ))


def playing(**kwargs):
    engine = ScriptedEngine(hold_speech=True)
    runtime = VoiceRuntime(engine, EchoLLM(reply="An ongoing answer."),
                           start_mode=Mode.ASSISTANT, **kwargs)
    runtime.start(run_bus=False)
    engine.final("Tell me a public story")
    assert runtime.wait_idle(include_playback=False) and engine.is_speaking
    seen = []
    runtime.bus.subscribe(seen.append)
    return runtime, engine, seen


def test_committed_configuration_enables_no_stop_feature():
    config = public_config()
    assert "partial_stop_identity" not in config
    assert "SPEAKER_STOP" not in (ROOT / "config.json").read_text()
    cfg = SherpaConfig.from_dict(config["sherpa"])
    assert cfg.asr_stop_confirmation == "" and cfg.asr_stop_observer == ""
    for name in config["final_stt_profiles"]:
        selected = SherpaConfig.from_dict(apply_final_stt_profile(config, name)[0]["sherpa"])
        assert selected.asr_stop_confirmation == "" and selected.asr_stop_observer == ""


def test_default_partial_carries_no_new_scope_and_stop_leaves_no_new_event():
    runtime, engine, seen = playing()
    try:
        engine.partial_result(PartialTranscript("Stop", acoustic(2), 0))
        runtime.bus.drain()
        partials = [e for e in seen if e.kind is EventKind.STT_PARTIAL]
        assert len(partials) == 1
        assert not {"input_generation", "input_epoch"} & set(partials[0].payload)
        runtime._on_command("stop")
        runtime.bus.drain()
        assert not engine.is_speaking
        assert not [e for e in seen if e.kind is EventKind.STOP_APPLIED]
    finally:
        runtime.stop()


def test_opted_in_partial_carries_scope_and_stop_receipt():
    runtime, engine, seen = playing(partial_stop_identity=True)
    try:
        engine.partial_result(PartialTranscript("Stop", acoustic(2), 0))
        runtime.bus.drain()
        partial = next(e for e in seen if e.kind is EventKind.STT_PARTIAL)
        assert {"input_generation", "input_epoch"} <= set(partial.payload)
        assert not engine.is_speaking
        assert [e for e in seen if e.kind is EventKind.STOP_APPLIED]
    finally:
        runtime.stop()


@pytest.mark.parametrize("value", [1, "true", None])
def test_partial_stop_identity_requires_a_real_boolean(value):
    with pytest.raises(TypeError, match="partial_stop_identity"):
        VoiceRuntime(ScriptedEngine(), EchoLLM(), partial_stop_identity=value)


@pytest.mark.parametrize("extra,expected", [({}, False), ({"partial_stop_identity": True}, True)])
def test_application_forwards_only_an_explicit_choice(extra, expected):
    config = {"memory": {"backend": "session"}, "warm_on_start": False, **extra}
    runtime = build_runtime(config, engine=ScriptedEngine(), llm=EchoLLM(),
                            fast_llm=None, router=None, start_mode=Mode.ASSISTANT)
    try:
        assert runtime._partial_stop_identity is expected
        assert runtime._verified_stop_required is False
    finally:
        runtime.stop()


@pytest.mark.parametrize("recipe", RECIPES)
def test_every_stop_recipe_is_refused_without_the_exact_trial_opt_in(recipe):
    assert models._QUALIFIED_STOP_RECIPES == frozenset()
    for environ in ({}, {models.STOP_LIVE_TRIAL_ENV: ""}, {models.STOP_LIVE_TRIAL_ENV: "true"}):
        assert models.stop_recipe_refusal(*recipe, environ=environ) == models.STOP_UNQUALIFIED
    assert models.stop_recipe_refusal(*recipe, environ={models.STOP_LIVE_TRIAL_ENV: "1"}) == ""
    assert models.stop_recipe_refusal(*recipe) == models.STOP_UNQUALIFIED
    assert models.stop_recipe_refusal("", "", environ={}) == ""


def test_malformed_recipe_values_are_refused():
    for confirmation in (True, ["complete_source_v1"], "other"):
        assert models.stop_recipe_refusal(confirmation, "", environ={}) == models.STOP_UNQUALIFIED


@pytest.mark.parametrize("confirmation,observer", RECIPES)
def test_physical_engine_refuses_before_any_device_or_model_work(monkeypatch, confirmation, observer):
    touched = []
    for name in ("build_recognizer", "build_vad", "build_tts"):
        monkeypatch.setattr(f"core.engines.sherpa.{name}", lambda *a, _n=name, **k: touched.append(_n))
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(
        InputStream=lambda *a, **k: touched.append("input"),
        OutputStream=lambda *a, **k: touched.append("output"),
        query_devices=lambda *a, **k: touched.append("devices")))
    engine = SherpaOnnxEngine(SherpaConfig(asr_stop_confirmation=confirmation, asr_stop_observer=observer))
    with pytest.raises(RuntimeError, match="not qualified for live use"):
        engine.start(EngineCallbacks())
    assert touched == []
    engine.stop()


@pytest.mark.parametrize("trial", [None, "1"])
@pytest.mark.parametrize("confirmation,observer", RECIPES)
def test_livekit_never_starts_a_stop_recipe(monkeypatch, trial, confirmation, observer):
    if trial:
        monkeypatch.setenv(models.STOP_LIVE_TRIAL_ENV, trial)
    engine = LiveKitEngine(SherpaConfig(asr_stop_confirmation=confirmation, asr_stop_observer=observer),
                           url="ws://localhost:7880", token="t")
    with pytest.raises(RuntimeError, match="unsupported by the LiveKit engine"):
        engine.start(EngineCallbacks())


@pytest.mark.parametrize("profile", ["qwen-sensevoice-cpu-v2", "qwen-sensevoice-cpu-v3"])
def test_readiness_never_reports_an_unqualified_stop_profile_ready(monkeypatch, profile):
    from core.engines import _qwen_assets as assets
    from core.readiness import check_sherpa_models
    paths = dict(qwen_model_dir="/public/qwen", sense_voice_dir="/public/sense",
                 streaming_model_dir="/public/giga")
    config = add_qwen_verified_stop_profile(public_config(), **paths)
    config = add_qwen_raw_stop_profile(config, **paths)
    selected = copy.deepcopy(apply_final_stt_profile(config, profile)[0])
    selected["sherpa"]["vad_model"] = "/public/vad.onnx"
    monkeypatch.setattr(assets, "validate_qwen_bundle", lambda path: ("public", "public"))
    monkeypatch.setattr(assets, "validate_sense_voice", lambda path: None)
    monkeypatch.setattr(assets, "validate_giga_streaming_paths", lambda paths: None)
    def check():
        return check_sherpa_models(selected, exists=lambda path: True, include_tts=False, include_kws=False,
            raw_stop_model_validator=lambda path: None, raw_stop_runtime_validator=lambda: None)
    refused = check()
    assert not refused.ok and "not qualified for live use" in refused.detail
    monkeypatch.setenv(models.STOP_LIVE_TRIAL_ENV, "1")
    assert check().ok


@pytest.mark.parametrize("previous", ["qwen-sensevoice-cpu-v2", "qwen-sensevoice-cpu-v3"])
def test_switching_back_to_an_ordinary_profile_clears_every_stop_field(previous):
    paths = dict(qwen_model_dir="/public/qwen", sense_voice_dir="/public/sense",
                 streaming_model_dir="/public/giga")
    config = add_qwen_raw_stop_profile(add_qwen_verified_stop_profile(public_config(), **paths), **paths)
    selected = apply_final_stt_profile(config, previous)[0]
    assert selected["sherpa"]["asr_stop_confirmation"] == "complete_source_v1"
    back = apply_final_stt_profile(selected, "sense-voice")[0]["sherpa"]
    assert not back.get("asr_stop_confirmation") and not back.get("asr_stop_observer")
    ordinary = apply_final_stt_profile(public_config(), "sense-voice")[0]["sherpa"]
    assert "asr_stop_confirmation" not in ordinary and "asr_stop_observer" not in ordinary


@pytest.mark.parametrize("strict", [False, True])
def test_console_typing_is_answered_and_can_stop_in_both_modes(monkeypatch, capsys, strict):
    engine = ScriptedEngine()
    runtime = VoiceRuntime(engine, EchoLLM(reply="A public answer."), start_mode=Mode.ASSISTANT,
                           verified_stop_required=strict)
    runtime.start(run_bus=False)
    monkeypatch.setattr(sys, "stdin", iter(["Tell me a public story\n", "\n", "stop\n"]))
    try:
        app._run_console(runtime, engine)
    finally:
        runtime.stop()
    assert "assistant> A public answer." in capsys.readouterr().out


def test_immediate_barge_uses_the_trigger_frame_start_for_its_cause():
    """A frame's end belongs to no interval, so only its start owns the cause."""
    asked = []
    class Source:
        def cause_for_speech(self, clock):
            asked.append(clock)
            return None
    engine = SherpaOnnxEngine(SherpaConfig())
    engine._emit_capture_callback = lambda publish, **_kwargs: publish() or True
    engine._cb = EngineCallbacks(on_barge_in_result=lambda _signal: None)
    engine._verified_stop_source = Source()
    engine._emit_barge_in_callback(detected_at=1.4, speech_start_at=1.4, cause_at=1.3)
    engine._emit_barge_in_callback(detected_at=1.4, speech_start_at=1.2)
    assert asked == [1.3, 1.2]
