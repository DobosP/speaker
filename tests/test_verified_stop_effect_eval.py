"""Actual Runtime with explicit fake models/backends; never a native quality claim."""

from types import SimpleNamespace as S
import numpy as np
import pytest
from core.engines import file_replay
from core.engines.sherpa import SherpaConfig
from core.engines._endpoint_lease import EndpointTryResult, EndpointTryStatus
from core.engines._sense_voice import SenseVoiceResult
from tools.verified_stop_effect_eval import ProductEffectSession
import threading


class Stream:
    def __init__(self):
        self.frames = 0

    def accept_waveform(self, rate, pcm):
        self.frames += len(pcm)


class Native:
    def __init__(self, text):
        self.text = text

    def create_stream(self, **kwargs):
        return Stream()

    def is_ready(self, s):
        return False

    def get_result(self, s):
        return self.text

    def is_endpoint(self, s):
        return False

    def reset(self, s):
        pass


class Primary:
    def __init__(self, text):
        self.text = text

    def create_stream(self):
        return S(accept_waveform=lambda rate, pcm: None, result=S(text=self.text))

    def decode_stream(self, s):
        pass


class Verifier:
    def __init__(self, text):
        self.text = text

    def warm(self):
        pass

    def transcribe(self, pcm, rate):
        return SenseVoiceResult(self.text, pcm.size / rate)

    def try_transcribe_warmed(self, pcm, rate, *, is_current=None):
        return EndpointTryResult(
            EndpointTryStatus.DECODED, SenseVoiceResult(self.text, pcm.size / rate)
        )


def session(monkeypatch, text, strict):
    monkeypatch.setattr(file_replay, "build_recognizer", lambda cfg: Native(text))
    monkeypatch.setattr(
        file_replay, "build_final_recognizer", lambda cfg: Primary(text)
    )
    monkeypatch.setattr(file_replay, "build_final_verifier", lambda cfg: Verifier(text))
    cfg = SherpaConfig(
        sample_rate=16000,
        asr_encoder="public",
        asr_final_backend="qwen_cpu",
        asr_final_min_sec=0,
        asr_stop_confirmation="complete_source_v1" if strict else "",
    )
    return ProductEffectSession(cfg)


def test_actual_legacy_runtime_effects_not_control_attempt_or_clipclass(monkeypatch):
    s = session(monkeypatch, "stop", False)
    try:
        value = s.replay(np.full(16000, 0.1, dtype="float32"))
        assert value["seed_cancelled"] is True and value["null_output_active"] is False
        # A completed-effect trace is mandatory; legacy CONTROL_STOP attempts
        # alone can be stale and may never be substituted as success evidence.
        assert value["counts"].get("semantic_stop_applied", 0) >= 1
        assert value["counts"].get("null_output_stop", 0) >= 1
        assert value["final_endpoint_reason_counts"] == {"max_wait": 1}
    finally:
        s.close()


def test_actual_strict_runtime_verified_stop_callback_applies_task_and_output_cut(
    monkeypatch,
):
    s = session(monkeypatch, "stop", True)
    try:
        value = s.replay(np.full(16000, 0.1, dtype="float32"))
        assert value["counts"].get("verified_applied", 0) == 1
        assert value["counts"].get("semantic_stop_applied", 0) == 1
        assert value["seed_cancelled"] is True and value["null_output_active"] is False
        assert value["verified_boundary_counts"] == {
            "callbacks": {"source_complete": 1},
            "applied": {"source_complete": 1},
        }
    finally:
        s.close()


def test_model_resident_session_resets_logically_without_restart(monkeypatch):
    s = session(monkeypatch, "stop", True)
    try:
        recognizer = s.engine._recognizer
        verifier = s.engine._final_verifier
        for _ in range(2):
            assert (
                s.replay(np.full(16000, 0.1, dtype="float32"))["counts"][
                    "verified_applied"
                ]
                == 1
            )
        assert (
            s.engine._recognizer is recognizer and s.engine._final_verifier is verifier
        )
    finally:
        s.close()


def test_real_bus_dispatches_legacy_stop_during_decode_without_caller_drain(
    monkeypatch,
):
    from always_on_agent.events import EventKind

    s = session(monkeypatch, "stop", False)
    seen = threading.Event()
    during = []
    s.runtime.bus.subscribe(
        lambda event: seen.set() if event.kind is EventKind.STOP_APPLIED else None
    )
    original = s.engine._final_recognizer.decode_stream

    def held_decode(stream):
        # A real partial has already been emitted while the caller is inside
        # replay. The production bus must apply it before this decode returns.
        during.append(seen.wait(2))
        return original(stream)

    s.engine._final_recognizer.decode_stream = held_decode
    monkeypatch.setattr(
        s.runtime.bus, "drain", lambda: pytest.fail("threaded caller drained bus")
    )
    try:
        value = s.replay(np.full(16000, 0.1, dtype="float32"))
        assert during and all(during)
        assert value["concurrent_controller_bus"] is True
        assert (
            value["_final_texts"] == ("Stop",)
            and value["_verified_applied_texts"] == ()
        )
        assert value["counts"]["semantic_stop_applied"] >= 1
    finally:
        closed = s.close()
        assert closed["controller_bus_stopped"] is True


def test_strict_scoring_texts_are_private_per_case_and_cleanup_is_explicit(monkeypatch):
    s = session(monkeypatch, "stop", True)
    for _ in range(2):
        value = s.replay(np.full(16000, 0.1, dtype="float32"))
        assert value["_final_texts"] == () and value["_verified_applied_texts"] == (
            "stop",
        )
        assert (
            value["selected_final_count"] == 0
            and value["verified_applied_text_count"] == 1
        )
    closed = s.close()
    assert closed["endpoint_leases_total"] == 0  # The model-free fakes are not leases.
    assert closed["control_worker_closed"] and closed["control_collector_closed"]
    assert closed["model_objects_unchanged"] and closed["engine_stopped"]


def test_legacy_tail_partial_clock_is_capped_to_actual_source_pcm(monkeypatch):
    s = session(monkeypatch, "stop", False)

    class TailNative(Native):
        def get_result(self, stream):
            return "stop" if stream.frames > 16000 else ""

    # Rebind before any case: this test uses pure fake resources only.
    native = TailNative("stop")
    s.engine._recognizer = native
    s.engine._stream = native.create_stream()
    s._model_objects = (native, s.engine._final_recognizer, s.engine._final_verifier)
    try:
        value = s.replay(np.full(16000, 0.1, dtype="float32"))
        assert value["first_raw_STOP_source_prefix_seconds"] == 1.0
    finally:
        s.close()


def test_public_played_reference_unknown_speaker_cannot_apply_voice_stop(monkeypatch):
    s = session(monkeypatch, "stop", True)
    try:
        value = s.replay(
            np.full(16000, 0.1, dtype="float32"), own_played_reference="Stop."
        )
        assert not value["counts"].get("semantic_stop_applied", 0)
        assert not value["counts"].get("verified_applied", 0)
        assert value["_verified_applied_texts"] == ()
    finally:
        s.close()


def test_resident_worker_outcomes_are_per_case_deltas_not_previous_confirmations():
    from tools.verified_stop_effect_eval import source_counter_delta

    before = {
        "counts": {"applied": 8},
        "worker": {"counts": {"confirmed": 8}, "active": 0, "pending": 0},
        "collector": {"counts": {}},
    }
    after = {
        "counts": {"applied": 8},
        "worker": {
            "counts": {"confirmed": 8, "not_stop": 1},
            "active": 0,
            "pending": 0,
        },
        "collector": {"counts": {"no_candidate": 1}},
    }
    value = source_counter_delta(before, after)
    assert value["counts"] == {} and value["worker_counts"] == {"not_stop": 1}
    assert value["collector_counts"] == {"no_candidate": 1}


def mocked_resolved_profile(monkeypatch, cfg):
    """Profile tooling contract only; no file/model/native construction."""
    from dataclasses import asdict
    import core.config as config
    import core.performance as performance

    monkeypatch.setattr(config, "load_config", lambda *a, **kw: {"sherpa": asdict(cfg)})
    monkeypatch.setattr(config, "apply_device_profile", lambda value, *a, **kw: value)
    monkeypatch.setattr(performance, "apply_performance_mode", lambda value, *a, **kw: (value, {}))
    metadata = object()
    monkeypatch.setattr(config, "apply_final_stt_profile", lambda value, name: (value, metadata))
    return metadata


def test_v3_resolver_is_explicit_and_requires_raw_observer(monkeypatch, tmp_path):
    from tools.verified_stop_effect_eval import resolve_profile, PROFILES, OPTIONAL_PROFILES
    cfg = SherpaConfig(provider="cpu", asr_num_threads=2,
        asr_final_backend="qwen_cpu", asr_final_verifier_backend="sense_voice",
        asr_final_verifier_cpu_threads=2, asr_stop_confirmation="complete_source_v1",
        asr_stop_observer="silero_raw_v4")
    metadata = mocked_resolved_profile(monkeypatch, cfg)
    resolved, actual = resolve_profile(tmp_path, tmp_path, "qwen-sensevoice-cpu-v3")
    assert actual is metadata and resolved.asr_stop_observer == "silero_raw_v4"
    assert PROFILES == ("qwen-sensevoice-cpu", "qwen-sensevoice-cpu-v2")
    assert OPTIONAL_PROFILES == ("qwen-sensevoice-cpu-v3",)
    with pytest.raises(ValueError, match="observer_mismatch"):
        resolve_profile(tmp_path, tmp_path, "qwen-sensevoice-cpu-v2")


@pytest.mark.parametrize("observer", ["", "admitted_vad", None])
def test_v3_resolver_does_not_silently_use_legacy_observer(monkeypatch, tmp_path, observer):
    from tools.verified_stop_effect_eval import resolve_profile
    cfg = SherpaConfig(provider="cpu", asr_num_threads=2,
        asr_final_backend="qwen_cpu", asr_final_verifier_backend="sense_voice",
        asr_final_verifier_cpu_threads=2, asr_stop_confirmation="complete_source_v1",
        asr_stop_observer=observer)
    mocked_resolved_profile(monkeypatch, cfg)
    with pytest.raises(ValueError, match="observer_mismatch"):
        resolve_profile(tmp_path, tmp_path, "qwen-sensevoice-cpu-v3")
