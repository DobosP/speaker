"""Strict effectful FileReplay source wiring with actual collector/worker, model doubles."""

from __future__ import annotations
import ast
import subprocess
from pathlib import Path
from types import SimpleNamespace as S
import numpy as np
import pytest
from always_on_agent.acoustic import AcousticSource, EndpointReason
from always_on_agent.input_causes import InputCauseRegistry
from core.engine import EngineCallbacks, OwnerVerification, StopBoundaryKind
from core.engines import file_replay as m
from core.engines._endpoint_lease import EndpointTryResult, EndpointTryStatus
from core.engines._sense_voice import SenseVoiceResult
from core.engines.sherpa import SherpaConfig


class Stream:
    def __init__(self):
        self.frames = 0

    def accept_waveform(self, rate, pcm):
        self.frames += len(pcm)


class Native:
    def __init__(self, text):
        self.text = text
        self.created = 0
        self.finished = 0

    def create_stream(self, **kwargs):
        self.created += 1
        return Stream()

    def is_ready(self, s):
        return False

    def decode_stream(self, s):
        raise AssertionError("not ready")

    def get_result(self, s):
        return self.text

    def is_endpoint(self, s):
        return False

    def reset(self, s):
        pass


class Primary:
    def __init__(self, text):
        self.text = text
        self.calls = 0

    def create_stream(self):
        return S(accept_waveform=lambda rate, pcm: None, result=S(text=self.text))

    def decode_stream(self, s):
        self.calls += 1


class Verifier:
    def __init__(self, text):
        self.text = text
        self.calls = 0
        self.warms = 0
        self.seen = []

    def warm(self):
        self.warms += 1

    def try_transcribe_warmed(self, pcm, rate, *, is_current=None):
        assert is_current is None or is_current()
        self.calls += 1
        self.seen.append(np.array(pcm, copy=True))
        return EndpointTryResult(
            EndpointTryStatus.DECODED, SenseVoiceResult(self.text, pcm.size / rate)
        )

    def transcribe(self, pcm, rate):
        return SenseVoiceResult(self.text, pcm.size / rate)


@pytest.fixture
def build(monkeypatch):
    engines = []

    def make(raw="stop", vote="Stop.", accepted=True):
        native = Native(raw)
        primary = Primary(raw)
        verifier = Verifier(vote)
        registry = InputCauseRegistry()
        published = []
        finals = []
        partials = []
        monkeypatch.setattr(m, "build_recognizer", lambda cfg: native)
        monkeypatch.setattr(m, "build_final_recognizer", lambda cfg: primary)
        monkeypatch.setattr(m, "build_final_verifier", lambda cfg: verifier)
        cfg = SherpaConfig(
            sample_rate=16000,
            asr_encoder="public",
            asr_stop_confirmation="complete_source_v1",
            asr_final_backend="qwen_cpu",
            asr_final_min_sec=0,
        )
        engine = m.FileReplayEngine(cfg, asr_only=True)

        def publish(result):
            published.append(result)
            return accepted

        engine.start(
            EngineCallbacks(
                input_observer=registry.observer,
                on_verified_stop_result=publish,
                on_final_result=finals.append,
                on_partial_result=partials.append,
            )
        )
        engines.append(engine)
        return S(
            engine=engine,
            native=native,
            primary=primary,
            verifier=verifier,
            registry=registry,
            published=published,
            finals=finals,
            partials=partials,
        )

    yield make
    for engine in engines:
        engine.stop()


def test_complete_existing_raw_stop_verifies_on_all_original_pcm_and_skips_primary_only_when_applied(
    build,
):
    h = build()
    pcm = np.linspace(0.01, 0.1, 7988, dtype="float32")
    h.engine.replay_samples(pcm, 16000)
    assert h.primary.calls == 0 and len(h.published) == 1 and h.finals == []
    result = h.published[0]
    assert result.boundary is StopBoundaryKind.SOURCE_COMPLETE
    assert all(
        span.source is AcousticSource.FILE_REPLAY for span in result.acoustic.spans
    )
    assert all(
        span.endpoint_reason is EndpointReason.UNKNOWN for span in result.acoustic.spans
    )
    assert (
        result.owned_samples == len(pcm)
        and result.speaker_verification is OwnerVerification.UNKNOWN
    )
    assert len(h.verifier.seen) == 1 and np.array_equal(h.verifier.seen[0], pcm)
    assert h.engine.wait_verified_stop_idle(1)
    assert h.engine.verified_stop_snapshot()["worker"]["counts"]["confirmed"] == 1


def test_vetoed_raw_stop_runs_ordinary_primary_and_carries_same_source_cause(build):
    h = build(vote="Stopwatch.")
    h.engine.replay_samples(np.full(16000, 0.1, dtype="float32"), 16000)
    assert h.published == [] and h.primary.calls == 1 and len(h.finals) == 1
    assert h.finals[0].input_cause is h.engine._verified_current_cause
    assert h.engine.verified_stop_snapshot()["worker"]["counts"]["not_stop"] == 1


def test_unapplied_publisher_never_claims_primary_skip(build):
    h = build(accepted=False)
    h.engine.replay_samples(np.full(16000, 0.1, dtype="float32"), 16000)
    assert len(h.published) == 1 and h.primary.calls == 1
    assert (
        h.engine.verified_stop_snapshot()["counts"].get(
            "ordinary_primary_skipped_after_applied_stop", 0
        )
        == 0
    )


def test_unknown_simulated_played_reference_rejects_without_model_hint(build):
    h = build()
    h.engine.set_simulated_played_reference("A fixed public rendered reference.")
    h.engine.replay_samples(np.full(16000, 0.1, dtype="float32"), 16000)
    assert h.published == [] and h.primary.calls == 1
    assert (
        h.engine.verified_stop_snapshot()["counts"]["simulated_reference_rejected"] == 1
    )


def test_verified_owner_simulated_state_can_disambiguate_reference_without_biometric_claim(
    build,
):
    h = build()
    h.engine.set_simulated_played_reference("Stop.")
    h.engine._replay_speaker_verification = OwnerVerification.VERIFIED
    h.engine.replay_samples(np.full(16000, 0.1, dtype="float32"), 16000)
    assert (
        len(h.published) == 1
        and h.published[0].speaker_verification is OwnerVerification.VERIFIED
    )


def test_logical_reset_reuses_resident_models_and_rotates_cause(build):
    h = build()
    pcm = np.full(16000, 0.1, dtype="float32")
    h.engine.replay_samples(pcm, 16000)
    first = h.published[0].input_cause
    assert h.engine.reset_verified_stop_case()
    h.engine.replay_samples(pcm, 16000)
    assert len(h.published) == 2 and h.published[1].input_cause is not first
    assert h.verifier.warms == 1 and h.verifier.calls == 2


def test_strict_start_without_runtime_ports_refuses_before_model_construction(
    monkeypatch,
):
    monkeypatch.setattr(
        m,
        "build_recognizer",
        lambda cfg: pytest.fail("must refuse before model construction"),
    )
    engine = m.FileReplayEngine(
        SherpaConfig(asr_stop_confirmation="complete_source_v1"), asr_only=True
    )
    with pytest.raises(RuntimeError):
        engine.start(EngineCallbacks())


def test_data_only_evaluator_methods_are_ast_unchanged():
    root = Path(m.__file__).resolve().parents[2]
    old = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "show",
            "cf4095c4e40a66d56042128286d2f32bb068dd24:core/engines/file_replay.py",
        ],
        capture_output=True,
        check=True,
    ).stdout

    def methods(text):
        cls = next(
            n
            for n in ast.parse(text).body
            if isinstance(n, ast.ClassDef) and n.name == "FileReplayEngine"
        )
        return {
            n.name: ast.dump(n, include_attributes=False)
            for n in cls.body
            if isinstance(n, ast.FunctionDef)
        }

    before, after = methods(old), methods(Path(m.__file__).read_text())
    for name in ("evaluate_samples", "_decode_samples", "_decode_samples_impl"):
        assert before[name] == after[name]


def test_duplicate_strict_start_during_entered_verification_never_rebuilds_or_retires(
    build, monkeypatch
):
    import threading

    h = build()
    entered = threading.Event()
    release = threading.Event()
    done = threading.Event()
    errors = []
    original = h.verifier.try_transcribe_warmed

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(2)
        return original(*args, **kwargs)

    h.verifier.try_transcribe_warmed = blocked

    def owner():
        try:
            h.engine.replay_samples(np.full(16000, 0.1, dtype="float32"), 16000)
        except BaseException as exc:
            errors.append(type(exc).__name__)
        finally:
            h.engine.stop()
            done.set()

    thread = threading.Thread(target=owner)
    thread.start()
    assert entered.wait(2)
    monkeypatch.setattr(
        m,
        "build_recognizer",
        lambda cfg: pytest.fail("duplicate must not build models"),
    )
    monkeypatch.setattr(
        m,
        "retire_endpoint_models",
        lambda *a: pytest.fail("duplicate must not retire live models"),
    )
    try:
        with pytest.raises(RuntimeError):
            h.engine.start(h.engine._cb)
    finally:
        monkeypatch.undo()
        release.set()
    assert done.wait(3)
    thread.join(1)
    assert errors == [] and not thread.is_alive()


def test_same_owner_closed_stop_allows_fresh_start(build):
    h = build()
    callbacks = h.engine._cb
    h.engine.replay_samples(np.full(16000, 0.1, dtype="float32"), 16000)
    h.engine.stop()
    assert h.engine.verified_stop_snapshot()["worker"]["closed"] is True
    assert h.engine.verified_stop_snapshot()["collector"]["closed"] is True
    h.engine.start(callbacks)
    h.engine.replay_samples(np.full(16000, 0.1, dtype="float32"), 16000)
    assert len(h.published) == 2 and h.verifier.warms == 2


def test_acoustic_receipt_is_minted_by_ingestion_owner_before_worker_vote(
    build, monkeypatch
):
    import threading

    h = build()
    owners = []
    original = m.AcousticTurnTracker

    class ObservedTracker(original):
        def __init__(self, *args, **kwargs):
            owners.append(threading.current_thread())
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(m, "AcousticTurnTracker", ObservedTracker)
    original_vote = h.verifier.try_transcribe_warmed

    def vote(*args, **kwargs):
        assert h.engine._verified_acoustic_receipt is not None
        return original_vote(*args, **kwargs)

    h.verifier.try_transcribe_warmed = vote
    owner = threading.current_thread()
    h.engine.replay_samples(np.full(16000, 0.1, dtype="float32"), 16000)
    assert owners == [owner] and len(h.published) == 1


@pytest.mark.parametrize('strict',[False,True])
def test_independent_recording_reset_replaces_encoder_stream_but_keeps_resident_models(build, strict):
    h=build()
    # Default/legacy replay also uses this explicit logical source port. No
    # existing ordinary replay/evaluate transport method is changed.
    if not strict:
        h.engine._close_verified_stop()
        h.engine.config.asr_stop_confirmation=''
    old_stream=h.engine._stream
    identities=(h.engine._recognizer,h.engine._final_recognizer,h.engine._final_verifier)
    assert h.engine.reset_verified_stop_case()
    assert h.engine._stream is not old_stream and h.engine._stream.frames==0
    assert identities==(h.engine._recognizer,h.engine._final_recognizer,h.engine._final_verifier)
    assert h.engine.reset_verified_stop_case()
    assert h.engine._stream is not old_stream
