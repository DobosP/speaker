"""Known TTS echo cannot regain semantic STOP authority through partial events."""
from __future__ import annotations

import threading
import time

import pytest

from always_on_agent.acoustic import AcousticLineage, AcousticSource, AcousticSpan
from always_on_agent.events import EventKind, Mode
from always_on_agent.speech_analyzer import _STOP_PHRASES, exact_control_class
from core.addressing import ACT
from core.engine import CommandDetection, PartialTranscript
from core.engines.scripted import ScriptedEngine
from core.llm import EchoLLM
from core.resume import ResumeConfig
from core.runtime import VoiceRuntime


class CountingEngine(ScriptedEngine):
    def __init__(self, **kwargs):
        self.stop_calls = 0
        super().__init__(**kwargs)

    def stop_speaking(self):
        self.stop_calls += 1
        super().stop_speaking()


def playing(*, echo_enabled=True):
    engine = CountingEngine(hold_speech=True)
    runtime = VoiceRuntime(
        engine, EchoLLM(reply="An ongoing answer."), start_mode=Mode.ASSISTANT,
        resume_config=ResumeConfig(echo_guard_enabled=echo_enabled),
        partial_stop_identity=True,
    )
    runtime.start(run_bus=False)
    engine.final("Tell me a story")
    assert runtime.wait_idle(include_playback=False)
    assert engine.is_speaking
    return runtime, engine


def heard(runtime, phrase):
    # Exercise the real ResumeTracker and its receipt/end window, rather than
    # mocking preview_self_echo to force a classification.
    tracker = runtime._resume
    tracker.stage_playback("heard-echo-fixture", phrase)
    tracker.note_playback_started("heard-echo-fixture")
    tracker.note_playback_receipt("heard-echo-fixture", phrase, played=True)
    tracker.note_playback_end()


def observed_partial(engine, text):
    # Production capture uses typed acoustic lineage; an unscoped text-only
    # STOP is deliberately rejected by EventBus before semantic dispatch.
    lineage = AcousticLineage.single(AcousticSpan(
        stream_id="echo-fence", utterance_id="admitted-partial",
        source=AcousticSource.SCRIPTED, turn_index=1,
    ))
    engine.partial_result(PartialTranscript(text, lineage, 0))


def generations(runtime):
    return runtime._latest_input_arrival_generation(), runtime.supervisor.input_epoch


def assert_echo_stop_preserves_playing_reply(phrase, rendered):
    runtime, engine = playing()
    seen = []
    runtime.bus.subscribe(seen.append)
    try:
        heard(runtime, phrase)
        assert runtime._resume.preview_self_echo(rendered)
        assert exact_control_class(rendered) == ("stop", "")
        before_generation = generations(runtime)
        before_stops = engine.stop_calls
        before_dropped = runtime._resume.echo_dropped
        observed_partial(engine, rendered)
        runtime.bus.drain()
        # This checks the actual downstream effect, not just a missing metric.
        assert engine.is_speaking
        assert engine.stop_calls == before_stops
        assert generations(runtime) == before_generation
        assert EventKind.STT_PARTIAL not in {event.kind for event in seen}
        assert EventKind.CONTROL_STOP not in {event.kind for event in seen}
        assert runtime._resume.echo_dropped == before_dropped  # preview is observational
    finally:
        runtime.stop()


def test_recent_spoken_stop_echo_partial_cannot_cancel_active_reply():
    assert_echo_stop_preserves_playing_reply("Stop.", "Stop")


@pytest.mark.parametrize("phrase", sorted(_STOP_PHRASES))
@pytest.mark.parametrize("rendering", ["plain", "punctuated"])
def test_all_existing_semantic_stop_aliases_obey_confirmed_echo_veto(phrase, rendering):
    rendered = phrase if rendering == "plain" else "  " + phrase.upper() + "!  "
    assert_echo_stop_preserves_playing_reply(phrase, rendered)


class BlockingAddressing:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def classify(self, _text, recent=()):
        self.entered.set()
        assert self.release.wait(2)
        return ACT


def test_known_stop_echo_partial_does_not_retire_blocked_preprocessing(monkeypatch):
    gate = BlockingAddressing()
    engine = CountingEngine()
    runtime = VoiceRuntime(
        engine, EchoLLM(reply="Still answering."), addressing=gate,
        resume_config=ResumeConfig(echo_guard_enabled=True),
        partial_stop_identity=True,
    )
    runtime.start(run_bus=False)
    seen, dispatcher_calls = [], []
    runtime.bus.subscribe(seen.append)
    try:
        engine.final("Tell me a story")
        assert gate.entered.wait(1)
        heard(runtime, "Stop.")
        assert runtime._resume.preview_self_echo("Stop")
        dispatcher = runtime._dispatcher
        assert dispatcher is not None
        for method in ("note_partial", "cancel_pending"):
            original = getattr(dispatcher, method)
            def record(*args, _method=method, _original=original, **kwargs):
                dispatcher_calls.append(_method)
                return _original(*args, **kwargs)
            monkeypatch.setattr(dispatcher, method, record)
        before_generation, before_stops = generations(runtime), engine.stop_calls
        observed_partial(engine, "Stop")
        runtime.bus.drain()
        assert generations(runtime) == before_generation
        assert engine.stop_calls == before_stops
        assert dispatcher_calls == []
        assert EventKind.STT_PARTIAL not in {event.kind for event in seen}
        assert EventKind.CONTROL_STOP not in {event.kind for event in seen}
        gate.release.set()
        assert runtime.wait_idle(timeout=2)
        assert engine.spoken == ["Still answering."]
    finally:
        gate.release.set()
        runtime.stop()




def test_engine_attested_closed_stop_still_acts_despite_echo_history():
    runtime, engine = playing()
    seen = []
    runtime.bus.subscribe(seen.append)
    try:
        heard(runtime, "Stop.")
        assert runtime._resume.preview_self_echo("Stop")
        callback = engine._cb.on_control_stop_result
        assert callback is not None
        callback(CommandDetection("stop"))
        runtime.bus.drain()
        assert not engine.is_speaking
        assert EventKind.CONTROL_STOP in {event.kind for event in seen}
    finally:
        runtime.stop()


@pytest.mark.parametrize("phrase", ["A familiar phrase.", "yes", "research mode"])
def test_nonstop_echo_partial_retains_existing_observation_without_preemption(phrase):
    runtime, engine = playing()
    seen = []
    runtime.bus.subscribe(seen.append)
    try:
        heard(runtime, phrase)
        assert runtime._resume.preview_self_echo(phrase)
        assert exact_control_class(phrase) != ("stop", "")
        before_generation, before_stops = generations(runtime), engine.stop_calls
        observed_partial(engine, phrase)
        runtime.bus.drain()
        assert engine.is_speaking
        assert engine.stop_calls == before_stops
        assert generations(runtime) == before_generation
        assert sum(event.kind is EventKind.STT_PARTIAL for event in seen) == 1
        assert runtime.supervisor.state.mode is Mode.ASSISTANT
    finally:
        runtime.stop()


def test_stale_stop_partial_is_rejected_before_echo_preview(monkeypatch):
    runtime, engine = playing()
    seen = []
    runtime.bus.subscribe(seen.append)
    lineage = AcousticLineage.single(AcousticSpan(
        stream_id="echo-fence", utterance_id="closed", source=AcousticSource.SCRIPTED,
    ))
    try:
        assert runtime._acoustic_revisions.accept(lineage, 2, final=True)
        def forbidden(_text):
            raise AssertionError("stale partial reached echo preview")
        monkeypatch.setattr(runtime._resume, "preview_self_echo", forbidden)
        before_generation, before_stops = generations(runtime), engine.stop_calls
        engine.partial_result(PartialTranscript("Stop", lineage, 1))
        runtime.bus.drain()
        assert engine.is_speaking
        assert engine.stop_calls == before_stops
        assert generations(runtime) == before_generation
        assert seen == []
    finally:
        runtime.stop()


def test_shutdown_stop_partial_is_rejected_before_echo_preview(monkeypatch):
    runtime, engine = playing()
    runtime.stop()
    seen = []
    runtime.bus.subscribe(seen.append)
    def forbidden(_text):
        raise AssertionError("shutdown partial reached echo preview")
    monkeypatch.setattr(runtime._resume, "preview_self_echo", forbidden)
    before_generation, before_stops = generations(runtime), engine.stop_calls
    observed_partial(engine, "Stop")
    runtime.bus.drain()
    assert engine.stop_calls == before_stops
    assert generations(runtime) == before_generation
    assert seen == []
