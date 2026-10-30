"""Real generation/ticket semantics with no model, soundcard or Runtime effects."""
from types import SimpleNamespace
import threading
import time

from core.engine import PlaybackOutcome, TrackedSpeech
from core.engines.sherpa import SherpaConfig, SherpaOnnxEngine
from tools.verified_stop_source_output import source_output_engine_type


def wait_for(predicate):
    end = time.monotonic() + 2
    while not predicate():
        assert time.monotonic() < end
        time.sleep(.002)


def setup():
    events = []
    class Trace:
        def record(self, stage, **kwargs):
            assert not engine._receipt_lock._is_owned()
            events.append((stage, kwargs))
    engine = source_output_engine_type(SherpaOnnxEngine)(SherpaConfig(), trace=Trace())
    engine._running.set()
    context = object()
    history = SimpleNamespace(fragment_context=lambda fragment: context)
    cuts = []
    def cut(fragment, original_context, at):
        assert not engine._receipt_lock._is_owned()
        cuts.append((fragment, original_context, at))
    engine.held_output.bind_runtime(SimpleNamespace(_playback_history=history), cut)
    return engine, history, context, cuts, events


def callbacks(engine):
    started, terminal = [], []
    def on_started(fragment):
        assert not engine._receipt_lock._is_owned()
        started.append(fragment)
    def on_terminal(receipt):
        assert not engine._receipt_lock._is_owned()
        terminal.append(receipt)
    return started, terminal, on_started, on_terminal


def test_actual_generation_start_and_exact_cut_dispatch_outside_receipt_lock():
    engine, _, context, cuts, _ = setup()
    started, terminal, on_started, on_terminal = callbacks(engine)
    try:
        engine._stop_speaking.set()
        engine.speak_tracked(TrackedSpeech("public-fragment", "A public answer."),
            on_started=on_started, on_terminal=on_terminal)
        wait_for(lambda: bool(started))
        assert engine._playback_generation == 1 and engine.held_output.active
        assert engine._speaking.is_set() and not engine._stop_speaking.is_set()
        engine.stop_speaking()
        wait_for(lambda: bool(terminal))
        assert not engine.held_output.active and not engine._speaking.is_set()
        assert engine._stop_speaking.is_set()
        assert len(cuts) == 1 and cuts[0][:2] == ("public-fragment", context)
        assert len(started) == len(terminal) == 1
        assert terminal[0].outcome is PlaybackOutcome.INTERRUPTED
    finally:
        engine.stop()


def test_cut_during_external_history_lookup_cannot_borrow_new_generation():
    engine, history, context, cuts, _ = setup()
    started, terminal, on_started, on_terminal = callbacks(engine)
    entered, release = threading.Event(), threading.Event()
    failures = []
    def lookup(fragment):
        entered.set()
        assert release.wait(3)
        return context
    history.fragment_context = lookup
    def admit():
        try:
            engine.speak_tracked(TrackedSpeech("public-stale", "A public answer."),
                on_started=on_started, on_terminal=on_terminal)
        except BaseException as error:
            failures.append(type(error).__name__)
    thread = threading.Thread(target=admit)
    try:
        thread.start()
        assert entered.wait(2)
        engine.stop_speaking()
        release.set()
        thread.join(2)
        assert not thread.is_alive() and not failures
        wait_for(lambda: bool(terminal))
        assert not started and not cuts and engine._playback_generation == 0
        assert not engine.held_output.active and not engine._speaking.is_set()
        assert engine._stop_speaking.is_set() and engine._now_playing == ""
        assert terminal[0].outcome is PlaybackOutcome.DROPPED
    finally:
        release.set()
        thread.join(2)
        engine.stop()


def test_cut_after_real_begin_before_slot_binding_cannot_resurrect(monkeypatch):
    engine, _, _, cuts, _ = setup()
    started, terminal, on_started, on_terminal = callbacks(engine)
    entered, release = threading.Event(), threading.Event()
    original = engine._begin_playback_run_if_current
    def begin(generation):
        value = original(generation)
        entered.set()
        assert release.wait(3)
        return value
    monkeypatch.setattr(engine, "_begin_playback_run_if_current", begin)
    thread = threading.Thread(target=lambda: engine.speak_tracked(
        TrackedSpeech("public-cut", "A public answer."),
        on_started=on_started, on_terminal=on_terminal))
    try:
        thread.start()
        assert entered.wait(2)
        engine.stop_speaking()
        release.set()
        thread.join(2)
        wait_for(lambda: bool(terminal))
        assert not thread.is_alive() and not started and not cuts
        assert not engine.held_output.active and not engine._speaking.is_set()
        assert engine._stop_speaking.is_set() and engine._now_playing == ""
    finally:
        release.set()
        thread.join(2)
        engine.stop()
