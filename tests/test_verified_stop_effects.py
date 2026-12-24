"""No-model/no-device measurement fixture safety and causal trace tests."""

import threading
import time
from types import SimpleNamespace as S
from tools.verified_stop_effects import (
    EffectTrace,
    BlockedPublicAssistant,
    HeldNullOutput,
    held_output_engine_type,
)


def test_trace_ignores_setup_cleanup_and_revoked_case_tokens():
    t = EffectTrace()
    assert not t.record("semantic_stop_applied")
    first = t.begin()
    assert t.record("pcm_available", token=first)
    value = t.finish()
    assert value["counts"] == {"pcm_available": 1}
    second = t.begin()
    assert not t.record("verified_applied", token=first)
    assert t.record("ordinary_preemption", token=second)
    assert t.finish()["counts"] == {"ordinary_preemption": 1}


def test_blocked_provider_cancellation_is_actual_supplied_controller_event_not_query_label():
    t = EffectTrace()
    t.begin()
    p = BlockedPublicAssistant(t)
    p.arm("A fixed public output.")
    cancel = threading.Event()
    emitted = []
    thread = threading.Thread(
        target=lambda: p(
            "PRIVATE_QUERY_NOT_A_HINT",
            {
                "cancel_event": cancel,
                "task_id": "fixture-task",
                "emit_speech": emitted.append,
            },
        )
    )
    thread.start()
    deadline = time.monotonic() + 1
    while p.seed is None and time.monotonic() < deadline:
        time.sleep(0.001)
    assert p.seed.started.wait(1) and emitted == ["A fixed public output."]
    cancel.set()
    thread.join(1)
    assert (
        not thread.is_alive() and p.seed.cancelled.is_set() and p.seed.finished.is_set()
    )
    assert t.finish()["counts"]["task_cancel_observed"] == 1


def test_output_facet_has_typed_history_but_no_sample_or_DAC_claim():
    from core.engine import TrackedSpeech, PlaybackOutcome

    trace = EffectTrace()
    trace.begin()
    engine = S(_speaking=threading.Event())
    out = HeldNullOutput(engine, trace)
    started = []
    terminal = []
    out.admit(
        TrackedSpeech("public-fragment", "Public output."),
        terminal.append,
        started.append,
    )
    assert (
        engine._speaking.is_set()
        and out.active
        and started == ["public-fragment"]
        and terminal == []
    )
    out.cut()
    assert not out.active and not engine._speaking.is_set()
    assert (
        terminal[0].outcome is PlaybackOutcome.INTERRUPTED
        and terminal[0].played_samples is None
        and terminal[0].output_sample_rate is None
    )
    assert trace.finish()["counts"]["null_output_stop"] == 1


def test_engine_wrapper_changes_output_only_and_delegates_stop():
    from core.engine import TrackedSpeech

    class Base:
        def __init__(self):
            self._speaking = threading.Event()
            self.stops = 0

        def stop_speaking(self):
            self.stops += 1

        def actual_native_replay(self):
            return "untouched"

    e = held_output_engine_type(Base)(trace=EffectTrace())
    e.speak_tracked(TrackedSpeech("one", "public"), on_terminal=lambda receipt: None)
    e.stop_speaking()
    assert e.stops == 1 and e.actual_native_replay() == "untouched"
    assert e.playback_capabilities.sample_counts is False
