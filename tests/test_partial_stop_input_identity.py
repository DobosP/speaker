"""A partial STOP owns its producer input scope, never the previous final's trust."""
from __future__ import annotations

import time

import pytest

from always_on_agent.acoustic import AcousticLineage, AcousticSource, AcousticSpan
from always_on_agent.events import AgentEvent, EventKind, Mode
from always_on_agent.supervisor import AgentSupervisor
from core.engine import CommandDetection, FinalTranscript, PartialTranscript
from core.engines.scripted import ScriptedEngine
from core.llm import EchoLLM
from core.runtime import VoiceRuntime


class CountingEngine(ScriptedEngine):
    def __init__(self):
        self.stop_calls = 0
        super().__init__(hold_speech=True)

    def stop_speaking(self):
        self.stop_calls += 1
        super().stop_speaking()


def acoustic(turn=1):
    return AcousticLineage.single(AcousticSpan(
        stream_id="partial-input-fixture", utterance_id=f"public-turn-{turn}",
        source=AcousticSource.SCRIPTED, turn_index=turn,
    ))


def playing():
    engine = CountingEngine()
    runtime = VoiceRuntime(engine, EchoLLM(reply="An ongoing answer."), start_mode=Mode.ASSISTANT,
                           partial_stop_identity=True)
    runtime.start(run_bus=False)
    engine.final("Tell me a public story")
    assert runtime.wait_idle(include_playback=False)
    assert engine.is_speaking and runtime.supervisor.state.turn_metadata.get("input_generation") is not None
    return runtime, engine


def partial(engine, text="Stop", *, turn=1, revision=0):
    engine.partial_result(PartialTranscript(text, acoustic(turn), revision))


def capture_partial(runtime, engine, text="Stop", *, turn=1, revision=0):
    pending = []
    publish = runtime.bus.publish
    def hold(event):
        if event.kind is EventKind.STT_PARTIAL:
            pending.append(event)
        else:
            return publish(event)
    runtime.bus.publish = hold
    try:
        partial(engine, text, turn=turn, revision=revision)
    finally:
        runtime.bus.publish = publish
    assert len(pending) == 1
    return pending[0]


def next_answer(runtime, engine):
    engine.finish_speaking()
    assert runtime.wait_idle()
    engine.final("Tell me about public mountains")
    assert runtime.wait_idle(include_playback=False)
    assert engine.is_speaking


def test_normal_answer_then_novel_typed_partial_stop_cancels_playback():
    runtime, engine = playing()
    seen = []; runtime.bus.subscribe(seen.append)
    try:
        before = engine.stop_calls
        partial(engine)
        runtime.bus.drain()
        assert not engine.is_speaking
        assert engine.stop_calls == before + 1
        [event] = [e for e in seen if e.kind is EventKind.CONTROL_STOP]
        assert event.payload["input_generation"] > 1
        assert event.payload["input_epoch"] == 0
    finally:
        runtime.stop()


def test_queued_old_partial_stop_cannot_borrow_newer_final_scope():
    runtime, engine = playing()
    try:
        old = capture_partial(runtime, engine)
        next_answer(runtime, engine)
        before = engine.stop_calls
        runtime.bus.publish(old); runtime.bus.drain()
        assert engine.is_speaking and engine.stop_calls == before
        assert old.payload["input_generation"] < runtime.supervisor.latest_arrival_generation
    finally:
        runtime.stop()


def test_later_update_reuses_original_fence_identity_without_new_generation():
    runtime, engine = playing()
    try:
        first = capture_partial(runtime, engine, "ordinary words", revision=0)
        second = capture_partial(runtime, engine, "Stop", revision=1)
        assert first.payload["input_generation"] == second.payload["input_generation"]
        assert first.payload["input_epoch"] == second.payload["input_epoch"]
        assert second.payload["input_generation"] == runtime.supervisor.latest_arrival_generation
        runtime.bus.publish(second); runtime.bus.drain()
        assert not engine.is_speaking
    finally:
        runtime.stop()


def test_existing_fence_epoch_is_not_rebased_after_external_cancellation():
    runtime, engine = playing()
    seen = []; runtime.bus.subscribe(seen.append)
    try:
        first = capture_partial(runtime, engine, "ordinary words", revision=0)
        runtime.supervisor.cancel_all()
        partial(engine, "Stop", revision=1)
        runtime.bus.drain()
        assert runtime._partial_fence_input_epoch == first.payload["input_epoch"] < runtime.supervisor.input_epoch
        assert runtime._partial_fence_generation == first.payload["input_generation"]
        assert not any(e.kind is EventKind.CONTROL_STOP for e in seen)
    finally:
        runtime.stop()


def test_duplicate_scoped_partial_can_apply_at_most_one_stop():
    runtime, engine = playing()
    try:
        event = capture_partial(runtime, engine)
        before = engine.stop_calls
        runtime.bus.publish(event); runtime.bus.publish(event); runtime.bus.drain()
        assert not engine.is_speaking and engine.stop_calls == before + 1
    finally:
        runtime.stop()


def test_newer_nonstop_revision_makes_queued_stop_observation_stale():
    runtime, engine = playing()
    try:
        old = capture_partial(runtime, engine, "Stop", revision=0)
        capture_partial(runtime, engine, "ordinary continuing words", revision=1)
        before = engine.stop_calls
        runtime.bus.publish(old); runtime.bus.drain()
        assert engine.is_speaking and engine.stop_calls == before
    finally:
        runtime.stop()


def test_applied_stop_closes_old_acoustic_final_before_next_answer():
    runtime, engine = playing()
    try:
        partial(engine, turn=1, revision=0)
        runtime.bus.drain()
        assert not engine.is_speaking
        next_answer(runtime, engine)
        before = runtime._latest_input_arrival_generation(), engine.stop_calls
        engine.final_result(FinalTranscript("old delayed words", acoustic=acoustic(1), revision=1))
        runtime.bus.drain()
        assert (runtime._latest_input_arrival_generation(), engine.stop_calls) == before
        assert engine.is_speaking
    finally:
        runtime.stop()


def test_shutdown_partial_still_has_no_effect():
    runtime, engine = playing()
    runtime.stop()
    before = engine.stop_calls, runtime._latest_input_arrival_generation()
    partial(engine)
    runtime.bus.drain()
    assert (engine.stop_calls, runtime._latest_input_arrival_generation()) == before


def test_engine_attested_stop_remains_independent_of_prior_final_metadata():
    runtime, engine = playing()
    try:
        before = engine.stop_calls
        runtime._on_control_stop_result(CommandDetection("stop", acoustic(1), 0))
        runtime.bus.drain()
        assert not engine.is_speaking and engine.stop_calls == before + 1
    finally:
        runtime.stop()


@pytest.mark.parametrize("payload", [
    {"input_generation": 3}, {"input_epoch": 0},
    {"input_generation": True, "input_epoch": 0},
    {"input_generation": "3", "input_epoch": 0},
    {"input_generation": 3.0, "input_epoch": 0},
    {"input_generation": 3, "input_epoch": False},
    {"input_generation": 0, "input_epoch": 0},
    {"input_generation": 3, "input_epoch": -1},
])
def test_malformed_attempted_partial_scope_cannot_become_unscoped_stop(payload):
    supervisor = AgentSupervisor(runtime_owns_stop=True)
    supervisor.note_input_arrival(3)
    seen = []; supervisor.publish = seen.append
    event = AgentEvent.partial("Stop", acoustic=acoustic(1), revision=0)
    event.payload.update(payload)
    supervisor.handle_event(event)
    assert not any(e.kind is EventKind.CONTROL_STOP for e in seen)


def test_scoped_partial_stop_preserves_final_turn_metadata_and_owner_bits():
    supervisor = AgentSupervisor(runtime_owns_stop=True)
    supervisor.note_input_arrival(3)
    metadata = {"input_generation": 1, "input_epoch": 0, "direct_user_instruction": True,
                "reserved_continuation": True, "retained_prompt_context": True}
    supervisor.state.turn_metadata = metadata.copy()
    supervisor.state.turn_owner_verified = True
    supervisor.state.turn_origin = "live_audio"
    seen = []; supervisor.publish = seen.append
    event = AgentEvent.partial("Stop", acoustic=acoustic(1), revision=0,
                               input_generation=3, input_epoch=0)
    supervisor.handle_event(event)
    [stop] = [e for e in seen if e.kind is EventKind.CONTROL_STOP]
    assert (stop.payload["input_generation"], stop.payload["input_epoch"]) == (3, 0)
    assert supervisor.state.turn_metadata == metadata
    assert supervisor.state.turn_owner_verified is True and supervisor.state.turn_origin == "live_audio"
    assert not {"owner_verified", "origin", "direct_user_instruction", "metadata"} & set(stop.payload)


def test_unscoped_stop_partial_stays_rejected_by_event_bus():
    runtime, engine = playing()
    try:
        before = engine.stop_calls
        engine.partial("Stop")
        runtime.bus.drain()
        assert engine.is_speaking and engine.stop_calls == before
        assert runtime.bus.stats().rejected_unscoped_control >= 1
    finally:
        runtime.stop()


def test_old_open_acoustic_span_cannot_claim_replacement_fence():
    runtime, engine = playing()
    try:
        old = capture_partial(runtime, engine, "ordinary words", turn=1, revision=0)
        next_answer(runtime, engine)
        before = runtime._latest_input_arrival_generation(), engine.stop_calls
        partial(engine, "Stop", turn=1, revision=1)
        runtime.bus.drain()
        assert (runtime._latest_input_arrival_generation(), engine.stop_calls) == before
        assert engine.is_speaking
        assert old.payload["input_generation"] < before[0]
    finally:
        runtime.stop()


def test_old_previously_ambient_span_cannot_claim_new_input(monkeypatch):
    runtime, engine = playing()
    try:
        monkeypatch.setattr(runtime, "_has_conversation_cue", lambda text, **kw: text == "Stop")
        partial(engine, "room words", turn=1, revision=0)
        runtime.bus.drain()
        assert runtime._latest_input_arrival_generation() == 1
        next_answer(runtime, engine)
        before = runtime._latest_input_arrival_generation(), engine.stop_calls
        partial(engine, "Stop", turn=1, revision=1)
        runtime.bus.drain()
        assert (runtime._latest_input_arrival_generation(), engine.stop_calls) == before
        assert engine.is_speaking
    finally:
        runtime.stop()


def test_revision_gate_scope_is_once_only_and_exact_observed_close():
    from core.input_lineage import AcousticRevisionGate
    gate = AcousticRevisionGate()
    line = acoustic(1)
    assert gate.accept(line, 0, final=False, input_cursor=(1, 0))
    assert gate.observed_partial_scope(line, 0, (1, 0)) is None
    assert gate.bind_observed_partial_scope(line, 0, (1, 0), (2, 0))
    assert gate.accept(line, 1, final=False, input_cursor=(3, 1))
    assert gate.observed_partial_scope(line, 1, (3, 1)) == (2, 0)
    assert not gate.bind_observed_partial_scope(line, 1, (3, 1), (3, 1))
    assert not gate.close_observed_partial(line, 0, input_scope=(2, 0))
    assert not gate.close_observed_partial(line, 1, input_scope=(3, 1))
    assert gate.close_observed_partial(line, 1, input_scope=(2, 0))
    assert not gate.accept(line, 2, final=True)


def test_ambient_revision_receipt_cannot_be_bound_after_intervening_input():
    from core.input_lineage import AcousticRevisionGate
    gate = AcousticRevisionGate(); line = acoustic(1)
    assert gate.accept(line, 0, final=False, input_cursor=(1, 0))
    assert gate.accept(line, 1, final=False, input_cursor=(2, 0))
    with pytest.raises(ValueError):
        gate.observed_partial_scope(line, 1, (2, 0))
    assert not gate.bind_observed_partial_scope(line, 1, (2, 0), (3, 0))


def test_new_partial_epoch_pair_is_strict_and_atomic():
    for payload in ({"input_generation": 1}, {"input_epoch": 0},
                    {"input_generation": True, "input_epoch": 0},
                    {"input_generation": 1, "input_epoch": False}):
        with pytest.raises(ValueError):
            AgentEvent.partial("public", **payload)
    assert AgentEvent.partial("public").payload == {"text": "public", "is_final": False}


def test_rejected_observed_revision_does_not_disarm_post_barge_grant():
    runtime, engine = playing()
    try:
        epoch = runtime.supervisor.input_epoch
        runtime._post_barge_response.arm(epoch)
        old = capture_partial(runtime, engine, "Stop", revision=0)
        capture_partial(runtime, engine, "ordinary continuing words", revision=1)
        assert runtime._post_barge_response.is_armed(epoch)
        runtime.bus.publish(old); runtime.bus.drain()
        assert runtime._post_barge_response.is_armed(epoch)
        assert engine.is_speaking
    finally:
        runtime.stop()


@pytest.mark.parametrize("corruption", ["marker_false", "marker_string", "old_generation", "old_epoch", "unobserved_revision", "bad_scope_type"])
def test_rejected_scoped_stop_preserves_both_grants(corruption):
    from always_on_agent.conversation_admission import ConversationAdmission, ConversationAdmissionConfig
    runtime, engine = playing()
    try:
        pending = capture_partial(runtime, engine, "Stop", revision=0)
        generation = pending.payload["input_generation"]; epoch = pending.payload["input_epoch"]
        gate = ConversationAdmission(ConversationAdmissionConfig())
        # Test seeded, current gate receipts; no physical playback claim.
        gate.note_admitted(input_epoch=epoch, input_generation=generation)
        gate.note_rendered("Which city?", input_epoch=epoch, input_generation=generation)
        runtime._conversation_admission = gate
        runtime._post_barge_response.arm(epoch)
        assert gate.inspect("Paris", input_epoch=epoch).candidate
        event = AgentEvent.stop("public fixture", input_generation=generation, input_epoch=epoch,
                                acoustic=acoustic(1), revision=0, observed_partial=True)
        if corruption == "marker_false":event.payload["observed_partial"] = False
        elif corruption == "marker_string":event.payload["observed_partial"] = "true"
        elif corruption == "old_generation":event.payload["input_generation"] -= 1
        elif corruption == "old_epoch":event.payload["input_epoch"] += 1
        elif corruption == "unobserved_revision":event.payload["revision"] += 1
        elif corruption == "bad_scope_type":event.payload["input_generation"] = str(generation)
        before = engine.stop_calls, runtime.supervisor.input_epoch
        runtime._on_event(event)
        assert (engine.stop_calls, runtime.supervisor.input_epoch) == before
        assert runtime._post_barge_response.is_armed(epoch)
        assert gate.inspect("Paris", input_epoch=epoch).candidate
        assert engine.is_speaking
    finally:
        runtime.stop()


def test_rejected_old_stop_then_late_old_final_cannot_revoke_new_answer():
    runtime, engine = playing()
    try:
        old = capture_partial(runtime, engine, "Stop", turn=1, revision=0)
        next_answer(runtime, engine)
        runtime.bus.publish(old); runtime.bus.drain()
        before = runtime._latest_input_arrival_generation(), engine.stop_calls
        engine.final_result(FinalTranscript("old delayed words", acoustic=acoustic(1), revision=1))
        runtime.bus.drain()
        assert (runtime._latest_input_arrival_generation(), engine.stop_calls) == before
        assert engine.is_speaking
    finally:
        runtime.stop()


def test_current_partial_then_current_final_is_still_admitted():
    runtime, engine = playing()
    try:
        partial(engine, "ordinary words", turn=1, revision=0)
        runtime.bus.drain()
        before = runtime._latest_input_arrival_generation()
        engine.finish_speaking()
        engine.final_result(FinalTranscript("Tell me about public rivers", acoustic=acoustic(1), revision=1))
        assert runtime.wait_idle(include_playback=False)
        assert runtime._latest_input_arrival_generation() > before and engine.is_speaking
    finally:
        runtime.stop()
