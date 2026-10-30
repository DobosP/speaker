"""Pure causal ownership, with no model, audio, device or runtime side effects."""
from dataclasses import replace
import pytest
from always_on_agent.input_causes import InputCauseRegistry, SourceCause


def setup(capacity=64):
    registry = InputCauseRegistry(max_causes=capacity)
    port = registry.observer; channel = port.open_channel(); context = port.context_cell.value
    return registry, port, channel, context


def test_reader_cell_is_lock_free_and_does_not_call_anything():
    registry, port, _, context = setup()
    with registry._lock:
        assert port.context_cell.value is context
    with pytest.raises(AttributeError):port.context_cell.value = context
    assert not any(hasattr(port, name) for name in ('admit', 'claim_stop', 'advance_epoch', 'reserve_explicit'))


def test_preserved_query_binds_exact_once_promoted_audio_and_original_reader():
    registry, port, channel, original = setup()
    cause = port.register_audio(channel, original, 10)
    assert not port.is_preserved(cause, original)
    assert registry.advance_epoch(1, preserve_cause=cause)
    current = port.context_cell.value
    before = (current, tuple(registry._entries), vars(registry._entries[cause]).copy())
    assert current is not original and port.is_preserved(cause, original)
    assert not port.is_preserved(cause, current)
    assert not port.is_preserved(cause, replace(original))
    assert not port.is_preserved(cause, None)
    assert not port.is_preserved(None, original)
    assert before == (port.context_cell.value, tuple(registry._entries), vars(registry._entries[cause]).copy())
    assert not registry.advance_epoch(2, preserve_cause=cause)
    assert not port.is_preserved(cause, original)


@pytest.mark.parametrize("revocation", ["explicit", "channel", "epoch", "consumed", "newer"])
def test_preserved_query_observes_every_later_stop_fence(revocation):
    registry, port, channel, original = setup()
    cause = port.register_audio(channel, original, 10)
    assert registry.advance_epoch(1, preserve_cause=cause)
    assert port.is_preserved(cause, original)
    if revocation == "explicit": registry.reserve_explicit()
    elif revocation == "channel": port.close_channel(channel)
    elif revocation == "epoch": registry.advance_epoch(2)
    elif revocation == "consumed": assert registry.claim_stop(cause)
    else:
        newer = port.register_audio(channel, port.context_cell.value, 20)
        assert port.is_live(newer)
        assert registry.can_admit(cause)  # Observation still cannot fence an ordinary final.
    assert not port.is_preserved(cause, original)


def test_preserved_query_cannot_accept_foreign_or_explicit_causes():
    registry, port, channel, original = setup()
    foreign_registry, foreign_port, foreign_channel, foreign_reader = setup()
    foreign = foreign_port.register_audio(foreign_channel, foreign_reader, 10)
    cause = port.register_audio(channel, original, 10)
    assert registry.advance_epoch(1, preserve_cause=cause)
    assert not port.is_preserved(foreign, original)
    assert not port.is_preserved(cause, foreign_reader)
    explicit = registry.reserve_explicit()
    assert not port.is_preserved(explicit, port.context_cell.value)


def test_observed_newer_stop_does_not_fence_older_asr_final_promotion():
    registry, port, channel, context = setup()
    a = port.register_audio(channel, context, 10)
    b = port.register_audio(channel, context, 20)
    assert registry.admit(a)  # Late ordinary final; B is only an observation.
    assert registry.admit(a)  # Same cause promotes another numeric generation.
    assert port.context_cell.value is context
    assert port.is_live(b) and registry.claim_stop(b)
    assert not registry.claim_stop(b)


def test_processing_older_audio_late_retains_original_read_order():
    registry, port, channel, context = setup()
    b = port.register_audio(channel, context, 20)
    a = port.register_audio(channel, context, 10)
    assert registry.admit(a) and port.is_live(b)
    assert not port.is_live(a)


def test_newer_unadmitted_audio_only_withholds_stop_not_ordinary_admission():
    registry, port, channel, context = setup()
    a = port.register_audio(channel, context, 10)
    b = port.register_audio(channel, context, 20)
    assert registry.admit(a)
    c = port.register_audio(channel, context, 30)
    assert not port.is_live(b) and not registry.claim_stop(b)
    assert registry.admit(a) and port.is_live(c)


def test_newer_admitted_input_cannot_be_replaced_by_older_cause():
    registry, port, channel, context = setup()
    a = port.register_audio(channel, context, 10); b = port.register_audio(channel, context, 20)
    assert registry.admit(b)
    assert not registry.admit(a) and not registry.claim_stop(a)


def test_explicit_arrival_reserves_before_processing_and_rejects_old_preroll():
    registry, port, channel, context = setup()
    old = port.register_audio(channel, context, 10)
    typed = registry.reserve_explicit()
    assert registry.admit(typed)
    assert not registry.claim_stop(old) and not registry.admit(old)
    assert port.register_audio(channel, context, 11) is None
    fresh = port.register_audio(channel, port.context_cell.value, 12)
    assert registry.admit(fresh)


def test_duplicate_registration_is_same_object_and_consumed_never_resurrects():
    registry, port, channel, context = setup()
    cause = port.register_audio(channel, context, 10)
    assert port.register_audio(channel, context, 10) is cause
    assert registry.claim_stop(cause)
    assert port.register_audio(channel, context, 10) is None
    assert not registry.admit(cause)


def test_source_reset_rejects_queued_frames_and_old_owner():
    registry, port, channel, context = setup()
    old = port.register_audio(channel, context, 10)
    new_channel = port.open_channel(); new_context = port.context_cell.value
    assert not registry.claim_stop(old)
    assert port.register_audio(channel, context, 11) is None
    assert port.register_audio(new_channel, context, 11) is None
    assert port.register_audio(new_channel, new_context, 0) is not None
    port.close_channel(channel)  # A stale close cannot revoke the new owner.
    assert port.context_cell.value is new_context
    port.close_channel(new_channel)
    assert port.register_audio(new_channel, new_context, 1) is None


def test_epoch_cancels_all_without_scalar_reconstruction():
    registry, port, channel, context = setup()
    cause = port.register_audio(channel, context, 1)
    assert registry.advance_epoch(1)
    assert not port.is_live(cause) and not registry.admit(cause)
    assert port.register_audio(channel, context, 1) is None
    assert not registry.claim_stop(SourceCause(object()))
    assert not registry.admit(replace(cause))
    assert port.register_audio(channel, replace(port.context_cell.value), 2) is None


def test_own_barge_preserves_only_same_cause_once_for_continuing_final():
    registry, port, channel, context = setup()
    a = port.register_audio(channel, context, 1); b = port.register_audio(channel, context, 2)
    assert registry.admit(a)
    assert registry.advance_epoch(1, preserve_cause=b)
    assert not registry.admit(a)
    assert port.register_audio(channel, context, 2) is b
    assert port.register_audio(channel, context, 1) is None
    assert registry.admit(b) and port.is_live(b)
    assert not registry.advance_epoch(2, preserve_cause=b)  # Duplicate promotion.
    assert not port.is_live(b)


def test_cannot_preserve_an_older_or_explicit_cause_across_barge_epoch():
    registry, port, channel, context = setup()
    old = port.register_audio(channel, context, 1)
    port.register_audio(channel, context, 2)
    assert not registry.advance_epoch(1, preserve_cause=old)
    explicit = registry.reserve_explicit()
    assert not registry.advance_epoch(2, preserve_cause=explicit)
    assert not registry.admit(explicit)


def test_eviction_is_bounded_and_old_integer_sequence_never_recreates_ticket():
    registry, port, channel, context = setup(capacity=2)
    a = port.register_audio(channel, context, 1)
    b = port.register_audio(channel, context, 2)
    c = port.register_audio(channel, context, 3)
    assert len(registry._entries) == len(registry._keys) == 2
    assert not registry.admit(a) and not registry.claim_stop(a)
    assert port.register_audio(channel, context, 1) is None
    assert registry.admit(b) and port.is_live(c)


def test_silent_frame_context_reads_do_not_create_bursts_or_fence_anything():
    registry, port, channel, context = setup()
    cause = port.register_audio(channel, context, 1)
    for _ in range(1000):assert port.context_cell.value is context
    assert len(registry._entries) == 1 and port.is_live(cause)


@pytest.mark.parametrize('sequence',[-1,True,1.0,'1',None])
def test_invalid_reader_sequence_abstains(sequence):
    _, port, channel, context = setup()
    assert port.register_audio(channel, context, sequence) is None


@pytest.mark.parametrize('epoch',[True,-1,0,0.5,'1'])
def test_invalid_epoch_does_not_replace_context(epoch):
    registry, port, _, context = setup()
    assert not registry.advance_epoch(epoch)
    assert port.context_cell.value is context


def test_registry_session_identity_never_crosses_instances():
    r1,p1,c1,x1=setup(); r2,p2,c2,x2=setup()
    cause=p1.register_audio(c1,x1,1)
    assert not r2.admit(cause) and not p2.is_live(cause)
    assert p2.register_audio(c2,x1,1) is None
    assert repr(cause)=='SourceCause(<opaque>)'


def test_audio_restart_does_not_drop_unrelated_reserved_typed_input():
    registry, port, channel, context = setup()
    old = port.register_audio(channel, context, 1)
    explicit = registry.reserve_explicit()
    port.close_channel(channel)
    new_channel = port.open_channel()
    assert registry.admit(explicit)
    assert not port.is_live(old) and not registry.claim_stop(old)
    assert not port.is_live(explicit) and not registry.claim_stop(explicit)
    fresh = port.register_audio(new_channel, port.context_cell.value, 2)
    assert port.is_live(fresh)


@pytest.mark.parametrize('capacity',[0,True,1.0,1025,10**100])
def test_registry_capacity_is_a_fixed_finite_bound(capacity):
    with pytest.raises(ValueError):InputCauseRegistry(max_causes=capacity)


def test_no_channel_or_forged_channel_cannot_register_admittable_observation():
    from always_on_agent.input_causes import SourceChannel
    registry=InputCauseRegistry(); port=registry.observer; context=port.context_cell.value
    assert port.register_audio(None,context,1) is None
    assert port.register_audio(SourceChannel(object()),context,1) is None
    assert not registry._entries


def test_effect_section_serializes_new_explicit_intent_without_losing_it():
    from threading import RLock,Event,Thread
    lock=RLock(); registry=InputCauseRegistry(effect_lock=lock); port=registry.observer
    channel=port.open_channel(); context=port.context_cell.value
    stop=port.register_audio(channel,context,10)
    started=Event();done=Event();result=[]
    def typed():
        started.set(); result.append(registry.reserve_explicit()); done.set()
    with lock:
        assert registry.claim_stop(stop)
        worker=Thread(target=typed);worker.start();assert started.wait(1)
        assert not done.wait(.03)
        assert registry.advance_epoch(1)
    worker.join(1);assert not worker.is_alive() and done.is_set()
    assert registry.admit(result[0]) and not registry.claim_stop(stop)


def test_effect_section_withholds_observer_registration_and_never_retags_old_frames():
    from threading import RLock,Event,Thread
    lock=RLock();registry=InputCauseRegistry(effect_lock=lock);port=registry.observer
    channel=port.open_channel();context=port.context_cell.value;stop=port.register_audio(channel,context,10)
    started=Event();done=Event();result=[]
    def observe():
        started.set();result.append(port.register_audio(channel,context,20));done.set()
    with lock:
        assert registry.claim_stop(stop)
        worker=Thread(target=observe);worker.start();assert started.wait(1)
        assert not done.wait(.03)
        assert registry.advance_epoch(1)
    worker.join(1);assert not worker.is_alive() and done.is_set() and result==[None]
    fresh=port.register_audio(channel,port.context_cell.value,21)
    assert registry.admit(fresh)
