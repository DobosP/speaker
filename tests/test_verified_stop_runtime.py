"""Headless strict admission and real cancellation; no acoustic/model claims."""
from dataclasses import replace
import pytest
from always_on_agent.acoustic import AcousticLineage,AcousticSource,AcousticSpan
from always_on_agent.events import AgentEvent,EventKind,Mode
from always_on_agent.event_bus import event_mailbox_policy,MailboxLane
from core.engine import AcousticSignal,CommandDetection,FinalTranscript,PartialTranscript,OwnerVerification,StopBoundaryKind,TranscriptAbort,TranscriptAbortReason,VerifiedStopResult
from core.engines.scripted import ScriptedEngine
from core.llm import EchoLLM
from core.runtime import VoiceRuntime


class HeldEngine(ScriptedEngine):
    def __init__(self):self.stop_calls=0;super().__init__(hold_speech=True)
    def stop_speaking(self):self.stop_calls+=1;super().stop_speaking()


def ac(turn):
    return AcousticLineage.single(AcousticSpan(stream_id='strict-runtime-public',utterance_id=f'turn-{turn}',source=AcousticSource.SCRIPTED,turn_index=turn))


def setup():
    e=HeldEngine();r=VoiceRuntime(e,EchoLLM(reply='An ongoing answer.'),start_mode=Mode.ASSISTANT,verified_stop_required=True,command_map={'wait':'stop','stop':'confirm'})
    r.start(run_bus=False);port=e._cb.input_observer;ch=port.open_channel()
    return r,e,port,ch


def cause(port,ch,seq):return port.register_audio(ch,port.context_cell.value,seq)


def voice(e,ticket,turn=1,text='Tell me a public story',revision=1):
    e.final_result(FinalTranscript(text,acoustic=ac(turn),revision=revision,input_cause=ticket))


def proof(ticket,turn=2,**changes):
    p=VerifiedStopResult('Stop.','stop',ac(turn),1,ticket,StopBoundaryKind.VAD_END,16000,16000)
    return replace(p,**changes)


def held(r,e):
    assert r.wait_idle(include_playback=False) and e.is_speaking


def test_provisional_stop_is_data_before_every_gate_and_old_asr_promotion_survives():
    r,e,p,ch=setup();seen=[];r.bus.subscribe(seen.append)
    try:
        a=cause(p,ch,10);b=cause(p,ch,20);snapshot=p.context_cell.value
        e.partial_result(PartialTranscript('Stop',ac(999),99))
        r.bus.drain()
        assert r._latest_input_arrival_generation()==0
        assert not r._acoustic_revisions._turns and not r._partial_fence_active
        assert not r.supervisor.state.observations and not r.supervisor.state.event_log
        assert any(x.kind is EventKind.STT_OBSERVATION for x in seen)
        voice(e,a);held(r,e)
        assert r._latest_input_arrival_generation()==1 and p.context_cell.value is snapshot
        before=e.stop_calls
        # B remains valid although A's ordinary final promoted numeric g.
        assert e._cb.on_verified_stop_result(proof(b,turn=1000)) is True
        assert not e.is_speaking and e.stop_calls==before+1
        assert e._cb.on_verified_stop_result(proof(b,turn=1000)) is False
        assert e.stop_calls==before+1
    finally:r.stop()


def test_unconfirmed_stop_final_and_abort_cannot_fence_older_ordinary_final():
    r,e,p,ch=setup()
    try:
        a=cause(p,ch,10);b=cause(p,ch,20)
        voice(e,b,turn=999,text='Stop',revision=99)
        e._cb.on_transcript_abort(TranscriptAbort(ac(999),99,TranscriptAbortReason.EMPTY_FINAL))
        r.bus.drain()
        assert r._latest_input_arrival_generation()==0 and not r._acoustic_revisions._turns
        voice(e,a);held(r,e)
    finally:r.stop()


def test_bus_and_supervisor_defensively_demote_direct_raw_partials_before_revision_guard():
    r,e,p,ch=setup()
    try:
        a=cause(p,ch,10)
        r.bus.publish(AgentEvent.partial('Stop',acoustic=ac(999),revision=99))
        r.bus.drain()
        r.supervisor.handle_event(AgentEvent.partial('Stop',acoustic=ac(998),revision=99))
        assert not r.supervisor.state.observations
        voice(e,a);held(r,e)
        assert r._latest_input_arrival_generation()==1
    finally:r.stop()


def test_legacy_voice_callbacks_cannot_self_certify_as_manual_input():
    r,e,p,ch=setup()
    try:
        a=cause(p,ch,10);voice(e,a);held(r,e);before=e.stop_calls;r_generation=r._latest_input_arrival_generation();ctx=p.context_cell.value
        e.partial('Stop');e.final('Stop');e.command('wait')
        e._cb.on_command_result(CommandDetection('wait',ac(2),0))
        e._cb.on_control_stop_result(CommandDetection('stop',ac(2),0))
        e._cb.on_barge_in()
        r.bus.drain()
        assert e.is_speaking and e.stop_calls==before
        assert r._latest_input_arrival_generation()==r_generation and p.context_cell.value is ctx
        r._on_command('wait')  # Actual explicit/manual control is retained.
        assert not e.is_speaking and e.stop_calls==before+1
    finally:r.stop()


def test_new_explicit_input_queued_before_stop_claim_cannot_be_cancelled(monkeypatch):
    r,e,p,ch=setup()
    try:
        a=cause(p,ch,10);voice(e,a);held(r,e);b=cause(p,ch,20)
        pending=[];monkeypatch.setattr(r,'_process_final',lambda *args,**kwargs:pending.append(1))
        r.submit_text('Tell me a newer public story')
        assert pending
        epoch=r.supervisor.input_epoch;r._post_barge_response.arm(epoch)
        before=e.stop_calls,r._latest_input_arrival_generation()
        assert r._on_verified_stop_result(proof(b)) is False
        assert (e.stop_calls,r._latest_input_arrival_generation())==before
        assert r._post_barge_response.is_armed(epoch)
    finally:r.stop()


def test_newer_unadmitted_audio_withholds_stop_without_cancelling_old_work():
    r,e,p,ch=setup()
    try:
        a=cause(p,ch,10);b=cause(p,ch,20);cause(p,ch,30)
        voice(e,a);held(r,e);before=e.stop_calls,r._latest_input_arrival_generation()
        assert r._on_verified_stop_result(proof(b)) is False
        assert (e.stop_calls,r._latest_input_arrival_generation())==before and e.is_speaking
    finally:r.stop()


def test_applied_stop_trace_is_data_and_cannot_disarm_later_input_grant():
    r,e,p,ch=setup()
    try:
        a=cause(p,ch,10);voice(e,a);held(r,e);b=cause(p,ch,20)
        assert r._on_verified_stop_result(proof(b)) is True
        # Applied trace is still queued while a new explicit question arrives.
        r.submit_text('Tell me about public mountains')
        epoch=r.supervisor.input_epoch;r._post_barge_response.arm(epoch)
        r.bus.drain()
        assert r._post_barge_response.is_armed(epoch)
        policy=event_mailbox_policy(AgentEvent(EventKind.STOP_APPLIED))
        assert policy.lane is MailboxLane.DATA and not policy.span_keys and not policy.preemptive
    finally:r.stop()


def test_own_barge_preserves_only_same_cause_for_continuing_final():
    r,e,p,ch=setup()
    try:
        a=cause(p,ch,10);voice(e,a);held(r,e);b=cause(p,ch,20)
        r._on_barge_in_result(AcousticSignal(ac(2),0,input_cause=b))
        assert r.supervisor.input_epoch==1 and p.is_live(b) and not p.is_live(a)
        before=e.stop_calls
        r._on_barge_in_result(AcousticSignal(ac(2),1,input_cause=b))
        assert e.stop_calls==before  # Same cause cannot own another barge epoch.
        voice(e,b,turn=2,text='Tell me about public rivers',revision=2);held(r,e)
    finally:r.stop()


def test_external_cancellation_advances_reader_epoch_without_retagging_old_tickets():
    r,e,p,ch=setup()
    try:
        b=cause(p,ch,20);old=p.context_cell.value
        r.supervisor.cancel_all()
        assert p.context_cell.value.epoch==r.supervisor.input_epoch==1
        assert p.register_audio(ch,old,21) is None
        assert not r._on_verified_stop_result(proof(b))
    finally:r.stop()


@pytest.mark.parametrize('changes',[
    {'raw_text':'ordinary words'},{'verifier_text':'do not stop'},
    {'raw_text':'stop привет'},{'verifier_text':'stop 🛑'},
    {'raw_text':'stop123'},{'speaker_verification':OwnerVerification.REJECTED},
    {'sample_rate':48000},{'owned_samples':10**100},
])
def test_invalid_or_uncorroborated_proposal_has_zero_effects_or_grant_changes(changes):
    r,e,p,ch=setup()
    try:
        a=cause(p,ch,10);voice(e,a);held(r,e);b=cause(p,ch,20)
        epoch=r.supervisor.input_epoch;r._post_barge_response.arm(epoch)
        before=e.stop_calls,r._latest_input_arrival_generation()
        assert r._on_verified_stop_result(proof(b,**changes)) is False
        assert (e.stop_calls,r._latest_input_arrival_generation())==before
        assert r._post_barge_response.is_armed(epoch) and p.is_live(b)
    finally:r.stop()


def test_source_reset_and_shutdown_reject_completed_old_proposal():
    r,e,p,ch=setup()
    b=cause(p,ch,20);p.close_channel(ch)
    assert not r._on_verified_stop_result(proof(b))
    ch=p.open_channel();b=cause(p,ch,30);r.stop()
    before=e.stop_calls
    assert not r._on_verified_stop_result(proof(b)) and e.stop_calls==before


@pytest.mark.parametrize('phrase',['stop','quiet','never mind','cancel','opreste','anuleaza','stop speaking'])
def test_all_existing_explicit_semantic_stop_aliases_remain_manual_controls(phrase):
    r,e,p,ch=setup()
    try:
        a=cause(p,ch,10);voice(e,a);held(r,e)
        before=e.stop_calls
        r.submit_text(phrase)
        assert e.stop_calls==before+1 and not e.is_speaking
    finally:r.stop()


@pytest.mark.parametrize('source',[AcousticSource.LIVE_CAPTURE,AcousticSource.REMOTE_TRACK,AcousticSource.SCRIPTED])
def test_complete_source_boundary_never_claims_live_or_unbounded_eof(source):
    r,e,p,ch=setup()
    try:
        a=cause(p,ch,10);voice(e,a);held(r,e);b=cause(p,ch,20)
        lineage=AcousticLineage.single(AcousticSpan(stream_id='other',utterance_id='complete',source=source,turn_index=2))
        assert not r._on_verified_stop_result(proof(b,acoustic=lineage,boundary=StopBoundaryKind.SOURCE_COMPLETE))
        assert e.is_speaking and p.is_live(b)
    finally:r.stop()


def test_complete_source_boundary_is_allowed_only_for_explicit_file_replay():
    r,e,p,ch=setup()
    try:
        a=cause(p,ch,10);voice(e,a);held(r,e);b=cause(p,ch,20)
        lineage=AcousticLineage.single(AcousticSpan(stream_id='file',utterance_id='complete',source=AcousticSource.FILE_REPLAY,turn_index=2))
        assert r._on_verified_stop_result(proof(b,acoustic=lineage,boundary=StopBoundaryKind.SOURCE_COMPLETE))
        assert not e.is_speaking
    finally:r.stop()


def test_dynamic_echo_veto_is_inside_claim_effect_section(monkeypatch):
    r,e,p,ch=setup()
    try:
        a=cause(p,ch,10);voice(e,a);held(r,e);b=cause(p,ch,20)
        def preview(text):
            assert r._terminal_effect_lock._is_owned()
            return True
        monkeypatch.setattr(r._resume,'preview_self_echo',preview)
        assert not r._on_verified_stop_result(proof(b))
        assert e.is_speaking and p.is_live(b)
    finally:r.stop()


def test_verified_speaker_does_not_upgrade_turn_owner_or_action_metadata():
    r,e,p,ch=setup()
    try:
        a=cause(p,ch,10);voice(e,a);held(r,e);b=cause(p,ch,20)
        assert not r.supervisor.state.turn_owner_verified
        assert r._on_verified_stop_result(proof(b,speaker_verification=OwnerVerification.VERIFIED))
        assert not r.supervisor.state.turn_owner_verified
    finally:r.stop()


def test_stale_acoustic_proposal_does_not_consume_live_cause():
    r,e,p,ch=setup()
    try:
        a=cause(p,ch,10);voice(e,a);held(r,e);b=cause(p,ch,20)
        epoch=r.supervisor.input_epoch;r._post_barge_response.arm(epoch)
        # A is already closed, but the independent B cause remains current.
        assert not r._on_verified_stop_result(proof(b,acoustic=ac(1),revision=2))
        assert p.is_live(b) and r._post_barge_response.is_armed(epoch) and e.is_speaking
        assert r._on_verified_stop_result(proof(b))
    finally:r.stop()


def test_strict_manual_reservation_mapping_and_effect_are_one_section(monkeypatch):
    from threading import Event,Thread
    r,e,p,ch=setup();entered=Event();release=Event();typed_started=Event();typed_done=Event()
    class SlowMap(dict):
        def get(self,key,*default):
            if key=='wait':
                entered.set();assert release.wait(2)
            return super().get(key,*default)
    try:
        a=cause(p,ch,10);voice(e,a);held(r,e)
        monkeypatch.setattr(r,'_command_map',SlowMap(wait='stop'))
        manual=Thread(target=lambda:r._on_command('wait'))
        def typed():
            typed_started.set();r.submit_text('Tell me about newer public mountains');typed_done.set()
        newer=Thread(target=typed);manual.start();assert entered.wait(1)
        newer.start();assert typed_started.wait(1)
        assert not typed_done.wait(.03)
        release.set();manual.join(2);newer.join(2)
        assert not manual.is_alive() and not newer.is_alive() and typed_done.is_set()
        held(r,e)  # Delayed older manual application must not cut the new reply.
    finally:
        release.set();r.stop()


def test_strict_manual_applied_trace_cannot_disarm_new_question_grant():
    r,e,p,ch=setup();seen=[];r.bus.subscribe(seen.append)
    try:
        a=cause(p,ch,10);voice(e,a);held(r,e)
        r._on_command('wait')
        r.submit_text('Tell me about newer public mountains')
        epoch=r.supervisor.input_epoch;r._post_barge_response.arm(epoch)
        r.bus.drain()
        assert r._post_barge_response.is_armed(epoch)
        assert any(x.kind is EventKind.STOP_APPLIED and x.payload['reason']=='command_stop' for x in seen)
    finally:r.stop()


def test_stale_ordinary_final_preserves_cause_watermark_and_grants():
    r,e,p,ch=setup()
    try:
        r.submit_text('Tell me a public story');held(r,e)
        a=cause(p,ch,10);b=cause(p,ch,20)
        assert r._acoustic_revisions.accept(ac(2),1,final=True)
        epoch=r.supervisor.input_epoch;r._post_barge_response.arm(epoch)
        before=e.stop_calls,r._latest_input_arrival_generation()
        e.final_result(FinalTranscript('Tell me about public rivers',
            owner_verification=OwnerVerification.REJECTED,acoustic=ac(2),
            revision=2,input_cause=b))
        assert r._input_causes.can_admit(a) and p.is_live(b)
        assert r._post_barge_response.is_armed(epoch)
        assert (e.stop_calls,r._latest_input_arrival_generation())==before
    finally:r.stop()


@pytest.mark.parametrize('path',['command','analyzer'])
def test_legacy_actual_stop_effect_has_data_only_trace(path):
    e=HeldEngine();r=VoiceRuntime(e,EchoLLM(reply='An ongoing answer.'),start_mode=Mode.ASSISTANT,
        partial_stop_identity=True)
    seen=[];r.start(run_bus=False);r.bus.subscribe(seen.append)
    try:
        e.final('Tell me a public story');held(r,e);before=e.stop_calls
        if path=='command':r._on_command('stop')
        else:e.partial_result(PartialTranscript('Stop',ac(2),1))
        r.bus.drain()
        assert e.stop_calls==before+1 and not e.is_speaking
        applied=[x for x in seen if x.kind is EventKind.STOP_APPLIED]
        assert len(applied)==1 and applied[0].payload['reason']==path+'_stop'
        assert event_mailbox_policy(applied[0]).lane is MailboxLane.DATA
    finally:r.stop()
