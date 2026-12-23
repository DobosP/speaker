"""Capture integration ownership tests with fake VAD/decoder/voter only."""
from dataclasses import replace
import json
import threading
from types import SimpleNamespace
import weakref
import gc

import numpy as np
import pytest

from always_on_agent.input_causes import InputCauseRegistry
from core.engines import _verified_stop as source_module
from core.engines._endpoint_lease import EndpointTryResult, EndpointTryStatus
from core.engines._sense_voice import SenseVoiceResult
from core.engines._sherpa_verified_stop import SherpaVerifiedStopSource, _ControlDecoder
from core.engines._verified_stop import DecoderObservation


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.setattr(source_module,"_WORKER_REGISTRY",[])
    monkeypatch.setattr(source_module,"_UNCERTAIN_COLLECTORS",[])


class Vad:
    def __init__(self): self.voiced=False; self.blocks=[]; self.resets=0
    def accept_waveform(self, pcm): self.blocks.append(pcm.copy()); self.voiced=bool(np.max(pcm)>.5)
    def is_speech_detected(self): return self.voiced
    def empty(self): return True
    def pop(self): raise AssertionError()
    def reset(self): self.resets+=1


class Decoder:
    def __init__(self, owner): self.owner=owner;self.seen=[];self.created=self.retired=0
    def new_stream(self): self.created+=1; return object()
    def feed(self,stream,pcm,rate): self.seen.append(pcm.copy());return DecoderObservation("Stop",True)
    def retire_stream(self,stream): self.retired+=1


class Voter:
    def __init__(self): self.calls=[]
    def try_transcribe_warmed(self,pcm,rate,*,is_current):
        self.calls.append((pcm.copy(),rate))
        return EndpointTryResult(EndpointTryStatus.DECODED,SenseVoiceResult("Stop.",pcm.size/rate))


def setup(**kwargs):
    registry=InputCauseRegistry();vad=Vad();voter=Voter();votes=[]
    engine=SimpleNamespace(config=SimpleNamespace(sample_rate=16000,block_sec=.1,
        barge_word_cut_vad_preroll_sec=.3),_cb=SimpleNamespace(input_observer=registry.observer),
        _asr_utterance_limit_samples=lambda:352000,_final_verifier=voter,
        _publish_verified_stop=lambda vote:votes.append(vote) or True,
        _capture_resolution=object(),_gen_lock=threading.Lock(),_speak_gen=0,
        _playback_generation=0,_speaking=threading.Event())
    engine._capture_callback_is_current=lambda epoch:epoch==0
    engine._captured_source_is_current=lambda captured:captured.source_generation==1 and captured.source_device=="fake"
    helper=SherpaVerifiedStopSource(engine,vad_factory=lambda _:vad,decoder_factory=Decoder,**kwargs)
    engine._verified_stop_source=helper
    helper.bind_decoder(object())
    return registry,engine,helper,vad,voter,votes


def block(registry,engine,n,*,voiced=False,reader=None,**changes):
    pcm=np.full(1600,.8 if voiced else .01,dtype="float32")
    captured=SimpleNamespace(pcm=pcm,sample_rate_hz=16000,sequence=n,captured_at=1+(n+1)/10,
        capture_epoch=0,source_generation=1,capture_generation=0,captured_started_at=1+n/10,
        source_device="fake",source_sample_start=n*1600,source_sample_end=(n+1)*1600,gap_before=None)
    context=SimpleNamespace(source_domain=engine._capture_resolution,authority_source_generation=1,
        authority_source_device="fake",os_echo_route_verified=False,word_cut_route_verified=False,
        speaker_authority_available=False,speaker_authority=None,speaking=False,barge_watch_active=False,
        speak_generation=0,playback_generation=0,input_observation=reader or registry.context_cell.value,
        played_texts=("private speech",),far_reference_zero=np.ones(4),far_reference_delayed=np.ones(4),coherence_reference=np.ones(4))
    for key,value in changes.items(): setattr(captured,key,value)
    return captured,context,pcm,pcm.copy()


def feed(registry,engine,helper,n,**kw): return helper.observe(*block(registry,engine,n,**kw))


def close(helper):
    helper.close_on_owner()
    assert helper._worker.wait_closed(1)
    assert helper.closed


def test_first_ordinary_utterance_observes_cause_without_stop_boundary():
    r,e,h,v,voter,votes=setup()
    try:
        cause=feed(r,e,h,0,voiced=True)
        assert cause is not None and h.cause_for_speech(1.05) is cause
        assert h._collector.active_cause is None and voter.calls==[] and votes==[]
        assert len(r._entries)==1
    finally:close(h)


def test_real_preroll_boundary_and_same_full_pcm_reach_warm_voter():
    r,e,h,v,voter,votes=setup()
    try:
        for n in range(3): assert feed(r,e,h,n) is None
        cause=feed(r,e,h,3,voiced=True)
        assert h._collector.active_cause is cause
        for n in (4,5,6): feed(r,e,h,n)
        assert h.wait_idle(1) and len(votes)==1
        candidate=votes[0].candidate
        assert candidate.cause is cause and candidate.start_sequence==0 and candidate.end_sequence==6
        assert candidate.asr_pcm.size==11200 and np.array_equal(candidate.asr_pcm,voter.calls[0][0])
        assert len(v.blocks)==7 and h._decoder.created==h._decoder.retired==1
        assert h.cause_for_speech(1.35) is cause
    finally:close(h)


def test_origin_drops_captured_pcm_and_all_reference_arrays():
    r,e,h,v,voter,votes=setup()
    try:
        for n in range(3): feed(r,e,h,n)
        captured,context,pcm,gate=block(r,e,3,voiced=True)
        refs=[weakref.ref(captured.pcm),weakref.ref(context.far_reference_zero)]
        h.observe(captured,context,pcm,gate)
        del captured,context,pcm,gate
        gc.collect()
        assert all(ref() is None for ref in refs)
        origin=h._collector._frames[0].origin
        assert not hasattr(origin.captured,"pcm") and not hasattr(origin.context,"far_reference_zero")
        assert "private speech" not in repr(origin) + json.dumps(h.snapshot())
    finally:close(h)


def test_reader_context_is_captured_before_dequeue_never_retagged():
    r,e,h,v,voter,votes=setup()
    try:
        old=r.context_cell.value
        r.reserve_explicit()
        assert feed(r,e,h,0,voiced=True,reader=old) is None
        assert h.current_cause is None and voter.calls==[]
    finally:close(h)


@pytest.mark.parametrize("fault",["gap","source","domain"])
def test_source_discontinuity_revokes_old_candidate_and_requires_new_boundary(fault):
    r,e,h,v,voter,votes=setup()
    try:
        for n in range(3): feed(r,e,h,n)
        old=feed(r,e,h,3,voiced=True)
        args=list(block(r,e,4,voiced=True))
        if fault=="gap": args[0].gap_before=object()
        if fault=="source":args[0].capture_generation=1
        if fault=="domain":e._capture_resolution=object();args[1].source_domain=e._capture_resolution
        h.observe(*args)
        assert h.cause_for_speech(1.35) is None
        assert not r.admit(old)
        assert h._collector.active_cause is None and votes==[]
        assert h._source_token is not None and old is not None
    finally:close(h)


def test_reset_preserves_single_warm_worker_and_vad_but_retires_control_first():
    r,e,h,v,voter,votes=setup()
    worker=h._worker
    try:
        for n in range(3):feed(r,e,h,n)
        cause=feed(r,e,h,3,voiced=True);decoder=h._decoder
        h.reset_on_owner()
        assert decoder.retired==1 and not r.observer.is_live(cause)
        assert h._worker is worker and h._vad is v and h._collector is None
        h.bind_decoder(object())
        assert feed(r,e,h,10,voiced=True) is not None
        assert h._collector.active_cause is None
    finally:close(h)


def test_idle_to_older_reply_playback_does_not_invalidate_newer_stop_cause():
    r,e,h,v,voter,votes=setup()
    try:
        for n in range(3):feed(r,e,h,n)
        cause=feed(r,e,h,3,voiced=True)
        first=h._collector._frames[0]
        e._speaking.set();e._speak_gen=1;e._playback_generation=1
        assert h._origin_current(first.origin,cause)
    finally:close(h)


def test_original_playing_run_cannot_move_to_new_playback():
    r,e,h,v,voter,votes=setup()
    try:
        args=list(block(r,e,0,voiced=True));args[1].speaking=True
        h.observe(*args)
        first_origin=h._origin(args[0],args[1]);cause=h.current_cause
        e._speaking.set();e._playback_generation=2
        assert not h._origin_current(first_origin,cause)
    finally:close(h)


def test_owned_barge_epoch_can_preserve_exact_cause_but_not_unrelated_reset():
    r,e,h,v,voter,votes=setup()
    try:
        cause=feed(r,e,h,0,voiced=True)
        origin=h._origin(*block(r,e,0,voiced=True)[:2])
        assert r.advance_epoch(1,preserve_cause=cause)
        # Runtime input epochs and hardware capture epochs are independent.
        assert h._origin_current(origin,cause)
        e._capture_callback_is_current=lambda epoch:False
        assert not h._origin_current(origin,cause)
    finally:close(h)


def test_interval_map_is_bounded_and_ambiguous_lookup_abstains():
    r,e,h,v,voter,votes=setup()
    try:
        for n in range(35):
            feed(r,e,h,n*4,voiced=True)
            for j in (1,2,3):feed(r,e,h,n*4+j)
        assert h.snapshot()["intervals"]==32
        assert h.cause_for_speech(1.01) is None
        cause=h._intervals[-1][0]
        h._intervals.append([cause,100,102,100]);h._intervals.append([cause,101,103,101])
        assert h.cause_for_speech(101.5) is None
        assert h.cause_for_speech(float("nan")) is None
    finally:close(h)


def test_request_close_unbound_startup_frees_only_unused_small_vad():
    r=InputCauseRegistry();e=SimpleNamespace(config=SimpleNamespace(sample_rate=16000,block_sec=.1),
        _cb=SimpleNamespace(input_observer=r.observer),_asr_utterance_limit_samples=lambda:352000,
        _final_verifier=Voter(),_publish_verified_stop=lambda _:False)
    h=SherpaVerifiedStopSource(e,vad_factory=lambda _:Vad(),decoder_factory=Decoder)
    h.request_close();assert h._worker.wait_closed(1) and h.closed


def test_control_decoder_budget_does_not_read_incomplete_hypothesis_or_invent_eou():
    calls=[]
    owner=SimpleNamespace(is_ready=lambda stream:True,decode_stream=lambda stream:calls.append("decode"),
        get_result=lambda stream:pytest.fail("budget-incomplete hypothesis must not be read"))
    port=_ControlDecoder(owner)
    stream=SimpleNamespace(accept_waveform=lambda rate,pcm:calls.append("accept"))
    observation=port.feed(stream,np.zeros(10,dtype="float32"),16000)
    assert not observation.budget_complete and not observation.native_eou and calls.count("decode")==64


def test_no_live_flush_or_native_endpoint_guess():
    calls=[]
    owner=SimpleNamespace(is_ready=lambda stream:False,get_result=lambda stream:"Stop",
        is_endpoint=lambda stream:pytest.fail("forced duration is not EOU proof"))
    stream=SimpleNamespace(accept_waveform=lambda rate,pcm:calls.append(pcm.copy()))
    observation=_ControlDecoder(owner).feed(stream,np.ones(8,dtype="float32"),16000)
    assert observation.full_text=="Stop" and observation.budget_complete and not observation.native_eou
    assert len(calls)==1 and calls[0].size==8


def test_half_open_source_intervals_do_not_alias_adjacent_ordinary_bursts():
    r,e,h,v,voter,votes=setup()
    try:
        first=feed(r,e,h,0,voiced=True)
        for n in (1,2,3):feed(r,e,h,n)
        second=feed(r,e,h,4,voiced=True)
        assert second is not first
        assert h.cause_for_speech(1.4) is second
    finally:close(h)


@pytest.mark.parametrize("fault",["crop","nan","missing_reader"])
def test_invalid_full_frame_cannot_gain_stop_authority(fault):
    r,e,h,v,voter,votes=setup()
    try:
        for n in range(3):feed(r,e,h,n)
        args=list(block(r,e,3,voiced=True))
        if fault=="crop":args[2]=args[2][:-100];args[3]=args[3][:-100]
        if fault=="nan":args[2][0]=float("nan")
        if fault=="missing_reader":args[1].input_observation=None
        assert h.observe(*args) is None
        assert h._decoder.created==0 and voter.calls==[] and votes==[]
    finally:close(h)


def test_control_capture_must_retire_on_its_exact_owner_thread():
    r,e,h,v,voter,votes=setup();errors=[]
    try:
        thread=threading.Thread(target=lambda: catch_close(h,errors))
        thread.start();thread.join(1)
        assert len(errors)==1 and isinstance(errors[0],RuntimeError)
        assert h._vad is v
    finally:close(h)


def catch_close(helper, errors):
    try:helper.close_on_owner()
    except Exception as error:errors.append(error)


@pytest.mark.parametrize("status",[EndpointTryStatus.COLD,EndpointTryStatus.RETIRED])
def test_unavailable_warm_voter_health_is_latched_without_input_effects(status):
    r,e,h,v,voter,votes=setup();metrics=[];e._cb.on_metric=metrics.append
    voter.try_transcribe_warmed=lambda *args,**kwargs:EndpointTryResult(status)
    context=r.context_cell.value
    try:
        for n in range(3):feed(r,e,h,n)
        for offset in (3,7):
            feed(r,e,h,offset,voiced=True)
            for n in range(offset+1,offset+4):feed(r,e,h,n)
            assert h.wait_idle(1)
        assert metrics==["verified_stop_verifier_unavailable"]
        assert r.context_cell.value is context and r._admitted is None and votes==[]
    finally:close(h)


def test_uncertain_native_stream_health_is_latched_and_never_grants_authority():
    r,e,h,v,voter,votes=setup();metrics=[];e._cb.on_metric=metrics.append
    def uncertain():raise RuntimeError("PRIVATE native details")
    h._decoder.new_stream=uncertain
    context=r.context_cell.value
    try:
        for n in range(3):feed(r,e,h,n)
        for n in range(3,8):feed(r,e,h,n,voiced=True)
        assert metrics==["verified_stop_source_unavailable"]
        assert r.context_cell.value is context and r._admitted is None and voter.calls==[] and votes==[]
        assert "PRIVATE" not in json.dumps(h.snapshot())+repr(h)
    finally:
        h.request_close();assert h._worker.wait_closed(1)


@pytest.mark.parametrize("new_quiet",[0,1,2])
def test_idle_input_epoch_rollover_keeps_first_new_ordinary_onset_without_old_preroll(new_quiet):
    r,e,h,v,voter,votes=setup()
    try:
        for n in range(3):feed(r,e,h,n)
        old_channel=h._channel
        assert r.advance_epoch(1)
        for n in range(3,3+new_quiet):feed(r,e,h,n)
        first=3+new_quiet
        cause=feed(r,e,h,first,voiced=True)
        assert cause is not None
        assert h.cause_for_speech(1+first/10) is cause
        assert h._channel is old_channel
        assert h._collector.active_cause is None  # STOP needs3 new real quiet blocks.
        assert voter.calls==[] and votes==[]
    finally:close(h)


def test_preserved_own_barge_input_epoch_keeps_exact_ongoing_source_and_pcm():
    r,e,h,v,voter,votes=setup()
    try:
        for n in range(3):feed(r,e,h,n)
        cause=feed(r,e,h,3,voiced=True);old_channel=h._channel
        assert r.advance_epoch(1,preserve_cause=cause)
        assert feed(r,e,h,4,voiced=True) is cause
        assert h._collector.active_cause is cause and h._decoder.created==1
        for n in (5,6,7):feed(r,e,h,n)
        assert h.wait_idle(1) and len(votes)==1
        assert votes[0].candidate.cause is cause and voter.calls[0][0].size==8*1600
        assert h._channel is old_channel
    finally:close(h)


def test_explicit_input_revokes_ongoing_burst_without_retagging_its_voiced_continuation():
    r,e,h,v,voter,votes=setup()
    try:
        for n in range(3):feed(r,e,h,n)
        old=feed(r,e,h,3,voiced=True);old_channel=h._channel
        explicit=r.reserve_explicit()
        assert feed(r,e,h,4,voiced=True) is old
        assert feed(r,e,h,5,voiced=True) is old
        assert h.cause_for_speech(1.45) is old and not r.admit(old)
        assert set(r._entries)=={explicit} and voter.calls==[] and votes==[]
        for n in (6,7,8):feed(r,e,h,n)
        fresh=feed(r,e,h,9,voiced=True)
        assert fresh is not None and fresh is not old
        assert h._collector.active_cause is fresh and h._channel is old_channel
        for n in (10,11,12):feed(r,e,h,n)
        assert h.wait_idle(1) and len(votes)==1 and votes[0].candidate.cause is fresh
    finally:close(h)


def test_queued_old_reader_voice_cannot_rebase_to_new_context_mid_burst():
    r,e,h,v,voter,votes=setup()
    try:
        for n in range(3):feed(r,e,h,n)
        queued=block(r,e,3,voiced=True)
        explicit=r.reserve_explicit()
        assert h.observe(*queued) is None
        assert feed(r,e,h,4,voiced=True) is None
        assert set(r._entries)=={explicit} and h.current_cause is None
        assert h.cause_for_speech(1.4) is None and voter.calls==[] and votes==[]
        for n in (5,6,7):feed(r,e,h,n)
        fresh=feed(r,e,h,8,voiced=True)
        assert fresh is not None and h.cause_for_speech(1.8) is fresh
        assert h._collector.active_cause is fresh
    finally:close(h)


def test_explicit_input_winning_registration_cannot_rebase_next_voiced_frame(monkeypatch):
    r,e,h,v,voter,votes=setup()
    try:
        for n in range(3):feed(r,e,h,n)
        original=r._register_audio;reservations=[]
        def race(channel,context,sequence):
            if not reservations:reservations.append(r.reserve_explicit())
            return original(channel,context,sequence)
        monkeypatch.setattr(r,"_register_audio",race)
        assert feed(r,e,h,3,voiced=True) is None
        assert feed(r,e,h,4,voiced=True) is None
        assert set(r._entries)==set(reservations) and voter.calls==[]
        for n in (5,6,7):feed(r,e,h,n)
        fresh=feed(r,e,h,8,voiced=True)
        assert fresh is not None and h.cause_for_speech(1.8) is fresh
    finally:close(h)


def test_first_voiced_frame_start_owns_its_cause_but_its_exclusive_end_does_not():
    r,e,h,v,voter,votes=setup()
    try:
        for n in range(3): feed(r,e,h,n)
        captured=block(r,e,3,voiced=True)[0]
        cause=feed(r,e,h,3,voiced=True)
        assert cause is not None
        end=captured.captured_started_at+(captured.source_sample_end-captured.source_sample_start)/captured.sample_rate_hz
        assert h.cause_for_speech(captured.captured_started_at) is cause
        assert h.cause_for_speech(end) is None
    finally: close(h)
