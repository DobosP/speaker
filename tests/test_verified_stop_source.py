"""Owned real-source bursts and bounded verification, without models/devices."""
from __future__ import annotations

from dataclasses import replace
import gc
import json
import threading
import time
import weakref

import numpy as np
import pytest

from always_on_agent.input_causes import InputCauseRegistry
from core.engine import StopBoundaryKind
from core.engines import _verified_stop as module
from core.engines._verified_stop import (DecoderObservation, StopBurstCollector, StopCollectorConfig,
    StopSourceFrame, StopVerifierWorker, StopWorkOutcome)
from core.engines._endpoint_lease import EndpointModelLease, EndpointTryResult, EndpointTryStatus
from core.engines._sense_voice import SenseVoiceResult


@pytest.fixture(autouse=True)
def isolated_fake_quarantines(monkeypatch):
    # Each lifecycle fault below uses only owned Python fake resources.
    monkeypatch.setattr(module, "_WORKER_REGISTRY", [])
    monkeypatch.setattr(module, "_UNCERTAIN_COLLECTORS", [])


class Decoder:
    def __init__(self, text="Stop", *, native_eou=False, budget=True):
        self.text, self.native_eou, self.budget = text, native_eou, budget
        self.created = self.retired = 0
        self.seen = []
        self.on_feed = self.on_retire = None
    def new_stream(self): self.created += 1; return object()
    def feed(self, stream, pcm, sample_rate):
        self.seen.append(pcm.copy())
        if self.on_feed: self.on_feed()
        return DecoderObservation(self.text,self.budget,self.native_eou)
    def retire_stream(self, stream):
        self.retired += 1
        if self.on_retire: return self.on_retire()


def frame(registry, sequence, *, voiced=False, source=None, domain=None, origin=None, **changes):
    pcm = np.full(8,sequence/100,dtype="float32")
    return StopSourceFrame(sequence,sequence*8,(sequence+1)*8,pcm,pcm+1,
        registry.context_cell.value,source or SOURCE,domain or DOMAIN,origin or ORIGIN,voiced,**changes)


SOURCE, DOMAIN, ORIGIN = object(),object(),object()


def setup(*, decoder=None, registry=None, channel=None, initial=False, **cfg):
    registry = registry or InputCauseRegistry()
    channel = channel or registry.observer.open_channel()
    decoder = decoder or Decoder()
    config = StopCollectorConfig(max_samples=128,max_frame_samples=8,preroll_samples=16,
                                 initial_boundary_owned=initial,**cfg)
    collector = StopBurstCollector(decoder,registry.observer,channel,config,source_is_current=lambda _f:True)
    return registry,channel,decoder,collector


def candidate(registry=None, channel=None, start=0, raw="Stop"):
    registry,channel,decoder,collector = setup(decoder=Decoder(raw),registry=registry,channel=channel,initial=True)
    assert collector.observe(frame(registry,start,voiced=True)) is None
    result = None
    for n in range(start+1,start+4): result = collector.observe(frame(registry,n))
    assert result is not None
    assert collector.close_on_owner()
    return registry,channel,result


def wait_until(predicate):
    deadline=time.monotonic()+2
    while time.monotonic()<deadline:
        if predicate():return True
        time.sleep(.001)
    return predicate()


class Voter:
    def __init__(self,text="Stop",status=EndpointTryStatus.DECODED):
        self.text,self.status=text,status;self.calls=[]
    def try_transcribe_warmed(self,pcm,rate,*,is_current=None):
        self.calls.append((pcm.copy(),rate))
        return EndpointTryResult(self.status,SenseVoiceResult(self.text,pcm.size/rate))


def worker_for(registry,voter,*,publish=None,current=None,**kwargs):
    votes=[]
    worker=StopVerifierWorker(voter,registry.observer,current or (lambda _c:True),
        publish or (lambda vote:votes.append(vote) or registry.claim_stop(vote.candidate.cause)),**kwargs)
    assert worker.start()
    return worker,votes


def test_full_source_includes_real_preroll_and_all_quiet_frames_without_padding():
    registry,channel,decoder,collector=setup()
    for n in range(3): assert collector.observe(frame(registry,n)) is None
    assert registry._entries == {}  # quiet frames mint no causes
    original=frame(registry,3,voiced=True)
    assert collector.observe(original) is None
    original.asr_pcm[:] = 99
    for n in (4,5): assert collector.observe(frame(registry,n)) is None
    result=collector.observe(frame(registry,6))
    assert result.boundary is StopBoundaryKind.VAD_END
    assert result.start_sequence==1 and result.end_sequence==6
    expected=np.concatenate([np.full(8,n/100,dtype="float32") for n in range(1,7)])
    assert np.array_equal(result.asr_pcm,expected)
    assert np.allclose(result.gate_pcm,expected+1)
    assert np.array_equal(np.concatenate(decoder.seen),expected)
    assert not result.asr_pcm.flags.writeable and not result.gate_pcm.flags.writeable
    assert decoder.created==decoder.retired==1 and len(registry._entries)==1
    assert collector.close_on_owner()


@pytest.mark.parametrize("fault",["synthetic","trimmed","folded","discontinuity"])
def test_source_fault_is_sticky_until_a_fresh_owned_quiet_boundary(fault):
    registry,channel,decoder,collector=setup(initial=True)
    collector.observe(frame(registry,0,voiced=True))
    assert collector.observe(frame(registry,1,voiced=True,**{fault:True})) is None
    for n in (2,3,4): assert collector.observe(frame(registry,n,voiced=True)) is None
    assert decoder.created==1
    for n in (5,6,7): collector.observe(frame(registry,n))
    collector.observe(frame(registry,8,voiced=True))
    for n in (9,10): assert collector.observe(frame(registry,n)) is None
    result=collector.observe(frame(registry,11))
    assert result is not None and result.start_sequence>=5
    assert collector.close_on_owner()


def test_gap_domain_or_source_swap_never_publishes_a_spliced_burst():
    for mode in ("gap","domain","source"):
        registry,channel,decoder,collector=setup(initial=True)
        collector.observe(frame(registry,0,voiced=True))
        swapped=frame(registry,2 if mode=="gap" else 1,voiced=True,
                      domain=object() if mode=="domain" else DOMAIN,
                      source=object() if mode=="source" else SOURCE)
        assert collector.observe(swapped) is None
        assert decoder.retired==1 and collector.snapshot()["counts"]["gap"]==1
        assert collector.close_on_owner()


def test_native_budget_cutoff_cannot_turn_quiet_or_eou_into_a_complete_vote():
    registry,channel,decoder,collector=setup(decoder=Decoder(native_eou=True,budget=False),initial=True)
    assert collector.observe(frame(registry,0,voiced=True)) is None
    assert decoder.retired==1 and collector.snapshot()["counts"]["budget"]==1
    collector.close_on_owner()


def test_owned_native_eou_completes_without_extra_eof_or_padding():
    registry,channel,decoder,collector=setup(decoder=Decoder(native_eou=True),initial=True)
    result=collector.observe(frame(registry,0,voiced=True))
    assert result.boundary is StopBoundaryKind.ASR_ENDPOINT and result.asr_pcm.size==8
    assert len(decoder.seen)==1 and decoder.retired==1
    collector.close_on_owner()


def test_burst_overflow_abstains_instead_of_cropping_a_prefix():
    registry=InputCauseRegistry();channel=registry.observer.open_channel();decoder=Decoder()
    collector=StopBurstCollector(decoder,registry.observer,channel,
        StopCollectorConfig(max_samples=16,max_frame_samples=8,preroll_samples=8,initial_boundary_owned=True),
        source_is_current=lambda _f:True)
    for n in (0,1,2): assert collector.observe(frame(registry,n,voiced=True)) is None
    assert collector.snapshot()["counts"]["overflow"]==1
    assert collector.close_on_owner()


def test_register_uses_earliest_reader_context_not_late_current_context():
    registry,channel,decoder,collector=setup()
    for n in range(3): collector.observe(frame(registry,n))
    registry.reserve_explicit()
    assert collector.observe(frame(registry,3,voiced=True)) is None
    assert decoder.created==0 and collector.snapshot()["counts"]["cause_stale"]==1
    collector.close_on_owner()


def test_retirement_uncertainty_retains_source_and_prevents_retry_or_successor():
    registry,channel,decoder,collector=setup(initial=True)
    def fail():raise RuntimeError("private cleanup detail")
    decoder.on_retire=fail
    collector.observe(frame(registry,0,voiced=True))
    collector.invalidate()
    assert decoder.retired==1 and collector.snapshot()["uncertain"]
    assert not collector.close_on_owner() and decoder.retired==1
    with pytest.raises(module.StopSourceError):setup()
    assert collector.snapshot()["samples"]==8


def test_source_rechecked_after_registration_and_no_native_when_revoked():
    registry=InputCauseRegistry();channel=registry.observer.open_channel();decoder=Decoder();calls=[]
    def current(_f):calls.append(True);return len(calls)==1
    collector=StopBurstCollector(decoder,registry.observer,channel,
        StopCollectorConfig(max_samples=128,max_frame_samples=8,preroll_samples=8,initial_boundary_owned=True),
        source_is_current=current)
    assert collector.observe(frame(registry,0,voiced=True)) is None and decoder.created==0
    collector.close_on_owner()


def test_worker_passes_same_full_pcm_and_preserves_original_renderer():
    registry,channel,cand=candidate(raw="Stop!")
    voter=Voter("Be quiet");worker,votes=worker_for(registry,voter)
    try:
        assert worker.submit(cand)
        assert wait_until(lambda:bool(votes))
        assert votes[0].candidate is cand and votes[0].candidate.raw_text=="Stop!"
        assert np.array_equal(voter.calls[0][0],cand.asr_pcm)
        assert voter.calls[0][1]==cand.sample_rate
    finally:assert worker.close(1)


@pytest.mark.parametrize("status",[EndpointTryStatus.COLD,EndpointTryStatus.BUSY,EndpointTryStatus.RETIRED,EndpointTryStatus.ERROR])
def test_worker_unavailable_or_unentered_busy_is_visible_and_never_publishes(status):
    registry,channel,cand=candidate();voter=Voter(status=status)
    worker,votes=worker_for(registry,voter,busy_wait_seconds=0)
    try:
        assert worker.submit(cand)
        assert wait_until(lambda:bool(worker.snapshot()["counts"].get(status.value)))
        assert votes==[] and len(voter.calls)==1
    finally:assert worker.close(1)


def test_candidate_copy_cannot_replace_full_source_with_a_prefix():
    registry,channel,cand=candidate()
    prefix=cand.asr_pcm[:8].copy();prefix.setflags(write=False)
    with pytest.raises(ValueError,match="altered complete STOP candidate"):
        replace(cand,asr_pcm=prefix)


def test_one_entered_call_and_latest_pending_keep_entered_pcm_until_native_return():
    registry,channel,first=candidate()
    entered,release=threading.Event(),threading.Event();seen=[]
    class Blocked(Voter):
        def try_transcribe_warmed(self,pcm,rate,*,is_current=None):
            seen.append(pcm.copy())
            if len(seen)==1:entered.set();assert release.wait(2)
            return EndpointTryResult(EndpointTryStatus.DECODED,SenseVoiceResult("Stop",pcm.size/rate))
    worker,votes=worker_for(registry,Blocked())
    try:
        assert worker.submit(first) and entered.wait(1)
        ref=weakref.ref(first.asr_pcm)
        _,_,second=candidate(registry,channel,10)
        assert worker.submit(second)
        _,_,third=candidate(registry,channel,20)
        assert worker.submit(third)
        del first,second;gc.collect()
        assert ref() is not None
        assert worker.snapshot()["active"]==worker.snapshot()["pending"]==1
        release.set();assert wait_until(lambda:len(votes)==1)
        assert votes[0].candidate is third and len(seen)==2
    finally:release.set();assert worker.close(1)


def test_source_or_explicit_input_revocation_while_native_entered_cannot_publish():
    registry,channel,cand=candidate();entered,release=threading.Event(),threading.Event()
    class Blocked(Voter):
        def try_transcribe_warmed(self,pcm,rate,*,is_current=None):
            entered.set();assert release.wait(2)
            return EndpointTryResult(EndpointTryStatus.DECODED,SenseVoiceResult("Stop",pcm.size/rate))
    worker,votes=worker_for(registry,Blocked())
    try:
        worker.submit(cand);assert entered.wait(1)
        registry.reserve_explicit();release.set()
        assert wait_until(lambda:worker.snapshot()["active"]==0)
        assert votes==[]
    finally:release.set();assert worker.close(1)


def test_control_worker_does_not_wait_for_the_distinct_qwen_lease():
    registry,channel,cand=candidate();entered,release=threading.Event(),threading.Event()
    qwen=EndpointModelLease(object,lambda _n:None)
    def block(_native):entered.set();assert release.wait(2)
    thread=threading.Thread(target=lambda:qwen.run(block));thread.start();assert entered.wait(1)
    worker,votes=worker_for(registry,Voter())
    try:
        assert worker.submit(cand) and wait_until(lambda:bool(votes))
        assert not release.is_set()
    finally:
        release.set();thread.join(1);qwen.retire();assert qwen.wait_closed(1)
        assert worker.close(1)


def test_publisher_can_close_reentrantly_without_lock_or_self_join():
    registry,channel,cand=candidate();called=threading.Event();holder={}
    def publish(vote):
        assert holder["worker"].close(1) is False
        called.set();return registry.claim_stop(vote.candidate.cause)
    worker,votes=worker_for(registry,Voter(),publish=publish);holder["worker"]=worker
    assert worker.submit(cand) and called.wait(1)
    assert worker.wait_closed(1)


def test_uncertain_thread_launch_never_accepts_work_or_allows_restart():
    class Thread:
        def __init__(self,**kwargs):pass
        def start(self):raise RuntimeError("private launch detail")
    registry,channel,cand=candidate()
    worker=StopVerifierWorker(Voter(),registry.observer,lambda _c:True,lambda _v:True,thread_factory=Thread)
    assert not worker.start() and not worker.submit(cand) and not worker.close()
    successor=StopVerifierWorker(Voter(),registry.observer,lambda _c:True,lambda _v:True)
    assert not successor.start()


def test_all_routine_representations_and_snapshots_are_private_text_free():
    registry,channel,cand=candidate(raw="STOP!")
    voter=Voter("private unrecognized hypothesis")
    worker,votes=worker_for(registry,voter)
    try:
        worker.submit(cand);assert wait_until(lambda:worker.snapshot()["active"]==0 and voter.calls)
        rendered=repr(cand)+repr(worker)+json.dumps(worker.snapshot())
        assert "STOP!" not in rendered and "private unrecognized" not in rendered
        assert votes==[]
    finally:assert worker.close(1)


def test_close_keeps_entered_pcm_and_blocks_clean_successor_until_true_return():
    registry,channel,cand=candidate();entered,release=threading.Event(),threading.Event()
    class Blocked(Voter):
        def try_transcribe_warmed(self,pcm,rate,*,is_current=None):
            entered.set();assert release.wait(2)
            return EndpointTryResult(EndpointTryStatus.DECODED,SenseVoiceResult("Stop",pcm.size/rate))
    worker,votes=worker_for(registry,Blocked());worker.submit(cand);assert entered.wait(1)
    ref=weakref.ref(cand.asr_pcm);del cand;gc.collect()
    assert not worker.close(.01) and ref() is not None and votes==[]
    successor=StopVerifierWorker(Voter(),registry.observer,lambda _c:True,lambda _v:True)
    assert not successor.start()
    release.set();assert worker.wait_closed(1)
    assert successor.start();assert successor.close(1)


def test_clean_restart_cannot_retry_the_same_already_entered_candidate():
    registry,channel,cand=candidate();voter=Voter("not a stop")
    worker,votes=worker_for(registry,voter)
    assert worker.submit(cand);assert wait_until(lambda:len(voter.calls)==1 and worker.snapshot()["active"]==0)
    assert worker.close(1)
    next_voter=Voter();successor,votes=worker_for(registry,next_voter)
    try:assert not successor.submit(cand) and next_voter.calls==[]
    finally:assert successor.close(1)


def test_publisher_and_observer_callbacks_are_outside_worker_lock():
    registry,channel,cand=candidate();holder={};checks=[]
    def probe():
        outcomes=[]
        def other():
            acquired=holder["worker"]._condition.acquire(blocking=False)
            outcomes.append(acquired)
            if acquired:holder["worker"]._condition.release()
        thread=threading.Thread(target=other);thread.start();thread.join(1)
        assert outcomes==[True];checks.append(True)
    def publish(vote):probe();return registry.claim_stop(vote.candidate.cause)
    def report(_outcome):probe()
    worker,votes=worker_for(registry,Voter(),publish=publish,report=report);holder["worker"]=worker
    try:worker.submit(cand);assert wait_until(lambda:len(checks)==2)
    finally:assert worker.close(1)


def test_asr_and_speaker_pcm_keep_distinct_rate_domains():
    registry=InputCauseRegistry();channel=registry.observer.open_channel();decoder=Decoder(native_eou=True)
    config=StopCollectorConfig(sample_rate=16000,gate_sample_rate=48000,max_samples=128,
        max_frame_samples=8,preroll_samples=8,initial_boundary_owned=True)
    collector=StopBurstCollector(decoder,registry.observer,channel,config,source_is_current=lambda _f:True)
    raw=frame(registry,0,voiced=True)
    raw=replace(raw,gate_pcm=np.arange(24,dtype="float32"))
    result=collector.observe(raw)
    assert result.sample_rate==16000 and result.gate_sample_rate==48000
    assert result.asr_pcm.size==8 and result.gate_pcm.size==24
    assert collector.close_on_owner()


def test_decoder_reentrant_close_cannot_publish_or_double_retire():
    registry,channel,decoder,collector=setup(initial=True)
    decoder.on_feed=collector.request_close
    assert collector.observe(frame(registry,0,voiced=True)) is None
    assert collector.close_on_owner() and decoder.retired==1


def test_ambiguous_stream_construction_prevents_retry_and_retains_source():
    registry,channel,decoder,collector=setup(initial=True)
    def fail():decoder.created+=1;raise RuntimeError("private stream constructor")
    decoder.new_stream=fail
    assert collector.observe(frame(registry,0,voiced=True)) is None
    for n in (1,2,3):collector.observe(frame(registry,n))
    assert decoder.created==1 and collector.snapshot()["uncertain"] and not collector.close_on_owner()


@pytest.mark.parametrize("changes",[{"sample_rate":True},{"sample_rate":1},{"gate_sample_rate":0},
    {"max_samples":10**400},{"max_frame_samples":0},{"quiet_blocks":True},{"quiet_blocks":1},{"quiet_blocks":65},
    {"preroll_samples":-1},{"initial_boundary_owned":1}])
def test_invalid_collector_bounds_fail_before_stream_or_allocation(changes):
    with pytest.raises(ValueError,match="invalid STOP collector bounds"):
        StopCollectorConfig(**changes)


@pytest.mark.parametrize("changes",[{"asr_pcm":np.zeros((2,4),dtype="float32")},
    {"asr_pcm":np.zeros(9,dtype="float32")},{"asr_pcm":np.array([np.nan],dtype="float32")},
    {"asr_pcm":[0.]*8},{"gate_pcm":np.zeros(4,dtype="float32")}])
def test_invalid_frame_cannot_start_native_or_silently_crop(changes):
    registry,channel,decoder,collector=setup(initial=True)
    assert collector.observe(replace(frame(registry,0,voiced=True),**changes)) is None
    assert decoder.created==0 and collector.close_on_owner()


def test_registration_does_not_hold_collector_lock():
    effect=threading.RLock();registry=InputCauseRegistry(effect_lock=effect)
    channel=registry.observer.open_channel();decoder=Decoder();before_register=threading.Event()
    def current(_frame):before_register.set();return True
    collector=StopBurstCollector(decoder,registry.observer,channel,
        StopCollectorConfig(max_samples=128,max_frame_samples=8,preroll_samples=8,initial_boundary_owned=True),
        source_is_current=current)
    def capture_owner():
        try:collector.observe(frame(registry,0,voiced=True))
        finally:collector.close_on_owner()
    thread=threading.Thread(target=capture_owner)
    try:
        with effect:
            thread.start();assert before_register.wait(1)
            acquired=collector._lifecycle.acquire(blocking=False)
            assert acquired
            if acquired:collector._lifecycle.release()
    finally:thread.join(1)
    assert not thread.is_alive() and collector.closed


def test_foreign_close_request_does_not_retire_native_on_wrong_thread():
    registry,channel,decoder,collector=setup(initial=True)
    collector.observe(frame(registry,0,voiced=True))
    thread=threading.Thread(target=collector.request_close);thread.start();thread.join(1)
    assert decoder.retired==0
    assert collector.close_on_owner() and decoder.retired==1


def test_retirement_callback_can_request_close_without_double_native_free():
    registry,channel,decoder,collector=setup(initial=True)
    collector.observe(frame(registry,0,voiced=True))
    def request():collector.request_close()
    decoder.on_retire=request
    assert collector.close_on_owner() and decoder.retired==1


def test_revoke_and_idle_keep_shared_model_alive_and_suppress_old_case_result():
    registry,channel,cand=candidate();entered,release=threading.Event(),threading.Event()
    class Blocked(Voter):
        def try_transcribe_warmed(self,pcm,rate,*,is_current=None):
            entered.set();assert release.wait(2)
            return EndpointTryResult(EndpointTryStatus.DECODED,SenseVoiceResult("Stop",pcm.size/rate))
    worker,votes=worker_for(registry,Blocked())
    try:
        worker.submit(cand);assert entered.wait(1)
        assert not worker.wait_idle(.001)
        assert worker.revoke()=={"active_retained":True,"pending_released":0}
        release.set();assert worker.wait_idle(1) and votes==[]
        assert worker.snapshot()["started"] and not worker.snapshot()["closing"]
    finally:release.set();assert worker.close(1)


def test_unowned_flush_cannot_invent_completion_or_padding():
    registry,channel,decoder,collector=setup(initial=True)
    assert collector.feed(frame(registry,0,voiced=True)) is None
    assert collector.flush() is None and decoder.retired==1 and len(decoder.seen)==1
    assert not collector.snapshot()["ready"] and collector.close()


def test_replay_complete_keeps_only_full_caller_pcm_and_marks_distinct_boundary():
    from always_on_agent.acoustic import AcousticSource
    registry=InputCauseRegistry();channel=registry.observer.open_channel()
    class ReplayDecoder(Decoder):
        def finish_source(self,stream):
            # Transport lexical flush can report EOU, but cannot change the
            # source proof or turn it into an ASR_ENDPOINT authority.
            self.seen.append(np.zeros(8,dtype="float32"))
            return DecoderObservation("Stop",True,True)
    decoder=ReplayDecoder(native_eou=True)
    collector=StopBurstCollector(decoder,registry.observer,channel,
        StopCollectorConfig(max_samples=128,max_frame_samples=8,preroll_samples=8,
                            allow_replay_source_complete=True),source_is_current=lambda _f:True)
    for n in range(4):
        assert collector.feed(frame(registry,n,voiced=False,origin=AcousticSource.FILE_REPLAY)) is None
    result=collector.complete_replay_source_on_owner(32)
    assert result.boundary is StopBoundaryKind.SOURCE_COMPLETE
    assert result.origin is AcousticSource.FILE_REPLAY and result.asr_pcm.size==32
    expected=np.concatenate([np.full(8,n/100,dtype="float32") for n in range(4)])
    assert np.array_equal(result.asr_pcm,expected) and len(decoder.seen)==5
    assert collector.close()


def test_replay_complete_rejects_prefix_count_and_live_origin_before_flush():
    from always_on_agent.acoustic import AcousticSource
    for wrong_count in (True,16):
        registry=InputCauseRegistry();channel=registry.observer.open_channel();decoder=Decoder()
        decoder.finish_source=lambda _stream:pytest.fail("prefix must not lexically flush")
        collector=StopBurstCollector(decoder,registry.observer,channel,
            StopCollectorConfig(max_samples=128,max_frame_samples=8,preroll_samples=8,
                                allow_replay_source_complete=True),source_is_current=lambda _f:True)
        collector.feed(frame(registry,0,origin=AcousticSource.FILE_REPLAY))
        assert collector.complete_replay_source_on_owner(wrong_count) is None
        assert collector.close()
    registry,channel,decoder,collector=setup(initial=True)
    collector.feed(frame(registry,0,voiced=True))
    assert collector.complete_replay_source_on_owner(8) is None
    assert collector.close()


@pytest.mark.parametrize("change",["sample_rate","gate_sample_rate","boundary","origin","source_start"])
def test_sealed_candidate_cannot_replace_pcm_interpretation_or_source_metadata(change):
    _,_,result=candidate()
    replacements={"sample_rate":8000,"gate_sample_rate":48000,
        "boundary":StopBoundaryKind.ASR_ENDPOINT,"origin":object(),"source_start":999}
    with pytest.raises(ValueError,match="altered complete STOP candidate"):
        replace(result,**{change:replacements[change]})


def test_readonly_array_dtype_reinterpretation_is_rejected_before_native_entry():
    registry,_,result=candidate()
    result.asr_pcm.dtype=np.int32
    voter=Voter();worker,votes=worker_for(registry,voter)
    try:
        assert not worker.submit(result)
        assert voter.calls==[] and votes==[]
    finally:assert worker.close(1)


def test_origin_swap_without_explicit_stable_source_envelope_invalidates_burst():
    registry,_,decoder,collector=setup(initial=True)
    collector.observe(frame(registry,0,voiced=True))
    assert collector.observe(frame(registry,1,voiced=True,origin=object())) is None
    assert decoder.retired==1 and collector.active_cause is None
    assert collector.close_on_owner()


@pytest.mark.parametrize("fresh_quiet",[0,1,2])
def test_input_context_rollover_cannot_reuse_old_quiet_as_control_boundary(fresh_quiet):
    registry,channel,decoder,collector=setup()
    for n in range(3):collector.observe(frame(registry,n))
    assert registry.advance_epoch(1)
    for n in range(3,3+fresh_quiet):collector.observe(frame(registry,n))
    assert collector.observe(frame(registry,3+fresh_quiet,voiced=True)) is None
    assert collector.active_cause is None and decoder.created==0
    assert collector.close_on_owner()


def test_active_exact_cause_survives_own_barge_context_rollover_without_pcm_loss():
    registry,channel,decoder,collector=setup(initial=True)
    collector.observe(frame(registry,0,voiced=True));cause=collector.active_cause
    assert registry.advance_epoch(1,preserve_cause=cause)
    collector.observe(frame(registry,1,voiced=True))
    for n in (2,3):assert collector.observe(frame(registry,n)) is None
    result=collector.observe(frame(registry,4))
    assert result is not None and result.cause is cause and result.asr_pcm.size==5*8
    assert decoder.created==decoder.retired==1
    assert collector.close_on_owner()


def test_old_queued_quiet_never_counts_towards_new_context_boundary():
    registry,channel,decoder,collector=setup()
    for n in range(3):collector.observe(frame(registry,n))
    old=registry.context_cell.value
    assert registry.advance_epoch(1)
    for n in (3,4):collector.observe(replace(frame(registry,n),reader_context=old))
    collector.observe(frame(registry,5))
    assert collector.observe(frame(registry,6,voiced=True)) is None
    assert decoder.created==0 and collector.active_cause is None
    assert collector.close_on_owner()
