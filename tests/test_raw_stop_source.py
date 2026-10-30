"""Raw producer safety/causality with fake model inference only."""
from dataclasses import replace
import threading
import time
from types import SimpleNamespace, MethodType

import numpy as np
import pytest

from always_on_agent.acoustic import AcousticSource
from always_on_agent.input_causes import InputCauseRegistry
from core.engines import _silero_raw_v4 as raw_module
from core.engines import _verified_stop as source_module
from core.engines._silero_raw_v4 import RawV4Observer
from core.engines._sherpa_verified_stop import SherpaVerifiedStopSource
from core.engines._verified_stop import DecoderObservation
from core.engines._endpoint_lease import EndpointTryResult, EndpointTryStatus
from core.engines._sense_voice import SenseVoiceResult


@pytest.fixture(autouse=True)
def isolation(monkeypatch):
    monkeypatch.setattr(source_module,"_WORKER_REGISTRY",[])
    monkeypatch.setattr(source_module,"_UNCERTAIN_COLLECTORS",[])
    monkeypatch.setattr(raw_module,"_read_pinned_model",lambda _:b"fake model")


class Ort:
    def __init__(self): self.calls=[]; self.failure=False
    def get_providers(self): return ["CPUExecutionProvider"]
    def get_session_options(self): return SimpleNamespace(intra_op_num_threads=1,inter_op_num_threads=1,execution_mode=0)
    def get_inputs(self):
        return [SimpleNamespace(name=n,type=t,shape=s) for n,t,s in [
            ("input","tensor(float)",["batch","sequence"]),("sr","tensor(int64)",[]),
            ("h","tensor(float)",[2,"batch",64]),("c","tensor(float)",[2,"batch",64])]]
    def get_outputs(self):
        return [SimpleNamespace(name=n,type=t,shape=s) for n,t,s in [
            ("output","tensor(float)",["batch",1]),("hn","tensor(float)",[2,"batch",64]),("cn","tensor(float)",[2,"batch",64])]]
    def run(self,names,feed):
        if self.failure: raise RuntimeError("PRIVATE neural error")
        self.calls.append(feed["input"].copy())
        level=float(np.mean(np.abs(feed["input"])))
        p=.95 if level>.3 else .4 if level>.1 else .05
        return [np.array([[p]],dtype="float32"),feed["h"].copy(),feed["c"].copy()]


class Decoder:
    def __init__(self,owner): self.owner=owner; self.streams=[]; self.retired=0; self.fail_retire=None; self.always_stop=False; self.override=None
    def new_stream(self):
        stream=[]; self.streams.append(stream); return stream
    def feed(self,stream,pcm,rate):
        stream.append(pcm.copy())
        full=np.concatenate(stream)
        text="Stop" if self.always_stop or np.max(full)>.5 else ""
        if not self.always_stop and np.any(full<-.1): text="do not stop"
        if self.override is not None: text=self.override
        return DecoderObservation(text,True)
    def retire_stream(self,stream):
        self.retired+=1
        if self.fail_retire: self.fail_retire()


class Voter:
    def __init__(self): self.calls=[]; self.entered=None; self.release=None; self.text="Stop"
    def try_transcribe_warmed(self,pcm,rate,*,is_current):
        self.calls.append(pcm.copy())
        if self.entered is not None: self.entered.set(); self.release.wait(2)
        return EndpointTryResult(EndpointTryStatus.DECODED,SenseVoiceResult(self.text,pcm.size/rate))


class Driver:
    def __init__(self,*,raw=True,claim=False,max_samples=352000,preroll=.8,source_kind=AcousticSource.LIVE_CAPTURE):
        self.registry=InputCauseRegistry(); self.ort=Ort(); self.voter=Voter(); self.votes=[]; self.metrics=[]
        self.loads=0; self.sequence=0; self.sample=0; self.claim=claim
        cfg=SimpleNamespace(sample_rate=16000,block_sec=.1,barge_word_cut_vad_preroll_sec=.3,
            asr_final_preroll_sec=preroll,asr_stop_observer="silero_raw_v4" if raw else "",
            asr_stop_confirmation="complete_source_v1",provider="cpu",vad_model="fake",
            barge_word_cut_require_speaker=False)
        self.engine=SimpleNamespace(config=cfg,_cb=SimpleNamespace(input_observer=self.registry.observer,on_metric=self.metrics.append),
            _capture_resolution=object(),_gen_lock=threading.Lock(),_speak_gen=0,_playback_generation=0,
            _speaking=threading.Event(),_stop_speaking=threading.Event(),
            _asr_utterance_limit_samples=lambda:max_samples,_final_verifier=self.voter)
        self.engine._capture_callback_is_current=lambda epoch:epoch==0
        self.engine._captured_source_is_current=lambda frame:frame.source_generation==1 and frame.source_device=="fake"
        self.engine._publish_verified_stop=self.publish
        from core.engines.sherpa import SherpaOnnxEngine
        self.engine._reads_like_own_speech=MethodType(SherpaOnnxEngine._reads_like_own_speech,self.engine)
        self.engine._now_playing=""; self.engine._recent_spoken=()
        self.played=()
        def raw_factory(engine):
            self.loads+=1
            return RawV4Observer("fake",session_factory=lambda _:self.ort)
        self.source=SherpaVerifiedStopSource(self.engine,raw_factory=raw_factory,decoder_factory=Decoder,
            vad_factory=lambda _:pytest.fail("raw mode must not load another control VAD"),source_kind=source_kind)
        self.engine._verified_stop_source=self.source; self.source.bind_decoder(object())

    def publish(self,vote):
        hook=getattr(self,"publish_hook",None)
        if hook is not None: return hook(vote)
        if self.claim:
            if not self.registry.claim_stop(vote.candidate.cause): return False
            self.registry.advance_epoch(self.registry.context_cell.value.epoch+1)
        self.votes.append(vote); return True

    def block(self,pcm,*,reader=None,physical_rate=16000,**changes):
        count=int(pcm.size); physical_count=count*physical_rate//16000
        frame=SimpleNamespace(pcm=pcm,sample_rate_hz=physical_rate,sequence=self.sequence,
            captured_at=1+(self.sample+count)/16000,capture_epoch=0,source_generation=1,capture_generation=0,
            captured_started_at=1+self.sample/16000,source_device="fake",
            source_sample_start=self.sample*physical_rate//16000,
            source_sample_end=self.sample*physical_rate//16000+physical_count,gap_before=None)
        for key,value in changes.items(): setattr(frame,key,value)
        context=SimpleNamespace(source_domain=self.engine._capture_resolution,authority_source_generation=1,
            authority_source_device="fake",os_echo_route_verified=False,word_cut_route_verified=False,
            speaker_authority_available=False,speaker_authority=None,speaking=self.engine._speaking.is_set(),barge_watch_active=False,
            speak_generation=self.engine._speak_gen,playback_generation=self.engine._playback_generation,
            input_observation=reader or self.registry.context_cell.value,played_texts=self.played)
        self.sequence+=1; self.sample+=count
        return frame,context,pcm,pcm.copy()

    def feed(self,pcm,**changes):
        result=self.source.observe(*self.block(pcm,**changes)); time.sleep(.001); return result
    def wave(self,pcm):
        for start in range(0,pcm.size,1600): self.feed(pcm[start:start+1600])
    def close(self):
        self.source.close_on_owner(); assert self.source._worker.wait_closed(2)


def tone(samples,value): return np.full(samples,value,dtype="float32")


def test_eight_window_short_source_observed_and_full_real_wave_verified():
    d=Driver()
    try:
        d.wave(tone(24000,0))
        d.wave(tone(4096,.8))
        d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and len(d.votes)==1
        candidate=d.votes[0].candidate
        assert np.array_equal(candidate.asr_pcm,d.voter.calls[0])
        assert np.array_equal(candidate.asr_pcm,np.concatenate(d.source._decoder.streams[0]))
        assert np.count_nonzero(candidate.asr_pcm)==4096
        assert d.loads==1
    finally: d.close()


def test_source_readiness_does_not_require_zero_carry_every_capture_block():
    d=Driver()
    try:
        for _ in range(15): d.feed(tone(1600,0))
        snap=d.source.snapshot()["raw"]
        assert snap["ready"] and snap["pending_frames"]<=1
        assert snap["unclassified_samples"]==24000%512
        assert d.source.current_cause is None
    finally: d.close()


def test_unknown_EOF_frame_is_not_flushed_or_padded_to_complete_stop():
    d=Driver()
    try:
        d.wave(tone(24000,0)); d.wave(tone(4096,.8))
        assert d.source.wait_idle(1) and d.votes==[]
        assert d.source.snapshot()["raw"]["pending_frames"]>0
        assert d.source.current_cause is not None
    finally: d.close()


def test_stop_epoch_change_rearms_from_fresh_quiet_without_extra_input_advance():
    d=Driver(claim=True)
    try:
        fixture=np.concatenate((tone(24000,0),tone(4096,.8),tone(24000,0),tone(4096,.8),tone(24000,0)))
        d.wave(fixture)
        assert d.source.wait_idle(2) and len(d.votes)==2
        assert d.registry.context_cell.value.epoch==2
        assert d.loads==1
    finally: d.close()


def test_midband_prefix_longer_than_preroll_is_never_trimmed_into_stop():
    d=Driver()
    try:
        d.wave(tone(24000,0)); d.wave(tone(24000,-.2)); d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and d.votes==[] and d.voter.calls==[]
        whole=np.concatenate(d.source._decoder.streams[0])
        assert np.count_nonzero(whole<-.1)==24000
    finally: d.close()


def test_high_presence_before_initial_quiet_observes_ordinary_only():
    d=Driver()
    try:
        cause=d.feed(tone(1600,.8))
        assert cause is not None and d.registry.admit(cause)
        d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and d.votes==[] and d.source._decoder.streams==[]
    finally: d.close()


def test_first_ordinary_word_after_short_initial_low_history_keeps_prefix_order():
    d=Driver()
    try:
        d.wave(tone(11200,0)); d.feed(tone(1600,.8))
        cause=d.source.current_cause
        assert cause is not None and d.registry.admit(cause)
        assert not d.source._raw_failed and d.loads==1
        d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(1) and d.votes==[]
    finally: d.close()


def test_forced_or_overlong_control_keeps_ordinary_long_turn_cause():
    d=Driver()
    try:
        d.wave(tone(24000,0)); d.feed(tone(1600,.8)); cause=d.source.current_cause
        channel=d.source._channel
        d.wave(tone(26*16000,.8))
        assert d.source.current_cause is cause and d.source._channel is channel
        assert d.source.cause_for_speech(25) is cause and d.registry.admit(cause)
        assert d.source.wait_idle(1) and d.votes==[]
        assert d.source._raw._unit.tainted and not d.source._raw._unit.eligible
        d.wave(tone(24000,0)); d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and len(d.votes)==1 and d.loads==1
    finally: d.close()


@pytest.mark.parametrize("prefix_level",[.8,.2])
def test_explicit_context_change_during_voice_never_rebases_continuation(prefix_level):
    d=Driver()
    try:
        d.wave(tone(24000,0)); d.feed(tone(1600,prefix_level)); old=d.source.current_cause
        explicit=d.registry.reserve_explicit()
        d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(1) and d.votes==[] and not d.registry.admit(old)
        assert set(d.registry._entries)=={explicit}
        d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and len(d.votes)==1
    finally: d.close()


def test_exact_preserved_own_barge_cause_survives_mixed_reader_window():
    d=Driver()
    try:
        d.wave(tone(24000,0)); d.feed(tone(1600,.8)); cause=d.source.current_cause
        assert d.registry.advance_epoch(1,preserve_cause=cause)
        d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and len(d.votes)==1
        assert d.votes[0].candidate.cause is cause and d.loads==1
    finally: d.close()


def test_pending_old_reader_tail_cannot_be_retagged_when_positive_window_completes():
    d=Driver()
    try:
        d.wave(tone(15360,0))  # classified watermark exactly512-aligned
        d.feed(tone(200,.8))  # unclassified old-context real tail
        explicit=d.registry.reserve_explicit()
        d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(1) and d.votes==[] and set(d.registry._entries)=={explicit}
    finally: d.close()


@pytest.mark.parametrize("kind",[AcousticSource.LIVE_CAPTURE,AcousticSource.SCRIPTED])
def test_source_kind_is_bound_before_candidate_creation(kind):
    d=Driver(source_kind=kind)
    try:
        d.wave(tone(24000,0)); d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and len(d.votes)==1
        assert all(span.source is kind for span in d.votes[0].candidate.origin.acoustic.spans)
    finally: d.close()


@pytest.mark.parametrize("change",[{"sample_rate":16000.0},{"sample_rate":True},
    {"sample_rate":48000},{"block_sec":.05},{"asr_stop_observer":True},
    {"asr_stop_observer":"unknown"}])
def test_unsupported_raw_recipe_rejected_before_opening_or_loading(change):
    d=Driver()
    try:
        old=d.registry.context_cell.value
        for key,value in change.items(): setattr(d.engine.config,key,value)
        with pytest.raises(ValueError):
            SherpaVerifiedStopSource(d.engine,raw_factory=lambda _:pytest.fail("model construction"))
        assert d.registry.context_cell.value is old and d.loads==1
    finally: d.close()


@pytest.mark.parametrize("kind",[AcousticSource.FILE_REPLAY,AcousticSource.UNKNOWN,"scripted",None])
def test_invalid_source_kind_rejected_before_observer_mutation(kind):
    d=Driver()
    try:
        old=d.registry.context_cell.value
        with pytest.raises(ValueError):
            SherpaVerifiedStopSource(d.engine,source_kind=kind,raw_factory=lambda _:pytest.fail("model"))
        assert d.registry.context_cell.value is old
    finally: d.close()


def test_finite_DSP_overshoot_passes_unchanged_and_physical48k_metadata_does_not_mutate_logical16k():
    d=Driver()
    try:
        for _ in range(15): d.feed(tone(1600,0),physical_rate=48000)
        for _ in range(3): d.feed(tone(1600,1.2),physical_rate=48000)
        for _ in range(15): d.feed(tone(1600,0),physical_rate=48000)
        assert d.source.wait_idle(2) and len(d.votes)==1
        assert np.max(d.votes[0].candidate.asr_pcm)==np.float32(1.2)
        assert d.engine.config.sample_rate==16000 and d.votes[0].candidate.sample_rate==16000
        assert d.votes[0].candidate.origin.captured.sample_rate_hz==48000
    finally: d.close()


def test_raw_neural_error_revokes_before_retire_latches_and_never_reloads():
    d=Driver()
    try:
        d.wave(tone(24000,0)); d.feed(tone(1600,.8)); cause=d.source.current_cause
        decoder=d.source._decoder
        decoder.fail_retire=lambda:pytest.fail("neural failure must close registry first") if d.registry.observer.is_live(cause) else None
        d.ort.failure=True
        d.feed(tone(1600,.8))
        assert not d.registry.observer.is_live(cause) and d.source._raw_failed
        before=len(d.ort.calls)
        for _ in range(5): d.feed(tone(1600,.8))
        assert len(d.ort.calls)==before and d.loads==1 and d.votes==[]
        assert d.metrics.count("verified_stop_source_unavailable")==1
    finally: d.close()


def test_invalid_pcm_revokes_old_source_then_resets_without_model_reload():
    d=Driver()
    try:
        d.wave(tone(24000,0)); d.feed(tone(1600,.8)); old=d.source.current_cause
        decoder=d.source._decoder
        decoder.fail_retire=lambda:pytest.fail("source still claimable during cleanup") if d.registry.observer.is_live(old) else None
        bad=tone(1600,0); bad[0]=np.nan
        d.feed(bad)
        assert not d.registry.observer.is_live(old) and not d.source._raw_failed and d.loads==1
        d.wave(tone(24000,0)); d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and len(d.votes)==1
    finally: d.close()


def direct_frame(d,pcm):
    from core.engines._verified_stop import StopSourceFrame
    captured,context,asr,gate=d.block(pcm)
    origin=d.source._origin(captured,context)
    return StopSourceFrame(captured.sequence,captured.source_sample_start,captured.source_sample_end,
        asr,gate,context.input_observation,d.source._source_token,d.source._domain_token,origin,False,
        origin_token=d.source._origin_token)


@pytest.mark.parametrize("change",[{"synthetic":True},{"discontinuity":True},{"trimmed":True},
    {"folded":True},{"sequence":True},{"source_start":-1},{"source_end":False},{"voiced":1}])
def test_raw_source_shared_validator_rejects_flags_and_bad_first_geometry_before_NN(change):
    from core.engines._raw_stop_source import RawSourceInputError
    d=Driver()
    try:
        frame=replace(direct_frame(d,tone(1600,0)),**change)
        with pytest.raises(RawSourceInputError): d.source._raw.feed(frame)
        assert d.ort.calls==[]
    finally: d.close()


def test_raw_consumer_rejects_forged_replaced_and_replayed_actions():
    from core.engines._raw_stop_source import RawFrameAction, RawSourceInputError
    d=Driver()
    try:
        actions=d.source._raw.feed(direct_frame(d,tone(1600,0)))
        if not actions: actions=d.source._raw.feed(direct_frame(d,tone(1600,0)))
        action=actions[0]
        with pytest.raises(RawSourceInputError):
            d.source._collector.consume(RawFrameAction(action.frame,action.proof,action.unit,action.end))
        with pytest.raises(RawSourceInputError):
            d.source._collector.consume(replace(action,proof=replace(action.proof,quiet=True)))
        assert d.source._collector.consume(action) is None
        with pytest.raises(RawSourceInputError): d.source._collector.consume(action)
        assert d.source._decoder.streams==[]
    finally: d.close()


def test_raw_actions_must_be_consumed_FIFO_before_any_native_decode():
    from core.engines._raw_stop_source import RawSourceInputError
    d=Driver()
    try:
        d.wave(tone(24000,0)); actions=[]
        for _ in range(2): actions.extend(d.source._raw.feed(direct_frame(d,tone(3200,.8))))
        assert len(actions)>=2 and d.source._decoder.streams==[]
        with pytest.raises(RawSourceInputError): d.source._collector.consume(actions[1])
        assert d.source._decoder.streams==[]
    finally: d.close()


def test_closed_candidate_geometry_and_original_samples_are_rechecked():
    d=Driver()
    try:
        d.wave(tone(24000,0)); d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and len(d.votes)==1
        candidate=d.votes[0].candidate
        assert d.source._raw.candidate_current(candidate)
        original=candidate.end_sequence
        object.__setattr__(candidate,"end_sequence",original+1)
        assert not d.source._raw.candidate_current(candidate)
        object.__setattr__(candidate,"end_sequence",original)
        candidate.asr_pcm.setflags(write=True); candidate.asr_pcm[0]+=.01; candidate.asr_pcm.setflags(write=False)
        assert not d.source._raw.candidate_current(candidate)
    finally: d.close()


def test_consecutive_maximum_valid_frames_fit_whole_frame_defer_bound():
    d=Driver()
    try:
        for _ in range(8): d.feed(tone(3200,0))
        assert not d.source._raw_failed and d.loads==1
        assert d.source.snapshot()["raw"]["ready"]
    finally: d.close()


def test_three_tiny_frames_cannot_shorten_extra_real_quiet_duration():
    d=Driver()
    try:
        d.wave(tone(24000,0)); d.wave(tone(4096,.8))
        d.wave(tone(8192,0))  # raw end timer is not yet an extra300ms quiet proof
        for _ in range(3): d.feed(tone(512,0))
        assert d.source.wait_idle(1) and d.votes==[]
        d.wave(tone(8000,0))
        assert d.source.wait_idle(2) and len(d.votes)==1
    finally: d.close()


@pytest.mark.parametrize("field",["captured_started_at","captured_at","first_speech_at"])
def test_nonfinite_source_time_is_rejected_before_neural_input(field):
    from core.engines._raw_stop_source import RawSourceInputError
    d=Driver()
    try:
        frame=direct_frame(d,tone(1600,0)); origin=frame.origin
        if field=="first_speech_at": origin=replace(origin,first_speech_at=float("nan"))
        else: origin=replace(origin,captured=replace(origin.captured,**{field:float("nan")}))
        with pytest.raises(RawSourceInputError): d.source._raw.feed(replace(frame,origin=origin))
        assert d.ort.calls==[]
    finally: d.close()


def test_uncertain_retirement_never_leaves_old_source_claimable_or_reopens_channel():
    d=Driver()
    try:
        d.wave(tone(24000,0)); d.feed(tone(1600,.8)); old=d.source.current_cause
        def fail():
            assert not d.registry.observer.is_live(old)
            raise RuntimeError("uncertain fake native retirement")
        d.source._decoder.fail_retire=fail
        d.feed(tone(1600,0),gap_before=object())
        assert d.source._channel is None and not d.registry.admit(old) and d.loads==1
    finally:
        d.source.request_close(); d.source.close_on_owner(); d.source._raw.close()
        assert d.source._worker.wait_closed(2)


def test_new_known_onset_revokes_old_entered_verifier_before_its_return():
    d=Driver(); entered=threading.Event(); release=threading.Event()
    d.voter.entered=entered; d.voter.release=release
    try:
        d.wave(tone(24000,0)); d.wave(tone(4096,.8)); d.wave(tone(16000,0))
        assert entered.wait(1)
        old=d.source._raw._units[-1].cause
        d.feed(tone(1600,.8)); fresh=d.source.current_cause
        assert fresh is not None and fresh is not old and not d.registry.observer.is_live(old)
        release.set(); d.wave(tone(2496,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and len(d.votes)==1 and d.votes[0].candidate.cause is fresh
    finally: release.set(); d.close()


def test_new_known_onset_beats_old_publisher_that_already_passed_worker_precheck():
    d=Driver(); entered=threading.Event(); release=threading.Event(); first=[True]
    def publish(vote):
        if first[0]:
            first[0]=False; entered.set(); assert release.wait(2)
        if not d.registry.claim_stop(vote.candidate.cause): return False
        d.votes.append(vote); return True
    d.publish_hook=publish
    try:
        d.wave(tone(24000,0)); d.wave(tone(4096,.8)); d.wave(tone(16000,0))
        assert entered.wait(1)
        old=d.source._raw._units[-1].cause
        d.feed(tone(1600,.8)); fresh=d.source.current_cause
        assert fresh is not None and not d.registry.observer.is_live(old)
        release.set(); d.wave(tone(2496,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and len(d.votes)==1 and d.votes[0].candidate.cause is fresh
    finally: release.set(); d.close()


def test_playing_origin_survives_only_its_exact_promoted_owned_cut():
    d=Driver(); d.engine._speaking.set()
    try:
        d.wave(tone(24000,0)); d.feed(tone(1600,.8)); cause=d.source.current_cause
        assert d.registry.advance_epoch(1,preserve_cause=cause)
        d.engine._speak_gen+=1; d.engine._stop_speaking.set(); d.engine._speaking.clear()
        d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and len(d.votes)==1 and d.votes[0].candidate.cause is cause
    finally: d.close()


@pytest.mark.parametrize("failure",["no_promotion","new_playback_active","new_playback_ended","extra_generation"])
def test_stop_playback_staleness_cannot_revoke_ordinary_source_or_gain_cut_authority(failure):
    d=Driver(); d.engine._speaking.set()
    try:
        d.wave(tone(24000,0)); d.feed(tone(1600,.8)); cause=d.source.current_cause; channel=d.source._channel
        if failure!="no_promotion": assert d.registry.advance_epoch(1,preserve_cause=cause)
        d.engine._speak_gen+=1; d.engine._stop_speaking.set(); d.engine._speaking.clear()
        if failure.startswith("new_playback"):
            d.engine._playback_generation+=1
            if failure.endswith("active"): d.engine._speaking.set()
        if failure=="extra_generation": d.engine._speak_gen+=1
        d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(1) and d.votes==[]
        assert d.source._channel is channel and d.registry.admit(cause)
    finally: d.close()


def test_preserved_owned_cut_never_overrides_hardware_capture_fence():
    d=Driver(); d.engine._speaking.set()
    try:
        d.wave(tone(24000,0)); d.feed(tone(1600,.8)); cause=d.source.current_cause
        assert d.registry.advance_epoch(1,preserve_cause=cause)
        d.engine._speak_gen+=1; d.engine._stop_speaking.set(); d.engine._speaking.clear()
        d.engine._capture_callback_is_current=lambda _:False
        d.feed(tone(1600,.8))
        assert d.votes==[] and not d.registry.observer.is_live(cause)
    finally: d.close()


def test_foreign_request_close_hides_current_cause_before_owner_cleanup():
    d=Driver()
    try:
        d.wave(tone(24000,0)); d.feed(tone(1600,.8)); assert d.source.current_cause is not None
        thread=threading.Thread(target=d.source.request_close); thread.start(); thread.join(1)
        assert d.source.current_cause is None
    finally: d.close()


def test_worker_start_failure_closes_unbound_raw_model_and_source_channel():
    d=Driver(); other=InputCauseRegistry(); created=[]
    engine=SimpleNamespace(**d.engine.__dict__)
    engine._cb=SimpleNamespace(input_observer=other.observer,on_metric=lambda _:None)
    class Worker:
        closed=False
        def start(self): return False
        def close(self,timeout): self.closed=True; return True
    def factory(_):
        raw=RawV4Observer("fake",session_factory=lambda _:Ort()); created.append(raw); return raw
    try:
        with pytest.raises(RuntimeError,match="worker unavailable"):
            SherpaVerifiedStopSource(engine,raw_factory=factory,worker_factory=lambda *args:Worker())
        assert len(created)==1 and created[0].closed and other._channel is None
    finally: d.close()


def test_new_playback_after_proven_quiet_uses_first_potential_anchor_without_cropping_preroll():
    d=Driver(); d.engine._speaking.set()
    try:
        d.wave(tone(24000,0))
        d.engine._playback_generation=1
        d.feed(tone(1600,0))
        d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and len(d.votes)==1
        candidate=d.votes[0].candidate; unit=d.source._raw._units[-1]
        assert candidate.origin.context.playback_generation==0
        assert unit.playback_anchor.potential_origin.context.playback_generation==1
        assert candidate.source_start<24000 and np.count_nonzero(candidate.asr_pcm)==4096
        assert np.array_equal(candidate.asr_pcm,np.concatenate(d.source._decoder.streams[0]))
    finally: d.close()


def test_midband_prefix_anchor_never_moves_to_later_positive_under_new_playback():
    d=Driver(); d.engine._speaking.set()
    try:
        d.wave(tone(24000,0)); d.source._decoder.always_stop=True
        d.wave(tone(2400,.2)); unit=d.source._raw._units[-1]
        original=unit.playback_anchor
        d.engine._playback_generation=1
        d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(1) and d.votes==[]
        assert unit.playback_anchor is original and original.potential_origin.context.playback_generation==0
    finally: d.close()


def test_onset_playback_adds_required_identity_that_original_quiet_cannot_lend():
    d=Driver()
    try:
        d.engine.config.barge_word_cut_require_speaker=True
        d.wave(tone(24000,0))
        d.engine._playback_generation=1; d.engine._speaking.set()
        d.feed(tone(1600,0)); d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(1) and d.votes==[]
    finally: d.close()


def test_onset_captured_alias_cannot_disappear_with_mutable_current_TTS_history():
    d=Driver()
    try:
        d.wave(tone(24000,0)); d.played=("Never mind.",)
        d.wave(tone(4096,.8)); d.played=()
        d.engine._now_playing=""; d.engine._recent_spoken=()
        d.wave(tone(24000,0))
        assert d.source.wait_idle(1) and d.votes==[]
    finally: d.close()


@pytest.mark.parametrize("raw_text",["Stop","never mind"])
def test_captured_onset_near_echo_veto_checks_both_original_and_verifier(raw_text):
    d=Driver()
    try:
        d.wave(tone(24000,0)); d.source._decoder.override=raw_text; d.voter.text="never mind"
        d.played=("Mind your schedule and never rush.",)
        d.wave(tone(4096,.8)); d.played=()
        d.engine._now_playing=""; d.engine._recent_spoken=()
        d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and len(d.voter.calls)==1 and d.votes==[]
        assert d.engine._now_playing=="" and d.engine._recent_spoken==()
    finally: d.close()


def test_publication_wrapper_cannot_turn_original_publisher_rejection_into_authority():
    d=Driver(); calls=[]
    try:
        d.played=("Stop.",)
        d.publish_hook=lambda vote:calls.append(vote) or False
        d.wave(tone(24000,0)); d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and len(calls)==1 and d.votes==[]
    finally: d.close()


def test_unknown_captured_echo_predicate_fails_closed_without_changing_live_history():
    d=Driver()
    try:
        d.wave(tone(24000,0)); d.played=("A public answer is in progress.",)
        del d.engine._reads_like_own_speech
        d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and d.votes==[]
    finally: d.close()


def test_captured_constraint_overflow_refuses_stop_without_revoking_ordinary_cause():
    d=Driver()
    try:
        d.wave(tone(24000,0)); cause=None
        for n in range(66):
            d.played=(f"Public fragment number {n}.",)
            d.feed(tone(1600,.8))
            cause=cause or d.source.current_cause
        unit=d.source._raw._units[-1]
        assert unit.constraints.unavailable and len(unit.constraints.spoken)<=64
        d.played=(); d.wave(tone(24000,0))
        assert d.source.wait_idle(1) and d.votes==[]
        assert d.registry.admit(cause) and not d.source._raw_failed
    finally: d.close()


@pytest.mark.parametrize("field,value",[("speaker_authority_available",None),("speaking",1),
    ("speak_generation",True),("playback_generation",1.0)])
def test_malformed_capture_policy_metadata_is_physical_fault_before_NN(field,value):
    from core.engines._raw_stop_source import RawSourceInputError
    d=Driver()
    try:
        frame=direct_frame(d,tone(1600,0))
        origin=replace(frame.origin,context=replace(frame.origin.context,**{field:value}))
        with pytest.raises(RawSourceInputError): d.source._raw.feed(replace(frame,origin=origin))
        assert d.ort.calls==[]
    finally: d.close()


def test_unused_old_action_receipt_cannot_survive_physical_source_reset():
    from core.engines._raw_stop_source import RawSourceInputError
    d=Driver()
    try:
        d.source._raw.feed(direct_frame(d,tone(1600,0)))
        action=d.source._raw.feed(direct_frame(d,tone(1600,0)))[0]
        owner=d.source._decoder.owner
        d.source.reset_on_owner(); d.source.bind_decoder(owner)
        with pytest.raises(RawSourceInputError): d.source._collector.consume(action)
        assert d.source._decoder.streams==[]
    finally: d.close()


def recorded_late_epoch_case(first_fresh_sample):
    """Public numeric timing regression; fake NN categories, no recordings.

    Actual repeat2 had first fresh reader222400 vs repeat1's220800, and
    first potential window226304..226816. The same word's model probabilities
    and physical quiet must not depend on the previous controller's latency.
    """
    d=Driver(); original=d.ort.run
    def probability_trace(names,feed):
        result=original(names,feed); end=len(d.ort.calls)*512
        p=.4 if end==226816 else .95 if 226816<end<=238592 else .05
        result[0][0,0]=p
        return result
    d.ort.run=probability_trace
    for start in range(0,272000,1600):
        pcm=tone(1600,0)
        left=max(start,224845); right=min(start+1600,239335)
        if left<right: pcm[left-start:right-start]=.8
        if start==first_fresh_sample-1600:
            captured=d.block(pcm)  # original reader copied BEFORE the logical epoch changes
            assert d.registry.advance_epoch(1)
            d.source.observe(*captured); time.sleep(.001)
        else: d.feed(pcm)
    assert d.source.wait_idle(2)
    return d


@pytest.mark.parametrize("first_fresh",[220800,222400])
def test_recorded_two_or_three_fresh_frames_do_not_discard_already_sealed_physical_quiet(first_fresh):
    d=recorded_late_epoch_case(first_fresh)
    try:
        unit=d.source._raw._units[-1]
        assert unit.eligible and len(d.votes)==1
    finally: d.close()


def test_acoustic_full_source_is_stable_across_previous_controller_latency():
    outcomes=[]
    for first_fresh in (220800,222400):
        d=recorded_late_epoch_case(first_fresh)
        try: outcomes.append(d.source._raw._units[-1].closed_geometry)
        finally: d.close()
    assert outcomes[0]==outcomes[1]


def test_known_quiet_source_prefix_cannot_lend_new_intent_to_a_late_final():
    d=recorded_late_epoch_case(220800)
    try:
        unit=d.source._raw._units[-1]
        assert d.source.cause_for_speech(unit.first_at+.01) is None
        assert d.source.cause_for_speech(unit.voice_at+.01) is unit.cause
    finally: d.close()


def test_capture_reference_binds_actual_voice_even_when_ASR_timestamp_has_quiet_lookback():
    d=Driver()
    try:
        d.wave(tone(24000,0)); quiet_reference=d.source.last_capture_reference
        d.registry.advance_epoch(1)
        d.wave(tone(3200,0))  # classify the original reader's genuine quiet carry
        d.feed(tone(1600,.8)); voice_reference=d.source.last_capture_reference
        unit=d.source._raw._units[-1]
        assert unit.origin.context.input_observation is not unit.reader
        assert unit.sequence<unit.cause_sequence and unit.first_at<unit.intent_at
        assert d.source.cause_for_capture(quiet_reference) is None
        assert d.source.cause_for_capture(voice_reference) is unit.cause
        assert d.source.cause_for_speech(unit.first_at) is None
        assert d.source.cause_for_capture(object()) is None
        assert "SourceCause" not in repr(voice_reference)
    finally: d.close()


def test_owned_barge_preservation_uses_intent_reader_not_retained_quiet_audio_reader():
    d=Driver(); d.engine._speaking.set()
    try:
        d.wave(tone(24000,0)); d.registry.advance_epoch(1); d.wave(tone(3200,0))
        d.feed(tone(1600,.8)); unit=d.source._raw._units[-1]; cause=unit.cause
        assert cause is not None and unit.reader is not unit.origin.context.input_observation
        assert d.registry.advance_epoch(2,preserve_cause=cause)
        d.engine._speak_gen+=1; d.engine._stop_speaking.set(); d.engine._speaking.clear()
        d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and len(d.votes)==1
        assert d.votes[0].candidate.cause is cause
    finally: d.close()


def test_old_capture_identity_never_maps_to_newer_burst_and_reset_revokes_references():
    from core.engines._raw_stop_source import CaptureReference
    d=Driver()
    try:
        with pytest.raises(TypeError): CaptureReference(object(),object())
        d.wave(tone(24000,0)); d.feed(tone(1600,.8))
        old_reference=d.source.last_capture_reference; old_cause=d.source.cause_for_capture(old_reference)
        assert old_cause is not None
        d.wave(tone(24000,0)); assert d.source.wait_idle(2)
        d.registry.advance_epoch(1); d.wave(tone(3200,0)); d.feed(tone(1600,.8))
        new_reference=d.source.last_capture_reference; new_cause=d.source.cause_for_capture(new_reference)
        assert new_cause is not None and new_cause is not old_cause
        assert d.source.cause_for_capture(old_reference) is old_cause
        assert not d.registry.admit(old_cause)
        owner=d.source._decoder.owner
        d.source.reset_on_owner(); d.source.bind_decoder(owner)
        assert d.source.cause_for_capture(new_reference) is None
        assert d.source.cause_for_capture(old_reference) is None
    finally: d.close()


def test_fully_new_reader_voice_can_follow_sealed_quiet_without_new_quiet_frames():
    d=Driver()
    try:
        d.wave(tone(25600,0))
        assert d.source.snapshot()["raw"]["ready"] and d.source._raw.raw.snapshot()["carry_samples"]==0
        d.registry.advance_epoch(1)
        d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and len(d.votes)==1
        unit=d.source._raw._units[-1]
        assert unit.eligible and not unit.tainted
        assert unit.reader is not unit.origin.context.input_observation
    finally: d.close()


def test_old_unclassified_potential_carry_cannot_use_clean_reader_transition_exception():
    d=Driver()
    try:
        d.wave(tone(25600,0)); d.feed(tone(64,.8))
        d.registry.advance_epoch(1)
        d.wave(tone(4096,.8)); d.wave(tone(24000,0))
        assert d.source.wait_idle(2) and d.votes==[]
        unit=d.source._raw._units[-1]
        assert unit.tainted and not unit.eligible and unit.cause is None
    finally: d.close()


def test_unclassified_voice_carry_defers_confirm_without_cut_then_actual_capture_retries():
    from core.engine import EngineCallbacks
    from core.engines.sherpa import SherpaOnnxEngine,SherpaConfig
    d=Driver(); signals=[]
    engine=SherpaOnnxEngine(SherpaConfig(asr_stop_observer="silero_raw_v4",barge_confirm_enabled=True))
    engine._verified_stop_source=d.source
    engine._cb=EngineCallbacks(input_observer=d.registry.observer,on_barge_in_result=signals.append)
    recognizer=SimpleNamespace(get_result=lambda _:next(texts),is_ready=lambda _:False,reset=lambda _:None)
    stream=SimpleNamespace(accept_waveform=lambda *_:None)
    try:
        d.wave(tone(25600,0)); d.feed(tone(64,.8))
        engine._capture_callback_context.input_capture_reference=d.source.last_capture_reference
        assert engine._captured_input_cause() is None
        texts=iter(("", "hey wait")); at=time.perf_counter(); generation=engine._speak_gen
        engine._begin_barge_confirm(recognizer,stream,at)
        assert not engine._barge_confirm_active() and engine._duck_gain==1
        assert engine._speak_gen==generation and not engine._stop_speaking.is_set()
        assert not engine._barge_in_fired_this_run and signals==[]
        d.feed(tone(448,.8))  # actual same-context512 window completes, without padding
        engine._capture_callback_context.input_capture_reference=d.source.last_capture_reference
        cause=engine._captured_input_cause(); assert cause is not None
        engine._begin_barge_confirm(recognizer,stream,at+.1)
        assert engine._barge_confirm_active()
        assert engine._barge_confirm_step(recognizer,stream,tone(1600,.8),at+.2)
        assert len(signals)==1 and signals[0].input_cause is cause
        assert engine._confirm_handoff_pending.input_cause is cause
    finally: d.close()
