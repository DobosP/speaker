"""Pinned raw-v4/state contracts with Python fake inference only."""
from types import SimpleNamespace
import json
import threading

import numpy as np
import pytest

from tools import raw_silero_v4_observer as m


class Ort:
    def __init__(self,probabilities=None):
        self.probabilities=iter(probabilities or [.8]*10000);self.calls=[];self.callback=None
        self.providers=["CPUExecutionProvider"];self.options=SimpleNamespace(intra_op_num_threads=1,inter_op_num_threads=1,execution_mode=0)
    def get_providers(self):return self.providers
    def get_session_options(self):return self.options
    def get_inputs(self):return [SimpleNamespace(name=n,type=t,shape=s) for n,t,s in [
        ("input","tensor(float)",["batch","sequence"]),("sr","tensor(int64)",[]),
        ("h","tensor(float)",[2,"batch",64]),("c","tensor(float)",[2,"batch",64])]]
    def get_outputs(self):return [SimpleNamespace(name=n,type=t,shape=s) for n,t,s in [
        ("output","tensor(float)",["batch",1]),("hn","tensor(float)",[2,"batch",64]),("cn","tensor(float)",[2,"batch",64])]]
    def run(self,names,feed):
        self.calls.append({k:v.copy() for k,v in feed.items()})
        if self.callback:self.callback()
        return [np.array([[next(self.probabilities)]],dtype="float32"),feed["h"]+1,feed["c"]+2]


def observer(monkeypatch,probabilities=None):
    monkeypatch.setattr(m,"_read_pinned_model",lambda _:b"fake pinned bytes")
    ort=Ort(probabilities);raw=m.RawV4Observer("fake",session_factory=lambda value:ort)
    return raw,ort


def window(index,p,context=None,*,mixed=False,unknown=False):
    return m.WindowProbability(index*512,(index+1)*512,float(np.float32(p)),context,mixed,unknown)


def test_exact_windows_state_srrank_and_caller_immutable(monkeypatch):
    raw,ort=observer(monkeypatch);context=object();source=np.arange(1600,dtype="float32")/2000
    try:
        rows=raw.feed(source,context=context)
        assert [(r.start_sample,r.end_sample) for r in rows]==[(0,512),(512,1024),(1024,1536)]
        assert raw.snapshot()["carry_samples"]==64 and len(ort.calls)==3
        assert np.array_equal(np.concatenate([x["input"].ravel() for x in ort.calls]),source[:1536])
        assert ort.calls[0]["sr"].dtype==np.int64 and ort.calls[0]["sr"].shape==(1,)
        assert ort.calls[0]["sr"].tolist()==[16000]
        assert np.all(ort.calls[0]["h"]==0) and np.all(ort.calls[1]["h"]==1)
        assert np.all(ort.calls[2]["c"]==4)
        assert all(r.first_context is context and not r.context_mixed and not r.context_unknown for r in rows)
        source[:]=0
        assert ort.calls[0]["input"][0,1]!=0
    finally:assert raw.close()


def test_partial_real_tail_is_never_padded_and_reset_is_explicit(monkeypatch):
    raw,ort=observer(monkeypatch)
    try:
        assert raw.feed(np.zeros(511,dtype="float32"))==() and ort.calls==[]
        assert raw.snapshot()["carry_samples"]==511
        raw.reset()
        assert raw.snapshot()["carry_samples"]==0
        rows=raw.feed(np.zeros(512,dtype="float32"),context=object())
        assert rows[0].start_sample==0 and np.all(ort.calls[0]["h"]==0)
    finally:assert raw.close()


def test_carry_keeps_earliest_reader_and_marks_context_crossing(monkeypatch):
    raw,ort=observer(monkeypatch);a,b=object(),object()
    try:
        assert raw.feed(np.zeros(200,dtype="float32"),context=a)==()
        first=raw.feed(np.zeros(312,dtype="float32"),context=b)[0]
        assert first.first_context is a and first.context_mixed and not first.context_unknown
        second=raw.feed(np.zeros(512,dtype="float32"),context=b)[0]
        assert second.first_context is b and not second.context_mixed
    finally:assert raw.close()


@pytest.mark.parametrize("value",[np.zeros(0,dtype="float32"),np.zeros(4801,dtype="float32"),
    np.zeros(4,dtype="float64"),np.zeros((2,2),dtype="float32"),
    np.array([np.nan],dtype="float32"),np.array([1.01],dtype="float32")])
def test_invalid_pcm_never_enters_inference(monkeypatch,value):
    raw,ort=observer(monkeypatch)
    try:
        with pytest.raises(m.RawVadError,match="PCM"):raw.feed(value)
        assert ort.calls==[]
    finally:assert raw.close()


@pytest.mark.parametrize("change",["provider","threads","IO"])
def test_session_recipe_mismatch_rejected_before_run(monkeypatch,change):
    monkeypatch.setattr(m,"_read_pinned_model",lambda _:b"fake");ort=Ort()
    if change=="provider":ort.providers=["CUDAExecutionProvider","CPUExecutionProvider"]
    if change=="threads":ort.options.intra_op_num_threads=2
    if change=="IO":ort.get_inputs=lambda:[]
    with pytest.raises(m.RawVadError):m.RawV4Observer("fake",session_factory=lambda _:ort)
    assert ort.calls==[]


@pytest.mark.parametrize("malformed",["probability","state_shape","state_nan","state_dtype"])
def test_malformed_inference_closes_without_private_exception(monkeypatch,malformed):
    raw,ort=observer(monkeypatch)
    def bad(names,feed):
        p=np.array([[.8]],dtype="float32");h=np.zeros((2,1,64),dtype="float32");c=h.copy()
        if malformed=="probability":p[0,0]=2
        if malformed=="state_shape":h=h.ravel()
        if malformed=="state_nan":h[0,0,0]=np.nan
        if malformed=="state_dtype":h=h.astype("float64")
        return [p,h,c]
    ort.run=bad
    with pytest.raises(m.RawVadError,match="run_failed"):raw.feed(np.zeros(512,dtype="float32"))
    assert raw.closed


def test_reentrant_close_defers_destruction_and_discards_entered_result(monkeypatch):
    raw,ort=observer(monkeypatch);seen=[]
    def close_inside():
        seen.append(raw.close());assert raw._session is ort and raw.snapshot()["active"]
    ort.callback=close_inside
    with pytest.raises(m.RawVadError,match="run_failed"):raw.feed(np.zeros(512,dtype="float32"))
    assert seen==[False] and raw.closed


def test_foreign_close_does_not_free_entered_session(monkeypatch):
    raw,ort=observer(monkeypatch);entered=threading.Event();release=threading.Event();results=[]
    ort.callback=lambda:entered.set() or release.wait(2)
    def run():
        try:raw.feed(np.zeros(512,dtype="float32"))
        except m.RawVadError:results.append("closed")
    thread=threading.Thread(target=run);thread.start()
    try:
        assert entered.wait(1)
        assert not raw.close() and raw._session is ort
    finally:release.set();thread.join(1)
    assert results==["closed"] and raw.closed


def test_reentry_and_foreign_reset_cannot_mutate_stream(monkeypatch):
    raw,ort=observer(monkeypatch);errors=[]
    def reenter():
        with pytest.raises(m.RawVadError,match="fenced"):raw.reset()
    ort.callback=reenter
    raw.feed(np.zeros(512,dtype="float32"))
    def foreign():
        try:raw.reset()
        except m.RawVadError:errors.append(True)
    thread=threading.Thread(target=foreign);thread.start();thread.join(1)
    assert errors==[True] and raw.close()


def test_wrong_model_binding_fails_before_session_constructor(tmp_path):
    path=tmp_path/'wrong.onnx';path.write_bytes(b'wrong')
    with pytest.raises(m.RawVadError,match="model_size"):
        m.RawV4Observer(path,session_factory=lambda _:pytest.fail("native constructor"))


def test_native_min_speech_requires_later_positive_and_exact_threshold_equality():
    state=m.NativeAdmissionEmulator()
    assert not state.accept_probabilities([.9]*8)["admitted"]
    assert state.accept_probabilities([.9])["admitted"]
    state.reset()
    assert not state.accept_probabilities([.5]*16)["admitted"]
    assert state.current==16*512 and state.temp_start==0


def test_native_negative_hangover_is_sample_clock_and_outer_caller_or():
    state=m.NativeAdmissionEmulator();state.accept_probabilities([.9]*9)
    low=state.accept_probabilities([.1]*16)
    assert low["admitted"] and low["queue_count_delta"]==0
    released=state.accept_probabilities([.1])
    assert not released["admitted"] and released["queue_count_delta"]==1
    assert released["buffer_samples"]==m.MIN_SILENCE


def test_midband_keeps_pending_timestamp_but_positive_resets_it():
    state=m.NativeAdmissionEmulator();state.accept_probabilities([.9]*9)
    state.accept_probabilities([.1]);pending=state.temp_end
    assert pending
    assert state.accept_probabilities([.4]*16)["admitted"] and state.temp_end==pending
    assert state.accept_probabilities([.1])["queue_count_delta"]==1
    state.reset();state.accept_probabilities([.9]*9);state.accept_probabilities([.1]);state.accept_probabilities([.9])
    assert state.temp_end==0


def test_native_exact_negative_threshold_equality_is_low_not_midband():
    state=m.NativeAdmissionEmulator();state.accept_probabilities([.9]*9)
    state.accept_probabilities([m.NEGATIVE])
    assert state.temp_end==state.current
    pending=state.temp_end
    state.accept_probabilities([np.nextafter(np.float32(m.NEGATIVE),np.float32(1))])
    assert state.temp_end==pending and state.triggered


def test_outer_or_preserves_speech_when_last_window_releases_inside_caller_block():
    state=m.NativeAdmissionEmulator();state.accept_probabilities([.9]*9)
    state.accept_probabilities([.1]*15)
    result=state.accept_probabilities([.1,.1])
    assert result["window_speech"]==(True,False)
    assert result["admitted"] and result["queue_count_delta"]==0
    assert state.accept_probabilities([.1])["queue_count_delta"]==1


def test_max_duration_uses_buffer_size_before_block_and_recovers_after_queue_end():
    state=m.NativeAdmissionEmulator()
    while state.tail-state.head<=m.MAX_SPEECH:
        result=state.accept_probabilities([.95]*10)
        assert not result["forced_mode"]
    forced=state.accept_probabilities([.95])
    assert forced["forced_mode"] and forced["threshold"]==m.FORCED_THRESHOLD
    assert forced["min_silence_samples"]==1600
    state.accept_probabilities([.7]*5)
    closed=state.accept_probabilities([.7])
    assert closed["forced_mode"] and closed["queue_count_delta"]==1
    assert not state.accept_probabilities([.1])["forced_mode"]


def test_empty_probability_call_preserves_outer_state_and_no_queue():
    state=m.NativeAdmissionEmulator();state.accept_probabilities([.9]*9)
    before=(state.current,state.head,state.tail,state.start)
    result=state.accept_probabilities([])
    assert result["admitted"] and not result["queue_count_delta"]
    assert before==(state.current,state.head,state.tail,state.start)


@pytest.mark.parametrize("values",[[True],[np.nan],[-.1],[1.1],[.5]*17,"private"])
def test_probability_batches_fail_closed(values):
    with pytest.raises(m.RawVadError):m.NativeAdmissionEmulator().accept_probabilities(values)


def test_raw_short_presence_is_not_native_admission_or_authority():
    context=object();raw=m.RawPresenceTracker();native=m.NativeAdmissionEmulator()
    for n in range(3):
        row=raw.observe(window(n,.9,context));assert row["state"]=="active" and not row["authorization"]
    assert not native.accept_probabilities([.9]*3)["admitted"]
    assert not row["initial_quiet_history_ready"]


def test_initial_quiet_requires_real_low_history_not_midband_unknown_or_native_false():
    raw=m.RawPresenceTracker();context=object()
    for n in range(15):row=raw.observe(window(n,.1,context))
    assert not row["initial_quiet_history_ready"]
    assert raw.observe(window(15,.1,context))["initial_quiet_history_ready"]
    mid=raw.observe(window(16,.4,context))
    assert mid["midband"] and not mid["initial_quiet_history_ready"]
    unknown=raw.observe(window(17,.1,None,unknown=True))
    assert unknown["source_uncertain"] and not unknown["initial_quiet_history_ready"]


def test_forced_or_mixed_release_metadata_never_looks_like_valid_quiet():
    for kwargs,expected in [({"forced":True},"forced_invalid"),({},"source_uncertain")]:
        tracker=m.RawPresenceTracker();context=object()
        tracker.observe(window(0,.9,context),**kwargs)
        row=None
        for n in range(1,18):row=tracker.observe(window(n,.1,context,mixed=expected=="source_uncertain"),**kwargs)
        assert row["natural_release_observed"] and row["state"]==expected
        assert not row["initial_quiet_history_ready"] and not row["authorization"]


def test_reader_context_never_appears_in_private_representations(monkeypatch):
    raw,ort=observer(monkeypatch)
    class Private:
        def __repr__(self):return "PRIVATE CONTEXT"
    try:
        records=raw.feed(np.zeros(512,dtype="float32"),context=Private())
        assert "PRIVATE" not in repr(records)+repr(raw)+json.dumps(raw.snapshot())
    finally:assert raw.close()


class ScriptedNative:
    """Known nine-window admission/seventeen-window release, not emulator reuse."""
    def __init__(self):
        self.config=SimpleNamespace(sample_rate=16000,num_threads=1,provider="cpu",silero_vad=SimpleNamespace(
            threshold=.5,min_silence_duration=.5,min_speech_duration=.25,window_size=512,max_speech_duration=20))
        self.reset();self.total_calls=0
    def reset(self):self.calls=0;self.queue=0
    def accept_waveform(self,pcm):
        self.calls+=1;self.total_calls+=1
        if self.calls==26:self.queue+=1
    def is_speech_detected(self):return 9<=self.calls<26
    def empty(self):return not self.queue
    def pop(self):self.queue-=1


def test_public_replay_compares_known_native_admission_and_release_without_EOF(monkeypatch):
    monkeypatch.setattr(m,"_read_pinned_model",lambda _:b"fake")
    ort=Ort();native=ScriptedNative();loads=[]
    def signal_run(names,feed):
        p=.9 if np.max(feed["input"])>.5 else .1
        return [np.array([[p]],dtype="float32"),feed["h"].copy(),feed["c"].copy()]
    ort.run=signal_run
    def raw_factory(path):loads.append("raw");return m.RawV4Observer(path,session_factory=lambda _:ort)
    session=m.RawSileroParitySession("fake",raw_factory=raw_factory,native_factory=lambda _:native)
    pcm=np.concatenate((np.full(9*512,.9,dtype="float32"),np.full(17*512,.1,dtype="float32")))
    try:
        for _ in range(2):
            result=session.replay(pcm,block_samples=512,trace=True)
            assert result["parity_passed"] and result["counts"]["native_queue_segments"]==1
            assert result["counts"]["raw_positive_windows"]==9
            assert result["counts"]["raw_natural_releases"]==1
            assert result["unclassified_tail_samples"]==0 and result["current_quiet_proven"]
            assert not result["authorization"] and not result["EOF_padded_or_flushed"]
            assert len(result["trace"])==26
            blocks=result["block_trace"]
            assert len(blocks)==26 and blocks[-1]["source_prefix_samples"]==26*512
            assert all(row["native_admitted"]==row["emulated_admitted"] for row in blocks)
            assert all(row["native_queue_delta"]==row["emulated_queue_delta"] for row in blocks)
            assert [row["source_prefix_samples"] for row in blocks if row["native_queue_delta"]]==[26*512]
        assert loads==["raw"] and native.total_calls==52
    finally:assert session.close()
    assert session.close() and session.lifecycle_receipt()=={"raw_closed":True,"native_closed":True}


def test_native_backend_failure_is_detail_free_and_closes_both_sessions(monkeypatch):
    monkeypatch.setattr(m,"_read_pinned_model",lambda _:b"fake");ort=Ort();native=ScriptedNative()
    session=m.RawSileroParitySession("fake",raw_factory=lambda p:m.RawV4Observer(p,session_factory=lambda _:ort),native_factory=lambda _:native)
    def fail(pcm):raise RuntimeError("PRIVATE BACKEND DETAIL")
    native.accept_waveform=fail
    with pytest.raises(m.RawVadError,match="replay_failed") as caught:
        session.replay(np.zeros(512,dtype="float32"))
    assert "PRIVATE" not in str(caught.value)
    assert session.lifecycle_receipt()=={"raw_closed":True,"native_closed":True}


def test_factory_failure_never_leaks_private_details_or_retains_native(monkeypatch):
    monkeypatch.setattr(m,"_read_pinned_model",lambda _:b"fake")
    def fail(raw):raise RuntimeError("PRIVATE FACTORY DETAIL")
    with pytest.raises(m.RawVadError,match="setup_failed") as caught:
        m.RawV4Observer("fake",session_factory=fail)
    assert "PRIVATE" not in str(caught.value)


def test_public_replay_tail_unknown_even_after_prior_low_history(monkeypatch):
    monkeypatch.setattr(m,"_read_pinned_model",lambda _:b"fake");ort=Ort([.1]*1000)
    native=ScriptedNative();native.is_speech_detected=lambda:False
    session=m.RawSileroParitySession("fake",raw_factory=lambda p:m.RawV4Observer(p,session_factory=lambda _:ort),native_factory=lambda _:native)
    try:
        result=session.replay(np.zeros(16*512+1,dtype="float32"),block_samples=512)
        assert result["last_raw_state"]["initial_quiet_history_ready"]
        assert result["unclassified_tail_samples"]==1 and not result["current_quiet_proven"]
        assert result["source_samples"]==16*512+1 and not result["EOF_padded_or_flushed"]
    finally:assert session.close()


def test_pending_active_end_is_not_initial_quiet_even_after_low_history_duration():
    tracker=m.RawPresenceTracker();context=object()
    tracker.observe(window(0,.9,context))
    for n in range(1,17):row=tracker.observe(window(n,.1,context))
    assert row["initial_low_samples"]>=8000 and row["state"]=="pending_end"
    assert not row["initial_quiet_history_ready"]
    ended=tracker.observe(window(17,.1,context))
    assert ended["natural_release_observed"] and ended["initial_quiet_history_ready"]


def test_installed_empty_ort_options_abi_no_model_or_inference():
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=options.inter_op_num_threads=1
    options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    assert options.intra_op_num_threads==options.inter_op_num_threads==1
    assert int(options.execution_mode)==0
