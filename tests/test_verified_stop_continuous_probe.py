"""Declared probe fixtures and actual owner/source plumbing with fake models.

No native model, audio device or real-time qualification is exercised here.
"""
from dataclasses import replace
import hashlib
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from core.engines import _verified_stop as source_module
from core.engines._endpoint_lease import EndpointTryResult, EndpointTryStatus
from core.engines._sense_voice import SenseVoiceResult
from tools.verified_stop_continuous_probe import (
    BLOCK_SAMPLES, MAX_FIXTURE_SAMPLES, ProbeError, ProbeSession, ProbeSource,
    QUIET_SAMPLES, build_continuous_fixture, build_original_fixture,
    probe_source_binding,
)


@pytest.fixture(autouse=True)
def isolated_fake_resources(monkeypatch):
    monkeypatch.setattr(source_module,"_WORKER_REGISTRY",[])
    monkeypatch.setattr(source_module,"_UNCERTAIN_COLLECTORS",[])


def digest(ordinal):
    return hashlib.sha256(("public-fixture-"+str(ordinal)).encode()).hexdigest()


def components(*,size=1607,value=.8):
    return [(digest(n),np.full(size+n,value+n/1000,dtype="float32")) for n in range(32)]


def wave(values):
    return np.concatenate([np.full(BLOCK_SAMPLES,value,dtype="float32") for value in values])


def config(**changes):
    values=dict(provider="cpu",resolved_asr_threads=2,sample_rate=16000,
        asr_stop_confirmation="complete_source_v1",asr_final_verifier_backend="sense_voice",
        asr_final_verifier_cpu_threads=2,block_sec=.1,asr_decoding_method="modified_beam_search",
        asr_max_active_paths=4,asr_rule3_min_utterance_length=20,endpoint_max_silence_sec=.8,
        barge_confirm_window_sec=.8,asr_final_preroll_sec=.8,barge_word_cut_vad_preroll_sec=.3)
    values.update(changes)
    return SimpleNamespace(**values)


class FakeVad:
    """Immediate fake state changes; scalar config is metadata, not inference."""
    def __init__(self):
        self.config=SimpleNamespace(silero_vad=SimpleNamespace(threshold=.5,
            min_silence_duration=.5,min_speech_duration=.25,window_size=512,
            max_speech_duration=20.))
        self.voiced=False;self.seen=[];self.queue=0;self.pops=0;self.resets=0
    def accept_waveform(self,pcm):
        self.seen.append(pcm.copy())
        voiced=bool(np.max(pcm)>.5)
        if self.voiced and not voiced:self.queue+=1
        self.voiced=voiced
    def is_speech_detected(self):return self.voiced
    def empty(self):return self.queue==0
    def pop(self):
        assert self.queue>0
        self.queue-=1;self.pops+=1
    @property
    def front(self):raise AssertionError("cropped VAD PCM must not be inspected")
    def reset(self):self.voiced=False;self.queue=0;self.resets+=1


class FakeNative:
    def __init__(self,text="Stop"):
        self.text=text;self.seen=[];self.calls=[];self.threads=[]
        self.config=SimpleNamespace(model_config=SimpleNamespace(
            provider_config=SimpleNamespace(provider="cpu"),num_threads=2),
            decoding_method="modified_beam_search",max_active_paths=4)
    def create_stream(self):
        self.calls.append("stream");self.threads.append(threading.current_thread())
        return SimpleNamespace(accept_waveform=lambda rate,pcm:self.seen.append(pcm.copy()))
    def is_ready(self,stream):return False
    def decode_stream(self,stream):raise AssertionError("fake has no pending native work")
    def get_result(self,stream):return self.text


class FakeVoter:
    def __init__(self,text="Stop"):
        self.text=text;self.warms=0;self.seen=[];self.closed=False
    def warm(self):self.warms+=1
    def try_transcribe_warmed(self,pcm,rate,*,is_current):
        assert is_current()
        self.seen.append(pcm.copy())
        return EndpointTryResult(EndpointTryStatus.DECODED,SenseVoiceResult(self.text,pcm.size/rate))
    def close(self):self.closed=True;return True


class VirtualClock:
    """Virtual source pacing, with a short yield for the real fake-worker thread."""
    def __init__(self):self._value=0.;self._lock=threading.Lock();self.waits=[]
    def __call__(self):
        with self._lock:return self._value
    def wait(self,seconds):
        assert 0<seconds<=.100001
        with self._lock:self._value+=seconds;self.waits.append(seconds)
        time.sleep(.001)
        return False


def session(*,text="Stop",voter_text="Stop",virtual=False,neg_available=False):
    native=FakeNative(text);voter=FakeVoter(voter_text);vad=FakeVad();loads=[]
    if neg_available:vad.config.silero_vad.neg_threshold=-1.
    clock=VirtualClock() if virtual else None
    extra={} if clock is None else {"clock":clock,"pace_wait":clock.wait}
    probe=ProbeSession(config(),recognizer_factory=lambda _:loads.append("asr") or native,
        verifier_factory=lambda _:loads.append("voter") or voter,vad_factory=lambda _:vad,**extra)
    return probe,native,voter,vad,loads,clock


def test_generated_fixture_has_exact_declared_quiet_and_unmodified_component_order():
    supplied=components();fixture=build_continuous_fixture(supplied)
    manifest=fixture.validate()
    expected=sum(pcm.size for _,pcm in supplied)+33*QUIET_SAMPLES
    assert fixture.source is ProbeSource.GENERATED_CONTINUOUS
    assert fixture.pcm.size==expected==manifest["source_samples"]
    assert manifest["generated_quiet_samples"]==33*24000
    assert manifest["physical_or_original_recording_evidence"] is False
    assert manifest["resets_between_components"] is False
    assert manifest["EOF_completion"] is False and manifest["padding"] is False
    previous=0
    for (wavsha,pcm),span in zip(supplied,fixture.component_spans):
        assert span["wav_sha256"]==wavsha
        assert span["start_sample"]-previous==QUIET_SAMPLES
        assert np.all(fixture.pcm[previous:span["start_sample"]]==0)
        assert np.array_equal(fixture.pcm[span["start_sample"]:span["end_sample"]],pcm)
        previous=span["end_sample"]
    assert fixture.pcm.size-previous==QUIET_SAMPLES
    assert np.all(fixture.pcm[previous:]==0)
    assert not fixture.pcm.flags.writeable
    assert any(span["start_sample"]%BLOCK_SAMPLES for span in fixture.component_spans)


def test_fixture_owns_copies_and_returns_detached_manifest_and_spans():
    supplied=components(size=17);fixture=build_continuous_fixture(supplied)
    original_sha=fixture.manifest_sha256
    supplied[0][1][:]=99
    manifest=fixture.manifest;manifest["recipe"]["startup_quiet_samples"]=0
    spans=fixture.component_spans;spans[0]["start_sample"]=0
    assert fixture.manifest_sha256==original_sha
    assert fixture.component_spans[0]["start_sample"]==QUIET_SAMPLES
    assert np.max(fixture.pcm)<1
    assert fixture.validate()["recipe"]["startup_quiet_samples"]==QUIET_SAMPLES


def test_original_fixture_never_adds_startup_or_tail_quiet_and_keeps_partial_last_block():
    original=np.arange(6487,dtype="float32")/10000
    fixture=build_original_fixture(original,digest(0));original[:]=0
    assert fixture.source is ProbeSource.ORIGINAL
    assert fixture.pcm.size==6487 and np.count_nonzero(fixture.pcm)==6486
    assert fixture.manifest["generated_quiet_samples"]==0
    assert fixture.component_spans[0]["start_sample"]==0
    assert fixture.component_spans[0]["end_sample"]==6487
    assert fixture.manifest["EOF_completion"] is False and fixture.manifest["padding"] is False


@pytest.mark.parametrize("value",[
    np.zeros(0,dtype="float32"),np.zeros(2,dtype="float64"),
    np.zeros((2,2),dtype="float32"),np.array([np.nan],dtype="float32"),
    np.array([np.inf],dtype="float32"),np.zeros(480001,dtype="float32"),
])
def test_invalid_or_unbounded_original_data_is_rejected_without_model_construction(value):
    with pytest.raises(ProbeError,match="invalid_PCM"):build_original_fixture(value,digest(0))


@pytest.mark.parametrize("value",["", "../private", "a"*63, "A"*64, None])
def test_source_digest_is_closed_bounded_metadata(value):
    with pytest.raises(ProbeError,match="source_digest"):
        build_original_fixture(np.ones(5,dtype="float32"),value)


@pytest.mark.parametrize("count",[0,1,31,33])
def test_continuous_recipe_requires_exactly_the_fixed32_components(count):
    with pytest.raises(ProbeError,match="exact32"):
        build_continuous_fixture([(digest(0),np.ones(1,dtype="float32"))]*count)


def test_total_generated_fixture_bound_includes_all_declared_quiet():
    one=np.zeros(100000,dtype="float32")
    assert 32*one.size+33*QUIET_SAMPLES>MAX_FIXTURE_SAMPLES
    with pytest.raises(ProbeError,match="duration_bound"):
        build_continuous_fixture([(digest(n),one) for n in range(32)])


@pytest.mark.parametrize("mutation",["writable","dtype","samples"])
def test_fixture_pcm_interpretation_and_bytes_remain_bound(mutation):
    fixture=build_original_fixture(np.ones(20,dtype="float32"),digest(0))
    if mutation=="writable":fixture.pcm.setflags(write=True)
    elif mutation=="dtype":fixture.pcm.dtype=np.int32
    else:
        fixture.pcm.setflags(write=True);fixture.pcm[0]=2;fixture.pcm.setflags(write=False)
    with pytest.raises(ProbeError,match="binding_changed"):fixture.validate()


@pytest.mark.parametrize("mutation",["quiet","recipe","span","digest"])
def test_fixture_manifest_interpretation_cannot_be_replaced_after_binding(mutation):
    fixture=build_continuous_fixture(components(size=17));manifest=fixture.manifest
    if mutation=="quiet":manifest["generated_quiet_samples"]-=1
    elif mutation=="recipe":manifest["recipe"]["source_paced"]=False
    elif mutation=="span":manifest["components"][0]["start_sample"]+=1
    else:manifest["components"][0]["wav_sha256"]=digest(999)
    with pytest.raises(ProbeError):
        tampered=replace(fixture,_manifest_bytes=json.dumps(manifest,sort_keys=True,separators=(",",":")).encode())
        tampered.validate()


def test_source_binding_detects_changed_tool_and_rejects_symlink(tmp_path):
    (tmp_path/"tools").mkdir();(tmp_path/"tests").mkdir()
    tool=tmp_path/"tools/verified_stop_continuous_probe.py"
    test=tmp_path/"tests/test_verified_stop_continuous_probe.py"
    tool.write_text("PUBLIC_TOOL=1\n");test.write_text("PUBLIC_TEST=1\n")
    before=probe_source_binding(tmp_path)
    tool.write_text("PUBLIC_TOOL=2\n")
    assert probe_source_binding(tmp_path)["sha256"]!=before["sha256"]
    tool.unlink();tool.symlink_to(test)
    with pytest.raises(ProbeError):probe_source_binding(tmp_path)


def test_exact_original_eof_preserves_open_burst_and_records_canonical_boolean_without_text():
    probe,native,voter,vad,loads,clock=session()
    original=np.concatenate([wave([.01,.01,.01,.8]),np.full(87,.8,dtype="float32")])
    try:
        result=probe.trace_original(original,digest(0))
        assert result["source"]==ProbeSource.ORIGINAL.value and not result["paced_to_source"]
        assert result["generated_quiet_samples"]==0 and result["source_samples"]==6487
        assert result["EOF"]["source_prefix_samples"]==6487
        assert result["EOF"]["collector_active"] and result["EOF"]["canonical_STOP"] is True
        assert result["EOF"]["streams_started"]==1
        assert result["proposal_agreements"]==[] and voter.seen==[]
        assert np.array_equal(np.concatenate(vad.seen),original)
        assert vad.seen[-1].size==87 and np.concatenate(native.seen).size==6487
        assert result["EOF_completion_called"] is False and result["physical_or_live_evidence"] is False
        assert "Stop" not in json.dumps(result)
    finally:assert probe.close()


@pytest.mark.parametrize("text,raw_nonempty",[("",False),("PRIVATE decoded words",True)])
def test_active_nonstop_false_is_distinct_from_no_stream_null_and_never_leaks_text(text,raw_nonempty):
    probe,native,voter,vad,loads,clock=session(text=text)
    try:
        result=probe.trace_original(wave([.01,.01,.01,.8]),digest(0))
        assert result["EOF"]["collector_active"]
        assert result["EOF"]["canonical_STOP"] is False
        assert result["EOF"]["raw_nonempty"] is raw_nonempty
        assert result["proposal_agreements"]==[] and voter.seen==[]
        assert "PRIVATE" not in json.dumps(result)+repr(probe)
    finally:assert probe.close()


def test_no_stream_at_eof_is_null_not_a_recognition_negative():
    probe,native,voter,vad,loads,clock=session()
    try:
        result=probe.trace_original(wave([.01,.01,.01]),digest(0))
        assert result["EOF"]["streams_started"]==0
        assert result["EOF"]["canonical_STOP"] is None
        assert result["EOF"]["raw_nonempty"] is None
        assert native.seen==[] and voter.seen==[]
    finally:assert probe.close()


def test_vad_queue_pops_are_delegated_once_without_cropped_pcm_or_boundary_authority():
    probe,native,voter,vad,loads,clock=session(text="PRIVATE non-stop request")
    try:
        result=probe.trace_original(wave([.01,.01,.01,.8,.01,.01,.01]),digest(0))
        assert result["queued_VAD_segments"]==vad.pops==1
        assert sum(row["queued_completions"] for row in result["trace"])==1
        assert sum(row["vad_release"] for row in result["trace"])==1
        assert result["queued_VAD_segment_is_authority"] is False
        assert result["native_EOU_authority"] is False
        assert result["proposal_agreements"]==[] and voter.seen==[]
        assert result["collector_counts"].get("no_candidate")==1
        assert "PRIVATE" not in json.dumps(result)
    finally:assert probe.close()


def test_canonical_primary_can_only_be_vetoed_by_nonstop_independent_vote():
    probe,native,voter,vad,loads,clock=session(voter_text="PRIVATE non-stop reply")
    try:
        result=probe.trace_original(wave([.01,.01,.01,.8,.01,.01,.01]),digest(0))
        assert result["canonical_STOP_observations"]>0 and len(voter.seen)==1
        assert result["proposal_agreements"]==[] and result["worker_counts"].get("not_stop")==1
        assert "PRIVATE" not in json.dumps(result)
    finally:assert probe.close()


def test_continuous_probe_reblocks_all_components_without_reset_or_eof_completion():
    probe,native,voter,vad,loads,clock=session(virtual=True)
    fixture=build_continuous_fixture(components())
    try:
        result=probe.probe_continuous(fixture)
        assert result["source"]==ProbeSource.GENERATED_CONTINUOUS.value
        assert result["paced_to_source"] and clock.waits
        assert result["generated_quiet_samples"]==33*QUIET_SAMPLES
        assert result["fixture_manifest_sha256"]==fixture.manifest_sha256
        assert result["resets_between_components"] is False and vad.resets==1
        assert loads==["voter","asr"] and voter.warms==1
        assert np.array_equal(np.concatenate(vad.seen),fixture.pcm)
        assert all(block.size==BLOCK_SAMPLES for block in vad.seen[:-1])
        assert vad.seen[-1].size==fixture.pcm.size%BLOCK_SAMPLES or vad.seen[-1].size==BLOCK_SAMPLES
        assert result["EOF"]["source_prefix_samples"]==fixture.pcm.size
        assert result["EOF_completion_called"] is False
        assert result["physical_or_live_evidence"] is False and result["original_recording_evidence"] is False
        assert not any(row["context_changed"] for row in result["trace"])
        assert result["queued_VAD_segments"]==32
        assert result["collector_counts"].get("boundaries")==32
        assert all(thread is probe._owner.thread for thread in native.threads)
        assert result["VAD_recipe"]==dict(threshold=.5,min_silence_duration=.5,
            min_speech_duration=.25,window_size=512,max_speech_duration=20.,neg_threshold_available=False)
    finally:assert probe.close()


def test_continuous_api_rejects_original_fixture_and_unbound_array_before_feed():
    probe,native,voter,vad,loads,clock=session()
    try:
        fixture=build_original_fixture(np.zeros(3,dtype="float32"),digest(0))
        with pytest.raises(ProbeError,match="generated_fixture_required"):probe.probe_continuous(fixture)
        with pytest.raises(ProbeError,match="bound_fixture_required"):probe.diagnose_clip(fixture.pcm)
        assert vad.seen==[] and native.seen==[]
    finally:assert probe.close()


def test_unavailable_voter_is_failed_probe_not_an_accuracy_miss():
    probe,native,voter,vad,loads,clock=session()
    voter.try_transcribe_warmed=lambda *args,**kwargs:EndpointTryResult(EndpointTryStatus.COLD)
    try:
        with pytest.raises(ProbeError,match="probe_failed"):
            probe.trace_original(wave([.01,.01,.01,.8,.01,.01,.01]),digest(0))
    finally:assert probe.close()


@pytest.mark.parametrize("field",["source","pcm"])
def test_fixture_original_receipt_rejects_replaced_ownership_identity(field):
    fixture=build_continuous_fixture(components(size=17))
    replacement=ProbeSource.ORIGINAL
    if field=="pcm":
        replacement=fixture.pcm.copy();replacement.setflags(write=False)
    with pytest.raises(ProbeError,match="binding_changed"):
        replace(fixture,**{field:replacement})


def test_vad_recipe_records_optional_negative_threshold_only_when_native_abi_exposes_it():
    probe,native,voter,vad,loads,clock=session(neg_available=True)
    try:
        result=probe.trace_original(wave([.01,.01,.01]),digest(0))
        assert result["VAD_recipe"]["neg_threshold_available"] is True
        assert result["VAD_recipe"]["neg_threshold"]==-1.
    finally:assert probe.close()


def test_installed_public_empty_vad_config_abi_without_loading_a_model():
    import sherpa_onnx
    empty=sherpa_onnx.VadModelConfig()  # scalar metadata only; no VAD/model constructor
    native=FakeNative();voter=FakeVoter();vad=FakeVad();vad.config=empty
    probe=ProbeSession(config(),recognizer_factory=lambda _:native,
        verifier_factory=lambda _:voter,vad_factory=lambda _:vad)
    try:
        result=probe.trace_original(wave([.01,.01,.01]),digest(0))
        actual=result["VAD_recipe"]
        for name in ("threshold","min_silence_duration","min_speech_duration","window_size","max_speech_duration"):
            assert actual[name]==getattr(empty.silero_vad,name)
        assert actual["neg_threshold_available"] is hasattr(empty.silero_vad,"neg_threshold")
        assert native.seen==[] and voter.seen==[]
    finally:assert probe.close()
