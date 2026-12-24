"""Actual adapter/managed-owner diagnostic with Python fake native resources."""
from types import SimpleNamespace
import json
import threading

import numpy as np
import pytest

from core.engines import _verified_stop as source_module
from core.engines._endpoint_lease import EndpointTryResult, EndpointTryStatus
from core.engines._sense_voice import SenseVoiceResult
from tools.verified_stop_source_diagnostic import DiagnosticSession, DiagnosticError, _owned_pcm, native_recipe


@pytest.fixture(autouse=True)
def isolation(monkeypatch):
    monkeypatch.setattr(source_module,"_WORKER_REGISTRY",[])
    monkeypatch.setattr(source_module,"_UNCERTAIN_COLLECTORS",[])


def cfg(**changes):
    values=dict(provider="cpu",resolved_asr_threads=2,sample_rate=16000,
        asr_stop_confirmation="complete_source_v1",asr_final_verifier_backend="sense_voice",
        asr_final_verifier_cpu_threads=2,block_sec=.1,asr_decoding_method="modified_beam_search",
        asr_max_active_paths=4,asr_rule3_min_utterance_length=20,endpoint_max_silence_sec=.8,
        barge_confirm_window_sec=.8,asr_final_preroll_sec=.8,barge_word_cut_vad_preroll_sec=.3)
    values.update(changes)
    return SimpleNamespace(**values)


class FakeVad:
    def __init__(self):self.voiced=False;self.seen=[]
    def accept_waveform(self,pcm):self.seen.append(pcm.copy());self.voiced=bool(np.max(pcm)>.5)
    def is_speech_detected(self):return self.voiced
    def empty(self):return True
    def pop(self):raise AssertionError()
    def reset(self):self.voiced=False


class FakeNative:
    def __init__(self,text="Stop"):
        self.text=text;self.seen=[];self.calls=[];self.threads=[]
        self.config=SimpleNamespace(model_config=SimpleNamespace(provider_config=SimpleNamespace(provider="cpu"),num_threads=2),
            decoding_method="modified_beam_search",max_active_paths=4)
    def create_stream(self):
        self.calls.append("stream");self.threads.append(threading.current_thread())
        return SimpleNamespace(accept_waveform=lambda rate,pcm:self.seen.append(pcm.copy()))
    def is_ready(self,stream):return False
    def decode_stream(self,stream):raise AssertionError()
    def get_result(self,stream):return self.text


class FakeVoter:
    def __init__(self,text="Stop"):self.text=text;self.warms=0;self.seen=[];self.closed=False
    def warm(self):self.warms+=1
    def try_transcribe_warmed(self,pcm,rate,*,is_current):
        assert is_current();self.seen.append(pcm.copy())
        return EndpointTryResult(EndpointTryStatus.DECODED,SenseVoiceResult(self.text,pcm.size/rate))
    def close(self):self.closed=True;return True


def setup(*,text="Stop",voter_text="Stop"):
    native=FakeNative(text);voter=FakeVoter(voter_text);vad=FakeVad()
    loads=[]
    session=DiagnosticSession(cfg(),recognizer_factory=lambda _:loads.append("asr") or native,
        verifier_factory=lambda _:loads.append("voter") or voter,vad_factory=lambda _:vad)
    return session,native,voter,vad,loads


def wave(values):return np.concatenate([np.full(1600,value,dtype="float32") for value in values])


def test_no_initial_quiet_or_eof_padding_invents_a_complete_stop():
    session,native,voter,vad,loads=setup()
    try:
        result=session.diagnose_clip(wave([.8,.01,.01,.01]))
        assert result["source_samples"]==6400 and result["source_blocks"]==4
        assert result["initial_real_quiet_blocks"]==0 and not result["initial_quiet_boundary_observed"]
        assert result["proposal_agreements"]==[] and voter.seen==[] and native.seen==[]
        assert np.concatenate(vad.seen).size==6400
        assert result["synthetic_samples"]==0 and not result["source_complete_called"]
    finally:assert session.close()


def test_actual_collector_full_real_quiet_source_and_same_pcm_voter_proposal():
    session,native,voter,vad,loads=setup()
    original=wave([.01,.01,.01,.8,.01,.01,.01])
    try:
        result=session.diagnose_clip(original)
        assert result["initial_quiet_boundary_observed"] and result["initial_real_quiet_blocks"]==3
        assert result["trailing_real_quiet_blocks"]==3 and result["vad_onsets"]==1
        assert result["collector_counts"]=={"boundaries":1,"candidates":1}
        assert result["worker_counts"]=={"submitted":1,"confirmed":1}
        assert result["proposal_agreements"]==[{"source_prefix_samples":11200,"owned_samples":11200}]
        assert np.array_equal(np.concatenate(native.seen),original)
        assert np.array_equal(voter.seen[0],original)
        assert native.threads[0] is session._owner.thread
        assert not result["native_eou_authority"] and result["simulated_capture_metadata_only"]
    finally:assert session.close()


def test_open_real_burst_at_eof_stays_open_and_tail_frame_is_not_padded():
    session,native,voter,vad,loads=setup()
    original=np.concatenate([wave([.01,.01,.01,.8]),np.full(87,.8,dtype="float32")])
    try:
        result=session.diagnose_clip(original)
        assert result["source_blocks"]==5 and result["source_samples"]==6487
        assert result["open_burst_at_source_end"] and result["proposal_agreements"]==[]
        assert voter.seen==[] and np.array_equal(np.concatenate(native.seen),original)
        assert vad.seen[-1].size==87
    finally:assert session.close()


def test_model_and_vad_reused_but_no_boundary_or_pcm_carried_between_clips():
    session,native,voter,vad,loads=setup()
    try:
        first=session.diagnose_clip(wave([.01,.01,.01,.8,.01,.01,.01]))
        second=session.diagnose_clip(wave([.8,.01,.01,.01]))
        assert first["proposal_agreements"] and second["proposal_agreements"]==[]
        assert not second["initial_quiet_boundary_observed"]
        assert loads==["voter","asr"] and voter.warms==1 and len(voter.seen)==1
    finally:assert session.close()


@pytest.mark.parametrize("raw,voter_text,expected",[("Stop","do not stop","not_stop"),("do not stop","Stop",None)])
def test_original_and_independent_vote_cannot_create_complete_stop(raw,voter_text,expected):
    session,native,voter,vad,loads=setup(text=raw,voter_text=voter_text)
    try:
        result=session.diagnose_clip(wave([.01,.01,.01,.8,.01,.01,.01]))
        assert result["proposal_agreements"]==[]
        if expected:assert result["worker_counts"].get(expected)==1
        else:assert voter.seen==[]
        assert raw not in json.dumps(result) and voter_text not in repr(session)
    finally:assert session.close()


@pytest.mark.parametrize("value",[np.zeros(2,dtype="float64"),np.zeros((2,2),dtype="float32"),np.zeros(0,dtype="float32"),np.array([float("nan")],dtype="float32"),np.zeros(480001,dtype="float32")])
def test_invalid_or_unbounded_pcm_rejected_before_native(value):
    with pytest.raises(DiagnosticError,match="invalid_PCM"):_owned_pcm(value)


def test_input_owned_copy_is_immutable_and_private():
    original=np.ones(10,dtype="float32");owned=_owned_pcm(original);original[:]=0
    assert np.all(owned==1) and not owned.flags.writeable


@pytest.mark.parametrize("changes",[{"provider":"cuda"},{"resolved_asr_threads":4},{"sample_rate":48000},{"asr_stop_confirmation":""},{"block_sec":float("nan")}])
def test_nonqualified_profile_rejected_before_any_factory(changes):
    with pytest.raises(DiagnosticError,match="CPU_profile_required"):
        DiagnosticSession(cfg(**changes),recognizer_factory=lambda _:pytest.fail("factory"))


def test_actual_native_recipe_mismatch_fails_closed():
    native=FakeNative();native.config.model_config.num_threads=4
    with pytest.raises(DiagnosticError,match="native_recipe_mismatch"):native_recipe(native,cfg())


def test_async_verifier_retirement_is_awaited_and_lifecycle_attested():
    session,native,voter,vad,loads=setup();waits=[]
    voter.close=lambda:False
    voter._endpoint_lease=SimpleNamespace(wait_closed=lambda timeout:waits.append(timeout) or True)
    assert session.close()
    assert waits==[5]
    assert session.lifecycle_receipt()=={"owner_closed":True,"worker_closed":True,"verifier_closed":True}
    receipt=session.lifecycle_receipt();receipt["verifier_closed"]=False
    assert session.lifecycle_receipt()["verifier_closed"]
    assert session.close() and waits==[5]


def test_uncertain_verifier_cleanup_stays_false_on_repeated_close():
    session,native,voter,vad,loads=setup()
    voter.close=lambda:False
    voter._endpoint_lease=SimpleNamespace(wait_closed=lambda timeout:False)
    assert not session.close() and not session.close()
    assert session.lifecycle_receipt()["verifier_closed"] is False


def test_cold_or_broken_verifier_is_failed_diagnostic_not_quality_miss():
    session,native,voter,vad,loads=setup()
    voter.try_transcribe_warmed=lambda *args,**kwargs:EndpointTryResult(EndpointTryStatus.COLD)
    try:
        with pytest.raises(DiagnosticError,match="source_diagnostic_failed"):
            session.diagnose_clip(wave([.01,.01,.01,.8,.01,.01,.01]))
    finally:assert session.close()
