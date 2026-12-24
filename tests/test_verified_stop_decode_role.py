"""The control recognizer is extra stream state on the same exact native owner."""
from threading import Event
import pytest
from core.engines._sherpa_streaming_decode import SherpaStreamingDecodeSession, SherpaStreamingDecodeOwnerError
from core.engines._sherpa_streaming_decode_owner import SherpaStreamingDecodeOwner, DecodeStreamRole
from core.realtime_media_stage import CaptureScope
from tests.test_sherpa_streaming_decode_owner import _Recognizer


def test_control_role_shares_one_model_and_is_retired_with_all_roles():
    native = _Recognizer()
    ready, release = Event(), Event()
    state = {}
    def process(owner):
        primary = owner.create_stream(role=DecodeStreamRole.PRIMARY)
        word = owner.create_stream(role=DecodeStreamRole.WORD_CUT)
        control = owner.create_stream(role=DecodeStreamRole.CONTROL)
        state['control'] = control
        state['primary'] = primary
        state['word'] = word
        with pytest.raises(RuntimeError, match='already live'):
            owner.create_stream(role=DecodeStreamRole.CONTROL)
        owner.publish_processor_ready()
        ready.set()
        assert release.wait(2)
        old = owner.stream_key(control)
        owner.retire_stream(control)
        replacement = owner.create_stream(role=DecodeStreamRole.CONTROL)
        assert owner.stream_key(replacement) != old
        owner.rotate_decode_continuity()
        snapshot = owner.snapshot()
        assert snapshot.control_stream is snapshot.primary_stream is snapshot.word_cut_stream is None
        assert snapshot.streams_created == snapshot.streams_retired == 4
    owner = SherpaStreamingDecodeOwner(SherpaStreamingDecodeSession(native), run_id=1,
        capture_scope=CaptureScope(1, 1), processor=process)
    try:
        owner.start()
        assert ready.wait(1)
        snap = owner.snapshot()
        assert snap.control_stream.role is DecodeStreamRole.CONTROL
        assert snap.primary_stream.role is DecodeStreamRole.PRIMARY
        assert snap.word_cut_stream.role is DecodeStreamRole.WORD_CUT
        assert snap.streams_created == 3
        with pytest.raises(SherpaStreamingDecodeOwnerError):
            owner.get_result(state['control'])
    finally:
        release.set()
        assert owner.close(timeout=2)
    assert owner.closed
    assert len({id(call.thread) for call in native.calls}) == 1


@pytest.mark.parametrize('steps,complete', [(0,True),(64,True),(65,False)])
def test_capture_adapter_budgets_actual_control_decodes_without_EOF_or_padding(steps, complete):
    import numpy as np
    from core.engines._sherpa_verified_stop import _ControlDecoder
    class Stream:
        def __init__(self): self.inputs=[]
        def accept_waveform(self,rate,pcm): self.inputs.append((rate,pcm))
    class Owner:
        def __init__(self): self.calls=0;self.results=0;self.retired=[];self.stream=Stream()
        def create_stream(self,*,role):
            assert role is DecodeStreamRole.CONTROL
            return self.stream
        def is_ready(self,stream): return self.calls < steps
        def decode_stream(self,stream): self.calls+=1
        def get_result(self,stream): self.results+=1;return 'stop'
        def is_endpoint(self,stream): raise AssertionError('duration/endpoint guesses are not live source proof')
        def retire_stream(self,stream): self.retired.append(stream)
    owner=Owner();adapter=_ControlDecoder(owner);stream=adapter.new_stream()
    pcm=np.full(1600,.1,dtype='float32')
    observation=adapter.feed(stream,pcm,16000)
    assert observation.budget_complete is complete and observation.native_eou is False
    assert owner.calls == min(64,steps)
    assert owner.results == int(complete)
    assert len(stream.inputs)==1 and stream.inputs[0][0]==16000 and stream.inputs[0][1] is pcm
    adapter.retire_stream(stream)
    assert owner.retired==[stream]
