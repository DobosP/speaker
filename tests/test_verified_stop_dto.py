from dataclasses import replace
import pytest
from always_on_agent.acoustic import AcousticLineage,AcousticSource,AcousticSpan
from always_on_agent.input_causes import InputCauseRegistry
from core.engine import AcousticSignal,EngineCallbacks,FinalTranscript,OwnerVerification,StopBoundaryKind,VerifiedStopResult


def sample():
    r=InputCauseRegistry();p=r.observer;c=p.open_channel();cause=p.register_audio(c,p.context_cell.value,1)
    acoustic=AcousticLineage.single(AcousticSpan(stream_id='public',utterance_id='turn',source=AcousticSource.SCRIPTED,turn_index=1))
    return VerifiedStopResult('PRIVATE_RAW','PRIVATE_VOTE',acoustic,0,cause,StopBoundaryKind.VAD_END,16000,16000)


def test_dto_excludes_both_model_texts_from_repr_and_grants_no_owner():
    result=sample()
    assert 'PRIVATE' not in repr(result)
    assert result.speaker_verification is OwnerVerification.UNKNOWN
    assert not hasattr(result,'origin') and not hasattr(result,'owner_verified')


def test_optional_fields_preserve_legacy_defaults_and_positional_shape():
    assert FinalTranscript('public').input_cause is None
    assert AcousticSignal().input_cause is None
    assert EngineCallbacks().input_observer is None and EngineCallbacks().on_verified_stop_result is None
    cause=sample().input_cause
    assert FinalTranscript('public',input_cause=cause).input_cause is cause
    assert AcousticSignal(input_cause=cause).input_cause is cause


@pytest.mark.parametrize('changes',[
    {'raw_text':None},{'verifier_text':''},{'raw_text':'x'*4097},{'input_cause':3},
    {'acoustic':None},{'revision':True},{'revision':-1},{'boundary':'vad_end'},
    {'owned_samples':True},{'owned_samples':0},{'sample_rate':0},{'sample_rate':1.0},
    {'speaker_verification':True},
])
def test_invalid_proposal_fields_fail_without_echoing_model_text(changes):
    original=sample()
    with pytest.raises((TypeError,ValueError)) as error:replace(original,**changes)
    assert 'PRIVATE' not in str(error.value)
