"""A provisional STOP must not escape through legacy voice fast paths."""
import time
import numpy as np
import pytest

from tests.test_barge_word_cut import _engine as word_engine, _Rec, _FakeRecognizer, _FakeStream, _BLOCK
from tests.test_barge_confirm import _engine as confirm_engine
from tests.test_asr_final_async import _engine as final_engine, _Rec as FinalRec, _install_stage
from core.engine import EngineCallbacks


@pytest.mark.parametrize('text', ['stop', 'stop talking', 'cancel that', 'never mind', 'of he stop'])
def test_pending_stop_cannot_use_word_cut_or_generic_word_floor(text):
    rec = _Rec()
    engine = word_engine(rec, asr_stop_confirmation='complete_source_v1', barge_word_cut_min_words=1)
    assert not engine._barge_word_cut_step(_FakeRecognizer([text]), _FakeStream(), _BLOCK, time.monotonic())
    assert rec.barges == 0
    assert not engine._barge_in_fired_this_run


@pytest.mark.parametrize('text', ['stop', 'stop talking', 'cancel that', 'never mind', 'of he stop'])
def test_pending_stop_cannot_use_natural_tail_or_probation(text):
    engine = word_engine(asr_stop_confirmation='complete_source_v1', barge_word_cut_min_words=1)
    detect, normal = _FakeStream(), _FakeStream()
    engine._word_cut_fed_stream = True
    engine._append_word_cut_candidate(np.full(1600, .4, dtype='float32'))
    assert not engine._finish_word_cut_reply(_FakeRecognizer([text]), detect, normal, now=time.monotonic())
    assert normal.fed_blocks == 0
    engine._word_cut_tail_staged = True
    engine._word_cut_tail_vad_reset_ok = True
    engine._word_cut_tail_deadline = time.monotonic() + 1
    engine._word_cut_tail_words = 1
    assert engine._word_cut_tail_probation_step(_FakeRecognizer([text]), detect, normal, _BLOCK, time.monotonic()) == 'waiting'
    assert normal.fed_blocks == 0


@pytest.mark.parametrize('text', ['stop', 'stop talking', 'cancel that', 'never mind', 'of he stop'])
def test_pending_stop_cannot_use_confirm_shortcut_or_generic_word_floor(text):
    rec = _Rec()
    engine = confirm_engine(rec, asr_stop_confirmation='complete_source_v1', barge_confirm_min_words=1)
    recognizer, stream = _FakeRecognizer(['', text]), _FakeStream()
    now = time.monotonic()
    engine._begin_barge_confirm(recognizer, stream, now)
    assert not engine._barge_confirm_step(recognizer, stream, _BLOCK, now + .1)
    assert rec.barges == 0


def test_pending_stop_never_enters_or_evicts_ordinary_asr_queue():
    engine = final_engine(asr_stop_confirmation='complete_source_v1')
    stage = _install_stage(engine, max_queued=1)
    engine._enqueue_final(_BLOCK, 'a previous ordinary question', 0.)
    before = stage.snapshot()
    engine._enqueue_final(_BLOCK, 'stop', .1)
    after = stage.snapshot()
    assert before == after
    stage.close()


def test_pending_stop_does_not_dispatch_via_ordinary_final_or_legacy_command():
    rec = FinalRec()
    engine = final_engine(rec, asr_stop_confirmation='complete_source_v1')
    engine._finalize_and_dispatch(_BLOCK, 'stop', 0.)
    assert not rec.finals
    commands = []
    engine._cb = EngineCallbacks(on_command=commands.append)
    assert not engine._emit_command_callback('stop')
    assert not commands


def test_effect_free_guided_stt_capture_retains_transcript_only_contract():
    from core.engines.sherpa import SherpaConfig, SherpaOnnxEngine, SherpaExecutionPurpose
    capture = SherpaOnnxEngine(SherpaConfig(asr_stop_confirmation='complete_source_v1'),
        purpose=SherpaExecutionPurpose.STT_CAPTURE_ONLY)
    assert not capture._verified_stop_enabled()


def test_strict_enrolled_filter_is_warmed_before_readiness_or_refuses(monkeypatch):
    from types import SimpleNamespace
    engine = word_engine(asr_stop_confirmation='complete_source_v1')
    engine._speaker_gate = SimpleNamespace(is_enrolled=True)
    calls = []
    monkeypatch.setattr(engine, '_warm_speaker_gate', lambda: calls.append('warm') or False)
    with pytest.raises(RuntimeError, match='enrolled speaker authority'):
        engine._require_verified_stop_speaker_authority()
    assert calls == ['warm']
    monkeypatch.setattr(engine, '_warm_speaker_gate', lambda: True)
    monkeypatch.setattr(engine, '_snapshot_kws_speaker_authority', lambda: None)
    with pytest.raises(RuntimeError, match='incompatible'):
        engine._require_verified_stop_speaker_authority()
    monkeypatch.setattr(engine, '_snapshot_kws_speaker_authority', lambda: object())
    engine._require_verified_stop_speaker_authority()


def test_novel_unenrolled_use_does_not_gain_mandatory_enrollment(monkeypatch):
    engine = word_engine(asr_stop_confirmation='complete_source_v1')
    engine._speaker_gate = None
    monkeypatch.setattr(engine, '_warm_speaker_gate', lambda: pytest.fail('no enrollment must stay usable'))
    engine._require_verified_stop_speaker_authority()


def test_strict_keyword_detector_cannot_consume_other_control_utterances():
    engine = word_engine(asr_stop_confirmation='complete_source_v1')
    class ForbiddenKws:
        def __getattr__(self, name):
            raise AssertionError('a provisional keyword must leave full-source ASR intact')
    engine._kws = ForbiddenKws()
    engine._kws_stream = ForbiddenKws()
    assert engine._poll_keywords(_BLOCK) is False
