"""Independent publisher policy: real collector PCM, fake model and devices."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from always_on_agent.acoustic import AcousticLineage, AcousticSource, AcousticSpan
from always_on_agent.input_causes import InputCauseRegistry
from core.engine import EngineCallbacks, OwnerVerification
from core.engines._verified_stop import (
    DecoderObservation, StopBurstCollector, StopCollectorConfig, StopSourceFrame,
    VerifiedStopVote,
)
from core.engines.sherpa import SherpaConfig, SherpaOnnxEngine, _FinalSpeakerDecision
from core.engines.speaker_gate import SpeakerGate
from core.media_session import CaptureBlockContext


@dataclass(frozen=True)
class Origin:
    context: CaptureBlockContext
    acoustic: AcousticLineage
    played_texts: tuple[str, ...] = ()
    revision: int = 1
    capture_epoch: int = 3


class Decoder:
    def new_stream(self): return object()
    def feed(self, stream, pcm, sample_rate):
        return DecoderObservation('Stop', True, False)
    def retire_stream(self, stream): pass


class Source:
    def __init__(self, registry): self.registry, self.current = registry, True
    def is_current(self, candidate):
        return self.current and self.registry.observer.is_live(candidate.cause)


def candidate(registry, *, context=None, played=(), gate_level=.25, asr_level=.8):
    channel = registry.observer.open_channel()
    origin = Origin(context or CaptureBlockContext(), AcousticLineage.single(
        AcousticSpan(stream_id='public-stop-policy', utterance_id='burst',
                     source=AcousticSource.SCRIPTED, turn_index=1)), played)
    source, domain = object(), object()
    collector = StopBurstCollector(Decoder(), registry.observer, channel,
        StopCollectorConfig(max_samples=16000, max_frame_samples=1600,
                            preroll_samples=1600, initial_boundary_owned=True),
        source_is_current=lambda _frame: True)
    result = None
    for n in range(8):
        result = collector.observe(StopSourceFrame(n, n*1600, (n+1)*1600,
            np.full(1600, asr_level, dtype='float32'),
            np.full(1600, gate_level, dtype='float32'),
            registry.context_cell.value, source, domain, origin, n < 5))
    assert result is not None and collector.close_on_owner()
    return result


def setup(*, enrolled=False, similarity=1., warmed=True):
    engine = SherpaOnnxEngine(SherpaConfig(
        asr_stop_confirmation='complete_source_v1', speaker_gate_input=enrolled,
        final_floor_margin_db=6., barge_word_cut_speaker_threshold=.5,
        barge_word_cut_stop_speaker_min_sec=.1))
    engine._ambient_rms = engine._playback_floor_rms = .01
    registry = InputCauseRegistry()
    source = Source(registry)
    engine._verified_stop_source = source
    records = []
    engine._cb = EngineCallbacks(on_verified_stop_result=lambda result: records.append(result) or True)
    engine._emit_capture_callback = lambda call, *args, **kwargs: call(*args)
    if enrolled:
        # These are real gate receipts and policy checks with an injected pure
        # embedding function; no speaker model is constructed or loaded.
        vec = [float(similarity), float(np.sqrt(max(0., 1.-similarity**2)))]
        gate = SpeakerGate(threshold=.5, embed_fn=lambda _pcm, _rate: vec)
        gate.enroll_embedding([1., 0.])
        engine._replace_speaker_gate(gate)
        if warmed: assert engine._warm_speaker_gate()
    return engine, registry, source, records


def vote(c, text='quiet'): return VerifiedStopVote(c, text)


def test_actual_ns_on_floor_cannot_be_replaced_by_louder_asr_copy():
    engine, reg, _, records = setup()
    c = candidate(reg, gate_level=.001, asr_level=.9)
    assert not engine._final_above_floor(c.gate_pcm)
    assert engine._final_above_floor(c.asr_pcm)
    assert not engine._publish_verified_stop(vote(c)) and not records


def test_rejected_speaker_remains_veto_even_when_ordinary_loudness_rescues():
    engine, reg, _, records = setup(enrolled=True, similarity=0.)
    engine._input_loudness_margin_db = 1.
    c = candidate(reg)
    decision = engine._speaker_decision_for_final(c.gate_pcm)
    assert decision == _FinalSpeakerDecision(True, OwnerVerification.REJECTED)
    assert not engine._publish_verified_stop(vote(c)) and not records


def test_unenrolled_novel_complete_vote_keeps_unknown_without_new_owner_trust():
    engine, reg, _, records = setup()
    c = candidate(reg)
    assert engine._publish_verified_stop(vote(c))
    assert len(records) == 1 and records[0].speaker_verification is OwnerVerification.UNKNOWN
    assert records[0].acoustic is c.origin.acoustic and records[0].input_cause is c.cause
    assert records[0].owned_samples == c.asr_pcm.size


@pytest.mark.parametrize('played', [('Please stay quiet while this finishes.',),
                                    ('Please stop talking for a moment.',)])
def test_any_captured_stop_alias_blocks_unknown_synonymous_vote(played):
    engine, reg, _, records = setup()
    c = candidate(reg, played=played)
    assert not engine._publish_verified_stop(vote(c)) and not records


@pytest.mark.parametrize('state', ['cold', 'incompatible', 'retired'])
def test_enrolled_but_unusable_speaker_receipt_cannot_authorize(state):
    engine, reg, _, records = setup(enrolled=True, warmed=state != 'cold')
    authority = engine._snapshot_kws_speaker_authority()
    c = candidate(reg, context=CaptureBlockContext(
        speaker_authority_available=authority is not None,
        speaker_authority=authority))
    if state == 'incompatible': engine.config.barge_word_cut_speaker_threshold = .9
    if state == 'retired': engine._replace_speaker_gate(None)
    assert not engine._publish_verified_stop(vote(c)) and not records


def test_real_warm_compatible_finite_speaker_receipt_preserves_threshold():
    engine, reg, _, records = setup(enrolled=True, similarity=.7)
    authority = engine._snapshot_kws_speaker_authority()
    assert authority is not None and authority.policy.accept_threshold == .5
    c = candidate(reg, context=CaptureBlockContext(
        speaker_authority_available=True, speaker_authority=authority),
        played=('Please stop talking.',))
    assert engine._publish_verified_stop(vote(c))
    assert records[0].speaker_verification is OwnerVerification.VERIFIED
    assert authority.policy.accept_threshold == engine.config.barge_word_cut_speaker_threshold == .5


@pytest.mark.parametrize('similarity', [None, float('nan'), float('inf'), .49])
def test_exact_identity_comparison_cold_nonfinite_or_under_threshold_abstains(monkeypatch, similarity):
    engine, reg, _, records = setup(enrolled=True)
    authority = engine._snapshot_kws_speaker_authority()
    c = candidate(reg, context=CaptureBlockContext(
        speaker_authority_available=True, speaker_authority=authority))
    # Ordinary admission is not a substitute for the strict exact comparison.
    monkeypatch.setattr(engine, '_speaker_decision_for_final',
        lambda _: _FinalSpeakerDecision(True, OwnerVerification.VERIFIED))
    monkeypatch.setattr(authority.gate, 'try_verification_similarity', lambda *_: similarity)
    assert not engine._publish_verified_stop(vote(c)) and not records


@pytest.mark.parametrize('change', ['new_tts', 'source_reset', 'speaker_retired'])
def test_dynamic_publication_rechecks_ambiguity_source_and_exact_receipt(change):
    engine, reg, source, records = setup(enrolled=change == 'speaker_retired')
    authority = engine._snapshot_kws_speaker_authority()
    c = candidate(reg, context=CaptureBlockContext(
        speaker_authority_available=authority is not None, speaker_authority=authority))
    def at_effect(call, *args, **kwargs):
        if change == 'new_tts': engine._now_playing = 'Please remain quiet.'
        elif change == 'source_reset': source.current = False
        else: engine._replace_speaker_gate(None)
        call(*args)
    engine._emit_capture_callback = at_effect
    assert not engine._publish_verified_stop(vote(c)) and not records


def test_source_rejection_happens_before_floor_or_identity(monkeypatch):
    engine, reg, source, records = setup()
    c = candidate(reg); source.current = False
    def forbidden(*_): raise AssertionError('stale source reached policy work')
    monkeypatch.setattr(engine, '_final_above_floor', forbidden)
    monkeypatch.setattr(engine, '_speaker_decision_for_final', forbidden)
    assert not engine._publish_verified_stop(vote(c)) and not records


def test_runtime_duplicate_and_new_explicit_input_remain_final_authority():
    from always_on_agent.events import Mode
    from core.engines.scripted import ScriptedEngine
    from core.llm import EchoLLM
    from core.runtime import VoiceRuntime
    output = ScriptedEngine(hold_speech=True)
    runtime = VoiceRuntime(output, EchoLLM(reply='An ongoing answer.'),
                           start_mode=Mode.ASSISTANT, verified_stop_required=True)
    runtime.start(run_bus=False)
    try:
        engine, _, _, _ = setup()
        engine._cb = EngineCallbacks(on_verified_stop_result=runtime._on_verified_stop_result)
        engine._verified_stop_source = Source(runtime._input_causes)
        runtime.submit_text('Tell me a public story')
        assert runtime.wait_idle(include_playback=False) and output.is_speaking
        c = candidate(runtime._input_causes)
        assert engine._publish_verified_stop(vote(c)) and not output.is_speaking
        runtime.submit_text('Tell me about public mountains')
        assert runtime.wait_idle(include_playback=False) and output.is_speaking
        assert not engine._publish_verified_stop(vote(c)) and output.is_speaking
        newer = candidate(runtime._input_causes)
        runtime.submit_text('Tell me about newer public rivers')
        assert not engine._publish_verified_stop(vote(newer))
        assert runtime.wait_idle(include_playback=False) and output.is_speaking
    finally: runtime.stop()


@pytest.mark.parametrize('change', ['new_enrollment', 'enable_enrolled_filter'])
def test_stricter_identity_policy_during_publication_cannot_borrow_old_unknown_verdict(change):
    engine, reg, source, records = setup(enrolled=change == 'enable_enrolled_filter')
    engine.config.speaker_gate_input = False
    c = candidate(reg)
    def at_effect(call, *args, **kwargs):
        if change == 'new_enrollment':
            engine._speaker_gate = SimpleNamespace(is_enrolled=True)
        engine.config.speaker_gate_input = True
        call(*args)
    engine._emit_capture_callback = at_effect
    assert not engine._publish_verified_stop(vote(c)) and not records
