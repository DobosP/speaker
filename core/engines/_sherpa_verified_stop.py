"""Capture-owner adapter for full, real STOP sources; no playback effects.

One small independent Silero state observes every real pre-KWS block, including
while TTS plays. A fresh CONTROL stream borrows the already loaded recognizer.
Only the existing warm SenseVoice lease is used by the bounded control worker.
"""
from __future__ import annotations

from collections import deque
from copy import copy
from dataclasses import dataclass, field
import math
import threading
import uuid

import numpy as np

from always_on_agent.acoustic import AcousticLineage, AcousticSource, AcousticSpan, EndpointReason
from always_on_agent.input_causes import InputObservationPort, ReaderContext, SourceCause
from core.audio_frontend import AudioResampler
from ._verified_stop import (DecoderObservation, StopBurstCollector, StopCollectorConfig,
    StopSourceFrame, StopVerifierWorker)


@dataclass(frozen=True, slots=True)
class StopCapturedMetadata:
    sample_rate_hz: int
    sequence: int
    captured_at: float
    capture_epoch: int
    source_generation: int
    capture_generation: int
    captured_started_at: float
    source_device: object = field(repr=False)
    source_sample_start: int
    source_sample_end: int


@dataclass(frozen=True, slots=True)
class StopContextMetadata:
    source_domain: object = field(repr=False)
    authority_source_generation: int
    authority_source_device: object = field(repr=False)
    os_echo_route_verified: bool
    word_cut_route_verified: bool
    speaker_authority_available: bool
    speaker_authority: object = field(repr=False)
    speaking: bool
    barge_watch_active: bool
    speak_generation: int
    playback_generation: int
    input_observation: ReaderContext = field(repr=False)


@dataclass(frozen=True, slots=True)
class StopSourceOrigin:
    captured: StopCapturedMetadata = field(repr=False)
    context: StopContextMetadata = field(repr=False)
    acoustic: AcousticLineage
    revision: int
    played_texts: tuple[str, ...] = field(repr=False)
    first_speech_at: float

    @property
    def capture_epoch(self):
        return self.captured.capture_epoch

@dataclass(frozen=True, slots=True)
class _CapturedEchoView:
    _recent_spoken: tuple[str, ...] = field(repr=False)
    _now_playing: str = ""


class _ControlDecoder:
    """No endpoint guess, padding or input_finished on live capture."""
    def __init__(self, owner):
        self.owner = owner

    def new_stream(self):
        from ._sherpa_streaming_decode_owner import DecodeStreamRole
        return self.owner.create_stream(role=DecodeStreamRole.CONTROL)

    def feed(self, stream, pcm, sample_rate):
        stream.accept_waveform(sample_rate, pcm)
        for _ in range(64):
            if not self.owner.is_ready(stream):
                text = self.owner.get_result(stream)
                return DecoderObservation(text, True, False)
            self.owner.decode_stream(stream)
        if self.owner.is_ready(stream):
            return DecoderObservation("", False, False)
        return DecoderObservation(self.owner.get_result(stream), True, False)

    def retire_stream(self, stream):
        return self.owner.retire_stream(stream)


def _vad_for_engine(engine):
    from ._sherpa_models import build_vad
    config = copy(engine.config)
    config.sample_rate = 16000
    config.asr_num_threads = 1
    config.provider = "cpu"
    vad = build_vad(config)
    if vad is None:
        raise ValueError("complete STOP VAD unavailable")
    return vad


class SherpaVerifiedStopSource:
    """One capture owner, one source channel, one warm-only bounded worker.

    Lifecycle locks never wrap observation-port mutation, native calls, worker
    callbacks or model destruction. Origins retain metadata, never PCM rings or
    CapturedBlock/effect-lease objects. Ordinary speech causes are observed even
    before the stricter STOP collector has its first real quiet boundary.
    """
    def __init__(self, engine, *, vad_factory=_vad_for_engine,
                 decoder_factory=_ControlDecoder, worker_factory=StopVerifierWorker,
                 raw_factory=None, source_kind=AcousticSource.LIVE_CAPTURE):
        if type(source_kind) is not AcousticSource or source_kind not in (AcousticSource.LIVE_CAPTURE, AcousticSource.SCRIPTED):
            raise ValueError("complete STOP source kind invalid")
        observer_kind=getattr(engine.config,"asr_stop_observer","")
        if type(observer_kind) is not str or observer_kind not in ("","silero_raw_v4"):
            raise ValueError("complete STOP observer invalid")
        if observer_kind and (type(engine.config.sample_rate) is not int or engine.config.sample_rate!=16000
            or getattr(engine.config,"asr_stop_confirmation","")!="complete_source_v1"
            or getattr(engine.config,"provider","cpu")!="cpu"
            or type(engine.config.block_sec) not in (int,float) or engine.config.block_sec!=.1):
            raise ValueError("raw STOP logical16k CPU source required")
        self._source_kind=source_kind
        self._raw=None; self._raw_failed=False
        self._publisher=engine._publish_verified_stop
        self._engine = engine
        self._observer = engine._cb.input_observer
        if type(self._observer) is not InputObservationPort:
            raise ValueError("complete STOP input observer required")
        self.input_cell = self._observer.context_cell
        self._lock = threading.Lock()
        self._closing = False
        self._health = set()
        self._owner = None
        self._collector = self._decoder = self._vad = self._worker = None
        self._decoder_factory = decoder_factory
        self._channel = self._observer.open_channel()
        self._stream_id = "stop-" + uuid.uuid4().hex
        self._source_key = self._domain_key = None
        self._source_token, self._domain_token, self._origin_token = object(), object(), object()
        self._intervals = deque(maxlen=32)
        self._idle = deque()
        self._idle_samples = 0
        self._ordinary = None
        self._input_context = None
        self._input_hold = False
        self._quiet = 0
        self._last = None
        self._rate = int(engine.config.sample_rate)
        self._resampler = None
        self._config = StopCollectorConfig(sample_rate=self._rate, gate_sample_rate=self._rate,
            max_samples=int(engine._asr_utterance_limit_samples()),
            max_frame_samples=max(1, int(self._rate*max(.1, float(engine.config.block_sec))*2)),
            preroll_samples=int(self._rate*max(.3, float(getattr(engine.config, "barge_word_cut_vad_preroll_sec", .3)),
                float(getattr(engine.config, "asr_final_preroll_sec", .8)))))
        try:
            if observer_kind:
                from ._silero_raw_v4 import RawV4Observer
                from ._raw_stop_source import RawStopProducer
                raw=(raw_factory(engine) if raw_factory is not None else RawV4Observer(engine.config.vad_model))
                try:
                    failure=getattr(raw,"set_failure_callback",None)
                    if callable(failure): failure(self._revoke_source_channel)
                    self._raw=RawStopProducer(raw,self._observer,self._channel,self._config,
                        source_current=self._raw_physical_frame_current)
                except BaseException:
                    raw.close(); raise
            else:
                self._vad = vad_factory(engine)
                if self._rate != 16000:
                    self._resampler = AudioResampler(self._rate, 16000)
            self._worker = worker_factory(engine._final_verifier, self._observer,
                self.is_current, self._publish_raw_vote if self._raw is not None else self._publisher, self._report)
            if not self._worker.start():
                raise RuntimeError("complete STOP worker unavailable")
        except BaseException:
            self.request_close()
            self._vad = None
            raise

    def __repr__(self):
        return "SherpaVerifiedStopSource(<private source>)"

    @property
    def closed(self):
        with self._lock:
            closing, collector, worker, vad = self._closing, self._collector, self._worker, self._vad
        return bool(closing and (collector is None or collector.closed)
                    and (worker is None or worker.closed) and vad is None
                    and (self._raw is None or self._raw.closed))

    @property
    def current_cause(self):
        if self._raw is not None:
            with self._lock:
                if self._closing: return None
            cause=self._raw.current_cause
            with self._lock: return None if self._closing else cause
        with self._lock:
            return None if self._closing or self._ordinary is None else self._ordinary[0]

    def _check_owner(self):
        caller = threading.current_thread()
        if self._owner is None:
            self._owner = caller
        elif self._owner is not caller:
            raise RuntimeError("complete STOP capture owner required")

    def bind_decoder(self, owner):
        self._check_owner()
        if self._closing or self._collector is not None:
            raise RuntimeError("complete STOP decoder cannot be rebound")
        if self._raw_failed: raise RuntimeError("raw STOP observer unavailable")
        if self._raw is not None: self._raw.bind_current_thread()
        try:
            self._decoder = self._decoder_factory(owner)
            collector_type=StopBurstCollector
            if self._raw is not None:
                from ._raw_stop_source import RawStopCollector
                collector_type=RawStopCollector
            options={"action_owner":self._raw} if self._raw is not None else {}
            self._collector = collector_type(self._decoder, self._observer, self._channel,
                self._config, source_is_current=self._raw_stop_frame_current if self._raw is not None else self._frame_current,
                **options)
        except BaseException:
            self._health_once("verified_stop_source_unavailable")
            raise

    def _origin(self, captured, context):
        reader = getattr(context, "input_observation", None)
        if type(reader) is not ReaderContext:
            raise ValueError("reader-time input observation required")
        meta = StopCapturedMetadata(**{name:getattr(captured, name) for name in StopCapturedMetadata.__dataclass_fields__})
        ctx = StopContextMetadata(**{name:getattr(context, name) for name in StopContextMetadata.__dataclass_fields__})
        start = float(captured.captured_started_at)
        if not math.isfinite(start) or start < 0:
            raise ValueError("invalid capture clock")
        span = AcousticSpan(self._stream_id, "frame-"+str(captured.sequence),
            capture_epoch=captured.capture_epoch, capture_generation=captured.capture_generation,
            source=self._source_kind, speech_start_at=start,
            sample_rate_hz=self._rate, endpoint_reason=EndpointReason.UNKNOWN)
        texts = getattr(context, "played_texts", ())
        if (type(texts) is not tuple or len(texts)>64
            or any(type(t) is not str or len(t)>8192 for t in texts)):
            raise ValueError("invalid playback context")
        return StopSourceOrigin(meta, ctx, AcousticLineage.single(span), 0, texts, start)

    def _origin_physical_current(self, origin):
        if type(origin) is not StopSourceOrigin:
            return False
        with self._lock:
            if self._closing:
                return False
        engine = self._engine
        if getattr(engine, "_verified_stop_source", None) is not self:
            return False
        if not engine._capture_callback_is_current(origin.capture_epoch):
            return False
        if not engine._captured_source_is_current(origin.captured):
            return False
        if origin.context.source_domain is not getattr(engine, "_capture_resolution", None):
            return False
        return True

    def _origin_current(self, origin, cause=None):
        if not self._origin_physical_current(origin): return False
        engine=self._engine
        original_context=origin.context
        context=original_context
        if self._raw is not None:
            potential=self._raw.playback_origin_for(cause,origin)
            if potential is not None:
                if not self._captured_constraints_covered(origin,self._raw.constraints_for(cause,origin)): return False
                context=potential.context
        if context.speaking or context.barge_watch_active:
            with engine._gen_lock:
                speak=engine._speak_gen; playback=engine._playback_generation
                playing=engine._speaking.is_set()
            if self._raw is None:
                return context.speak_generation==speak and (not playing or context.playback_generation==playback)
            if context.playback_generation!=playback: return False
            if context.speak_generation!=speak:
                preserved=getattr(self._observer,"is_preserved",None)
                stopped=getattr(engine,"_stop_speaking",None)
                cause_reader=self._raw.cause_reader_for(cause,origin)
                if (speak!=context.speak_generation+1 or stopped is None or not stopped.is_set()
                    or not self._raw.origin_bound(cause,origin)
                    or cause_reader is None or not callable(preserved) or not preserved(cause,cause_reader)):
                    return False
                with engine._gen_lock:
                    if (engine._speak_gen!=speak or engine._playback_generation!=playback
                        or not stopped.is_set()): return False
        return True

    def _captured_constraints_covered(self,original,constraints,texts=()):
        """Monotonic veto only; never mint onset identity or mutate echo history."""
        from always_on_agent.stop_admission import stop_alias_ambiguity
        from ._raw_stop_source import CapturedConstraints
        try:
            if type(constraints) is not CapturedConstraints or constraints.unavailable: return False
            # These captured inputs force the unchanged publisher to require
            # identity even if current enrollment/history later disappears.
            covered=(original.context.speaker_authority_available
                or stop_alias_ambiguity(original.played_texts))
            requirement=getattr(self._engine.config,"barge_word_cut_require_speaker",None)
            if type(requirement) is not bool: return False
            added=(constraints.speaker_required or (requirement and constraints.barge_context)
                or stop_alias_ambiguity(constraints.spoken))
            if added and not covered: return False
            if constraints.spoken and texts:
                predicate=getattr(self._engine,"_reads_like_own_speech",None)
                function=getattr(predicate,"__func__",None)
                if not callable(function): return False
                view=_CapturedEchoView(constraints.spoken)
                if any(function(view,text) for text in texts) and not covered: return False
            return True
        except Exception:
            return False

    def _publish_raw_vote(self,vote):
        from ._verified_stop import VerifiedStopVote
        if type(vote) is not VerifiedStopVote or not self.is_current(vote.candidate): return False
        potential=self._raw.playback_origin_for(vote.candidate.cause,vote.candidate.origin)
        constraints=self._raw.constraints_for(vote.candidate.cause,vote.candidate.origin)
        if potential is None or not self._captured_constraints_covered(vote.candidate.origin,constraints,
            (vote.candidate.raw_text,vote.verifier_text)):
            return False
        return self._publisher(vote) is True

    def _health_once(self, metric):
        with self._lock:
            if metric in self._health:
                return
            self._health.add(metric)
        callback = getattr(self._engine._cb, "on_metric", None)
        if callable(callback):
            try:
                callback(metric)
            except Exception:
                pass

    def _report(self, outcome):
        if outcome.value in ("cold", "retired"):
            self._health_once("verified_stop_verifier_unavailable")

    def _frame_current(self, frame):
        return self._origin_current(frame.origin)

    def _revoke_source_channel(self):
        with self._lock:
            channel=self._channel; self._channel=None
        if channel is not None: self._observer.close_channel(channel)

    def _raw_physical_frame_current(self, frame):
        current=self._origin_physical_current(frame.origin)
        if not current: self._revoke_source_channel()
        return current

    def _raw_stop_frame_current(self, frame):
        if not self._raw_physical_frame_current(frame): return False
        binding=getattr(self._collector,"source_cause_for",None)
        cause=binding(frame) if callable(binding) else None
        return self._origin_current(frame.origin,cause)

    def is_current(self, candidate):
        try:
            return (candidate.source_token is self._source_token
                and candidate.domain_token is self._domain_token
                and self._observer.is_live(candidate.cause)
                and self._origin_current(candidate.origin, candidate.cause)
                and (self._raw is None or self._raw.candidate_current(candidate)))
        except Exception:
            return False

    def _prepare_input_context(self, frame):
        context = self.input_cell.value
        changed = self._input_context is not None and context is not self._input_context
        self._input_context = context
        cause = self.current_cause
        preserved = cause is not None and self._observer.is_live(cause)
        stale_idle = bool(self._idle and any(part[0].reader_context is not context for part in self._idle))
        if not preserved and (changed or stale_idle):
            self._idle.clear(); self._idle_samples = self._quiet = 0
            self._collector.reset()
            self._input_hold = self._input_hold or cause is not None
        fresh = frame.reader_context is context or preserved
        if not fresh and frame.voiced:
            # The old reader's continued physical burst cannot become a new
            # input merely because its next frame was captured after explicit C.
            self._input_hold = True
            self._idle.clear(); self._idle_samples = self._quiet = 0
        return fresh

    def _keep_cause_idle(self, frame, start, end):
        self._idle.append((frame,start,end)); self._idle_samples += frame.asr_pcm.size
        while (self._idle_samples > max(self._config.preroll_samples, frame.asr_pcm.size)
               or len(self._idle)>self._config.max_preroll_frames):
            old, _, _ = self._idle.popleft(); self._idle_samples -= old.asr_pcm.size

    def _observe_cause(self, frame, start, end, *, fresh=True):
        # Registration is outside every helper/model/generation lock.
        if self._input_hold:
            with self._lock:
                if self._ordinary is not None:self._ordinary[2] = end
            if frame.voiced:
                self._quiet = 0
                self._idle.clear(); self._idle_samples = 0
            else:
                self._quiet += 1
                if fresh:self._keep_cause_idle(frame,start,end)
                if self._quiet >= 3:
                    with self._lock:self._ordinary = None
                    self._input_hold = False
            return
        if not fresh:
            return
        if self._ordinary is None:
            if not frame.voiced:
                self._idle.append((frame, start, end)); self._idle_samples += frame.asr_pcm.size
                while (self._idle_samples > max(self._config.preroll_samples, frame.asr_pcm.size)
                       or len(self._idle)>self._config.max_preroll_frames):
                    old, _, _ = self._idle.popleft(); self._idle_samples -= old.asr_pcm.size
                return
            first, first_at, _ = self._idle[0] if self._idle else (frame,start,end)
            cause = self._observer.register_audio(self._channel, first.reader_context, first.sequence)
            if type(cause) is not SourceCause or not self._origin_current(first.origin, cause):
                self._idle.clear(); self._idle_samples = self._quiet = 0
                self._input_hold = True
                return
            interval = [cause, first_at, end, start]
            with self._lock:
                if self._closing:
                    return
                self._ordinary = interval
                self._intervals.append(interval)
            self._quiet = 0
            self._idle.clear(); self._idle_samples = 0
        else:
            with self._lock:
                self._ordinary[2] = end
            self._quiet = 0 if frame.voiced else self._quiet+1
            if self._quiet >= 3:
                with self._lock:
                    self._ordinary = None
        if not frame.voiced:
            self._idle.append((frame,start,end)); self._idle_samples += frame.asr_pcm.size
            while self._idle_samples > max(self._config.preroll_samples, frame.asr_pcm.size):
                old, _, _ = self._idle.popleft(); self._idle_samples -= old.asr_pcm.size
        else:
            self._idle.clear(); self._idle_samples = 0

    def _raw_fatal(self):
        # Revoke claimability BEFORE any potentially uncertain native cleanup.
        self._revoke_source_channel()
        self._raw_failed=True
        if self._worker is not None: self._worker.revoke()
        if self._raw is not None: self._raw.fail()
        if self._collector is not None: self._collector.close_on_owner()
        if self._raw is not None: self._raw.close()
        self._health_once("verified_stop_source_unavailable")

    def _observe_raw(self, captured, origin, asr_pcm, gate_pcm):
        from ._raw_stop_source import RawSourceInputError
        frame=StopSourceFrame(captured.sequence,captured.source_sample_start,captured.source_sample_end,
            asr_pcm,gate_pcm,origin.context.input_observation,self._source_token,self._domain_token,
            origin,False,origin_token=self._origin_token)
        try:
            actions=self._raw.feed(frame)
        except RawSourceInputError:
            owner=self._decoder.owner
            self.reset_on_owner(); self.bind_decoder(owner)
            return None
        except Exception:
            self._raw_fatal()
            return None
        if not self._raw_physical_frame_current(frame):
            owner=self._decoder.owner
            self.reset_on_owner(); self.bind_decoder(owner)
            return None
        # Every newly known input has already been observed. Native Giga may
        # now retire/feed old streams without letting an older queued STOP win.
        for action in actions:
            candidate=self._collector.consume(action)
            if self._collector.snapshot()["uncertain"]:
                self._raw_fatal(); return None
            if candidate is not None: self._worker.submit(candidate)
        return self.current_cause

    def observe(self, captured, block_context, asr_pcm, gate_pcm):
        self._check_owner()
        if self._closing or self._collector is None or self._raw_failed:
            return None
        try:
            origin = self._origin(captured, block_context)
            key = (captured.capture_epoch, captured.capture_generation, captured.source_generation,
                   captured.source_device, captured.sample_rate_hz)
            domain = (id(block_context.source_domain), id(getattr(self._engine,"_aec",None)),
                      id(getattr(self._engine,"_aec_asr",None)), id(getattr(self._engine,"_denoiser",None)), self._rate)
            if self._source_key is None:
                self._source_key, self._domain_key = key, domain
            broken = (key != self._source_key or domain != self._domain_key
                or getattr(captured,"gap_before",None) is not None
                or (self._last is not None and (captured.sequence != self._last[0]+1
                    or captured.source_sample_start != self._last[1])))
            if broken:
                # Revoke ordinary and STOP causes together. The triggering
                # frame predates this new channel's reader context: discard it
                # rather than retagging it with processing-time authority.
                owner = self._decoder.owner
                self.reset_on_owner()
                self.bind_decoder(owner)
                return None
            self._last = (captured.sequence, captured.source_sample_end)
            origin_current=(self._origin_physical_current(origin) if self._raw is not None
                else self._origin_current(origin))
            if not origin_current:
                if self._raw is not None:
                    owner=self._decoder.owner
                    self.reset_on_owner(); self.bind_decoder(owner)
                    return None
                self._collector.invalidate(); return None
            if (type(asr_pcm) is not np.ndarray or type(gate_pcm) is not np.ndarray
                or asr_pcm.ndim != 1 or gate_pcm.ndim != 1
                or not 0 < asr_pcm.size <= self._config.max_frame_samples
                or not 0 < gate_pcm.size <= self._config.max_frame_samples
                or not np.isfinite(asr_pcm).all() or not np.isfinite(gate_pcm).all()
                or asr_pcm.size != gate_pcm.size
                or abs(asr_pcm.size/self._rate - (captured.source_sample_end-captured.source_sample_start)
                    /captured.sample_rate_hz) > 1/min(self._rate,captured.sample_rate_hz)):

                if self._raw is not None:
                    owner=self._decoder.owner
                    self.reset_on_owner(); self.bind_decoder(owner)
                    return None
                self._collector.invalidate(); return None
            if self._raw is not None:
                return self._observe_raw(captured,origin,asr_pcm,gate_pcm)
            vad_pcm = gate_pcm if self._resampler is None else self._resampler.process(gate_pcm)
            self._vad.accept_waveform(vad_pcm)
            voiced = bool(self._vad.is_speech_detected())
            # Drain detector segment history; only its present-state predicate
            # contributes quiet blocks. Never reuse its buffered/cropped PCM.
            for _ in range(64):
                if self._vad.empty(): break
                self._vad.pop()
            if not self._vad.empty():
                self._collector.invalidate(); return None
            frame = StopSourceFrame(captured.sequence, captured.source_sample_start,
                captured.source_sample_end, asr_pcm, gate_pcm, block_context.input_observation,
                self._source_token, self._domain_token, origin, voiced, origin_token=self._origin_token)
            start = float(captured.captured_started_at)
            end = start + (captured.source_sample_end-captured.source_sample_start)/captured.sample_rate_hz
            fresh = self._prepare_input_context(frame)
            self._observe_cause(frame,start,end,fresh=fresh)
            candidate = self._collector.observe(frame)
            if self._collector.snapshot()["uncertain"]:
                self._health_once("verified_stop_source_unavailable")
            if candidate is not None:
                self._worker.submit(candidate)
            return self.current_cause
        except Exception:
            if self._raw is not None: self._revoke_source_channel()
            self._health_once("verified_stop_source_unavailable")
            if self._raw is not None:
                owner=self._decoder.owner if self._decoder is not None else None
                try:
                    self.reset_on_owner()
                    if owner is not None: self.bind_decoder(owner)
                except Exception: pass
                return None
            self._worker.revoke()
            self._collector.invalidate()
            return None

    def cause_for_speech(self, first_speech_at):
        if self._raw is not None: return self._raw.cause_for_speech(first_speech_at)
        if (type(first_speech_at) not in (int,float) or not math.isfinite(first_speech_at)
            or first_speech_at < 0):
            return None
        with self._lock:
            matches = [entry[0] for entry in self._intervals
                if entry[1] <= first_speech_at < math.nextafter(entry[2], -math.inf)]
            return matches[0] if len(matches)==1 and not self._closing else None

    @property
    def last_capture_reference(self):
        with self._lock:
            if self._closing or self._raw is None: return None
        return self._raw.last_capture_reference

    def cause_for_capture(self,reference):
        with self._lock:
            if self._closing or self._raw is None: return None
        return self._raw.cause_for_capture(reference)

    def reset_on_owner(self):
        self._check_owner()
        # Claimability must be revoked before potentially uncertain retirement.
        self._revoke_source_channel()
        self._worker.revoke()
        collector = self._collector
        if collector is not None and not collector.close_on_owner():
            self._health_once("verified_stop_source_unavailable")
            raise RuntimeError("complete STOP stream cleanup uncertain")
        self._collector = self._decoder = None
        if self._raw is not None:
            if self._raw_failed or self._raw.failed:
                raise RuntimeError("raw STOP observer unavailable")
            self._raw.reset(None)
        else:
            self._vad.reset()
        if self._resampler is not None: self._resampler.reset()
        with self._lock:
            self._ordinary = None; self._intervals.clear()
        self._idle.clear(); self._idle_samples = self._quiet = 0
        self._last = self._source_key = self._domain_key = None
        self._input_context = None; self._input_hold = False
        self._source_token, self._domain_token, self._origin_token = object(),object(),object()
        if not self._closing:
            channel=self._observer.open_channel()
            with self._lock:
                keep=not self._closing
                if keep: self._channel=channel
            if not keep: self._observer.close_channel(channel)
            elif self._raw is not None: self._raw.channel=channel

    def request_close(self):
        with self._lock:
            self._closing = True
            collector, worker, unbound = self._collector, self._worker, self._owner is None
        self._revoke_source_channel()
        if self._raw is not None: self._raw.request_close()
        if collector is not None: collector.request_close()
        if worker is not None: worker.close(0)
        if unbound:
            self._vad = self._resampler = None
            if self._raw is not None: self._raw.close()
        return self.closed

    def close_on_owner(self):
        self._check_owner()
        self.request_close()
        if self._collector is not None and not self._collector.close_on_owner():
            self._health_once("verified_stop_source_unavailable")
            return False
        if self._raw is not None and not self._raw.close(): return False
        self._vad = self._resampler = None
        self._idle.clear(); self._intervals.clear(); self._ordinary = None
        return self.closed

    def wait_idle(self, timeout=0):
        return self._worker is None or self._worker.wait_idle(timeout)

    def snapshot(self):
        with self._lock:
            count, closing = len(self._intervals), self._closing
        return {"closing":closing, "closed":self.closed, "intervals":count,
                "collector":None if self._collector is None else self._collector.snapshot(),
                "worker":None if self._worker is None else self._worker.snapshot(),
                "raw":None if self._raw is None else self._raw.snapshot()}
