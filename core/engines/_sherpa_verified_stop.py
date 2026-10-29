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
                 decoder_factory=_ControlDecoder, worker_factory=StopVerifierWorker):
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
            self._vad = vad_factory(engine)
            if self._rate != 16000:
                self._resampler = AudioResampler(self._rate, 16000)
            self._worker = worker_factory(engine._final_verifier, self._observer,
                self.is_current, engine._publish_verified_stop, self._report)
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
                    and (worker is None or worker.closed) and vad is None)

    @property
    def current_cause(self):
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
        try:
            self._decoder = self._decoder_factory(owner)
            self._collector = StopBurstCollector(self._decoder, self._observer, self._channel,
                self._config, source_is_current=self._frame_current)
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
            source=AcousticSource.LIVE_CAPTURE, speech_start_at=start,
            sample_rate_hz=self._rate, endpoint_reason=EndpointReason.UNKNOWN)
        texts = getattr(context, "played_texts", ())
        if (type(texts) is not tuple or len(texts)>64
            or any(type(t) is not str or len(t)>8192 for t in texts)):
            raise ValueError("invalid playback context")
        return StopSourceOrigin(meta, ctx, AcousticLineage.single(span), 0, texts, start)

    def _origin_current(self, origin, cause=None):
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
        context = origin.context
        if context.speaking or context.barge_watch_active:
            with engine._gen_lock:
                if (context.speak_generation != engine._speak_gen
                    or (engine._speaking.is_set() and context.playback_generation != engine._playback_generation)):
                    return False
        return True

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

    def is_current(self, candidate):
        try:
            return (candidate.source_token is self._source_token
                and candidate.domain_token is self._domain_token
                and self._observer.is_live(candidate.cause)
                and self._origin_current(candidate.origin, candidate.cause))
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
                # The exact same quiet suffix is collector preroll for the next
                # burst; retain it separately without registering quiet causes.
        if not frame.voiced:
            self._idle.append((frame,start,end)); self._idle_samples += frame.asr_pcm.size
            while self._idle_samples > max(self._config.preroll_samples, frame.asr_pcm.size):
                old, _, _ = self._idle.popleft(); self._idle_samples -= old.asr_pcm.size
        else:
            self._idle.clear(); self._idle_samples = 0

    def observe(self, captured, block_context, asr_pcm, gate_pcm):
        self._check_owner()
        if self._closing or self._collector is None:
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
            if not self._origin_current(origin):
                self._collector.invalidate(); return None
            if (type(asr_pcm) is not np.ndarray or type(gate_pcm) is not np.ndarray
                or asr_pcm.ndim != 1 or gate_pcm.ndim != 1
                or not 0 < asr_pcm.size <= self._config.max_frame_samples
                or not 0 < gate_pcm.size <= self._config.max_frame_samples
                or not np.isfinite(asr_pcm).all() or not np.isfinite(gate_pcm).all()
                or asr_pcm.size != gate_pcm.size
                or abs(asr_pcm.size/self._rate - (captured.source_sample_end-captured.source_sample_start)
                    /captured.sample_rate_hz) > 1/min(self._rate,captured.sample_rate_hz)):

                self._collector.invalidate(); return None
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
            self._health_once("verified_stop_source_unavailable")
            self._worker.revoke()
            self._collector.invalidate()
            return None

    def cause_for_speech(self, first_speech_at):
        if (type(first_speech_at) not in (int,float) or not math.isfinite(first_speech_at)
            or first_speech_at < 0):
            return None
        with self._lock:
            matches = [entry[0] for entry in self._intervals
                if entry[1] <= first_speech_at < math.nextafter(entry[2], -math.inf)]
            return matches[0] if len(matches)==1 and not self._closing else None

    def reset_on_owner(self):
        self._check_owner()
        self._worker.revoke()
        collector = self._collector
        if collector is not None and not collector.close_on_owner():
            self._health_once("verified_stop_source_unavailable")
            raise RuntimeError("complete STOP stream cleanup uncertain")
        self._collector = self._decoder = None
        # Port mutation never occurs under helper/decoder/engine locks.
        self._observer.close_channel(self._channel)
        if not self._closing:
            self._channel = self._observer.open_channel()
        self._vad.reset()
        if self._resampler is not None: self._resampler.reset()
        with self._lock:
            self._ordinary = None; self._intervals.clear()
        self._idle.clear(); self._idle_samples = self._quiet = 0
        self._last = self._source_key = self._domain_key = None
        self._input_context = None; self._input_hold = False
        self._source_token, self._domain_token, self._origin_token = object(),object(),object()

    def request_close(self):
        with self._lock:
            self._closing = True
            collector, worker, unbound = self._collector, self._worker, self._owner is None
        self._observer.close_channel(self._channel)
        if collector is not None: collector.request_close()
        if worker is not None: worker.close(0)
        if unbound:
            self._vad = self._resampler = None
        return self.closed

    def close_on_owner(self):
        self._check_owner()
        self.request_close()
        if self._collector is not None and not self._collector.close_on_owner():
            self._health_once("verified_stop_source_unavailable")
            return False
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
                "worker":None if self._worker is None else self._worker.snapshot()}
