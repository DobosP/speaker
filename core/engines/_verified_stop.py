"""Full-source STOP collection and one bounded warmed-verifier worker.

The capture owner alone calls the decoder port. The control worker borrows the
existing warmed endpoint lease and proposes a vote; it cannot claim an input,
stop playback, promote a transcript or alter ordinary final-ASR queues.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import math
import threading
import time
from typing import Callable, Protocol

import numpy as np

from always_on_agent.acoustic import AcousticSource
from always_on_agent.input_causes import InputObservationPort, ReaderContext, SourceCause, SourceChannel
from always_on_agent.stop_admission import canonical_stop, complete_stop_vote
from core.engine import StopBoundaryKind
from ._endpoint_lease import EndpointTryResult, EndpointTryStatus
from ._sense_voice import SenseVoiceResult


class StopSourceError(RuntimeError):
    """Fixed, detail-free source ownership failure."""


@dataclass(frozen=True, slots=True)
class DecoderObservation:
    full_text: str = field(repr=False)
    budget_complete: bool
    native_eou: bool = False


class StopDecoderPort(Protocol):
    """Fixed adapter on the existing exact capture-thread decoder owner.

    ``native_eou`` must be an owned complete boundary, never max-duration,
    synthetic padding, a caller EOF guess or a result observed after budget
    exhaustion. The adapter owns bounded native draining for every real frame.
    """
    def new_stream(self) -> object: ...
    def feed(self, stream: object, pcm: np.ndarray, sample_rate: int) -> DecoderObservation: ...
    def retire_stream(self, stream: object) -> None: ...


@dataclass(frozen=True, slots=True)
class StopSourceFrame:
    sequence: int
    source_start: int
    source_end: int
    asr_pcm: object = field(repr=False)
    gate_pcm: object = field(repr=False)
    reader_context: ReaderContext = field(repr=False)
    source_token: object = field(repr=False)
    domain_token: object = field(repr=False)
    origin: object = field(repr=False)
    voiced: bool
    synthetic: bool = False
    discontinuity: bool = False
    trimmed: bool = False
    folded: bool = False
    origin_token: object = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class StopCollectorConfig:
    sample_rate: int = 16000
    gate_sample_rate: int = 16000
    max_samples: int = 352000
    max_frame_samples: int = 4800
    preroll_samples: int = 12800
    quiet_blocks: int = 3
    max_preroll_frames: int = 128
    initial_boundary_owned: bool = False
    allow_replay_source_complete: bool = False

    def __post_init__(self):
        for value in (self.sample_rate, self.gate_sample_rate, self.max_samples,
                      self.max_frame_samples, self.quiet_blocks, self.max_preroll_frames):
            if type(value) is not int or value <= 0:
                raise ValueError("invalid STOP collector bounds")
        if (type(self.preroll_samples) is not int or self.preroll_samples < 0
            or type(self.initial_boundary_owned) is not bool
            or type(self.allow_replay_source_complete) is not bool
            or not 8000 <= self.sample_rate <= 192000 or not 8000 <= self.gate_sample_rate <= 192000
            or self.max_samples > 2**31
            or self.max_frame_samples > self.max_samples
            or self.preroll_samples > self.max_samples
            or self.quiet_blocks != 3 or self.max_preroll_frames > 4096
            or 4*(self.max_samples + (self.max_samples*self.gate_sample_rate+self.sample_rate-1)//self.sample_rate) > 64*1024**2):
            raise ValueError("invalid STOP collector bounds")


_CANDIDATE_SEAL = object()
_COLLECTOR_QUARANTINE_LOCK = threading.Lock()
_UNCERTAIN_COLLECTORS = []


class _CandidateUse:
    __slots__ = ("_lock", "_used", "_binding")
    def __init__(self):
        self._lock = threading.Lock()
        self._used = False
        self._binding = None
    def bind(self, binding):
        with self._lock:
            if self._binding is None:
                self._binding = binding
            return self._binding == binding
    def matches(self, binding):
        with self._lock:
            return self._binding == binding
    def claim(self):
        with self._lock:
            if self._used:
                return False
            self._used = True
            return True


@dataclass(frozen=True, slots=True)
class CompletedStopCandidate:
    cause: SourceCause = field(repr=False)
    raw_text: str = field(repr=False)
    asr_pcm: np.ndarray = field(repr=False)
    gate_pcm: np.ndarray = field(repr=False)
    sample_rate: int
    gate_sample_rate: int
    boundary: StopBoundaryKind
    start_sequence: int
    end_sequence: int
    source_start: int
    source_end: int
    source_token: object = field(repr=False)
    domain_token: object = field(repr=False)
    origin: object = field(repr=False)
    _seal: object = field(repr=False)
    _asr_sha256: str = field(repr=False)
    _gate_sha256: str = field(repr=False)
    _raw_sha256: str = field(repr=False)
    _use: _CandidateUse = field(default_factory=_CandidateUse, repr=False, compare=False)

    def __post_init__(self):
        if (self._seal is not _CANDIDATE_SEAL or type(self.cause) is not SourceCause
            or not canonical_stop(self.raw_text) or type(self.boundary) is not StopBoundaryKind
            or self.boundary not in (StopBoundaryKind.VAD_END, StopBoundaryKind.ASR_ENDPOINT, StopBoundaryKind.SOURCE_COMPLETE)
            or (self.boundary is StopBoundaryKind.SOURCE_COMPLETE and self.origin is not AcousticSource.FILE_REPLAY)):
            raise ValueError("invalid complete STOP candidate")
        if not self._use.bind(_candidate_binding(self)):
            raise ValueError("altered complete STOP candidate")


@dataclass(frozen=True, slots=True)
class VerifiedStopVote:
    candidate: CompletedStopCandidate = field(repr=False)
    verifier_text: str = field(repr=False)


def _candidate_binding(c):
    return (id(c.cause), id(c.asr_pcm), id(c.gate_pcm),
        c.asr_pcm.dtype.str, c.asr_pcm.shape, c.asr_pcm.strides,
        c.gate_pcm.dtype.str, c.gate_pcm.shape, c.gate_pcm.strides,
        c.sample_rate, c.gate_sample_rate, c.boundary, c.start_sequence,
        c.end_sequence, c.source_start, c.source_end, id(c.source_token),
        id(c.domain_token), id(c.origin), c._asr_sha256, c._gate_sha256, c._raw_sha256)


def _candidate_intact(candidate):
    try:
        return (
            type(candidate) is CompletedStopCandidate and candidate._seal is _CANDIDATE_SEAL
            and type(candidate.asr_pcm) is np.ndarray and type(candidate.gate_pcm) is np.ndarray
            and candidate._use.matches(_candidate_binding(candidate))
            and candidate.asr_pcm.dtype == candidate.gate_pcm.dtype == np.dtype("float32")
            and candidate.asr_pcm.flags.c_contiguous and candidate.gate_pcm.flags.c_contiguous
            and not candidate.asr_pcm.flags.writeable and not candidate.gate_pcm.flags.writeable
            and candidate.asr_pcm.ndim == candidate.gate_pcm.ndim == 1
            and candidate.asr_pcm.size > 0 and candidate.gate_pcm.size > 0
            and candidate.asr_pcm.nbytes + candidate.gate_pcm.nbytes <= 64*1024**2
            and hashlib.sha256(candidate.asr_pcm.tobytes()).hexdigest() == candidate._asr_sha256
            and hashlib.sha256(candidate.gate_pcm.tobytes()).hexdigest() == candidate._gate_sha256
            and hashlib.sha256(candidate.raw_text.encode("utf-8")).hexdigest() == candidate._raw_sha256
        )
    except Exception:
        return False


class StopBurstCollector:
    """Bounded contiguous real-PCM burst; never borrows a word-cut suffix.

    Root owns the physical-source channel shared with ordinary ASR. Before a
    first owned boundary, speech is ineligible; capture calibration normally
    supplies the existing quiet boundary. ``initial_boundary_owned`` is only
    for an already-proven source start, not an inferred wave duration/end.
    """
    def __init__(self, decoder: StopDecoderPort, observer: InputObservationPort,
                 channel: SourceChannel, config: StopCollectorConfig | None = None,
                 *, source_is_current: Callable[[StopSourceFrame], bool]):
        if type(observer) is not InputObservationPort or type(channel) is not SourceChannel or not callable(source_is_current):
            raise ValueError("STOP source observation port required")
        with _COLLECTOR_QUARANTINE_LOCK:
            if _UNCERTAIN_COLLECTORS:
                raise StopSourceError("previous STOP stream cleanup is uncertain")
        self.config = config or StopCollectorConfig()
        self._source_current = source_is_current
        self._decoder, self._observer, self._channel = decoder, observer, channel
        self._owner = None
        self._lifecycle = threading.Lock()
        self._closing = self._closed = self._uncertain = False
        self._stream = None
        self._retiring = False
        self._idle = deque()
        self._frames = []
        self._samples = 0
        self._idle_samples = 0
        self._quiet = 0
        self._ready = self.config.initial_boundary_owned or self.config.allow_replay_source_complete
        self._last = None
        self._cause = None
        self._last_cause = None
        self._input_context = None
        self._text = ""
        self._counts = Counter()

    def __repr__(self):
        return "StopBurstCollector(<private source>)"

    @property
    def active_cause(self):
        return self._cause

    @property
    def last_cause(self):
        return self._last_cause

    @property
    def closed(self):
        with self._lifecycle:
            return self._closed and not self._uncertain

    def _check_owner(self):
        caller = threading.current_thread()
        if self._owner is None:
            self._owner = caller
        elif caller is not self._owner:
            raise StopSourceError("STOP collector requires its capture owner")

    def _quarantine(self):
        self._uncertain = True
        with _COLLECTOR_QUARANTINE_LOCK:
            if not any(owner is self for owner in _UNCERTAIN_COLLECTORS):
                _UNCERTAIN_COLLECTORS.append(self)

    def _retire(self):
        if self._uncertain or self._retiring:
            return False
        stream = self._stream
        if stream is None:
            return True
        self._retiring = True
        try:
            if self._decoder.retire_stream(stream) is not None:
                raise StopSourceError("STOP stream retirement is uncertain")
        except BaseException:
            self._quarantine()
            self._counts["retirement_uncertain"] += 1
            return False  # retain exact stream; no successor may be created
        finally:
            self._retiring = False
        self._stream = None
        return True

    def invalidate(self, reason="invalid_source"):
        self._check_owner()
        self._counts[reason if reason in {"gap", "trim", "fold", "domain", "budget", "overflow", "decode", "invalid_source", "cause_stale"} else "invalid_source"] += 1
        if not self._retire():
            self._ready = False
            return
        self._frames.clear(); self._idle.clear()
        self._samples = self._idle_samples = self._quiet = 0
        self._cause = None; self._text = ""; self._ready = False

    def request_close(self):
        with self._lifecycle:
            self._closing = True
        return self.closed

    def close_on_owner(self):
        self._check_owner()
        self.request_close()
        clean = self._retire()
        if clean:
            self._frames.clear(); self._idle.clear(); self._cause = self._last_cause = None
            self._last = None; self._text = ""; self._samples = self._idle_samples = 0
            with self._lifecycle:
                self._closed = True
        return self.closed

    def _owned_frame(self, frame):
        if type(frame) is not StopSourceFrame:
            raise ValueError()
        if (any(type(n) is not int or n < 0 for n in (frame.sequence, frame.source_start, frame.source_end))
            or frame.source_end <= frame.source_start
            or type(frame.reader_context) is not ReaderContext
            or any(type(v) is not bool for v in (frame.voiced, frame.synthetic, frame.discontinuity, frame.trimmed, frame.folded))
            or any(v is None for v in (frame.source_token, frame.domain_token, frame.origin))):
            raise ValueError()
        arrays = []
        caps = (self.config.max_frame_samples,
                math.ceil(self.config.max_frame_samples*self.config.gate_sample_rate/self.config.sample_rate)+2)
        for value, cap in zip((frame.asr_pcm, frame.gate_pcm), caps):
            if type(value) is not np.ndarray:
                raise ValueError()
            source = value
            if source.ndim != 1 or source.size > cap or not np.issubdtype(source.dtype, np.floating):
                raise ValueError()
            owned = np.array(source, dtype="float32", copy=True, order="C")
            if not owned.size or not np.isfinite(owned).all():
                raise ValueError()
            owned.setflags(write=False); arrays.append(owned)
        asr, gate = arrays
        c = self.config
        if (asr.size > c.max_frame_samples
            or gate.size > math.ceil(c.max_frame_samples*c.gate_sample_rate/c.sample_rate)+2
            or abs(asr.size/c.sample_rate - gate.size/c.gate_sample_rate) > 1/min(c.sample_rate,c.gate_sample_rate)):
            raise ValueError()
        return StopSourceFrame(frame.sequence, frame.source_start, frame.source_end,
            asr, gate, frame.reader_context, frame.source_token, frame.domain_token,
            frame.origin, frame.voiced, frame.synthetic, frame.discontinuity, frame.trimmed, frame.folded, frame.origin_token)

    def _keep_idle(self, frame):
        self._idle.append(frame); self._idle_samples += frame.asr_pcm.size
        limit = max(self.config.preroll_samples, frame.asr_pcm.size)
        while self._idle_samples > limit or len(self._idle) > self.config.max_preroll_frames:
            old = self._idle.popleft(); self._idle_samples -= old.asr_pcm.size

    def _source_live(self, frame):
        with self._lifecycle:
            if self._closing:
                return False
        try:
            return self._source_current(frame) is True
        except Exception:
            return False

    def _feed(self, frame):
        if not self._source_live(self._frames[0]):
            self.invalidate("cause_stale"); return None
        observation = self._decoder.feed(self._stream, frame.asr_pcm, self.config.sample_rate)
        if (type(observation) is not DecoderObservation or type(observation.full_text) is not str
            or len(observation.full_text) > 4096 or type(observation.budget_complete) is not bool
            or type(observation.native_eou) is not bool or not observation.budget_complete):
            self.invalidate("budget"); return None
        if not self._source_live(self._frames[0]):
            self.invalidate("cause_stale"); return None
        self._text = observation.full_text
        return observation

    def observe(self, frame: StopSourceFrame) -> CompletedStopCandidate | None:
        self._check_owner()
        with self._lifecycle:
            closing = self._closing
        if closing:
            self.close_on_owner(); return None
        if self._uncertain:
            return None
        try:
            frame = self._owned_frame(frame)
        except Exception:
            self.invalidate(); return None
        if self.config.allow_replay_source_complete and frame.origin is not AcousticSource.FILE_REPLAY:
            self.invalidate("invalid_source"); return None
        context = self._observer.context_cell.value
        changed = self._input_context is not None and context is not self._input_context
        self._input_context = context
        active_live = self._cause is not None and self._observer.is_live(self._cause)
        stale_idle = bool(self._idle and any(f.reader_context is not context for f in self._idle))
        if not active_live and (changed or stale_idle or frame.reader_context is not context):
            # Input context is distinct from physical-source continuity. Drop
            # old preroll without minting a channel/current-context substitute.
            self.invalidate("cause_stale")
            self._last = None
            if frame.reader_context is not context:
                return None
        previous = self._last
        broken = previous is not None and (
            frame.sequence != previous.sequence + 1 or frame.source_start != previous.source_end
            or frame.source_token is not previous.source_token or frame.domain_token is not previous.domain_token
            or (frame.origin_token if frame.origin_token is not None else frame.origin)
                is not (previous.origin_token if previous.origin_token is not None else previous.origin))
        self._last = frame
        if (broken or frame.discontinuity or frame.synthetic or frame.trimmed or frame.folded):
            self.invalidate("gap" if broken or frame.discontinuity else "trim" if frame.trimmed else "fold" if frame.folded else "invalid_source")
            return None
        if self._stream is None:
            if not frame.voiced and not self.config.allow_replay_source_complete:
                self._keep_idle(frame); self._quiet += 1
                if self._quiet >= self.config.quiet_blocks:
                    self._ready = True
                return None
            if not self._ready:
                self._quiet = 0; self._idle.clear(); self._idle_samples = 0
                return None
            frames = [*self._idle, frame]
            self._idle.clear(); self._idle_samples = 0
            first = frames[0]
            if sum(f.asr_pcm.size for f in frames) > self.config.max_samples:
                self.invalidate("overflow"); return None
            if not self._source_live(first):
                self.invalidate("cause_stale"); return None
            # register_audio may acquire runtime's effect lock: no collector,
            # decoder, engine or generation lock may be held around this port.
            cause = self._observer.register_audio(self._channel, first.reader_context, first.sequence)
            if type(cause) is not SourceCause or not self._source_live(first):
                self.invalidate("cause_stale"); return None
            self._cause = cause
            self._frames = frames
            self._samples = sum(f.asr_pcm.size for f in frames)
            self._quiet = 0
            try:
                try:
                    self._stream = self._decoder.new_stream()
                    if self._stream is None:
                        raise ValueError()
                except BaseException:
                    self._quarantine()
                    self._counts["construction_uncertain"] += 1
                    return None
                observation = None
                for i, part in enumerate(frames):
                    observation = self._feed(part)
                    if observation is None:
                        return None
                    if observation.native_eou and i != len(frames)-1 and not self.config.allow_replay_source_complete:
                        self.invalidate("decode"); return None
            except BaseException:
                self.invalidate("decode"); return None
        else:
            self._frames.append(frame); self._samples += frame.asr_pcm.size
            if self._samples > self.config.max_samples:
                self.invalidate("overflow"); return None
            self._quiet = 0 if frame.voiced else self._quiet+1
            try:
                observation = self._feed(frame)
            except BaseException:
                self.invalidate("decode"); return None
            if observation is None:
                return None
        if self._samples > self.config.max_samples:
            self.invalidate("overflow"); return None
        if self.config.allow_replay_source_complete:
            return None  # No prefix, quiet or transport-tail event closes the declared source.
        if not (observation.native_eou or self._quiet >= self.config.quiet_blocks):
            return None
        boundary = StopBoundaryKind.ASR_ENDPOINT if observation.native_eou else StopBoundaryKind.VAD_END
        return self._complete(boundary)

    def _complete(self, boundary):
        frames, raw, cause = self._frames, self._text, self._cause
        if not self._retire():
            self.invalidate("decode"); return None
        self._frames = []; self._samples = 0; self._text = ""; self._cause = None
        self._last_cause = cause
        self._ready = True
        for tail in frames[-self._quiet:] if self._quiet else ():
            self._keep_idle(tail)
        self._counts["boundaries"] += 1
        with self._lifecycle:
            closing = self._closing
        if closing:
            self.close_on_owner(); return None
        if (not canonical_stop(raw) or not self._source_live(frames[0])
            or not self._observer.is_live(cause)):
            self._counts["no_candidate"] += 1; return None
        asr = np.concatenate([f.asr_pcm for f in frames]); asr.setflags(write=False)
        gate = np.concatenate([f.gate_pcm for f in frames]); gate.setflags(write=False)
        self._counts["candidates"] += 1
        return CompletedStopCandidate(cause, raw, asr, gate, self.config.sample_rate,
            self.config.gate_sample_rate, boundary, frames[0].sequence, frames[-1].sequence,
            frames[0].source_start, frames[-1].source_end, frames[0].source_token,
            frames[0].domain_token, frames[0].origin, _CANDIDATE_SEAL,
            hashlib.sha256(asr.tobytes()).hexdigest(), hashlib.sha256(gate.tobytes()).hexdigest(),
            hashlib.sha256(raw.encode("utf-8")).hexdigest())

    def complete_replay_source_on_owner(self, expected_samples: int):
        """Close only a declared full FileReplay source, never a live EOF guess.

        The fixed decoder's finish_source may use its existing lexical transport
        tail only AFTER every caller-owned sample is present. Those samples are
        not appended to the proof; any resulting native_eou is not authority.
        """
        self._check_owner()
        if (not self.config.allow_replay_source_complete or self._stream is None
            or type(expected_samples) is not int or expected_samples <= 0
            or self._samples != expected_samples or not self._frames
            or any(frame.origin is not AcousticSource.FILE_REPLAY for frame in self._frames)
            or not self._source_live(self._frames[0])):
            self.invalidate("invalid_source"); return None
        try:
            observation = self._decoder.finish_source(self._stream)
        except BaseException:
            self.invalidate("decode"); return None
        if (type(observation) is not DecoderObservation or type(observation.full_text) is not str
            or len(observation.full_text)>4096 or observation.budget_complete is not True
            or not self._source_live(self._frames[0])):
            self.invalidate("budget"); return None
        self._text = observation.full_text
        return self._complete(StopBoundaryKind.SOURCE_COMPLETE)

    def feed(self, frame: StopSourceFrame) -> CompletedStopCandidate | None:
        return self.observe(frame)

    def flush(self):
        """An unowned EOF/flush cannot prove completion or invent padded PCM."""
        self.invalidate("invalid_source")
        return None

    def reset(self):
        """Source discontinuity: retire old stream, then require a fresh boundary."""
        self.invalidate("gap")
        if not self._uncertain:
            self._last = None
            self._input_context = None
        return not self._uncertain

    def close(self):
        """Retire on the capture owner; foreign callers only request retirement."""
        if self._owner is None or self._owner is threading.current_thread():
            return self.close_on_owner()
        return self.request_close()

    def snapshot(self):
        return {"active": self._stream is not None, "ready": self._ready,
                "last_sequence": None if self._last is None else self._last.sequence,
                "samples": int(self._samples),
                "preroll_samples": int(self._idle_samples), "closing": self._closing,
                "closed": self.closed, "uncertain": self._uncertain, "counts": dict(self._counts)}


class StopWorkOutcome(str, Enum):
    CONFIRMED = "confirmed"
    REJECTED = "rejected"
    SUPERSEDED = "superseded"
    SOURCE_STALE = "source_stale"
    CAUSE_STALE = "cause_stale"
    NOT_STOP = "not_stop"
    COLD = "cold"
    BUSY = "busy"
    RETIRED = "retired"
    ERROR = "error"
    CLOSED = "closed"
    DUPLICATE = "duplicate"


_WORKER_REGISTRY_LOCK = threading.Lock()
_WORKER_REGISTRY = []


class StopVerifierWorker:
    """One persistent owner, at most one entered call plus the latest pending.

    No model is constructed/closed here. Native calls use a warm-only lease
    port, remain nonpreemptive and keep their exact candidate until return.
    Runtime's synchronous publisher alone may atomically claim the cause.
    """
    def __init__(self, verifier, observer: InputObservationPort,
                 source_is_current: Callable[[CompletedStopCandidate], bool],
                 publish: Callable[[VerifiedStopVote], bool],
                 report: Callable[[StopWorkOutcome], None] | None = None,
                 *, busy_wait_seconds: float = .1, thread_factory=threading.Thread):
        if (type(observer) is not InputObservationPort
            or not all(callable(c) for c in (source_is_current, publish))
            or type(busy_wait_seconds) not in (int,float) or not math.isfinite(busy_wait_seconds)
            or not 0 <= busy_wait_seconds <= 1):
            raise ValueError("invalid STOP worker ports")
        self._verifier, self._observer = verifier, observer
        self._source_current, self._publish, self._report = source_is_current, publish, report
        self._busy_wait, self._thread_factory = float(busy_wait_seconds), thread_factory
        self._condition = threading.Condition()
        self._thread = None
        self._started = self._launch_confirmed = self._target_done = False
        self._closing = self._uncertain = False
        self._closed = threading.Event()
        self._pending = self._active = None
        self._settling = False
        self._serial = 0
        self._last_cause = None
        self._counts = Counter()

    def __repr__(self):
        return "StopVerifierWorker(<private input>)"

    @property
    def closed(self):
        return self._closed.is_set() and not self._uncertain

    def start(self):
        with _WORKER_REGISTRY_LOCK:
            if _WORKER_REGISTRY:
                return False
            with self._condition:
                if self._started or self._closing:
                    return False
                self._started = True
            _WORKER_REGISTRY.append(self)
        try:
            thread = self._thread_factory(target=self._run, name="verified-stop-control", daemon=True)
            with self._condition:
                self._thread = thread
            thread.start()
        except BaseException:
            with self._condition:
                self._uncertain = self._closing = True
                self._condition.notify_all()
            return False
        with self._condition:
            self._launch_confirmed = True
            ready = not self._uncertain and not self._closing
        self._settle_closed()
        return ready

    def _settle_closed(self):
        with self._condition:
            clean = self._target_done and self._launch_confirmed and not self._uncertain
        if clean:
            with _WORKER_REGISTRY_LOCK:
                if self in _WORKER_REGISTRY:
                    _WORKER_REGISTRY.remove(self)
            self._closed.set()

    def _emit(self, outcome):
        with self._condition:
            self._counts[outcome.value] += 1
        if self._report is not None:
            try:
                self._report(outcome)
            except Exception:
                pass

    def _live(self, candidate, serial):
        with self._condition:
            if self._closing or serial != self._serial:
                return StopWorkOutcome.SUPERSEDED
        try:
            if not _candidate_intact(candidate):
                return StopWorkOutcome.ERROR
            if self._source_current(candidate) is not True:
                return StopWorkOutcome.SOURCE_STALE
            if self._observer.is_live(candidate.cause) is not True:
                return StopWorkOutcome.CAUSE_STALE
        except Exception:
            return StopWorkOutcome.ERROR
        return None

    def submit(self, candidate):
        if not _candidate_intact(candidate):
            self._emit(StopWorkOutcome.ERROR); return False
        try:
            eligible = self._source_current(candidate) is True and self._observer.is_live(candidate.cause) is True
        except Exception:
            eligible = False
        with self._condition:
            if not self._started or not self._launch_confirmed or self._closing:
                outcome = StopWorkOutcome.CLOSED
            elif not eligible:
                outcome = StopWorkOutcome.SOURCE_STALE
            elif self._last_cause is candidate.cause or not candidate._use.claim():
                outcome = StopWorkOutcome.DUPLICATE
            else:
                self._serial += 1
                displaced = self._pending
                self._pending = (self._serial, candidate)
                self._last_cause = candidate.cause
                self._counts["submitted"] += 1
                self._condition.notify_all()
                outcome = None
        if outcome is not None:
            self._emit(outcome); return False
        if displaced is not None:
            self._emit(StopWorkOutcome.SUPERSEDED)
        return True

    def _vote(self, serial, candidate):
        deadline = time.monotonic() + self._busy_wait
        first_attempt = True
        while True:
            if not first_attempt and time.monotonic() >= deadline:
                return StopWorkOutcome.BUSY
            first_attempt = False
            stale = self._live(candidate,serial)
            if stale is not None:
                return stale
            result = self._verifier.try_transcribe_warmed(
                candidate.asr_pcm, candidate.sample_rate,
                is_current=lambda: self._live(candidate,serial) is None,
            )
            if type(result) is not EndpointTryResult or type(result.status) is not EndpointTryStatus:
                return StopWorkOutcome.ERROR
            if result.status is not EndpointTryStatus.BUSY:
                break
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                return StopWorkOutcome.BUSY
            with self._condition:
                self._condition.wait(min(.01,remaining))
        stale = self._live(candidate,serial)
        if stale is not None:
            return stale
        if result.status is not EndpointTryStatus.DECODED:
            return {EndpointTryStatus.COLD:StopWorkOutcome.COLD,
                    EndpointTryStatus.RETIRED:StopWorkOutcome.RETIRED}.get(result.status,StopWorkOutcome.ERROR)
        value = result.value
        if type(value) is not SenseVoiceResult or not complete_stop_vote(candidate.raw_text,value.text):
            return StopWorkOutcome.NOT_STOP
        stale = self._live(candidate,serial)
        if stale is not None:
            return stale
        # No worker lock is held across the trusted publisher. It rechecks
        # actual source/acoustic/speaker proof and atomically claims the cause.
        accepted = self._publish(VerifiedStopVote(candidate,value.text))
        return StopWorkOutcome.CONFIRMED if accepted is True else StopWorkOutcome.REJECTED

    def _run(self):
        try:
            while True:
                with self._condition:
                    while self._pending is None and not self._closing:
                        self._condition.wait()
                    if self._closing:
                        break
                    serial, candidate = self._pending
                    self._pending = None
                    self._active = candidate
                try:
                    outcome = self._vote(serial,candidate)
                except Exception:
                    outcome = StopWorkOutcome.ERROR
                self._emit(outcome)
                with self._condition:
                    completed = self._active
                    self._active = None
                    self._settling = True
                candidate = completed = None
                with self._condition:
                    self._settling = False
                    self._condition.notify_all()
        except BaseException:
            with self._condition:
                self._uncertain = self._closing = True
        finally:
            with self._condition:
                active, pending = self._active, self._pending
                self._active = self._pending = None
                self._target_done = True
                self._condition.notify_all()
            # An origin receipt may retain native engine resources. Drop every
            # last candidate reference only after leaving the worker lock.
            active = pending = None
            self._settle_closed()

    def revoke(self):
        """Fence only this worker's provisional work; never retire an ASR model."""
        with self._condition:
            self._serial += 1
            pending = self._pending
            self._pending = None
            active = self._active is not None
            self._condition.notify_all()
        released = int(pending is not None)
        pending = None
        if released:
            self._emit(StopWorkOutcome.SUPERSEDED)
        return {"active_retained": active, "pending_released": released}

    def wait_idle(self, timeout):
        """Wait for own entered/pending work only; callback callers never wait on self."""
        if type(timeout) not in (int,float) or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("invalid STOP worker idle bound")
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._active is not None or self._pending is not None or self._settling:
                if threading.current_thread() is self._thread:
                    return False
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    def close(self, timeout=0):
        if type(timeout) not in (int,float) or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("invalid STOP worker close bound")
        with self._condition:
            self._closing = True
            self._serial += 1
            pending = self._pending
            self._pending = None
            self._condition.notify_all()
            thread = self._thread
            if not self._started:
                self._target_done = self._launch_confirmed = True
        pending = None
        if thread is not None and thread is not threading.current_thread() and timeout:
            try:
                thread.join(timeout)
            except BaseException:
                with self._condition:
                    self._uncertain = True
        self._settle_closed()
        return self.closed

    def wait_closed(self, timeout):
        self._closed.wait(timeout)
        return self.closed

    def snapshot(self):
        with self._condition:
            return {"started":self._started,"closing":self._closing,"closed":self.closed,
                    "uncertain":self._uncertain,"active":int(self._active is not None or self._settling),
                    "pending":int(self._pending is not None),"counts":dict(self._counts)}
