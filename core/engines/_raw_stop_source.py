"""Typed raw source observation; all observations precede native decoding.

Potential prefixes remain owned until a proven boundary. No transcript repair,
Runtime admission, playback effect, padding or EOF completion is provided here.
"""
from __future__ import annotations
from collections import deque, OrderedDict
from dataclasses import dataclass, field, replace
import hashlib
import math
import threading
import numpy as np
from always_on_agent.input_causes import SourceCause, InputObservationPort, SourceChannel
from core.engine import StopBoundaryKind
from ._silero_raw_v4 import RATE, WINDOW, MAX_FEED, MIN_SILENCE, THRESHOLD, NEGATIVE, RawVadError, NativeAdmissionEmulator
from ._verified_stop import StopSourceFrame, StopBurstCollector, StopCollectorConfig, CompletedStopCandidate, own_stop_source_frame

class RawSourceInputError(RawVadError):
    """A physical input discontinuity, distinct from neural-session failure."""

@dataclass(frozen=True, slots=True)
class RawWindowProof:
    start: int
    end: int
    potential: bool
    positive: bool
    quiet: bool
    release: bool
    invalid: bool
    forced: bool

@dataclass(frozen=True, slots=True)
class RawFrameProof:
    potential: bool
    positive: bool
    quiet: bool
    release: bool
    invalid: bool
    forced: bool

@dataclass(eq=False, slots=True)
class RawSourceUnit:
    cause: SourceCause | None = field(repr=False)
    reader: object = field(repr=False)
    sequence: int
    origin: object = field(repr=False)
    preroll: tuple[StopSourceFrame, ...] = field(repr=False)
    first_at: float
    voice_at: float
    end_at: float
    eligible: bool
    positive: bool = False
    released: bool = False
    tainted: bool = False
    closed: bool = False
    samples: int = 0
    gate_samples: int = 0
    source_start: int = 0
    source_end: int = 0
    end_sequence: int = 0
    source_token: object = field(default=None,repr=False)
    domain_token: object = field(default=None,repr=False)
    asr_hash: object = field(default_factory=hashlib.sha256,repr=False)
    gate_hash: object = field(default_factory=hashlib.sha256,repr=False)
    closed_geometry: tuple | None = field(default=None,repr=False)
    playback_anchor: object = field(default=None,repr=False)
    constraints: object = field(default=None,repr=False)
    cause_sequence: int = 0
    intent_at: float = 0.0
    intent_source_start: int = 0
    potential_sequence: int = 0
    observed_end_sequence: int = 0

@dataclass(frozen=True, slots=True)
class _PlaybackAnchor:
    cause: SourceCause | None = field(repr=False)
    original_origin: object = field(repr=False)
    original_reader: object = field(repr=False)
    potential_origin: object = field(repr=False)
    quiet_preroll: bool

@dataclass(frozen=True, slots=True)
class CapturedConstraints:
    spoken: tuple[str, ...] = field(default=(),repr=False)
    speaker_required: bool = False
    barge_context: bool = False
    unavailable: bool = False

_CAPTURE_REFERENCE_TOKEN=object()

class CaptureReference:
    """Opaque accepted-capture identity; no caller-provided numeric authority."""
    __slots__=("_owner",)
    def __init__(self,token,owner):
        if token is not _CAPTURE_REFERENCE_TOKEN: raise TypeError("capture reference is producer-owned")
        self._owner=owner
    def __repr__(self): return "CaptureReference(<opaque>)"

@dataclass(frozen=True,slots=True)
class _CaptureFact:
    sequence: int
    reader: object = field(repr=False)
    source_token: object = field(repr=False)
    domain_token: object = field(repr=False)

@dataclass(frozen=True, slots=True)
class RawFrameAction:
    frame: StopSourceFrame = field(repr=False)
    proof: RawFrameProof
    unit: RawSourceUnit | None = field(repr=False)
    end: bool
    _receipt: object = field(default=None,repr=False,compare=False)

def _frame_binding(frame):
    return (id(frame),frame.sequence,frame.source_start,frame.source_end,id(frame.reader_context),
        id(frame.source_token),id(frame.domain_token),id(frame.origin),id(frame.origin_token),
        frame.voiced,frame.synthetic,frame.discontinuity,frame.trimmed,frame.folded,
        tuple((id(a),a.dtype.str,a.shape,a.strides,a.flags.writeable,
            hashlib.sha256(a.tobytes()).digest()) for a in (frame.asr_pcm,frame.gate_pcm)))

class _ActionReceipt:
    __slots__=("owner","binding","prior_binding","used","preroll","cause","reader","sequence",
        "eligible","positive","released","tainted","ordinal")
    def __init__(self,owner,ordinal,frame,proof,unit,end):
        self.owner=owner; self.used=False; self.ordinal=ordinal
        self.binding=(_frame_binding(frame),id(proof),id(unit),end)
        self.preroll=() if unit is None else unit.preroll
        self.prior_binding=tuple(_frame_binding(f) for f in self.preroll)
        self.cause=None if unit is None else unit.cause
        self.reader=None if unit is None else unit.reader
        self.sequence=None if unit is None else unit.cause_sequence
        self.eligible=bool(unit and unit.eligible)
        self.positive=bool(unit and unit.positive)
        self.released=bool(unit and unit.released)
        self.tainted=bool(unit and unit.tainted)

@dataclass(frozen=True, slots=True)
class _Pending:
    frame: StopSourceFrame = field(repr=False)
    start: int
    end: int

class _ProofState:
    def __init__(self): self.reset()
    def reset(self):
        self.active=False; self.pending=0; self.low=0; self.context=None; self.tainted=False
    def step(self,window,forced,compatible,quiescent_context=False):
        p=window.probability
        low=p<=NEGATIVE
        quiescent=(quiescent_context and not self.tainted and not self.active and not self.pending
            and self.low>=MIN_SILENCE and low and not forced and not window.context_unknown)
        fresh_potential=(quiescent_context and not self.tainted and not self.active and not self.pending
            and self.low>=MIN_SILENCE and not forced and not window.context_unknown
            and not window.context_mixed)
        uncertain=window.context_unknown or (window.context_mixed and not compatible and not quiescent)
        changed=(self.context is not None and window.first_context is not self.context
            and not compatible and not quiescent and not fresh_potential)
        self.context=window.first_context
        if uncertain or changed or forced: self.tainted=True; self.low=0
        if low and not uncertain and not changed and not forced: self.low+=WINDOW
        elif not low: self.low=0
        positive=p>THRESHOLD; release=False
        if positive: self.active=True; self.pending=0
        elif self.active and low:
            if not self.pending: self.pending=window.end_sample
            if window.end_sample-self.pending>=MIN_SILENCE:
                self.active=False; self.pending=0; release=True
        potential=positive or p>NEGATIVE or self.active
        quiet=low and self.low>=MIN_SILENCE and not self.active and not uncertain and not changed and not forced
        return RawWindowProof(window.start_sample,window.end_sample,potential,positive,quiet,
            release,uncertain or changed or forced,forced)

class RawStopProducer:
    """Bounded capture-owner observation, separate from native model work."""
    def __init__(self,raw,observer,channel,config,*,source_current):
        if (type(config) is not StopCollectorConfig or type(observer) is not InputObservationPort
            or type(channel) is not SourceChannel or not callable(source_current)
            or config.sample_rate!=RATE or config.gate_sample_rate!=RATE or config.max_frame_samples>MAX_FEED):
            raise ValueError("raw source logical16k frame bounds required")
        self.raw=raw; self.observer=observer; self.channel=channel; self.config=config
        self._source_current=source_current; self._owner=None; self._lock=threading.Lock()
        self._native=NativeAdmissionEmulator(); self._proof=_ProofState()
        self._pending=deque(); self._windows=deque(); self._idle=deque(); self._prefix=deque()
        self._idle_samples=self._prefix_samples=self._input_samples=0
        self._ready=False; self._quiet=0; self._quiet_samples=0; self._unit=None; self._units=deque(maxlen=32)
        self._context=None; self._last=None; self._failed=False; self._closing=False
        self._recent_quiet=deque(maxlen=config.max_preroll_frames)
        self._prefix_overflow=None; self._quiescent_rollover=False
        self._action_key=object()
        self._next_action=self._next_claim=0
        self._last_positive=self._last_release=self._last_clean_release=None
        self._reference_key=object(); self._captures=OrderedDict(); self._last_reference=None

    def __repr__(self): return "RawStopProducer(<owned real source>)"
    @property
    def closed(self): return self.raw.closed
    @property
    def failed(self): return self._failed
    @property
    def current_cause(self):
        with self._lock: return None if self._unit is None else self._unit.cause

    @property
    def last_capture_reference(self):
        with self._lock: return None if self._closing or self._failed else self._last_reference

    def _owner_check(self):
        caller=threading.current_thread()
        if self._owner is None: self._owner=caller
        if caller is not self._owner: raise RawVadError("raw_source_foreign_owner")

    def _input_error(self,code):
        # No native operation or producer lock is held around this port.
        # A caller must not get a chance to publish an old candidate while
        # unwinding a malformed physical input or retiring an old stream.
        self.observer.close_channel(self.channel)
        with self._lock:
            self._captures.clear(); self._last_reference=None; self._reference_key=object()
        raise RawSourceInputError(code)

    def bind_current_thread(self):
        self._owner_check()
        bind=getattr(self.raw,"bind_current_thread",None)
        if callable(bind): bind()

    def _compatible(self,window):
        unit=self._unit
        if unit is None or unit.cause is None or not self.observer.is_live(unit.cause): return False
        if window.context_mixed and len(window.contexts)<2: return False
        contexts=window.contexts or (window.first_context,)
        current=self.observer.context_cell.value
        return all(c is unit.reader or c is current for c in contexts)

    def _input_context(self):
        current=self.observer.context_cell.value
        changed=self._context is not None and current is not self._context
        self._context=current
        if not changed: return
        unit=self._unit
        if unit is not None and unit.cause is not None and self.observer.is_live(unit.cause): return
        self._quiescent_rollover=bool(unit is None and (self._ready or self._quiescent_rollover)
            and not self._prefix and not self._proof.tainted and not self._proof.active
            and not self._proof.pending and self._proof.low>=MIN_SILENCE)
        if self._quiescent_rollover:
            # Already-sealed physical quiet is acoustic DATA. Changing logical
            # input ownership cannot erase it or change deterministic audio.
            # Intent authority is separately bound at the first possible voice.
            return
        self._ready=False; self._quiet=0; self._quiet_samples=0
        self._idle.clear(); self._idle_samples=0
        if unit is not None:
            unit.eligible=False; unit.tainted=True; self._proof.tainted=True; self._proof.low=0

    def _constraints_add(self,unit,origin):
        previous=unit.constraints or CapturedConstraints()
        strings=list(dict.fromkeys((*previous.spoken,*origin.played_texts)))
        unavailable=previous.unavailable or len(strings)>64 or sum(len(t) for t in strings)>64*8192
        unit.constraints=CapturedConstraints(tuple(strings) if not unavailable else previous.spoken,
            previous.speaker_required or origin.context.speaker_authority_available,
            previous.barge_context or origin.context.speaking or origin.context.barge_watch_active,unavailable)
        if unavailable: unit.eligible=False; unit.tainted=True

    def _begin(self,pending,constraint_frames=()):
        if self._unit is not None: return
        frame=pending.frame
        # Classified low-history/unknown frames can precede newer quiet frames.
        # Keep their original chronological order, never a quiet-then-prefix splice.
        prior=tuple(sorted((*self._idle,*self._prefix),key=lambda f:f.sequence))
        first=self._prefix_overflow or (prior[0] if prior else frame)
        intent=self._prefix_overflow or (self._prefix[0] if self._prefix else frame)
        # register_audio may acquire Runtime's terminal lock: no producer,
        # model, engine or generation lock is held here.
        cause=self.observer.register_audio(self.channel,intent.reader_context,intent.sequence)
        if type(cause) is not SourceCause: cause=None
        first_at=float(first.origin.first_speech_at)
        voice_at=float(frame.origin.first_speech_at)
        latest=self._pending[-1].frame if self._pending else frame
        observed_end=float(latest.origin.first_speech_at)+latest.asr_pcm.size/RATE
        contiguous=all(b.sequence==a.sequence+1 and b.source_start==a.source_end
            for a,b in zip(prior,prior[1:]))
        eligible=bool(self._ready and contiguous and not self._proof.tainted and self._prefix_overflow is None
            and cause is not None and self._source_current(first))
        unit=RawSourceUnit(cause,intent.reader_context,first.sequence,first.origin,prior,
            first_at,voice_at,observed_end,eligible,
            samples=sum(f.asr_pcm.size for f in prior),gate_samples=sum(f.gate_pcm.size for f in prior),
            source_start=first.source_start,source_end=prior[-1].source_end if prior else frame.source_start,
            end_sequence=prior[-1].sequence if prior else frame.sequence-1,
            source_token=first.source_token,domain_token=first.domain_token,
            cause_sequence=intent.sequence,intent_at=float(intent.origin.first_speech_at),
            intent_source_start=intent.source_start,potential_sequence=frame.sequence,
            observed_end_sequence=latest.sequence)
        unit.playback_anchor=_PlaybackAnchor(cause,first.origin,intent.reader_context,frame.origin,
            not self._prefix and self._prefix_overflow is None)
        for item in (*prior,frame,*constraint_frames): self._constraints_add(unit,item.origin)
        for item in prior:
            unit.asr_hash.update(item.asr_pcm.tobytes()); unit.gate_hash.update(item.gate_pcm.tobytes())
        if not eligible: unit.preroll=()
        with self._lock: self._unit=unit; self._units.append(unit)
        self._idle.clear(); self._prefix.clear(); self._idle_samples=self._prefix_samples=0
        self._ready=False; self._quiet=0; self._quiet_samples=0; self._quiescent_rollover=False

    def _keep_idle(self,frame):
        self._idle.append(frame); self._idle_samples+=int(frame.asr_pcm.size)
        limit=max(self.config.preroll_samples,int(frame.asr_pcm.size))
        while self._idle_samples>limit or len(self._idle)>self.config.max_preroll_frames:
            old=self._idle.popleft(); self._idle_samples-=int(old.asr_pcm.size)

    def _action(self,frame,proof,unit,end):
        receipt=_ActionReceipt(self._action_key,self._next_action,frame,proof,unit,end)
        self._next_action+=1
        return RawFrameAction(frame,proof,unit,end,receipt)

    def claim_action(self,action):
        self._owner_check()
        try:
            receipt=action._receipt
            valid=(type(action) is RawFrameAction and type(receipt) is _ActionReceipt
                and receipt.owner is self._action_key and not receipt.used
                and receipt.ordinal==self._next_claim
                and receipt.binding==(_frame_binding(action.frame),id(action.proof),id(action.unit),action.end)
                and receipt.prior_binding==tuple(_frame_binding(f) for f in receipt.preroll))
        except Exception: valid=False
        if not valid: return None
        receipt.used=True; self._next_claim+=1
        return receipt

    def _classify(self,pending):
        overlaps=[p for p in self._windows if p.start<pending.end and p.end>pending.start]
        if not overlaps or overlaps[0].start>pending.start or overlaps[-1].end<pending.end:
            raise RawVadError("raw_source_uncovered_frame")
        proof=RawFrameProof(any(p.potential for p in overlaps),any(p.positive for p in overlaps),
            all(p.quiet for p in overlaps),any(p.release for p in overlaps),
            any(p.invalid for p in overlaps),any(p.forced for p in overlaps))
        frame=replace(pending.frame,voiced=proof.potential)
        unit=self._unit
        if (unit is None and proof.quiet
            and frame.reader_context is not self.observer.context_cell.value
            and not self._ready and not self._quiescent_rollover):
            # Physical quiet remains DATA, but old reader context cannot become
            # new-source preroll or one of its three fresh quiet frames.
            self._quiet=0; self._quiet_samples=0
            return self._action(frame,replace(proof,quiet=False),None,False)
        if proof.potential and unit is None:
            self._begin(pending); unit=self._unit
        if unit is not None:
            if frame.sequence!=unit.end_sequence+1 or frame.source_start!=unit.source_end:
                self._input_error("raw_source_unit_geometry")
            unit.positive=unit.positive or proof.positive
            self._constraints_add(unit,frame.origin)
            unit.released=unit.released or proof.release
            unit.samples+=int(frame.asr_pcm.size)
            unit.gate_samples+=int(frame.gate_pcm.size)
            unit.end_sequence=frame.sequence; unit.source_end=frame.source_end
            unit.asr_hash.update(frame.asr_pcm.tobytes()); unit.gate_hash.update(frame.gate_pcm.tobytes())
            unit.end_at=max(unit.end_at,float(frame.origin.first_speech_at)+frame.asr_pcm.size/RATE)
            if proof.invalid or unit.samples>self.config.max_samples:
                unit.eligible=False; unit.tainted=True
            self._quiet=self._quiet+1 if proof.quiet else 0
            self._quiet_samples=self._quiet_samples+frame.asr_pcm.size if proof.quiet else 0
            ending=self._quiet>=3 and self._quiet_samples>=4800
            action=self._action(frame,proof,unit,ending)
            if ending:
                unit.closed=True
                unit.observed_end_sequence=unit.end_sequence
                unit.closed_geometry=(unit.sequence,unit.end_sequence,unit.source_start,unit.source_end,
                    unit.samples,unit.gate_samples,unit.asr_hash.hexdigest(),unit.gate_hash.hexdigest())
                with self._lock: self._unit=None
                self._ready=True; self._quiet=0; self._quiet_samples=0; self._proof.tainted=False
                self._idle.clear(); self._idle_samples=0
                tail=[a.frame for a in self._recent_quiet]+[frame]
                for item in tail: self._keep_idle(item)
                self._recent_quiet.clear(); self._prefix_overflow=None
            elif proof.quiet: self._recent_quiet.append(action)
            else: self._recent_quiet.clear()
            return action
        if proof.quiet:
            self._keep_idle(frame); self._quiet+=1
            self._quiet_samples+=frame.asr_pcm.size
            if self._quiet>=3 and self._quiet_samples>=4800:
                self._ready=True; self._proof.tainted=False
                self._prefix.clear(); self._prefix_samples=0; self._prefix_overflow=None
        else:
            self._quiet=0; self._quiet_samples=0
            if self._prefix_overflow is None:
                self._prefix.append(frame); self._prefix_samples+=int(frame.asr_pcm.size)
                if self._prefix_samples>self.config.max_samples:
                    # Refuse this possible prefix, never retain just a suffix.
                    # Its original observation metadata survives for ordinary
                    # ASR; no control unit can become eligible until quiet.
                    self._prefix_overflow=self._prefix[0]
                    self._prefix.clear(); self._prefix_samples=0; self._ready=False
        return self._action(frame,proof,None,False)

    def feed(self,frame):
        self._owner_check()
        if self._failed or self._closing: raise RawVadError("raw_source_unavailable")
        try:
            with np.errstate(over="ignore",invalid="ignore"):
                frame=own_stop_source_frame(frame,self.config)
            if frame.synthetic or frame.discontinuity or frame.trimmed or frame.folded:
                raise ValueError()
            origin=frame.origin; captured=origin.captured
            for value in (origin.first_speech_at,captured.captured_started_at,captured.captured_at):
                if type(value) not in (int,float) or not math.isfinite(value) or value<0: raise ValueError()
            for value in (captured.capture_epoch,captured.capture_generation,captured.source_generation):
                if type(value) is not int or value<0: raise ValueError()
            context=origin.context
            if (type(origin.played_texts) is not tuple or len(origin.played_texts)>64
                or any(type(t) is not str or len(t)>8192 for t in origin.played_texts)):
                raise ValueError()
            for value in (context.os_echo_route_verified,context.word_cut_route_verified,
                context.speaker_authority_available,context.speaking,context.barge_watch_active):
                if type(value) is not bool: raise ValueError()
            for value in (context.speak_generation,context.playback_generation):
                if type(value) is not int or value<0: raise ValueError()
            if (captured.captured_at<captured.captured_started_at
                or origin.first_speech_at!=captured.captured_started_at
                or frame.sequence!=captured.sequence or frame.source_start!=captured.source_sample_start
                or frame.source_end!=captured.source_sample_end
                or origin.context.input_observation is not frame.reader_context
                or type(captured.sample_rate_hz) is not int or not 8000<=captured.sample_rate_hz<=192000
                or abs(frame.asr_pcm.size/RATE-(frame.source_end-frame.source_start)/captured.sample_rate_hz)>1/min(RATE,captured.sample_rate_hz)):
                raise ValueError()
            scope=(captured.capture_epoch,captured.capture_generation,captured.source_generation,
                captured.sample_rate_hz,captured.source_device,id(origin.context.source_domain),
                tuple(span.source for span in origin.acoustic.spans))
        except Exception:
            self._input_error("raw_source_frame")
        self._input_context()
        previous=self._last
        if previous is not None and (frame.sequence!=previous.sequence+1 or frame.source_start!=previous.source_end
            or frame.source_token is not previous.source_token or frame.domain_token is not previous.domain_token
            or (frame.origin_token if frame.origin_token is not None else frame.origin)
                is not (previous.origin_token if previous.origin_token is not None else previous.origin)
            or scope!=self._physical_scope):
            self._input_error("raw_source_gap")
        self._physical_scope=scope
        if frame.asr_pcm.size!=frame.gate_pcm.size: self._input_error("raw_source_domain")
        start=self._input_samples; self._input_samples+=int(frame.asr_pcm.size)
        self._pending.append(_Pending(frame,start,self._input_samples)); self._last=frame
        with self._lock:
            reference=CaptureReference(_CAPTURE_REFERENCE_TOKEN,self._reference_key)
            self._captures[reference]=_CaptureFact(frame.sequence,frame.reader_context,frame.source_token,frame.domain_token)
            while len(self._captures)>256: self._captures.popitem(last=False)
            self._last_reference=reference
            if self._unit is not None: self._unit.observed_end_sequence=frame.sequence
        if len(self._pending)>128 or sum(p.end-p.start for p in self._pending)>2*self.config.max_frame_samples+WINDOW:
            self._input_error("raw_source_defer_bound")
        windows=self.raw.feed(frame.gate_pcm,context=frame.reader_context)
        native=self._native.accept_probabilities([w.probability for w in windows])
        actions=[]
        for window in windows:
            quiescent_context=(self._unit is None and (self._ready or self._quiescent_rollover)
                and not self._prefix)
            proof=self._proof.step(window,native["forced_mode"],self._compatible(window),quiescent_context)
            if proof.positive: self._last_positive=proof.end
            if proof.release:
                self._last_release=proof.end
                if not proof.invalid and not proof.forced and not self._proof.tainted:
                    self._last_clean_release=proof.end
            if proof.potential or proof.invalid or proof.forced: self._quiescent_rollover=False
            self._windows.append(proof)
            if proof.potential and self._unit is None:
                first=next((p for p in self._pending if p.start<window.end_sample and p.end>window.start_sample),None)
                if first is None: raise RawVadError("raw_source_onset_mapping")
                contexts=tuple(p.frame for p in self._pending if p.start<window.end_sample and p.end>window.start_sample)
                self._begin(first,contexts)  # observation BEFORE native Giga operations
            if self._unit is not None:
                self._unit.positive=self._unit.positive or proof.positive
                self._unit.released=self._unit.released or proof.release
                if proof.invalid: self._unit.eligible=False; self._unit.tainted=True
            while self._pending and self._pending[0].end<=window.end_sample:
                pending=self._pending.popleft(); actions.append(self._classify(pending))
                while self._windows and self._windows[0].end<=pending.end: self._windows.popleft()
        return tuple(actions)

    def cause_for_speech(self,clock):
        if type(clock) not in (int,float) or not math.isfinite(clock) or clock<0: return None
        with self._lock:
            matches=[u.cause for u in self._units if u.intent_at<=clock<math.nextafter(u.end_at,-math.inf)]
        return matches[0] if len(matches)==1 else None

    def cause_for_capture(self,reference):
        with self._lock:
            if (type(reference) is not CaptureReference or reference._owner is not self._reference_key
                or self._closing or self._failed): return None
            fact=self._captures.get(reference)
            if fact is None: return None
            units=[u for u in self._units if u.cause_sequence<=fact.sequence<=u.observed_end_sequence
                and fact.source_token is u.source_token and fact.domain_token is u.domain_token]
            return units[0].cause if len(units)==1 else None

    def cause_reader_for(self,cause,origin):
        with self._lock:
            units=[u for u in self._units if u.cause is cause and u.origin is origin]
            return units[0].reader if len(units)==1 else None

    def candidate_current(self,candidate):
        if type(candidate) is not CompletedStopCandidate: return False
        with self._lock: units=[u for u in self._units if u.cause is candidate.cause]
        if not (len(units)==1 and units[0].eligible and not units[0].tainted
            and units[0].closed and units[0].positive and units[0].released): return False
        unit=units[0]
        try:
            observed=(candidate.start_sequence,candidate.end_sequence,candidate.source_start,candidate.source_end,
                int(candidate.asr_pcm.size),int(candidate.gate_pcm.size),
                hashlib.sha256(candidate.asr_pcm.tobytes()).hexdigest(),hashlib.sha256(candidate.gate_pcm.tobytes()).hexdigest())
        except Exception: return False
        return (unit.closed_geometry==observed and candidate.sample_rate==RATE and candidate.gate_sample_rate==RATE
            and candidate.source_token is unit.source_token and candidate.domain_token is unit.domain_token
            and candidate.origin is unit.origin and candidate.boundary is StopBoundaryKind.VAD_END)

    def origin_bound(self,cause,origin):
        with self._lock:
            return any(u.cause is cause and u.origin is origin for u in self._units)

    def playback_origin_for(self,cause,origin):
        with self._lock:
            units=[u for u in self._units if u.cause is cause and u.origin is origin]
            if len(units)!=1 or not units[0].eligible or units[0].tainted: return None
            anchor=units[0].playback_anchor
            if (type(anchor) is not _PlaybackAnchor or not anchor.quiet_preroll
                or anchor.cause is not cause or anchor.original_origin is not origin
                or anchor.original_reader is not units[0].reader): return None
            return anchor.potential_origin

    def playback_context_for(self,cause,origin):
        captured=self.playback_origin_for(cause,origin)
        return None if captured is None else captured.context

    def constraints_for(self,cause,origin):
        with self._lock:
            units=[u for u in self._units if u.cause is cause and u.origin is origin]
            return units[0].constraints if len(units)==1 else None

    def reset(self,channel):
        self._owner_check(); self.raw.reset(); self.channel=channel
        self._native.reset(); self._proof.reset()
        self._pending.clear(); self._windows.clear(); self._idle.clear(); self._prefix.clear()
        self._input_samples=self._idle_samples=self._prefix_samples=0
        self._ready=False; self._quiet=0; self._quiet_samples=0; self._unit=None; self._units.clear()
        self._last=None; self._context=None; self._recent_quiet.clear(); self._prefix_overflow=None; self._quiescent_rollover=False
        self._action_key=object()
        self._next_action=self._next_claim=0
        self._last_positive=self._last_release=self._last_clean_release=None
        self._reference_key=object(); self._captures.clear(); self._last_reference=None

    def request_close(self): self._closing=True; self.raw.request_close()
    def close(self):
        self._closing=True
        clean=self.raw.close()
        if clean:
            self._pending.clear(); self._windows.clear(); self._idle.clear(); self._prefix.clear()
            self._units.clear(); self._unit=None; self._recent_quiet.clear(); self._last=None; self._prefix_overflow=None
            self._captures.clear(); self._last_reference=None
        return clean
    def fail(self): self._failed=True; self.request_close()
    def snapshot(self):
        return {"pending_frames":len(self._pending),"unclassified_samples":self.raw.snapshot()["carry_samples"],
            "ready":self._ready,"prefix_samples":self._prefix_samples,"failed":self._failed,
            "active_source":self._unit is not None,"closed":self.closed,
            "last_positive_window_end":self._last_positive,
            "last_natural_release_window_end":self._last_release,
            "last_clean_release_window_end":self._last_clean_release}


class RawStopCollector(StopBurstCollector):
    """Original full Giga rendering and PCM, with preobserved exact causes."""
    def __init__(self,*args,action_owner,**kwargs):
        if type(action_owner) is not RawStopProducer: raise ValueError("raw source action owner required")
        super().__init__(*args,**kwargs); self._unit=None; self._action_owner=action_owner

    def source_cause_for(self,frame):
        unit=self._unit
        return unit.cause if unit is not None and frame.origin is unit.origin else None

    def consume(self,action):
        self._check_owner()
        receipt=self._action_owner.claim_action(action)
        if receipt is None: raise RawSourceInputError("raw_source_action_binding")
        unit=action.unit
        if unit is None: return None
        if (not receipt.eligible or receipt.tainted or not unit.eligible or unit.tainted
            or receipt.cause is None or not self._observer.is_live(receipt.cause)):
            if self._unit is unit and self._stream is not None: self.invalidate("cause_stale")
            unit.preroll=()
            return None
        if self._unit is not unit:
            if self._stream is not None: self.invalidate("cause_stale")
            if self._uncertain: return None
            frames=[*receipt.preroll,action.frame]
            if self._observer.register_audio(self._channel,receipt.reader,receipt.sequence) is not receipt.cause:
                unit.eligible=False; return None
            self._unit=unit; self._frames=frames; self._samples=sum(f.asr_pcm.size for f in frames)
            self._cause=receipt.cause; self._quiet=0; unit.preroll=()
            if self._samples>self.config.max_samples or not self._source_live(frames[0]):
                unit.eligible=False; self.invalidate("overflow"); return None
            try:
                self._stream=self._decoder.new_stream()
                if self._stream is None: raise RawVadError("raw_source_stream")
            except BaseException:
                self._quarantine(); self._counts["construction_uncertain"]+=1; return None
            to_feed=frames
        else:
            self._frames.append(action.frame); self._samples+=int(action.frame.asr_pcm.size)
            to_feed=[action.frame]
        if self._samples>self.config.max_samples:
            unit.eligible=False; self.invalidate("overflow"); return None
        for frame in to_feed:
            try: observation=self._feed(frame)
            except BaseException:
                unit.eligible=False; self.invalidate("decode"); return None
            if observation is None: unit.eligible=False; return None
        self._quiet=self._quiet+1 if action.proof.quiet else 0
        if action.end:
            if self._quiet<3 or not receipt.positive or not receipt.released or not unit.positive or not unit.released:
                self.invalidate("invalid_source"); return None
            result=self._complete(StopBoundaryKind.VAD_END)
            self._idle.clear(); self._idle_samples=0
            return result
        return None
