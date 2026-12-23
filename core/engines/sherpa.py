from __future__ import annotations

import inspect
import json
import logging
import math
import os
import queue
import re
import sys
import threading
import time
import uuid
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Callable, Optional

import numpy as np
from always_on_agent.acoustic import (
    AcousticLineage,
    AcousticSource,
)
from always_on_agent.input_causes import InputObservationPort, SourceCause
from always_on_agent.speech_analyzer import exact_control_class

if TYPE_CHECKING:
    from always_on_agent.logical_turn import LogicalTurnBoundary
    from always_on_agent.logical_turn_shadow import LogicalTurnCompositionShadow

log = logging.getLogger("speaker.sherpa")


def _log_turn_detector_error(_error: Exception) -> None:
    """Preserve the live detector fallback traceback without per-block closures."""

    log.debug(
        "turn-completion detector failed; using acoustic endpoint",
        exc_info=True,
    )


def _logical_turn_shadow_boundary(
    endpoint_boundary,
    decision_basis,
    *,
    native_acoustic_endpoint: bool,
) -> Optional["LogicalTurnBoundary"]:
    """Map only closed endpoint evidence; return None instead of guessing."""

    from always_on_agent.logical_turn import LogicalTurnBoundary
    from ..endpointing import TurnDecisionBasis

    if (
        endpoint_boundary is not None and endpoint_boundary.hard_boundary
    ) or decision_basis is TurnDecisionBasis.MAX_WAIT:
        return LogicalTurnBoundary.HARD_LIMIT
    if endpoint_boundary is not None and endpoint_boundary.max_silence_backstop:
        return LogicalTurnBoundary.SILENCE_LIMIT
    if decision_basis is TurnDecisionBasis.SEMANTIC_EARLY:
        return LogicalTurnBoundary.SEMANTIC_COMPLETE
    if native_acoustic_endpoint:
        return LogicalTurnBoundary.NATIVE_FINAL
    return None


# How long a just-played block may keep the barge watch armed while the next
# queued sentence is still waiting for its own first audio. Past this, a stale
# playback-level EWMA is not evidence of an audible tail.
_BARGE_TAIL_FRESH_SEC = 0.30
# Fix 5b self-sizing playback FIFO: growth factor on a starved reply, decay factor
# on a clean one, and the UX latency CEILING the buffer may grow to. These are
# bounds (a control-loop rate + a max-added-latency ceiling), NOT per-machine
# operating values -- the operating depth is measured from this box's underruns.
_FIFO_GROW = 1.5
_FIFO_DECAY = 0.9
_FIFO_SEC_MAX = 4.0
# A healthy PortAudio stop()+close() may take several callback periods. Keep the
# engine wait realistic but finite; a tracked helper retains ownership past it.
_INPUT_TEARDOWN_TIMEOUT_SEC = 1.0
_CAPTURE_FORCE_JOIN_TIMEOUT_SEC = 1.0
# One KWS or duck-confirm feed cannot authorize unbounded native decoder work.
# The final readiness probe distinguishes an exactly-full, successfully drained
# budget from a stream that still asks for a 65th decode call.
_MAX_NATIVE_DECODE_STEPS_PER_FEED = 64
# Retained PCM bytes stay bounded by the config-derived speaker window. Bound
# the independent Python-object cost as well: the committed default needs only
# twenty normal capture blocks, while pathological tiny feeds retain at most
# the newest 256 chunks and make older timestamp evidence unavailable.
_MAX_KWS_PCM_LEDGER_CHUNKS = 256
_KWS_TOKEN_FRAME_MS = 40
_KWS_SPEAKER_INFERENCE_TIMEOUT_SEC = 0.050


class _NativeDecodeStepLimitExceeded(RuntimeError):
    """One native streaming feed remained ready past its decode-step budget."""


class _BargeConfirmContinuityFault(RuntimeError):
    """A structural confirm fault requires all decode roles to rotate."""


class _CaptureBlockRejected(RuntimeError):
    """A malformed capture block must not reach another streaming consumer."""


@dataclass(frozen=True, slots=True)
class _BargeConfirmWorkLimits:
    """Finite, indexable work authorized by one confirm window."""

    sample_rate: int
    window_sec: float
    retry_suppress_sec: float
    duck_gain: float
    deadline: float
    feed_samples: int
    domain_samples: int
    invocations: int


class _KwsFeedRoute(str, Enum):
    """Exact echo-safety route under which KWS PCM was submitted."""

    IDLE = "idle"
    IN_APP_AEC = "in_app_aec"
    VERIFIED_OS_ECHO = "verified_os_echo"


@dataclass(frozen=True, slots=True)
class _KwsSpeakerAuthority:
    """Reader-time compatible/warm speaker gate generation."""

    gate: object = field(repr=False, compare=False)
    gate_authority: object = field(repr=False)
    policy: "_KwsSpeakerPolicy"
    gate_incarnation: int
    warm_generation: int


@dataclass(frozen=True, slots=True)
class _KwsSpeakerPolicy:
    """Exact effective config policy used by an ambiguous KWS receipt."""

    sample_rate: int
    min_sec: float
    window_sec: float
    accept_threshold: float
    reject_threshold: float


@dataclass(frozen=True, slots=True)
class _KwsPcmChunk:
    """One exact submitted KWS sample interval."""

    start: int
    end: int
    pcm: np.ndarray = field(repr=False, compare=False)


@dataclass(slots=True)
class _KwsPcmLedger:
    """Capture-owner continuity ledger for one fresh native KWS stream."""

    scope: Optional["_KwsControlAuthority"] = None
    chunks: deque = field(default_factory=deque)
    retained_start: int = 0
    submitted_end: int = 0
    last_capture_sequence: Optional[int] = None
    last_source_sample_end: Optional[int] = None


class _SpeakerPcmStatus(str, Enum):
    """Closed result of one explicit-PCM speaker comparison."""

    ACCEPT = "accept"
    REJECT = "reject"
    DEFER = "defer"
    UNAVAILABLE = "unavailable"
    COLD = "cold"
    INSUFFICIENT = "insufficient"
    BUSY = "busy"
    STALE = "stale"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class _SpeakerPcmDecision:
    """Side-effect-free decision for one caller-owned PCM region."""

    status: _SpeakerPcmStatus
    identity_pcm: Optional[np.ndarray] = field(default=None, repr=False, compare=False)
    similarity: Optional[float] = None
    threshold: Optional[float] = None
    reject_threshold: Optional[float] = None
    raw_samples: int = 0
    voiced_samples: int = 0
    authority: object = field(default=None, repr=False, compare=False)


def _drain_native_ready_bounded(recognizer, stream) -> int:
    """Drain one accepted feed, or fail before a 65th native decode call.

    This bounds Python/native call count, not the wall time of any individual
    extension call.  Exactly 64 ready decodes followed by not-ready is valid.
    """

    for step in range(_MAX_NATIVE_DECODE_STEPS_PER_FEED):
        if not recognizer.is_ready(stream):
            return step
        recognizer.decode_stream(stream)
    if recognizer.is_ready(stream):
        raise _NativeDecodeStepLimitExceeded(
            "native streaming decoder exceeded the per-feed step limit"
        )
    return _MAX_NATIVE_DECODE_STEPS_PER_FEED


def _checked_ceil_size(value: float) -> Optional[int]:
    """Return a non-negative ``ceil(value)`` representable as ``Py_ssize_t``."""

    if not math.isfinite(value) or value < 0.0:
        return None
    result = math.ceil(value)
    if result < 0 or result > sys.maxsize:
        return None
    return result


# Startup calibration must measure stationary room tone, not the stream-open
# impulse observed in live run 20260711-144211 (peak 0.818 over a 0.0049-RMS
# ambient estimate).  The absolute guard keeps harmless low-level ADC ticks from
# adding startup latency; the crest-ratio guard distinguishes an impulse from a
# genuinely loud but stationary room.  These are detector bounds, not a
# per-device operating point -- a suspicious window is remeasured, never clamped.
_INPUT_CAL_TRANSIENT_MIN_PEAK = 0.10
_INPUT_CAL_TRANSIENT_CREST_RATIO = 20.0


class SherpaExecutionPurpose(str, Enum):
    """Closed construction purpose for the local Sherpa media engine."""

    FULL_ASSISTANT = "full_assistant"
    STT_CAPTURE_ONLY = "stt_capture_only"


@dataclass(frozen=True)
class _ConfirmedBargeHandoff:
    """Capture-generation-bound PCM already decoded in a confirm window."""

    primary: tuple[np.ndarray, ...]
    alternate: tuple[np.ndarray, ...]
    speech_at: float
    speech_end_at: float
    expires_at: float
    capture_generation: int
    input_cause: SourceCause | None = field(default=None,repr=False)
    input_cause_bound: bool = False


@dataclass(frozen=True)
class _ConfirmedBargeClaim:
    """Generation-bound ownership of one irreversible confirmed barge."""

    origin_speak_generation: int
    origin_playback_generation: int
    claimed_speak_generation: int


@dataclass(frozen=True, slots=True)
class _KwsControlAuthority:
    """Reader-captured authority that one KWS result must still own."""

    capture_epoch: int
    capture_generation: int
    capture_sequence: int
    source_generation: int
    source_device: object = field(repr=False, compare=False)
    source_sample_rate_hz: int
    source_sample_count: int
    source_sample_start: int
    source_sample_end: int
    source_domain: object = field(repr=False, compare=False)
    kws_sample_rate_hz: int
    authority_source_generation: int
    authority_source_device: object = field(repr=False, compare=False)
    os_echo_route_verified: bool
    route: _KwsFeedRoute
    route_owner: object = field(repr=False, compare=False)
    speaker_authority_available: bool
    speaker_authority: Optional[_KwsSpeakerAuthority] = field(
        repr=False,
        compare=False,
    )
    speaking: bool
    speak_generation: int
    playback_generation: int


@dataclass(frozen=True, slots=True)
class _PlaybackKwsClaim:
    """Short-lived barrier around one generation-current KWS callback."""

    authority: _KwsControlAuthority
    stop_only: bool


@dataclass(frozen=True)
class _FinalWorkItem:
    """One immutable endpoint handoff to the final-ASR worker."""

    seg: object = field(repr=False)
    raw_final: str = field(repr=False)
    speech_end_ts: Optional[float]
    asr_seg: object = field(default=None, repr=False)
    speech_sec: Optional[float] = None
    offline_recovery_authorized: bool = False
    owner_lineage_intact: bool = True
    acoustic: Optional[AcousticLineage] = None
    revision: int = 0
    input_cause: SourceCause | None = field(default=None, repr=False)


def _owned_final_pcm(value) -> Optional[np.ndarray]:
    """Return one immutable float32 copy owned by an async-final handoff."""

    if value is None:
        return None
    owned = np.array(value, dtype="float32", order="C", copy=True)
    owned.shape = (owned.size,)
    owned.setflags(write=False)
    return owned


def _calibration_has_suspicious_transient(calibration: dict) -> bool:
    """Return whether a calibration window has a non-stationary crest.

    This is deliberately a *suspicion* signal.  The initial live evidence did
    not retain calibration PCM, and its later heartbeat is post-denoiser while
    calibration is pre-denoiser, so it cannot prove that the measured ambient
    was inflated.  A complete second measurement decides the operating floor.
    """
    try:
        ambient = float(calibration["ambient_rms"])
        peak = float(calibration["peak"])
    except (KeyError, TypeError, ValueError):
        return True
    if not math.isfinite(ambient) or not math.isfinite(peak):
        return True
    if peak < _INPUT_CAL_TRANSIENT_MIN_PEAK:
        return False
    if ambient <= 0.0:
        return True
    return peak / ambient >= _INPUT_CAL_TRANSIENT_CREST_RATIO


def _tts_generate_rejects_callback(generate: Callable[..., object]) -> bool:
    """Prove a callback-less API before entering synthesis; never probe by retry.

    Native bindings can have an opaque signature. Treat those as callback-capable
    (the pinned Sherpa API is) and let their errors propagate. A TypeError raised
    inside inference, DSP or the sink is not evidence of an unsupported keyword.
    No callable/signature is retained after this check.
    """
    try:
        signature = inspect.signature(generate, follow_wrapped=False)
    except (TypeError, ValueError):
        return False
    try:
        signature.bind("", sid=0, speed=1.0, callback=None)
    except TypeError:
        try:
            signature.bind("", sid=0, speed=1.0)
        except TypeError:
            return False  # another required/invalid argument is not a fallback
        return True
    return False


def _auto_threads() -> int:
    """Sensible CPU thread count for one ONNX model on a laptop.

    STT/TTS run on the CPU (the GPU is reserved for the LLM), so we use about
    half the logical cores, clamped to 2..4 -- sherpa-onnx rarely benefits from
    more, and we leave headroom for the capture loop and the rest of the system.
    """
    cores = os.cpu_count() or 4
    return max(2, min(4, cores // 2))


def _validate_semantic_hold_reset_config(config: "SherpaConfig") -> None:
    """Validate the opt-in side effect before endpoint policy construction."""

    enabled = getattr(config, "endpoint_reset_on_semantic_hold", False)
    if not isinstance(enabled, bool):
        raise TypeError("endpoint_reset_on_semantic_hold must be a boolean")
    if not enabled:
        return
    if not isinstance(config.endpoint_enabled, bool) or not config.endpoint_enabled:
        raise ValueError(
            "endpoint_reset_on_semantic_hold requires endpoint_enabled=true"
        )
    for name in (
        "endpoint_max_silence_sec",
        "asr_rule3_min_utterance_length",
    ):
        value = getattr(config, name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError(f"{name} must be finite and positive")


from ..asr_text import DEFAULT_SHORT_CLIP_SEC, agreement_guard, restore_casing
from ..asr_verifier import (
    AsrConsensusOutcome, corroborated_primary, verify_asr_consensus,
)
from ..contract import is_stop_command, normalize_command
from ..kws_contract import (
    KwsPhraseBinding,
    collapsed_label_surfaces,
    load_kws_phrase_bindings,
    resolve_kws_stop_binding,
)
from ..audio_frontend import (
    CLEAN_CAPTURE_RATES,
    AudioResampler,
    DCBlocker,
    InputAGC,
    StreamingLowpass,
    apply_gain_soft_limit,
    audio_quality_metrics,
    compute_input_calibration,
    declick,
    lowpass_soft,
    normalize_rms,
    output_leveler,
    rms_of,
)
from ..engine import (
    AcousticSignal,
    CommandDetection,
    FinalTranscript,
    NO_PLAYBACK_CAPABILITIES,
    AudioEngine,
    EngineCallbacks,
    OwnerVerification,
    OutputState,
    PlaybackCapabilities,
    PlaybackOutcome,
    PlaybackReceipt,
    PartialTranscript,
    SpeechStyle,
    TrackedSpeech,
    TranscriptAbort,
    TranscriptAbortReason,
)
from ..media_session import (
    CaptureBlockContext,
    CaptureControlLane,
    CaptureGap,
    CaptureGapReason,
    CaptureMediaSession,
    CaptureStamp,
    CapturedBlock,
)
from ..metrics import BARGE_IN_STOP, SPEECH_END, TTS_FIRST_AUDIO
from ..realtime_media_stage import CaptureScope, RealtimeMediaStage
from ..tts_markup import (
    parse_tts_markup,
    prepare_speech_style,
    resolve_tts_params,
    style_to_directives,
)
from ._asr_segment import ASRSegment
from ._acoustic_turn import AcousticTurnTracker
from ._speech_evidence import (
    PreGainCaptureDomain,
    SpeechEvidenceDisposition,
    SpeechEvidenceProfile,
    SpeechEvidenceSnapshot,
    build_speech_evidence_profile,
)
from ._sherpa_streaming_decode import SherpaStreamingDecodeSession
from ._sherpa_streaming_decode_owner import (
    DecodeLossReason,
    DecodeOwnerState,
    DecodeStreamRole,
    SherpaStreamingDecodeOwner,
)
from ._endpoint_lease import (  # noqa: E402
    require_endpoint_models_retired,
    retire_endpoint_models,
)
from ._kws_speaker_inference_owner import (  # noqa: E402
    KwsSpeakerInferenceOutcome,
    KwsSpeakerInferenceOwner,
    KwsSpeakerInferenceResult,
    current_kws_speaker_inference_owner,
    guard_kws_speaker_inference_mutation,
    require_kws_speaker_inference_idle,
    try_claim_kws_speaker_inference_owner,
)
from ._denoiser import build_denoiser
from ._output_cleanup import OutputCleanupOwner
from ._aec import (
    AecDelayCalibrator,
    FarEndRing,
    PlaybackFIFO,
    PlaybackFIFOEvent,
    build_aec,
)
from ._sherpa_models import (
    build_keyword_spotter,
    build_final_recognizer,
    build_final_verifier,
    build_punctuation,
    build_recognizer,
    build_tts,
    build_vad,
    create_recognizer_stream,
    stop_recipe_refusal,
)
from .speaker_gate import (
    SpeakerGate,
    SpeakerGateAuthority,
    SpeakerSimilarityBatchReceipt,
    loudness_admits,
    passes_output_margin,
    resolve_speaker_identity_activation,
    rms,
    sherpa_speaker_gate,
    trim_to_voiced_region,
)
from ._dtd import AdaptiveDTD, BargeSustain
from .echo_coherence import EchoCoherenceDetector


# Owner-corpus evidence for a real short interrupt whose streaming transcript
# and SenseVoice final disagree.  Keep this exact and data-backed: the generic
# agreement guard must remain fail-closed for every unlisted rewrite.
_ATTESTED_SHORT_INTERRUPT_REPAIRS = frozenset(
    {
        (("castle", "death"), ("cancel", "that")),
    }
)

# Owner-corpus evidence for a normal-duration stop phrase. Unlike the short
# repair above, this is admitted only when independently owned speech timing is
# inside the evidence window below. That preserves the short-echo guard while
# recovering the exact streaming regression confirmed by SenseVoice.
_ATTESTED_LONG_INTERRUPT_REPAIRS = frozenset(
    {
        (("don", "t", "play", "speak"), ("stop", "speaking")),
    }
)

# The owner corpus labels 1.9 s of command speech; live VAD measured 1.5 s.
# Admit one capture block (0.1 s) of timing tolerance around those observations,
# never the unbounded remainder of the generic "not short" duration class.
_ATTESTED_LONG_INTERRUPT_MIN_SEC = 1.4
_ATTESTED_LONG_INTERRUPT_MAX_SEC = 2.0

# Owner-attested playback-time ASR repair from live run 20260711-154451. Keep
# this exact: arbitrary short phrases ending in STOP include ordinary nouns and
# negations, and must never acquire canonical control semantics.
_ATTESTED_WORD_CUT_STOP_REPAIRS = frozenset({("of", "he", "stop")})


class _WordCutStopKind(Enum):
    NONE = "none"
    EXACT = "exact"
    ATTESTED_REPAIR = "attested_repair"


@dataclass(frozen=True)
class _WordCutStopDecision:
    """Typed fusion of lexical STOP evidence and current-TTS ambiguity."""

    kind: _WordCutStopKind
    reads_like_own_speech: bool

    @property
    def requested(self) -> bool:
        return self.kind is not _WordCutStopKind.NONE

    @property
    def needs_speaker(self) -> bool:
        # ADR-0042's own-TTS ambiguity guard is independent of the optional
        # multi-voice filter used for generic word-cut. A novel exact control is
        # enrollment-free; a control that resembles current/recent TTS is not.
        return self.requested and self.reads_like_own_speech


@dataclass(frozen=True)
class _FinalSpeakerDecision:
    admitted: bool
    verification: OwnerVerification


class FinalTranscriptSource(str, Enum):
    """PII-free route that supplied the selected final hypothesis."""

    NONE = "none"
    STREAMING = "streaming"
    OFFLINE = "offline"
    VERIFIER_CONSENSUS = "verifier_consensus"
    CORROBORATED_PRIMARY = "corroborated_primary"
    ESTABLISHED_OVERRIDE = "established_override"


@dataclass(frozen=True)
class FinalTranscriptDecision:
    """In-memory evidence for one production final-selection decision.

    The raw recognizer hypotheses are intentionally excluded from ``repr`` so
    diagnostics can inspect this object without making transcript text part of
    an exception, assertion, or routine debug representation.  Callers remain
    responsible for keeping the fields private and reducing them to aggregate
    metrics before persistence.
    """

    streaming_raw: str = field(repr=False)
    offline_raw: Optional[str] = field(repr=False)
    selected: str = field(repr=False)
    offline_outcome: str
    selected_source: FinalTranscriptSource
    verifier_raw: Optional[str] = field(default=None, repr=False)
    verifier_outcome: str = "unavailable"
    verifier_support: int = 0
    verifier_changed: bool = False


def _direct_live_rendering_key(text: str) -> str:
    """Return only the rendering equivalence safe for exact action grammars.

    The reminder/app parsers consume raw text with case-insensitive keywords,
    surrounding ordinary spaces, and one optional trailing sentence
    terminator. Broader
    Unicode or punctuation folding can turn a non-command into an exact
    command (for example ``op\N{LATIN SMALL LETTER E WITH ACUTE}n`` ->
    ``open``), so it must not preserve direct-live authority.
    """

    rendered = str(text)
    if any(char.isspace() and char != " " for char in rendered):
        # Preserve unusual whitespace exactly. Some action-regex message spans
        # reject newlines even though a generic whitespace fold accepts them.
        return rendered.lower()
    # Preserve internal spacing exactly: the reminder grammar accepts a single
    # separator inside compound numbers, so collapsing ``twenty  one`` would
    # manufacture a valid mutation from an invalid raw phrase.
    rendered = rendered.strip(" ")
    if rendered.endswith((".", "!", "?")):
        rendered = rendered[:-1].rstrip(" ")
    return rendered.lower()


def _attested_repair_words(text: str) -> tuple[str, ...]:
    """Case-folded Unicode alphanumeric words; punctuation is insignificant."""
    words: list[str] = []
    current: list[str] = []
    for char in text.casefold():
        if char.isalnum():
            current.append(char)
        elif current:
            words.append("".join(current))
            current.clear()
    if current:
        words.append("".join(current))
    return tuple(words)


def _attested_interrupt_repair(
    streaming_final: str,
    second_pass: str,
    guarded_final: str,
    *,
    backend: str,
    speech_sec: Optional[float],
    short_sec: float = DEFAULT_SHORT_CLIP_SEC,
) -> str:
    """Admit an exact owner-attested repair after the generic guard rejects it.

    Each pair is bound to its attested timing class. Timing must be explicitly
    owned by the live segment (VAD observation or confirmed word-cut PCM); array
    duration is deliberately insufficient because it includes unverified
    pre-roll and tail.
    """
    if guarded_final != streaming_final or backend != "sense_voice":
        return guarded_final
    return (
        second_pass
        if _attested_interrupt_pair_allowed(
            streaming_final,
            second_pass,
            speech_sec=speech_sec,
            short_sec=short_sec,
        )
        else guarded_final
    )


def _attested_interrupt_pair_allowed(
    streaming_final: str,
    second_pass: str,
    *,
    speech_sec: Optional[float],
    short_sec: float = DEFAULT_SHORT_CLIP_SEC,
) -> bool:
    """Whether an exact transcript pair and owned duration match retained proof."""
    if speech_sec is None:
        return False
    try:
        duration = float(speech_sec)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(duration) or duration <= 0.0:
        return False

    # Compare complete word sequences.  Unlike command normalization, retain
    # every Unicode alphanumeric token so unlisted multilingual/digit content
    # cannot disappear into an otherwise allowlisted pair; only casing and
    # punctuation are ignored.
    pair = tuple(
        _attested_repair_words(text) for text in (streaming_final, second_pass)
    )
    if duration < short_sec:
        return pair in _ATTESTED_SHORT_INTERRUPT_REPAIRS
    if not (
        _ATTESTED_LONG_INTERRUPT_MIN_SEC <= duration <= _ATTESTED_LONG_INTERRUPT_MAX_SEC
    ):
        return False
    return pair in _ATTESTED_LONG_INTERRUPT_REPAIRS


def _independent_attested_control_repair(
    *,
    backend: str,
    verifier_backend: str,
    streaming_final: str,
    offline_text: str,
    verifier_text: str,
    speech_sec: Optional[float],
) -> Optional[str]:
    """Admit one retained control repair only after two exact model votes.

    SenseVoice keeps its historical single-model attested exception above. The
    NeMo path is newer and therefore stricter: its offline rendering and the
    independent Faster-Whisper verifier must have identical complete words and
    the same controller-owned meaning before the retained transcript/duration
    pair may cross the ordinary control-change fence. Other verifier families
    do not inherit that retained exception merely by returning the same text.
    """
    if (backend, verifier_backend) != ("nemo_transducer", "faster_whisper"):
        return None
    if _attested_repair_words(offline_text) != _attested_repair_words(verifier_text):
        return None
    control = exact_control_class(offline_text)
    if control is None or control != exact_control_class(verifier_text):
        return None
    if not _attested_interrupt_pair_allowed(
        streaming_final,
        offline_text,
        speech_sec=speech_sec,
    ):
        return None
    return offline_text


def _postprocess_final_text(
    config,
    punctuation,
    text: str,
    *,
    log_exceptions: bool = True,
    is_current: Optional[Callable[[], bool]] = None,
) -> str:
    """Apply the production punctuation/casing policy to one raw final.

    Kept transport-independent so the recorded FileReplay engine and the live
    sounddevice engine cannot silently disagree about the text sent to the
    runtime.
    """
    _check_final_asr_current(is_current)
    result = text
    if punctuation is not None:
        try:
            result = punctuation.add_punctuation(result)
            _check_final_asr_current(is_current)
        except _FinalAsrCancelled:
            raise
        except Exception:  # noqa: BLE001 - never let post-proc lose a turn
            _check_final_asr_current(is_current)
            if log_exceptions:
                log.exception("punctuation model failed; using raw text")
            result = text
    if config.asr_restore_casing:
        # Force lowercasing-first when a punctuation model already added
        # terminators (its output may stay all-caps from the source model).
        result = restore_casing(result, force=punctuation is not None)
    return result


class _FinalAsrCancelled(Exception):
    """Exact final work was revoked; no model error or fallback is implied."""


def _check_final_asr_current(is_current: Optional[Callable[[], bool]]) -> None:
    if is_current is not None and not is_current():
        raise _FinalAsrCancelled


def _resolve_final_transcript(
    config,
    final_recognizer,
    punctuation,
    seg,
    raw_final: str,
    *,
    final_verifier=None,
    speech_sec: Optional[float] = None,
    segment_sample_rate: Optional[int] = None,
    allow_empty_streaming: bool = False,
    attested_repair: Optional[Callable[..., str]] = None,
    log_exceptions: bool = True,
    is_current: Optional[Callable[[], bool]] = None,
) -> FinalTranscriptDecision:
    """Resolve the established final, then apply exact acoustic consensus.

    The current streaming/offline selection is computed first and remains the
    baseline on verifier unavailability, error, or lack of an independent
    quorum. The explicit CPU Qwen path additionally admits its whole original
    rendering when every changed span has an exact independent verifier vote;
    controls, deletions, ambiguity and empty sources cannot use that fallback.
    A decoded-empty pair may veto only a one-word, non-control
    streaming-only hypothesis. The verifier sees the exact same endpoint-owned
    PCM as the offline recognizer. An empty streaming hypothesis remains
    fail-closed unless its caller separately authorized offline recovery.

    An optional exact-work predicate fences each model boundary. Revocation
    unwinds without fallback or verifier-health changes; an entered native call
    still owns its resources until it returns. Recorded/default helper callers
    omit the predicate and retain the established selection path.
    """
    _check_final_asr_current(is_current)
    offline_raw: Optional[str] = None
    offline_outcome = "unavailable"
    offline_text: Optional[str] = None
    streaming_final = _postprocess_final_text(
        config,
        punctuation,
        raw_final,
        log_exceptions=log_exceptions,
        is_current=is_current,
    )
    _check_final_asr_current(is_current)
    baseline_selected = streaming_final
    # Parakeet is an independent acoustic vote, not a new single-model
    # fallback. Keep the established streaming rendering until exact verifier
    # quorum (or the narrow attested-control exception) selects NeMo text.
    # Legacy SenseVoice/Whisper second-pass behavior remains unchanged.
    offline_requires_quorum = (
        str(getattr(config, "asr_final_backend", "") or "").strip().lower()
        in {"nemo_transducer", "qwen_cpu"}
    )

    segment_samples = None
    decode_sample_rate = int(segment_sample_rate or config.sample_rate)
    observed_sec = 0.0
    if seg is not None:
        segment_samples = np.asarray(seg, dtype="float32")
        observed_sec = (
            float(speech_sec)
            if speech_sec is not None
            else int(segment_samples.size) / decode_sample_rate
        )

    if final_recognizer is not None and seg is not None:
        offline_outcome = "skipped"
        if observed_sec >= float(config.asr_final_min_sec):
            offline_outcome = "error"
            try:
                _check_final_asr_current(is_current)
                stream = final_recognizer.create_stream()
                _check_final_asr_current(is_current)
                stream.accept_waveform(
                    decode_sample_rate,
                    segment_samples,
                )
                _check_final_asr_current(is_current)
                final_recognizer.decode_stream(stream)
                _check_final_asr_current(is_current)
                offline_raw = stream.result.text or ""
                offline_text = offline_raw.strip()
                offline_outcome = "decoded" if offline_text else "empty"
                if offline_text and not offline_requires_quorum:
                    if not streaming_final.strip():
                        # An offline recognizer may recover a final only when
                        # the caller has separately authorized that recovery.
                        # Default callers fail closed: second-pass text must
                        # never manufacture a turn (especially a STOP) from an
                        # empty streaming result.
                        baseline_selected = (
                            offline_text if allow_empty_streaming else streaming_final
                        )
                    else:
                        guarded_final = agreement_guard(
                            streaming_final,
                            offline_text,
                            segment_sec=observed_sec,
                        )
                        if attested_repair is None:
                            baseline_selected = guarded_final
                        else:
                            baseline_selected = attested_repair(
                                streaming_final,
                                offline_text,
                                guarded_final,
                                backend=config.asr_final_backend,
                                speech_sec=speech_sec,
                            )
            except _FinalAsrCancelled:
                raise
            except Exception:  # noqa: BLE001 - use the streaming final
                _check_final_asr_current(is_current)
                if log_exceptions:
                    log.debug(
                        "second-pass recognizer failed; using streaming final",
                        exc_info=True,
                    )

    verifier_raw: Optional[str] = None
    verifier_outcome = "unavailable"
    verifier_support = 0
    verifier_changed = False
    selected = baseline_selected
    if final_verifier is not None and segment_samples is not None:
        verifier_outcome = "skipped"
        if observed_sec >= float(config.asr_final_min_sec):
            verifier_outcome = "error"
            try:
                _check_final_asr_current(is_current)
                verifier_result = final_verifier.transcribe(
                    segment_samples,
                    decode_sample_rate,
                )
                _check_final_asr_current(is_current)
                verifier_raw = verifier_result.text or ""
                verifier_text = verifier_raw.strip()
                if verifier_text:
                    consensus = verify_asr_consensus(
                        baseline_selected=baseline_selected,
                        streaming=streaming_final,
                        offline=offline_text or None,
                        verifier=verifier_text,
                    )
                    verifier_outcome = consensus.outcome.value
                    verifier_support = consensus.support
                    attested_control = None
                    if consensus.outcome is AsrConsensusOutcome.CONTROL_GUARD:
                        attested_control = _independent_attested_control_repair(
                            backend=config.asr_final_backend,
                            verifier_backend=str(
                                getattr(config, "asr_final_verifier_backend", "") or ""
                            ).strip().lower(),
                            streaming_final=streaming_final,
                            offline_text=offline_text or "",
                            verifier_text=verifier_text,
                            speech_sec=speech_sec,
                        )
                    if attested_control is not None:
                        verifier_outcome = "attested_control"
                        verifier_support = 2
                        selected = attested_control
                        verifier_changed = attested_control != baseline_selected
                    elif (
                        consensus.changed
                        and not streaming_final.strip()
                        and not allow_empty_streaming
                    ):
                        # Preserve the pre-existing rule that an empty streaming
                        # hypothesis cannot become a turn without explicit,
                        # separately attested recovery authority.
                        verifier_outcome = "empty_streaming_guard"
                    else:
                        selected = consensus.chosen
                        verifier_changed = consensus.changed
                        if (
                            consensus.outcome in {
                                AsrConsensusOutcome.TIE,
                                AsrConsensusOutcome.NO_QUORUM,
                            }
                            and config.asr_final_backend == "qwen_cpu"
                            and getattr(config, "asr_final_verifier_backend", "")
                            in {"sense_voice", "parakeet_tdt_cpu"}
                            and offline_text
                        ):
                            primary = corroborated_primary(
                                streaming=streaming_final,
                                primary=offline_text,
                                verifier=verifier_text,
                            )
                            _check_final_asr_current(is_current)
                            if primary is not None:
                                selected = primary
                                verifier_outcome = "corroborated_primary"
                                verifier_support = 2
                                verifier_changed = primary != baseline_selected
                else:
                    verifier_outcome = "empty"
                    if offline_raw is not None and not offline_text:
                        empty_consensus = verify_asr_consensus(
                            baseline_selected=baseline_selected,
                            streaming=streaming_final,
                            offline=offline_raw,
                            verifier=verifier_text,
                        )
                        if empty_consensus.outcome in {
                            AsrConsensusOutcome.EMPTY_VETO,
                            AsrConsensusOutcome.CONTROL_GUARD,
                        }:
                            verifier_outcome = empty_consensus.outcome.value
                            verifier_support = empty_consensus.support
                            selected = empty_consensus.chosen
                            verifier_changed = empty_consensus.changed
            except _FinalAsrCancelled:
                raise
            except Exception:  # noqa: BLE001 - preserve the established baseline
                _check_final_asr_current(is_current)
                if log_exceptions:
                    log.debug(
                        "final verifier failed; using established ASR final",
                        exc_info=True,
                    )

    _check_final_asr_current(is_current)
    if not selected.strip():
        selected_source = FinalTranscriptSource.NONE
    elif verifier_outcome == "corroborated_primary":
        selected_source = FinalTranscriptSource.CORROBORATED_PRIMARY
    elif verifier_changed:
        selected_source = FinalTranscriptSource.VERIFIER_CONSENSUS
    elif (
        offline_text
        and selected.strip() == offline_text.strip()
        and selected.strip() != streaming_final.strip()
    ):
        selected_source = FinalTranscriptSource.OFFLINE
    else:
        selected_source = FinalTranscriptSource.STREAMING

    return FinalTranscriptDecision(
        streaming_raw=raw_final,
        offline_raw=offline_raw,
        selected=selected,
        offline_outcome=offline_outcome,
        selected_source=selected_source,
        verifier_raw=verifier_raw,
        verifier_outcome=verifier_outcome,
        verifier_support=verifier_support,
        verifier_changed=verifier_changed,
    )


def _transcribe_final_text(
    config,
    final_recognizer,
    punctuation,
    seg,
    raw_final: str,
    *,
    final_verifier=None,
    speech_sec: Optional[float] = None,
    segment_sample_rate: Optional[int] = None,
    allow_empty_streaming: bool = False,
    attested_repair: Optional[Callable[..., str]] = None,
    log_exceptions: bool = True,
) -> str:
    """Resolve the LLM-facing final with the production two-pass policy."""
    return _resolve_final_transcript(
        config,
        final_recognizer,
        punctuation,
        seg,
        raw_final,
        final_verifier=final_verifier,
        speech_sec=speech_sec,
        segment_sample_rate=segment_sample_rate,
        allow_empty_streaming=allow_empty_streaming,
        attested_repair=attested_repair,
        log_exceptions=log_exceptions,
    ).selected


# Production audio engine built on sherpa-onnx (k2-fsa) + sounddevice.
#
# sherpa-onnx is the cross-platform, on-device replacement for the hand-rolled
# utils/audio.py: it provides VAD, streaming ASR, endpointing, TTS, and speaker
# ID from ONNX models on Linux/Windows/macOS/Android/iOS. We import it (and
# sounddevice) lazily so the rest of the runtime and the test suite work in
# environments without the native deps or a sound card.
#
# NOTE on echo / self-barge-in: sherpa-onnx itself does not do acoustic echo
# cancellation, so this engine adds its own optional AEC front-end (core/engines/
# _aec.py, OFF by default via sherpa.aec_enabled) -- a NumPy adaptive filter that
# subtracts the played TTS (far-end, teed from the playback thread into a ring and
# read at the current operating delay, seeded by sherpa.aec_ref_delay_ms until an
# accepted auto-delay estimate) from the mic block before any consumer. Barge-in
# must work on the OPEN laptop speaker (no headphones -- HARD REQUIREMENT). The
# PRIMARY trigger is scale-invariant reference COHERENCE on the RAW pre-AEC mic
# (sees the user, volume-independent); the level gates (residual-floor / output-
# margin) are a fallback only for when coherence can't decide. AEC still cleans the
# block for ASR. The gate hook is `_looks_like_user`.


def _capture_attempts(
    in_dev,
    *,
    preferred_sr: int,
    dev_sr_in: int,
    pinned_sr: int = 0,
    clean_rates=(48000, 32000, 96000),
    supports=lambda device, rate: True,
):
    """Ordered list of mic-open attempts for the recovering input stream.

    ``supports(device, rate) -> bool`` probes whether a rate is accepted (wraps
    ``sd.check_input_settings``; injectable for tests).

    When ``pinned_sr > 0`` the mic is opened at EXACTLY that rate on the preferred
    device and no other rate is probed first -- every extra open/negotiate is a
    chance to reconfigure (and, on some USB mics like the AT2020USB-X, re-mute) the
    device. Otherwise the auto ladder is: preferred (16 kHz) -> a clean
    integer-ratio rate the device supports (48000 -> 16000 is an exact /3
    decimation) -> the device native rate. Both modes end with system-default
    backstops so a mid-session reopen can still recover.
    """
    from ._recovering_input import OpenAttempt

    attempts: list = []
    if pinned_sr > 0:
        attempts.append(OpenAttempt(device=in_dev, samplerate=pinned_sr))
        if dev_sr_in and dev_sr_in != pinned_sr:
            attempts.append(OpenAttempt(device=in_dev, samplerate=dev_sr_in))
    else:
        # preferred device at preferred rate (16 kHz; many laptop mics reject it)
        attempts.append(OpenAttempt(device=in_dev, samplerate=preferred_sr))
        # a CLEAN integer-ratio capture rate it actually supports, ahead of its
        # (often non-integer-ratio) native rate.
        if preferred_sr == 16000:
            for rate in clean_rates:
                if rate in (preferred_sr, dev_sr_in):
                    continue
                if supports(in_dev, rate):
                    attempts.append(OpenAttempt(device=in_dev, samplerate=rate))
        # preferred device at its native rate (deduped)
        if dev_sr_in != preferred_sr:
            attempts.append(OpenAttempt(device=in_dev, samplerate=dev_sr_in))
    # system-default backstops (both modes)
    if in_dev is not None:
        attempts.append(OpenAttempt(device=None, samplerate=preferred_sr))
    if preferred_sr != 16000:
        attempts.append(OpenAttempt(device=None, samplerate=16000))
    return attempts


@dataclass
class SherpaConfig:
    sample_rate: int = 16000
    # audio-bargein-1: capture block size (seconds). The single real-time
    # granularity for the device read, the barge windowed-sustain, and the
    # coherence/FFT work. Per-profile-overridable (device_profiles[*].sherpa) so a
    # weak phone tier can shrink per-block work inside this budget; the 0.1s
    # default keeps current behaviour byte-identical until a profile overrides it.
    block_sec: float = 0.1
    # Bound native capture independently from VAD/ASR/callback work. The reader
    # never waits for the processor; on saturation it keeps the newest block and
    # publishes an explicit discontinuity before that PCM. Set queue_ms to 0 for
    # inline scheduling compatibility (native overflow is still a discontinuity,
    # because silently splicing missing PCM would corrupt a recognizer turn).
    media_pcm_queue_ms: float = 300.0
    media_pcm_queue_max_frames: int = 8
    # Streaming transducer model dir (zipformer). Required for ASR.
    asr_tokens: str = ""
    asr_encoder: str = ""
    asr_decoder: str = ""
    asr_joiner: str = ""
    # OPTIONAL second-pass (offline) recognizer for the FINAL transcript -- the
    # text that reaches the LLM. The streaming transducer above stays for the
    # low-latency partials + endpoint; when this is set, the endpointed utterance
    # is RE-transcribed by a stronger offline model (sees the whole utterance ->
    # robust on run-on/casual speech; punctuation+casing+ITN built in). Empty
    # backend (default) = streaming final only (byte-identical). ~150ms/utterance.
    asr_final_backend: str = ""  # "" | "sense_voice" | "whisper" | "nemo_transducer" | "qwen_cpu"
    asr_final_model: str = ""  # SenseVoice model, or Whisper/NeMo encoder
    asr_final_tokens: str = ""
    asr_final_decoder: str = ""  # Whisper/NeMo decoder
    asr_final_joiner: str = ""  # NeMo transducer only
    asr_final_use_itn: bool = True  # SenseVoice inverse-text-normalization
    asr_final_language: str = ""  # SenseVoice language hint ("en", "" = auto)
    # Optional independent endpoint verifier. Empty backend (default) preserves
    # the established streaming + SenseVoice final byte-for-byte. The model must
    # be an existing local Faster-Whisper directory; remote model IDs and
    # downloads are rejected by the adapter.
    asr_final_verifier_backend: str = ""  # "" | "faster_whisper" | "sense_voice" | "parakeet_tdt_cpu"
    asr_final_verifier_model: str = ""
    # Optional explicit bound for Faster-Whisper's CPU-side CTranslate2 work.
    # Zero preserves the adapter's legacy/default constructor byte-for-byte.
    asr_final_verifier_cpu_threads: int = 0
    # Contextual biasing for the SECOND-PASS final (the only biasing that reaches
    # the text the LLM sees -- ``asr_hotwords`` biases ONLY the streaming pass,
    # which the SenseVoice second pass overrides for normal-length turns). These
    # wire sherpa-onnx's homophone-replacement + rule-FST machinery: hr_dict_dir +
    # hr_lexicon + hr_rule_fsts replace homophones in the final (e.g. a name the
    # model consistently mishears), and rule_fsts applies general replacement FSTs.
    # All empty (default) = byte-identical; an older sherpa build that lacks these
    # params drops them via ``_supported`` (no crash). Author an hr dict per the
    # sherpa-onnx homophone-replacer docs. See docs/asr_biasing.md.
    asr_final_hr_dict_dir: str = ""
    asr_final_hr_lexicon: str = ""
    asr_final_hr_rule_fsts: str = ""
    asr_final_rule_fsts: str = ""
    # Skip optional endpoint models on utterances shorter than this (a tiny
    # "yes"/"stop" the streaming model already nails) to save decode latency.
    asr_final_min_sec: float = 0.0
    # Run optional endpoint models (+ the L1 echo-floor and speaker-ID gates) on
    # a DEDICATED worker thread instead of inline on the capture loop. Default ON:
    # the synchronous decode (~150ms, longer on weak CPU) stalls the one thread
    # that also reads the mic and services barge-in -- measured in
    # run-20260617-103630 to starve TTS playback (white-noise output) and
    # time-misalign the mic/echo-reference rings on resume (false-barge
    # self-interrupts). The worker dispatches the SINGLE upgraded final in capture
    # order (the runtime is one-final-per-utterance: newest-input-wins is a
    # cancel, not an upgrade, so streaming-first-then-correct would speak garbage
    # then supersede it). Only engages when an offline recognizer or verifier is
    # actually built; off = the legacy inline path (kept for A/B + queue-full
    # fallback). asr-tts-2.
    asr_final_async: bool = True
    # Explicit named profiles fail closed when their final recognizer (and any
    # configured verifier) cannot construct. Ordinary/unprofiled configuration
    # keeps the historical best-effort streaming fallback.
    asr_final_required: bool = False
    # Audio owned by the endpoint finalizer before the first VAD speech block.
    # This is a model-lookback bound (not a machine operating value): preserve
    # the leading phoneme without making a short request inherit minutes of idle
    # silence in SenseVoice, the floor gate, and speaker-ID.
    asr_final_preroll_sec: float = 0.8
    # ASR decoding method: "modified_beam_search" (more accurate, the default)
    # or "greedy_search" (slightly faster, lower accuracy). Beam search also
    # enables contextual biasing via ``asr_hotwords``.
    asr_decoding_method: str = "modified_beam_search"
    asr_max_active_paths: int = 4
    # Contextual biasing: a newline-separated list of phrases the recognizer
    # should be primed to hear (names, jargon, command words), so they aren't
    # mis-transcribed. ``asr_hotwords_score`` is the boost strength. Needs
    # ``modified_beam_search``. Empty -> no biasing.
    # IMPORTANT: this biases ONLY the STREAMING transducer (the partials + the
    # short-clip / no-second-pass final). When ``asr_final_backend='sense_voice'``
    # is on (the default when the model is present), the SenseVoice second pass
    # RE-transcribes the utterance and OVERRIDES the streaming text for any
    # normal-length turn -- so a name fixed here will NOT appear in the LLM-facing
    # final. To bias the FINAL transcript, use the ``asr_final_hr_*`` / rule-FST
    # fields above (homophone replacement) instead. See docs/asr_biasing.md.
    asr_hotwords: str = ""
    asr_hotwords_score: float = 1.5
    # Optional phrase-shape contract. The pinned English BPE setup selects
    # ``upper_ascii_words`` because that grammar is encodable without <unk> by
    # its verified token table. Empty leaves custom models extensible.
    asr_hotwords_case_policy: str = ""
    # sherpa-onnx needs an explicit modeling unit to encode a hotword phrase.
    # Its implicit cjkchar fallback is wrong for the shipped English BPE
    # Zipformer. These fields are consulted only when a non-empty hotword list
    # uses modified beam search; empty defaults preserve the recognizer exactly.
    # BPE and mixed cjkchar+bpe units require the two-column SentencePiece vocab
    # exported by ``tools.setup_models --bpe-hotwords``.
    asr_modeling_unit: str = ""
    asr_bpe_vocab: str = ""
    asr_bpe_vocab_sha256: str = ""
    # Endpoint rules (the turn-commit latency knobs). rule1 fires on trailing
    # silence with no decoded text; rule2 fires on trailing silence AFTER speech
    # (this is the one that decides how long we wait before committing a final --
    # lower = snappier, higher = fewer mid-thought cut-offs); rule3 is a hard
    # utterance-length ceiling. Tuned below the sherpa defaults (2.4/1.2/20s) for
    # a more responsive feel while keeping a safe floor.
    asr_rule1_min_trailing_silence: float = 2.4
    asr_rule2_min_trailing_silence: float = 0.8
    asr_rule3_min_utterance_length: float = 20.0
    # Semantic (turn-completion) endpointing layered on the acoustic rule2 timer.
    # When enabled, a turn-completion detector + adaptive policy (core.endpointing)
    # commit a final EARLY when the partial reads as a complete turn (down to
    # endpoint_min_silence_sec) and HOLD past rule2 (up to endpoint_max_silence_sec)
    # when it ends mid-phrase. Disabled (default) -> pure acoustic, unchanged.
    endpoint_enabled: bool = False
    # Experimental native-stream compatibility for semantic HOLD.  Sherpa's
    # endpoint latch belongs to one stream, so a held endpoint must reset that
    # stream and accumulate its text while ASRSegment/VAD keep the logical turn.
    # Opt-in only; requires a live VAD and preserves the established path when
    # false. Promotion requires replay evidence plus owner live A/B validation.
    endpoint_reset_on_semantic_hold: bool = False
    # MUST exceed the decoder's lookahead or an early commit clips the last word
    # (see core.endpointing). 0.5s is a safe default; validate on device.
    endpoint_min_silence_sec: float = 0.5
    endpoint_max_silence_sec: float = 1.6
    endpoint_complete_threshold: float = 0.6
    endpoint_incomplete_threshold: float = 0.3
    # Adaptive confidence-tiered SHORTEN floor (default 0.0 = OFF = uniform
    # endpoint_min_silence_sec). When > 0, a high-confidence completion (the
    # lexical 0.75 bin -- a normal ending word, never a conjunction/article) may
    # commit at this LOWER trailing silence, reclaiming ~150ms on the common case.
    # MUST exceed the decoder lookahead (~0.3-0.6s) AND a typical comma pause
    # (~0.2-0.3s); validate on device. See core.endpointing.EndpointConfig.
    endpoint_high_confidence_floor: float = 0.0
    endpoint_high_confidence_score: float = 0.75
    # Turn-completion detector for the semantic endpoint: "lexical" (text-only,
    # cheap, default) or "prosody" (the Smart Turn v3 audio model -- reads the
    # rising/sustained intonation of a mid-thought trailing-off that lexical can't,
    # so the floor can drop further). Prosody needs endpoint_prosody_model set.
    endpoint_detector: str = "lexical"
    endpoint_prosody_model: str = ""  # path to the Smart Turn ONNX
    # The prosody model (~10-25ms/call) is consulted ONLY once trailing silence has
    # reached this floor (the decision window) -- during active speech the acoustic
    # endpoint is False anyway, so this bounds the cost to a few calls per turn.
    endpoint_prosody_min_silence: float = 0.15
    endpoint_prosody_threads: int = 1  # onnxruntime intra-op threads (capture thread)
    # Adaptive endpoint floor (SessionPauseModel, core/endpointing.py). When on,
    # the trailing-silence COMMIT floor is LEARNED per session from this speaker's
    # own mid-utterance pause distribution (kills mid-sentence over-fragmentation
    # like "THE MERE STORY"/"ABOUT"/"MY CAT BIKI") instead of a fixed silence
    # number. The three floors above are REINTERPRETED as bounds, not operating
    # points: high_confidence_floor = floor_lo (decoder-lookahead safe minimum),
    # max_silence_sec = floor_hi (hard hold cap), min_silence_sec = cold-start
    # until pause_min_samples gather. window/quantile/margin are learner knobs, not
    # per-machine numbers. Dataclass default OFF (byte-identical); on in config.json.
    endpoint_adaptive_floor: bool = False
    endpoint_pause_window: int = 64
    endpoint_pause_quantile: float = 0.85
    endpoint_pause_margin: float = 0.15
    endpoint_pause_min_samples: int = 8
    # Restore conventional casing on partials/finals (the streaming model emits
    # ALL-CAPS unpunctuated text). Pure-Python, cheap; on by default.
    asr_restore_casing: bool = True
    # Optional sherpa-onnx punctuation model (.onnx) applied to FINALS only --
    # adds real ".,?" so the transcript reads naturally and the LLM gets clean
    # sentences. Empty -> skipped (casing restoration still applies).
    punct_model: str = ""
    # Optional speech denoiser (sherpa-onnx GTCRN, .onnx) applied to the 16 kHz
    # capture block right after resampling -- BEFORE the recognizer, the speaker
    # embedder, and the VAD all read it. Broadband noise garbles STT *and* drops
    # the enrolled-user speaker embedding below the gate (lockout); one denoise
    # cleans the single block for every downstream model. OFF by default: when
    # ``denoise_enabled`` is False OR ``denoise_model`` is empty, NOTHING is
    # built and the capture path is byte-identical to no-denoise (the gate mirrors
    # ``endpoint_enabled``). One tiny ONNX inference per 0.1 s block on the capture
    # thread (GTCRN RTF<<1, but measure before enabling on weak tiers). Recording
    # writes the DENOISED block, so a recorded run replays already-denoised --
    # keep ``denoise_enabled`` consistent across record/replay or you double-denoise.
    denoise_enabled: bool = False
    denoise_model: str = ""
    # On-device Acoustic Echo Cancellation (AEC). Subtracts the assistant's own
    # played TTS (the far-end reference) from the mic block so the loop does not
    # self-interrupt on open speakers (the no-AEC failure today; only the 6 dB
    # output-margin guard + speaker-ID gate hold it back). Inserted after resample,
    # BEFORE denoise / VAD / recognizer / speaker-gate. OFF by default
    # (aec_enabled=False -> build_aec returns None, capture path byte-identical).
    # Backends: "nlms" (dependency-free NumPy adaptive filter, ships now) or "dtln"
    # (deep ONNX tier, deferred -> currently no-op). aec_ref_delay_ms is the
    # configured speaker->mic seed used to time-align the far-end reference; with
    # auto-delay on, tools/echo_probe.py reports whether a runtime estimate replaced
    # it. Turning auto-delay off leaves the seed fixed and requires separate live
    # qualification; it is not the supported self-calibrating path.
    # aec_filter_taps is the modeled echo tail
    # (rounded to a power of two; also the added capture latency in samples).
    # aec_doubletalk_freeze stops the filter diverging onto the user's voice during
    # talk-over. aec_relaxed_margin_db is the smaller barge-in output-margin used
    # WHEN AEC is active (echo already cancelled -> soft interrupts audible again).
    aec_enabled: bool = False
    aec_backend: str = "nlms"
    aec_model: str = ""
    aec_ref_delay_ms: int = 80
    aec_filter_taps: int = 512
    aec_doubletalk_freeze: bool = True
    # FDAF adaptive-filter stability knobs (tunable live for open-speaker rooms):
    # aec_mu = NLMS step size (lower = slower but more stable; 0.5 diverged on an
    # open laptop speaker); aec_leak = coefficient leakage (< 1.0 bounds divergence
    # via exponential forgetting -- the leaky-LMS safeguard; 1.0 = no bound).
    aec_mu: float = 0.3
    aec_leak: float = 0.9999
    # Intra-op threads for the DTLN ONNX canceller. DTLN is tiny and runs on the
    # realtime capture path; onnxruntime's default (all-core, spin-waiting) pool
    # pegs the CPU and starves the capture + LLM threads (deaf mic / stalled turns).
    # 1 keeps it to a slice of one core. Raise only on a fast many-core box if AEC
    # can't keep real-time.
    aec_num_threads: int = 1
    aec_relaxed_margin_db: float = 3.0
    # Auto-calibrate the AEC far-end read delay during a run (AecDelayCalibrator,
    # below). When on, the capture loop measures the true speaker->mic lag on-device
    # by normalized cross-correlation and drives _aec_ref_delay from it, so a mis-set
    # seed self-corrects instead of degrading cancellation for the whole session (a
    # wrong delay = poor/zero ERLE; the true delay is device-specific: ~40ms a
    # laptop speaker vs ~260ms Bluetooth). No dependency on the coherence detector.
    # No-op only when AEC or aec_auto_delay is off.
    aec_auto_delay: bool = True
    # AecDelayCalibrator bounds (core/engines/_aec.py). The OPERATING far->near
    # delay is MEASURED on-device by normalized cross-correlation of the mic vs the
    # true-playback-aligned far reference (the same robust estimator diagnose_run
    # uses), so ``aec_ref_delay_ms`` above is only a SEED used until the first
    # high-correlation estimate is accepted. These three are PHYSICS bounds, NOT
    # per-machine tuning: min_corr rejects noise-floor lags, window is the
    # correlation integration length, max clamps the search (laptop speaker..BT).
    aec_delay_window_ms: float = 1500.0
    aec_delay_min_corr: float = 0.15
    aec_delay_max_ms: float = 400.0
    # --- WebRTC Audio Processing Module (aec_backend="apm") ----------------------
    # The production audio front-end Chrome/Meet/Teams ship: AEC3 (multi-delay,
    # nonlinear-tolerant echo cancel) + a residual-echo suppressor + ML noise
    # suppression + AGC2 + a high-pass filter, in one stage. Selected via
    # aec_backend="apm" (needs the `livekit` package, which exposes
    # rtc.AudioProcessingModule; build_aec fails OPEN to no-AEC if it is absent).
    # Unlike the hand-rolled NLMS/DTLN backends, AEC3 handles a nonlinear open
    # laptop speaker (where linear NLMS measures ~0 dB ERLE and diverges). These
    # toggle the four APM sub-stages; the echo canceller is always on for the
    # "apm" backend (that is the point). apm_always_on runs the whole APM on EVERY
    # capture block (not just during playback) so its NS/AGC/HPF clean the user's
    # own idle-path utterance too -- the desktop analog of the OS voice-comm path
    # the mobile app already uses; OFF keeps the idle path byte-identical and only
    # engages the APM (for echo cancel) while the assistant speaks.
    apm_noise_suppression: bool = True
    apm_high_pass_filter: bool = True
    apm_gain_control: bool = False
    apm_always_on: bool = False
    # When the always-on APM owns noise suppression (_apm_owns_ns), feed the
    # RECOGNIZER a parallel AEC+RES+HPF tap with the aggressive ML noise-suppressor
    # OFF, so the near-end user's words survive for recognition (real usage: NS was
    # erasing them; the raw-mic replay proved the words are present). Echo
    # cancellation still runs -- only the ML NS is dropped, and ONLY on the ASR
    # text path (the barge/floor/VAD/speaker gates keep the NS-on signal). Intent
    # flag, auto-activated at runtime from _apm_owns_ns; no per-machine value.
    apm_asr_relax_ns: bool = True
    # Hint the AEC3 render->capture delay (ms). 0 is correct here because the
    # far-end reference is already time-aligned to the mic by the FarEndRing read
    # at aec_ref_delay_ms; AEC3 refines it internally from there.
    apm_stream_delay_ms: int = 0
    # Post-AEC barge-in: a real barge must stand this many dB above the AUTO-
    # CALIBRATED residual echo+noise floor (``_playback_floor_rms``, learned online
    # during playback with a freeze-on-burst EWMA). Because the floor tracks the
    # actual post-cancellation echo at the CURRENT speaker volume + room noise, the
    # assistant's own echo sits AT the floor and cannot self-interrupt regardless
    # of how loud it plays, while a genuine talk-over (well above the floor) still
    # fires. This is the PRIMARY barge gate whenever AEC is on -- it makes the
    # coherence detector veto-only, so nonlinear open-speaker echo (which over-fires
    # the linear coherence model) can no longer self-interrupt. 0 disables it (fall
    # back to the coherence-primary / level-margin path).
    barge_in_residual_margin_db: float = 10.0
    # Silero VAD model (.onnx). Required for endpointing / barge-in.
    vad_model: str = ""
    # Command fast-path: a streaming keyword spotter (separate small transducer)
    # that runs continuously -- even during playback -- so control phrases like
    # "stop" trigger an action instantly without waiting for ASR + LLM. All
    # empty -> the spotter is disabled and only the normal ASR path runs.
    kws_tokens: str = ""
    kws_encoder: str = ""
    kws_decoder: str = ""
    kws_joiner: str = ""
    kws_keywords_file: str = ""
    kws_threshold: float = 0.25
    kws_score: float = 1.0
    # Empty preserves legacy VITS/Kokoro selection. Kitten requires explicit
    # opt-in and validated Kitten model/assets before native construction.
    tts_backend: str = ""
    # Offline TTS export. Required for speech output.
    tts_model: str = ""
    tts_tokens: str = ""
    tts_data_dir: str = ""
    # Kokoro TTS (StyleTTS2-based, many natural built-in voices): set tts_voices to
    # the package's voices.bin to select the Kokoro family in build_tts (a sibling
    # of vits). tts_lexicon is the (comma-separated) lexicon the multi-lang packages
    # ship. Both empty (default) -> the VITS/Piper path is byte-identical. Voice is
    # still picked by tts_speaker_id; sample rate auto-adapts (Kokoro is 24 kHz).
    tts_voices: str = ""
    tts_lexicon: str = ""
    tts_speaker_id: int = 0
    tts_speed: float = 1.0
    # Session-wide physical voice stability. When true, named voice markup is
    # still stripped but cannot change ``tts_speaker_id``; emotion/rate may
    # continue to adjust speed. This keeps onboarding, acknowledgements, and
    # normal replies on one configured timbre. Set false only for an intentional
    # multi-character deployment.
    tts_lock_speaker_id: bool = True
    # EXPRESSIVE MARKUP (opt-in, default OFF -> byte-identical). When True the LLM
    # may prefix a sentence with a leading directive tag -- [emotion:.. voice:..
    # rate:..] (see core/tts_markup.py) -- which SherpaOnnxEngine.speak() strips.
    # The shipped lock above fixes physical speaker identity while emotion/rate
    # remain cheap speed controls. The two maps below are inert while this is
    # False; named voices additionally require the lock to be deliberately off.
    tts_markup: bool = False
    # Named-voice map: voice name -> Kokoro sid. Names stay in the sanitizer
    # vocabulary while the session lock is on; with an explicit lock opt-out,
    # markup can pick a role ("warm", "narrator", ...) instead of a raw integer.
    # Out-of-range sids are validated against the model's speaker count.
    tts_speaker_voices: dict = field(default_factory=dict)
    # Emotion -> speed-multiplier map (rate-as-affect, the realistic cheap emotion
    # lever sherpa-onnx Kokoro exposes -- there is no latent style vector). e.g.
    # {"calm": 0.9, "excited": 1.1}. Multiplies tts_speed for the tagged sentence;
    # the result is clamped to [tts_speed_min, tts_speed_max]. Empty -> no effect.
    tts_emotion_speed_map: dict = field(default_factory=dict)
    # Safe synthesis-speed band a markup rate/emotion can never exceed (a runaway
    # "[rate:50]" must not produce unusable audio). Only relevant when tts_markup.
    tts_speed_min: float = 0.5
    tts_speed_max: float = 2.0
    # Per-sentence TTS loudness normalization (core/audio_frontend.normalize_rms).
    # The offline VITS model emits a DIFFERENT amplitude per sentence, so on an open
    # speaker the played-back echo level swings and the barge-in echo floor can never
    # settle (the 2026-06-10 self-interrupt + missed-talk-over root: resid_floor swung
    # ~20-90x in one reply). >0 normalizes every sentence to this RMS before playback
    # -> a STABLE echo level for the barge floor + an even output volume; this forgoes
    # the streaming-synth callback (synth is ~0.1s) for the whole-clip level measure.
    # 0.0 disables -> the streaming path is byte-identical to before. ~0.1-0.15 is a
    # normal speech RMS; the soft-knee limiter keeps loud sentences from clipping.
    tts_target_rms: float = 0.0
    # Post-synthesis de-click: the on-device VITS voice emits deterministic
    # sample-level impulse spikes on some text (dozens per sentence) -> audible
    # clicks/crackle on an open speaker + a spike teed into the echo reference can
    # nudge a false self-interrupt. ``declick`` (core.audio_frontend) repairs the
    # isolated impulses on the synthesis (producer) thread; a no-op on clean
    # speech. True by default (the artifact is real on the shipped voice); set
    # false for byte-identical legacy output.
    tts_declick: bool = True
    # DC-blocking high-pass on the TTS output (core/audio_frontend.DCBlocker),
    # applied FIRST in the synth chain so every downstream level/peak stage sees a
    # DC-free signal. Real usage showed every synthesized sentence carried a ~0.05
    # DC offset (wasted headroom + a steady bias into the AEC reference). tts_dc_
    # block_hz is a UNIVERSAL corner (below the ~85 Hz speech fundamental), not a
    # per-machine number: only the one-pole coefficient scales with the output rate.
    tts_dc_block: bool = True
    tts_dc_block_hz: float = 20.0
    # Impulse-detection threshold for the de-clicker (|sample - local median| that
    # counts as a spike to repair). The real VITS spikes jump to ~0.5-0.95 while
    # legitimate dense-consonant/fricative energy peaks around ~0.14, so a bar at
    # ~0.22 catches every real click yet leaves consonants untouched -- the prior
    # default (0.18, the function default) sat close enough to speech to smear the
    # consonant-densest words ("robotic" timbre). Lower it only if real clicks are
    # getting through; raise it if speech detail is being softened.
    tts_declick_threshold: float = 0.22
    # OUTPUT LEVELER (opt-in, default OFF). A pure-numpy port of WebRTC AGC2's
    # adaptive-digital loudness leveler + look-ahead true-peak soft-knee limiter
    # (core/audio_frontend.output_leveler), as the TTS output stage. When True it
    # REPLACES normalize_rms (which targets a LINEAR RMS and would fight the
    # perceptual target): the synth -> declick -> output_leveler -> FIFO chain
    # owns loudness + peak. Brings Teams/Zoom-grade consistent loudness that never
    # clips on weak/old speakers, and slews the gain smoothly across a multi-
    # sentence reply (carried in self._tts_level_gain_db). When False the legacy
    # normalize_rms path is BYTE-IDENTICAL (the leveler is never reached). The two
    # numeric keys below are inert until this bool is True.
    tts_output_leveler: bool = False
    # Speech-level (loudness) target in dBFS (full scale = 1.0; broadband RMS over
    # the voiced portion is brought toward this). -18.0 matches the shipped VITS
    # voice's natural level (~-18.4 dBFS) so steady-state action is near-neutral and
    # the limiter is the only thing that touches loud peaks. Inert unless
    # tts_output_leveler=True.
    tts_loudness_target_dbfs: float = -18.0
    # True-peak ceiling in dBTP (relative to 1.0 full scale). -1.0 dBTP is the
    # standard true-peak ceiling: it leaves ~1 dB of inter-sample headroom so the
    # DAC reconstruction of an old/weak speaker never clips. Inert unless
    # tts_output_leveler=True.
    tts_true_peak_dbtp: float = -1.0
    # TIME-AWARE loudness slew rate (dB/second, like WebRTC AGC2 ~6 dB/s). The
    # per-call gain change is this rate * the sentence's duration, so loudness
    # converges proportionally to audio time (a long sentence corrects fully, a
    # short one barely moves) -- NOT a fixed per-sentence step (which would make
    # loudness depend on reply length). The FIRST utterance of a session seeds
    # straight to target (no ramp). Inert unless tts_output_leveler=True.
    tts_loudness_slew_db_per_s: float = 6.0
    # OUTPUT HIGH-FREQUENCY ROLL-OFF for small/cheap OPEN speakers (opt-in, default
    # OFF). A bright TTS voice (Kokoro spectral centroid ~2.8 kHz) can overdrive a
    # bare laptop speaker into a buzzy / "vibrating" rasp the dark legacy VITS
    # (~0.8 kHz) never triggered (owner live A/B 2026-06-22: raw Kokoro "vibrated",
    # a ~7 kHz roll-off removed it while keeping clarity). When >0, whole-clip
    # fallback uses the zero-phase FFT low-pass (core.audio_frontend.lowpass_soft);
    # the streaming TTS callback uses a fresh per-utterance IIR low-pass so this
    # knob no longer serializes every sentence. 0 = OFF (byte-identical).
    # tts_output_lowpass_width_hz is the FFT path's raised-cosine transition width.
    tts_output_lowpass_hz: float = 0.0
    tts_output_lowpass_width_hz: float = 1500.0
    # Barge-in temporal confirmation (core/engines/_dtd.BargeSustain): a cut fires
    # when at least barge_in_min_speech_sec of detected talk-over lands within the
    # trailing barge_in_sustain_window_sec. The per-frame DTD verdict FLICKERS on a
    # real talk-over (breath/pauses + AEC suppressing the user mid-double-talk), so
    # the bar is "enough eligible blocks in a short window", NOT "N consecutive":
    # 0.2s (2 blocks) within a 0.5s window cuts a normal-volume talk-over without a
    # shout, while the BOUNDED window keeps a sporadic echo leak from ever
    # accumulating to a self-interrupt. This is the fix for the run-20260609-203236
    # "needs a shout" failure: the DTD fired on 3 of 5 turn-2 blocks (2 on the
    # turn-3 pre-shout) but the old voiced_run *= 0.5 decay never reached the 0.3s
    # threshold on intermittent fires. Raise the window to tolerate more flicker;
    # raise min_speech to demand a denser/longer talk-over before cutting.
    barge_in_min_speech_sec: float = 0.2
    barge_in_sustain_window_sec: float = 0.5
    # Raised-cosine fade-out (ms) applied to the playback FIFO tail on a barge-in
    # cut, so the audible stop is a smooth ~few-ms glide to silence instead of an
    # instant step discontinuity (a click/pop on every interrupt, also teed as a
    # transient into the echo reference). 0 = legacy hard cut.
    barge_fade_ms: float = 4.0
    # Master switch for talk-over barge-in during playback. On OPEN SPEAKERS with
    # no AEC, the assistant's own (loud) TTS leaks into the mic and a level-only
    # gate self-interrupts longer responses (observed: a story reply cut itself
    # off after 0.13s). Until AEC lands, set this False to let responses finish;
    # ASR is still never fed while speaking, so it won't transcribe itself either.
    # Re-enable once AEC (or a headset / reliable speaker-ID) removes the echo.
    barge_in_enabled: bool = True
    # Self-interruption suppression (realtime-concurrency-5). Without AEC the
    # assistant's own TTS bleeds into the mic and can look like a barge-in.
    # When the speaker gate is *unenrolled* (fail-open), require detected speech
    # to sit this many dB above the current playback level before it counts as a
    # barge-in -- a real user talking over the assistant clears the margin,
    # residual echo does not.
    # DEFAULT 6.0 dB. On-device calibration (docs/audio_calibration.md; Realtek
    # laptop, unenrolled) showed 0.0 self-interrupts 15-21x at EVERY volume, while
    # 6 dB -> 0 self-interruptions across 30-100% volume. The comparison is
    # mic-capture RMS vs playback-buffer RMS (different scales), so this margin is
    # DEVICE-SPECIFIC -- re-run `python -m tools.echo_probe` on other hardware, and
    # prefer speaker-ID enrollment (level-independent) where possible. Set 0.0 to
    # restore the legacy fail-open behaviour (no self-interruption suppression).
    barge_in_output_margin_db: float = 6.0
    # PRIMARY barge-in discriminator (preferred over the level margin above): a
    # scale-invariant reference-coherence detector. The assistant knows exactly
    # what it is playing, so it asks "does the mic contain sound the playback does
    # NOT explain?" -- measured by magnitude-squared coherence between the
    # time-aligned TTS reference and the mic over the voiced band. This is volume-
    # INDEPENDENT by construction (the playback/capture gains cancel in the ratio),
    # needs NO enrollment, and rejects the assistant's own TTS structurally (it is
    # fully reference-explained -> incoherent fraction ~0). When it can decide it
    # OVERRIDES the identity/level gates; when it abstains (no reference yet, or
    # silence) the legacy level gate below still runs, so behaviour is never worse
    # than today. See core/engines/echo_coherence.py and
    # docs/barge_in_coherence_2026-06-02.md.
    coherence_barge_in_enabled: bool = True
    # Voiced band (Hz) the coherence is measured over (speech energy lives here).
    coherence_voiced_band_hz: tuple = (300.0, 3400.0)
    # FLOOR for how far the per-frame incoherent fraction must sit ABOVE the
    # runtime-learned echo baseline to count as user voice. The detector ALSO
    # learns the room's own echo-incoherence spread (sigma) and triggers on the
    # larger of this floor and k*sigma, so the live margin self-calibrates to the
    # room -- you rarely need to touch this. Lower it only if a real barge is
    # missed in a clean room; raise it if the assistant self-interrupts faster
    # than sigma adapts.
    coherence_margin_delta: float = 0.08
    # A barge must clear the coherence threshold for this many CONSECUTIVE capture
    # blocks (~0.1 s each) before it fires -- "a bit slower, higher confidence".
    # Trades a small amount of interrupt latency for robustness against one-off
    # over-threshold spikes (cheap-speaker nonlinearity, transient noise): a real
    # talk-over is sustained and clears it; a single bad frame does not. This is
    # the enrollment-free, identity-free interrupt -- it does NOT use speaker-ID
    # (that is a separate feature). 1 = the original fire-on-first-frame behaviour;
    # 2 is a conservative default. Raise it for more confidence at more latency.
    coherence_confirm_frames: int = 2
    # Warm-up: the first N echo-bearing blocks (~0.1 s each) after a reply starts
    # seed the detector's echo-incoherence baseline UNCONDITIONALLY (they are
    # echo-only by construction), so the self-calibrating control chart learns this
    # room+speaker's TRUE echo floor instead of starving at the provisional value
    # when a nonlinear speaker's echo is persistently over-threshold (which would
    # self-interrupt). Verdict is echo-only during warm-up. Raise it if a barge in
    # the first ~0.5 s is being missed; lower it for a faster cold-start.
    coherence_warmup_frames: int = 5
    # Self-calibration of the control chart, exposed so a nonlinear room is field-
    # tunable (calibrate with tools.echo_probe / tools.interrupt_suite). The live
    # barge margin is max(coherence_margin_delta, sigma_k * sqrt(running echo-incoh
    # variance)); baseline_alpha/var_alpha are the EWMA rates for that mean/variance;
    # provisional_baseline is the pre-warm-up starting floor.
    coherence_sigma_k: float = 3.0
    coherence_baseline_alpha: float = 0.2
    coherence_var_alpha: float = 0.15
    coherence_provisional_baseline: float = 0.5
    # --- Device-adaptive fused double-talk detector (core/engines/_dtd.py) -------
    # The open-speaker barge trigger. ON when coherence + AEC are both on. It fuses
    # three self-calibrated z-scores (raw-mic energy, post-AEC residual energy,
    # coherence incoherent-fraction) and fires when their weighted SUM exceeds
    # dtd_k for dtd_confirm_frames consecutive blocks. NO fixed dB/coherence margin:
    # each feature's bar is mean + k*sigma learned from THIS device's echo, so the
    # threshold auto-adapts to the speaker/volume/room. dtd_k is dimensionless and
    # device-INDEPENDENT (z-scores are unit-variance) -- calibrate it once with
    # `tools.echo_probe` (it prints per-frame z_raw/z_resid/z_coh/D + the echo-only
    # p95(D) vs talk-over min(D) headroom). Lower dtd_k if a real talk-over is
    # missed; raise it if the assistant self-interrupts. Coherence is weighted
    # lower by default (it overlaps voice on a nonlinear speaker).
    dtd_enabled: bool = True
    dtd_k: float = 5.0
    # Weights tuned from live fire data (2026-06-08): z_resid is the true
    # discriminator -- the user's voice is NOT in the played reference, so AEC
    # cannot cancel it and it lands in the residual (real talk-overs measured
    # resid z 85-121); z_raw fires on loud ECHO transients (kept tiny as a shout
    # nudge only); z_coh is erratic/backwards on a nonlinear speaker (dropped).
    dtd_weight_raw: float = 0.2
    dtd_weight_resid: float = 1.0
    dtd_weight_coh: float = 0.0
    # Coherence echo veto on the DTD path. The DTD still owns the positive
    # trigger, but an explicit coherence ``False`` means "the playback reference
    # explains this frame"; letting a residual z-spike override that is exactly
    # how a nonlinear TTS echo can self-interrupt while ``w_coh`` is 0.0. ``True``
    # or ``None`` keep the previous DTD behavior (user / no reference).
    dtd_coherence_echo_veto: bool = True
    # confirm_frames=1: the DTD reports per-frame; the capture loop's LEAKY
    # integrator (barge_in_min_speech_sec) does the temporal confirmation. A real
    # talk-over's D flickers frame-to-frame (breath/pauses), so requiring N
    # CONSECUTIVE in-detector frames rejected huge-D real barges (measured D=103
    # fired=False) -- the leaky outer integrator tolerates the flicker instead.
    dtd_confirm_frames: int = 1
    dtd_warmup_frames: int = 5
    # Sigma floor as a fraction of the chart mean: a higher floor stops a small
    # DTLN echo LEAK (residual 0.04 over a 0.02 echo floor) from printing a huge
    # z and tripping K, without needing a shout (precision against leaks).
    dtd_chart_rel_floor: float = 0.4
    # Chart anti-contamination (2026-06-10 plan step 3; run-20260610-003800).
    # The live misses: (a) the per-reply chart restart re-seeded the baseline on
    # whatever played at reply onset -- often the USER, already objecting -- so
    # z_resid pinned at 0 for ~4s of screaming; (b) every missed talk-over block
    # was then ABSORBED into the baseline (mean+variance), making the next frame
    # even less likely to fire (the miss-feedback loop). Three levers, all
    # off-switchable:
    # * dtd_chart_persist: charts survive speaking-run boundaries (per-sentence
    #   TTS normalization keeps the echo stable run-to-run); false = legacy
    #   per-reply re-warm-up.
    # * dtd_chart_z_freeze: an echo-only update whose own z exceeds this is never
    #   absorbed (plausibly the user); 0 disables.
    # * dtd_chart_robust_seed: warm-up seeds from the LOWER HALF of the warm
    #   samples (user speech only ADDS energy, so the low end is the best echo
    #   estimate under double-talk); false = legacy running mean.
    # * dtd_chart_freeze_limit: regime-change backstop -- after this many
    #   CONSECUTIVE frozen updates the chart absorbs anyway (a volume step-up
    #   must not deadlock a persistent chart below the new echo floor); <= 0
    #   freezes indefinitely.
    dtd_chart_z_freeze: float = 3.0
    dtd_chart_persist: bool = True
    dtd_chart_robust_seed: bool = True
    dtd_chart_freeze_limit: int = 30
    # Residual-energy floor gate on the DTD barge path (the 2026-06-10 self-
    # interrupt fix). A DTD fire only counts as eligible if the post-AEC residual
    # stands at least this many dB above the LEARNED residual echo floor
    # (_playback_floor_rms, re-bootstrapped per reply at speaking-START). This is
    # NOT a fixed-energy magic number: the bar is RELATIVE to the device/room echo
    # floor the engine just measured, so it auto-adapts. It exists because on a
    # starved laptop mic the per-feature z-scores BLOAT (a tiny absolute residual
    # transient prints a huge z against a near-silent warmup baseline), so a 2-fire
    # reply-onset echo burst could trip BargeSustain(need=2) and self-interrupt
    # (run-20260609-234435). The echo fires sit at resid 0.0008-0.0018 (~at the
    # floor); a real talk-over (run-20260609-203236 turn-2 resid 0.0024-0.0041,
    # turn-3 pre-shout resid 0.0105-0.0128) stands well above it, so 12 dB rejects
    # the echo while the normal-volume talk-over STILL cuts (no shout). The raw
    # mic does NOT separate the two (echo raw 0.0026-0.0058 overlaps talk-over raw
    # 0.0024-0.0068) -- only the residual does. 0 disables the gate (pre-fix
    # behaviour); raise it if the assistant still self-interrupts, lower it if a
    # real talk-over is missed. See core/engines/_dtd.py + tests/test_barge_*.py.
    dtd_residual_floor_margin_db: float = 12.0
    # Echo reference ring length / max mic<->playback delay searched (ms).
    coherence_ring_ms: float = 600.0
    coherence_max_delay_ms: float = 400.0
    # audio-bargein-1: FFT segment for the coherence/Welch estimate. Smaller =
    # less per-block CPU (a phone tier can drop to 128) at coarser frequency
    # resolution; 256 keeps the detector's current default unchanged.
    coherence_nperseg: int = 256
    # After a barge-in fires (or a watchdog storm is reported) ignore further
    # barge-in triggers for this long. Debounces a flapping VAD gate / TTS-echo
    # storm into a single interrupt instead of a rapid-fire string of them.
    barge_in_suppress_sec: float = 0.5
    # L2 post-speaking refractory: for this long AFTER the assistant stops speaking
    # (a turn ends, or a barge-in cancels it), suppress a RE-fired barge-in so the
    # just-cancelled utterance's own echo TAIL cannot immediately self-interrupt the
    # next reply -- the cross-response runaway seen on the open speaker. A short
    # fixed CLEARANCE window (a time, not an energy threshold -- mirrors
    # barge_in_suppress_sec); 0 disables (byte-identical parity).
    barge_in_refractory_sec: float = 0.5
    # L3 playback-ONSET grace: for this long after the assistant COMMITS to a new
    # reply (silent->speaking, i.e. synthesis start), suppress barge-in. The live
    # self-interrupts (run-20260617-231807 / -234000) fire 0.04-0.24s after
    # "speaking:" -- DURING the synth lead-in, before any audio plays -- because
    # the echo-coherence reference ring is reset+empty at onset, so its Welch
    # estimate is unstable and reads the assistant's OWN echo (or the just-spoken
    # final's tail) as a barge. Anchored at synth start (not first-audio, which
    # the barge beats) so the window covers synth + the audio onset. A real
    # talk-over PAST the window still cuts (worst case <= grace later, never
    # lost). 0 disables (byte-identical parity).
    barge_in_playback_onset_grace_sec: float = 0.40
    # Word-gated barge confirmation (duck-then-confirm, 2026-07-02). The live
    # dichotomy on an open nonlinear speaker (run-20260702-220207): with the
    # coherence veto ON the DTD's correct fires are all vetoed (no barge); with it
    # OFF the DTD also fires on the assistant's own imperfectly-cancelled echo
    # (self-interrupt). No acoustic detector alone can be perfect there, so --
    # following the LiveKit/Pipecat word-gate pattern -- an acoustic trigger no
    # longer hard-cuts: playback DUCKS to barge_confirm_duck_gain (audible but
    # quiet), the streaming recognizer is fed for up to barge_confirm_window_sec,
    # and the barge hard-fires ONLY when >= barge_confirm_min_words NEW words are
    # transcribed that do not read as the assistant's own speech (or a stop
    # command, which confirms alone). No words -> restore volume, keep speaking:
    # a false trigger costs a brief volume dip instead of a self-interrupt, and a
    # real talk-over still cuts -- with the user's words already in the stream
    # (free pre-roll for the final). Ducking also physically shrinks the echo
    # during the window, so the recognizer mostly hears the USER. After an
    # unconfirmed window, re-triggers are suppressed for
    # barge_confirm_retry_suppress_sec so an echo-heavy reply can't audibly pump
    # the volume. False (default) -> the legacy immediate hard-fire, byte-identical.
    barge_confirm_enabled: bool = False
    barge_confirm_window_sec: float = 1.5
    barge_confirm_min_words: int = 2
    barge_confirm_duck_gain: float = 0.15
    barge_confirm_retry_suppress_sec: float = 2.0
    # OS-capture duck-open level gate (2026-07-05). Only consulted when the word
    # gate opens the duck from sustained voiced-speech-during-playback (the OS
    # echo-cancel path, aec_enabled=false, where the acoustic eligibility gate has
    # no user/echo discriminant). The triggering block must sit within this many
    # dB of the running playback reference (_playback_level) to open the duck --
    # i.e. LOUD enough to be the near user, not the far residual-echo floor the OS
    # canceller leaves. Measured run-20260705-230222: OS-cancelled echo ~-26 dB
    # below the TTS reference, a real talk-over ~-14 dB, so -18 dB splits them. A
    # dB margin vs playback (device-relative, NOT a hardcoded RMS); more-negative
    # = looser (admits quieter speech -> more pumping); a very negative value
    # (e.g. -60) effectively disables it. Unused on the legacy path.
    barge_confirm_duck_margin_db: float = -18.0
    # CONTINUOUS no-duck WORD-CUT for the OS echo-cancel path (2026-07-05). When
    # the in-app AEC/APM are OFF (aec_enabled=false -> self._aec is None) the OS
    # voice-comm canceller keeps the near-end USER clean but leaves residual-echo
    # BURSTS as loud as the user, so no LEVEL gate has a discriminant (the duck-
    # then-confirm path then PUMPS: echo opens the duck). With this ON, the
    # streaming recognizer is fed EVERY playback block on the OS-cancelled mic and
    # the barge hard-cuts the instant >= barge_word_cut_min_words NEW non-own-speech
    # words appear since the reply started (or a stop command, which cuts alone) --
    # WORD content is the discriminant, not level. No ducking, so playback level
    # never changes until the cut (no pumping). Live-scoped to self._aec is None so
    # legacy (flag off) AND every in-app AEC/APM path stay byte-identical. False
    # (default) -> inert.
    barge_word_cut_enabled: bool = False
    # Preserve the speech onset that Silero buffers before it reports active.
    # The ring is only replayed when VAD transitions into speech and remains
    # bounded to this short window, so quiet/echo cannot accumulate across a
    # reply. 0 restores the old onset-dropping behavior.
    barge_word_cut_vad_preroll_sec: float = 0.3
    # Word-cut CUT floor (2026-07-05, distinct from barge_confirm_min_words so the
    # shared duck-confirm path is untouched). On a nonlinear speaker the residual
    # echo transcribes as GARBLED short fragments that don't match the clean played
    # text, so a 2-word fragment ("YOU'RE ANY") would slip past _reads_like_own_speech
    # and false-cut. Requiring >= this many NEW non-own words (a real talk-over
    # sentence clears it; a garbled 2-3 word echo hallucination does not) is the
    # primary no-false-cut gate; a bare "stop" still cuts alone via is_stop_command.
    barge_word_cut_min_words: int = 4
    # Word-cut burst-reset debounce (2026-07-06, live run-20260706-231226). The
    # per-burst stream reset guards the word floor against echo accumulating
    # across bursts, but a SINGLE VAD-quiet block is a hair trigger: the OS
    # canceller gates the near-end in and out during double-talk, so one quiet
    # block mid-sentence is VAD flicker, not a burst boundary -- and the reset
    # wipes the very words a real talk-over accumulated toward the floor.
    # Require this many CONSECUTIVE quiet blocks (~100 ms each) before the
    # reset; 1 restores the original hair-trigger semantics. Real inter-burst
    # gaps are far longer than 3 blocks (Silero's own release hysteresis alone
    # exceeds it), so echo still cannot accumulate across bursts.
    barge_word_cut_reset_quiet_blocks: int = 3
    # A short exact command may end before the streaming transducer has enough
    # acoustic clock to publish its partial. On the first quiet block only, pad
    # that detector feed with zeros up to this duration (hard-capped at 0.5 s).
    # The padding is decoder timing only: it never joins candidate, speaker, or
    # normal-ASR evidence, and the capture-block reset debounce is unchanged.
    barge_word_cut_decoder_flush_sec: float = 0.4
    # Silero can stay false on OS-EC-degraded near-end speech even when sustained
    # post-EC, pre-application-gain energy is well above the device-calibrated
    # InputAGC floor. This substitution is deliberately opt-in while the private
    # virtual-delay gate validates it. On an already verified OS echo route only,
    # it may admit that energy to the lexical detector after this relative margin
    # and consecutive-block debounce. It never cuts by level: command/novel-word,
    # own-speech, and speaker-authority gates remain unchanged. No complete fresh
    # calibration -> fallback inert.
    barge_word_cut_energy_fallback_enabled: bool = False
    barge_word_cut_energy_margin_db: float = 9.0
    barge_word_cut_energy_min_blocks: int = 3
    # Optional multi-voice word-cut filter. Single-voice barge-in defaults to
    # identity-free lexical authority: a canonical control or at least four NEW
    # non-own words on a verified echo-cancel route. Set this true only when a
    # compatible enrollment should reject other speakers during playback. The
    # lexical floor remains mandatory and cannot be lowered by either mode.
    # Independently, ADR-0042 always identity-gates a STOP-class control that
    # resembles current/recent own TTS; novel exact controls remain immediate.
    barge_word_cut_require_speaker: bool = False
    # Compatible enrolled-speaker authority is an additional identity signal,
    # never a replacement for the generic lexical echo-safety floor above.  This
    # value may raise that floor for a profile, but neither local floor may lower
    # production speaker-authorized cuts below four novel words. Canonical STOP
    # remains the deliberately short control exception below.
    barge_word_cut_speaker_min_words: int = 0
    barge_word_cut_speaker_min_sec: float = 0.35
    # A canonical stop is intentionally short. When it is lexically ambiguous
    # with recent assistant speech, use this shorter identity window rather than
    # either false-cutting on echo or requiring an unnatural 350 ms "stop".
    barge_word_cut_stop_speaker_min_sec: float = 0.10
    barge_word_cut_speaker_window_sec: float = 2.0
    # Double-talk audio is materially degraded relative to a clean final. When
    # final input speaker-gating is disabled, word-cut may use this lower,
    # purpose-specific threshold. If final gating is enabled, the normal gate's
    # threshold remains the floor so an authorized cut cannot be dropped later.
    barge_word_cut_speaker_threshold: float = 0.30
    # A score at/below this lower bound is decisively unlike the owner (measured
    # own-TTS residuals: 0.15-0.179) and resets the burst. Scores in the band up
    # to the accept threshold retain bounded PCM and retry after more evidence.
    barge_word_cut_speaker_reject_threshold: float = 0.22
    barge_word_cut_speaker_retry_sec: float = 0.25
    # Optional Speaker-ID gates for normal finals, generic multi-voice word-cut,
    # and own-TTS-ambiguous controls. Novel exact Stop/cancel stays an open
    # fail-safe control and ordinary identity-free word-cut keeps its lexical floor.
    speaker_embedding_model: str = ""
    speaker_enroll_wav: str = ""
    # Persisted enrollment embedding (JSON written by ``python -m core --enroll``).
    # Preferred over re-extracting from ``speaker_enroll_wav`` every boot: cheaper
    # startup and it can average several passes. Empty -> fall back to the WAV.
    speaker_enroll_embedding: str = ""
    speaker_threshold: float = 0.5
    # Optional LOUDNESS gate (a near-field 'is this the user' signal layered on the
    # voice-identity gate). The user is CLOSE to the mic -> loud; a TV / far speaker
    # sits near the ambient floor. When > 0, a final whose voice-identity DIPPED can
    # still be admitted if its level is >= this many dB above the running ambient
    # floor (so the user is never wrongly dropped when the embedding wavers). 0
    # (default) = identity-only, unchanged. Only narrows toward MORE admits (a
    # rescue), never rejects what identity already accepted.
    input_loudness_margin_db: float = 0.0
    # L1 echo gate on the FINAL-dispatch path: a completed ASR final reaches the
    # brain only when its level stands at least this many dB above the device's
    # LEARNED echo/quiet floor -- max(_ambient_rms, _playback_floor_rms), both
    # learned online. The assistant's own residual echo / ambient noise that the
    # recognizer turned into words sits AT that floor and is dropped; real speech
    # is many dB above it and passes. A dB-above-LEARNED-floor margin (relative,
    # device-adaptive -- never an absolute RMS), exactly like input_loudness_margin_db.
    # 0 (the dataclass default) disables it so every existing unit test is
    # byte-identical; config.json turns it on (config.json wins for real runs).
    final_floor_margin_db: float = 0.0
    # When enrolled, also gate the *normal* ASR finals on speaker identity (not
    # just barge-in), so ambient voices / a TV / a read-aloud quotation aren't
    # answered as if addressed to the assistant. Fail-open when unenrolled.
    speaker_gate_input: bool = True
    # Independent ordinary-final admission from model-band PCM captured BEFORE
    # application gain. Frames must clear calibrated energy plus ambient/temporal
    # spectral novelty plus two same-run 60 ms YIN-periodicity observations. A
    # dynamic short pattern needs 4 contiguous 20 ms frames; a steady
    # pattern needs at least 6 contiguous. Invalid calibration abstains.
    final_speech_evidence_enabled: bool = True
    final_speech_evidence_margin_db: float = 6.0
    final_speech_evidence_min_qualified_sec: float = 0.08
    final_speech_evidence_min_contiguous_sec: float = 0.08
    # Audio device selection (sounddevice index or name; None/"" = system
    # default). List them with `python -m core --list-devices`. Use these when
    # the default output is e.g. an HDMI monitor with no speakers.
    input_device: object = None
    output_device: object = None
    # Capture from the OS "voice communication" path so the DRIVER/OS applies its
    # own AEC + noise-suppression + AGC before the app reads a sample -- the same
    # path Microsoft Teams / browser getUserMedia (and this project's own Android
    # app) use, and the single biggest reason Teams' capture sounds clean on the
    # bare laptop while a raw-mic app does not. On WINDOWS this passes
    # sounddevice's WasapiSettings(communications=True) (the AEC/NS Communications
    # category). On LINUX the OS voice-comm path is PipeWire's webrtc
    # module-echo-cancel virtual source: load it once and point ``input_device`` at
    # the "Echo Cancellation Source" node (no code flag -- see docs/audio_pipeline.md);
    # ``python -m tools.doctor`` checks whether it is loaded. macOS uses the
    # VoiceProcessingIO unit (not yet wired). Fails open: if the platform hint
    # can't be applied the raw stream is opened as before.
    capture_voice_comm: bool = False
    # Close the TTS output stream when the play queue drains (default: keep it
    # open for low-latency next-utterance start). Enable this when ANOTHER process
    # must share the one output device -- e.g. the live_session ACOUSTIC test,
    # where the synthetic user plays its voice over the same speaker and the
    # exclusive-ALSA backend allows only one open output stream at a time. Costs a
    # stream (re)open per assistant utterance; off in the real always-on app.
    release_output_when_idle: bool = False
    # Depth (seconds of audio) of the playback FIFO between the synthesizer and
    # the PortAudio output callback. The producer (synthesis) BLOCKS on this FIFO
    # when it fills, which is the backpressure that paces synthesis to real-time
    # playback -- the precondition for the far-end AEC reference being aligned to
    # actual acoustic output (the callback tees the exact frames it plays into the
    # far ring). Too small -> audible mid-sentence underruns on a slow synth; too
    # large -> the producer can run ahead and the ring write head drifts past real
    # playback again. 1.0 s is a safe default with latency="low".
    playback_fifo_sec: float = 1.0
    # Software gain applied to captured audio before ASR -- a quick boost for a
    # quiet mic (1.0 = off). Prefer raising the OS mic level; this is a stopgap.
    input_gain: float = 1.0
    # When recording (--record), ALSO write the assistant's played-back reference
    # (the far-end TTS the open mic hears) to ``run-<id>.ref.wav`` at 16 kHz,
    # FRAME-ALIGNED with the mic WAV. This is what makes an open-speaker barge /
    # self-interrupt run faithfully REPLAYABLE headlessly: a replay can feed the
    # mic to decide() and the reference to note_playback() and reproduce the exact
    # coherence comparison (the mic-only recording can't, since the reference is
    # the engine's own playback). Off by default (no extra file).
    record_playback_reference: bool = False
    # Diagnostic input sidecar for recorded sessions. This is the 16 kHz
    # capture-rate-converted host input BEFORE application gain, in-app AEC, or
    # GTCRN. It is written one frame per post-processed mic frame so the two can
    # be compared without a second live utterance. Off by default; the normal
    # Linux live launcher explicitly opts in for its private evidence bundle.
    record_pre_dsp_reference: bool = False
    # Input AGC (automatic gain control): normalize the captured level toward
    # ``input_agc_target_rms`` so a deliberately-LOW (never-clipping) OS mic gain
    # still reaches the recognizer at a healthy level -- no manual ``input_gain``
    # tuning. BOOST-ONLY (can't un-clip a hardware-saturated mic, so set the OS
    # gain below the ADC clip point and let the AGC carry the rest). Off by
    # default (then ``input_gain`` is the static path). Takes precedence over
    # ``input_gain`` when on. See :class:`core.audio_frontend.InputAGC`.
    input_agc: bool = False
    input_agc_target_rms: float = 0.12
    input_agc_max_gain: float = 12.0
    input_agc_noise_floor_rms: float = 0.004
    input_agc_rise: float = 0.08
    input_agc_fall: float = 0.4
    # Startup ambient calibration (core/audio_frontend.compute_input_calibration):
    # before the capture loop starts, listen for ``input_calibrate_sec`` of room
    # tone and set the AGC's noise-floor gate just above THIS device's measured
    # quiet level -- the device-generic "establish an operating point" step so the
    # AGC doesn't cold-start on a hardcoded floor that's wrong for the mic. Also
    # measures the ADC clip fraction and surfaces an `input_clipping` metric (the
    # boost-only AGC can't fix a hot ADC -- the OS level must come down). ON in
    # the shipped runtime config; the library fallback stays OFF for embedded
    # callers. It adjusts AGC when enabled and supplies the ordinary-final profile.
    input_calibrate: bool = False
    input_calibrate_sec: float = 1.5
    # PIN the mic capture sample rate (0 = auto: probe 16k, then a clean
    # integer-ratio rate, then the device native rate). Set this to the device's
    # NATIVE rate for a USB mic that self-mutes when ALSA reconfigures it to a
    # non-native rate (e.g. the AT2020USB-X touch-mute self-engages on the USB
    # altsetting change a 48 kHz open triggers). When pinned, the engine opens at
    # exactly this rate and never probes others; the anti-aliased soxr resampler
    # converts to ``sample_rate`` (16 kHz) regardless of ratio.
    capture_samplerate: int = 0
    # soxr resampler kernel quality for the capture downsample (only runs when the
    # mic can't open at 16 kHz). "HQ" (default) is transparent for speech; "VHQ"
    # spends a little more CPU for a steeper anti-alias on a capable box; "LQ"/"MQ"
    # trade fidelity for CPU on a weak SoC. Default "HQ" = byte-identical.
    resampler_quality: str = "HQ"
    # ONNX execution provider for STT/TTS/speaker-ID. Keep "cpu" so the GPU
    # stays free for the LLM; sherpa-onnx also supports "cuda"/"coreml".
    provider: str = "cpu"
    # CPU threads. ``num_threads`` is the base; ``asr_num_threads`` /
    # ``tts_num_threads`` override per-model. 0 means auto-detect from cores.
    num_threads: int = 0
    asr_num_threads: int = 0
    # Explicit complete-source recipe; ordinary profiles retain legacy control admission.
    asr_stop_confirmation: str = ""
    # Explicit STOP-only acoustic observer; ordinary ASR keeps its native VAD.
    asr_stop_observer: str = ""
    tts_num_threads: int = 0

    @classmethod
    def from_dict(cls, data: dict) -> "SherpaConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})

    @property
    def base_threads(self) -> int:
        return self.num_threads if self.num_threads > 0 else _auto_threads()

    @property
    def resolved_asr_threads(self) -> int:
        return self.asr_num_threads if self.asr_num_threads > 0 else self.base_threads

    @property
    def resolved_tts_threads(self) -> int:
        return self.tts_num_threads if self.tts_num_threads > 0 else self.base_threads


def _norm_device(dev):
    """Normalize a device setting: '', None -> None (system default); a digit
    string -> int index; anything else (a device name) is returned as-is."""
    if dev in (None, ""):
        return None
    if isinstance(dev, str) and dev.lstrip("-").isdigit():
        return int(dev)
    return dev


def _resample_linear(samples, src_sr: int, dst_sr: int):
    """Linear-resample mono float32 audio. Bridges a sound card that only opens
    at its native rate to sherpa's fixed 16 kHz (and TTS output back the other
    way), so capture/playback work even when the device rejects the target rate."""
    import numpy as np

    x = np.asarray(samples, dtype="float32").reshape(-1)
    if src_sr == dst_sr or x.size == 0:
        return x
    n_out = int(round(x.shape[0] * float(dst_sr) / float(src_sr)))
    if n_out <= 0:
        return np.zeros(0, dtype="float32")
    idx = np.linspace(0.0, x.shape[0] - 1, num=n_out)
    return np.interp(idx, np.arange(x.shape[0]), x).astype("float32")


class _PlaybackReferenceResampler:
    """Cumulative-phase linear resampler for the played-reference timeline.

    PortAudio callback sizes generally do not divide the playback/model rate
    ratio. Rounding each callback independently drops or invents timeline
    samples (for example, three 256-frame callbacks at 48 kHz produced
    ``3 * round(256 / 3) == 255`` samples instead of 256 at 16 kHz). This tiny
    callback-owned resampler derives each output count from cumulative rational
    sample time and retains the few source samples needed to interpolate across
    callback boundaries.
    """

    def __init__(self, src_sr: int, dst_sr: int) -> None:
        self.src_sr = int(src_sr)
        self.dst_sr = int(dst_sr)
        if self.src_sr <= 0 or self.dst_sr <= 0:
            raise ValueError("reference sample rates must be positive")
        self._total_input = 0
        self._total_output = 0
        self._tail = np.zeros(0, dtype="float32")
        self._tail_limit = max(
            2,
            int(math.ceil(float(self.src_sr) / float(self.dst_sr))) + 1,
        )

    def process(self, samples) -> np.ndarray:
        x = np.asarray(samples, dtype="float32").reshape(-1)
        if not x.size:
            return np.zeros(0, dtype="float32")
        if self.src_sr == self.dst_sr:
            self._total_input += int(x.size)
            self._total_output += int(x.size)
            return x

        start = self._total_input
        end = start + int(x.size)
        target_output = (end * self.dst_sr) // self.src_sr
        count = max(0, target_output - self._total_output)
        history = np.concatenate((self._tail, x)) if self._tail.size else x
        history_start = start - int(self._tail.size)
        if count:
            output_indexes = np.arange(
                self._total_output,
                target_output,
                dtype="float64",
            )
            source_positions = output_indexes * float(self.src_sr) / float(self.dst_sr)
            source_indexes = np.arange(
                history_start,
                end,
                dtype="float64",
            )
            output = np.interp(
                source_positions,
                source_indexes,
                history,
            ).astype("float32")
        else:
            output = np.zeros(0, dtype="float32")

        self._total_input = end
        self._total_output = target_output
        self._tail = np.array(
            history[-self._tail_limit :],
            dtype="float32",
            copy=True,
        )
        return output

    def reset(self) -> None:
        self._total_input = 0
        self._total_output = 0
        self._tail = np.zeros(0, dtype="float32")


def _resample_playback(samples, src_sr: int, dst_sr: int, resampler) -> "np.ndarray":
    """Producer-side (worker thread) playback resample: prefer the stateful
    anti-imaging ``AudioResampler`` built at stream open; fall back to the naive
    linear path only when it is absent or was built for different rates (device
    reopened at a new rate mid-item). The naive ``np.interp`` upsample has no
    anti-imaging filter -- audibly harsh on 24 kHz Kokoro -> 44.1/48 kHz devices
    (the capture direction already learned this; see AudioResampler). The AEC
    far-ref tee inside ``_audio_cb`` uses a separate cumulative-phase linear
    resampler: that path is hard real-time and its output is only an echo
    reference."""
    if (
        resampler is not None
        and getattr(resampler, "src_sr", None) == src_sr
        and getattr(resampler, "dst_sr", None) == dst_sr
    ):
        return resampler.process(samples)
    return _resample_linear(samples, src_sr, dst_sr)


_SHERPA_PLAYBACK_CAPABILITIES = PlaybackCapabilities(
    tracked_terminal=True,
    exact_started=True,
    sample_counts=True,
    speech_style_hints=True,
)


@dataclass(eq=False)
class _TrackedPlaybackCall:
    """One accepted tracked request until its callbacks are dispatched.

    Identity equality is intentional: the runtime fragment ID is opaque and a
    buggy caller repeating it must not merge two accepted engine calls.  Mutable
    lifecycle fields are guarded by ``SherpaOnnxEngine._receipt_lock``; the FIFO
    sees only this object's identity as its ownership tag.
    """

    speech: TrackedSpeech
    on_terminal: Callable[[PlaybackReceipt], None]
    on_started: Optional[Callable[[str], None]]
    sink_text: str = ""
    output_sample_rate: Optional[int] = None
    claimed: bool = False
    fifo_bound: bool = False
    terminal_queued: bool = False
    started_sent: bool = False
    terminal_sent: bool = False


class SherpaOnnxEngine(AudioEngine):
    """Real-time on-device engine. Requires model files in :class:`SherpaConfig`.

    Lifecycle: ``start`` opens the mic and runs a capture loop that streams
    audio into the recognizer; partial hypotheses fire ``on_partial`` and an
    endpoint fires ``on_final``. ``speak`` synthesizes via sherpa-onnx TTS and
    plays it while watching for barge-in.
    """

    # Preserve the historical full-assistant behavior for narrow test doubles
    # and downstream subclasses that allocate the engine with ``__new__``.
    # Every production construction still validates and writes an explicit
    # instance value in ``__init__``.
    execution_purpose = SherpaExecutionPurpose.FULL_ASSISTANT

    def __init__(
        self,
        config: SherpaConfig,
        *,
        purpose: SherpaExecutionPurpose = SherpaExecutionPurpose.FULL_ASSISTANT,
        turn_detector=None,
        virtual_audio_binder=None,
    ):
        if not isinstance(purpose, SherpaExecutionPurpose):
            raise TypeError("purpose must be a SherpaExecutionPurpose")
        _validate_semantic_hold_reset_config(config)
        self.config = config
        self.execution_purpose = purpose
        # Harness-only exact PipeWire proof. No SherpaConfig field exists, so a
        # production config or enrollment run cannot opt into this authority.
        self._virtual_audio_binder = virtual_audio_binder
        self._virtual_route_stop = threading.Event()
        self._virtual_route_thread: Optional[threading.Thread] = None
        self._virtual_route_failure = ""
        self._virtual_route_failure_lock = threading.Lock()
        self._virtual_route_failure_in_progress = False
        self._cb = EngineCallbacks()
        # Semantic endpointing (smart-endpoint): a turn-completion detector +
        # adaptive policy that the capture loop consults alongside the acoustic
        # endpoint. Built only when enabled, so the disabled default allocates
        # nothing and the decision is byte-identical to the pure acoustic path.
        # ``turn_detector`` may be injected (tests / a future Smart Turn audio
        # model); otherwise the cheap lexical detector is used.
        self._turn_detector = turn_detector
        self._endpoint_policy = None
        if config.endpoint_enabled:
            from ..endpointing import (
                AdaptiveEndpointPolicy,
                EndpointConfig,
                LexicalTurnCompletionDetector,
            )

            self._endpoint_policy = AdaptiveEndpointPolicy(
                EndpointConfig.from_sherpa(config)
            )
            if self._turn_detector is None:
                self._turn_detector = self._build_turn_detector(config)
        # Only consult an audio (prosody) detector once trailing silence reaches
        # this floor -- the decision window -- so the per-block capture loop never
        # pays for it during active speech.
        self._endpoint_prosody_min_silence = float(
            getattr(config, "endpoint_prosody_min_silence", 0.15) or 0.0
        )
        # Optional loudness gate: a running ambient-noise floor (asymmetric EWMA --
        # falls fast to the floor, rises slowly so speech barely lifts it). Only
        # tracked + consulted when input_loudness_margin_db > 0.
        self._input_loudness_margin_db = float(
            getattr(config, "input_loudness_margin_db", 0.0) or 0.0
        )
        self._ambient_rms: float = 0.0
        # Only assemble the utterance audio buffer for the endpoint check when a
        # detector actually consumes it (a prosodic model); the lexical default
        # is text-only, so the capture loop pays nothing.
        self._endpoint_wants_audio = bool(
            self._turn_detector is not None
            and getattr(self._turn_detector, "needs_audio", False)
        )
        self._recognizer = None
        # The raw primary OnlineRecognizer exists only between model build and
        # capture-session transfer. Every online operation and stream lifetime
        # after that transfer belongs to this exact-thread owner.
        self._streaming_decode_session: Optional[
            SherpaStreamingDecodeSession
        ] = None
        self._streaming_decode_owner: Optional[
            SherpaStreamingDecodeOwner
        ] = None
        self._decode_run_sequence = 0
        self._final_recognizer = None
        self._final_verifier = None
        self._final_verifier_lock = threading.Lock()
        self._capture_stt_warmed = False
        self._vad = None
        self._tts = None
        self._kws = None
        self._kws_stream = None
        self._kws_pcm_ledger = _KwsPcmLedger()
        self._kws_continuity_dirty = False
        self._kws_phrase_bindings: tuple[KwsPhraseBinding, ...] = ()
        self._kws_speaker_inference_lock = threading.Lock()
        self._kws_speaker_inference_owner: Optional[KwsSpeakerInferenceOwner] = None
        self._kws_speaker_inference_disabled_epoch: Optional[int] = None
        # Diagnostic count of KWS hits dropped by the own-echo guard in
        # _poll_keywords (the assistant's own TTS saying "stop"/"wait" leaking
        # back through imperfect AEC). Plain attribute, GIL-safe for a counter.
        self._kws_own_echo_suppressions: int = 0
        self._punct = None
        self._hotwords: list[str] = []
        self._stream_in = None
        # Optional session recording (the 16 kHz audio fed to the recognizer,
        # written to WAV so the run can be replayed and frozen into a test).
        self._record_path: Optional[str] = None
        self._recorder = None
        # Full live diagnostics use one composite writer for every model-rate
        # track plus a sample-indexed, transcript-free timeline.  It is enabled
        # only when both established sidecar flags are present; ordinary
        # ``--record`` keeps the legacy single-WAV path.
        self._diagnostic_bundle = None
        self._diagnostic_last_status = "disabled"
        self._diagnostic_last_failure_codes: tuple[str, ...] = ()
        self._diagnostic_spans: dict[tuple[str, int, int, str], object] = {}
        # Optional private diagnostic sidecar: model-rate host input before
        # application gain/AEC/GTCRN, frame-aligned to ``_recorder``. It is
        # evidence only and is never fed back into the active recognizer.
        self._pre_dsp_recorder = None
        # Optional second recorder: the played-back reference (far-end TTS),
        # frame-aligned with the mic recording via a small 16 kHz accumulator so a
        # replay can reproduce the open-speaker barge comparison (see
        # record_playback_reference). None unless recording + the flag is on.
        self._ref_recorder = None
        self._ref_accum = None  # np.float32 ring of pending reference samples
        # Actual mic capture rate (may differ from config.sample_rate when the
        # device won't open at 16 kHz); captured audio is resampled to 16 kHz.
        self._capture_sr = config.sample_rate
        # Stateful anti-aliased resampler (built in start() when the mic opens at
        # a rate other than 16 kHz); None means no resampling needed.
        self._resampler: Optional[AudioResampler] = None
        # Parallel stateful resampler for the PRE-GAIN evidence/calibration tap.
        # It must not share FIR state with the post-gain recognizer path.
        self._pre_gain_resampler: Optional[AudioResampler] = None
        # Actual capture-domain identity. It stays unresolved through _build and
        # is set only after the mic opens and optional AGC calibration completes;
        # speaker enrollment compatibility must never run before this exists.
        self._capture_resolution = None
        # Reader-time capture authority is bound to the exact successful native
        # source generation/device.  A reopened source starts fail-closed until
        # _resolve_capture_domain re-attests that generation.
        self._capture_authority_source_generation: int = -1
        self._capture_authority_source_device = None
        self._capture_voice_comm_applied = False
        # ADR-0082: the last communications-route probe verdict (effects list,
        # aec_active, build) -- surfaced into logs/bundles for route evidence.
        self._comm_capture_verdict: Optional[dict] = None
        # Optional speech denoiser applied to the 16 kHz block after resampling,
        # before the recognizer/embedder/VAD (built in _build when enabled). None
        # -> the capture path is byte-identical to no-denoise.
        self._denoiser = None
        self._aec = None
        self._far_ref = None
        # Always-present-at-runtime playback timeline.  Unlike _far_ref, this
        # exists even when in-app AEC is disabled so reader-time coherence and
        # recording context can be captured without consulting processing time.
        self._playback_ref = None
        self._aec_ref_delay = 0
        # WebRTC-APM flags (set in _build from the canceller the backend returns):
        # always_on => run the APM on every capture block (idle path too) for its
        # NS/AGC/HPF; suppresses_noise => it owns NS, so skip the GTCRN denoiser.
        self._apm_always_on = False
        self._apm_owns_ns = False
        # The active canceller MASKS/suppresses the near-end user during double-talk
        # (the always-on APM's NS, or DTLN's spectral mask) -> the post-AEC residual
        # goes blind to a real talk-over, so the DTD reads the RAW pre-AEC mic + its
        # floor instead. False for a genuinely LINEAR canceller (nlms/headphones)
        # that leaves the user in the residual. Set in _build.
        self._resid_blind = False
        # Parallel NS-OFF APM tap for the recognizer under _apm_owns_ns (fix 2):
        # AEC+RES+HPF on, ML NS off, so near-end words survive for ASR. None on
        # every other backend/profile -> the ASR path aliases the NS-on samples
        # (byte-identical). Built in _build; touched only on the capture thread.
        self._aec_asr = None
        # aec_auto_delay: the operating far->near delay is MEASURED on-device by
        # this calibrator (normalized cross-correlation, correlation-gated) and
        # written into _aec_ref_delay every energetic block; None until built (or
        # when auto-delay is off), in which case _aec_ref_delay holds the seed.
        self._aec_delay_cal: "Optional[AecDelayCalibrator]" = None
        # TTS native rate vs. the rate the speaker actually opened at.
        self._tts_sr = 0
        self._play_sr = 0
        # Callback-owned cumulative sample clock for play_sr -> model-rate
        # reference audio. Replaced only when the native playback domain opens
        # or changes; never recreated per callback/reply.
        self._playback_reference_resampler: Optional[_PlaybackReferenceResampler] = None
        # A SINGLE long-lived DC blocker for the TTS output: its one-pole state
        # carries across chunks AND sentences (a per-sentence reset would re-settle
        # the pole from zero -> an audible low-frequency thump). Lazily built at the
        # output rate; rebuilt only if that rate changes. Touched only by the synth/
        # playback worker thread (serialized), so no lock.
        self._tts_dc_blocker: "Optional[DCBlocker]" = None
        self._tts_dc_sr = 0
        self._capture_thread: Optional[threading.Thread] = None
        # Capture-only MediaSession. When enabled, its reader owns the blocking
        # native read and the established capture thread consumes a bounded PCM
        # mailbox. It has no speech/enrollment/barge policy.
        self._capture_media_session: Optional[CaptureMediaSession] = None
        self._capture_control_lane: Optional[CaptureControlLane] = None
        # Metadata-only acoustic turn identity. Recreated on every engine start
        # so route/session-local monotonic clocks are never compared across runs.
        self._acoustic_turn_tracker: Optional[AcousticTurnTracker] = None
        # Dedicated endpoint-final stage + worker. The process-local stage is
        # created in ``_build`` only when an offline recognizer or verifier is
        # available and ``asr_final_async`` is on. Its short queue is physically
        # bounded; overload retires old work and never sends model decode back
        # onto the capture processor.
        self._final_stage: Optional[RealtimeMediaStage[_FinalWorkItem]] = None
        self._final_thread: Optional[threading.Thread] = None
        self._running = threading.Event()
        self._capture_stopping = threading.Event()
        self._capture_effect_condition = threading.Condition()
        self._capture_epoch = 0
        self._capture_effects = 0
        self._capture_callback_context = threading.local()
        # Set from the first stop instruction until the capture owner + every
        # admitted external side effect quiesce. Output/recorder teardown checks
        # this too: retained capture code must never race freed shared resources.
        self._capture_resource_hold = threading.Event()
        # Recorder disposition is monotonic for one capture epoch. Startup
        # rollback marks evidence incomplete; a late, ambiguously launched
        # owner must never upgrade that bundle to a clean shutdown.
        self._capture_startup_rollback = threading.Event()
        self._playback_stopping = threading.Event()
        self._output_state = OutputState.READY
        self._output_cleanup: Optional[OutputCleanupOwner] = None
        self._output_quarantine = False
        self._output_open_uncertain = False
        self._output_failure_latched = False
        self._output_reset_request: Optional[tuple[int, int]] = None
        self._output_reset_ack: Optional[tuple[int, int]] = None
        self._speaking = threading.Event()
        self._stop_speaking = threading.Event()
        # Per-utterance generation counter (rc-3). Every queued sentence carries
        # the generation current when it was enqueued; a barge-in / stop bumps it
        # (under _gen_lock). A dequeued sentence whose generation is stale (a
        # barge happened after it was enqueued but it slipped past the queue
        # drain) is SKIPPED instead of played -- closing the dequeue->clear race
        # where the shared _stop_speaking flag could be wiped before it bit. The
        # in-flight synthesis guards also check the generation, so a barge that
        # lands while a current sentence is mid-flight aborts it even if the
        # clear-vs-set ordering momentarily wiped _stop_speaking.
        self._speak_gen = 0
        # Silent->speaking run identity. _speak_gen is a cancellation generation
        # and can remain unchanged across naturally separated replies, so both
        # are captured to fence queued PCM from a later playback run.
        self._playback_generation = 0
        self._gen_lock = threading.Lock()
        self._gen_condition = threading.Condition(self._gen_lock)
        self._speaker_gate_state_lock = threading.Lock()
        self._speaker_gate: Optional[SpeakerGate] = None
        self._speaker_gate_incarnation: int = 0
        # Set only after the background engine warm pass completes a real
        # similarity call. Word-cut never pays cold ONNX construction on the
        # 100 ms capture thread; it defers identity-gated authority until this is true.
        self._speaker_gate_warmed: bool = False
        self._speaker_gate_warm_generation: int = 0
        self._speaker_gate_warm_model_generation: Optional[int] = None
        # Sink-attested playback callbacks never run on PortAudio's hard-real-
        # time thread. PlaybackFIFO appends only tiny ownership events; this
        # dispatcher consumes them on a normal daemon thread and invokes the
        # runtime callbacks. The lock serializes request admission/binding with
        # stop so a tag cannot appear in a FIFO just after that FIFO was flushed.
        self._receipt_lock = threading.RLock()
        self._receipt_events: deque[PlaybackFIFOEvent] = deque()
        self._receipt_pending: set[_TrackedPlaybackCall] = set()
        self._receipt_running = threading.Event()
        self._receipt_thread: Optional[threading.Thread] = None
        # Single playback sink: every utterance is queued onto one worker thread
        # so sentences play in order and never overlap (streaming TTS emits many
        # short sentences in quick succession). Bounded so a runaway producer
        # can't grow memory; oldest is dropped under backpressure to stay fresh.
        self._play_q: "queue.Queue[tuple[Optional[str], Optional[Callable[[], None]], int, Optional[dict], Optional[_TrackedPlaybackCall]]]" = queue.Queue(
            maxsize=64
        )
        self._play_thread: Optional[threading.Thread] = None
        # The live PortAudio output stream, shared with stop_speaking() so a
        # barge-in can abort() it -- dropping audio already buffered in the
        # device -- instead of only ceasing to feed it (which leaves the tail
        # playing for hundreds of ms). Guarded by a lock because the playback
        # thread owns its lifecycle while stop_speaking() runs on another thread.
        self._out_stream = None
        self._out_lock = threading.Lock()
        # Playback FIFO between the synthesizer (producer) and the PortAudio
        # output callback (consumer). Allocated at stream open (sized in
        # play_sr samples); None for the scripted/console engines and before the
        # first utterance. The callback DRAINS it and tees the exact played block
        # into the far-end ring -> the ring write head tracks TRUE acoustic
        # playback, which is what brings the far->near lag inside DTLN tolerance.
        self._fifo: Optional[PlaybackFIFO] = None
        # Reusable one-slot output of the FIFO's atomic sample-scope read.
        # Only the single PortAudio callback mutates it; capture observes the
        # separately published immutable audible-onset tuple, never this slot.
        self._playback_read_scope: list[Optional[tuple[int, int]]] = [None]
        # Per-utterance flag: the worker sets it True when it dequeues a reply;
        # the audio callback checks-and-clears it on the first block with real
        # audio to stamp TTS_FIRST_AUDIO at the TRUE first-played instant (a
        # flushed/stopped utterance that never plays audio thus never stamps it).
        self._first_audio_pending: bool = False
        # Preserve the pre-audio word-cut grace from synthesis admission, then
        # re-anchor it at the first real output block of the SAME reply. Separate
        # generation-bound tuples keep a delayed callback from lending its old
        # timestamp to a successor; no blocking lock is added to PortAudio.
        self._playback_onset_at: float = 0.0  # fixture/legacy synth-start fallback
        self._playback_synthesis_onset: Optional[tuple[int, float]] = None
        self._playback_audible_onset: Optional[tuple[int, float]] = None
        # Output-underrun diagnostics (acoustic-artifact hunt): the hard-real-time
        # _audio_cb cannot log, so it just COUNTS blocks where the FIFO ran dry
        # mid-block while speaking -- a gap PortAudio zero-fills, i.e. the audible
        # buzzy/glitchy artifact. The playback loop reports the per-reply delta
        # off-thread. Plain ints -> GIL-atomic, alloc-free, real-time safe.
        self._underrun_blocks: int = 0
        self._underrun_at_reply_start: int = 0
        # Native output callback underflows are reported by PortAudio itself and
        # are distinct from the application FIFO starvation counted above.  Keep
        # a separate RT-safe counter so a device/route scheduling miss is never
        # misdiagnosed as slow TTS (or vice versa).
        self._native_output_underflow_blocks: int = 0
        self._native_output_underflow_at_reply_start: int = 0
        # Dry-gap counter: the partial-read counter above cannot see a block where
        # the FIFO was ALREADY fully empty (n == 0) -- with whole-clip leveler
        # synthesis the audible failure mode is dead air BETWEEN sentences, which
        # the n == 0 carve-out ("normal end-of-utterance") silently absorbs. Count
        # fully-empty blocks only while a sentence is still being produced
        # (_synth_active, set by the playback worker) AND this reply has already
        # played audio (_last_playback_at > 0 excludes the initial synth lead-in,
        # which TTS_FIRST_AUDIO/first_audio_latency already measures). Same
        # GIL-atomic plain-attribute pattern as the underrun pair.
        self._drygap_blocks: int = 0
        self._drygap_at_reply_start: int = 0
        self._synth_active: bool = False
        # Playback-side tts_sr->play_sr resampler (soxr-backed, worker-thread
        # only); None while closed or when the device accepts the TTS rate.
        self._play_resampler: Optional[AudioResampler] = None
        # Fix 5b: self-sizing playback FIFO lead. Seeded from playback_fifo_sec and
        # then DERIVED at runtime from both measured per-reply partial underruns and
        # fully-empty dry gaps -- grow the buffer when either says the reply starved,
        # slow-decay on clean replies. No per-machine constant: it converges to just
        # above THIS box's worst synthesis spike, bounded by a UX ceiling.
        self._playback_fifo_sec_cur: float = float(config.playback_fifo_sec)
        # Input-clipping diagnostic (one-shot WARNING): a mic gain so hot that the
        # ADC rails shreds the waveform -> garbled STT. Detected in the capture
        # heartbeat from the per-block clipped-sample fraction.
        self._clip_warned: bool = False
        # Dead-input escalation (one-shot ERROR + bundle metric): consecutive
        # ~silent heartbeats. A healthy open mic always shows SOME room noise;
        # ~10s of avg_rms < 1e-4 means dead/muted/permission-blocked input and
        # STT cannot work -- the per-beat WARNING scrolls by, this cannot. (A mic
        # that is merely too QUIET for speech is a different fault: verify that
        # one with tools/calibration_suite.py at the OS level.)
        self._silent_beats: int = 0
        self._silent_input_reported: bool = False
        # Result of the optional startup ambient calibration (None until run).
        self._last_calibration: Optional[dict] = None
        self._speech_evidence_profile: Optional[SpeechEvidenceProfile] = None
        self._speech_evidence_calibration_generation: int = 0
        # A changed capture domain is recalibrated online from VAD-quiet,
        # pre-AGC blocks. Normal ASR keeps running; speaker/word-cut authority
        # remains cleared until this bounded operating-point check completes.
        self._recovery_calibration_blocks: list = []
        self._recovery_calibration_target: int = 0
        self._recovery_calibration_retried: bool = False
        # Optional input AGC: lets the user run a low (non-clipping) OS mic and
        # have the captured level normalized to the recognizer's sweet spot.
        c = self.config
        self._input_agc = (
            InputAGC(
                target_rms=c.input_agc_target_rms,
                max_gain=c.input_agc_max_gain,
                noise_floor_rms=c.input_agc_noise_floor_rms,
                rise=c.input_agc_rise,
                fall=c.input_agc_fall,
            )
            if c.input_agc
            else None
        )
        # Serializes access to the single TTS model so the startup warm pass and a
        # live synthesis can never call ``tts.generate`` concurrently (sherpa's
        # OfflineTts is not safe for concurrent generation). Contended only at
        # startup (warm vs the first reply); the playback thread is otherwise the
        # sole synthesizer, so this is uncontended on the hot path.
        self._tts_lock = threading.Lock()
        # Callback support is checked once, under the model lock, before the
        # first callback-eligible synthesis. Only a conclusive callback-less
        # signature selects whole-clip delivery. Errors never downgrade/retry.
        self._tts_can_stream = True
        self._tts_callback_signature: Optional[tuple[int, Optional[bool]]] = None
        # Output-leveler inter-sentence loudness slew state (output_leveler).
        # Carries the applied loudness gain (dB) across sentences so loudness
        # converges smoothly (time-aware, AGC2-style) across a multi-sentence
        # reply instead of jumping per sentence. ``None`` = no utterance leveled
        # yet -> the first sentence SEEDS straight to target (no audible ramp-up);
        # thereafter it holds a float and slews. Only read/written on the synthesis
        # (producer) thread; inert unless tts_output_leveler=True.
        self._tts_level_gain_db = None
        # normalize_rms feed-forward gain (linear) carried from the previous
        # sentence. None until the first whole-clip sentence establishes it.
        # Once set, _synthesize() takes the STREAMING callback path for subsequent
        # sentences and applies this gain per-chunk instead of buffering the whole
        # clip -- reclaiming the low first-audio latency the whole-clip normalize
        # path loses without sacrificing a stable echo floor (the barge gate learns
        # against the played level; adjacent sentences differ by ≤2 dB, which the
        # EWMA absorbs). Only read/written on the synthesis (producer) thread;
        # inert unless tts_target_rms > 0 and tts_output_leveler is False.
        self._tts_normalize_gain: Optional[float] = None
        # Self-interruption suppression (realtime-concurrency-5). An EWMA of the
        # RMS level of the audio currently being played, written by the playback
        # thread and read by the capture thread as the reference level for the
        # unenrolled-conservative barge-in gate. A bare float -- the GIL makes
        # the read/write atomic and a stale sample only nudges a threshold, so
        # no lock is taken on the hot path. Decays to 0 once playback stops.
        self._playback_level: float = 0.0
        # monotonic timestamp of the last callback block that contained real
        # played audio. Used to distinguish a currently audible queued-sentence
        # tail from a stale nonzero _playback_level during a long synth lead-in.
        self._last_playback_at: float = 0.0
        # Duck-then-confirm barge state (barge_confirm_enabled). _duck_gain is
        # applied in-place by the audio callback (1.0 = no duck; bare float, GIL-
        # atomic, written by the capture thread / stop paths). _confirm_until > 0
        # marks an ACTIVE confirm window (monotonic deadline); _confirm_base_text
        # is the recognizer partial at window start so only NEW words count.
        self._duck_gain: float = 1.0
        self._confirm_until: float = 0.0
        self._confirm_base_text: str = ""
        self._confirm_speak_generation: Optional[int] = None
        self._confirm_playback_generation: Optional[int] = None
        # Set under _gen_lock by the exact compare-and-claim linearization.
        # While present, no silent->speaking playback run may be admitted. This
        # lets callbacks (including a reentrant stop_speaking()) run without
        # holding _gen_lock while still preventing them from cutting a later run.
        self._confirmed_barge_claim: Optional[_ConfirmedBargeClaim] = None
        # KWS callbacks can re-enter runtime/playback code, so they cannot hold
        # _gen_lock. This separate claim does not itself stop or advance speech;
        # it only defers a silent->speaking transition until the exact callback
        # returns. Confirmed barges retain their stronger pre-stop claim above.
        self._playback_kws_claim: Optional[_PlaybackKwsClaim] = None
        # A confirmed duck-window command is deliberately left in the normal
        # recognizer stream as its next-final head. The first post-playback VAD
        # block adopts its exact bounded PCM into the ASR segment instead of
        # leaving an unbounded boolean that a later unrelated onset could inherit.
        self._confirm_handoff_stream_live: bool = False
        self._confirm_handoff_pending: Optional[_ConfirmedBargeHandoff] = None
        self._confirm_input_cause: SourceCause | None = None
        self._confirm_input_cause_bound = False
        self._confirm_primary_pcm: list[np.ndarray] = []
        self._confirm_alternate_pcm: list[np.ndarray] = []
        self._confirm_primary_samples: int = 0
        self._confirm_alternate_samples: int = 0
        self._confirm_invocations: int = 0
        self._confirm_feed_sample_limit: int = 0
        self._confirm_sample_limit: int = 0
        self._confirm_invocation_limit: int = 0
        self._confirm_sample_rate: int = 0
        self._confirm_last_at: Optional[float] = None
        self._confirm_window_sec: float = 0.0
        self._confirm_retry_suppress_sec: float = 0.0
        self._confirm_audio_started_at: Optional[float] = None
        self._confirm_audio_ended_at: Optional[float] = None
        # Continuous no-duck word-cut state (barge_word_cut_enabled). Detection
        # uses a DEDICATED playback-time recognizer stream; the normal ASR stream
        # is never contaminated by own echo. _word_cut_base advances when a
        # partial reads like own speech, so only NEW text can cut.
        self._word_cut_base: str = ""
        self._word_cut_fed_stream: bool = False
        # Consecutive VAD-quiet playback blocks (word-cut burst-reset debounce).
        self._word_cut_quiet_run: int = 0
        # Consecutive post-EC blocks above the calibrated energy fallback floor.
        self._word_cut_energy_run: int = 0
        # Private virtual-harness clock edge. This is independent of the
        # fallback run: Silero-positive blocks are onset evidence but must not
        # warm fallback admission.
        self._virtual_near_end_above: bool = False
        # PCM for the CURRENT VAD speech burst only, in the exact post-EC/
        # denoised domain handed to the streaming recognizer. Own-speech folds
        # and real burst boundaries clear it. A confirmed cut (or safe natural
        # reply-tail handoff) moves it to _word_cut_pending_pcm, resets the normal
        # ASR stream, and replays ONLY these candidate blocks into it. The pending
        # copy is then spliced once into the normal utterance buffer so the
        # second-pass recognizer, floor gate, and speaker-ID see the same pre-roll.
        self._word_cut_candidate_pcm: deque = deque()
        self._word_cut_candidate_samples: int = 0
        self._word_cut_candidate_input_cause: SourceCause | None = None
        self._word_cut_candidate_input_bound = False
        self._word_cut_candidate_observed_samples: int = 0
        self._word_cut_speaker_last_decision_observed_samples: int = 0
        self._word_cut_candidate_speaker_authorized: bool = False
        self._word_cut_vad_preroll_pcm: deque = deque()
        self._word_cut_vad_preroll_samples: int = 0
        self._word_cut_pending_pcm: deque = deque()
        self._word_cut_pending_samples: int = 0
        self._word_cut_pending_input_cause: SourceCause | None = None
        self._word_cut_pending_offline_recovery: bool = False
        self._word_cut_last_replay_ok: bool = False
        # A natural reply boundary is not permission to bypass the four-word
        # echo-safety floor. Novel sub-floor text is staged here and promoted
        # only if the SAME speech burst gains another word on VAD-active audio
        # after playback. Endpoint/silence without continuation discards it.
        self._word_cut_tail_staged: bool = False
        self._word_cut_tail_words: int = 0
        self._word_cut_tail_text: str = ""
        self._word_cut_tail_deadline: float = 0.0
        self._word_cut_tail_vad_reset_ok: bool = False
        # ADR-0013 word-cut funnel telemetry, per reply (capture-thread only).
        # Counters accumulate in _barge_word_cut_step and are emitted as ONE
        # "word-cut funnel:" INFO line at reply end -- the live failure
        # run-20260706-231226 was undiagnosable because this path was silent:
        # zero words could mean canceller-suppressed voice, a starved VAD gate,
        # or a decode failure, and the bundle couldn't tell them apart.
        self._wc_stats: dict = {}
        self._wc_win: dict = {}
        self._wc_reply_active: bool = False
        # Set only after the actually opened capture selector is verified as an
        # OS echo-cancel route. A recovery to an unverified fallback disables
        # word-cut immediately; raw-mic text must never become barge authority.
        self._word_cut_route_verified: bool = False
        # Broader playback-time authority for consumers such as KWS. Unlike
        # normal route provenance, this is true only when capture is actually on
        # a required, verified OS echo-cancel/voice-communications path.
        self._os_echo_route_verified: bool = False
        # Recently ENQUEUED sentences (post-markup, what will be synthesized) +
        # the one audibly playing right now: the echo filter for confirm-window
        # partials -- transcribed text that reads like these is the assistant's
        # own (ducked) echo, not the user. _now_playing is authoritative (a long
        # reply enqueues more sentences than any ring holds); the ring is wide so
        # the just-finished sentences' echo tails are also covered. Appended by
        # speak() (bus thread) / the playback worker, read by the capture thread;
        # GIL-safe for this diagnostic use.
        self._recent_spoken: deque = deque(maxlen=32)
        self._now_playing: str = ""
        # Echo observations collected DURING a confirm window (raw_rms,
        # resid_rms, incoherent_fraction per block). An UNCONFIRMED window is
        # verified echo-only evidence -- exactly the diet the DTD charts starve
        # for on a box whose TTS echo always reads as VAD-speech (the
        # observe_echo tap requires VAD-quiet). Fed to the charts on expiry so
        # the echo level is LEARNED and the trigger flood decays instead of
        # re-ducking every few seconds (live: 14 triggers/45s, run-223217).
        self._confirm_echo_obs: list = []
        # Auto-calibrated post-AEC residual echo+noise floor (capture thread only),
        # learned online DURING playback by _update_playback_floor. The barge gate
        # (when AEC is on) requires a real interrupt to stand
        # barge_in_residual_margin_db ABOVE this, so the assistant's own cancelled
        # echo -- which sits at the floor -- cannot self-interrupt at any speaker
        # volume. Persists across turns (the echo level tracks the ~constant speaker
        # volume) so it is ready immediately, with no per-turn re-climb that early
        # echo could exploit. Unlike _ambient_rms (the QUIET floor, which freezes
        # the instant playback echo arrives and so stays at the quiet level), this
        # one deliberately tracks the echo level present during playback.
        self._playback_floor_rms: float = 0.0
        # The same echo-only floor measured on the RAW pre-AEC mic. The barge
        # energy-confirmation uses THIS instead of the post-AEC residual: DTLN
        # suppresses the near-end (user) voice during double-talk, so the residual
        # does not rise on a real talk-over, but the raw mic does (the user's
        # energy adds on top of the echo). See _looks_like_user / the capture loop.
        self._raw_playback_floor_rms: float = 0.0
        # Scale-invariant reference-coherence barge-in detector (the PRIMARY
        # discriminator; the level margin above is only a fallback). Built in
        # _build() when coherence_barge_in_enabled and scipy is present; fed the
        # played TTS from the playback thread and queried from the capture thread.
        self._echo_coherence: Optional[EchoCoherenceDetector] = None
        # Device-adaptive fused double-talk detector (raw + residual + coherence as
        # self-calibrated z-scores; no fixed margin). Built in _build() when
        # coherence + AEC are on (the open-speaker case); else the legacy coherence/
        # level path runs. See core/engines/_dtd.py.
        self._dtd: Optional[AdaptiveDTD] = None
        # monotonic deadline until which barge-in triggers are debounced (set
        # after a barge-in fires or when a watchdog storm is reported).
        self._barge_in_suppressed_until: float = 0.0
        # monotonic stamp of the most recent _speaking->clear (a turn ended or a
        # barge cancelled it). The L2 refractory (barge_in_refractory_sec) reads it
        # to suppress an immediate re-fired barge on the cancelled tail's echo.
        # Plain float, GIL-atomic, no lock -- same idiom as _barge_in_suppressed_until.
        self._last_speaking_end: float = 0.0
        # Latch: once a barge-in has fired during the CURRENT speaking run, do
        # not emit another on_barge_in for the same run -- open speakers with no
        # AEC make the VAD re-fire ~12x/utterance on self-echo, each one
        # cancelling the (already-cancelled) turn. The 0.5s suppress window above
        # only debounces; this latch hard-caps it to one interrupt per run. Reset
        # in _playback_loop on the silent->speaking transition (a genuinely new
        # reply), so a fresh interruption after the assistant goes idle still
        # fires. Dormant while barge_in_enabled is False (the watch is skipped).
        self._barge_in_fired_this_run: bool = False
        # Cross-thread one-shot: the playback loop sets this True on the silent->
        # speaking transition; the capture loop consumes it to clear the
        # BargeSustain window so the prior reply's tail/onset echo can't prime a
        # 2-fire burst into the new reply (the run-20260609-234435 self-interrupt).
        # BargeSustain lives in the capture-loop scope, so it can't be reset from
        # the playback thread directly -- this flag bridges the two. GIL-atomic
        # bool, same lock-free idiom as _barge_in_fired_this_run.
        self._barge_sustain_reset_pending: bool = False

    def set_record_path(self, path: Optional[str]) -> None:
        """Record this session's recognizer-rate audio to ``path`` (WAV)."""
        self._record_path = path

    def _recognized_text_logging_enabled(self) -> bool:
        """Return whether recognized private text may enter process logs."""

        return self.execution_purpose is SherpaExecutionPurpose.FULL_ASSISTANT

    @staticmethod
    def _diagnostic_sidecar_path(record_path: str, suffix: str) -> str:
        root = record_path[:-4] if record_path.lower().endswith(".wav") else record_path
        return f"{root}.{suffix}"

    @property
    def diagnostic_status(self) -> dict[str, object]:
        """Aggregate-only state safe to copy into the private run summary."""
        bundle = self._diagnostic_bundle
        if bundle is not None:
            return {
                "status": bundle.manifest_status.value,
                "failure_codes": list(bundle.failure_codes),
            }
        return {
            "status": self._diagnostic_last_status,
            "failure_codes": list(self._diagnostic_last_failure_codes),
        }

    def record_diagnostic_observation(self, observation) -> bool:
        """Non-blockingly offer one already-sanitized runtime observation."""
        bundle = self._diagnostic_bundle
        if bundle is None:
            return False
        try:
            return bool(bundle.observe(observation))
        except Exception:  # noqa: BLE001 - diagnostics cannot break voice behavior
            try:
                bundle.invalidate("observation_error")
            except Exception:  # noqa: BLE001 - retain the voice path
                pass
            log.warning("diagnostic observation rejected", exc_info=True)
            return False

    def invalidate_diagnostics(self, code: str) -> None:
        """Fail the active private bundle closed using its fixed vocabulary."""
        bundle = self._diagnostic_bundle
        if bundle is not None:
            bundle.invalidate(code)

    def _open_recorders(self) -> None:
        """Open the configured primary recording and its optional sidecars."""
        if not self._record_path:
            return
        import numpy as np

        from ..recorder import WavRecorder, sidecar_wav_path

        try:
            if (
                self.config.record_pre_dsp_reference
                and self.config.record_playback_reference
            ):
                from ..diagnostic_bundle import (
                    DiagnosticTrack,
                    EndpointReplayConfig,
                    SynchronizedDiagnosticBundle,
                )
                from ..endpointing import EndpointConfig

                endpoint_config = (
                    self._endpoint_policy.replay_config
                    if self._endpoint_policy is not None
                    # No live policy exists when endpointing is disabled. Keep
                    # dormant user knobs out of the evidence contract and use
                    # the canonical inert configuration instead.
                    else EndpointConfig()
                )
                pause_samples = (
                    self._endpoint_policy.replay_pause_samples()
                    if self._endpoint_policy is not None
                    else ()
                )
                endpoint_replay_v2 = (
                    {
                        "semantic_hold_reset_enabled": True,
                        "rule3_min_utterance_length_sec": float(
                            self.config.asr_rule3_min_utterance_length
                        ),
                    }
                    if self.config.endpoint_reset_on_semantic_hold
                    else {}
                )
                endpoint_replay_config = EndpointReplayConfig(
                    algorithm=(
                        "adaptive_endpoint_v2"
                        if self.config.endpoint_reset_on_semantic_hold
                        else "adaptive_endpoint_v1"
                    ),
                    enabled=self._endpoint_policy is not None,
                    min_silence_sec=endpoint_config.min_silence_sec,
                    max_silence_sec=endpoint_config.max_silence_sec,
                    complete_threshold=endpoint_config.complete_threshold,
                    incomplete_threshold=endpoint_config.incomplete_threshold,
                    high_confidence_floor=endpoint_config.high_confidence_floor,
                    high_confidence_score=endpoint_config.high_confidence_score,
                    adaptive_floor=endpoint_config.adaptive_floor,
                    pause_window=endpoint_config.pause_window,
                    pause_quantile=endpoint_config.pause_quantile,
                    pause_margin=endpoint_config.pause_margin,
                    pause_min_samples=endpoint_config.pause_min_samples,
                    initial_pause_samples_sec=pause_samples,
                    **endpoint_replay_v2,
                )

                path_by_role = {
                    DiagnosticTrack.MODEL_PRE_GAIN_TAP: sidecar_wav_path(
                        self._record_path, "pre-dsp"
                    ),
                    DiagnosticTrack.MODEL_GATE_PCM: self._record_path,
                    DiagnosticTrack.MODEL_ASR_TAP: sidecar_wav_path(
                        self._record_path, "asr"
                    ),
                    DiagnosticTrack.PLAYBACK_REFERENCE_READER_SNAPSHOT: sidecar_wav_path(
                        self._record_path, "ref"
                    ),
                }
                timeline_path = self._diagnostic_sidecar_path(
                    self._record_path, "timeline.jsonl"
                )
                manifest_path = self._diagnostic_sidecar_path(
                    self._record_path, "diagnostic.json"
                )
                final_model_input_path = self._diagnostic_sidecar_path(
                    self._record_path, "final-input.f32le"
                )
                self._diagnostic_bundle = SynchronizedDiagnosticBundle(
                    path_by_role,
                    timeline_path,
                    manifest_path,
                    self.config.sample_rate,
                    endpoint_replay_config=endpoint_replay_config,
                    final_model_input_path=final_model_input_path,
                )
                self._diagnostic_last_status = "open"
                self._diagnostic_last_failure_codes = ()
                self._diagnostic_spans.clear()
                self._ref_accum = np.zeros(0, dtype="float32")
                log.info("recording model gate PCM -> %s", self._record_path)
                log.info(
                    "recording model-rate pre-gain tap -> %s",
                    path_by_role[DiagnosticTrack.MODEL_PRE_GAIN_TAP],
                )
                log.info(
                    "recording continuous selected ASR tap (PCM16 replay) -> %s",
                    path_by_role[DiagnosticTrack.MODEL_ASR_TAP],
                )
                log.info(
                    "recording exact final-selection inputs (f32le) -> %s",
                    final_model_input_path,
                )
                log.info(
                    "recording unmodified reader-time playback reference -> %s",
                    path_by_role[DiagnosticTrack.PLAYBACK_REFERENCE_READER_SNAPSHOT],
                )
                log.info("recording synchronized voice timeline -> %s", timeline_path)
                return
            self._recorder = WavRecorder(self._record_path, self.config.sample_rate)
            log.info("recording session audio -> %s", self._record_path)
            if self.config.record_pre_dsp_reference:
                pre_dsp_path = sidecar_wav_path(self._record_path, "pre-dsp")
                self._pre_dsp_recorder = WavRecorder(
                    pre_dsp_path, self.config.sample_rate
                )
                log.info("recording pre-DSP input reference -> %s", pre_dsp_path)
            if self.config.record_playback_reference:
                ref_path = sidecar_wav_path(self._record_path, "ref")
                self._ref_recorder = WavRecorder(ref_path, self.config.sample_rate)
                self._ref_accum = np.zeros(0, dtype="float32")
                log.info("recording playback reference (replay) -> %s", ref_path)
        except BaseException:
            self._close_recorders(log_completed=False)
            raise

    @staticmethod
    def _align_recording_frame(samples, length: int):
        """Return exactly ``length`` float32 samples for a sibling sidecar.

        The launcher's OS-EC path is naturally one-to-one. Low-level callers
        may enable an in-app processor whose frame contract differs, so crop or
        silence-pad only the diagnostic sibling rather than letting its timeline
        drift from the recognizer recording.
        """
        import numpy as np

        frame = np.asarray(samples, dtype="float32").reshape(-1)
        if frame.shape[0] == length:
            return frame
        if frame.shape[0] > length:
            return frame[:length]
        return np.pad(frame, (0, length - frame.shape[0]))

    def _write_recording_frame(
        self,
        pre_dsp_samples,
        processed_samples,
        *,
        asr_input_samples=None,
        captured_reference=None,
        captured=None,
    ):
        """Write one aligned post/pre-DSP/reference recording coordinate."""
        import numpy as np

        processed = np.asarray(processed_samples, dtype="float32").reshape(-1)
        bundle = self._diagnostic_bundle
        if bundle is not None:
            try:
                if captured is None:
                    raise ValueError("capture coordinate is required")
                from ..diagnostic_bundle import CaptureCoordinate, DiagnosticTrack

                gap = captured.gap_before
                gap_fields = {}
                if gap is not None:
                    gap_fields = {
                        "gap_reason": gap.reason.value,
                        "gap_prior_generation": int(gap.prior_generation),
                        "gap_generation": int(gap.generation),
                        "gap_first_dropped_sequence": gap.first_dropped_sequence,
                        "gap_last_dropped_sequence": gap.last_dropped_sequence,
                        "gap_dropped_frames": int(gap.dropped_frames),
                        "gap_dropped_samples": int(gap.dropped_samples),
                    }
                coordinate = CaptureCoordinate(
                    sequence=int(captured.sequence),
                    sample_rate_hz=int(captured.sample_rate_hz),
                    captured_started_at=float(captured.captured_started_at),
                    captured_at=float(captured.captured_at),
                    capture_epoch=int(captured.capture_epoch),
                    source_generation=int(captured.source_generation),
                    capture_generation=int(captured.capture_generation),
                    source_sample_start=int(captured.source_sample_start),
                    source_sample_end=int(captured.source_sample_end),
                    **gap_fields,
                )
                actual_asr = (
                    processed
                    if asr_input_samples is None
                    else np.asarray(asr_input_samples, dtype="float32").reshape(-1)
                )
                pre_dsp = np.asarray(pre_dsp_samples, dtype="float32").reshape(-1)
                reference = self._take_reference_frame(
                    processed.shape[0],
                    captured_reference=captured_reference,
                    align_captured=False,
                )
                return bundle.write_frame(
                    {
                        DiagnosticTrack.MODEL_PRE_GAIN_TAP: pre_dsp,
                        DiagnosticTrack.MODEL_GATE_PCM: processed,
                        DiagnosticTrack.MODEL_ASR_TAP: actual_asr,
                        DiagnosticTrack.PLAYBACK_REFERENCE_READER_SNAPSHOT: reference,
                    },
                    coordinate,
                )
            except Exception:  # noqa: BLE001 - evidence cannot stop capture
                try:
                    bundle.invalidate("capture_integration_error")
                except Exception:  # noqa: BLE001 - retain the original voice path
                    pass
                log.warning("synchronized diagnostic frame rejected", exc_info=True)
                return None

        if self._recorder is None:
            return None
        if self._pre_dsp_recorder is not None:
            self._pre_dsp_recorder.write(
                self._align_recording_frame(pre_dsp_samples, processed.shape[0])
            )
        self._recorder.write(processed)
        if self._ref_recorder is not None:
            self._write_reference_frame(
                processed.shape[0],
                captured_reference=captured_reference,
            )
        return None

    def _close_recorders(self, *, log_completed: bool) -> None:
        """Close every recording owned by this engine exactly once."""
        bundle = self._diagnostic_bundle
        if bundle is not None:
            try:
                manifest_path = bundle.close(clean_shutdown=log_completed)
                self._diagnostic_last_status = bundle.manifest_status.value
                self._diagnostic_last_failure_codes = bundle.failure_codes
                if log_completed:
                    log.info(
                        "recorded synchronized diagnostic bundle (%s) -> %s",
                        self._diagnostic_last_status,
                        manifest_path,
                    )
            except Exception:  # noqa: BLE001 - cleanup must continue
                self._diagnostic_last_status = "publish_failed"
                self._diagnostic_last_failure_codes = bundle.failure_codes
                log.exception("could not close synchronized diagnostic bundle")
            finally:
                # Preserve a bounded background finalizer so status polling can
                # observe its eventual terminal result after close() times out.
                if self._diagnostic_last_status != "finalizing":
                    self._diagnostic_bundle = None
                self._diagnostic_spans.clear()
                self._ref_accum = None
            return
        owned = (
            ("_recorder", "session audio"),
            ("_pre_dsp_recorder", "pre-DSP input reference"),
            ("_ref_recorder", "playback reference"),
        )
        for attribute, label in owned:
            recorder = getattr(self, attribute)
            if recorder is None:
                continue
            if log_completed:
                try:
                    if attribute == "_recorder":
                        log.info(
                            "recorded %.1fs of session audio -> %s",
                            recorder.seconds,
                            recorder.path,
                        )
                    else:
                        log.info("recorded %s -> %s", label, recorder.path)
                except Exception:  # noqa: BLE001 - close every private artifact
                    log.warning("could not summarize %s recording", label)
            try:
                recorder.close()
            except Exception:  # noqa: BLE001 - one sidecar cannot strand siblings
                log.exception("could not close %s recording", label)
            finally:
                setattr(self, attribute, None)
        self._ref_accum = None

    def _accumulate_reference(self, blk, sr: int) -> None:
        """Append one played reference block (resampled to 16 kHz) to the
        frame-aligned reference accumulator. Cheap; only while speaking + the
        reference recorder is on (record_playback_reference). Unused when the
        FarEndRing is available (AEC on) -- _write_reference_frame reads that
        directly, so skip to keep the accumulator from growing."""
        import numpy as np

        if self._ref_accum is None or self._far_ref is not None:
            return
        ref16 = (
            _resample_linear(blk, sr, self.config.sample_rate)
            if sr != self.config.sample_rate
            else np.asarray(blk, dtype="float32").reshape(-1)
        )
        self._ref_accum = np.concatenate(
            [self._ref_accum, np.asarray(ref16, dtype="float32").reshape(-1)]
        )
        # Defensive: push~=pop in balance, but never grow unbounded on a stall.
        cap = self.config.sample_rate * 5
        if self._ref_accum.shape[0] > cap:
            self._ref_accum = self._ref_accum[-cap:]

    def _take_reference_frame(
        self,
        n: int,
        *,
        captured_reference=None,
        align_captured: bool = True,
    ):
        """Return the reader-time playback reference for one capture block.

        When AEC is on the FarEndRing exists: read it at delay 0 -- the EXACT
        true-playback-aligned far-end the canceller reads -- so a replay can sweep
        the delay and recover the live operating reference delay (the configured
        seed until an auto-delay estimate is accepted; calibratable headlessly).
        The coherence-queue accumulator's timeline cannot do that. Without AEC, fall back
        to the accumulator (the coherence reference, for barge replay)."""
        import numpy as np

        if captured_reference is not None:
            captured = np.asarray(captured_reference, dtype="float32").reshape(-1)
            return (
                self._align_recording_frame(captured, n)
                if align_captured
                else captured
            )
        if self._far_ref is not None:
            out = np.asarray(self._far_ref.read(n, 0), dtype="float32").reshape(-1)
            if out.shape[0] < n:
                out = np.concatenate([out, np.zeros(n - out.shape[0], dtype="float32")])
            return out[:n]
        if self._ref_accum is None:
            return np.zeros(n, dtype="float32")
        if self._ref_accum.shape[0] >= n:
            out, self._ref_accum = self._ref_accum[:n], self._ref_accum[n:]
        else:
            pad = np.zeros(n - self._ref_accum.shape[0], dtype="float32")
            out, self._ref_accum = (
                np.concatenate([self._ref_accum, pad]),
                np.zeros(0, dtype="float32"),
            )
        return out

    def _write_reference_frame(self, n: int, *, captured_reference=None) -> None:
        """Write exactly ``n`` reference samples for the legacy sidecar path."""
        if self._ref_recorder is None:
            return
        self._ref_recorder.write(
            self._take_reference_frame(
                n,
                captured_reference=captured_reference,
                align_captured=True,
            )
        )

    def _clear_playback_reference(self) -> None:
        """Clear each live timeline ring once (AEC may alias the generic ring)."""

        seen: set[int] = set()
        for reference in (self._far_ref, self._playback_ref):
            if reference is None or id(reference) in seen:
                continue
            seen.add(id(reference))
            reference.clear()

    def _require_kws_speaker_inference_idle_before_mutation(self) -> None:
        """Reap this engine's finished task, then fence any process-wide owner."""

        lock = getattr(self, "_kws_speaker_inference_lock", None)
        context = lock if lock is not None else nullcontext()
        with context:
            owner = getattr(self, "_kws_speaker_inference_owner", None)
            if owner is not None:
                if not owner.try_reap():
                    raise RuntimeError(
                        "cannot rebuild or start while KWS speaker inference "
                        "may still be live"
                    )
                if getattr(self, "_kws_speaker_inference_owner", None) is owner:
                    self._kws_speaker_inference_owner = None
        require_kws_speaker_inference_idle()

    def _abandon_owned_kws_speaker_inference(self) -> None:
        """Wake capture and revoke this engine's exact task without joining it."""

        lock = getattr(self, "_kws_speaker_inference_lock", None)
        context = lock if lock is not None else nullcontext()
        with context:
            owner = getattr(self, "_kws_speaker_inference_owner", None)
            if owner is not None:
                owner.abandon(KwsSpeakerInferenceOutcome.STOPPED)

    def _reap_finished_owned_kws_speaker_inference(self) -> bool:
        """Release a returned exact task without waiting; retain live owners."""

        lock = getattr(self, "_kws_speaker_inference_lock", None)
        context = lock if lock is not None else nullcontext()
        with context:
            owner = getattr(self, "_kws_speaker_inference_owner", None)
            if owner is None:
                owner = current_kws_speaker_inference_owner()
                if owner is None:
                    return True
            if not owner.try_reap():
                return False
            if getattr(self, "_kws_speaker_inference_owner", None) is owner:
                self._kws_speaker_inference_owner = None
            return True

    def _kws_speaker_inference_is_disabled(self, capture_epoch: int) -> bool:
        lock = getattr(self, "_kws_speaker_inference_lock", None)
        context = lock if lock is not None else nullcontext()
        with context:
            return bool(
                type(capture_epoch) is int
                and getattr(self, "_kws_speaker_inference_disabled_epoch", None)
                == capture_epoch
            )

    def _latch_kws_speaker_inference_disabled(self, capture_epoch: int) -> None:
        lock = getattr(self, "_kws_speaker_inference_lock", None)
        context = lock if lock is not None else nullcontext()
        with context:
            if (
                type(capture_epoch) is int
                and getattr(self, "_capture_epoch", None) == capture_epoch
            ):
                self._kws_speaker_inference_disabled_epoch = capture_epoch

    def _kws_speaker_publication_is_current(
        self,
        authority: _KwsControlAuthority,
        claim: _PlaybackKwsClaim,
        deadline: float,
    ) -> bool:
        """Final in-effect deadline/authority check before terminalization."""

        if time.monotonic() >= deadline:
            self._latch_kws_speaker_inference_disabled(authority.capture_epoch)
            return False
        if not self._kws_control_authority_is_current(authority):
            return False
        with self._gen_lock:
            current = bool(
                self._playback_kws_claim is claim
                and authority.speak_generation == self._speak_gen
                and authority.playback_generation == self._playback_generation
                and authority.speaking is self._speaking.is_set()
            )
        if not current:
            return False
        if time.monotonic() >= deadline:
            self._latch_kws_speaker_inference_disabled(authority.capture_epoch)
            return False
        return True

    # --- lazy model construction ---
    @guard_kws_speaker_inference_mutation
    def _build(self) -> None:
        self._require_kws_speaker_inference_idle_before_mutation()
        c = self.config
        capture_only = self.execution_purpose is SherpaExecutionPurpose.STT_CAPTURE_ONLY
        self._capture_stt_warmed = False
        prior_decode_owner = self._streaming_decode_owner
        if prior_decode_owner is not None:
            owner_snapshot = prior_decode_owner.snapshot()
            if owner_snapshot.state not in (
                DecodeOwnerState.CLOSED,
                DecodeOwnerState.FAILED,
            ) or not owner_snapshot.session_closed:
                raise RuntimeError(
                    "cannot rebuild while the streaming decode owner is live"
                )
            self._streaming_decode_owner = None
        prior_decode_session = self._streaming_decode_session
        if prior_decode_session is not None:
            if not prior_decode_session.closed:
                raise RuntimeError(
                    "cannot rebuild while the streaming decode owner is live"
                )
            self._streaming_decode_session = None
        retire_endpoint_models(self, getattr(self, "_final_recognizer", None), getattr(self, "_final_verifier", None))
        require_endpoint_models_retired(self)
        # Every admitted build derives optional audio roles from the builders
        # that succeed for THIS run.  A current AEC/detector fail-open (or a
        # disabled option) must not inherit ownership, masking, calibration, or
        # detector state from the previous run.
        self._echo_coherence = None
        self._dtd = None
        self._aec_ref_delay = 0
        self._aec_delay_cal = None
        self._apm_always_on = False
        self._apm_owns_ns = False
        self._resid_blind = False
        self._aec_asr = None
        # Re-evaluate optional identity from the current files/config on every
        # build.  A removed enrollment reference must not retain a previously
        # allocated gate (or its lazy native extractor) across engine restarts.
        self._replace_speaker_gate(None)
        self._recognizer = build_recognizer(c)
        # Optional offline second-pass recognizer for the final transcript.
        self._final_recognizer = build_final_recognizer(c)
        if self._final_recognizer is not None:
            log.info(
                "second-pass final ASR: %s (%s)", c.asr_final_backend, c.asr_final_model
            )
        self._final_verifier = build_final_verifier(c)
        if self._final_verifier is not None:
            log.info(
                "independent final ASR verifier: %s",
                c.asr_final_verifier_backend,
            )
        self._maybe_setup_async_final()
        self._vad = build_vad(c)
        # Scale-invariant reference-coherence barge-in detector (volume-
        # independent, zero-enrollment). Fails open to the level gate if scipy
        # is somehow unavailable, so start() never crashes on a partial install.
        if c.coherence_barge_in_enabled:
            det = EchoCoherenceDetector(
                c.sample_rate,
                voiced_band=tuple(c.coherence_voiced_band_hz),
                ring_ms=c.coherence_ring_ms,
                max_delay_ms=c.coherence_max_delay_ms,
                nperseg=c.coherence_nperseg,
                margin_delta=c.coherence_margin_delta,
                confirm_frames=c.coherence_confirm_frames,
                warmup_frames=c.coherence_warmup_frames,
                sigma_k=c.coherence_sigma_k,
                baseline_alpha=c.coherence_baseline_alpha,
                var_alpha=c.coherence_var_alpha,
                provisional_baseline=c.coherence_provisional_baseline,
            )
            if det.available:
                self._echo_coherence = det
                log.info(
                    "coherence barge-in ACTIVE (scale-invariant, no enrollment; "
                    "band %s Hz, margin delta %.2f, confirm %d frames)",
                    c.coherence_voiced_band_hz,
                    c.coherence_margin_delta,
                    c.coherence_confirm_frames,
                )
            else:
                log.warning(
                    "coherence barge-in requested but scipy unavailable; "
                    "falling back to the level-margin gate"
                )
        # Capture evidence must not construct any playback model. Callback
        # capability belongs to this model, not a previously stopped build.
        self._tts = None if capture_only else build_tts(c)
        self._tts_can_stream = True
        self._tts_callback_signature = (id(self._tts), None)
        # Speech denoiser (None unless denoise_enabled AND a model path is set).
        # build_denoiser fails open (returns None) on a bad path so start() never
        # crashes; the capture-loop branch is skipped when this is None.
        self._denoiser = build_denoiser(c)
        if self._denoiser is not None:
            log.info("speech denoiser ACTIVE on the capture path (16 kHz, GTCRN)")
        # AEC (None unless aec_enabled). Built like the denoiser, fails open. The
        # far-end ring is fed by the playback thread and read at the configured
        # speaker->mic delay; only allocated when AEC is on.
        self._aec = build_aec(c)
        self._playback_ref = FarEndRing()
        self._far_ref = self._playback_ref if self._aec is not None else None
        self._playback_reference_resampler = None
        if self._aec is not None:
            self._aec_ref_delay = int(c.sample_rate * c.aec_ref_delay_ms / 1000)
            # Runtime delay auto-calibration: measure the true speaker->mic delay
            # on-device (aec_ref_delay_ms is only the seed until the first accepted
            # estimate). Bounds are physics, not per-machine tuning.
            if c.aec_auto_delay:
                self._aec_delay_cal = AecDelayCalibrator(
                    c.sample_rate,
                    seed_delay_samples=self._aec_ref_delay,
                    window_ms=c.aec_delay_window_ms,
                    min_corr=c.aec_delay_min_corr,
                    max_delay_ms=c.aec_delay_max_ms,
                )
            # The WebRTC-APM backend tags itself with these (absent on nlms/dtln).
            self._apm_always_on = bool(getattr(self._aec, "always_on", False))
            self._apm_owns_ns = self._apm_always_on and bool(
                getattr(self._aec, "suppresses_noise", False)
            )
            # A masking canceller (APM-NS or DTLN) suppresses the near-end user in
            # the residual, so the DTD residual feature + floor read the raw mic.
            self._resid_blind = self._apm_owns_ns or bool(
                getattr(self._aec, "suppresses_nearend", False)
            )
            # Fix 2: when the always-on APM owns NS, build a second AEC tap with the
            # ML NS OFF, for the recognizer only. Its echo model converges to the
            # same solution (identical near/far inputs, same delay), so it just
            # keeps the near-end words the primary's NS erases.
            if self._apm_owns_ns and c.apm_asr_relax_ns:
                self._aec_asr = build_aec(c, ns_override=False)
                if self._aec_asr is not None:
                    log.info(
                        "ASR relaxed-NS tap ACTIVE (recognizer reads AEC+RES+HPF "
                        "with ML noise-suppression OFF; barge/floor/speaker gates "
                        "keep the NS-on signal)"
                    )
            log.info(
                "AEC ACTIVE on the capture path (16 kHz, backend=%s, ref_delay=%dms"
                "%s, apm_always_on=%s)",
                c.aec_backend,
                c.aec_ref_delay_ms,
                " [seed; auto-calibrated at runtime]" if c.aec_auto_delay else "",
                self._apm_always_on,
            )
        # Device-adaptive fused double-talk detector: the open-speaker barge trigger.
        # Built only when coherence + AEC are both on (it fuses the coherence
        # incoherent-fraction with the raw-mic + post-AEC residual energy). With no
        # AEC (headphones / echo-free) the legacy coherence-alone path handles it.
        if c.dtd_enabled and self._echo_coherence is not None and self._aec is not None:
            self._dtd = AdaptiveDTD(
                k=c.dtd_k,
                weights=(c.dtd_weight_raw, c.dtd_weight_resid, c.dtd_weight_coh),
                confirm_frames=c.dtd_confirm_frames,
                warmup_frames=c.dtd_warmup_frames,
                chart_rel_floor=c.dtd_chart_rel_floor,
                chart_z_freeze=c.dtd_chart_z_freeze,
                chart_robust_seed=c.dtd_chart_robust_seed,
                chart_freeze_limit=c.dtd_chart_freeze_limit,
                persistent_charts=c.dtd_chart_persist,
            )
            log.info(
                "adaptive barge-in (fused z-score DTD) ACTIVE: K=%.1f weights=(%.1f,%.1f,%.1f) "
                "confirm=%d -- no fixed margin, self-calibrating per device",
                c.dtd_k,
                c.dtd_weight_raw,
                c.dtd_weight_resid,
                c.dtd_weight_coh,
                c.dtd_confirm_frames,
            )
        # L1 echo-floor gate needs a LEARNED floor to compare against, and the only
        # floor sources are the post-AEC residual-echo floor (_playback_floor_rms,
        # maintained only when AEC is on) and the quiet ambient floor (_ambient_rms,
        # maintained only when input_loudness_margin_db > 0). With NEITHER, the floor
        # stays 0.0 and _final_above_floor fails OPEN -- L1 is inert. That is fine for
        # a no-AEC (echo-free) setup, but if the gate is configured ON with no source
        # the no-op should be LOUD, not silent.
        if (
            c.final_floor_margin_db > 0.0
            and c.input_loudness_margin_db <= 0.0
            and self._aec is None
        ):
            log.warning(
                "final_floor_margin_db=%.1f is set but the L1 echo-floor gate is INERT: "
                "no learned floor (enable aec_enabled=true OR input_loudness_margin_db>0). "
                "Harmless on an echo-free setup; required for open-speaker echo rejection.",
                c.final_floor_margin_db,
            )
        if c.final_speech_evidence_enabled:
            if not c.input_calibrate or c.input_calibrate_sec <= 0.0:
                log.warning(
                    "normal-final speech evidence is configured but ambient "
                    "calibration is disabled; it will fail open"
                )
            else:
                log.info(
                    "normal-final pre-gain speech evidence configured: "
                    "margin=%.1fdB dynamic=%dms/%dms steady_fallback=%dms",
                    c.final_speech_evidence_margin_db,
                    round(1000 * c.final_speech_evidence_min_qualified_sec),
                    round(1000 * c.final_speech_evidence_min_contiguous_sec),
                    max(
                        120,
                        round(1000 * c.final_speech_evidence_min_qualified_sec),
                        round(1000 * c.final_speech_evidence_min_contiguous_sec),
                    ),
                )
        # KWS is command authority, not selected-final STT evidence.
        self._retire_keyword_stream()
        # The strict recipe routes controls through full source ASR. Building
        # an unused spotter costs memory and its consumed hits would eat ordinary
        # confirmation/mode utterances before their final could be classified.
        self._kws = None if capture_only or self._verified_stop_enabled() else build_keyword_spotter(c)
        self._kws_stream = None
        self._kws_pcm_ledger = _KwsPcmLedger()
        self._kws_continuity_dirty = False
        self._kws_phrase_bindings = ()
        if self._kws is not None:
            try:
                self._kws_phrase_bindings = load_kws_phrase_bindings(
                    c.kws_keywords_file
                )
            except (OSError, ValueError):
                # Custom/legacy KWS remains available while idle, but cannot
                # acquire playback-time STOP authority without an exact phrase
                # binding. Normal ASR and the word-cut fallback stay available.
                log.warning(
                    "KWS keyword file is outside the shipped STOP-only phrase "
                    "contract; playback-time KWS effects will abstain",
                    exc_info=True,
                )
            self._kws_stream = self._kws.create_stream()
        # Optional punctuation restorer for finals (None -> casing only).
        self._punct = build_punctuation(c)
        # Pre-split the hotword phrase list once (newline-separated in config).
        self._hotwords = [
            line.strip() for line in (c.asr_hotwords or "").splitlines() if line.strip()
        ]
        if self._punct is not None:
            log.info("punctuation model loaded for ASR finals")
        if self._hotwords:
            log.info(
                "ASR contextual biasing: %d hotword phrase(s)", len(self._hotwords)
            )
        speaker_identity = resolve_speaker_identity_activation(
            speaker_enroll_embedding=c.speaker_enroll_embedding,
            speaker_enroll_wav=c.speaker_enroll_wav,
            barge_in_enabled=c.barge_in_enabled,
            barge_word_cut_enabled=c.barge_word_cut_enabled,
            aec_enabled=c.aec_enabled,
            barge_word_cut_require_speaker=c.barge_word_cut_require_speaker,
        )
        if not capture_only and speaker_identity.active and c.speaker_embedding_model:
            self._replace_speaker_gate(
                sherpa_speaker_gate(
                    c.speaker_embedding_model,
                    threshold=c.speaker_threshold,
                    num_threads=c.resolved_asr_threads,
                    provider=c.provider,
                )
            )

    def _enroll_speaker_gate(self) -> None:
        """Load the enrolled reference into the gate.

        Prefer the persisted embedding JSON (cheap, multi-pass averaged); fall
        back to extracting from ``speaker_enroll_wav``. A reference produced by a
        different embedding model OR a different model-visible capture front end
        is skipped rather than trusted. Any failure leaves the gate unenrolled
        (fail-open), so stale enrollment can never lock the owner out."""
        c = self.config
        gate = self._speaker_gate
        if gate is None:
            return
        # This method is also called after input recovery. Never let a reference
        # accepted for the previous device/rate survive a deferred or mismatched
        # revalidation.
        gate.clear_enrollment()
        if self._capture_resolution is None:
            log.warning(
                "speaker enrollment compatibility deferred until the capture "
                "route/rate and input calibration are resolved"
            )
            return
        from ..enroll import make_enrollment_frontend_provenance

        active_frontend = make_enrollment_frontend_provenance(
            c,
            input_agc=self._input_agc,
            idle_apm=self._aec if self._apm_always_on else None,
            denoiser=self._denoiser,
            apm_owns_ns=self._apm_owns_ns,
            capture=self._capture_resolution,
        )
        if c.speaker_enroll_embedding and os.path.exists(c.speaker_enroll_embedding):
            from ..enroll import (
                enrollment_matches_frontend,
                enrollment_matches_model,
                load_enrollment,
            )

            try:
                enrollment = load_enrollment(c.speaker_enroll_embedding)
            except Exception as exc:  # noqa: BLE001 - corrupt/old file shouldn't crash boot
                log.warning(
                    "could not load enrollment %s: %s", c.speaker_enroll_embedding, exc
                )
            else:
                model_matches = enrollment_matches_model(
                    enrollment, c.speaker_embedding_model
                )
                frontend_matches = enrollment_matches_frontend(
                    enrollment, active_frontend
                )
                if model_matches and frontend_matches:
                    gate.enroll_embedding(enrollment.embedding)
                    return
                if not model_matches:
                    log.warning(
                        "enrollment %s was made with a different model (%s); ignoring it -- "
                        "re-run `python -m core --enroll`.",
                        c.speaker_enroll_embedding,
                        enrollment.model or "?",
                    )
                else:
                    saved = enrollment.frontend
                    if saved is None:
                        detail = "legacy enrollment has no front-end provenance"
                    else:
                        detail = f"saved front end is {saved.summary!r}"
                    log.warning(
                        "enrollment %s does not match the active speaker-ID capture "
                        "front end (%s; active=%r); ignoring it so speaker gating "
                        "FAILS OPEN -- re-run `python -m core --enroll`.",
                        c.speaker_enroll_embedding,
                        detail,
                        active_frontend.summary,
                    )
        if c.speaker_enroll_wav:
            # A legacy WAV has no front-end provenance and is embedded at boot.
            # It is safe only on the raw baseline; feeding a raw reference into a
            # denoised/AGC/APM live domain recreates the owner-lockout bug.
            if not active_frontend.raw_baseline:
                log.warning(
                    "legacy speaker_enroll_wav=%s has no front-end provenance but "
                    "the active speaker-ID front end is %r; ignoring it so speaker "
                    "gating FAILS OPEN -- re-run `python -m core --enroll`.",
                    c.speaker_enroll_wav,
                    active_frontend.summary,
                )
                return
            # Recovery may revisit this branch with a previously enrolled gate.
            # Revoke that authority before any native read/embed attempt so a
            # process-permit BUSY result or WAV failure cannot preserve an old
            # reference under a newly resolved capture domain.
            gate.clear_enrollment()
            import sherpa_onnx  # lazy

            samples, sr = sherpa_onnx.read_wave(c.speaker_enroll_wav)
            self._reap_finished_owned_kws_speaker_inference()
            enrolled = gate.try_enroll(samples, sr)
            if enrolled is None:
                log.warning(
                    "legacy speaker enrollment skipped: runtime speaker "
                    "inference is busy"
                )

    def _require_word_cut_speaker_authority(self) -> None:
        """Fail startup closed when the selected word-cut policy needs identity."""

        activation = resolve_speaker_identity_activation(
            speaker_enroll_embedding=self.config.speaker_enroll_embedding,
            speaker_enroll_wav=self.config.speaker_enroll_wav,
            barge_in_enabled=self.config.barge_in_enabled,
            barge_word_cut_enabled=self.config.barge_word_cut_enabled,
            aec_enabled=self.config.aec_enabled,
            barge_word_cut_require_speaker=(
                self.config.barge_word_cut_require_speaker
            ),
        )
        if not activation.word_cut_requires_speaker:
            return
        if self._speaker_gate is None or not self._speaker_gate.is_enrolled:
            raise RuntimeError(
                "active word-cut requires a compatible speaker enrollment"
            )
        if not self._warm_speaker_gate():
            raise RuntimeError(
                "active word-cut speaker model could not warm off capture"
            )

    def _bind_virtual_capture_route(self) -> None:
        binder = self._virtual_audio_binder
        if binder is None:
            return
        binder.bind_capture(timeout_sec=5.0)
        ok, detail = binder.verify(require_playback=False)
        if not ok:
            raise RuntimeError(f"virtual delay capture route is unverified: {detail}")
        log.info("[autotest-route] capture verified: %s", detail)

    def _prepare_virtual_playback_route(self) -> None:
        binder = self._virtual_audio_binder
        if binder is None:
            return
        binder.bind_playback(timeout_sec=5.0)
        ok, detail = binder.verify(require_playback=True)
        if not ok:
            self._word_cut_route_verified = False
            self._os_echo_route_verified = False
            self._word_cut_energy_run = 0
            self._virtual_near_end_above = False
            raise RuntimeError(f"virtual delay duplex route is unverified: {detail}")
        log.info("[autotest-route] playback target verified before start: %s", detail)

    def _authorize_virtual_playback_route(self) -> None:
        binder = self._virtual_audio_binder
        if binder is None:
            return
        # A newly proven graph starts a new authority epoch; no evidence from a
        # prior/lost graph may count toward its consecutive-block debounce.
        self._word_cut_energy_run = 0
        self._virtual_near_end_above = False
        ok, detail = binder.verify(require_playback=True)
        with self._virtual_route_failure_lock:
            revoked = bool(
                self._virtual_route_failure or self._virtual_route_failure_in_progress
            )
            if not ok or revoked:
                self._word_cut_route_verified = False
                self._os_echo_route_verified = False
                self._word_cut_energy_run = 0
                self._virtual_near_end_above = False
                reason = detail if not ok else "route revocation already started"
                raise RuntimeError(
                    f"virtual delay duplex route is unverified: {reason}"
                )
            wants_word_cut = bool(
                self.config.barge_in_enabled
                and self.config.barge_word_cut_enabled
                and not self.config.aec_enabled
            )
            self._word_cut_route_verified = wants_word_cut
            self._os_echo_route_verified = bool(
                wants_word_cut or self.config.capture_voice_comm
            )
            # Capture can consume the silent->speaking reset while playback is
            # still being opened and authority is intentionally false. Re-arm it
            # after the atomic duplex grant so this same reply creates its
            # dedicated word-cut stream on the next capture block.
            self._barge_sustain_reset_pending = True
        log.info("[autotest-route] duplex verified: %s", detail)

    @property
    def virtual_route_failure(self) -> str:
        with self._virtual_route_failure_lock:
            return self._virtual_route_failure

    def _fail_virtual_route(self, detail: str) -> None:
        """Hard-stop private playback before publishing route-proof loss."""

        with self._virtual_route_failure_lock:
            if self._virtual_route_failure or self._virtual_route_failure_in_progress:
                return
            self._virtual_route_failure_in_progress = True
        # Fatal route loss is also a capture-stop linearization. A PortAudio read
        # already in flight may return after playback teardown clears `_speaking`;
        # invalidate its epoch and make the post-read boundary drop that block so
        # it cannot emit ordinary KWS/ASR/final callbacks after proof loss.
        with self._capture_effect_condition:
            self._capture_epoch += 1
            self._capture_stopping.set()
            self._confirm_handoff_stream_live = False
            self._confirm_handoff_pending = None
            self._capture_effect_condition.notify_all()
        self._word_cut_route_verified = False
        self._os_echo_route_verified = False
        self._word_cut_energy_run = 0
        self._virtual_near_end_above = False
        self._stop_speaking.set()
        with self._gen_lock:
            self._speak_gen += 1
        self._running.clear()
        out = None
        with self._receipt_lock:
            self._drain_play_q()
            with self._out_lock:
                fifo = self._fifo
                out = self._out_stream
                if fifo is not None:
                    # Route loss is not a user barge: retain no de-click tail on
                    # a sink whose target is no longer trusted.
                    fifo.interrupt_tags(PlaybackOutcome.FAILED, 0)
                    fifo.flush(0)
                self._fifo = None
                self._out_stream = None
            self._terminalize_unbound_receipts(claimed_outcome=PlaybackOutcome.FAILED)
        try:
            if out is not None:
                abort = getattr(out, "abort", None)
                if callable(abort):
                    abort()
                else:
                    out.stop()
                out.close()
        except Exception:  # noqa: BLE001 - publish the fatal proof either way
            log.exception("virtual-route output teardown failed")
        finally:
            with self._virtual_route_failure_lock:
                self._virtual_route_failure = detail
                self._virtual_route_failure_in_progress = False

    def _fail_virtual_capture_if_unexpected(self, detail: str) -> bool:
        if (
            self._virtual_audio_binder is None
            or self._capture_stopping.is_set()
            or self.virtual_route_failure
        ):
            return False
        self._fail_virtual_route(detail)
        return True

    def _virtual_route_monitor_loop(self) -> None:
        binder = self._virtual_audio_binder
        if binder is None:
            return
        while self._running.is_set() and not self._virtual_route_stop.wait(0.1):
            require_playback = bool(binder.playback_bound)
            ok, detail = binder.verify(require_playback=require_playback)
            if ok:
                continue
            log.error("[autotest-route] route proof lost: %s", detail)
            self._fail_virtual_route(detail)
            return

    def _start_virtual_route_monitor(self) -> None:
        if self._virtual_audio_binder is None:
            return
        prior = self._virtual_route_thread
        if prior is not None and prior.is_alive():
            raise RuntimeError("previous virtual-route monitor is still active")
        self._virtual_route_stop.clear()
        self._virtual_route_thread = threading.Thread(
            target=self._virtual_route_monitor_loop,
            name="autotest-virtual-route",
            daemon=True,
        )
        self._virtual_route_thread.start()

    def _resolve_capture_domain(
        self,
        sd,
        actual_selector,
        *,
        startup: bool = False,
        restore_authority: bool = True,
    ) -> bool:
        """Resolve the actually opened route and (re)validate identity/word-cut.

        ``actual_selector`` comes from the successful fallback attempt, not the
        configured preference. This is called after initial calibration and
        after every input reopen. Any unverifiable route clears speaker identity
        and disables word-cut (fail-open for normal finals, fail-closed for raw-
        mic playback recognition). ``restore_authority=False`` resolves identity
        only; changed-domain recovery uses it while online calibration is pending.
        """
        from ..enroll import (
            EnrollmentCaptureError,
            make_capture_resolution,
            verify_required_os_echo_route,
        )

        binder = self._virtual_audio_binder
        capture_verified = False
        if binder is not None:
            capture_verified, detail = binder.verify(require_playback=False)
            voice_comm = (
                binder.contract.provenance if capture_verified else "unverified"
            )
            route_verified = bool(capture_verified and binder.fully_bound)
            if not capture_verified:
                log.warning("virtual capture route is unverifiable: %s", detail)
        else:
            if self._capture_voice_comm_applied:
                # The LIVE native stream carried its own proof (per-stream
                # effects snapshot with AEC active at open, ADR-0082); a
                # second short-lived probe here would be redundant and racy.
                voice_comm = "wasapi-communications-aec"
                route_verified = True
                capture_verified = True
            elif sys.platform.startswith("win") and self.config.capture_voice_comm:
                # The native comm open failed/fell back: this session's LIVE
                # audio is the RAW stream. An independent probe succeeding
                # here would only prove a comm stream COULD get AEC, not that
                # the audio the engine actually reads does -- so it must
                # never verify the route (ADR-0082 fail-closed; the old
                # "wasapi-pending" sentinel enforced this by accident).
                voice_comm = "unverified"
                route_verified = False
            else:
                route_config = dict(self.config.__dict__)
                route_config["input_device"] = actual_selector
                try:
                    voice_comm = verify_required_os_echo_route(route_config)
                    route_verified = voice_comm != "wasapi-pending"
                except EnrollmentCaptureError as exc:
                    log.warning("capture route is unverifiable: %s", exc)
                    voice_comm = "unverified"
                    route_verified = False

        self._capture_resolution = make_capture_resolution(
            sd,
            actual_selector,
            capture_sample_rate=self._capture_sr,
            model_sample_rate=self.config.sample_rate,
            resampler_quality=self.config.resampler_quality,
            voice_comm=voice_comm,
            input_agc=self._input_agc,
        )
        wants_word_cut = (
            self.config.barge_in_enabled
            and self.config.barge_word_cut_enabled
            and not self.config.aec_enabled
        )
        startup_route_ok = capture_verified if binder is not None else route_verified
        if wants_word_cut and not startup_route_ok and startup:
            raise RuntimeError(
                "word-cut barge-in requires the actually opened input to be a "
                "verified OS echo-cancel route; no safe fallback was opened"
            )
        self._apply_capture_domain_authority(
            route_verified=route_verified,
            restore_authority=restore_authority,
        )
        return route_verified

    def _apply_capture_domain_authority(
        self,
        *,
        route_verified: bool,
        restore_authority: bool,
    ) -> None:
        """Apply authority for an already resolved capture domain.

        Reopen recovery must compare the old and new physical domains while
        authority remains fail-closed. A same-domain reopen can then restore
        authority from that exact resolution instead of probing the route a
        second time.
        """

        try:
            authority_generation = int(getattr(self._stream_in, "generation", -1))
            authority_device = self._stream_in.actual_device
        except (AttributeError, RuntimeError, TypeError, ValueError):
            authority_generation = -1
            authority_device = None
        self._capture_authority_source_generation = (
            authority_generation if restore_authority else -1
        )
        self._capture_authority_source_device = (
            authority_device if restore_authority else None
        )
        wants_word_cut = (
            self.config.barge_in_enabled
            and self.config.barge_word_cut_enabled
            and not self.config.aec_enabled
        )
        wants_os_echo = wants_word_cut or self.config.capture_voice_comm
        self._os_echo_route_verified = bool(
            restore_authority and route_verified and wants_os_echo
        )
        self._word_cut_route_verified = bool(
            restore_authority and route_verified and wants_word_cut
        )
        if not self._word_cut_route_verified:
            self._word_cut_energy_run = 0
            self._virtual_near_end_above = False

        gate = self._speaker_gate
        if gate is not None:
            if restore_authority and route_verified:
                self._enroll_speaker_gate()
            else:
                gate.clear_enrollment()
            if not restore_authority:
                log.info("speaker-ID authority deferred pending capture recalibration")
            elif gate.is_enrolled:
                log.info(
                    "speaker-ID gate enrolled (threshold=%.2f, input gating=%s)",
                    self.config.speaker_threshold,
                    self.config.speaker_gate_input,
                )
            else:
                log.warning(
                    "speaker-ID model loaded but no compatible enrollment found -- "
                    "gate is fail-open (everything passes). Run `python -m core "
                    "--enroll` to enroll your voice."
                )

    # --- output-only failure and exact cleanup ownership ---
    @property
    def output_state(self) -> OutputState:
        return getattr(self, "_output_state", OutputState.READY)

    def _set_output_state(self, state: OutputState) -> None:
        with self._receipt_lock:
            if self._output_state is state:
                return
            self._output_state = state
        log.warning("output state: %s", state.value)
        try:
            self._cb.on_output_state(state.value)
        except BaseException:
            log.error("output state observer failed")

    def _close_output_exact(self, out, timeout: float = 1.0) -> bool:
        """Share one closer across failure, idle release and full shutdown."""
        rejected = False
        with self._out_lock:
            owner = self._output_cleanup
            if owner is not None and owner.stream is not out:
                rejected = not owner.snapshot().closed
                if not rejected:
                    owner = None
            if not rejected:
                if self._running.is_set() and (
                    owner is None or not owner.snapshot().closed
                ):
                    self._output_quarantine = True
                    self._speaking.set()
                if owner is None:
                    owner = OutputCleanupOwner(out)
                    self._output_cleanup = owner
                if self._out_stream is out:
                    self._out_stream = None
        if rejected:
            self._set_output_state(OutputState.POISONED)
            return False
        try:
            clean = owner.close(timeout)
        except BaseException:
            self._set_output_state(OutputState.POISONED)
            raise
        if not clean:
            self._set_output_state(OutputState.POISONED)
        return clean

    def _fail_output(self) -> None:
        """Revoke only output. Keep capture, controls and receipt dispatch alive."""
        with self._receipt_lock:
            first_failure = not self._output_failure_latched
            self._output_failure_latched = True
            if self._output_state is OutputState.READY:
                self._output_state = OutputState.UNAVAILABLE
            retained_owner = self._output_cleanup
            self._output_quarantine = bool(
                self._output_quarantine or self._out_stream is not None
                or (retained_owner is not None and not retained_owner.snapshot().closed)
            )
            if first_failure:
                with self._gen_condition:
                    self._stop_speaking.set()
                    self._speak_gen += 1
                    if getattr(self, "_output_quarantine", False):
                        self._speaking.set()
                    self._gen_condition.notify_all()
            self._synth_active = False
            fifo = self._fifo
            if fifo is not None:
                fifo.interrupt_tags(PlaybackOutcome.FAILED, 0)
            callbacks = []
            while True:
                try:
                    item = self._play_q.get_nowait()
                except queue.Empty:
                    break
                self._queue_direct_receipt(item[4], PlaybackOutcome.FAILED)
                if item[1] is not None:
                    callbacks.append(item[1])
            self._terminalize_unbound_receipts(claimed_outcome=PlaybackOutcome.FAILED)
        if first_failure and self._output_state is OutputState.UNAVAILABLE:
            log.error("output state: unavailable; capture remains active")
            try:
                self._cb.on_output_state(OutputState.UNAVAILABLE.value)
            except BaseException:
                log.error("output state observer failed")
        for callback in callbacks:
            try:
                callback()
            except BaseException:
                log.error("discarded output completion observer failed")

    def _finish_output_failure(self, clean: bool) -> None:
        uncertain = not clean or self._output_open_uncertain
        if uncertain:
            if not self._output_quarantine:
                # A constructor which never returned received no PCM. Do not
                # reset capture DSP or invent audible playback in that case.
                self._speaking.clear()
                self._synth_active = False
            self._set_output_state(OutputState.POISONED)
            return
        # Native silence is known; mutable AEC/detector state still belongs to
        # capture. It acknowledges this request at a safe frame boundary before
        # ordinary ASR/quarantine is reopened. No output thread waits for DSP.
        self._output_quarantine = True
        self._speaking.set()
        self._output_reset_request = (self._capture_epoch, self._speak_gen)
        if self._capture_owner_and_effects_are_idle():
            self._consume_output_reset()

    def _consume_output_reset(self) -> bool:
        request = getattr(self, "_output_reset_request", None)
        if request is None:
            return False
        capture_owner = self._capture_thread is threading.current_thread()
        if capture_owner:
            if request[0] != self._capture_epoch:
                return False
        elif not self._capture_owner_and_effects_are_idle():
            return False
        try:
            if self._echo_coherence is not None:
                self._echo_coherence.reset()
            if self._dtd is not None:
                self._dtd.new_run()
            if self._aec is not None:
                self._aec.reset()
            if self._aec_asr is not None:
                self._aec_asr.reset()
        except BaseException:
            self._output_reset_request = None
            self._set_output_state(OutputState.POISONED)
            return False
        if self._output_reset_request is not request:
            return False
        self._output_reset_request = None
        self._output_reset_ack = request
        self._output_quarantine = False
        self._synth_active = False
        self._speaking.clear()
        self._playback_level = 0.0
        self._last_playback_at = 0.0
        self._last_speaking_end = time.monotonic()
        self._play_resampler = None
        self._playback_reference_resampler = None
        self._clear_playback_reference()
        try:
            self._cb.on_speech_end()
        except BaseException:
            log.error("output end observer failed")
        self._set_output_state(
            OutputState.RECOVERABLE if self._running.is_set() else OutputState.STOPPED
        )
        return True

    def recover_output(self) -> bool:
        """Explicit, nonblocking recovery. Failed fragments are never replayed."""
        if not self._receipt_lock.acquire(blocking=False):
            return False
        try:
            if (
                not self._running.is_set()
                or self._playback_stopping.is_set()
                or self._virtual_audio_binder is not None
                or self._output_state is not OutputState.RECOVERABLE
                or self._capture_resource_hold.is_set()
                or self._output_open_uncertain
                or self._output_reset_request is not None
                or self._thread_may_start_or_is_alive(self._play_thread)
            ):
                return False
            owner = self._output_cleanup
            if owner is not None and not owner.snapshot().closed:
                return False
            if not self._tts_lock.acquire(blocking=False):
                return False
            try:
                self._output_state = OutputState.READY
                self._output_failure_latched = False
                self._fifo = None
                self._play_resampler = None
                self._playback_reference_resampler = None
                self._output_quarantine = False
                try:
                    self._play_thread = threading.Thread(
                        target=self._playback_loop, name="sherpa-playback", daemon=True
                    )
                    self._play_thread.start()
                except BaseException as error:
                    self._output_state = OutputState.UNAVAILABLE
                    self._set_output_state(OutputState.POISONED)
                    if not isinstance(error, Exception):
                        raise
                    return False
            finally:
                self._tts_lock.release()
        finally:
            self._receipt_lock.release()
        log.info("output state: ready after explicit recovery")
        try:
            self._cb.on_output_state(OutputState.READY.value)
        except BaseException:
            log.error("output state observer failed")
        return True

    # --- sink-attested playback receipts ---
    @property
    def playback_capabilities(self) -> PlaybackCapabilities:
        if self.execution_purpose is SherpaExecutionPurpose.STT_CAPTURE_ONLY:
            return NO_PLAYBACK_CAPABILITIES
        # Preserve downstream subclasses that historically customized only the
        # legacy admission seam. Routing those around their speak() override via
        # this inherited method would silently change instrumentation/behavior.
        if (
            type(self).speak is not SherpaOnnxEngine.speak
            and type(self).speak_tracked is SherpaOnnxEngine.speak_tracked
        ):
            return NO_PLAYBACK_CAPABILITIES
        return _SHERPA_PLAYBACK_CAPABILITIES

    def _start_receipt_dispatcher(self) -> None:
        with self._receipt_lock:
            # Linearize dispatcher admission with stop/startup rollback. A
            # speak_tracked() caller may have observed _running immediately
            # before the stop fence; it must not resurrect a receipt owner.
            if self._playback_stopping.is_set() or not self._running.is_set():
                return
            thread = self._receipt_thread
            if thread is not None and self._thread_may_start_or_is_alive(thread):
                return
            self._receipt_running.set()
            self._receipt_thread = threading.Thread(
                target=self._receipt_loop,
                name="sherpa-playback-receipts",
                daemon=True,
            )
            self._receipt_thread.start()

    def _receipt_loop(self) -> None:
        try:
            while self._receipt_running.is_set() or self._receipt_events:
                try:
                    event = self._receipt_events.popleft()
                except IndexError:
                    time.sleep(0.005)
                    continue
                self._dispatch_receipt_event(event)
        finally:
            with self._receipt_lock:
                if self._receipt_thread is threading.current_thread():
                    self._receipt_thread = None

    def _dispatch_receipt_event(self, event: PlaybackFIFOEvent) -> None:
        ticket = event.tag
        if not isinstance(ticket, _TrackedPlaybackCall):
            return
        if event.kind == "started":
            callback = None
            with self._receipt_lock:
                if ticket.terminal_sent or ticket.started_sent:
                    return
                ticket.started_sent = True
                callback = ticket.on_started
            if callback is not None:
                try:
                    callback(ticket.speech.fragment_id)
                except Exception:  # noqa: BLE001 - isolate adapter consumers
                    log.exception("tracked playback on_started callback raised")
            return
        if event.kind != "terminal":
            return

        outcome = (
            event.status
            if isinstance(event.status, PlaybackOutcome)
            else PlaybackOutcome.FAILED
        )
        played = event.played_samples
        total = event.total_samples
        # A normal seal is completion only when at least one output-domain
        # sample was admitted and every admitted sample reached the sink.
        if outcome is PlaybackOutcome.COMPLETED and (
            played is None or total is None or total <= 0 or played != total
        ):
            outcome = PlaybackOutcome.FAILED
        safe_text = (
            ticket.sink_text.strip() if outcome is PlaybackOutcome.COMPLETED else ""
        )
        sample_rate = (
            ticket.output_sample_rate
            if played is not None and total is not None
            else None
        )
        callback = None
        with self._receipt_lock:
            if ticket.terminal_sent:
                return
            ticket.terminal_sent = True
            ticket.terminal_queued = True
            self._receipt_pending.discard(ticket)
            callback = ticket.on_terminal
        try:
            callback(
                PlaybackReceipt(
                    fragment_id=ticket.speech.fragment_id,
                    outcome=outcome,
                    safe_text_prefix=safe_text,
                    played_samples=played,
                    total_samples=total,
                    output_sample_rate=sample_rate,
                )
            )
        except Exception:  # noqa: BLE001 - one consumer cannot kill dispatcher
            log.exception("tracked playback terminal callback raised")

    def _queue_direct_receipt(
        self,
        ticket: Optional[_TrackedPlaybackCall],
        outcome: PlaybackOutcome,
        *,
        played_samples: Optional[int] = None,
        total_samples: Optional[int] = None,
        force: bool = False,
    ) -> None:
        if ticket is None:
            return
        dispatch_inline = False
        with self._receipt_lock:
            if ticket.terminal_sent or (ticket.terminal_queued and not force):
                return
            ticket.terminal_queued = True
            self._receipt_events.append(
                PlaybackFIFOEvent(
                    kind="terminal",
                    tag=ticket,
                    played_samples=played_samples,
                    total_samples=total_samples,
                    status=outcome,
                )
            )
            thread = self._receipt_thread
            dispatch_inline = (
                not self._receipt_running.is_set()
                or thread is None
                or not thread.is_alive()
            )
        if dispatch_inline:
            while True:
                try:
                    event = self._receipt_events.popleft()
                except IndexError:
                    return
                self._dispatch_receipt_event(event)

    def _terminalize_unbound_receipts(
        self,
        *,
        claimed_outcome: PlaybackOutcome = PlaybackOutcome.INTERRUPTED,
    ) -> None:
        """Resolve claimed pre-FIFO work after a stop wins its bind race."""

        with self._receipt_lock:
            pending = [
                ticket
                for ticket in self._receipt_pending
                if not ticket.fifo_bound
                and not ticket.terminal_queued
                and not ticket.terminal_sent
            ]
        for ticket in pending:
            self._queue_direct_receipt(
                ticket,
                claimed_outcome if ticket.claimed else PlaybackOutcome.DROPPED,
            )

    def _drain_receipt_dispatcher(self, timeout: float = 0.5) -> bool:
        if self._receipt_thread is threading.current_thread():
            # Reentrant terminal callbacks are allowed to stop the engine. The
            # dispatcher cannot wait for itself, so drain events synchronously
            # before returning from that stop call.
            while True:
                try:
                    event = self._receipt_events.popleft()
                except IndexError:
                    break
                self._dispatch_receipt_event(event)
            with self._receipt_lock:
                return not self._receipt_pending and not self._receipt_events
        deadline = time.monotonic() + max(0.0, float(timeout))
        while time.monotonic() < deadline:
            with self._receipt_lock:
                if not self._receipt_pending and not self._receipt_events:
                    return True
            time.sleep(0.002)
        with self._receipt_lock:
            return not self._receipt_pending and not self._receipt_events

    def _stop_receipt_dispatcher(self) -> None:
        self._receipt_running.clear()
        thread = self._receipt_thread
        if thread is threading.current_thread():
            return
        if thread is not None:
            if not self._thread_join_is_safe(thread):
                log.warning(
                    "playback receipt dispatcher launch outcome is ambiguous; "
                    "retaining it"
                )
                return
            thread.join(timeout=0.5)
            if thread.is_alive():
                log.warning("playback receipt dispatcher did not exit within 0.5s")
                # Retain ownership. A later start() must see this live worker and
                # fail before re-setting its shared run event; dropping the
                # reference here could resurrect two receipt consumers.
                return
        with self._receipt_lock:
            if self._receipt_thread is thread:
                self._receipt_thread = None

    def _capture_epoch_is_current(self, epoch: int) -> bool:
        with self._capture_effect_condition:
            return bool(
                epoch == self._capture_epoch and not self._capture_stopping.is_set()
            )

    def _decode_callback_identity_is_current(self) -> bool:
        identity = getattr(
            self._capture_callback_context,
            "decode_identity",
            None,
        )
        owner = self._streaming_decode_owner
        return bool(
            identity is None
            or owner is None
            or identity == owner.identity
        )

    def _capture_callback_is_current(self, epoch: Optional[int] = None) -> bool:
        """Fence a callback emitted by capture or its async final worker.

        Direct unit/helper calls have no capture context and retain historical
        behavior. Live capture installs its run epoch; queued finals carry it
        explicitly so a slow second pass cannot callback into a stopped/restarted
        runtime.
        """
        if not self._decode_callback_identity_is_current():
            return False
        effect_lease = getattr(
            self._capture_callback_context,
            "capture_effect_lease",
            None,
        )
        if effect_lease is not None:
            if (
                effect_lease.cancelled
                and not effect_lease.claimed_by_current_thread
            ):
                return False
        else:
            cancel_event = getattr(
                self._capture_callback_context,
                "media_cancel_event",
                None,
            )
            if cancel_event is not None and cancel_event.is_set():
                return False
        if epoch is None:
            epoch = getattr(self._capture_callback_context, "epoch", None)
        return epoch is None or self._capture_epoch_is_current(epoch)

    def _publish_confirm_handoff_if_current(
        self,
        primary,
        alternate,
        *,
        speech_at: float,
        speech_end_at: float,
        input_cause: SourceCause | None = None,
        input_cause_bound: bool = False,
    ) -> bool:
        """Atomically publish bounded confirmed PCM against capture stop.

        The external barge callback may itself stop playback and may overlap a
        full engine stop. The pending handoff is capture-generation-bound and
        expires quickly; the next normal capture block adopts it regardless of
        instantaneous VAD, so no later unrelated onset can inherit its bypass.
        """
        primary_pcm = tuple(
            np.asarray(block, dtype="float32").reshape(-1).copy()
            for block in primary
            if np.asarray(block).size
        )
        alternate_pcm = tuple(
            np.asarray(block, dtype="float32").reshape(-1).copy()
            for block in alternate
            if np.asarray(block).size
        )
        if not primary_pcm or len(primary_pcm) != len(alternate_pcm):
            return False
        handoff = _ConfirmedBargeHandoff(
            primary=primary_pcm,
            alternate=alternate_pcm,
            speech_at=max(0.0, float(speech_at)),
            speech_end_at=max(float(speech_at), float(speech_end_at)),
            expires_at=time.perf_counter()
            + max(1.0, 2.0 * float(self.config.block_sec)),
            capture_generation=int(
                getattr(
                    self._capture_callback_context,
                    "capture_generation",
                    getattr(self._stream_in, "generation", 0),
                )
                or 0
            ),
            input_cause=input_cause,
            input_cause_bound=input_cause_bound,
        )
        epoch = getattr(self._capture_callback_context, "epoch", None)
        if epoch is None:
            self._confirm_handoff_pending = handoff
            self._confirm_handoff_stream_live = True
            return True
        with self._capture_effect_condition:
            if epoch != self._capture_epoch or self._capture_stopping.is_set():
                return False
            self._confirm_handoff_pending = handoff
            self._confirm_handoff_stream_live = True
            return True

    def _emit_capture_callback(
        self,
        callback,
        *args,
        capture_epoch: Optional[int] = None,
        **kwargs,
    ) -> bool:
        """Linearize one callback at its actual call seam against stop()."""
        effect_lease = getattr(
            self._capture_callback_context,
            "capture_effect_lease",
            None,
        )
        if effect_lease is not None:
            if (
                effect_lease.cancelled
                and not effect_lease.claimed_by_current_thread
            ):
                return False
        else:
            cancel_event = getattr(
                self._capture_callback_context,
                "media_cancel_event",
                None,
            )
            if cancel_event is not None and cancel_event.is_set():
                return False
        if capture_epoch is None:
            capture_epoch = getattr(self._capture_callback_context, "epoch", None)
        if capture_epoch is None:
            callback(*args, **kwargs)
            return True
        if not self._enter_capture_effects(capture_epoch):
            return False
        try:
            callback(*args, **kwargs)
            return True
        finally:
            self._leave_capture_effects()

    def _emit_barge_in_callback(
        self,
        *,
        detected_at: float,
        speech_start_at: Optional[float] = None,
        capture_epoch: Optional[int] = None,
        diagnostic_span=None,
        input_cause: SourceCause | None = None,
        input_cause_bound: bool = False,
        cause_at: Optional[float] = None,
    ) -> bool:
        tracker = self._acoustic_turn_tracker
        acoustic = None
        revision = 0
        raw_cause_mode=getattr(self.config,"asr_stop_observer","")=="silero_raw_v4"
        # Snapshot at the capture-side trigger, never inside a later callback.
        captured_cause=(input_cause if input_cause_bound else self._captured_input_cause()) if raw_cause_mode else None
        if raw_cause_mode and not self._raw_input_cause_is_live(captured_cause):
            return False

        def publish_barge() -> None:
            # Publication is one admitted capture effect.  A stale epoch must
            # neither advance the acoustic turn nor leave diagnostic evidence.
            # Conversely, user code may synchronously abort the new turn, so
            # BARGE_DETECTED and its span binding must precede that callback.
            nonlocal acoustic, revision
            if tracker is not None:
                acoustic, revision = tracker.advance(
                    emitted_at=detected_at,
                    speech_start_at=(
                        speech_start_at
                        if speech_start_at is not None
                        else detected_at
                    ),
                )
            if self._diagnostic_bundle is not None:
                from ..diagnostic_bundle import DiagnosticStage

                if diagnostic_span is not None:
                    self._bind_diagnostic_span(acoustic, diagnostic_span)
                self._diagnostic_observe(
                    DiagnosticStage.BARGE_DETECTED,
                    at=detected_at,
                    bundle_span=diagnostic_span,
                    acoustic=acoustic,
                    revision=revision,
                )
            if self._cb.on_barge_in_result is not None:
                self._cb.on_barge_in_result(
                    AcousticSignal(
                        acoustic=acoustic,
                        revision=revision,
                        detected_at=detected_at,
                        input_cause=(
                            captured_cause if raw_cause_mode else
                            getattr(self, "_verified_stop_source", None).cause_for_speech(
                                speech_start_at if cause_at is None else cause_at)
                            if getattr(self, "_verified_stop_source", None) is not None else None
                        ),
                    )
                )
            else:
                self._cb.on_barge_in()

        return self._emit_capture_callback(
            publish_barge,
            capture_epoch=capture_epoch,
        )

    def _captured_input_cause(self):
        """Resolve only the actual accepted capture reference at onset."""
        source=getattr(self,"_verified_stop_source",None)
        context=getattr(self,"_capture_callback_context",None)
        reference=getattr(context,"input_capture_reference",None)
        query=getattr(source,"cause_for_capture",None)
        if reference is None or not callable(query): return None
        cause=query(reference)
        return cause if type(cause) is SourceCause else None

    def _raw_input_cause_is_live(self,cause):
        """Negative preclaim fence; never substitute a newer capture cause."""
        observer=getattr(self._cb,"input_observer",None)
        return (type(cause) is SourceCause and type(observer) is InputObservationPort
            and observer.is_live(cause))

    def _emit_command_callback(
        self,
        keyword: str,
        *,
        detected_at: Optional[float] = None,
        capture_epoch: Optional[int] = None,
        stop_only: bool = False,
        control_stop_callback=None,
        admission_check: Optional[Callable[[], bool]] = None,
    ) -> bool:
        if self._verified_stop_enabled() and self._unconfirmed_stop_text(keyword):
            return False
        detected_at = time.perf_counter() if detected_at is None else float(detected_at)
        if admission_check is not None and not callable(admission_check):
            raise TypeError("admission_check must be callable or None")
        stop_callback = None
        if stop_only:
            stop_callback = control_stop_callback
            if not callable(stop_callback):
                return False
        acoustic = None
        revision = 0
        published = False

        def publish_command() -> None:
            # Terminalization and delivery are one admitted capture effect. If
            # stop/source recovery wins at the callback seam, neither may occur.
            nonlocal acoustic, revision, published
            if admission_check is not None and not admission_check():
                return
            published = True
            tracker = self._acoustic_turn_tracker
            if tracker is not None:
                acoustic, revision = tracker.terminal(emitted_at=detected_at)
            if stop_callback is not None:
                stop_callback(
                    CommandDetection(
                        keyword,
                        acoustic=acoustic,
                        revision=revision,
                    )
                )
            elif self._cb.on_command_result is not None:
                self._cb.on_command_result(
                    CommandDetection(
                        keyword,
                        acoustic=acoustic,
                        revision=revision,
                    )
                )
            else:
                self._cb.on_command(keyword)

        delivered = self._emit_capture_callback(
            publish_command,
            capture_epoch=capture_epoch,
        )
        key = self._diagnostic_acoustic_key(acoustic)
        delivered = bool(delivered and published)
        if delivered and key is not None and key in self._diagnostic_spans:
            # A semantic HOLD binds its endpoint span until the logical turn
            # terminates.  KWS consumes that same turn before ASR can commit,
            # so close the transcript-free replay lifecycle explicitly.
            self._diagnostic_final_aborted(acoustic, revision, "command")
        return delivered

    @staticmethod
    def _diagnostic_acoustic_key(
        acoustic: Optional[AcousticLineage],
    ) -> Optional[tuple[str, int, int, str]]:
        if acoustic is None or not acoustic.spans:
            return None
        span = acoustic.spans[-1]
        return (
            span.stream_id,
            int(span.capture_epoch),
            int(span.capture_generation),
            span.utterance_id,
        )

    def _bind_diagnostic_span(self, acoustic, bundle_span) -> None:
        """Bind lifecycle events to one real synchronized capture frame.

        A turn sample count is not a packed-bundle coordinate: word-cut and
        confirmed-barge handoffs may prepend/replay non-contiguous PCM.  Later
        explicit observations replace an onset binding, so an endpoint frame
        remains the terminal authority when one exists.
        """
        key = self._diagnostic_acoustic_key(acoustic)
        if key is not None and bundle_span is not None:
            self._diagnostic_spans[key] = bundle_span

    def _diagnostic_observe(
        self,
        stage,
        *,
        at: Optional[float] = None,
        bundle_span=None,
        acoustic: Optional[AcousticLineage] = None,
        revision: Optional[int] = None,
        correlation_id: Optional[str] = None,
        reason: Optional[str] = None,
        basis: Optional[str] = None,
        completion_state: Optional[str] = None,
        selected_source: Optional[str] = None,
        outcome: Optional[str] = None,
        numeric_value: Optional[float] = None,
        support: Optional[int] = None,
        ordinal: Optional[int] = None,
        boolean_value: Optional[bool] = None,
        acoustic_endpoint: Optional[bool] = None,
        native_acoustic_endpoint: Optional[bool] = None,
        semantic_hold_active: Optional[bool] = None,
        hard_boundary: Optional[bool] = None,
        vad_active: Optional[bool] = None,
        early_endpoint_allowed: Optional[bool] = None,
        trailing_silence_sec: Optional[float] = None,
        utterance_elapsed_sec: Optional[float] = None,
        terminal: bool = False,
    ) -> bool:
        """Offer one typed observation without retaining transcript or PCM."""
        if self._diagnostic_bundle is None:
            return False
        from ..diagnostic_bundle import DiagnosticObservation

        key = self._diagnostic_acoustic_key(acoustic)
        if bundle_span is None and key is not None:
            bundle_span = self._diagnostic_spans.get(key)
        acoustic_span = acoustic.spans[-1] if acoustic and acoustic.spans else None
        try:
            observation = DiagnosticObservation(
                stage=stage,
                monotonic_ns=int(
                    max(0.0, time.perf_counter() if at is None else float(at))
                    * 1_000_000_000
                ),
                span=bundle_span,
                stream_id=(acoustic_span.stream_id if acoustic_span else None),
                utterance_id=(acoustic_span.utterance_id if acoustic_span else None),
                correlation_id=correlation_id,
                revision=revision,
                reason=reason,
                basis=basis,
                completion_state=completion_state,
                selected_source=selected_source,
                outcome=outcome,
                numeric_value=numeric_value,
                support=support,
                ordinal=ordinal,
                boolean_value=boolean_value,
                acoustic_endpoint=acoustic_endpoint,
                native_acoustic_endpoint=native_acoustic_endpoint,
                semantic_hold_active=semantic_hold_active,
                hard_boundary=hard_boundary,
                vad_active=vad_active,
                early_endpoint_allowed=early_endpoint_allowed,
                trailing_silence_sec=trailing_silence_sec,
                utterance_elapsed_sec=utterance_elapsed_sec,
            )
            # Any typed acoustic observation carrying an explicit coordinate is
            # also lifecycle authority for a later span-less terminal event.
            # Bind only after schema construction succeeds, but before handing
            # the observation to the bundle writer.
            if key is not None and bundle_span is not None:
                self._bind_diagnostic_span(acoustic, bundle_span)
            accepted = self.record_diagnostic_observation(observation)
        except Exception:  # noqa: BLE001 - evidence cannot break the audio loop
            bundle = self._diagnostic_bundle
            if bundle is not None:
                try:
                    bundle.invalidate("observation_error")
                except Exception:  # noqa: BLE001 - preserve the voice path
                    pass
            log.warning("could not construct diagnostic observation", exc_info=True)
            accepted = False
        if terminal and key is not None:
            self._diagnostic_spans.pop(key, None)
        return accepted

    def _diagnostic_final_model_input(
        self,
        samples,
        *,
        acoustic: Optional[AcousticLineage],
        revision: int,
        selected_asr_segment: bool,
    ) -> None:
        """Snapshot one exact input without changing transcript selection."""

        bundle = self._diagnostic_bundle
        if bundle is None:
            return
        try:
            if acoustic is None or not acoustic.spans:
                raise ValueError("final input requires acoustic identity")
            from ..diagnostic_bundle import FinalModelInputRole

            span = acoustic.spans[-1]
            bundle.write_final_model_input(
                samples,
                stream_id=span.stream_id,
                utterance_id=span.utterance_id,
                capture_epoch=int(span.capture_epoch),
                capture_generation=int(span.capture_generation),
                revision=revision,
                role=(
                    FinalModelInputRole.SELECTED_ASR_SEGMENT
                    if selected_asr_segment
                    else FinalModelInputRole.MODEL_GATE_SEGMENT
                ),
            )
        except Exception:  # noqa: BLE001 - evidence cannot alter voice behavior
            try:
                bundle.invalidate("final_input_integration_error")
            except Exception:  # noqa: BLE001 - retain the voice path
                pass
            log.warning("could not record exact final-selection input", exc_info=True)

    def _diagnostic_final_aborted(
        self,
        acoustic: Optional[AcousticLineage],
        revision: int,
        reason: str,
    ) -> None:
        if self._diagnostic_bundle is None:
            return
        from ..diagnostic_bundle import DiagnosticStage

        self._diagnostic_observe(
            DiagnosticStage.FINAL_ABORTED,
            acoustic=acoustic,
            revision=revision,
            reason=reason,
            terminal=True,
        )

    def _emit_transcript_abort(
        self,
        acoustic: Optional[AcousticLineage],
        revision: int,
        reason: TranscriptAbortReason,
        *,
        capture_epoch: Optional[int] = None,
    ) -> bool:
        callback = self._cb.on_transcript_abort
        if acoustic is None:
            return True
        emitted = AcousticTurnTracker.with_emitted_at(acoustic, time.perf_counter())
        if self._diagnostic_bundle is not None:
            from ..diagnostic_bundle import DiagnosticStage

            self._diagnostic_observe(
                DiagnosticStage.FINAL_ABORTED,
                at=emitted.spans[-1].emitted_at,
                acoustic=emitted,
                revision=revision,
                reason=reason.value,
                terminal=True,
            )
        if callback is None:
            return True
        try:
            return self._emit_capture_callback(
                callback,
                TranscriptAbort(
                    acoustic=emitted,
                    revision=revision,
                    reason=reason,
                ),
                capture_epoch=capture_epoch,
            )
        except Exception:  # noqa: BLE001 - terminal callback was already attempted
            log.exception("transcript-abort callback failed after terminal handoff")
            return False

    def _abort_active_acoustic_turn(
        self,
        tracker: AcousticTurnTracker,
        reason: TranscriptAbortReason,
        *,
        capture_epoch: Optional[int] = None,
        emitted_at: Optional[float] = None,
    ) -> bool:
        aborted = tracker.abort(
            emitted_at=(time.perf_counter() if emitted_at is None else emitted_at)
        )
        if aborted is None:
            return True
        acoustic, revision = aborted
        return self._emit_transcript_abort(
            acoustic,
            revision,
            reason,
            capture_epoch=capture_epoch,
        )

    def _logical_turn_shadow_observer(
        self,
    ) -> Optional["LogicalTurnCompositionShadow"]:
        return getattr(
            self._capture_callback_context,
            "logical_turn_shadow",
            None,
        )

    @staticmethod
    def _logical_turn_shadow_failure(
        observer: "LogicalTurnCompositionShadow",
    ) -> None:
        try:
            observer.note_internal_error()
        except Exception:  # noqa: BLE001 - shadow evidence cannot alter capture
            pass

    def _logical_turn_shadow_observe(
        self,
        *,
        native_epoch: int,
        text: str,
        held: bool,
    ) -> None:
        observer = self._logical_turn_shadow_observer()
        if observer is None:
            return
        try:
            observer.observe_native_final(
                native_epoch=native_epoch,
                native_sequence=0,
                text=text,
                held=held,
            )
        except Exception:  # noqa: BLE001 - shadow evidence cannot alter capture
            self._logical_turn_shadow_failure(observer)

    def _logical_turn_shadow_observe_empty(
        self,
        *,
        native_epoch: int,
        held: bool,
    ) -> None:
        observer = self._logical_turn_shadow_observer()
        if observer is None:
            return
        try:
            observer.observe_empty_native_epoch(
                native_epoch=native_epoch,
                held=held,
            )
        except Exception:  # noqa: BLE001 - shadow evidence cannot alter capture
            self._logical_turn_shadow_failure(observer)

    def _logical_turn_shadow_compare(
        self,
        *,
        boundary: "LogicalTurnBoundary",
        legacy_text: str,
    ) -> Optional[int]:
        observer = self._logical_turn_shadow_observer()
        if observer is None:
            return None
        try:
            compared = observer.compare_legacy_composition(
                boundary=boundary,
                legacy_text=legacy_text,
            )
            if not compared:
                return None
            return observer.claim_terminal_token()
        except Exception:  # noqa: BLE001 - shadow evidence cannot alter capture
            self._logical_turn_shadow_failure(observer)
            return None

    def _logical_turn_shadow_bind_terminal(
        self,
        token: Optional[int],
        acoustic: Optional[AcousticLineage],
        revision: int,
    ) -> None:
        if token is None:
            return
        observer = self._logical_turn_shadow_observer()
        if observer is None or acoustic is None:
            if observer is not None:
                self._logical_turn_shadow_failure(observer)
            return
        try:
            observer.bind_terminal_lineage(token, acoustic, revision)
        except Exception:  # noqa: BLE001 - shadow evidence cannot alter capture
            self._logical_turn_shadow_failure(observer)

    def _logical_turn_shadow_close(self) -> None:
        observer = self._logical_turn_shadow_observer()
        if observer is None:
            return
        try:
            observer.close()
        except Exception:  # noqa: BLE001 - shadow evidence cannot alter capture
            self._logical_turn_shadow_failure(observer)

    def _enter_capture_effects(self, epoch: int) -> bool:
        """Admit one capture block's external effects for ``epoch``.

        stop() invalidates the epoch under the same condition. Thus either this
        increment wins first (and stop retains resources until it is released),
        or the block is fenced before recorder/KWS/barge/ASR callbacks.
        """
        if not self._decode_callback_identity_is_current():
            return False
        effect_lease = getattr(
            self._capture_callback_context,
            "capture_effect_lease",
            None,
        )
        if effect_lease is not None and not effect_lease.claim():
            return False
        with self._capture_effect_condition:
            if epoch != self._capture_epoch or self._capture_stopping.is_set():
                if effect_lease is not None:
                    effect_lease.release()
                return False
            self._capture_effects += 1
            return True

    def _leave_capture_effects(self) -> None:
        with self._capture_effect_condition:
            self._capture_effects -= 1
            if self._capture_effects == 0:
                self._capture_effect_condition.notify_all()
        effect_lease = getattr(
            self._capture_callback_context,
            "capture_effect_lease",
            None,
        )
        if effect_lease is not None:
            effect_lease.release()

    def _capture_effects_are_idle(self) -> bool:
        with self._capture_effect_condition:
            return self._capture_effects == 0

    @staticmethod
    def _thread_start_was_observed(thread: Optional[threading.Thread]) -> bool:
        """Whether a capture Thread crossed Python's start publication point."""

        if thread is None:
            return False
        missing = object()
        started = getattr(thread, "_started", missing)
        if started is not missing:
            try:
                if started.is_set():
                    return True
            except Exception:  # noqa: BLE001 - nonstandard injected Thread
                pass
            return getattr(thread, "ident", None) is not None
        # Narrow compatibility for simple injected worker doubles that expose
        # only join()/is_alive(); an alive double represents an already-started
        # owner, while a quiescent one remains conservatively unpublished.
        try:
            return bool(thread.is_alive())
        except Exception:  # noqa: BLE001 - malformed injected worker
            return getattr(thread, "ident", None) is not None

    @classmethod
    def _thread_may_start_or_is_alive(
        cls,
        thread: Optional[threading.Thread],
    ) -> bool:
        """Treat an ambiguously launched Thread as live until proven finished."""

        if thread is None:
            return False
        # A real ``threading.Thread`` (and our launch-fault subclasses) always
        # exposes ``_started``.  If that publication is absent after start was
        # attempted, the child may still transfer later and must be retained.
        # Narrow worker doubles do not expose Python's launch state; for those,
        # their explicit ``is_alive()`` result remains the only contract.
        if hasattr(thread, "_started") and not cls._thread_start_was_observed(
            thread
        ):
            return True
        return thread.is_alive()

    @classmethod
    def _thread_join_is_safe(
        cls,
        thread: Optional[threading.Thread],
    ) -> bool:
        """Whether ``join()`` cannot raise for an unpublished Python thread.

        Real ``threading.Thread`` instances publish through ``_started`` and
        must never be joined before that event. Narrow injected worker doubles
        have no hidden launch state; their explicit join method is their test or
        adapter contract and remains safe to call.
        """

        return bool(
            thread is not None
            and (
                not hasattr(thread, "_started")
                or cls._thread_start_was_observed(thread)
            )
        )

    @staticmethod
    def _capture_reader_may_start_or_is_alive(media_session: object) -> bool:
        """Preserve interrupted reader launches as possible native owners."""

        state = getattr(media_session, "may_start_or_is_alive", None)
        if state is not None:
            return bool(state() if callable(state) else state)
        # Compatibility for narrow media-session doubles used by loop tests.
        alive = getattr(media_session, "is_alive", False)
        return bool(alive() if callable(alive) else alive)

    def _capture_owner_and_effects_are_idle(
        self,
        *,
        allow_current_decode_owner: bool = False,
    ) -> bool:
        capture_thread = self._capture_thread
        media_session = self._capture_media_session
        decode_owner = self._streaming_decode_owner
        current_owner = bool(
            allow_current_decode_owner
            and decode_owner is not None
            and decode_owner.thread is threading.current_thread()
            and capture_thread is threading.current_thread()
        )
        owner_idle = True
        if decode_owner is not None:
            snapshot = decode_owner.snapshot()
            owner_idle = bool(
                current_owner
                or (
                    not snapshot.thread_alive
                    and snapshot.session_closed
                    and not snapshot.cleanup_error_type
                )
            )
        return bool(
            (
                current_owner
                or not self._thread_may_start_or_is_alive(capture_thread)
            )
            and owner_idle
            and (
                media_session is None
                or not self._capture_reader_may_start_or_is_alive(media_session)
            )
            and self._capture_effects_are_idle()
        )

    def _close_capture_input(self) -> bool:
        """Try one bounded physical input teardown, retaining on failure."""
        capture_stream = self._stream_in
        if capture_stream is None:
            return True
        try:
            try:
                closed = capture_stream.close(
                    teardown_timeout=_INPUT_TEARDOWN_TIMEOUT_SEC
                )
            except TypeError:
                # Narrow compatibility for simple injected test streams.
                closed = capture_stream.close()
        except Exception:  # noqa: BLE001 - device may already be gone
            log.exception("input close failed; retaining stream handle")
            return False
        if closed is False:
            return False
        if self._stream_in is capture_stream:
            self._stream_in = None
        media_session = self._capture_media_session
        if (
            media_session is not None
            and not self._capture_reader_may_start_or_is_alive(media_session)
        ):
            self._capture_media_session = None
        return True

    def _release_retained_audio_resources_if_idle(
        self,
        *,
        close_recorders: bool = False,
        force: bool = False,
        allow_current_decode_owner: bool = False,
    ) -> bool:
        """Collect resources retained while a capture callback held a lease.

        A final callback may call ``stop()`` from the final worker itself. The
        callback's capture-effect lease cannot be released until that nested
        stop returns, so the worker calls this helper once finalization unwinds.
        It is also the common post-join collection path for ordinary stop.
        """

        if not force and not self._capture_resource_hold.is_set():
            return True
        if not self._capture_owner_and_effects_are_idle(
            allow_current_decode_owner=allow_current_decode_owner,
        ):
            return False
        play_thread = self._play_thread
        if (
            play_thread is not None
            and self._thread_may_start_or_is_alive(play_thread)
        ):
            return False

        capture_closed = self._close_capture_input()
        with self._receipt_lock:
            with self._out_lock:
                fifo = self._fifo
                out = self._out_stream
                if fifo is not None:
                    fifo.interrupt_tags(PlaybackOutcome.INTERRUPTED)
                self._out_stream = None
                self._fifo = None
            output_closed = (
                self._close_output_exact(out) if out is not None else (
                    self._output_cleanup is None or self._output_cleanup.snapshot().closed
                )
            )
            self._terminalize_unbound_receipts()

        if not capture_closed or not output_closed:
            return False
        self._consume_output_reset()
        self._capture_resource_hold.clear()
        if close_recorders:
            self._close_recorders(
                log_completed=not self._capture_startup_rollback.is_set()
            )
        return True

    def _rollback_failed_capture_processor_launch(
        self,
        decode_session: Optional[SherpaStreamingDecodeSession],
        *,
        decode_owner: Optional[SherpaStreamingDecodeOwner] = None,
        capture_start_ambiguous: bool = False,
    ) -> None:
        """Reclaim resources when capture-processor launch does not return.

        A constructor failure precedes ownership transfer, but any exception
        raised while ``Thread.start`` waits for publication may arrive after the
        OS thread began. Fence first, then join-or-retain both capture owners
        before releasing native, recorder, finalizer, or decode state.
        """

        # Publish rollback before any worker-facing fence/wakeup. A late owner
        # or worker that observes those fences must close diagnostics as
        # incomplete, never upgrade the failed launch to a completed bundle.
        self._capture_startup_rollback.set()

        # start() opened playback admission before it launched the capture
        # processor. Fence it first, then invalidate and drain anything that
        # raced that window; no playback worker exists to consume such work.
        self._playback_stopping.set()
        self._running.clear()
        self._capture_resource_hold.set()
        with self._capture_effect_condition:
            self._capture_epoch += 1
            self._capture_stopping.set()
            self._capture_effect_condition.notify_all()

        retire_endpoint_models(self, getattr(self, "_final_recognizer", None), getattr(self, "_final_verifier", None))
        grace = max(0.01, float(self.config.block_sec) + 0.05)
        capture_thread = self._capture_thread
        if (
            capture_start_ambiguous
            and capture_thread is not None
            and not self._thread_start_was_observed(capture_thread)
        ):
            # CPython launches the OS thread before the child publishes ident
            # and sets _started. A Python signal-handler exception can land in
            # the parent's _started.wait() during that gap. Give publication
            # one bounded opportunity; if it still has not happened, retain the
            # Thread and every resource as a potentially pending owner.
            started = getattr(capture_thread, "_started", None)
            wait = getattr(started, "wait", None)
            if callable(wait):
                wait(timeout=grace)
        if capture_thread is not None and (
            (
                not capture_start_ambiguous
                and not self._thread_start_was_observed(capture_thread)
            )
            or (
                self._thread_start_was_observed(capture_thread)
                and not capture_thread.is_alive()
            )
        ):
            # Constructor/pre-transfer failures leave an unstarted Thread.
            # A published thread that already finished is equally safe to
            # normalize. Do this before a dropped-receipt callback can re-enter
            # stop(); an ambiguous unpublished Thread stays retained.
            self._capture_thread = None
            capture_thread = None
        with self._gen_lock:
            self._stop_speaking.set()
            self._speak_gen += 1
        with self._receipt_lock:
            self._drain_play_q()
            self._terminalize_unbound_receipts()
        self._stop_receipt_dispatcher()
        # A terminal callback may re-enter stop() and enqueue its playback
        # sentinel while no playback worker exists. Remove that callback-owned
        # residue before a future cleanup/restart can observe it.
        with self._receipt_lock:
            self._drain_play_q()
            self._terminalize_unbound_receipts()

        final_stage = self._final_stage
        if final_stage is not None:
            try:
                retired_finals = final_stage.close()
                for retired in retired_finals.retired:
                    work = retired.payload
                    self._emit_transcript_abort(
                        work.acoustic,
                        work.revision,
                        TranscriptAbortReason.SHUTDOWN,
                        capture_epoch=retired.scope.capture_epoch,
                    )
            except Exception:  # noqa: BLE001 - preserve the original start error
                log.exception("final stage cleanup failed during startup rollback")
        final_thread = self._final_thread
        if (
            final_thread is not None
            and final_thread is not threading.current_thread()
            and self._thread_join_is_safe(final_thread)
        ):
            final_thread.join(timeout=1.0)
            if not final_thread.is_alive():
                self._final_thread = None

        play_thread = self._play_thread
        if (
            play_thread is not None
            and play_thread is not threading.current_thread()
            and self._thread_join_is_safe(play_thread)
        ):
            play_thread.join(timeout=1.0)
            if not play_thread.is_alive():
                self._play_thread = None

        lane = self._capture_control_lane
        if lane is not None:
            lane.close()
            self._capture_control_lane = None

        self._virtual_route_stop.set()
        virtual_route_thread = self._virtual_route_thread
        if (
            virtual_route_thread is not None
            and virtual_route_thread is not threading.current_thread()
        ):
            if self._thread_join_is_safe(virtual_route_thread):
                virtual_route_thread.join(timeout=0.5)
            if not self._thread_may_start_or_is_alive(virtual_route_thread):
                self._virtual_route_thread = None

        media_session = self._capture_media_session
        capture_stream = self._stream_in
        if media_session is not None:
            media_session.request_stop()
        if capture_stream is not None:
            request_close = getattr(capture_stream, "request_close", None)
            if callable(request_close):
                request_close()

        if (
            capture_thread is not None
            and capture_thread is not threading.current_thread()
            and self._thread_start_was_observed(capture_thread)
            and capture_thread.is_alive()
        ):
            capture_thread.join(timeout=grace)
        if media_session is not None:
            media_session.join(timeout=grace)
        capture_processor_active = self._thread_may_start_or_is_alive(
            capture_thread
        )
        capture_reader_alive = bool(
            media_session is not None
            and self._capture_reader_may_start_or_is_alive(media_session)
        )
        if (
            (capture_processor_active or capture_reader_alive)
            and capture_stream is not None
        ):
            abort_read = getattr(capture_stream, "abort_read", None)
            if callable(abort_read):
                try:
                    abort_read(timeout=grace)
                except Exception:  # noqa: BLE001 - cleanup remains bounded
                    pass
            if (
                capture_processor_active
                and capture_thread is not None
                and capture_thread is not threading.current_thread()
                and self._thread_start_was_observed(capture_thread)
            ):
                capture_thread.join(timeout=_CAPTURE_FORCE_JOIN_TIMEOUT_SEC)
            if capture_reader_alive and media_session is not None:
                media_session.join(timeout=_CAPTURE_FORCE_JOIN_TIMEOUT_SEC)

        capture_processor_active = self._thread_may_start_or_is_alive(
            capture_thread
        )
        capture_reader_alive = bool(
            media_session is not None
            and self._capture_reader_may_start_or_is_alive(media_session)
        )
        decode_owner_clean = bool(
            decode_owner is None or decode_owner.close(timeout=0.0)
        )
        capture_alive = (
            capture_processor_active
            or capture_reader_alive
            or not decode_owner_clean
        )
        capture_quiesced = not capture_alive and self._capture_effects_are_idle()

        if (
            not capture_processor_active
            and decode_owner is None
            and decode_session is not None
            and not decode_session.closed
        ):
            try:
                decode_session.close()
            except Exception:  # noqa: BLE001 - retain the live owner fail-closed
                log.exception(
                    "streaming decode session cleanup failed after capture "
                    "launch failure"
                )

        startup_workers_quiesced = bool(
            capture_quiesced
            and (
                self._play_thread is None
                or not self._thread_may_start_or_is_alive(self._play_thread)
            )
            and (
                self._final_thread is None
                or not self._thread_may_start_or_is_alive(self._final_thread)
            )
            and (
                self._receipt_thread is None
                or not self._thread_may_start_or_is_alive(self._receipt_thread)
            )
            and (
                self._virtual_route_thread is None
                or not self._thread_may_start_or_is_alive(
                    self._virtual_route_thread
                )
            )
        )
        resources_closed = bool(
            startup_workers_quiesced
            and self._release_retained_audio_resources_if_idle(force=True)
        )
        if not resources_closed:
            self._capture_resource_hold.set()

        if startup_workers_quiesced and resources_closed:
            self._final_stage = None
            self._close_recorders(log_completed=False)
        if not capture_processor_active:
            self._capture_thread = None

    # --- AudioEngine ---
    @guard_kws_speaker_inference_mutation
    def start(self, callbacks: EngineCallbacks) -> None:
        prior_models = (getattr(self, "_final_recognizer", None),
                        getattr(self, "_final_verifier", None))
        prior_stop_source = getattr(self, "_verified_stop_source", None)
        try:
            self._start_impl(callbacks)
        except BaseException:
            # An early duplicate-start guard owns no new models. Only this
            # failed attempt's newly published incarnations may be retired.
            models = (getattr(self, "_final_recognizer", None),
                      getattr(self, "_final_verifier", None))
            verified_source = getattr(self, "_verified_stop_source", None)
            if verified_source is not None and verified_source is not prior_stop_source:
                verified_source.request_close()
            retire_endpoint_models(self, *(model for model in models
                                          if not any(model is prior for prior in prior_models)))
            raise

    def _start_impl(self, callbacks: EngineCallbacks) -> None:
        # Before any device, model or prior-owner work: an unqualified STOP
        # recipe never reaches a microphone by selection alone.
        refusal = stop_recipe_refusal(
            getattr(self.config, "asr_stop_confirmation", ""),
            getattr(self.config, "asr_stop_observer", ""),
        )
        if refusal:
            raise RuntimeError(refusal)
        prior_stop_source = getattr(self, "_verified_stop_source", None)
        if prior_stop_source is not None and not prior_stop_source.closed:
            raise RuntimeError("cannot start audio: previous STOP owner is still live")
        self._require_kws_speaker_inference_idle_before_mutation()
        output_owner = self._output_cleanup
        if self._output_open_uncertain or (
            output_owner is not None and not output_owner.snapshot().closed
        ):
            raise RuntimeError("cannot start audio: output cleanup remains uncertain")
        prior_decode_owner = self._streaming_decode_owner
        if prior_decode_owner is not None:
            owner_snapshot = prior_decode_owner.snapshot()
            if owner_snapshot.state not in (
                DecodeOwnerState.CLOSED,
                DecodeOwnerState.FAILED,
            ) or not owner_snapshot.session_closed:
                raise RuntimeError(
                    "cannot start audio: previous streaming decode owner is live"
                )
        prior_decode_session = self._streaming_decode_session
        if prior_decode_session is not None and not prior_decode_session.closed:
            raise RuntimeError(
                "cannot start audio: previous streaming decode owner is still live"
            )
        prior_media_session = self._capture_media_session
        if (
            prior_media_session is not None
            and self._capture_reader_may_start_or_is_alive(prior_media_session)
        ):
            raise RuntimeError(
                "cannot start audio: previous capture reader may still be live"
            )
        prior_workers = (
            ("capture thread", self._capture_thread),
            ("playback worker", self._play_thread),
            ("final worker", self._final_thread),
            ("receipt worker", self._receipt_thread),
            ("virtual-route monitor", self._virtual_route_thread),
        )
        for worker_name, worker in prior_workers:
            if worker is not None and self._thread_may_start_or_is_alive(worker):
                raise RuntimeError(
                    f"cannot start audio: previous {worker_name} is still alive"
                )
        if self._stream_in is not None:
            raise RuntimeError(
                "cannot start audio: previous input stream was retained; "
                "restart the process after the native capture operation exits"
            )
        if self._capture_resource_hold.is_set():
            raise RuntimeError(
                "cannot start audio: previous capture resources remain retained; "
                "run bounded cleanup again or restart the process"
            )
        try:
            media_queue_ms = float(self.config.media_pcm_queue_ms)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "media_pcm_queue_ms must be finite and non-negative"
            ) from exc
        if not math.isfinite(media_queue_ms) or media_queue_ms < 0.0:
            raise ValueError("media_pcm_queue_ms must be finite and non-negative")
        media_max_frames = self.config.media_pcm_queue_max_frames
        if media_queue_ms > 0.0 and (
            isinstance(media_max_frames, bool)
            or not isinstance(media_max_frames, int)
            or media_max_frames <= 0
        ):
            raise ValueError("media_pcm_queue_max_frames must be a positive integer")
        with self._kws_speaker_inference_lock:
            self._kws_speaker_inference_disabled_epoch = None
        with self._capture_effect_condition:
            if self._capture_effects:
                raise RuntimeError(
                    "cannot start audio: previous capture side effect is still active"
                )
            self._capture_epoch += 1
            capture_epoch = self._capture_epoch
            self._capture_stopping.clear()
            self._capture_resource_hold.clear()
            self._capture_startup_rollback.clear()
            self._confirm_handoff_stream_live = False
            self._confirm_handoff_pending = None
            self._acoustic_turn_tracker = AcousticTurnTracker(
                f"sherpa-{uuid.uuid4().hex}",
                source=AcousticSource.LIVE_CAPTURE,
            )
        self._capture_control_lane = CaptureControlLane()
        self._capture_authority_source_generation = -1
        self._capture_authority_source_device = None
        if self._input_agc is not None:
            # Adaptation belongs to one capture epoch. The ownership guards
            # above prove the previous reader is gone before this shared state
            # is cleared; resetting in stop() could race an in-flight block.
            self._input_agc.reset()
            self._input_agc.noise_floor_rms = float(
                self.config.input_agc_noise_floor_rms
            )
        self._last_calibration = None
        self._speech_evidence_profile = None
        self._word_cut_energy_run = 0
        self._virtual_near_end_above = False
        import sounddevice as sd  # lazy

        self._cb = callbacks
        self._playback_stopping.clear()
        self._output_state = OutputState.READY
        self._output_quarantine = False
        self._output_failure_latched = False
        self._output_reset_request = None
        self._output_reset_ack = None
        with self._virtual_route_failure_lock:
            self._virtual_route_failure = ""
            self._virtual_route_failure_in_progress = False
        self._build()
        self._verified_stop_source = None
        if self._verified_stop_enabled():
            if callbacks.input_observer is None or not callable(callbacks.on_verified_stop_result):
                raise RuntimeError("verified STOP requires the causal runtime")
            if self._final_verifier is None or self._vad is None:
                raise RuntimeError("verified STOP requires a local warmed verifier and VAD")
            self._final_verifier.warm()
            from ._sherpa_verified_stop import SherpaVerifiedStopSource
            self._verified_stop_source = SherpaVerifiedStopSource(self)
        if self.execution_purpose is SherpaExecutionPurpose.STT_CAPTURE_ONLY:
            # Warm before the microphone or final worker exists, so ambient
            # capture cannot race the same offline recognizer/verifier model.
            self._warm_capture_stt_dependencies()
        if (
            self.config.endpoint_reset_on_semantic_hold
            and self._vad is None
        ):
            raise RuntimeError(
                "endpoint_reset_on_semantic_hold requires a live VAD model"
            )
        self._running.set()
        in_dev = _norm_device(self.config.input_device)
        out_dev = (
            _norm_device(self.config.output_device)
            if self.execution_purpose is SherpaExecutionPurpose.FULL_ASSISTANT
            else None
        )
        try:
            log.info(
                "input device: %s",
                sd.query_devices(in_dev, kind="input").get("name", "?"),
            )
            if self.execution_purpose is SherpaExecutionPurpose.FULL_ASSISTANT:
                log.info(
                    "output device: %s",
                    sd.query_devices(out_dev, kind="output").get("name", "?"),
                )
        except Exception as exc:  # noqa: BLE001 - diagnostics only
            log.warning("could not query audio devices: %s", exc)
        log.info(
            "models: recognizer=%s vad=%s tts=%s kws=%s",
            self._recognizer is not None
            or (
                self._streaming_decode_session is not None
                and not self._streaming_decode_session.closed
            ),
            self._vad is not None,
            self._tts is not None,
            self._kws is not None,
        )
        # Build the fallback chain: (preferred_device, preferred_sr) ->
        # (preferred_device, native_sr) -> (system_default, preferred_sr)
        # -> (system_default, 16000). The recovering wrapper walks this
        # list on every (re)open, so the same logic that covers initial
        # bring-up also covers reopen after a mid-session PortAudio error.
        from ._recovering_input import _RecoveringInputStream

        preferred_sr = self.config.sample_rate
        try:
            dev_sr_in = int(
                sd.query_devices(in_dev, kind="input")["default_samplerate"]
            )
        except Exception:
            dev_sr_in = preferred_sr

        def _supports(device, rate):
            try:
                sd.check_input_settings(
                    device=device, samplerate=rate, channels=1, dtype="float32"
                )
                return True
            except Exception:  # noqa: BLE001 - rate unsupported; skip it
                return False

        attempts = _capture_attempts(
            in_dev,
            preferred_sr=preferred_sr,
            dev_sr_in=dev_sr_in,
            pinned_sr=int(self.config.capture_samplerate or 0),
            clean_rates=CLEAN_CAPTURE_RATES,
            supports=_supports,
        )
        if self._virtual_audio_binder is not None:
            # The delay contract selects a private ALSA PCM whose capture_node
            # is the run-owned EC source. Never fall back to the system default:
            # even a brief fallback open would violate the silent/no-mic gate.
            attempts = tuple(
                attempt for attempt in attempts if attempt.device == in_dev
            )
            if not attempts:
                raise RuntimeError(
                    "virtual delay capture PCM has no supported exact-rate attempt"
                )

        # Windows: the ADR-0082 NATIVE communications-category capture client
        # (IAudioClient2 + effects verification) replaces the old sounddevice
        # WasapiSettings(communications=True) attempt, which never existed in
        # the installed API (ADR-0019). _capture_voice_comm_applied now means
        # "a native comm stream is open AND the OS reported AEC active on it"
        # -- the flag downstream route trust binds to, so it must never be set
        # from construct-success alone. If the native path is unavailable or
        # unverified, capture falls back to a raw stream (basic ASR keeps
        # working) while the word-cut route stays unverified (fails closed).
        extra_settings = None
        use_native_comm = False
        self._capture_voice_comm_applied = False
        if self.config.capture_voice_comm:
            if sys.platform.startswith("win"):
                # The LIVE open below is the authoritative verification (each
                # WasapiCommCapture carries its own per-stream effects proof,
                # re-checked on every recovery reopen); a separate short-lived
                # probe here would just double the COM round-trips.
                use_native_comm = True
            else:
                log.info(
                    "capture_voice_comm uses the externally routed OS voice path "
                    "on this platform; no WASAPI stream setting applied"
                )

        native_comm_failed = threading.Event()
        native_comm_pin_logged = threading.Event()

        def _open(device, samplerate):
            if use_native_comm and device is not None:
                if not native_comm_pin_logged.is_set():
                    native_comm_pin_logged.set()
                    log.warning(
                        "capture_voice_comm: the native communications client "
                        "supports only the DEFAULT input device; pinned device "
                        "%r uses raw capture and the word-cut route stays "
                        "unverified (clear input_device to use the comm route)",
                        device,
                    )
            elif use_native_comm and not native_comm_failed.is_set():
                from ._wasapi_comm import WasapiCommCapture

                try:
                    cap = WasapiCommCapture(device=None, samplerate=samplerate)
                    self._comm_capture_verdict = dict(cap.verdict)
                    if not cap.verdict.get("aec_active"):
                        # Category accepted but the OS attached no AEC effect
                        # (driver lacks a Communications APO): never run
                        # voice-comm-trusted capture without proof.
                        detail = (
                            cap.effects_error
                            or f"effects={cap.verdict.get('effect_count', 0)}"
                        )
                        cap.close()
                        raise RuntimeError(
                            f"OS reports no active AEC effect ({detail})"
                        )
                    self._capture_voice_comm_applied = True
                    log.info(
                        "capture: WASAPI Communications route VERIFIED on the "
                        "live stream -- OS AEC active (ns=%s, effects=%d, "
                        "build %s, mix %s)",
                        "on" if cap.verdict.get("ns_active") else "off",
                        int(cap.verdict.get("effect_count", 0)),
                        cap.verdict.get("build", "?"),
                        f"{cap.mix_format.channels}ch@{cap.samplerate}"
                        if cap.mix_format
                        else "?",
                    )
                    return cap
                except Exception as exc:  # noqa: BLE001 - permanent fallback
                    native_comm_failed.set()
                    self._capture_voice_comm_applied = False
                    log.warning(
                        "native comm capture open failed (%s) -- falling back "
                        "to raw capture for this session; word-cut route is "
                        "unverified (ADR-0082 fail-closed)",
                        exc,
                    )
            return sd.InputStream(
                channels=1,
                samplerate=samplerate,
                dtype="float32",
                blocksize=int(samplerate * self.config.block_sec),
                device=device,
                extra_settings=extra_settings,
            )

        self._stream_in = _RecoveringInputStream(
            attempts,
            opener=_open,
            on_state=self._on_capture_state,
            channels=1,
            block_seconds=self.config.block_sec,
            pre_start_validate=(
                (lambda _candidate, _attempt: self._bind_virtual_capture_route())
                if self._virtual_audio_binder is not None
                else None
            ),
            recovery_enabled=self._virtual_audio_binder is None,
        )
        try:
            self._stream_in.open()
        except Exception:
            self._running.clear()
            if self._stream_in.close(teardown_timeout=_INPUT_TEARDOWN_TIMEOUT_SEC):
                self._stream_in = None
            else:
                log.error("startup input cleanup retained a native stream")
            raise
        self._capture_sr = self._stream_in.actual_samplerate
        if self._virtual_audio_binder is not None:
            try:
                self._bind_virtual_capture_route()
            except Exception:
                self._running.clear()
                if self._stream_in.close(teardown_timeout=_INPUT_TEARDOWN_TIMEOUT_SEC):
                    self._stream_in = None
                else:
                    log.error("virtual-route input cleanup retained a native stream")
                raise
        # Stateful anti-aliased resampler for the capture hot path (soxr ->
        # scipy polyphase -> linear). Replaces the old per-block np.interp, which
        # aliased content >8 kHz into the speech band and corrupted ASR features.
        self._resampler = (
            AudioResampler(
                self._capture_sr, preferred_sr, quality=self.config.resampler_quality
            )
            if self._capture_sr != preferred_sr
            else None
        )
        self._pre_gain_resampler = (
            AudioResampler(
                self._capture_sr,
                preferred_sr,
                quality=self.config.resampler_quality,
            )
            if self._capture_sr != preferred_sr
            else None
        )
        if self._capture_sr != preferred_sr:
            kind = self._resampler.kind if self._resampler else "linear"
            print(
                f"[sherpa] mic rejected {preferred_sr} Hz; capturing at "
                f"{self._capture_sr} Hz and resampling to {preferred_sr} Hz ({kind})"
            )
        if self._record_path:
            try:
                self._open_recorders()
            except BaseException:
                # A sidecar open failure must not strand the primary recorder or
                # the already-open microphone before runtime ownership begins.
                self._running.clear()
                if self._stream_in.close(teardown_timeout=_INPUT_TEARDOWN_TIMEOUT_SEC):
                    self._stream_in = None
                else:
                    log.error("failed-recorder input cleanup retained a native stream")
                raise
        try:
            if self.config.input_calibrate:
                self._calibrate_input()
            actual_selector = getattr(self._stream_in, "actual_device", in_dev)
            self._resolve_capture_domain(sd, actual_selector, startup=True)
            self._rebind_speech_evidence_domain()
            self._require_word_cut_speaker_authority()
            self._require_verified_stop_speaker_authority()
        except Exception:
            self._running.clear()
            if self._stream_in.close(teardown_timeout=_INPUT_TEARDOWN_TIMEOUT_SEC):
                self._stream_in = None
            else:
                log.error("failed-start input cleanup retained a native stream")
            self._close_recorders(log_completed=False)
            raise
        if media_queue_ms > 0.0:
            try:
                self._capture_media_session = CaptureMediaSession(
                    self._stream_in,
                    block_seconds=self.config.block_sec,
                    buffer_ms=media_queue_ms,
                    max_frames=media_max_frames,
                    capture_epoch=capture_epoch,
                    context_provider=self._snapshot_capture_context,
                    input_context_cell=(
                        callbacks.input_observer.context_cell
                        if self._verified_stop_enabled() else None
                    ),
                )
            except BaseException:
                self._rollback_failed_capture_processor_launch(
                    None,
                    capture_start_ambiguous=False,
                )
                raise
        else:
            self._capture_media_session = None
        self._launch_runtime_workers(capture_epoch=capture_epoch)

    def _launch_runtime_workers(self, *, capture_epoch: int) -> None:
        """Launch every post-input worker as one rollback transaction."""

        decode_session: Optional[SherpaStreamingDecodeSession] = None
        decode_owner: Optional[SherpaStreamingDecodeOwner] = None
        capture_start_attempted = False
        try:
            self._start_virtual_route_monitor()
            decode_session = self._claim_streaming_decode_session()
            if decode_session is not None:
                capture_generation = (
                    self._capture_media_session.generation
                    if self._capture_media_session is not None
                    else int(getattr(self._stream_in, "generation", 0) or 0)
                )
                self._decode_run_sequence += 1
                decode_owner = SherpaStreamingDecodeOwner(
                    decode_session,
                    run_id=self._decode_run_sequence,
                    capture_scope=CaptureScope(
                        capture_epoch=capture_epoch,
                        capture_generation=capture_generation,
                    ),
                    processor=self._streaming_decode_owner_loop,
                )
                self._streaming_decode_owner = decode_owner
                # Compatibility alias only. The owner object is the authority.
                self._capture_thread = decode_owner.thread
                capture_start_attempted = True
                decode_owner.start(timeout=1.0)
            else:
                # Model-less compatibility path: it logs the established
                # diagnostic and performs no native decode ownership.
                capture_thread = threading.Thread(
                    target=self._capture_loop,
                    args=(None,),
                    daemon=True,
                    name="speaker-streaming-decode-owner",
                )
                self._capture_thread = capture_thread
                capture_start_attempted = True
                capture_thread.start()

            # The complete processor is bound and waiting on the mailbox. Only
            # then may the native reader publish PCM; startup model/thread latency
            # therefore cannot manufacture an avoidable backpressure gap.
            media_session = self._capture_media_session
            if media_session is not None:
                media_session.start()

            if self.execution_purpose is SherpaExecutionPurpose.FULL_ASSISTANT:
                self._start_receipt_dispatcher()
                self._play_thread = threading.Thread(
                    target=self._playback_loop,
                    daemon=True,
                )
                self._play_thread.start()
            else:
                self._playback_stopping.set()
            # Bind the exact single-run final stage into its worker so a later
            # restart can never redirect an old thread into new-run work.
            final_stage = self._final_stage
            if final_stage is not None:
                self._final_thread = threading.Thread(
                    target=self._final_worker,
                    args=(final_stage,),
                    daemon=True,
                )
                self._final_thread.start()
            if not self._capture_epoch_is_current(capture_epoch):
                raise RuntimeError("capture run stopped during worker startup")
            if decode_session is not None:
                if decode_owner is None:
                    raise RuntimeError("streaming decode owner was not constructed")
                owner_snapshot = decode_owner.snapshot()
                if (
                    owner_snapshot.state is not DecodeOwnerState.RUNNING
                    or not owner_snapshot.ready
                    or owner_snapshot.terminal
                    or not owner_snapshot.thread_alive
                    or owner_snapshot.session_closed
                ):
                    raise RuntimeError(
                        "streaming decode owner stopped during worker startup"
                    )
            if media_session is not None and media_session.error is not None:
                raise RuntimeError(
                    "native capture reader failed during worker startup"
                ) from media_session.error
        except BaseException:
            self._rollback_failed_capture_processor_launch(
                decode_session,
                decode_owner=decode_owner,
                capture_start_ambiguous=capture_start_attempted,
            )
            raise

    def stop(self) -> None:
        self._playback_stopping.set()
        if self._output_state is not OutputState.POISONED:
            self._set_output_state(OutputState.STOPPED)
        with self._gen_condition:
            self._gen_condition.notify_all()
        self._virtual_route_stop.set()
        self._word_cut_energy_run = 0
        self._virtual_near_end_above = False
        retained_capture_resources_on_entry = self._capture_resource_hold.is_set()
        self._capture_resource_hold.set()
        with self._capture_effect_condition:
            # Epoch invalidation is the linearization point: no later capture
            # side-effect lease can be admitted for this run. Existing leases
            # remain counted until their capture owner releases them.
            self._capture_epoch += 1
            self._capture_stopping.set()
            self._end_barge_confirm()
            self._capture_effect_condition.notify_all()
        # Epoch invalidation wins first. The engine-local inference lock then
        # guarantees either this stop observes the published exact owner, or a
        # not-yet-published capture path observes _capture_stopping and never
        # starts it.
        self._abandon_owned_kws_speaker_inference()
        if self._capture_control_lane is not None:
            self._capture_control_lane.close()
        self._running.clear()
        verified_source = getattr(self, "_verified_stop_source", None)
        if verified_source is not None:
            verified_source.request_close()
        retire_endpoint_models(self, getattr(self, "_final_recognizer", None), getattr(self, "_final_verifier", None))
        final_stage = self._final_stage
        if final_stage is not None:
            # Close is the final-stage linearization point. It fences the active
            # lease, wakes a blocked worker, and transfers every still-queued
            # item to this shutdown owner regardless of diagnostic settings.
            retired_finals = final_stage.close()
            for retired in retired_finals.retired:
                work = retired.payload
                self._emit_transcript_abort(
                    work.acoustic,
                    work.revision,
                    TranscriptAbortReason.SHUTDOWN,
                    capture_epoch=retired.scope.capture_epoch,
                )
        virtual_route_thread = self._virtual_route_thread
        if (
            virtual_route_thread is not None
            and virtual_route_thread is not threading.current_thread()
        ):
            if not self._thread_join_is_safe(virtual_route_thread):
                log.warning(
                    "virtual-route monitor launch outcome is ambiguous; retaining it"
                )
            else:
                virtual_route_thread.join(timeout=0.5)
                if virtual_route_thread.is_alive():
                    log.warning(
                        "virtual-route monitor did not exit within 0.5s; retaining it"
                    )
                else:
                    self._virtual_route_thread = None
        self._stop_speaking.set()
        # Capture owns a blocking PortAudio read.  Phase one closes only the
        # wrapper admission/recovery gate; a healthy read then returns within one
        # configured block and the capture loop exits before processing it.  Join
        # that owner before physically handing PortAudio's buffer back.  Only a
        # genuinely stuck read reaches bounded abort; native close still waits.
        capture_stream = self._stream_in
        capture_thread = self._capture_thread
        decode_owner = self._streaming_decode_owner
        media_session = self._capture_media_session
        if media_session is not None:
            # Wake the processor immediately and fence further offers. The
            # native reader itself is released by request_close()/abort below.
            media_session.request_stop()
        if capture_stream is not None:
            request_close = getattr(capture_stream, "request_close", None)
            if callable(request_close):
                request_close()
        capture_grace = max(0.01, float(self.config.block_sec) + 0.05)
        if (
            capture_thread is not None
            and capture_thread is not threading.current_thread()
            and self._thread_start_was_observed(capture_thread)
        ):
            capture_thread.join(timeout=capture_grace)
        if media_session is not None:
            media_session.join(timeout=capture_grace)
        capture_processor_alive = self._thread_may_start_or_is_alive(
            capture_thread
        )
        capture_reader_alive = bool(
            media_session is not None
            and self._capture_reader_may_start_or_is_alive(media_session)
        )
        native_reader_alive = (
            capture_reader_alive
            if media_session is not None
            else capture_processor_alive
        )
        if native_reader_alive and capture_stream is not None:
            log.warning(
                "capture reader did not quiesce within %.3fs; requesting "
                "bounded input abort",
                capture_grace,
            )
            abort_read = getattr(capture_stream, "abort_read", None)
            if callable(abort_read):
                try:
                    abort_read(timeout=capture_grace)
                except Exception:  # noqa: BLE001 - device may already be gone
                    pass
            if media_session is not None:
                media_session.join(timeout=_CAPTURE_FORCE_JOIN_TIMEOUT_SEC)
            elif (
                capture_thread is not None
                and capture_thread is not threading.current_thread()
                and self._thread_start_was_observed(capture_thread)
            ):
                capture_thread.join(timeout=_CAPTURE_FORCE_JOIN_TIMEOUT_SEC)
        if (
            media_session is not None
            and capture_thread is not None
            and capture_thread is not threading.current_thread()
            and self._thread_start_was_observed(capture_thread)
            and capture_thread.is_alive()
        ):
            capture_thread.join(timeout=_CAPTURE_FORCE_JOIN_TIMEOUT_SEC)
        decode_owner_clean = bool(
            decode_owner is None or decode_owner.close(timeout=0.0)
        )
        capture_alive = bool(
            self._thread_may_start_or_is_alive(capture_thread)
            or (
                media_session is not None
                and self._capture_reader_may_start_or_is_alive(media_session)
            )
            or not decode_owner_clean
        )
        capture_effects_idle = self._capture_effects_are_idle()
        capture_quiesced = not capture_alive and capture_effects_idle
        # The early epoch-invalidation clear restores volume immediately.  A
        # capture effect admitted just before that fence is allowed to finish and
        # may have banked confirm PCM after the first clear, so clear once more
        # after the bounded capture/decode joins.  If ownership was retained,
        # the resource hold forbids restart until a later stop observes it idle.
        self._end_barge_confirm()
        capture_closed = True
        if capture_stream is not None and capture_quiesced:
            capture_closed = self._close_capture_input()
        if capture_quiesced and capture_closed:
            self._capture_resource_hold.clear()
        else:
            # Retain the wrapper + native handle.  Letting an uninterruptible
            # daemon leak at shutdown is safer than concurrent close/read native
            # allocator corruption; stop() remains bounded.
            log.error(
                "capture owner/effect or input remains active after bounded shutdown; "
                "retaining audio resources and proceeding"
            )
        # Tear the live output stream down BEFORE pushing the sentinel / joining
        # the play thread. On a dead/stalled device the play thread can be blocked
        # in FIFO.write() and would never reach _play_q.get() to see the sentinel,
        # so the join below would hang (the classic "second Ctrl-C needed"
        # shutdown). _stop_speaking is already set (above), which is the
        # should_abort predicate that releases a blocked producer; flush()'s
        # notify_all also wakes it. We use stop()/close() (NOT abort) for a clean
        # device handback -- PortAudio stop() JOINS the callback so none fires
        # post-close. On a healthy/idle stream this is cheap. Emits no
        # barge_in_stop metric (teardown, not an interruption).
        with self._receipt_lock:
            self._drain_play_q()
            if (
                not self._capture_resource_hold.is_set()
                and not retained_capture_resources_on_entry
            ):
                # Claim the shared playback objects before closing them.  The
                # playback worker may reach its finally block while stop() is
                # still joining capture; clearing the shared identity makes
                # exactly one side own native teardown and leaves restart state
                # free of stale closed handles.
                with self._out_lock:
                    fifo = self._fifo
                    out = self._out_stream
                    self._fifo = None
                    self._out_stream = None
                if fifo is not None:
                    fifo.interrupt_tags(PlaybackOutcome.INTERRUPTED)
                if out is not None:
                    self._close_output_exact(out)
            self._terminalize_unbound_receipts()
        play_thread = self._play_thread
        wake_play_thread = bool(
            play_thread is not None
            and play_thread is not threading.current_thread()
            and play_thread.is_alive()
        )
        if wake_play_thread:
            sentinel = (None, None, 0, None, None)
            try:
                self._play_q.put_nowait(sentinel)
            except queue.Full:
                # Admissions are gated above; a full queue can only contain
                # work that raced the gate before it closed. Drop it with
                # receipts, then reserve the wake slot without blocking.
                self._drain_play_q()
                try:
                    self._play_q.put_nowait(sentinel)
                except queue.Full:
                    pass
        if (
            play_thread is not None
            and play_thread is not threading.current_thread()
        ):
            if not self._thread_join_is_safe(play_thread):
                log.warning(
                    "playback thread launch outcome is ambiguous; retaining it"
                )
            else:
                play_thread.join(timeout=1.0)
                if play_thread.is_alive():
                    log.warning(
                        "playback thread did not exit within 1.0s; proceeding"
                    )
                    if self._diagnostic_bundle is not None:
                        self._diagnostic_bundle.invalidate("playback_timeout")
        # A worker can leave its loop after `_running` clears without consuming
        # the wake item. Remove that private sentinel before any later restart;
        # playback admissions remain fenced for this whole shutdown.
        with self._receipt_lock:
            self._drain_play_q()
        if (
            self._final_thread is not None
            and self._final_thread is not threading.current_thread()
        ):
            if not self._thread_join_is_safe(self._final_thread):
                log.warning(
                    "final ASR thread launch outcome is ambiguous; retaining it"
                )
            else:
                self._final_thread.join(timeout=1.0)
                if self._final_thread.is_alive():
                    log.warning(
                        "final ASR thread did not exit within 1.0s; proceeding"
                    )
                    if self._diagnostic_bundle is not None:
                        self._diagnostic_bundle.invalidate("finalizer_timeout")
        # An admitted async-final callback can be the only capture effect still
        # active at the first snapshot above, then finish while the worker joins.
        # Re-evaluate once after both shared audio workers have had their bounded
        # joins. If ownership really quiesced, collect everything skipped under
        # the capture hold; otherwise retain it for a later bounded stop.
        if self._capture_resource_hold.is_set() or retained_capture_resources_on_entry:
            if not self._release_retained_audio_resources_if_idle(
                force=retained_capture_resources_on_entry
            ):
                self._capture_resource_hold.set()
                log.error(
                    "capture/playback owner or effect remains active after "
                    "worker joins; retaining shared audio resources"
                )
        # A native TTS call may ignore cancellation beyond the bounded join.
        # Resolve every remaining accepted ownership while the dispatcher is
        # still alive. Any exact FIFO terminal event was appended earlier and
        # therefore wins the deque order; duplicates are ignored by the ticket.
        with self._receipt_lock:
            pending_receipts = tuple(self._receipt_pending)
        for ticket in pending_receipts:
            self._queue_direct_receipt(
                ticket,
                PlaybackOutcome.INTERRUPTED
                if ticket.claimed
                else PlaybackOutcome.DROPPED,
                force=True,
            )
        if not self._drain_receipt_dispatcher(timeout=0.5):
            log.warning("playback receipts still pending after bounded shutdown drain")
            if self._diagnostic_bundle is not None:
                self._diagnostic_bundle.invalidate("receipt_timeout")
        self._stop_receipt_dispatcher()
        if not self._capture_resource_hold.is_set():
            self._retire_keyword_stream()
            self._close_recorders(
                log_completed=not self._capture_startup_rollback.is_set()
            )
        elif self._diagnostic_bundle is not None:
            # A retained native capture owner must not leave the private writer
            # and its manifest open forever. The composite writer rejects late
            # capture offers safely and publishes explicitly incomplete evidence.
            self._diagnostic_bundle.invalidate("capture_shutdown_timeout")
            self._close_recorders(log_completed=False)

    def speak(self, text: str, on_done: Optional[Callable[[], None]] = None) -> None:
        if self.execution_purpose is SherpaExecutionPurpose.STT_CAPTURE_ONLY:
            raise RuntimeError("playback is unavailable for STT capture-only")
        self._submit_playback(text, on_done=on_done, ticket=None, style=None)

    def speak_tracked(
        self,
        speech: TrackedSpeech,
        *,
        on_terminal: Callable[[PlaybackReceipt], None],
        on_started: Optional[Callable[[str], None]] = None,
    ) -> None:
        if self.execution_purpose is SherpaExecutionPurpose.STT_CAPTURE_ONLY:
            raise RuntimeError("playback is unavailable for STT capture-only")
        ticket = _TrackedPlaybackCall(
            speech=speech,
            on_terminal=on_terminal,
            on_started=on_started,
            sink_text=speech.text,
        )
        with self._receipt_lock:
            self._receipt_pending.add(ticket)
        if self._running.is_set():
            self._start_receipt_dispatcher()
        try:
            self._submit_playback(
                speech.text,
                on_done=None,
                ticket=ticket,
                style=speech.style,
            )
        except Exception:
            self._queue_direct_receipt(ticket, PlaybackOutcome.FAILED)
            raise

    def _submit_playback(
        self,
        text: str,
        *,
        on_done: Optional[Callable[[], None]],
        ticket: Optional[_TrackedPlaybackCall],
        style: Optional[SpeechStyle],
    ) -> None:
        if self.execution_purpose is SherpaExecutionPurpose.STT_CAPTURE_ONLY:
            raise RuntimeError("playback is unavailable for STT capture-only")
        # Non-blocking: hand the utterance to the single playback worker. Keeping
        # one sink (instead of a thread per call) is what makes sentence-level
        # streaming play in order rather than on top of itself.
        if self.output_state in (OutputState.UNAVAILABLE, OutputState.RECOVERABLE, OutputState.POISONED):
            if on_done:
                on_done()
            self._queue_direct_receipt(ticket, PlaybackOutcome.FAILED)
            return
        if self._playback_stopping.is_set():
            if on_done:
                on_done()
            self._queue_direct_receipt(ticket, PlaybackOutcome.DROPPED)
            return
        if self._tts is None:
            if on_done:
                on_done()
            self._queue_direct_receipt(ticket, PlaybackOutcome.FAILED)
            return
        if ticket is not None and not self._running.is_set():
            self._queue_direct_receipt(ticket, PlaybackOutcome.DROPPED)
            return
        # Expressive markup (opt-in): strip a leading [emotion:.. voice:.. rate:..]
        # tag off the text and carry the parsed directives to _synthesize, which
        # maps them to this utterance's (sid, speed). Default OFF -> no parsing,
        # byte-identical. A tag-only emission (nothing left to say) is dropped.
        directives = None
        if self.config.tts_markup:
            raw_text = text
            prepared = prepare_speech_style(
                text,
                style=style,
                voices=self.config.tts_speaker_voices.keys(),
                emotions=self.config.tts_emotion_speed_map.keys(),
            )
            text = prepared.text
            directives = style_to_directives(prepared.style) or None
            if raw_text != text or raw_text.lstrip().startswith("["):
                log.info(
                    "tts sanitize: %s",
                    json.dumps(
                        {
                            "raw": raw_text,
                            "spoken": text,
                            "directives": directives or {},
                            "status": (
                                "parsed" if raw_text != text else "unrecognized_tag"
                            ),
                        },
                        sort_keys=True,
                        ensure_ascii=True,
                        default=str,
                    ),
                )
            if not text:
                if on_done:
                    on_done()
                self._queue_direct_receipt(ticket, PlaybackOutcome.DROPPED)
                return
        if ticket is not None:
            ticket.sink_text = text
        with self._receipt_lock:
            if self.output_state in (OutputState.UNAVAILABLE, OutputState.RECOVERABLE, OutputState.POISONED):
                if on_done:
                    on_done()
                self._queue_direct_receipt(ticket, PlaybackOutcome.FAILED)
                return
            if self._playback_stopping.is_set():
                if on_done:
                    on_done()
                self._queue_direct_receipt(ticket, PlaybackOutcome.DROPPED)
                return
            self._enqueue_play(text, on_done, directives, ticket)

    def stop_speaking(self) -> None:
        # Cut the current utterance and discard whatever is queued behind it, so
        # a barge-in flushes pending speech instead of letting it play out.
        # A confirmed barge already set the stop flag and bumped _speak_gen in
        # its generation compare-and-claim. Do not bump twice when its callback
        # re-enters here; the outstanding claim also prevents a later playback
        # run from starting until this cut effect returns.
        with self._gen_lock:
            self._stop_speaking.set()
            if getattr(self, "_confirmed_barge_claim", None) is None:
                # Bump the generation atomically with every ordinary stop
                # (rc-3): every sentence enqueued before now is invalidated, so
                # one that slipped past the queue drain is skipped by the worker.
                self._speak_gen += 1
        if getattr(self, "_output_quarantine", False):
            with self._receipt_lock:
                self._drain_play_q()
                if self._fifo is not None:
                    self._fifo.interrupt_tags(PlaybackOutcome.FAILED, 0)
            return  # keep existing speaking/echo quarantine until exact cleanup
        # Cut the live audio by FLUSHING the playback FIFO rather than aborting
        # the stream. flush() drops every queued sample in one short lock, so the
        # very next PortAudio callback emits a silent zero-fill -- equivalent to
        # abort() discarding the device buffer, but the stream STAYS OPEN playing
        # silence (cheaper; avoids the abort->restart race). _stop_speaking (set
        # above) also early-returns the producer write() and releases a producer
        # blocked in FIFO.write via its should_abort predicate. Residual latency
        # is now one-two low-latency callback periods, comparable to abort()'s.
        cut = False
        fade_fifo: Optional[PlaybackFIFO] = None
        fade_tags: tuple[object, ...] = ()
        with self._receipt_lock:
            self._drain_play_q()
            with self._out_lock:
                if (
                    self._out_stream is not None
                    and self._fifo is not None
                    and self._speaking.is_set()
                ):
                    # Fade only the already-started head owner. Later/unheard
                    # fragments are hard-dropped and can never become audible
                    # merely because the user cut the prior fragment.
                    fade = (
                        int(self._play_sr * self.config.barge_fade_ms / 1000.0)
                        if self._play_sr
                        else 0
                    )
                    fade_fifo = self._fifo
                    fade_tags = fade_fifo.interrupt_tags(
                        PlaybackOutcome.INTERRUPTED,
                        fade,
                    )
                    cut = True
            # A stop can win while a claimed request is still opening the device
            # and has no FIFO tag yet. Resolve it before releasing the admission/
            # bind lock so a fresh post-stop request is not swept up.
            self._terminalize_unbound_receipts()
        if fade_fifo is not None and fade_tags:
            # A wedged native TTS call may never reach the playback worker's
            # drain epilogue. Expire the exact retained fade lease independently
            # so barge-in still terminalizes; expire_tags preserves any fresh
            # fragment later appended behind this head owner.
            fade_grace = max(
                0.05,
                self.config.barge_fade_ms / 1000.0 + 0.05,
            )
            timer = threading.Timer(
                fade_grace,
                fade_fifo.expire_tags,
                args=(fade_tags,),
            )
            timer.daemon = True
            timer.start()
        # Playback is being cut: drop the echo reference so the capture loop
        # doesn't keep gating barge-in against a level that is no longer audible.
        self._playback_level = 0.0
        self._last_playback_at = 0.0
        # Authoritatively close the dry-gap window too: after a cut, zero-reads
        # are the flushed FIFO draining, not inter-sentence starvation. (The
        # worker's finally also clears this once the drained queue is observed;
        # resetting here removes any dependence on that ordering.)
        self._synth_active = False
        # A stop/barge ends any open confirm window and restores full volume for
        # the next reply (idempotent; the confirm path also restores on its own).
        self._end_barge_confirm()
        # AUTHORITATIVELY end the speaking state HERE (RC-2). A barge-in/stop is
        # "stop now"; ownership of the _speaking transition must NOT be left to the
        # playback worker's epilogue (sherpa.py finally, ~_speaking.clear()), which
        # only runs after _synthesize()/tts.generate() returns. If that native TTS
        # call wedges, the worker never clears _speaking, the capture loop keeps
        # `continue`-ing past ASR, and the assistant goes DEAF for the rest of the
        # session (observed: speaking=True for ~15 s after a 2 s reply, ending in
        # "playback thread did not exit within 1.0s"). So clear it here so ASR
        # resumes at once, re-arm the one-per-run barge latch (otherwise it stays
        # latched True and disarms further barge-ins), and reset the echo refs the
        # worker would otherwise reset. All idempotent -- the worker clearing them
        # again on its way out is harmless.
        with self._receipt_lock:
            if getattr(self, "_output_quarantine", False):
                return  # a concurrent failure retained uncertain native audio
            self._speaking.clear()
        self._barge_in_fired_this_run = False
        self._word_cut_energy_run = 0
        self._virtual_near_end_above = False
        self._last_speaking_end = (
            time.monotonic()
        )  # arm the L2 post-speaking refractory
        if self._echo_coherence is not None:
            self._echo_coherence.reset()
        if self._dtd is not None:
            self._dtd.new_run()  # charts persist (2026-06-10); only the candidate run clears
        self._clear_playback_reference()
        if self._aec is not None:
            self._aec.reset()
        if self._aec_asr is not None:
            self._aec_asr.reset()
        # Stamp the *true* audible-stop instant (when the FIFO was flushed), not
        # when synthesis later notices the flag. Only when we actually flushed a
        # speaking stream, so a no-op stop (nothing playing) records nothing --
        # preserving the old aborted-guarded behavior.
        if cut:
            self._emit_capture_callback(self._cb.on_metric, BARGE_IN_STOP)

    @property
    def is_speaking(self) -> bool:
        return self._speaking.is_set()

    def _warm_capture_stt_dependencies(self) -> None:
        """Warm selected-final dependencies before capture workers exist."""

        try:
            if self._final_recognizer is not None:
                sample_count = max(1, int(self.config.sample_rate * 0.3))
                stream = self._final_recognizer.create_stream()
                stream.accept_waveform(
                    self.config.sample_rate,
                    np.zeros(sample_count, dtype="float32"),
                )
                self._final_recognizer.decode_stream(stream)
                # Force lazy result materialization; recognized silence is
                # discarded and never logged, rendered, or emitted.
                _ = stream.result
            if self._punct is not None:
                self._punct.add_punctuation("ok")
            if self._final_verifier is not None:
                verifier_warm = getattr(self._final_verifier, "warm", None)
                if not callable(verifier_warm):
                    raise RuntimeError("selected verifier has no warm boundary")
                verifier_warm()
        except Exception as exc:
            raise RuntimeError("capture-only STT warm-up failed") from exc
        self._capture_stt_warmed = True

    def warm_stt(self) -> None:
        """Attest that capture-purpose STT was warmed before mic open."""

        if self.execution_purpose is not SherpaExecutionPurpose.STT_CAPTURE_ONLY:
            raise RuntimeError("capture-only STT warm-up requires capture purpose")
        if not self._capture_stt_warmed:
            raise RuntimeError("capture-only STT warm-up is incomplete")

    def warm(self) -> None:
        """Pay the TTS model's cold-start cost before the first reply, off the
        hot path. Best-effort: a failure just means the first synthesis is cold,
        as before. Called from the runtime's background warm thread once
        ``start()`` has built the models.

        The recognizer and keyword spotter are fed continuously by the capture
        loop from the moment capture begins, so they JIT on the first blocks of
        ambient audio; the VAD is tiny. What stays cold until the first *reply* /
        first *final* are: the TTS (touched only by the idle playback thread),
        the punctuation restorer, and the speaker-ID embedder (both run only on a
        final) -- so we exercise those three here. Everything is best-effort and
        synthesized output is discarded (never enqueued for playback), so nothing
        is heard; it just makes turn 1 land sooner."""
        import numpy as np

        # TTS (vits) -- the biggest cold cost. Under the lock so it never races a
        # live first-reply synthesis; skipped if something is already speaking.
        # When the streaming-compatible normalize-RMS path is selected, retain
        # only the discarded warm clip's scalar gain. That lets the first audible
        # fragment use the callback path instead of paying one whole-clip render
        # merely to establish the feed-forward gain.
        tts = self._tts
        if tts is not None and not self._speaking.is_set():
            try:
                tts_warmed = False
                with self._tts_lock:
                    # Recheck after acquiring the model lock: a first reply may
                    # have claimed playback while this warm thread was waiting.
                    if self._speaking.is_set():
                        warm_audio = None
                    else:
                        warm_audio = tts.generate(
                            "ok",
                            sid=self.config.tts_speaker_id,
                            speed=self.config.tts_speed,
                        )
                        tts_warmed = True
                    if (
                        warm_audio is not None
                        and self.config.tts_target_rms > 0.0
                        and not self.config.tts_output_leveler
                    ):
                        warm_samples = np.asarray(
                            getattr(warm_audio, "samples", ()), dtype="float32"
                        ).reshape(-1)
                        if self.config.tts_dc_block:
                            warm_sr = int(
                                getattr(warm_audio, "sample_rate", 0)
                                or getattr(tts, "sample_rate", 0)
                                or self._tts_sr
                                or 22050
                            )
                            # Match the live synth chain's RMS domain without
                            # polluting its long-lived cross-sentence filter
                            # state with audio that is never played.
                            warm_samples = DCBlocker(
                                warm_sr, self.config.tts_dc_block_hz
                            ).process(warm_samples)
                        warm_rms = rms_of(warm_samples)
                        if warm_rms > 1e-6:
                            self._tts_normalize_gain = min(
                                float(self.config.tts_target_rms) / warm_rms,
                                20.0,
                            )
                if tts_warmed:
                    log.info("sherpa TTS warm-up complete")
            except Exception:  # noqa: BLE001 - warm-up is best-effort, never fatal
                log.debug("sherpa TTS warm-up failed", exc_info=True)
        # Punctuation restorer -- runs only on a final, so it's cold on turn 1.
        if self._punct is not None:
            try:
                self._punct.add_punctuation("ok")
            except Exception:  # noqa: BLE001 - best-effort
                log.debug("punctuation warm-up failed", exc_info=True)
        # The opt-in endpoint verifier is lazy so default startup remains
        # byte-identical. When selected, pay its model-load cost on the shared
        # background warm path instead of the first user's final.
        warming_verifier = self._final_verifier
        verifier_warm = getattr(warming_verifier, "warm", None)
        if callable(verifier_warm):
            try:
                verifier_warm()
                log.info("final ASR verifier warm-up complete")
            except Exception:  # noqa: BLE001 - first decode still fails open
                log.debug("final ASR verifier warm-up failed", exc_info=True)
                self._disable_final_verifier_after_error(
                    "asr_final_verifier_disabled_after_warm_error",
                    expected_verifier=warming_verifier,
                )
        # Word-cut startup already warms required speaker authority synchronously
        # before capture. Keep this idempotent retry for optional input gating.
        self._warm_speaker_gate()

    def _replace_speaker_gate(self, gate: Optional[SpeakerGate]) -> None:
        """Install one gate incarnation and retire every prior warm receipt."""

        lock = getattr(self, "_speaker_gate_state_lock", None)
        if lock is None:  # narrow ``__new__`` fixtures
            lock = threading.Lock()
            self._speaker_gate_state_lock = lock
        with lock:
            self._speaker_gate = gate
            self._speaker_gate_incarnation = (
                int(getattr(self, "_speaker_gate_incarnation", 0)) + 1
            )
            self._speaker_gate_warm_generation = (
                int(getattr(self, "_speaker_gate_warm_generation", 0)) + 1
            )
            self._speaker_gate_warmed = False
            self._speaker_gate_warm_model_generation = None

    def _publish_speaker_gate_warm(
        self,
        gate: SpeakerGate,
        incarnation: int,
        warmed: bool,
        model_generation: Optional[int],
    ) -> bool:
        """Publish only if the model warmed is still the installed gate."""

        if (
            type(incarnation) is not int
            or type(warmed) is not bool
            or (model_generation is not None and type(model_generation) is not int)
            or (warmed and model_generation is None)
        ):
            return False
        lock = getattr(self, "_speaker_gate_state_lock", None)
        if lock is None:
            return False
        with lock:
            if (
                self._speaker_gate is not gate
                or self._speaker_gate_incarnation != incarnation
            ):
                return False
            if self._speaker_gate_warmed is not warmed:
                self._speaker_gate_warm_generation += 1
            self._speaker_gate_warmed = warmed
            self._speaker_gate_warm_model_generation = (
                model_generation if warmed else None
            )
            return warmed

    def _warm_speaker_gate(self) -> bool:
        """Construct/JIT speaker embedding off the real-time capture thread."""
        lock = getattr(self, "_speaker_gate_state_lock", None)
        if lock is None:  # narrow ``__new__`` fixtures
            lock = threading.Lock()
            self._speaker_gate_state_lock = lock
        with lock:
            gate = self._speaker_gate
            incarnation = int(getattr(self, "_speaker_gate_incarnation", 0))
            if gate is None:
                return False
            warmed = bool(self._speaker_gate_warmed)
            warm_model_generation = getattr(
                self,
                "_speaker_gate_warm_model_generation",
                None,
            )
        if warmed:
            try:
                current_authority = SpeakerGate.authority_state(gate)
            except Exception:  # noqa: BLE001 - retry the real warm below
                current_authority = None
            if (
                type(current_authority) is SpeakerGateAuthority
                and current_authority.model_generation == warm_model_generation
            ):
                with lock:
                    if (
                        self._speaker_gate is gate
                        and self._speaker_gate_incarnation == incarnation
                        and self._speaker_gate_warmed
                        and self._speaker_gate_warm_model_generation
                        == warm_model_generation
                    ):
                        return True
            self._publish_speaker_gate_warm(
                gate,
                incarnation,
                False,
                None,
            )
        try:
            before_warm = SpeakerGate.authority_state(gate)
            silence = np.zeros(int(self.config.sample_rate * 0.3), dtype="float32")
            self._reap_finished_owned_kws_speaker_inference()
            embedding = gate.try_embed(silence, self.config.sample_rate)
            warm_authority = SpeakerGate.authority_state(gate)
            warmed = bool(
                embedding is not None
                and type(before_warm) is SpeakerGateAuthority
                and type(warm_authority) is SpeakerGateAuthority
                and before_warm.gate_token is warm_authority.gate_token
                and before_warm.model_generation == warm_authority.model_generation
            )
            published = self._publish_speaker_gate_warm(
                gate,
                incarnation,
                warmed,
                (
                    warm_authority.model_generation
                    if type(warm_authority) is SpeakerGateAuthority
                    else None
                ),
            )
            if published:
                log.info("speaker-ID warm-up complete")
            elif not warmed:
                log.warning("speaker-ID warm-up produced no embedding")
        except Exception:  # noqa: BLE001 - caller decides optional vs required
            published = self._publish_speaker_gate_warm(
                gate,
                incarnation,
                False,
                None,
            )
            log.warning("speaker-ID warm-up failed", exc_info=True)
        return published

    def _publish_verified_stop(self, vote) -> bool:
        """Recheck original source, NS-on floor and speaker proof before control.

        The worker has only veto authority. No selected dialogue text, repaired
        suffix, fresh tracker or loudness rescue can turn its proposal into STOP.
        """
        from always_on_agent.stop_admission import complete_stop_vote, stop_alias_ambiguity
        from ._verified_stop import VerifiedStopVote
        from ..engine import VerifiedStopResult

        source = getattr(self, "_verified_stop_source", None)
        if (not self._verified_stop_enabled() or type(vote) is not VerifiedStopVote
            or source is None or not source.is_current(vote.candidate)
            or not complete_stop_vote(vote.candidate.raw_text, vote.verifier_text)):
            return False
        candidate = vote.candidate
        origin = candidate.origin
        if not self._final_above_floor(candidate.gate_pcm):
            return False
        decision = self._speaker_decision_for_final(candidate.gate_pcm)
        if not decision.admitted or decision.verification is OwnerVerification.REJECTED:
            return False
        verification = decision.verification
        spoken = tuple(origin.played_texts) + (getattr(self, "_now_playing", ""),) + tuple(
            getattr(self, "_recent_spoken", ())
        )
        gate = self._speaker_gate
        configured_enrollment = bool(
            self.config.speaker_gate_input and gate is not None and gate.is_enrolled
        )
        ambiguous = (
            stop_alias_ambiguity(spoken)
            or configured_enrollment
            or bool(origin.context.speaker_authority_available)
            or bool(self.config.barge_word_cut_require_speaker and (
                origin.context.speaking or origin.context.barge_watch_active
            ))
            or any(self._reads_like_own_speech(text)
                   for text in (candidate.raw_text, vote.verifier_text))
        )
        # A compatible enrolled receipt is required whenever current/captured
        # TTS contains ANY STOP alias, including a different synonymous phrase.
        # No mandatory enrollment is added for novel unambiguous speech.
        authority = origin.context.speaker_authority
        identity_proven = False
        if ambiguous:
            if authority is None or not self._kws_speaker_authority_is_current(authority):
                return False
            prepared = self._prepare_explicit_speaker_pcm(
                candidate.gate_pcm,
                min_sec=max(float(self.config.barge_word_cut_stop_speaker_min_sec), authority.policy.min_sec),
                window_sec=authority.policy.window_sec,
                sample_rate=candidate.gate_sample_rate,
            )
            if prepared.status is not _SpeakerPcmStatus.DEFER:
                return False
            similarity = authority.gate.try_verification_similarity(
                prepared.identity_pcm, candidate.gate_sample_rate
            )
            if (similarity is None or not math.isfinite(float(similarity))
                or float(similarity) < authority.policy.accept_threshold
                or not self._kws_speaker_authority_is_current(authority)):
                return False
            verification = OwnerVerification.VERIFIED
            identity_proven = True
        callback = self._cb.on_verified_stop_result
        if not callable(callback) or not source.is_current(candidate):
            return False
        accepted = False

        def publish() -> None:
            nonlocal accepted
            if not source.is_current(candidate):
                return
            current_spoken = tuple(origin.played_texts) + (getattr(self, "_now_playing", ""),) + tuple(
                getattr(self, "_recent_spoken", ())
            )
            current_gate = self._speaker_gate
            now_ambiguous = (
                ambiguous or stop_alias_ambiguity(current_spoken)
                or bool(self.config.speaker_gate_input and current_gate is not None and current_gate.is_enrolled)
                or bool(self.config.barge_word_cut_require_speaker and (
                    origin.context.speaking or origin.context.barge_watch_active
                ))
                or any(self._reads_like_own_speech(text)
                       for text in (candidate.raw_text, vote.verifier_text))
            )
            if now_ambiguous and (
                not identity_proven or not self._kws_speaker_authority_is_current(authority)
            ):
                return
            accepted = callback(VerifiedStopResult(
                raw_text=candidate.raw_text,
                verifier_text=vote.verifier_text,
                acoustic=origin.acoustic,
                revision=origin.revision,
                input_cause=candidate.cause,
                boundary=candidate.boundary,
                owned_samples=int(candidate.asr_pcm.size),
                sample_rate=candidate.sample_rate,
                speaker_verification=verification,
            )) is True

        # This is the existing bounded capture-effect admission, not a model
        # queue. A source/stop fence that wins first prevents callback effects.
        self._emit_capture_callback(publish, capture_epoch=origin.capture_epoch)
        return accepted

    def _require_verified_stop_speaker_authority(self) -> None:
        """Pay configured enrolled-filter warm cost before capture readiness."""
        if not self._verified_stop_enabled():
            return
        gate = self._speaker_gate
        if gate is None or not gate.is_enrolled:
            return
        if not (self.config.speaker_gate_input or self.config.barge_word_cut_require_speaker):
            return
        if not self._warm_speaker_gate() or self._snapshot_kws_speaker_authority() is None:
            raise RuntimeError("verified STOP enrolled speaker authority is unavailable or incompatible")

    def _verified_stop_enabled(self) -> bool:
        return (
            getattr(getattr(self, "config", None), "asr_stop_confirmation", "") == "complete_source_v1"
            and getattr(self, "execution_purpose", SherpaExecutionPurpose.FULL_ASSISTANT)
            is SherpaExecutionPurpose.FULL_ASSISTANT
        )

    def _unconfirmed_stop_text(self, text: str) -> bool:
        # Semantic STOP-class phrases and legacy repaired/command aliases must
        # wait for independent complete-source proof. No prefix can cut here.
        return (
            exact_control_class(text) == ("stop", "") or is_stop_command(text)
            or tuple(normalize_command(text).split()) in _ATTESTED_WORD_CUT_STOP_REPAIRS
        )

    # --- ASR text helpers ---
    def _claim_streaming_decode_session(
        self,
    ) -> Optional[SherpaStreamingDecodeSession]:
        """Transfer the primary online recognizer into one run-scoped owner.

        Production calls this immediately before capture-thread launch. Direct
        finite-loop tests may call it from the capture thread itself. A closed
        prior-run session is metadata only and can be replaced; an unclosed one
        must never be silently aliased into a second run.
        """

        session = self._streaming_decode_session
        if session is not None and not session.closed:
            if self._recognizer is not None:
                raise RuntimeError(
                    "online recognizer and decode session cannot both be live"
                )
            return session
        recognizer = self._recognizer
        if recognizer is None:
            return None
        session = SherpaStreamingDecodeSession(recognizer)
        self._recognizer = None
        self._streaming_decode_session = session
        return session

    def _new_asr_stream(
        self,
        recognizer=None,
        *,
        role: DecodeStreamRole = DecodeStreamRole.PRIMARY,
    ):
        """Create a recognizer stream, with hotword biasing when available.

        Contextual biasing is per-stream in sherpa-onnx and only honored by
        ``modified_beam_search``. Active phrases fail closed if the runtime
        cannot create a biased stream; only an empty phrase list uses a plain
        stream.

        ``recognizer`` is the run-scoped decode session in production. The
        Direct narrow stream-factory tests may inject a fake recognizer without
        starting capture.
        """
        owner = recognizer
        if owner is None:
            owner = self._streaming_decode_session or self._recognizer
        if owner is None:
            raise RuntimeError("no online recognizer is available")
        return create_recognizer_stream(
            owner,
            self.config,
            hotwords=self._hotwords,
            stream_role=(
                role if isinstance(owner, SherpaStreamingDecodeOwner) else None
            ),
        )

    def _postprocess_final(self, text: str) -> str:
        """Turn raw recognizer text into a readable final.

        Punctuation model first (when configured) so it sees the model's own
        spacing, then casing restoration. Punctuation failure is non-fatal --
        we degrade to casing-only rather than drop the turn."""
        return _postprocess_final_text(
            self.config,
            self._punct,
            text,
            log_exceptions=self._recognized_text_logging_enabled(),
        )

    def _final_decision(
        self,
        seg,
        raw_final: str,
        *,
        speech_sec: Optional[float] = None,
        allow_empty_streaming: bool = False,
    ) -> FinalTranscriptDecision:
        """Resolve one endpoint while retaining private verifier provenance."""
        return _resolve_final_transcript(
            self.config,
            self._final_recognizer,
            self._punct,
            seg,
            raw_final,
            final_verifier=self._final_verifier,
            speech_sec=speech_sec,
            allow_empty_streaming=allow_empty_streaming,
            attested_repair=_attested_interrupt_repair,
            log_exceptions=self._recognized_text_logging_enabled(),
            is_current=self._capture_callback_is_current,
        )

    def _disable_final_verifier_after_error(
        self,
        metric: str,
        *,
        capture_epoch: Optional[int] = None,
        expected_verifier=None,
    ) -> None:
        """Circuit-break only the exact failed opt-in model incarnation."""
        with self._final_verifier_lock:
            if self._final_verifier is None or (
                expected_verifier is not None and self._final_verifier is not expected_verifier
            ):
                return
            retired_verifier = self._final_verifier
            self._final_verifier = None
        retire_endpoint_models(self, retired_verifier)
        log.warning(
            "final ASR verifier disabled after a local error; retaining the "
            "established ASR final"
        )
        try:
            self._emit_capture_callback(
                self._cb.on_metric,
                metric,
                capture_epoch=capture_epoch,
            )
        except Exception:  # noqa: BLE001 - metrics cannot break ASR fallback
            log.debug("final ASR verifier failure metric callback failed")

    def _final_transcribe(
        self,
        seg,
        raw_final: str,
        *,
        speech_sec: Optional[float] = None,
        allow_empty_streaming: bool = False,
    ) -> str:
        """Return the LLM-facing text from :meth:`_final_decision`."""
        return self._final_decision(
            seg,
            raw_final,
            speech_sec=speech_sec,
            allow_empty_streaming=allow_empty_streaming,
        ).selected

    def _finalize_and_dispatch(
        self,
        seg,
        raw_final: str,
        speech_end_ts,
        asr_seg=None,
        speech_sec: Optional[float] = None,
        offline_recovery_authorized: bool = False,
        owner_lineage_intact: bool = True,
        capture_epoch: Optional[int] = None,
        acoustic: Optional[AcousticLineage] = None,
        revision: int = 0,
        input_cause=None,
    ) -> None:
        """Produce the FINAL transcript and deliver it (or its drop metric).

        Pulled out of the capture loop so the SAME logic can run either inline
        (no endpoint model, or ``asr_final_async`` off) or on the dedicated
        endpoint-final worker (:meth:`_final_worker`). It does the heavy,
        capture-thread-hostile model decode (``_final_transcribe``), the L1
        echo-floor gate, and the speaker-ID gate
        (CAM++ embedding) -- then dispatches at most one final per utterance.
        Every input is owned by the work item (``seg`` is an already-concatenated
        copy; ``speech_end_ts`` a captured ``perf_counter`` so SPEECH_END stays
        correctly backdated however late this runs), so it is safe off-thread.

        ``asr_seg`` (fix 2): the NS-RELAXED copy of the utterance for endpoint
        model decode under ``_apm_owns_ns`` (so the LLM-facing final also keeps
        the near-end words NS erased). The L1 echo-floor gate + speaker-ID keep
        the NS-ON ``seg`` (their learned floor + enrolled embedding live in the
        NS-on domain; the louder NS-off signal would clear the floor too easily
        and re-open the echo-final cascade). ``None`` (every non-apm-owns-ns
        path) -> decode ``seg``, byte-identical."""
        if self._verified_stop_enabled() and self._unconfirmed_stop_text(raw_final):
            return
        if not self._capture_callback_is_current(capture_epoch):
            self._diagnostic_final_aborted(acoustic, revision, "stale_fenced")
            return
        if self._diagnostic_bundle is not None:
            from ..diagnostic_bundle import DiagnosticStage

            self._diagnostic_observe(
                DiagnosticStage.FINALIZER_STARTED,
                acoustic=acoustic,
                revision=revision,
            )
        decode_seg = asr_seg if asr_seg is not None else seg
        self._diagnostic_final_model_input(
            decode_seg,
            acoustic=acoustic,
            revision=revision,
            selected_asr_segment=asr_seg is not None,
        )
        final_decision = None

        def established_transcribe() -> str:
            kwargs = {}
            if speech_sec is not None:
                kwargs["speech_sec"] = speech_sec
            if offline_recovery_authorized:
                kwargs["allow_empty_streaming"] = True
            return self._final_transcribe(decode_seg, raw_final, **kwargs)

        try:
            if self._final_verifier is None:
                default_seam = (
                    getattr(self._final_transcribe, "__func__", None)
                    is SherpaOnnxEngine._final_transcribe
                )
                if self._diagnostic_bundle is not None and default_seam:
                    final_decision = self._final_decision(
                        decode_seg,
                        raw_final,
                        speech_sec=speech_sec,
                        allow_empty_streaming=offline_recovery_authorized,
                    )
                    final_text = final_decision.selected
                else:
                    # Recording must remain observational for embedders/tests that
                    # replace the established text-selection seam.
                    final_text = established_transcribe()
            else:
                final_decision = self._final_decision(
                    decode_seg,
                    raw_final,
                    speech_sec=speech_sec,
                    allow_empty_streaming=offline_recovery_authorized,
                )
                final_text = final_decision.selected
                if not self._capture_callback_is_current(capture_epoch):
                    raise _FinalAsrCancelled
                if final_decision.verifier_outcome == "error":
                    self._disable_final_verifier_after_error(
                        "asr_final_verifier_disabled_after_decode_error",
                        capture_epoch=capture_epoch,
                    )
        except _FinalAsrCancelled:
            self._diagnostic_final_aborted(acoustic, revision, "stale_fenced")
            return
        if final_decision is not None and self._diagnostic_bundle is not None:
            from ..diagnostic_bundle import DiagnosticStage

            selection_outcome = (
                final_decision.verifier_outcome
                if final_decision.verifier_outcome != "unavailable"
                else final_decision.offline_outcome
            )
            self._diagnostic_observe(
                DiagnosticStage.FINAL_SELECTION,
                acoustic=acoustic,
                revision=revision,
                selected_source=final_decision.selected_source.value,
                outcome=selection_outcome,
                support=final_decision.verifier_support,
                boolean_value=final_decision.verifier_changed,
            )
        elif self._diagnostic_bundle is not None:
            from ..diagnostic_bundle import DiagnosticStage

            self._diagnostic_observe(
                DiagnosticStage.FINAL_SELECTION,
                acoustic=acoustic,
                revision=revision,
                selected_source=FinalTranscriptSource.ESTABLISHED_OVERRIDE.value,
                outcome="unavailable",
                support=0,
                boolean_value=False,
            )
        if self._recognized_text_logging_enabled():
            log.info("asr final: %r (raw %r)", final_text, raw_final)
        if not self._capture_callback_is_current(capture_epoch):
            self._diagnostic_final_aborted(acoustic, revision, "stale_fenced")
            return
        if self._verified_stop_enabled() and self._unconfirmed_stop_text(final_text):
            return
        if not final_text.strip():
            log.info("dropping empty final after offline recovery")
            if not self._capture_callback_is_current(capture_epoch):
                self._diagnostic_final_aborted(acoustic, revision, "stale_fenced")
                return
            self._emit_capture_callback(
                self._cb.on_metric,
                "empty_final_after_second_pass",
                capture_epoch=capture_epoch,
            )
            self._emit_transcript_abort(
                acoustic,
                revision,
                TranscriptAbortReason.EMPTY_FINAL,
                capture_epoch=capture_epoch,
            )
        elif not self._final_above_floor(seg):
            # L1: at/near the device's learned echo/quiet floor -- the assistant's
            # own residual echo or ambient noise transcribed into words. Drop it
            # (this is what breaks the open-speaker echo-final self-interrupt
            # cascade).
            if self._recognized_text_logging_enabled():
                log.info(
                    "dropping final %r -- at/near the learned echo/quiet floor "
                    "(echo/ambient, not speech)",
                    final_text,
                )
            if not self._capture_callback_is_current(capture_epoch):
                self._diagnostic_final_aborted(acoustic, revision, "stale_fenced")
                return
            self._emit_capture_callback(
                self._cb.on_metric,
                "echo_floor_rejected_final",
                capture_epoch=capture_epoch,
            )
            self._emit_transcript_abort(
                acoustic,
                revision,
                TranscriptAbortReason.ECHO_REJECTED,
                capture_epoch=capture_epoch,
            )
        else:
            speaker_decision = self._speaker_decision_for_final(seg)
            if not self._capture_callback_is_current(capture_epoch):
                self._diagnostic_final_aborted(acoustic, revision, "stale_fenced")
                return
            verification = speaker_decision.verification
            if verification is OwnerVerification.VERIFIED and not owner_lineage_intact:
                verification = OwnerVerification.UNKNOWN
                if not self._capture_callback_is_current(capture_epoch):
                    self._diagnostic_final_aborted(
                        acoustic, revision, "stale_fenced"
                    )
                    return
                self._emit_capture_callback(
                    self._cb.on_metric,
                    "speaker_mixed_lineage_unverified",
                    capture_epoch=capture_epoch,
                )
            if not speaker_decision.admitted:
                if self._recognized_text_logging_enabled():
                    log.info(
                        "dropping final %r -- speaker is not the enrolled user",
                        final_text,
                    )
                if not self._capture_callback_is_current(capture_epoch):
                    self._diagnostic_final_aborted(
                        acoustic, revision, "stale_fenced"
                    )
                    return
                self._emit_capture_callback(
                    self._cb.on_metric,
                    "speaker_rejected_final",
                    capture_epoch=capture_epoch,
                )
                self._emit_transcript_abort(
                    acoustic,
                    revision,
                    TranscriptAbortReason.SPEAKER_REJECTED,
                    capture_epoch=capture_epoch,
                )
                return
            origin = "live_audio"
            verifier_changed = bool(
                final_decision is not None and final_decision.verifier_changed
            )
            selection_changed = _direct_live_rendering_key(
                final_text
            ) != _direct_live_rendering_key(raw_final)
            if verifier_changed or selection_changed:
                # A token-changing final selector (offline recognizer,
                # punctuation model, custom seam, or verifier) is useful for
                # dialogue but is no longer the owner's unchanged direct
                # live-audio instruction.  Keep the selected text while
                # structurally preventing it from gaining action authority.
                # Preserve the stricter historical verifier rule even when its
                # rendering happens to normalize equivalently.
                verification = OwnerVerification.UNKNOWN
                origin = "unknown"
                if not self._capture_callback_is_current(capture_epoch):
                    self._diagnostic_final_aborted(
                        acoustic, revision, "stale_fenced"
                    )
                    return
                self._emit_capture_callback(
                    self._cb.on_metric,
                    (
                        "asr_verifier_changed_final_untrusted"
                        if verifier_changed
                        else "asr_final_selection_untrusted"
                    ),
                    capture_epoch=capture_epoch,
                )
            if not self._capture_callback_is_current(capture_epoch):
                self._diagnostic_final_aborted(acoustic, revision, "stale_fenced")
                return
            if not self._emit_capture_callback(
                self._cb.on_metric,
                SPEECH_END,
                at=speech_end_ts,
                capture_epoch=capture_epoch,
            ):
                self._diagnostic_final_aborted(acoustic, revision, "stale_fenced")
                return
            emitted_acoustic = (
                AcousticTurnTracker.with_emitted_at(acoustic, time.perf_counter())
                if acoustic is not None
                else None
            )
            result = FinalTranscript(
                final_text,
                owner_verification=verification,
                origin=origin,
                acoustic=emitted_acoustic,
                revision=revision,
                input_cause=input_cause,
            )
            if not self._capture_callback_is_current(capture_epoch):
                self._diagnostic_final_aborted(acoustic, revision, "stale_fenced")
                return
            try:
                if self._cb.on_final_result is not None:
                    delivered = self._emit_capture_callback(
                        self._cb.on_final_result,
                        result,
                        capture_epoch=capture_epoch,
                    )
                else:
                    delivered = self._emit_capture_callback(
                        self._cb.on_final,
                        final_text,
                        capture_epoch=capture_epoch,
                    )
                if self._diagnostic_bundle is not None:
                    from ..diagnostic_bundle import DiagnosticStage

                    self._diagnostic_observe(
                        (
                            DiagnosticStage.FINAL_DISPATCHED
                            if delivered
                            else DiagnosticStage.FINAL_ABORTED
                        ),
                        acoustic=emitted_acoustic or acoustic,
                        revision=revision,
                        outcome=("callback_returned" if delivered else None),
                        reason=(None if delivered else "stale_fenced"),
                        terminal=True,
                    )
            except Exception:  # noqa: BLE001 - do not attempt a second terminal
                if self._diagnostic_bundle is not None:
                    from ..diagnostic_bundle import DiagnosticStage

                    self._diagnostic_observe(
                        DiagnosticStage.FINAL_ABORTED,
                        acoustic=emitted_acoustic or acoustic,
                        revision=revision,
                        reason="callback_error",
                        terminal=True,
                    )
                if self._recognized_text_logging_enabled():
                    log.exception(
                        "final transcript callback failed after terminal handoff"
                    )
                else:
                    log.error("final transcript callback failed after terminal handoff")

    def _maybe_setup_async_final(self) -> None:
        """Install one fresh final stage when endpoint finalization is async."""

        previous = self._final_stage
        self._final_stage = None
        if previous is not None:
            retired = previous.close()
            if retired.queued_released:
                # A normal stop already owns and terminalizes queued work. If a
                # prior capture failed before stop, never leak its acoustic
                # identities into the next run's freshly installed callbacks.
                log.warning(
                    "retired %d orphaned final(s) while rebuilding the stage",
                    retired.queued_released,
                )
        if (
            self._final_recognizer is not None or self._final_verifier is not None
        ) and self.config.asr_final_async:
            self._final_stage = RealtimeMediaStage(max_queued=8)
            log.info("final ASR models run ASYNC (off the capture thread)")

    def _enqueue_final(
        self,
        seg,
        raw_final: str,
        speech_end_ts,
        asr_seg=None,
        speech_sec: Optional[float] = None,
        offline_recovery_authorized: bool = False,
        owner_lineage_intact: bool = True,
        capture_epoch: Optional[int] = None,
        capture_generation: Optional[int] = None,
        acoustic: Optional[AcousticLineage] = None,
        revision: int = 0,
        input_cause=None,
    ) -> None:
        """Transfer an endpointed utterance without waiting for capacity."""

        if self._verified_stop_enabled() and self._unconfirmed_stop_text(raw_final):
            return  # Control verification never evicts an ordinary queued final.
        stage = self._final_stage
        if stage is None:
            raise RuntimeError("async final stage is not configured")
        if capture_epoch is None:
            capture_epoch = getattr(self._capture_callback_context, "epoch", None)
        if capture_epoch is None:
            with self._capture_effect_condition:
                capture_epoch = self._capture_epoch
        if capture_generation is None:
            capture_generation = getattr(
                self._capture_callback_context,
                "capture_generation",
                0,
            )
        scope = CaptureScope(
            capture_epoch=int(capture_epoch),
            capture_generation=int(capture_generation),
        )
        work = _FinalWorkItem(
            seg=_owned_final_pcm(seg),
            raw_final=str(raw_final),
            speech_end_ts=speech_end_ts,
            asr_seg=_owned_final_pcm(asr_seg),
            speech_sec=speech_sec,
            offline_recovery_authorized=bool(offline_recovery_authorized),
            owner_lineage_intact=bool(owner_lineage_intact),
            acoustic=acoustic,
            revision=max(0, int(revision)),
            input_cause=input_cause,
        )
        offered = stage.offer_nowait(scope, work)

        for dropped in offered.retired:
            log.warning("final ASR stage full; retiring oldest pending final")
            if self._capture_callback_is_current(scope.capture_epoch):
                self._emit_capture_callback(
                    self._cb.on_metric,
                    "second_pass_queue_overflow_dropped_final",
                    capture_epoch=scope.capture_epoch,
                )
            dropped_work = dropped.payload
            self._emit_transcript_abort(
                dropped_work.acoustic,
                dropped_work.revision,
                TranscriptAbortReason.BACKPRESSURE,
                capture_epoch=dropped.scope.capture_epoch,
            )

        if not offered.accepted:
            log.warning("final ASR stage is closed; rejecting late final")
            self._emit_transcript_abort(
                work.acoustic,
                work.revision,
                TranscriptAbortReason.SHUTDOWN,
                capture_epoch=scope.capture_epoch,
            )
            return

        if self._diagnostic_bundle is not None:
            from ..diagnostic_bundle import DiagnosticStage

            self._diagnostic_observe(
                DiagnosticStage.FINALIZER_QUEUED,
                acoustic=acoustic,
                revision=revision,
            )

    @staticmethod
    def _notify_final_delivery_observer(
        observer,
        method_name: str,
        *args,
    ) -> None:
        """Fail-contain one private async-final lifecycle observation."""

        if observer is None:
            return
        try:
            callback = getattr(observer, method_name)
            if not callable(callback):
                raise TypeError("final-delivery observer method is not callable")
            callback(*args)
        except Exception:  # noqa: BLE001 - evidence cannot alter final delivery
            log.warning("final-delivery observer %s failed", method_name)

    def _final_worker(
        self,
        stage: Optional[RealtimeMediaStage[_FinalWorkItem]] = None,
        *,
        final_delivery_observer=None,
    ) -> None:
        """Drain one exact single-run final stage in capture order."""

        if stage is None:
            stage = self._final_stage
        assert stage is not None
        while self._running.is_set():
            stage_item = stage.take(timeout=0.1)
            if stage_item is None:
                if stage.snapshot().closed:
                    break
                continue

            work = stage_item.payload
            scope = stage_item.scope
            self._notify_final_delivery_observer(
                final_delivery_observer,
                "begin_worker_item",
                stage_item.sequence,
                work.acoustic,
                work.revision,
            )
            previous_callback_epoch = getattr(
                self._capture_callback_context, "epoch", None
            )
            previous_capture_generation = getattr(
                self._capture_callback_context,
                "capture_generation",
                None,
            )
            previous_media_cancel_event = getattr(
                self._capture_callback_context,
                "media_cancel_event",
                None,
            )
            self._capture_callback_context.epoch = scope.capture_epoch
            self._capture_callback_context.capture_generation = scope.capture_generation
            self._capture_callback_context.media_cancel_event = stage_item.cancel_event
            try:
                if stage_item.cancelled:
                    self._emit_transcript_abort(
                        work.acoustic,
                        work.revision,
                        TranscriptAbortReason.SHUTDOWN,
                        capture_epoch=scope.capture_epoch,
                    )
                    continue
                self._finalize_and_dispatch(
                    work.seg,
                    work.raw_final,
                    work.speech_end_ts,
                    work.asr_seg,
                    work.speech_sec,
                    offline_recovery_authorized=(work.offline_recovery_authorized),
                    owner_lineage_intact=work.owner_lineage_intact,
                    capture_epoch=scope.capture_epoch,
                    acoustic=work.acoustic,
                    revision=work.revision,
                    **({"input_cause": work.input_cause} if self._verified_stop_enabled() else {}),
                )
            except Exception:  # noqa: BLE001 - one turn must not kill the worker
                if self._recognized_text_logging_enabled():
                    log.exception("final ASR processing failed; dropping this turn")
                else:
                    log.error("final ASR processing failed; dropping this turn")
                self._emit_transcript_abort(
                    work.acoustic,
                    work.revision,
                    (
                        TranscriptAbortReason.SHUTDOWN
                        if stage_item.cancelled
                        else TranscriptAbortReason.INTERNAL_ERROR
                    ),
                    capture_epoch=scope.capture_epoch,
                )
            finally:
                finish_succeeded = stage.finish(stage_item)
                self._notify_final_delivery_observer(
                    final_delivery_observer,
                    "finish_worker_item",
                    stage_item.sequence,
                    finish_succeeded,
                )
                if previous_callback_epoch is None:
                    try:
                        del self._capture_callback_context.epoch
                    except AttributeError:
                        pass
                else:
                    self._capture_callback_context.epoch = previous_callback_epoch
                if previous_capture_generation is None:
                    try:
                        del self._capture_callback_context.capture_generation
                    except AttributeError:
                        pass
                else:
                    self._capture_callback_context.capture_generation = (
                        previous_capture_generation
                    )
                if previous_media_cancel_event is None:
                    try:
                        del self._capture_callback_context.media_cancel_event
                    except AttributeError:
                        pass
                else:
                    self._capture_callback_context.media_cancel_event = (
                        previous_media_cancel_event
                    )
                if (
                    self._capture_stopping.is_set()
                    and self._capture_resource_hold.is_set()
                ):
                    self._release_retained_audio_resources_if_idle(close_recorders=True)

    @staticmethod
    def _build_turn_detector(config):
        """Build the configured turn-completion detector. ``prosody`` loads the
        Smart Turn ONNX (when the model path exists + onnxruntime imports);
        anything else, or any failure, falls back to the cheap lexical detector so
        a misconfiguration never breaks capture."""
        import os

        from ..endpointing import LexicalTurnCompletionDetector

        which = str(
            getattr(config, "endpoint_detector", "lexical") or "lexical"
        ).lower()
        if which == "prosody":
            configured_rate = getattr(config, "sample_rate", None)
            rate_is_16k = False
            if type(configured_rate) in (int, float):
                try:
                    numeric_rate = float(configured_rate)
                    rate_is_16k = (
                        math.isfinite(numeric_rate)
                        and numeric_rate.is_integer()
                        and numeric_rate == 16000.0
                    )
                except (OverflowError, TypeError, ValueError):
                    pass
            if not rate_is_16k:
                log.warning(
                    "endpoint_detector=prosody requires model sample_rate=16000 "
                    "as an ordinary int/float (got %r); using lexical",
                    configured_rate,
                )
                return LexicalTurnCompletionDetector()
            model = getattr(config, "endpoint_prosody_model", "") or ""
            if model and os.path.isfile(model):
                try:
                    from ..endpointing import ProsodyTurnCompletionDetector

                    detector = ProsodyTurnCompletionDetector(
                        model,
                        num_threads=int(
                            getattr(config, "endpoint_prosody_threads", 1) or 1
                        ),
                    )
                    # Validate the session, input name/shape, and singleton
                    # probability contract before capture starts. A corrupt or
                    # incompatible file therefore selects lexical once instead
                    # of throwing and retrying on every endpoint decision.
                    detector.load()
                    log.info("endpoint detector: prosody (Smart Turn) %s", model)
                    return detector
                except Exception:  # noqa: BLE001
                    log.warning(
                        "prosody turn-detector failed to load (%s); using lexical",
                        model,
                        exc_info=True,
                    )
            else:
                log.warning(
                    "endpoint_detector=prosody but endpoint_prosody_model missing/"
                    "not found (%r); using lexical",
                    model,
                )
        return LexicalTurnCompletionDetector()

    def _observe_turn(
        self,
        *,
        acoustic_endpoint: bool,
        partial: str,
        silence_sec: float,
        samples=None,
        allow_early: bool = True,
        vad_active: bool = False,
    ):
        """Capture the exact, PII-free facts used by endpoint policy.

        The branch order intentionally mirrors the former boolean-only
        :meth:`_decide_endpoint` implementation.  Transcript text and PCM are
        consumed locally by the detector but never enter the returned value.
        """
        from ..endpointing import observe_turn_completion

        return observe_turn_completion(
            detector=self._turn_detector,
            policy=self._endpoint_policy,
            acoustic_endpoint=acoustic_endpoint,
            partial=partial,
            silence_sec=silence_sec,
            samples=samples,
            sample_rate=self.config.sample_rate,
            allow_early=allow_early,
            vad_active=vad_active,
            audio_min_silence_sec=self._endpoint_prosody_min_silence,
            detector_needs_audio=self._endpoint_wants_audio,
            on_detector_error=_log_turn_detector_error,
        )

    def _turn_evaluation(
        self,
        *,
        acoustic_endpoint: bool,
        partial: str,
        silence_sec: float,
        samples=None,
        allow_early: bool = True,
        vad_active: bool = False,
    ):
        """Return the PII-free observation and its typed endpoint result.

        When semantic endpointing is disabled (the default) or there's no partial
        to judge, this is exactly ``acoustic_endpoint`` -- byte-identical to the
        pure acoustic path. Otherwise the policy may commit a final EARLY on a
        confident-complete partial, or HOLD (bounded) past the acoustic timer on a
        mid-phrase one. Pure + side-effect-free, so it is unit-testable without
        models or audio."""
        from ..endpointing import decide_turn

        observation = self._observe_turn(
            acoustic_endpoint=acoustic_endpoint,
            partial=partial,
            silence_sec=silence_sec,
            samples=samples,
            allow_early=allow_early,
            vad_active=vad_active,
        )
        return observation, decide_turn(observation, policy=self._endpoint_policy)

    def _turn_decision(
        self,
        *,
        acoustic_endpoint: bool,
        partial: str,
        silence_sec: float,
        samples=None,
        allow_early: bool = True,
        vad_active: bool = False,
    ):
        """Return the typed endpoint result without changing policy behavior."""
        return self._turn_evaluation(
            acoustic_endpoint=acoustic_endpoint,
            partial=partial,
            silence_sec=silence_sec,
            samples=samples,
            allow_early=allow_early,
            vad_active=vad_active,
        )[1]

    def _decide_endpoint(
        self,
        *,
        acoustic_endpoint: bool,
        partial: str,
        silence_sec: float,
        samples=None,
        allow_early: bool = True,
        vad_active: bool = False,
    ) -> bool:
        """Compatibility wrapper for existing callers of the boolean seam."""
        return self._turn_decision(
            acoustic_endpoint=acoustic_endpoint,
            partial=partial,
            silence_sec=silence_sec,
            samples=samples,
            allow_early=allow_early,
            vad_active=vad_active,
        ).commit

    def _endpoint_audio_needed(
        self,
        *,
        acoustic_endpoint: bool,
        partial: str,
        silence_sec: float,
        allow_early: bool,
    ) -> bool:
        """Whether this block can reach an audio-consuming endpoint decision.

        Keep this guard aligned with :meth:`_decide_endpoint` so the capture
        thread concatenates a growing utterance only inside the prosody decision
        window, never every 100 ms during active speech.
        """
        return bool(
            self._endpoint_wants_audio
            and self._endpoint_policy is not None
            and self._turn_detector is not None
            and (partial or "").strip()
            and (acoustic_endpoint or allow_early)
            and silence_sec >= self._endpoint_prosody_min_silence
        )

    # --- internals ---
    def _current_pre_gain_capture_domain(self) -> PreGainCaptureDomain:
        """Describe the exact model-band transform before application gain."""
        resolution = self._capture_resolution
        if resolution is not None:
            return PreGainCaptureDomain(
                route=str(resolution.route),
                capture_sample_rate=int(resolution.capture_sample_rate),
                model_sample_rate=int(resolution.model_sample_rate),
                resampler=str(resolution.resampler),
                voice_comm=str(resolution.voice_comm),
            )
        selector = getattr(self._stream_in, "actual_device", None)
        return PreGainCaptureDomain(
            route=f"unresolved:{selector!r}",
            capture_sample_rate=int(self._capture_sr),
            model_sample_rate=int(self.config.sample_rate),
            resampler=(
                str(getattr(self._pre_gain_resampler, "kind", "unresolved"))
                if self._pre_gain_resampler is not None
                else "identity"
            ),
            voice_comm=(
                # Label kept for fingerprint stability. Semantics note
                # (ADR-0082): "applied" now means the live comm stream carried
                # a VERIFIED OS-AEC effects snapshot at open -- a far stronger
                # claim than the pre-0082 construct-success this hedge-y label
                # was written for; only the full resolution is still pending.
                "applied-unresolved"
                if self._capture_voice_comm_applied
                else (
                    "requested-unverified" if self.config.capture_voice_comm else "none"
                )
            ),
        )

    def _build_speech_evidence_profile(
        self,
        calibration: dict,
        calibration_pcm,
    ) -> Optional[SpeechEvidenceProfile]:
        """Construct, but do not publish, a current-domain ambient profile."""
        if not self.config.final_speech_evidence_enabled:
            return None
        generation = self._speech_evidence_calibration_generation + 1
        return build_speech_evidence_profile(
            calibration,
            calibration_pcm,
            domain=self._current_pre_gain_capture_domain(),
            calibration_generation=generation,
            sample_rate=self.config.sample_rate,
            margin_db=self.config.final_speech_evidence_margin_db,
            min_qualified_sec=(self.config.final_speech_evidence_min_qualified_sec),
            min_contiguous_sec=(self.config.final_speech_evidence_min_contiguous_sec),
        )

    def _activate_speech_evidence_profile(
        self,
        profile: Optional[SpeechEvidenceProfile],
    ) -> None:
        """Publish one already-validated profile and its generation."""
        self._speech_evidence_profile = profile
        if profile is None:
            log.warning(
                "normal-final speech evidence unavailable: ambient calibration "
                "is short, degenerate, unstable, clipped, or otherwise invalid; "
                "admission fails open"
            )
            return
        self._speech_evidence_calibration_generation = profile.calibration_generation
        log.info(
            "normal-final speech evidence armed: ambient=%.4f threshold=%.4f "
            "margin=%.1fdB dynamic=%d/%d steady=%d spectral=%.3f domain=%s",
            profile.ambient_rms,
            profile.threshold_rms,
            profile.margin_db,
            profile.required_qualified_frames,
            profile.required_consecutive_frames,
            profile.steady_fallback_frames,
            profile.spectral_distance_threshold,
            profile.domain.route,
        )

    def _install_speech_evidence_profile(
        self,
        calibration: dict,
        calibration_pcm,
    ) -> None:
        """Build and bind a complete/stable ambient operating point."""
        if not self.config.final_speech_evidence_enabled:
            self._speech_evidence_profile = None
            return
        self._activate_speech_evidence_profile(
            self._build_speech_evidence_profile(calibration, calibration_pcm)
        )

    def _rebind_speech_evidence_domain(self) -> None:
        """Replace only the immutable domain after live route resolution."""
        profile = self._speech_evidence_profile
        if profile is not None:
            self._speech_evidence_profile = replace(
                profile,
                domain=self._current_pre_gain_capture_domain(),
            )

    def _speech_evidence_admits_final(
        self,
        evidence: SpeechEvidenceSnapshot,
        raw_final: str,
        *,
        capture_epoch: Optional[int],
    ) -> bool:
        """Apply one frozen ordinary-final decision before second-pass work."""
        log.info(
            "normal-final speech evidence: disposition=%s reason=%s "
            "qualified=%d/%d longest=%d/%d dynamic=%d periodic=%d steady=%d "
            "periodic_run=%d joint_run=%d "
            "threshold=%.5f peak=%.5f "
            "spectral_peak=%.3f spectral_threshold=%.3f periodicity=%.3f",
            evidence.disposition.value,
            evidence.reason,
            evidence.qualified_frames,
            evidence.required_qualified_frames,
            evidence.longest_qualified_run,
            evidence.required_consecutive_frames,
            evidence.dynamic_frames,
            evidence.periodic_frames,
            evidence.steady_fallback_frames,
            evidence.longest_periodic_run,
            evidence.longest_joint_run,
            evidence.threshold_rms,
            evidence.peak_rms,
            evidence.peak_spectral_distance,
            evidence.spectral_distance_threshold,
            evidence.peak_periodicity,
        )
        if evidence.disposition is SpeechEvidenceDisposition.INSUFFICIENT:
            if self._recognized_text_logging_enabled():
                log.info(
                    "dropping raw final %r -- no sustained calibrated pre-gain "
                    "speech evidence",
                    raw_final,
                )
            if self._capture_callback_is_current(capture_epoch):
                self._emit_capture_callback(
                    self._cb.on_metric,
                    "speech_evidence_rejected_final",
                    capture_epoch=capture_epoch,
                )
            return False
        if evidence.disposition is SpeechEvidenceDisposition.UNAVAILABLE:
            if self._capture_callback_is_current(capture_epoch):
                self._emit_capture_callback(
                    self._cb.on_metric,
                    "speech_evidence_unavailable_fail_open",
                    capture_epoch=capture_epoch,
                )
        return True

    def _calibration_contains_vad_speech(self, blocks) -> bool:
        """Detect speech/TV contamination without leaking VAD startup state."""
        vad = self._vad
        if vad is None:
            return False
        reset = getattr(vad, "reset", None)
        try:
            if callable(reset):
                reset()
            for block in blocks:
                vad.accept_waveform(block)
                if bool(vad.is_speech_detected()):
                    return True
            return False
        except Exception:  # noqa: BLE001 - uncertain calibration must abstain
            log.warning(
                "ambient speech-contamination check failed; treating window "
                "as unstable",
                exc_info=True,
            )
            return True
        finally:
            if callable(reset):
                try:
                    reset()
                except Exception:  # noqa: BLE001 - capture can reset again
                    pass

    def _note_silent_heartbeat(self, capture_epoch) -> None:
        """One ~silent 2s heartbeat: escalate to an ERROR + bundle metric after
        5 consecutive (~10s of dead input), once per silent EPISODE (the capture
        loop re-arms both counters when input recovers). Split from the capture
        loop so the escalation contract is unit-testable."""
        self._silent_beats += 1
        if self._silent_beats < 5 or self._silent_input_reported:
            return
        self._silent_input_reported = True
        log.error(
            "input has been ~silent for 10s+ -- dead, muted, or permission-blocked "
            "mic; STT CANNOT work like this. Fix the OS input device/level, then "
            "verify with `python tools/calibration_suite.py` (a merely-quiet mic "
            "garbles STT the same way; digital input_gain cannot add SNR).",
        )
        # Surface it into the run bundle (summary.json), not just the log --
        # mirrors the input_clipping metric below: a dead mic must be a named
        # first-class fault in the bundle, not a scrolled-past warning.
        try:
            if self._capture_callback_is_current(capture_epoch):
                self._emit_capture_callback(
                    self._cb.on_metric,
                    "capture_silent_input",
                    capture_epoch=capture_epoch,
                )
        except Exception:  # noqa: BLE001 - metric is best-effort
            pass

    def _report_input_clipping(self, fraction: float) -> None:
        """Emit the hot-ADC diagnostic once even when calibration abstains."""
        fraction = float(fraction)
        if self._clip_warned or not math.isfinite(fraction) or fraction <= 0.02:
            return
        self._clip_warned = True
        log.warning(
            "input is CLIPPING during calibration (%.1f%% railed) -- the "
            "boost-only AGC cannot fix a hot ADC; LOWER the OS mic level / "
            "disable 'mic boost'.",
            fraction * 100.0,
        )
        try:
            self._cb.on_metric("input_clipping")
        except Exception:  # noqa: BLE001 - metric is best-effort
            pass

    def _calibrate_input(self) -> None:
        """Startup ambient calibration: read ``input_calibrate_sec`` of room tone
        off the open stream (BEFORE the capture loop starts) and set the AGC's
        noise floor to this device's measured quiet level -- the device-generic
        operating point. Best-effort: a read error ends measurement; no blocks
        retain defaults, while a partial *initial* window may update InputAGC but
        cannot arm ordinary speech evidence. Also surfaces an ``input_clipping``
        metric into the run bundle if the ADC is already hot.

        A transient-like crest, clipping, or VAD-detected speech/TV activity in
        the first *complete* window triggers exactly one fresh full-window
        measurement. The first window is evidence that the stream may still be
        settling or contaminated, not a valid ambient profile; only the clean
        replacement is eligible to set the floor. The existing read cap bounds
        this retry. If a complete replacement cannot be accepted after suspicion,
        retain the configured floor rather than applying that replacement."""
        import numpy as np

        # A previous capture session or direct recalibration may never authorize
        # this session. Only a fresh complete/stable window below can re-arm it.
        self._last_calibration = None
        self._speech_evidence_profile = None
        if self._input_agc is not None:
            self._input_agc.noise_floor_rms = float(
                self.config.input_agc_noise_floor_rms
            )
        sec = float(self.config.input_calibrate_sec)
        if sec <= 0.0 or self._stream_in is None:
            return
        block_sec = self.config.block_sec
        n_blocks = max(1, int(round(sec / block_sec)))
        blocks = []
        # ``read`` may transparently reopen onto another fallback attempt.  That
        # can change both the device and its sample rate *inside* this call: the
        # recovering facade returns a correctly sized block from the new stream
        # and increments ``generation``.  Never mix the retired stream's room
        # tone into the new capture-domain fingerprint, and never run the
        # recovered block through the retired rate's resampler.
        generation = int(getattr(self._stream_in, "generation", 0) or 0)
        # A stable stream takes exactly ``n_blocks`` reads.  Bound repeated
        # startup recoveries so a flapping device cannot hold boot forever; a
        # partial final-generation calibration remains the same best-effort
        # behavior as a read error below.
        max_reads = n_blocks * 4
        reads = 0
        retried_unstable = False
        accepted_calibration = None
        stable_complete = False

        def _sync_recovered_domain() -> bool:
            nonlocal generation
            current_generation = int(
                getattr(self._stream_in, "generation", generation) or 0
            )
            if current_generation == generation:
                return False
            old_sr = self._capture_sr
            generation = current_generation
            self._capture_sr = int(self._stream_in.actual_samplerate)
            self._resampler = (
                AudioResampler(
                    self._capture_sr,
                    self.config.sample_rate,
                    quality=self.config.resampler_quality,
                )
                if self._capture_sr != self.config.sample_rate
                else None
            )
            self._pre_gain_resampler = (
                AudioResampler(
                    self._capture_sr,
                    self.config.sample_rate,
                    quality=self.config.resampler_quality,
                )
                if self._capture_sr != self.config.sample_rate
                else None
            )
            blocks.clear()
            log.warning(
                "input reopened during calibration: %d -> %d Hz; "
                "discarding retired-domain room tone and restarting",
                old_sr,
                self._capture_sr,
            )
            return True

        while len(blocks) < n_blocks and reads < max_reads:
            reads += 1
            try:
                audio, _ = self._stream_in.read(int(self._capture_sr * block_sec))
            except Exception:  # noqa: BLE001 - end calibration early, proceed
                # Recovery can succeed (and increment generation) before its
                # retried read raises. Rebind even though there is no valid block
                # to calibrate from, or the capture loop would start with stale
                # rate state and never observe that already-current generation.
                _sync_recovered_domain()
                break
            _sync_recovered_domain()
            s = np.asarray(audio, dtype="float32").reshape(-1)
            if self._pre_gain_resampler is not None:
                s = self._pre_gain_resampler.process(s)
            if s.size:
                blocks.append(s)
            if len(blocks) < n_blocks:
                continue

            candidate = compute_input_calibration(blocks)
            transient = _calibration_has_suspicious_transient(candidate)
            clipped = float(candidate.get("clipping_fraction", 0.0) or 0.0) > 0.02
            if clipped:
                self._report_input_clipping(candidate["clipping_fraction"])
            speech_contaminated = (
                False
                if transient or clipped
                else self._calibration_contains_vad_speech(blocks)
            )
            if not transient and not clipped and not speech_contaminated:
                accepted_calibration = candidate
                stable_complete = True
                break

            ambient = float(candidate.get("ambient_rms", 0.0) or 0.0)
            peak = float(candidate.get("peak", 0.0) or 0.0)
            crest = peak / ambient if ambient > 0.0 else float("inf")
            if not retried_unstable:
                retried_unstable = True
                if transient:
                    log.warning(
                        "input calibration window has a suspicious transient crest "
                        "(ambient_rms=%.4f peak=%.3f crest=%.1fx); discarding it "
                        "and measuring one fresh window",
                        ambient,
                        peak,
                        crest,
                    )
                    metric = "input_calibration_transient_retry"
                else:
                    reason = "clipping" if clipped else "speech/TV activity"
                    log.warning(
                        "input calibration window is contaminated by %s; "
                        "discarding it and measuring one fresh window",
                        reason,
                    )
                    metric = "input_calibration_contaminated_retry"
                try:
                    self._cb.on_metric(metric)
                except Exception:  # noqa: BLE001 - metric is best-effort
                    pass
                blocks.clear()
                continue

            # The sole replacement is suspicious too.  Do not let another
            # retry, a partial window, or a high fallback floor make startup
            # unbounded or leave a weak microphone deaf.
            blocks.clear()
            break

        if accepted_calibration is None:
            if retried_unstable:
                self._last_calibration = None
                if self._input_agc is not None:
                    self._input_agc.noise_floor_rms = float(
                        self.config.input_agc_noise_floor_rms
                    )
                log.warning(
                    "input calibration retry did not yield a stable complete "
                    "window; retaining configured noise_floor=%.4f",
                    float(self.config.input_agc_noise_floor_rms),
                )
                try:
                    self._cb.on_metric("input_calibration_unstable")
                except Exception:  # noqa: BLE001 - metric is best-effort
                    pass
                return
            if not blocks:
                return
            # Preserve the pre-existing best-effort behavior when a read error or
            # repeated capture reopen leaves a partial *initial* window.  Only a
            # partial replacement is ineligible after transient suspicion.
            accepted_calibration = compute_input_calibration(blocks)

        cal = accepted_calibration
        self._last_calibration = cal
        log.info(
            "input calibration: ambient_rms=%.4f -> noise_floor=%.4f peak=%.3f clip=%.1f%% (%d blocks)",
            cal["ambient_rms"],
            cal["noise_floor_rms"],
            cal["peak"],
            cal["clipping_fraction"] * 100.0,
            cal["n_blocks"],
        )
        if self._input_agc is not None:
            self._input_agc.noise_floor_rms = cal["noise_floor_rms"]
        if stable_complete:
            self._install_speech_evidence_profile(cal, blocks)
        else:
            log.warning(
                "normal-final speech evidence remains unavailable: startup "
                "ambient calibration was incomplete; admission fails open"
            )
        self._report_input_clipping(cal["clipping_fraction"])

    def _rebase_normal_asr_stream(self, recognizer, stream, segment: ASRSegment) -> int:
        """Reset normal ASR and replay only its bounded pre-VAD lookback.

        The relaxed/NS-off alternate is the streaming recognizer's domain when
        present; primary remains finalizer/floor/speaker authority. The current
        onset block is intentionally absent from ``segment`` at this call site
        and follows the ordinary append/feed path exactly once.
        """
        pre_primary, pre_alternate = segment.arrays()
        recognizer.reset(stream)
        replay = pre_alternate if pre_alternate is not None else pre_primary
        if replay.size:
            stream.accept_waveform(self.config.sample_rate, replay)
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
        return int(replay.size)

    @staticmethod
    def _readonly_capture_reference(samples) -> np.ndarray:
        reference = np.array(
            samples if samples is not None else (),
            dtype="float32",
            copy=True,
        ).reshape(-1)
        # A normal owning ndarray can make itself writable again with
        # ``setflags(write=True)``.  Bind the snapshot to immutable bytes so a
        # queued reader-time reference cannot be altered after publication.
        return np.frombuffer(reference.tobytes(order="C"), dtype="float32")

    def _snapshot_capture_context(self, stamp: CaptureStamp) -> CaptureBlockContext:
        """Bind one native block to reader-time playout and route facts."""

        with self._gen_lock:
            speak_generation = self._speak_gen
            playback_generation = self._playback_generation
            speaking = self._speaking.is_set()
        first_audio_pending = bool(self._first_audio_pending)
        playback_level = float(self._playback_level)
        playback_onset_at = self._playback_onset_for_generation(playback_generation)
        last_playback_at = float(self._last_playback_at)
        authority_matches = bool(
            stamp.source_generation == self._capture_authority_source_generation
            and stamp.source_device == self._capture_authority_source_device
        )
        if (
            not authority_matches
            and self._capture_authority_source_generation < 0
            and self._capture_media_session is None
        ):
            # Inline compatibility/test fixtures have no cross-thread backlog.
            # A production start binds authority before entering this path.
            authority_matches = True
        context_authority_generation = (
            stamp.source_generation
            if authority_matches
            else self._capture_authority_source_generation
        )
        context_authority_device = (
            stamp.source_device
            if authority_matches
            else self._capture_authority_source_device
        )
        model_samples = max(
            0,
            int(
                round(
                    stamp.sample_count
                    * float(self.config.sample_rate)
                    / float(stamp.sample_rate_hz)
                )
            ),
        )
        reference_ring = (
            self._far_ref if self._far_ref is not None else self._playback_ref
        )
        aec_delay = max(0, int(self._aec_ref_delay))
        if reference_ring is None:
            far0 = np.zeros(model_samples, dtype="float32")
            far_delayed = np.zeros(model_samples, dtype="float32")
        else:
            far0, far_delayed = reference_ring.read_windows(
                model_samples,
                (0, aec_delay),
            )
        gate = self._speaker_gate
        try:
            speaker_authority = bool(
                authority_matches
                and gate is not None
                and gate.is_enrolled
                and self._speaker_gate_warmed
            )
        except Exception:  # noqa: BLE001 - reader context must fail closed
            speaker_authority = False
        speaker_authority_scope = (
            self._snapshot_kws_speaker_authority()
            if authority_matches and speaker_authority
            else None
        )
        if isinstance(gate, SpeakerGate):
            speaker_authority = speaker_authority_scope is not None
        return CaptureBlockContext(
            input_observation=getattr(stamp, "input_observation", None),
            played_texts=(
                (getattr(self, "_now_playing", ""),) + tuple(getattr(self, "_recent_spoken", ()))
                if self._verified_stop_enabled() else ()
            ),
            source_domain=self._capture_resolution,
            authority_source_generation=context_authority_generation,
            authority_source_device=context_authority_device,
            os_echo_route_verified=bool(
                authority_matches and self._os_echo_route_verified
            ),
            word_cut_route_verified=bool(
                authority_matches and self._word_cut_route_verified
            ),
            speaker_authority_available=speaker_authority,
            speaker_authority=speaker_authority_scope,
            speaking=speaking,
            barge_watch_active=self._barge_watch_active_at(
                stamp.captured_at,
                speaking=speaking,
                first_audio_pending=first_audio_pending,
                playback_level=playback_level,
                last_playback_at=last_playback_at,
            ),
            speak_generation=speak_generation,
            playback_generation=playback_generation,
            playback_level=playback_level,
            playback_onset_at=playback_onset_at,
            last_playback_at=last_playback_at,
            aec_delay_samples=aec_delay,
            far_reference_zero=self._readonly_capture_reference(far0),
            far_reference_delayed=self._readonly_capture_reference(far_delayed),
            coherence_reference=self._readonly_capture_reference(far0),
        )

    @staticmethod
    def _kws_speaker_policy_is_valid(policy: object) -> bool:
        if type(policy) is not _KwsSpeakerPolicy:
            return False
        return bool(
            type(policy.sample_rate) is int
            and policy.sample_rate > 0
            and type(policy.min_sec) is float
            and math.isfinite(policy.min_sec)
            and policy.min_sec >= 0.10
            and type(policy.window_sec) is float
            and math.isfinite(policy.window_sec)
            and policy.window_sec > 0.0
            and type(policy.accept_threshold) is float
            and math.isfinite(policy.accept_threshold)
            and 0.0 <= policy.accept_threshold <= 1.0
            and type(policy.reject_threshold) is float
            and math.isfinite(policy.reject_threshold)
            and 0.0 <= policy.reject_threshold <= policy.accept_threshold
        )

    def _snapshot_kws_speaker_policy(
        self,
        gate_authority: SpeakerGateAuthority,
    ) -> Optional[_KwsSpeakerPolicy]:
        """Freeze the unchanged effective word-cut STOP speaker policy."""

        sample_rate = getattr(self.config, "sample_rate", None)
        gate_input = getattr(self.config, "speaker_gate_input", True)
        if (
            isinstance(sample_rate, bool)
            or not isinstance(sample_rate, int)
            or sample_rate <= 0
            or type(gate_input) is not bool
            or type(gate_authority) is not SpeakerGateAuthority
            or type(gate_authority.threshold) is not float
            or not math.isfinite(gate_authority.threshold)
            or not 0.0 <= gate_authority.threshold <= 1.0
        ):
            return None
        raw_min_sec = getattr(
            self.config,
            "barge_word_cut_stop_speaker_min_sec",
            0.10,
        )
        raw_block_sec = self.config.block_sec
        raw_window = getattr(
            self.config,
            "barge_word_cut_speaker_window_sec",
            2.0,
        )
        raw_threshold = getattr(
            self.config,
            "barge_word_cut_speaker_threshold",
            gate_authority.threshold,
        )
        raw_reject_threshold = getattr(
            self.config,
            "barge_word_cut_speaker_reject_threshold",
            0.22,
        )
        if any(
            isinstance(value, bool)
            for value in (
                raw_min_sec,
                raw_block_sec,
                raw_window,
                raw_threshold,
                raw_reject_threshold,
            )
        ):
            return None
        try:
            configured_min_sec = float(raw_min_sec)
            block_sec = float(raw_block_sec)
            configured_window = float(raw_window)
            raw_threshold_float = float(raw_threshold)
            raw_reject_threshold_float = float(raw_reject_threshold)
            raw_values = (
                configured_min_sec,
                block_sec,
                configured_window,
                raw_threshold_float,
                raw_reject_threshold_float,
            )
            if any(not math.isfinite(value) for value in raw_values):
                return None
            min_sec = max(0.10, configured_min_sec)
            configured_threshold = max(
                0.0,
                min(1.0, raw_threshold_float),
            )
            accept_threshold = (
                max(gate_authority.threshold, configured_threshold)
                if gate_input
                else configured_threshold
            )
            reject_threshold = max(
                0.0,
                min(
                    accept_threshold,
                    raw_reject_threshold_float,
                ),
            )
        except (TypeError, ValueError, OverflowError):
            return None
        if (
            min_sec < 0.0
            or block_sec <= 0.0
            or configured_window <= 0.0
            or not 0.0 <= accept_threshold <= 1.0
            or not 0.0 <= reject_threshold <= accept_threshold
        ):
            return None
        policy = _KwsSpeakerPolicy(
            sample_rate=sample_rate,
            min_sec=min_sec,
            window_sec=max(block_sec, configured_window),
            accept_threshold=accept_threshold,
            reject_threshold=reject_threshold,
        )
        return policy if self._kws_speaker_policy_is_valid(policy) else None

    def _snapshot_kws_speaker_authority(
        self,
    ) -> Optional[_KwsSpeakerAuthority]:
        """Capture one compatible, enrolled, warmed gate generation."""

        lock = getattr(self, "_speaker_gate_state_lock", None)
        if lock is None:
            return None
        with lock:
            gate = getattr(self, "_speaker_gate", None)
            gate_incarnation = getattr(self, "_speaker_gate_incarnation", None)
            warm_generation = getattr(
                self,
                "_speaker_gate_warm_generation",
                None,
            )
            warm_model_generation = getattr(
                self,
                "_speaker_gate_warm_model_generation",
                None,
            )
            warmed = getattr(self, "_speaker_gate_warmed", False)
        if not isinstance(gate, SpeakerGate):
            return None
        try:
            if (
                type(gate_incarnation) is not int
                or type(warm_generation) is not int
                or type(warm_model_generation) is not int
                or type(warmed) is not bool
                or not warmed
            ):
                return None
            gate_authority = SpeakerGate.authority_state(gate)
            if type(gate_authority) is not SpeakerGateAuthority:
                return None
            policy = self._snapshot_kws_speaker_policy(gate_authority)
            if policy is None:
                return None
            with lock:
                state_current = bool(
                    self._speaker_gate is gate
                    and self._speaker_gate_incarnation == gate_incarnation
                    and self._speaker_gate_warm_generation == warm_generation
                    and self._speaker_gate_warm_model_generation
                    == warm_model_generation
                    and self._speaker_gate_warmed
                )
            if (
                not state_current
                or not gate_authority.enrolled
                or gate_authority.model_generation != warm_model_generation
                or not SpeakerGate.authority_is_current(gate, gate_authority)
            ):
                return None
        except Exception:  # noqa: BLE001 - reader authority fails closed
            return None
        return _KwsSpeakerAuthority(
            gate=gate,
            gate_authority=gate_authority,
            policy=policy,
            gate_incarnation=gate_incarnation,
            warm_generation=warm_generation,
        )

    def _kws_speaker_authority_is_current(
        self,
        authority: Optional[_KwsSpeakerAuthority],
    ) -> bool:
        """Recheck the exact gate/model/enrollment/policy/warm generation."""

        if authority is None:
            return self._snapshot_kws_speaker_authority() is None
        if type(authority) is not _KwsSpeakerAuthority:
            return False
        lock = getattr(self, "_speaker_gate_state_lock", None)
        if lock is None:
            return False
        with lock:
            gate = getattr(self, "_speaker_gate", None)
            gate_incarnation = getattr(self, "_speaker_gate_incarnation", None)
            warm_generation = getattr(
                self,
                "_speaker_gate_warm_generation",
                None,
            )
            warm_model_generation = getattr(
                self,
                "_speaker_gate_warm_model_generation",
                None,
            )
            warmed = getattr(self, "_speaker_gate_warmed", False)
        if gate is not authority.gate or not isinstance(gate, SpeakerGate):
            return False
        if (
            type(authority.gate_incarnation) is not int
            or type(authority.warm_generation) is not int
            or type(authority.gate_authority) is not SpeakerGateAuthority
            or not self._kws_speaker_policy_is_valid(authority.policy)
            or type(gate_incarnation) is not int
            or type(warm_generation) is not int
            or type(warm_model_generation) is not int
            or type(warmed) is not bool
            or authority.gate_incarnation != gate_incarnation
            or authority.warm_generation != warm_generation
            or authority.gate_authority.model_generation != warm_model_generation
            or not warmed
        ):
            return False
        try:
            return bool(
                SpeakerGate.authority_is_current(
                    gate,
                    authority.gate_authority,
                )
                and self._snapshot_kws_speaker_policy(authority.gate_authority)
                == authority.policy
            )
        except Exception:  # noqa: BLE001 - authority recheck fails closed
            return False

    def _capture_source_identity(self) -> tuple[int, object]:
        source = self._stream_in
        try:
            generation = int(getattr(source, "generation", 0) or 0)
        except (TypeError, ValueError):
            generation = 0
        try:
            device = source.actual_device
        except (AttributeError, RuntimeError):
            device = None
        return generation, device

    def _captured_source_is_current(self, captured: CapturedBlock) -> bool:
        generation, device = self._capture_source_identity()
        return bool(
            captured.source_generation == generation
            and captured.source_device == device
        )

    def _captured_playback_is_current(self, context: CaptureBlockContext) -> bool:
        with self._gen_lock:
            current_speak_generation = self._speak_gen
            current_playback_generation = self._playback_generation
        return bool(
            context.speaking
            and self._speaking.is_set()
            and context.speak_generation == current_speak_generation
            and context.playback_generation == current_playback_generation
        )

    def _captured_control_effect_is_current(self, context: CaptureBlockContext) -> bool:
        """Fence a queued command/barge from a later playback run."""

        with self._gen_lock:
            current_speak_generation = self._speak_gen
            current_playback_generation = self._playback_generation
        if context.speak_generation != current_speak_generation:
            return False
        if not self._speaking.is_set():
            return not context.speaking
        return bool(
            context.speaking
            and context.playback_generation == current_playback_generation
        )

    def _kws_control_authority(
        self,
        captured: CapturedBlock,
        context: CaptureBlockContext,
        *,
        route: _KwsFeedRoute,
        route_owner=None,
    ) -> _KwsControlAuthority:
        """Freeze the exact block/playback scope a KWS result may consume."""

        return _KwsControlAuthority(
            capture_epoch=captured.capture_epoch,
            capture_generation=captured.capture_generation,
            capture_sequence=captured.sequence,
            source_generation=captured.source_generation,
            source_device=captured.source_device,
            source_sample_rate_hz=captured.sample_rate_hz,
            source_sample_count=int(captured.pcm.size),
            source_sample_start=captured.source_sample_start,
            source_sample_end=captured.source_sample_end,
            source_domain=context.source_domain,
            kws_sample_rate_hz=self.config.sample_rate,
            authority_source_generation=context.authority_source_generation,
            authority_source_device=context.authority_source_device,
            os_echo_route_verified=context.os_echo_route_verified,
            route=route,
            route_owner=route_owner,
            speaker_authority_available=context.speaker_authority_available,
            speaker_authority=context.speaker_authority,
            speaking=context.speaking,
            speak_generation=context.speak_generation,
            playback_generation=context.playback_generation,
        )

    def _kws_control_authority_is_current(
        self,
        authority: _KwsControlAuthority,
    ) -> bool:
        """Recheck capture/source freshness after native KWS decode.

        A media-session block already owns its exact in-flight effect lease. A
        recovery ordered before that lease makes admission fail; a later recovery
        is ordered after the claimed block. The live identity comparison below is
        an additional conservative freshness check, while inline capture cannot
        recover concurrently because read/decode share this owner thread.
        """

        if type(authority) is not _KwsControlAuthority:
            return False
        if (
            type(authority.capture_epoch) is not int
            or type(authority.capture_generation) is not int
            or type(authority.capture_sequence) is not int
            or type(authority.source_generation) is not int
            or type(authority.source_sample_rate_hz) is not int
            or type(authority.source_sample_count) is not int
            or type(authority.source_sample_start) is not int
            or type(authority.source_sample_end) is not int
            or type(authority.kws_sample_rate_hz) is not int
            or type(authority.authority_source_generation) is not int
            or type(authority.os_echo_route_verified) is not bool
            or type(authority.route) is not _KwsFeedRoute
            or type(authority.speaker_authority_available) is not bool
            or type(authority.speaking) is not bool
            or type(authority.speak_generation) is not int
            or type(authority.playback_generation) is not int
        ):
            return False
        if authority.speaker_authority_available is not (
            authority.speaker_authority is not None
        ):
            return False
        if (
            authority.capture_sequence <= 0
            or authority.source_sample_rate_hz <= 0
            or authority.source_sample_count <= 0
            or authority.kws_sample_rate_hz <= 0
            or authority.source_sample_start < 0
            or authority.source_sample_end <= authority.source_sample_start
            or authority.source_sample_end - authority.source_sample_start
            != authority.source_sample_count
        ):
            return False
        if type(self._capture_epoch) is not int:
            return False
        if (
            type(getattr(self.config, "sample_rate", None)) is not int
            or self.config.sample_rate != authority.kws_sample_rate_hz
        ):
            return False
        if not self._capture_callback_is_current(authority.capture_epoch):
            return False
        current_capture_generation = getattr(
            self._capture_callback_context,
            "capture_generation",
            authority.capture_generation,
        )
        if (
            type(current_capture_generation) is not int
            or current_capture_generation != authority.capture_generation
        ):
            return False
        media_session = getattr(self, "_capture_media_session", None)
        if media_session is not None:
            try:
                live_capture_generation = media_session.generation
            except Exception:  # noqa: BLE001 - freshness proof fails closed
                return False
            if (
                type(live_capture_generation) is not int
                or live_capture_generation != authority.capture_generation
            ):
                return False
        effect_lease = getattr(
            self._capture_callback_context,
            "capture_effect_lease",
            None,
        )
        if effect_lease is not None and not effect_lease.claimed_by_current_thread:
            return False
        source = self._stream_in
        try:
            source_generation = source.generation
            source_device = source.actual_device
        except (AttributeError, RuntimeError):
            return False
        if (
            type(source_generation) is not int
            or type(self._capture_authority_source_generation) is not int
        ):
            return False
        live_authority_generation = self._capture_authority_source_generation
        live_authority_device = self._capture_authority_source_device
        if live_authority_generation < 0 and media_session is None:
            # Inline capture has no queued reader/processor split. Preserve the
            # same compatibility rule used by _snapshot_capture_context while
            # still requiring the live source identity below.
            live_authority_generation = source_generation
            live_authority_device = source_device
        try:
            source_matches = bool(
                source_generation == authority.source_generation
                and source_device == authority.source_device
            )
            source_domain_matches = bool(
                getattr(self, "_capture_resolution", None) == authority.source_domain
            )
            captured_authority_matches = bool(
                authority.authority_source_generation == authority.source_generation
                and authority.authority_source_device == authority.source_device
            )
            live_authority_matches = bool(
                live_authority_generation == authority.authority_source_generation
                and live_authority_device == authority.authority_source_device
            )
        except Exception:  # noqa: BLE001 - identity proof fails closed
            return False
        if not (
            source_matches
            and source_domain_matches
            and captured_authority_matches
            and live_authority_matches
        ):
            return False
        if (
            type(self._os_echo_route_verified) is not bool
            or self._os_echo_route_verified is not authority.os_echo_route_verified
        ):
            return False
        if authority.route is _KwsFeedRoute.IDLE:
            if authority.speaking or authority.route_owner is not None:
                return False
        elif authority.route is _KwsFeedRoute.IN_APP_AEC:
            if (
                not authority.speaking
                or authority.route_owner is None
                or self._aec is not authority.route_owner
            ):
                return False
        elif authority.route is _KwsFeedRoute.VERIFIED_OS_ECHO:
            if (
                not authority.speaking
                or authority.route_owner is not None
                or self._aec is not None
                or not authority.os_echo_route_verified
            ):
                return False
        else:
            return False
        if not self._kws_speaker_authority_is_current(authority.speaker_authority):
            return False
        with self._gen_lock:
            if (
                type(self._speak_gen) is not int
                or type(self._playback_generation) is not int
            ):
                return False
            return bool(
                authority.speak_generation == self._speak_gen
                and authority.playback_generation == self._playback_generation
                and authority.speaking is self._speaking.is_set()
            )

    def _claim_playback_kws_if_current(
        self,
        authority: _KwsControlAuthority,
        *,
        stop_only: Optional[bool] = None,
    ) -> Optional[_PlaybackKwsClaim]:
        """Atomically claim one callback against every playback-run transition."""

        if not self._kws_control_authority_is_current(authority):
            return None
        if stop_only is None:
            stop_only = authority.speaking
        if type(stop_only) is not bool:
            return None
        with self._gen_condition:
            current_speaking = self._speaking.is_set()
            if (
                self._playback_kws_claim is not None
                or self._confirmed_barge_claim is not None
                or authority.speak_generation != self._speak_gen
                or authority.playback_generation != self._playback_generation
                or authority.speaking is not current_speaking
            ):
                return None
            claim = _PlaybackKwsClaim(authority=authority, stop_only=stop_only)
            self._playback_kws_claim = claim
        # Installing the claim first closes playback-start admission. Recheck
        # every source/route/speaker generation after that barrier before the
        # callback can consume it.
        if not self._kws_control_authority_is_current(authority):
            self._release_playback_kws_claim(claim)
            return None
        return claim

    def _release_playback_kws_claim(self, claim: _PlaybackKwsClaim) -> None:
        """Release only the exact callback-complete KWS barrier."""

        with self._gen_condition:
            if self._playback_kws_claim is claim:
                self._playback_kws_claim = None
                self._gen_condition.notify_all()

    @staticmethod
    def _kws_authority_has_same_scope(
        left: _KwsControlAuthority,
        right: _KwsControlAuthority,
    ) -> bool:
        """Compare every continuity field except per-block coordinates."""

        if (
            type(left) is not _KwsControlAuthority
            or type(right) is not _KwsControlAuthority
        ):
            return False
        try:
            devices_match = bool(
                left.source_device == right.source_device
                and left.authority_source_device == right.authority_source_device
            )
            domains_match = bool(left.source_domain == right.source_domain)
        except Exception:  # noqa: BLE001 - opaque identity fails closed
            return False
        left_speaker = left.speaker_authority
        right_speaker = right.speaker_authority
        if left_speaker is None or right_speaker is None:
            speakers_match = left_speaker is right_speaker
        else:
            speakers_match = bool(
                type(left_speaker) is _KwsSpeakerAuthority
                and type(right_speaker) is _KwsSpeakerAuthority
                and SherpaOnnxEngine._kws_speaker_policy_is_valid(left_speaker.policy)
                and SherpaOnnxEngine._kws_speaker_policy_is_valid(right_speaker.policy)
                and left_speaker.gate is right_speaker.gate
                and left_speaker.gate_authority == right_speaker.gate_authority
                and left_speaker.policy == right_speaker.policy
                and left_speaker.gate_incarnation == right_speaker.gate_incarnation
                and left_speaker.warm_generation == right_speaker.warm_generation
            )
        return bool(
            devices_match
            and domains_match
            and speakers_match
            and left.capture_epoch == right.capture_epoch
            and left.capture_generation == right.capture_generation
            and left.source_generation == right.source_generation
            and left.source_sample_rate_hz == right.source_sample_rate_hz
            and left.kws_sample_rate_hz == right.kws_sample_rate_hz
            and left.authority_source_generation == right.authority_source_generation
            and left.os_echo_route_verified is right.os_echo_route_verified
            and left.route is right.route
            and left.route_owner is right.route_owner
            and left.speaker_authority_available is right.speaker_authority_available
            and left.speaking is right.speaking
            and left.speak_generation == right.speak_generation
            and left.playback_generation == right.playback_generation
        )

    def _kws_pcm_window_sample_limit(
        self,
        authority: Optional[_KwsControlAuthority] = None,
    ) -> Optional[int]:
        """Return the unchanged word-cut speaker window in model samples."""

        speaker_authority = (
            authority.speaker_authority
            if type(authority) is _KwsControlAuthority
            else None
        )
        if type(
            speaker_authority
        ) is _KwsSpeakerAuthority and self._kws_speaker_policy_is_valid(
            speaker_authority.policy
        ):
            sample_rate = speaker_authority.policy.sample_rate
            block_sec = speaker_authority.policy.window_sec
            window_sec = speaker_authority.policy.window_sec
        else:
            sample_rate = getattr(self.config, "sample_rate", None)
            block_sec = getattr(self.config, "block_sec", None)
            window_sec = getattr(
                self.config,
                "barge_word_cut_speaker_window_sec",
                2.0,
            )
        if (
            isinstance(sample_rate, bool)
            or not isinstance(sample_rate, int)
            or sample_rate <= 0
            or isinstance(block_sec, bool)
            or isinstance(window_sec, bool)
        ):
            return None
        try:
            seconds = max(float(block_sec), float(window_sec))
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(seconds) or seconds <= 0.0:
            return None
        samples = _checked_ceil_size(float(sample_rate) * seconds)
        return samples if samples is not None and samples > 0 else None

    def _ensure_kws_pcm_ledger(self) -> _KwsPcmLedger:
        ledger = getattr(self, "_kws_pcm_ledger", None)
        if type(ledger) is not _KwsPcmLedger:
            ledger = _KwsPcmLedger()
            self._kws_pcm_ledger = ledger
        return ledger

    def _retire_keyword_stream(self) -> None:
        """Capture-owner terminal retirement for stop/finally/rebuild."""

        self._kws_pcm_ledger = _KwsPcmLedger()
        self._kws_continuity_dirty = False
        kws = getattr(self, "_kws", None)
        old_stream = getattr(self, "_kws_stream", None)
        self._kws_stream = None
        if kws is not None and old_stream is not None:
            try:
                kws.reset_stream(old_stream)
            except Exception:  # noqa: BLE001 - retirement remains authoritative
                pass

    def _reset_keyword_stream_after_discontinuity(self) -> None:
        self._kws_pcm_ledger = _KwsPcmLedger()
        self._kws_continuity_dirty = False
        kws = self._kws
        old_stream = self._kws_stream
        if kws is None:
            self._kws_stream = None
            return
        if old_stream is not None:
            try:
                kws.reset_stream(old_stream)
            except Exception:  # noqa: BLE001 - replacement is authoritative
                pass
        try:
            self._kws_stream = kws.create_stream()
        except Exception:  # noqa: BLE001 - fail closed until next restart
            self._kws_stream = None
            log.exception("could not recreate KWS stream after capture gap")

    def _mark_keyword_continuity_dirty(self) -> None:
        """Retire PCM now and defer native rotation until an eligible feed."""

        self._kws_pcm_ledger = _KwsPcmLedger()
        self._kws_continuity_dirty = True

    def _retire_keyword_continuity_if_active(self) -> None:
        """Rotate once when an ineligible block interrupts KWS continuity."""

        ledger = self._ensure_kws_pcm_ledger()
        if (
            ledger.scope is not None
            or ledger.submitted_end != 0
            or ledger.chunks
            or ledger.last_capture_sequence is not None
            or ledger.last_source_sample_end is not None
        ):
            self._mark_keyword_continuity_dirty()

    def _prepare_kws_submission(
        self,
        authority: _KwsControlAuthority,
    ) -> bool:
        """Bind one exact adjacent reader block to a fresh native stream."""

        if type(authority) is not _KwsControlAuthority:
            self._retire_keyword_continuity_if_active()
            return False
        if bool(getattr(self, "_kws_continuity_dirty", False)):
            self._reset_keyword_stream_after_discontinuity()
        ledger = self._ensure_kws_pcm_ledger()
        same_scope = bool(
            ledger.scope is not None
            and self._kws_authority_has_same_scope(ledger.scope, authority)
        )
        adjacent = bool(
            same_scope
            and ledger.last_capture_sequence is not None
            and ledger.last_source_sample_end is not None
            and authority.capture_sequence == ledger.last_capture_sequence + 1
            and authority.source_sample_start == ledger.last_source_sample_end
        )
        if ledger.scope is not None and not adjacent:
            self._reset_keyword_stream_after_discontinuity()
            ledger = self._ensure_kws_pcm_ledger()
        if self._kws_stream is None:
            return False
        if ledger.scope is None:
            ledger.scope = authority
            ledger.retained_start = 0
            ledger.submitted_end = 0
        return True

    def _append_kws_submitted_pcm(
        self,
        pcm: np.ndarray,
        authority: _KwsControlAuthority,
    ) -> None:
        """Record the exact owned buffer successfully submitted to native KWS."""

        ledger = self._ensure_kws_pcm_ledger()
        if ledger.scope is None or not self._kws_authority_has_same_scope(
            ledger.scope,
            authority,
        ):
            raise ValueError("KWS PCM scope changed during native submission")
        count = int(pcm.size)
        if count <= 0 or ledger.submitted_end > sys.maxsize - count:
            raise ValueError("KWS submitted-sample clock overflow")
        start = ledger.submitted_end
        end = start + count
        if len(ledger.chunks) > _MAX_KWS_PCM_LEDGER_CHUNKS:
            raise ValueError("KWS PCM ledger exceeded its bounded chunk count")
        if authority.speaker_authority is None:
            # Keep only the exact native clock/adjacency proof while speaker
            # authority is unavailable.  A transition to an available receipt
            # changes scope and starts a fresh stream, so unavailable PCM can
            # never become eligible later and need not occupy the capture ring.
            ledger.submitted_end = end
            ledger.last_capture_sequence = authority.capture_sequence
            ledger.last_source_sample_end = authority.source_sample_end
            ledger.chunks.clear()
            ledger.retained_start = end
            return
        limit = self._kws_pcm_window_sample_limit(authority)
        if limit is None:
            raise ValueError("KWS speaker PCM window is invalid")
        retain_from = max(0, end - limit)

        # Prepare the current retained edge before destructively advancing the
        # deque. The block can exceed the configured window only in direct
        # fixtures; production's independent feed cap is smaller.
        current_start = max(start, retain_from)
        if current_start > start:
            current_pcm = np.array(
                pcm[current_start - start :],
                dtype="float32",
                order="C",
                copy=True,
            ).reshape(-1)
        else:
            current_pcm = pcm
        current_pcm.setflags(write=False)
        current_chunk = _KwsPcmChunk(
            start=current_start,
            end=end,
            pcm=current_pcm,
        )

        while ledger.chunks and ledger.chunks[0].end <= retain_from:
            ledger.chunks.popleft()
        if (
            ledger.chunks
            and ledger.chunks[0].start < retain_from
            and len(ledger.chunks) < _MAX_KWS_PCM_LEDGER_CHUNKS
        ):
            first = ledger.chunks.popleft()
            offset = retain_from - first.start
            retained = np.array(
                first.pcm[offset:],
                dtype="float32",
                order="C",
                copy=True,
            ).reshape(-1)
            retained.setflags(write=False)
            ledger.chunks.appendleft(
                _KwsPcmChunk(start=retain_from, end=first.end, pcm=retained)
            )
        while len(ledger.chunks) >= _MAX_KWS_PCM_LEDGER_CHUNKS:
            ledger.chunks.popleft()
        ledger.chunks.append(current_chunk)
        ledger.submitted_end = end
        ledger.last_capture_sequence = authority.capture_sequence
        ledger.last_source_sample_end = authority.source_sample_end
        ledger.retained_start = (
            ledger.chunks[0].start if ledger.chunks else ledger.submitted_end
        )
        if len(ledger.chunks) > _MAX_KWS_PCM_LEDGER_CHUNKS:
            raise ValueError("KWS PCM ledger exceeded its bounded chunk count")

    def _copy_kws_pcm_interval(self, start: int, end: int) -> Optional[np.ndarray]:
        """Copy one exact hole-free interval from the submitted-sample ledger."""

        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            return None
        ledger = self._ensure_kws_pcm_ledger()
        if start < ledger.retained_start or end > ledger.submitted_end:
            return None
        limit = self._kws_pcm_window_sample_limit(ledger.scope)
        if limit is None or end - start > limit:
            return None
        pieces: list[np.ndarray] = []
        cursor = start
        expected_chunk_start = ledger.retained_start
        for chunk in ledger.chunks:
            if (
                type(chunk) is not _KwsPcmChunk
                or type(chunk.start) is not int
                or type(chunk.end) is not int
                or chunk.start != expected_chunk_start
                or not 0 <= chunk.start < chunk.end <= ledger.submitted_end
                or type(chunk.pcm) is not np.ndarray
                or chunk.pcm.ndim != 1
                or chunk.pcm.dtype != np.dtype("float32")
                or not chunk.pcm.flags.c_contiguous
                or chunk.pcm.flags.writeable
                or int(chunk.pcm.size) != chunk.end - chunk.start
            ):
                return None
            expected_chunk_start = chunk.end
            if chunk.end <= cursor:
                continue
            if chunk.start > cursor:
                return None
            take_end = min(end, chunk.end)
            pieces.append(chunk.pcm[cursor - chunk.start : take_end - chunk.start])
            cursor = take_end
            if cursor == end:
                break
        if cursor != end or sum(int(piece.size) for piece in pieces) != end - start:
            return None
        try:
            owned = np.empty(end - start, dtype="float32")
        except (MemoryError, OverflowError, ValueError):
            return None
        offset = 0
        for piece in pieces:
            piece_end = offset + int(piece.size)
            owned[offset:piece_end] = piece
            offset = piece_end
        if offset != owned.size:
            return None
        owned.setflags(write=False)
        return owned

    def _kws_word_pcm_regions(
        self,
        binding: KwsPhraseBinding,
        timestamps,
    ) -> Optional[tuple[np.ndarray, ...]]:
        """Resolve strict pinned decoder frames to one exact PCM region per word."""

        if (
            type(binding) is not KwsPhraseBinding
            or type(timestamps) is not list
            or len(timestamps) != len(binding.tokens)
            or not timestamps
        ):
            return None
        ledger = self._ensure_kws_pcm_ledger()
        sample_rate = (
            ledger.scope.kws_sample_rate_hz
            if type(ledger.scope) is _KwsControlAuthority
            else None
        )
        if (
            isinstance(sample_rate, bool)
            or not isinstance(sample_rate, int)
            or sample_rate <= 0
            or (sample_rate * _KWS_TOKEN_FRAME_MS) % 1000
        ):
            return None
        frame_samples = (sample_rate * _KWS_TOKEN_FRAME_MS) // 1000
        half_sample_sec = 0.5 / float(sample_rate)
        frame_sec = _KWS_TOKEN_FRAME_MS / 1000.0
        frames: list[int] = []
        previous = -1
        for timestamp in timestamps:
            if type(timestamp) is not float or not math.isfinite(timestamp):
                return None
            frame_float = timestamp / frame_sec
            if (
                not math.isfinite(frame_float)
                or frame_float < 0.0
                or frame_float > sys.maxsize // frame_samples
            ):
                return None
            frame = round(frame_float)
            if (
                frame < 0
                or frame <= previous
                # sherpa-onnx exposes a Python float but its timestamp may have
                # traversed float32 storage.  Accept only the pinned 40 ms grid,
                # with at most half one model sample of representation error.
                or abs(timestamp - frame * frame_sec) > half_sample_sec
                or frame > sys.maxsize // frame_samples
            ):
                return None
            frames.append(frame)
            previous = frame
        token_samples = [frame * frame_samples for frame in frames]
        if any(
            sample < ledger.retained_start or sample >= ledger.submitted_end
            for sample in token_samples
        ):
            return None
        counts = binding.word_token_counts
        if (
            type(counts) is not tuple
            or not 0 < len(counts) <= 2
            or any(type(count) is not int or count <= 0 for count in counts)
            or sum(counts) != len(token_samples)
        ):
            return None
        word_spans: list[tuple[int, int]] = []
        token_offset = 0
        for word_index, token_count in enumerate(counts):
            word_start = token_samples[token_offset]
            last_token = token_offset + token_count - 1
            if word_index + 1 < len(counts):
                word_end = token_samples[token_offset + token_count]
            else:
                last_frame = frames[last_token]
                if last_frame >= sys.maxsize // frame_samples:
                    return None
                word_end = (last_frame + 1) * frame_samples
            if (
                word_start < ledger.retained_start
                or word_end > ledger.submitted_end
                or word_start >= word_end
                or token_samples[last_token] >= word_end
            ):
                return None
            word_spans.append((word_start, word_end))
            token_offset += token_count
        if token_offset != len(token_samples) or any(
            left[1] != right[0] for left, right in zip(word_spans, word_spans[1:])
        ):
            return None
        phrase_start = word_spans[0][0]
        phrase_end = word_spans[-1][1]
        phrase_pcm = self._copy_kws_pcm_interval(phrase_start, phrase_end)
        if phrase_pcm is None:
            return None
        if len(word_spans) == 1:
            return (phrase_pcm,)
        regions = tuple(
            phrase_pcm[start - phrase_start : end - phrase_start]
            for start, end in word_spans
        )
        if any(region.flags.writeable for region in regions):
            return None
        return regions

    def _drain_capture_control_events(self, capture_epoch: int) -> None:
        lane = self._capture_control_lane
        if lane is None:
            return
        for event in lane.drain():
            if (
                event.capture_epoch != capture_epoch
                or not self._capture_callback_is_current(capture_epoch)
            ):
                continue
            try:
                self._emit_capture_callback(
                    self._cb.on_capture_state,
                    event.state,
                    event.message,
                    capture_epoch=capture_epoch,
                )
            except Exception:  # noqa: BLE001
                log.exception("on_capture_state callback raised")
            if event.state == "recovering":
                self._emit_capture_callback(
                    self._cb.on_metric,
                    "capture_recovery_start",
                    capture_epoch=capture_epoch,
                )
            elif event.state == "open":
                self._emit_capture_callback(
                    self._cb.on_metric,
                    "capture_recovery_end",
                    capture_epoch=capture_epoch,
                )

    def _capture_loop(
        self,
        decode_session: Optional[SherpaStreamingDecodeSession] = None,
        *,
        close_decode_session: bool = True,
        logical_turn_shadow: Optional["LogicalTurnCompositionShadow"] = None,
        close_logical_turn_shadow: bool = True,
    ) -> None:
        if type(close_logical_turn_shadow) is not bool:
            raise TypeError("close_logical_turn_shadow must be a boolean")
        if logical_turn_shadow is not None:
            from always_on_agent.logical_turn_shadow import (
                LogicalTurnCompositionShadow,
            )

            if not isinstance(logical_turn_shadow, LogicalTurnCompositionShadow):
                raise TypeError(
                    "logical-turn shadow must be a LogicalTurnCompositionShadow"
                )
        if (
            getattr(
                self._capture_callback_context,
                "logical_turn_shadow",
                None,
            )
            is not None
        ):
            raise RuntimeError("logical-turn shadow is already bound")
        if logical_turn_shadow is not None:
            self._capture_callback_context.logical_turn_shadow = logical_turn_shadow
        owns_decode_session = False
        try:
            if decode_session is None:
                decode_session = self._claim_streaming_decode_session()
            if decode_session is not None:
                decode_session.bind_current_thread()
                owns_decode_session = True
            self._capture_loop_body(
                decode_session,
                close_logical_turn_shadow=close_logical_turn_shadow,
            )
        except Exception:
            if self._running.is_set():
                log.exception(
                    "capture loop initialization crashed -- the assistant has "
                    "stopped listening"
                )
            self._running.clear()
        finally:
            if close_logical_turn_shadow:
                self._logical_turn_shadow_close()
            try:
                del self._capture_callback_context.logical_turn_shadow
            except AttributeError:
                pass
            if (
                owns_decode_session
                and close_decode_session
                and decode_session is not None
            ):
                try:
                    decode_session.close()
                except Exception:  # noqa: BLE001 - ownership failure is fatal
                    log.exception("streaming decode session did not close cleanly")
                    self._running.clear()
            media_session = self._capture_media_session
            if media_session is not None:
                media_session.request_stop()
                if not self._capture_stopping.is_set():
                    request_close = getattr(
                        self._stream_in,
                        "request_close",
                        None,
                    )
                    if callable(request_close):
                        request_close()
            self._fail_virtual_capture_if_unexpected(
                "virtual capture loop stopped unexpectedly"
            )

    def _streaming_decode_owner_loop(
        self,
        owner: SherpaStreamingDecodeOwner,
    ) -> None:
        """Run the complete capture state machine on its exact native owner."""

        try:
            self._capture_loop_body(owner)
        except BaseException:
            if self._running.is_set():
                log.exception(
                    "streaming decode owner initialization crashed -- the "
                    "assistant has stopped listening"
                )
            self._running.clear()
            raise
        finally:
            media_session = self._capture_media_session
            if media_session is not None:
                media_session.request_stop()
                if not self._capture_stopping.is_set():
                    request_close = getattr(
                        self._stream_in,
                        "request_close",
                        None,
                    )
                    if callable(request_close):
                        request_close()
            self._fail_virtual_capture_if_unexpected(
                "virtual streaming decode owner stopped unexpectedly"
            )
            # A capture callback may re-enter public stop() on this exact owner
            # thread. That stop cannot join itself, so it retains audio. Once the
            # complete loop has unwound every effect lease, collect those audio
            # resources here; native decode retirement still follows on this
            # same thread inside SherpaStreamingDecodeOwner._run().
            if self._capture_resource_hold.is_set():
                self._release_retained_audio_resources_if_idle(
                    close_recorders=True,
                    force=True,
                    allow_current_decode_owner=True,
                )

    def _capture_loop_body(
        self,
        decode_session: Optional[
            SherpaStreamingDecodeSession | SherpaStreamingDecodeOwner
        ],
        *,
        close_logical_turn_shadow: bool = True,
    ) -> None:
        import numpy as np

        if type(close_logical_turn_shadow) is not bool:
            raise TypeError("close_logical_turn_shadow must be a boolean")
        last_partial = ""
        last_published_partial = ""
        recognizer = decode_session
        if recognizer is None:
            log.error(
                "no recognizer built (ASR model paths missing in config?); "
                "capture loop idle -- the assistant will never hear you"
            )
            return
        stream = self._new_asr_stream(recognizer)
        verified_source = getattr(self, "_verified_stop_source", None)
        if verified_source is not None:
            verified_source.bind_decoder(recognizer)
        # ADR-0013 uses a dedicated playback-time stream. It may ingest residual
        # own echo freely; only candidate PCM is ever replayed into ``stream``.
        word_cut_stream = None
        # RC-5 observability: track voiced speech DURING playback that the barge
        # gate rejected, so a "user kept talking but nothing fired" failure is
        # visible in the run bundle instead of being silently dropped.
        rejected_run = 0.0
        rejected_flagged = False
        block_sec = self.config.block_sec
        # Temporal confirmation for barge-in: a windowed sustain over the per-frame
        # DTD/gate eligibility (replaces the old leaky `voiced_run` accumulator that
        # intermittent fires starved -- see core/engines/_dtd.BargeSustain).
        barge_sustain = BargeSustain(
            window_sec=self.config.barge_in_sustain_window_sec,
            block_sec=block_sec,
            min_voiced_sec=self.config.barge_in_min_speech_sec,
        )
        # The finalizer owns bounded model-lookback while idle, then the COMPLETE
        # utterance through rule3 + endpoint tail. The old unconditional 10 s
        # rolling buffer made a 0.4 s request after idle look 10 s long and cut
        # the head off valid 15–20 s turns. VAD is also the acoustic clock used by
        # semantic endpointing and final admission; without a model, admission
        # fails open but early semantic commits stay disabled.
        pre_roll_sec = max(0.0, float(self.config.asr_final_preroll_sec))
        owned_sec = max(
            pre_roll_sec + block_sec,
            float(self.config.asr_rule3_min_utterance_length)
            + float(self.config.endpoint_max_silence_sec)
            + pre_roll_sec,
        )
        segment = ASRSegment(
            sample_rate=self.config.sample_rate,
            pre_roll_sec=pre_roll_sec,
            max_utterance_sec=owned_sec,
            vad_available=self._vad is not None,
            block_sec=block_sec,
            speech_evidence_required=(self.config.final_speech_evidence_enabled),
            semantic_hold_reset_enabled=(
                self.config.endpoint_reset_on_semantic_hold
            ),
        )
        media_session = self._capture_media_session
        media_finish = (
            getattr(media_session, "finish", None)
            if media_session is not None
            else None
        )
        source_generation = int(getattr(self._stream_in, "generation", 0) or 0)
        capture_generation = (
            media_session.generation if media_session is not None else source_generation
        )
        inline_sequence = 0
        inline_source_sample_cursor = 0
        post_gap_guard_blocks = 0
        # Diagnostics: cumulative + per-interval counters for the 2 s heartbeat.
        total_blocks = partials = finals = 0
        beat_blocks = 0
        beat_level = 0.0
        beat_clip = 0.0
        asr_errors = 0
        last_beat = time.monotonic()
        with self._capture_effect_condition:
            capture_epoch = self._capture_epoch
        acoustic_turn = self._acoustic_turn_tracker
        if acoustic_turn is None:
            acoustic_turn = AcousticTurnTracker(
                f"sherpa-{uuid.uuid4().hex}",
                source=AcousticSource.LIVE_CAPTURE,
            )
            self._acoustic_turn_tracker = acoustic_turn
        acoustic_turn.rotate_capture(
            capture_epoch=capture_epoch,
            capture_generation=capture_generation,
        )
        segment.bind_capture_scope(
            capture_epoch=capture_epoch,
            capture_generation=capture_generation,
        )
        self._capture_callback_context.epoch = capture_epoch
        self._capture_callback_context.capture_generation = capture_generation
        if isinstance(recognizer, SherpaStreamingDecodeOwner):
            self._capture_callback_context.decode_identity = recognizer.identity
            # Thread binding alone is not startup readiness. Publish only after
            # the primary stream and the complete DSP/VAD/segment state machine
            # exist and immediately before this owner begins waiting for PCM.
            if not self._capture_epoch_is_current(capture_epoch):
                raise RuntimeError(
                    "capture run stopped before decode-owner readiness"
                )
            recognizer.publish_processor_ready()
        effects_admitted = False
        captured_in_flight: Optional[CapturedBlock] = None

        def recover_playback_native_error(
            exc: BaseException,
            *,
            phase: str,
        ) -> bool:
            """Retire every role after a native failure outside normal ASR."""

            nonlocal asr_errors
            nonlocal last_partial
            nonlocal last_published_partial
            nonlocal stream
            nonlocal word_cut_stream
            if verified_source is not None:
                verified_source.reset_on_owner()
            asr_errors += 1
            log.warning(
                "ASR decode error #%d during %s (rotating continuity)",
                asr_errors,
                phase,
                exc_info=(asr_errors == 1),
            )
            self._confirm_handoff_stream_live = False
            self._confirm_handoff_pending = None
            last_partial = ""
            last_published_partial = ""
            segment.reset()
            self._abort_active_acoustic_turn(
                acoustic_turn,
                TranscriptAbortReason.DECODE_ERROR,
                capture_epoch=capture_epoch,
            )
            if not isinstance(recognizer, SherpaStreamingDecodeOwner):
                raise RuntimeError(
                    "playback native recovery requires the decode owner"
                ) from exc
            recognizer.rotate_decode_continuity(DecodeLossReason.NATIVE_ERROR)
            stream = self._new_asr_stream(recognizer)
            if verified_source is not None:
                verified_source.bind_decoder(recognizer)
            word_cut_stream = None
            self._capture_callback_context.decode_identity = recognizer.identity
            self._reset_decode_frontends_after_native_error()
            if asr_errors >= 10:
                log.error(
                    "ASR failed %d times in a row -- likely an ASR model/tokens "
                    "mismatch. Re-run `python -m tools.setup_models` to refetch.",
                    asr_errors,
                )
                self._running.clear()
                return False
            return True

        def reject_capture_block(
            exc: _CaptureBlockRejected,
            captured: CapturedBlock,
        ) -> None:
            """Retire decoder state so rejected PCM cannot be silently spliced."""

            nonlocal last_partial
            nonlocal last_published_partial
            nonlocal post_gap_guard_blocks
            nonlocal rejected_run
            nonlocal rejected_flagged
            nonlocal stream
            nonlocal word_cut_stream
            if verified_source is not None:
                verified_source.reset_on_owner()
            log.warning("rejecting invalid KWS capture feed: %s", exc)
            self._abort_active_acoustic_turn(
                acoustic_turn,
                TranscriptAbortReason.BACKPRESSURE,
                capture_epoch=capture_epoch,
            )
            self._reset_capture_frontends_after_gap(
                capture_sample_rate=captured.sample_rate_hz
            )
            self._reset_keyword_stream_after_discontinuity()
            last_partial = ""
            last_published_partial = ""
            segment.reset()
            barge_sustain.reset()
            post_gap_guard_blocks = 1
            rejected_run = 0.0
            rejected_flagged = False
            if isinstance(recognizer, SherpaStreamingDecodeOwner):
                recognizer.rotate_decode_continuity(
                    DecodeLossReason.EXPLICIT_DISCONTINUITY
                )
                stream = self._new_asr_stream(recognizer)
                if verified_source is not None:
                    verified_source.bind_decoder(recognizer)
                word_cut_stream = None
                self._capture_callback_context.decode_identity = recognizer.identity
            else:
                word_cut_stream = None
                try:
                    recognizer.reset(stream)
                except Exception:  # noqa: BLE001 - replacement is authoritative
                    stream = self._new_asr_stream(recognizer)

        log.info(
            "capture loop started (capture_sr=%d -> asr_sr=%d)",
            self._capture_sr,
            self.config.sample_rate,
        )
        try:
            while self._running.is_set():
                self._capture_callback_context.input_capture_reference=None
                if effects_admitted:
                    self._leave_capture_effects()
                    effects_admitted = False
                if captured_in_flight is not None and callable(media_finish):
                    media_finish(captured_in_flight)
                    captured_in_flight = None
                    try:
                        del self._capture_callback_context.capture_effect_lease
                    except AttributeError:
                        pass
                    try:
                        del self._capture_callback_context.media_cancel_event
                    except AttributeError:
                        pass
                self._consume_output_reset()
                self._drain_capture_control_events(capture_epoch)
                if not self._running.is_set():
                    break
                if media_session is not None:
                    captured = media_session.take(
                        timeout=min(0.05, max(0.01, block_sec))
                    )
                    if captured is None:
                        self._drain_capture_control_events(capture_epoch)
                        if (
                            self._capture_stopping.is_set()
                            or not self._running.is_set()
                        ):
                            break
                        if not media_session.mailbox.closed:
                            continue
                        if media_session.error is not None:
                            raise RuntimeError(
                                "native capture reader failed"
                            ) from media_session.error
                        raise RuntimeError("capture media session closed unexpectedly")
                else:
                    input_observation = (
                        self._cb.input_observer.context_cell.value
                        if self._verified_stop_enabled() else None
                    )
                    audio, overflowed = self._stream_in.read(
                        int(self._capture_sr * block_sec)
                    )
                    inline_sequence += 1
                    current_source_generation = int(
                        getattr(
                            self._stream_in,
                            "generation",
                            source_generation,
                        )
                        or 0
                    )
                    current_capture_rate = int(
                        getattr(
                            self._stream_in,
                            "actual_samplerate",
                            self._capture_sr,
                        )
                        or self._capture_sr
                    )
                    try:
                        current_source_device = self._stream_in.actual_device
                    except (AttributeError, RuntimeError):
                        current_source_device = None
                    gap_reason = None
                    if (
                        current_source_generation != source_generation
                        or current_capture_rate != self._capture_sr
                    ):
                        gap_reason = CaptureGapReason.CAPTURE_RECOVERY
                    elif overflowed:
                        gap_reason = CaptureGapReason.DEVICE_OVERFLOW
                    gap = None
                    if gap_reason is not None:
                        gap = CaptureGap(
                            reason=gap_reason,
                            prior_generation=capture_generation,
                            generation=capture_generation + 1,
                            first_dropped_sequence=None,
                            last_dropped_sequence=None,
                            dropped_frames=0,
                            dropped_samples=0,
                        )
                    if gap_reason is CaptureGapReason.CAPTURE_RECOVERY:
                        inline_source_sample_cursor = 0
                    capture_end_at = time.perf_counter()
                    inline_samples = np.asarray(audio, dtype="float32").reshape(-1)
                    source_sample_start = inline_source_sample_cursor
                    source_sample_end = source_sample_start + int(inline_samples.size)
                    inline_source_sample_cursor = source_sample_end
                    capture_started_at = max(
                        0.0,
                        capture_end_at
                        - float(inline_samples.size) / float(current_capture_rate),
                    )
                    stamp = CaptureStamp(
                        sample_rate_hz=current_capture_rate,
                        sample_count=int(inline_samples.size),
                        captured_started_at=capture_started_at,
                        captured_at=capture_end_at,
                        capture_epoch=capture_epoch,
                        source_generation=current_source_generation,
                        source_device=current_source_device,
                        source_sample_start=source_sample_start,
                        source_sample_end=source_sample_end,
                        input_observation=input_observation,
                    )
                    captured = CapturedBlock(
                        pcm=inline_samples,
                        sample_rate_hz=current_capture_rate,
                        sequence=inline_sequence,
                        captured_at=capture_end_at,
                        capture_epoch=capture_epoch,
                        source_generation=current_source_generation,
                        capture_generation=(
                            gap.generation if gap is not None else capture_generation
                        ),
                        captured_started_at=capture_started_at,
                        source_device=current_source_device,
                        source_sample_start=source_sample_start,
                        source_sample_end=source_sample_end,
                        context=self._snapshot_capture_context(stamp),
                        gap_before=gap,
                    )
                if media_session is not None:
                    effect_lease = captured.effect_lease
                    if effect_lease is None and callable(media_finish):
                        raise RuntimeError(
                            "captured mailbox block is missing its effect lease"
                        )
                    if effect_lease is not None:
                        captured_in_flight = captured
                        self._capture_callback_context.capture_effect_lease = (
                            effect_lease
                        )
                        self._capture_callback_context.media_cancel_event = (
                            effect_lease.cancel_event
                        )
                # stop() deliberately leaves the native input open for one block
                # so read() can return without a concurrent PortAudio close.  Do
                # not process that final block; quiesce immediately for the join.
                if self._capture_stopping.is_set():
                    break
                if captured.capture_epoch != capture_epoch:
                    log.warning(
                        "discarding captured block from stale epoch %d (current %d)",
                        captured.capture_epoch,
                        capture_epoch,
                    )
                    continue
                if not self._captured_source_is_current(captured):
                    log.warning(
                        "discarding stale captured block: block source=%d/%r "
                        "current source=%d/%r",
                        captured.source_generation,
                        captured.source_device,
                        *self._capture_source_identity(),
                    )
                    continue
                block_context = captured.context
                if block_context is None:
                    block_context = self._snapshot_capture_context(
                        CaptureStamp(
                            sample_rate_hz=captured.sample_rate_hz,
                            sample_count=int(captured.pcm.size),
                            captured_started_at=captured.captured_started_at,
                            captured_at=captured.captured_at,
                            capture_epoch=captured.capture_epoch,
                            source_generation=captured.source_generation,
                            source_device=captured.source_device,
                            source_sample_start=captured.source_sample_start,
                            source_sample_end=captured.source_sample_end,
                        )
                    )
                gap = captured.gap_before
                if gap is None and captured.capture_generation != capture_generation:
                    # Fail safe if a future producer violates the mailbox
                    # contract: a lineage change may never be silently spliced.
                    gap = CaptureGap(
                        reason=CaptureGapReason.CAPTURE_RECOVERY,
                        prior_generation=capture_generation,
                        generation=captured.capture_generation,
                        first_dropped_sequence=None,
                        last_dropped_sequence=None,
                        dropped_frames=0,
                        dropped_samples=0,
                    )
                if gap is not None:
                    # Gap terminalization/rotation is stateful, but DSP alone is
                    # not externally visible. Claim only around this lineage
                    # transaction, then release before DSP so a concurrent stop
                    # can still fence recorder/KWS/ASR effects later below. If
                    # mailbox cancellation wins first, leave the active tracker
                    # untouched for the next gap carrier to abort exactly once.
                    if not self._enter_capture_effects(capture_epoch):
                        effect_lease = getattr(
                            self._capture_callback_context,
                            "capture_effect_lease",
                            None,
                        )
                        if (
                            effect_lease is not None
                            and effect_lease.cancelled
                            and self._capture_epoch_is_current(capture_epoch)
                        ):
                            continue
                        break
                    effects_admitted = True
                    if verified_source is not None:
                        verified_source.reset_on_owner()
                    self._abort_active_acoustic_turn(
                        acoustic_turn,
                        (
                            TranscriptAbortReason.CAPTURE_RECOVERY
                            if gap.reason is CaptureGapReason.CAPTURE_RECOVERY
                            else TranscriptAbortReason.BACKPRESSURE
                        ),
                        capture_epoch=capture_epoch,
                    )
                    if (
                        gap.reason is CaptureGapReason.CAPTURE_RECOVERY
                        or captured.sample_rate_hz != self._capture_sr
                    ):
                        self._reset_capture_frontends_after_reopen(
                            capture_sample_rate=captured.sample_rate_hz
                        )
                    else:
                        self._reset_capture_frontends_after_gap(
                            capture_sample_rate=captured.sample_rate_hz
                        )
                    last_partial = ""
                    last_published_partial = ""
                    segment.reset()
                    capture_generation = captured.capture_generation
                    source_generation = captured.source_generation
                    segment.bind_capture_scope(
                        capture_epoch=capture_epoch,
                        capture_generation=capture_generation,
                    )
                    acoustic_turn.rotate_capture(
                        capture_epoch=capture_epoch,
                        capture_generation=capture_generation,
                    )
                    self._capture_callback_context.capture_generation = (
                        capture_generation
                    )
                    barge_sustain.reset()
                    self._reset_keyword_stream_after_discontinuity()
                    post_gap_guard_blocks = 1
                    rejected_run = 0.0
                    rejected_flagged = False
                    if isinstance(recognizer, SherpaStreamingDecodeOwner):
                        recognizer.rotate_capture_scope(
                            CaptureScope(
                                capture_epoch=capture_epoch,
                                capture_generation=capture_generation,
                            )
                        )
                        stream = self._new_asr_stream(recognizer)
                        if verified_source is not None:
                            verified_source.bind_decoder(recognizer)
                        word_cut_stream = None
                        self._capture_callback_context.decode_identity = (
                            recognizer.identity
                        )
                    else:
                        word_cut_stream = None
                        try:
                            recognizer.reset(stream)
                        except Exception:  # noqa: BLE001 - next block can recover
                            stream = self._new_asr_stream(recognizer)
                    log.warning(
                        "capture discontinuity: reason=%s generation=%d "
                        "dropped_frames=%d dropped_samples=%d",
                        gap.reason.value,
                        gap.generation,
                        gap.dropped_frames,
                        gap.dropped_samples,
                    )
                    # Preserve the newest block: recovery already retried it in
                    # the new domain, while mailbox overflow retired every
                    # queued pre-gap block before this handoff.
                    self._leave_capture_effects()
                    effects_admitted = False
                else:
                    source_generation = captured.source_generation
                samples = captured.pcm
                # Parallel PRE-GAIN model-band tap. Its independent FIR state
                # makes this exact calibration/evidence PCM without advancing
                # the post-gain recognizer resampler twice.
                pre_gain_samples = (
                    self._pre_gain_resampler.process(samples)
                    if self._pre_gain_resampler is not None
                    else samples
                )
                recovery_calibration_block = (
                    pre_gain_samples if self._recovery_calibration_target > 0 else None
                )
                # Gain BEFORE resample (soft-knee limiter, not a hard clip) so the
                # anti-alias FIR filters any saturation harmonics above 8 kHz out
                # before the recognizer sees them. AGC (when on) normalizes the
                # level dynamically and takes precedence over the static gain.
                if self._input_agc is not None:
                    samples = self._input_agc.process(samples)
                elif self.config.input_gain != 1.0:
                    samples = apply_gain_soft_limit(samples, self.config.input_gain)
                if self._resampler is not None:
                    samples = self._resampler.process(samples)
                # AEC on the 16 kHz block, AFTER resampling and BEFORE the denoiser
                # and every consumer: subtract the assistant's own played TTS (the
                # far-end, read from the ring at the speaker->mic delay) so the loop
                # doesn't self-interrupt. No-op when AEC is off; passthrough-on-error
                # inside, so it can never crash this daemon thread. Output length may
                # differ (the adaptive filter frames internally) -- consumers accept
                # any length, like the resampler/denoiser.
                # Tee the RAW pre-AEC mic block for the coherence barge detector.
                # Coherence measures correlation between the mic and the played
                # reference; AEC REMOVES that correlation, so the detector must see
                # the echo-bearing raw mic, not the suppressed residual (feeding it
                # the residual made cancelled echo read as "user" and self-interrupt).
                # ASR/VAD/the level-floor fallback keep using the post-AEC samples.
                # No copy needed: AEC.process_16k / denoiser.process_16k RETURN new
                # arrays (never mutate the input), and ``samples`` below is reassigned
                # to those new arrays -- so this reference keeps pointing at the
                # untouched pre-AEC block for the rest of the iteration.
                mic_raw = samples
                # fix 2: NS-off recognizer tap. Stays None (the recognizer then
                # reads the NS-on ``samples``, byte-identical) unless the relaxed
                # APM tap is built (only under _apm_owns_ns).
                asr_samples = None
                if self._aec is not None:
                    # Auto-calibrate the far->near delay from the true-playback-
                    # aligned far (read at delay 0) vs the raw mic: the calibrator
                    # self-gates on far energy + correlation, so idle/uncorrelated
                    # blocks leave the operating delay unchanged. The accepted
                    # value drives the NEXT reader snapshot, so a mis-set seed
                    # self-corrects without changing this block's captured context.
                    far0 = self._align_recording_frame(
                        (
                            block_context.far_reference_zero
                            if block_context.far_reference_zero is not None
                            else np.zeros(0, dtype="float32")
                        ),
                        samples.shape[0],
                    )
                    if self._aec_delay_cal is not None:
                        if far0 is not None and far0.size:
                            self._aec_delay_cal.observe(mic_raw, far0)
                            self._aec_ref_delay = (
                                self._aec_delay_cal.current_delay_samples()
                            )
                    # This block must retain the delay/reference that existed at
                    # native read return. A newly measured delay applies to the
                    # next reader snapshot, never to a later shared-ring head.
                    far = self._align_recording_frame(
                        (
                            block_context.far_reference_delayed
                            if block_context.far_reference_delayed is not None
                            else np.zeros(0, dtype="float32")
                        ),
                        samples.shape[0],
                    )
                    # ONLY cancel when the assistant is actually playing (the
                    # far-end reference has energy). With no recent playback the
                    # far ring is ~zeros and the deep DTLN canceller would just
                    # process CLEAN near-end speech -- a neural net can distort it,
                    # which garbles ASR on the user's own (echo-free) voice. So
                    # skip it then: nothing to cancel, and the input reaches ASR
                    # untouched. (Also saves the DTLN cost on every idle block.)
                    far_energetic = (
                        far is not None
                        and far.size > 0
                        and float(
                            np.sqrt(np.mean(np.asarray(far, dtype="float64") ** 2))
                        )
                        > 1e-4
                    )
                    if self._apm_always_on:
                        # WebRTC APM runs on EVERY block so its NS/AGC/HPF also
                        # clean the user's own (echo-free) idle utterance -- the
                        # desktop analog of the OS voice-comm path. When nothing is
                        # playing the far ref is ~zeros, so the echo canceller
                        # self-cancels to a no-op (measured idle passthrough ~93%).
                        if far is None:
                            far = np.zeros(samples.shape[0], dtype="float32")
                        samples = self._aec.process_16k(samples, far)
                        if self._aec_asr is not None:
                            # Same near (pre-AEC mic_raw) + far + delay as the
                            # primary APM, but ML NS OFF -> the user's near-end words
                            # survive for the recognizer. process_16k returns a new
                            # array and never mutates mic_raw. The GTCRN denoiser is
                            # skipped under _apm_owns_ns, so this stays parallel to
                            # ``samples`` down to the recognizer feed.
                            asr_samples = self._aec_asr.process_16k(mic_raw, far)
                    elif far_energetic:
                        samples = self._aec.process_16k(samples, far)
                # Speech denoise on the 16 kHz block, AFTER resampling and BEFORE
                # every consumer (recorder, accept_waveform, the speaker embedder,
                # the VAD). When no denoiser is built this is a zero-cost identity,
                # so the path stays byte-identical to no-denoise. Passthrough-on-
                # error inside, so it can never crash this daemon thread.
                # Skip the GTCRN denoiser when the always-on APM already owns noise
                # suppression (it cleaned every block above) -- double-NS over-
                # suppresses. A playback-gated APM does NOT clean idle blocks, so
                # the denoiser still runs then.
                if self._denoiser is not None and not self._apm_owns_ns:
                    samples = self._denoiser.process_16k(samples)
                asr_input_samples = (
                    asr_samples if asr_samples is not None else samples
                )

                # A second recovery may complete while a popped block is inside
                # resampling/AEC. Retire it before KWS, VAD, ASR, recordings, or
                # callbacks can evaluate it under the newer source authority.
                if not self._captured_source_is_current(captured):
                    log.warning(
                        "discarding captured block superseded during processing "
                        "(source generation %d)",
                        captured.source_generation,
                    )
                    continue

                # Linearize externally visible processed-block effects against
                # stop independently of the short gap transaction above. The
                # lease spans the remainder of the iteration and is released at
                # the next loop head/finally. Stop or mailbox cancellation that
                # wins during DSP rejects recorder/KWS/ASR publication.
                if not self._enter_capture_effects(capture_epoch):
                    effect_lease = getattr(
                        self._capture_callback_context,
                        "capture_effect_lease",
                        None,
                    )
                    if (
                        effect_lease is not None
                        and effect_lease.cancelled
                        and self._capture_epoch_is_current(capture_epoch)
                    ):
                        continue
                    break
                effects_admitted = True
                if verified_source is not None:
                    verified_source.observe(captured, block_context, asr_input_samples, samples)
                    if getattr(self.config,"asr_stop_observer","")=="silero_raw_v4":
                        self._capture_callback_context.input_capture_reference=verified_source.last_capture_reference

                diagnostic_frame_span = None
                if self._recorder is not None or self._diagnostic_bundle is not None:
                    # The full diagnostic path admits all four tracks as one
                    # queue item and retains the CapturedBlock source mapping.
                    # Legacy partial recording modes retain their old behavior.
                    diagnostic_frame_span = self._write_recording_frame(
                        pre_gain_samples,
                        samples,
                        asr_input_samples=asr_input_samples,
                        captured_reference=block_context.far_reference_zero,
                        captured=captured,
                    )

                total_blocks += 1
                beat_blocks += 1
                if samples.size:
                    beat_level += float(np.sqrt(np.mean(samples * samples)))
                    # Clipped-sample fraction this block (rail-pinned input).
                    beat_clip += float(np.mean(np.abs(samples) >= 0.98))
                processing_now = time.monotonic()
                if processing_now - last_beat >= 2.0:
                    avg = beat_level / max(beat_blocks, 1)
                    avg_clip = beat_clip / max(beat_blocks, 1)
                    log.debug(
                        "capture heartbeat: blocks=%d avg_rms=%.4f clip=%.1f%% underruns=%d "
                        "partials=%d finals=%d speaking=%s",
                        total_blocks,
                        avg,
                        avg_clip * 100.0,
                        self._underrun_blocks,
                        partials,
                        finals,
                        self._speaking.is_set(),
                    )
                    if avg < 1e-4:
                        log.warning(
                            "input is ~silent (avg_rms=%.6f) -- wrong mic, muted, or no "
                            "permission? run `python -m sounddevice` to list devices",
                            avg,
                        )
                        self._note_silent_heartbeat(capture_epoch)
                    else:
                        # Input recovered: close the episode. Re-arming the
                        # one-shot means a LATER genuine mic death in the same
                        # long always-on session still escalates (one ERROR per
                        # silent episode, never a per-beat spam).
                        self._silent_beats = 0
                        self._silent_input_reported = False
                    # Input-clipping diagnostic: sustained rail-pinning (>2% of
                    # samples on average) shreds the waveform -> garbled STT. Warn
                    # once so a hot OS mic gain is diagnosed up front, not silently
                    # transcribed as nonsense.
                    if avg_clip > 0.02 and not self._clip_warned:
                        self._clip_warned = True
                        log.warning(
                            "input is CLIPPING (%.1f%% of samples railed, avg_rms=%.3f) -- mic "
                            "gain too HOT; the recognizer is fed a shredded waveform. Lower the "
                            "OS mic input level / disable 'mic boost' (target rms ~0.1-0.2).",
                            avg_clip * 100.0,
                            avg,
                        )
                        # Surface it into the run bundle (summary.json), not just the
                        # log -- a hot ADC is the #1 silent STT-garbler.
                        try:
                            if self._capture_callback_is_current(capture_epoch):
                                self._emit_capture_callback(
                                    self._cb.on_metric,
                                    "input_clipping",
                                    capture_epoch=capture_epoch,
                                )
                        except Exception:  # noqa: BLE001 - metric is best-effort
                            pass
                    if not self._capture_callback_is_current(capture_epoch):
                        continue
                    self._emit_capture_callback(
                        self._cb.on_heartbeat,
                        capture_epoch=capture_epoch,
                    )
                    last_beat, beat_blocks, beat_level, beat_clip = (
                        processing_now,
                        0,
                        0.0,
                        0.0,
                    )

                now = captured.captured_at
                if block_context.speaking and not self._captured_playback_is_current(
                    block_context
                ):
                    # This PCM was captured from an older playback run. It is
                    # neither normal user input nor authority to cut a newer run.
                    self._retire_keyword_continuity_if_active()
                    continue
                if not self._captured_source_is_current(captured):
                    self._retire_keyword_continuity_if_active()
                    continue

                # Command fast-path: normal listening is always eligible. During
                # playback, raw mic echo must not become command authority: KWS
                # is enabled only behind a live in-app AEC or a verified OS echo
                # route. A failed AEC build/recovery therefore fails closed.
                if not self._capture_epoch_is_current(capture_epoch):
                    self._retire_keyword_continuity_if_active()
                    continue
                # Consume the one-shot discontinuity guard only after this block
                # has survived every source/playback/epoch fence. A queued block
                # discarded as stale must not disarm the first eligible block
                # from the current context.
                block_after_gap = post_gap_guard_blocks > 0
                if block_after_gap and samples.size:
                    post_gap_guard_blocks -= 1
                speaking_for_kws = block_context.speaking
                context_authority_current = bool(
                    block_context.authority_source_generation
                    == captured.source_generation
                    and block_context.authority_source_device == captured.source_device
                )
                kws_route = None
                kws_route_owner = None
                if not speaking_for_kws:
                    kws_route = _KwsFeedRoute.IDLE
                elif self._aec is not None:
                    kws_route = _KwsFeedRoute.IN_APP_AEC
                    kws_route_owner = self._aec
                elif context_authority_current and block_context.os_echo_route_verified:
                    kws_route = _KwsFeedRoute.VERIFIED_OS_ECHO
                kws_authority = (
                    self._kws_control_authority(
                        captured,
                        block_context,
                        route=kws_route,
                        route_owner=kws_route_owner,
                    )
                    if kws_route is not None
                    else None
                )
                kws_authority_was_current = bool(
                    kws_authority is not None
                    and self._kws_control_authority_is_current(kws_authority)
                )
                command_consumed = False
                kws_participated = False
                if kws_authority is not None:
                    kws_participated = bool(
                        self._kws is not None and self._kws_stream is not None
                    )
                    try:
                        command_consumed = self._poll_keywords(
                            samples,
                            guard_private_route=bool(
                                self._virtual_audio_binder is not None
                            ),
                            require_os_echo_route=bool(
                                speaking_for_kws and self._aec is None
                            ),
                            speaking=speaking_for_kws,
                            allow_publish=bool(
                                not block_after_gap
                                and self._captured_control_effect_is_current(
                                    block_context
                                )
                            ),
                            detected_at=now,
                            os_echo_route_verified=bool(
                                context_authority_current
                                and block_context.os_echo_route_verified
                            ),
                            control_authority=kws_authority,
                        )
                    except _CaptureBlockRejected as exc:
                        reject_capture_block(exc, captured)
                        continue
                else:
                    self._retire_keyword_continuity_if_active()
                if command_consumed:
                    # KWS publication is a terminal for this exact acoustic
                    # turn. Retire every normal-ASR owner in the same capture
                    # iteration so the recognizer cannot later publish a second
                    # final for the consumed PCM under a new lineage key.
                    # It also wins over an already-open duck-confirm window.
                    # The shipped stop labels synchronously re-enter
                    # stop_speaking(), which closes that window, but custom or
                    # unmapped labels need not stop playback. Once the callback
                    # returns consumed, close it here so this terminal cannot
                    # carry duck gain, PCM, or old playback generations into
                    # the next capture block.
                    self._end_barge_confirm()
                    try:
                        recognizer.reset(stream)
                    except Exception as exc:  # noqa: BLE001 - rotate exact owner
                        if isinstance(recognizer, SherpaStreamingDecodeOwner):
                            recover_playback_native_error(
                                exc,
                                phase="command terminal reset",
                            )
                            continue
                        stream = self._new_asr_stream(recognizer)
                    self._confirm_handoff_stream_live = False
                    self._confirm_handoff_pending = None
                    last_partial = ""
                    last_published_partial = ""
                    segment.reset()
                    vad_reset = getattr(self._vad, "reset", None)
                    if callable(vad_reset):
                        try:
                            vad_reset()
                        except Exception:  # noqa: BLE001 - command already won
                            pass
                    if (
                        word_cut_stream is not None
                        and isinstance(recognizer, SherpaStreamingDecodeOwner)
                    ):
                        recognizer.retire_stream(word_cut_stream)
                    word_cut_stream = None
                    barge_sustain.reset()
                    rejected_run = 0.0
                    rejected_flagged = False
                    continue

                if (
                    kws_participated
                    and kws_authority_was_current
                    and not self._kws_control_authority_is_current(kws_authority)
                ):
                    # A transition that defeated the result-stage claim also
                    # makes this queued PCM stale for word-cut/normal ASR.  It
                    # was already submitted to KWS, so retire that prefix too:
                    # an ABA back to the same visible scope must not let the
                    # stale block bridge into a later keyword.
                    self._mark_keyword_continuity_dirty()
                    continue

                # Track the ambient noise floor for the optional loudness gate
                # (asymmetric EWMA: fall fast to the floor, rise slowly so speech
                # barely lifts it). Cheap; only when the loudness gate is enabled.
                if self._input_loudness_margin_db > 0.0 and not block_after_gap:
                    _r = rms(samples)
                    _a = self._ambient_rms
                    if _a <= 0.0:
                        self._ambient_rms = _r
                    elif _r < _a:
                        self._ambient_rms = (
                            0.9 * _a + 0.1 * _r
                        )  # fall fast to a new floor
                    elif _r < _a * 2.0:
                        self._ambient_rms = (
                            0.995 * _a + 0.005 * _r
                        )  # genuine drift (<+6 dB): track slowly
                    # else: _r >> floor -- a barge / echo burst, NOT the ambient
                    # floor. FREEZE the rise (don't update) so a SUSTAINED talk-over
                    # can't drag the floor up to itself and thereby raise the barge
                    # bar above the user -- the observed missed-barge during a long
                    # answer. Mirrors the coherence chart's "ignore upward excursions"
                    # rule, so the floor self-calibrates to the true quiet level on
                    # any device/room with no manual tuning.

                # Barge-in watch while the assistant is speaking.
                # While the assistant is speaking we NEVER feed ASR (so it can't
                # transcribe its own TTS). Barge-in watch is gated by
                # ``barge_in_enabled`` -- off until AEC, so the loud TTS leaking
                # into an open-speaker mic can't self-interrupt.
                if not self._capture_epoch_is_current(capture_epoch):
                    continue
                if block_context.speaking:
                    # Reader-time reference: a processing backlog must never
                    # drain whatever happens to be at the live playback head.
                    if self._echo_coherence is not None:
                        reference = block_context.coherence_reference
                        if reference is not None and reference.size:
                            self._echo_coherence.note_playback(
                                reference,
                                self.config.sample_rate,
                            )
                    # Consume the silent->speaking re-arm signalled by the playback
                    # loop: clear the BargeSustain window so the prior reply's fires
                    # can't carry into this reply's onset (2026-06-10 self-interrupt
                    # fix; the floors were reset on the playback thread).
                    if self._barge_sustain_reset_pending:
                        self._barge_sustain_reset_pending = False
                        barge_sustain.reset()
                        rejected_run = 0.0
                        if (
                            word_cut_stream is not None
                            and isinstance(recognizer, SherpaStreamingDecodeOwner)
                        ):
                            recognizer.retire_stream(word_cut_stream)
                        word_cut_stream = None
                        # Word-cut gets a fresh DEDICATED playback stream per reply.
                        # The normal stream remains echo-free until a confirmed cut
                        # or a safe natural-tail handoff replays candidate user PCM.
                        if self._barge_word_cut_active(
                            route_verified=bool(
                                context_authority_current
                                and block_context.word_cut_route_verified
                            )
                        ):
                            try:
                                word_cut_stream = self._new_asr_stream(
                                    recognizer,
                                    role=DecodeStreamRole.WORD_CUT,
                                )
                            except Exception as exc:  # noqa: BLE001
                                if isinstance(
                                    recognizer,
                                    SherpaStreamingDecodeOwner,
                                ):
                                    recover_playback_native_error(
                                        exc,
                                        phase="word-cut stream creation",
                                    )
                                    continue
                                word_cut_stream = None
                                log.warning(
                                    "word-cut: could not create playback recognizer stream; "
                                    "barge disabled for this reply"
                                )
                            self._word_cut_base = ""
                            self._word_cut_fed_stream = False
                            self._clear_word_cut_candidate()
                            self._clear_word_cut_vad_preroll()
                            self._clear_word_cut_tail_stage()
                            # Fresh reply -> fresh funnel window (emitted at
                            # reply end as one "word-cut funnel:" line).
                            self._word_cut_quiet_run = 0
                            self._reset_word_cut_energy_epoch()
                            self._wc_stats = {}
                            self._wc_win = {}
                            self._wc_reply_active = True
                        else:
                            word_cut_stream = None
                    # CONTINUOUS no-duck word-cut (OS echo-cancel path) does NOT
                    # need an acoustic playback reference. Run it before the
                    # DTD/coherence watch guard so user speech during first-audio
                    # synthesis lead-in or a true inter-sentence gap is still fed.
                    # The onset/suppress guards below may delay a CUT, never ingest.
                    if (
                        self.config.barge_in_enabled
                        and self.config.barge_word_cut_enabled
                        and not self.config.aec_enabled
                        and not (
                            context_authority_current
                            and block_context.word_cut_route_verified
                        )
                    ):
                        # Route loss/recovery must not fall through to the raw-mic
                        # acoustic path: TTS echo has no discriminant there.
                        barge_sustain.reset()
                        rejected_run = 0.0
                        rejected_flagged = False
                        self._word_cut_energy_run = 0
                        continue
                    if self.config.barge_in_enabled and self._barge_word_cut_active(
                        route_verified=bool(
                            context_authority_current
                            and block_context.word_cut_route_verified
                        )
                    ):
                        if word_cut_stream is not None:
                            try:
                                self._barge_word_cut_step(
                                    recognizer,
                                    word_cut_stream,
                                    (
                                        asr_samples
                                        if asr_samples is not None
                                        else samples
                                    ),
                                    now,
                                    normal_stream=stream,
                                    energy_samples=pre_gain_samples,
                                    playback_onset_at=(
                                        block_context.playback_onset_at
                                    ),
                                    speaker_authority_available=bool(
                                        context_authority_current
                                        and block_context.speaker_authority_available
                                    ),
                                    allow_control_effect=not block_after_gap,
                                    control_effect_guard=(
                                        lambda: self._captured_control_effect_is_current(
                                            block_context
                                        )
                                    ),
                                    capture_epoch=capture_epoch,
                                    diagnostic_span=diagnostic_frame_span,
                                )
                            except Exception as exc:  # noqa: BLE001
                                if not isinstance(
                                    recognizer,
                                    SherpaStreamingDecodeOwner,
                                ):
                                    raise
                                recover_playback_native_error(
                                    exc,
                                    phase="word-cut playback decode",
                                )
                        barge_sustain.reset()
                        rejected_run = 0.0
                        continue
                    # The playback worker marks _speaking at synth start, before the
                    # first audible block necessarily reaches PortAudio. Until a real
                    # playback reference exists, DTD/coherence/ref-floor decisions are
                    # ref-empty and can only produce misleading self-interrupts or
                    # "barge-in REJECTED during playback" diagnostics. Keep ASR gated
                    # for this committed reply, but do not arm playback-time barge-in
                    # until audio is actually audible. If a previous queued sentence's
                    # tail is still audible, a fresh playback stamp keeps the watch armed.
                    if not block_context.barge_watch_active:
                        barge_sustain.reset()
                        rejected_run = 0.0
                        rejected_flagged = False
                        continue
                    if block_after_gap:
                        # The first contiguous block re-primes VAD/coherence but
                        # cannot complete a control action by itself.
                        if self._vad is not None:
                            self._vad.accept_waveform(samples)
                        barge_sustain.reset()
                        rejected_run = 0.0
                        rejected_flagged = False
                        continue
                    # Duck-then-confirm: a prior acoustic trigger ducked playback
                    # and opened a confirm window. Feed THIS block to the streaming
                    # recognizer and look for real transcribed words (the user) vs
                    # nothing/own-echo (a false trigger). Handled BEFORE the floor
                    # updates below so the ducked echo can't be learned as the
                    # floor, and instead of the sustain machinery -- word evidence
                    # decides now, not more acoustic trips.
                    if self._barge_confirm_active():
                        # Decode the confirm window from the NS-off tap (words
                        # survive); the step's internal DTD echo obs still uses mic_raw.
                        try:
                            self._barge_confirm_step(
                                recognizer,
                                stream,
                                asr_samples if asr_samples is not None else samples,
                                now,
                                mic_raw=mic_raw,
                                control_effect_guard=(
                                    lambda: self._captured_control_effect_is_current(
                                        block_context
                                    )
                                ),
                                capture_epoch=capture_epoch,
                                diagnostic_span=diagnostic_frame_span,
                            )
                        except _BargeConfirmContinuityFault as exc:
                            recover_playback_native_error(
                                exc,
                                phase="barge-confirm decode",
                            )
                        barge_sustain.reset()
                        rejected_run = 0.0
                        continue
                    # Auto-calibrate the post-AEC residual echo+noise floor on EVERY
                    # playback block (the assistant's own cancelled echo). The barge
                    # gate keys off this floor, so the interrupt threshold tracks the
                    # current speaker volume + room noise online -- no manual
                    # calibration, and the steady echo can't self-interrupt.
                    if self._aec is not None:
                        # (The far->near read delay is auto-calibrated up front by
                        # AecDelayCalibrator via normalized cross-correlation -- see
                        # the observe() call before the far read -- which replaced
                        # the coherence-median feedback that never converged on the
                        # open speaker: un-normalized, no accept-gate, reset every
                        # reply. See docs/session_2026-07-04.)
                        self._update_playback_floor(rms(samples))
                        # ALSO track the echo-only floor on the RAW pre-AEC mic. The
                        # barge energy-confirmation keys off THIS (not the post-AEC
                        # residual): DTLN suppresses the user's voice during double-
                        # talk, so the residual barely rises on a real talk-over and
                        # the gate rejected every barge (live: 0 fired / 7 rejected).
                        # The raw mic is untouched by AEC, so a talk-over genuinely
                        # adds the user's energy on top of the steady echo floor.
                        self._update_raw_playback_floor(rms(mic_raw))
                    if self.config.barge_in_enabled and self._vad is not None:
                        self._vad.accept_waveform(samples)
                        # Debounce: ignore triggers for a short window after a
                        # barge-in / reported storm so a flapping VAD gate (TTS
                        # echo with no AEC) collapses into a single interrupt.
                        if (
                            now < self._barge_in_suppressed_until
                            or self._in_post_speaking_refractory(now)
                        ):
                            barge_sustain.reset()
                            rejected_run = 0.0
                        else:
                            # Echo-learning tap (2026-06-10): on a VAD-QUIET
                            # playback block, feed the DTD charts an echo-only
                            # observation. decide() runs only on VAD-speech
                            # blocks (the eligibility gate below), so without
                            # this the charts' learning diet is biased toward
                            # exactly the blocks most likely to contain the
                            # USER; the quiet blocks are the most reliably
                            # echo-only samples there are. Skipped during the
                            # suppress/refractory window above (echo tail mixed
                            # with the user's own barge speech).
                            if (
                                self._dtd is not None
                                and not self._vad.is_speech_detected()
                            ):
                                det = self._echo_coherence
                                incoh = 0.0
                                if det is not None:
                                    det.decide(mic_raw)
                                    incoh = float(det.last_incoherent_fraction)
                                # Residual feature source MUST match the gate's
                                # (_dtd_residual_level): under _apm_owns_ns the
                                # chart learns the raw-mic echo floor, so the gate's
                                # raw-derived resid scores against the right
                                # baseline (a post-NS-learned chart vs a raw-read
                                # value would self-interrupt on echo-only).
                                self._dtd.observe_echo(
                                    rms(mic_raw),
                                    self._dtd_residual_level(samples, mic_raw),
                                    incoh,
                                )
                            # Windowed temporal confirmation (BargeSustain): the
                            # per-frame eligibility FLICKERS on a real open-speaker
                            # talk-over (breath/pauses + AEC suppressing the user
                            # mid-double-talk), so a cut needs enough eligible blocks
                            # within a short trailing window -- NOT N consecutive, and
                            # NOT a leaky accumulator the flicker starves (the
                            # run-20260609-203236 "needs a shout" bug: the DTD fired on
                            # 3 of 5 turn-2 blocks but voiced_run *= 0.5 never reached
                            # the threshold). The bounded window keeps a sporadic echo
                            # leak from ever summing to a self-interrupt.
                            eligible = self._barge_in_fire_eligible(
                                samples,
                                mic_raw,
                                now=now,
                                playback_onset_at=(block_context.playback_onset_at),
                                playback_level=block_context.playback_level,
                            )
                            if barge_sustain.update(eligible):
                                barge_sustain.reset()
                                rejected_run = 0.0
                                if not self._captured_control_effect_is_current(
                                    block_context
                                ):
                                    continue
                                if (
                                    self.config.barge_confirm_enabled
                                    and recognizer is not None
                                    and stream is not None
                                ):
                                    # Word gate: do NOT cut on acoustics alone --
                                    # duck playback and require transcribed words
                                    # within the confirm window. No latch burned:
                                    # an unconfirmed (echo) trigger must not
                                    # disarm a later REAL talk-over this run.
                                    try:
                                        self._begin_barge_confirm(
                                            recognizer,
                                            stream,
                                            now,
                                            speak_generation=(
                                                block_context.speak_generation
                                            ),
                                            playback_generation=(
                                                block_context.playback_generation
                                            ),
                                        )
                                    except _BargeConfirmContinuityFault as exc:
                                        recover_playback_native_error(
                                            exc,
                                            phase="barge-confirm start",
                                        )
                                else:
                                    # Legacy immediate hard-fire (byte-identical
                                    # when barge_confirm_enabled is False).
                                    # Latch: one barge-in per speaking run. The
                                    # 0.5s suppress window still debounces; the
                                    # latch caps the whole run so self-echo can't
                                    # re-fire.
                                    self._barge_in_fired_this_run = True
                                    self._barge_in_suppressed_until = now + max(
                                        0.0, self.config.barge_in_suppress_sec
                                    )
                                    log.info("barge-in detected")
                                    if self._capture_callback_is_current(capture_epoch):
                                        self._emit_barge_in_callback(
                                            detected_at=now,
                                            speech_start_at=now,
                                            capture_epoch=capture_epoch,
                                            diagnostic_span=diagnostic_frame_span,
                                            # ``now`` is this frame's exclusive end;
                                            # its cause interval owns the start.
                                            cause_at=getattr(captured, "captured_started_at", None),
                                        )
                            elif eligible:
                                rejected_run = 0.0
                            else:
                                # RC-5: the gate rejected this block. If the VAD still
                                # hears SUSTAINED speech during playback and no barge
                                # has fired this run, the user is likely talking over
                                # the assistant but the echo/level gate is rejecting
                                # them -- surface it (once per episode) instead of
                                # dropping it silently, so the failure shows up in the
                                # run bundle (metric) + watchdog rather than a clean log.
                                if (
                                    not self._barge_in_fired_this_run
                                    and self._vad.is_speech_detected()
                                ):
                                    # (Reverted 2026-07-04: the loose duck here opened
                                    # on a fraction of K and PUMPED the volume on echo
                                    # without cutting -- see the permanent-plan doc. The
                                    # real fix is the capture path, not a looser trigger.)
                                    rejected_run += block_sec
                                    # OS-capture word-gate duck-open (2026-07-05): when
                                    # the in-app AEC/DTD are OFF (OS echo-cancel owns
                                    # cancellation) the acoustic eligibility gate has no
                                    # user/echo discriminant, so a real talk-over lands
                                    # HERE as "rejected" voiced speech. If the word gate
                                    # is on, treat SUSTAINED, loud-enough voiced speech
                                    # during playback as a loose DUCK trigger and let
                                    # transcribed words confirm-or-restore. The
                                    # passes_output_margin check is the ANTI-PUMP key:
                                    # the OS canceller leaves a residual echo ~-26 dB
                                    # below the TTS reference (measured run-230222) which
                                    # the VAD reads as speech; requiring the block within
                                    # barge_confirm_duck_margin_db of the playback level
                                    # admits the near user (~-14 dB) and rejects that echo
                                    # floor, so echo no longer opens a (pumping) duck.
                                    # Retry-suppress + the confirm word gate bound the
                                    # rest. Decoupled from rejected_flagged so an early
                                    # echo can't latch out a later real talk-over. Legacy
                                    # path (word gate off) is byte-identical.
                                    if (
                                        rejected_run
                                        >= self.config.barge_in_min_speech_sec
                                        and self.config.barge_confirm_enabled
                                        and recognizer is not None
                                        and stream is not None
                                        and not self._barge_confirm_active()
                                        and passes_output_margin(
                                            rms(samples),
                                            block_context.playback_level,
                                            margin_db=self.config.barge_confirm_duck_margin_db,
                                        )
                                        and self._captured_control_effect_is_current(
                                            block_context
                                        )
                                    ):
                                        try:
                                            self._begin_barge_confirm(
                                                recognizer,
                                                stream,
                                                now,
                                                speak_generation=(
                                                    block_context.speak_generation
                                                ),
                                                playback_generation=(
                                                    block_context.playback_generation
                                                ),
                                            )
                                        except _BargeConfirmContinuityFault as exc:
                                            recover_playback_native_error(
                                                exc,
                                                phase="barge-confirm loose start",
                                            )
                                        rejected_run = 0.0
                                    elif (
                                        rejected_run
                                        >= self.config.barge_in_min_speech_sec
                                        and not rejected_flagged
                                    ):
                                        rejected_flagged = True
                                        log.info(
                                            "barge-in REJECTED: %.1fs of voiced speech during "
                                            "playback did not trip the gate (talk-over ignored?)",
                                            rejected_run,
                                        )
                                        if self._capture_callback_is_current(
                                            capture_epoch
                                        ):
                                            self._emit_capture_callback(
                                                self._cb.on_metric,
                                                "barge_in_rejected",
                                                capture_epoch=capture_epoch,
                                            )
                                else:
                                    rejected_run = 0.0
                    continue
                # Not speaking -> reset the rejected-talk-over episode tracking.
                if not self._captured_source_is_current(captured):
                    continue
                rejected_run = 0.0
                rejected_flagged = False
                word_cut_pcm_includes_current = False
                word_cut_asr_includes_current = False
                word_cut_vad_includes_current = False
                # Playback ended (naturally or via stop) while a confirm window
                # was still open: close it so the duck gain never leaks into the
                # next reply. Idempotent; stop_speaking() also restores.
                if self._barge_confirm_active():
                    self._end_barge_confirm()
                # Finish the dedicated playback stream BEFORE emitting its funnel.
                # A sub-floor novel tail is staged until post-playback continuation;
                # own/empty/stale text is discarded. A confirmed-cut handoff already
                # cleared _word_cut_fed_stream, so this is then an idempotent no-op.
                if getattr(self, "_wc_reply_active", False):
                    probation_ran = False
                    try:
                        if not self._word_cut_tail_staged:
                            self._finish_word_cut_reply(
                                recognizer, word_cut_stream, stream, now=now
                            )
                        if self._word_cut_tail_staged:
                            probation_ran = True
                            resolution = self._word_cut_tail_probation_step(
                                recognizer, word_cut_stream, stream, samples, now
                            )
                        else:
                            resolution = "dropped"
                    except Exception as exc:  # noqa: BLE001
                        if not isinstance(
                            recognizer,
                            SherpaStreamingDecodeOwner,
                        ):
                            raise
                        recover_playback_native_error(
                            exc,
                            phase="word-cut reply handoff",
                        )
                        continue
                    if probation_ran:
                        word_cut_vad_includes_current = True
                        if resolution == "waiting":
                            # Keep probation audio isolated from normal ASR until
                            # continuation earns the tail handoff.
                            continue
                        word_cut_pcm_includes_current = resolution == "promoted"
                        word_cut_asr_includes_current = (
                            resolution == "promoted" and self._word_cut_last_replay_ok
                        )
                    if (
                        word_cut_stream is not None
                        and isinstance(recognizer, SherpaStreamingDecodeOwner)
                    ):
                        recognizer.retire_stream(word_cut_stream)
                    word_cut_stream = None
                    # The SAME candidate PCM replayed into normal ASR must reach
                    # SenseVoice/floor/speaker-ID. Splice it once before this first
                    # post-playback block. Clear stale pre-playback idle lookback,
                    # then prepend the candidate into the bounded VAD-owned segment;
                    # keep the optional relaxed-ASR copy in lockstep when present.
                    pending_primary: list = []
                    pending_alternate = [] if self._aec_asr is not None else None
                    pending_offline_recovery = bool(
                        self._word_cut_pending_offline_recovery
                    )
                    pending_input_cause=getattr(self,"_word_cut_pending_input_cause",None)
                    pending_samples = self._splice_word_cut_preroll(
                        pending_primary,
                        pending_alternate,
                    )
                    segment.reset()
                    if pending_samples:
                        handoff_at = now
                        pending_sec = pending_samples / self.config.sample_rate
                        # ASRSegment timestamps denote block observations, and its
                        # duration adds one block to last-first. Backdate the last
                        # observation when this is the first block *after* an
                        # immediate cut; a probation promotion includes the current
                        # block. In both cases the reported speech duration then
                        # matches the candidate PCM exactly (no phantom extra block).
                        handoff_end_at = handoff_at - (
                            0.0 if word_cut_pcm_includes_current else block_sec
                        )
                        segment.prepend(
                            pending_primary,
                            pending_alternate,
                            speech_at=max(
                                0.0,
                                handoff_end_at - max(0.0, pending_sec - block_sec),
                            ),
                            speech_end_at=handoff_end_at,
                            offline_recovery_authorized=(pending_offline_recovery),
                        )
                        if getattr(self.config,"asr_stop_observer","")=="silero_raw_v4":
                            segment.bind_input_cause(pending_input_cause)
                        acoustic_turn.ensure_started(segment.first_speech_at)
                    self._wc_reply_active = False
                    self._emit_word_cut_funnel()

                pending_terminal_acoustic: Optional[AcousticLineage] = None
                pending_terminal_revision = 0
                try:
                    # Normal listening uses the same post-front-end samples as
                    # ASR. Feed the already-built VAD on EVERY non-playback block
                    # and turn its speech/quiet transitions into the endpoint
                    # clock + genuine mid-utterance pause samples.
                    clock_now = now
                    confirm_handoff = self._confirm_handoff_pending
                    if confirm_handoff is not None:
                        # Consume exactly once on the first post-playback block,
                        # independent of VAD state. A stale/generation-mismatched
                        # handoff cannot remain armed for an unrelated later turn;
                        # reset its recognizer text before normal onset handling.
                        self._confirm_handoff_pending = None
                        self._confirm_handoff_stream_live = False
                        if (
                            confirm_handoff.capture_generation != capture_generation
                            or clock_now > confirm_handoff.expires_at
                        ):
                            recognizer.reset(stream)
                            last_partial = ""
                            last_published_partial = ""
                            segment.reset()
                            self._abort_active_acoustic_turn(
                                acoustic_turn,
                                TranscriptAbortReason.ABANDONED,
                                capture_epoch=capture_epoch,
                                emitted_at=clock_now,
                            )
                            log.warning(
                                "discarded stale confirmed-barge handoff before "
                                "normal ASR adoption"
                            )
                            self._emit_capture_callback(
                                self._cb.on_metric,
                                "barge_confirm_handoff_stale",
                                capture_epoch=capture_epoch,
                            )
                        else:
                            adopted = segment.adopt_confirmed_barge_handoff(
                                confirm_handoff.primary,
                                confirm_handoff.alternate,
                                speech_at=confirm_handoff.speech_at,
                                speech_end_at=confirm_handoff.speech_end_at,
                            )
                            if getattr(self.config,"asr_stop_observer","")=="silero_raw_v4":
                                segment.bind_input_cause(confirm_handoff.input_cause if confirm_handoff.input_cause_bound else None)
                            acoustic_turn.ensure_started(segment.first_speech_at)
                            log.debug(
                                "normal ASR adopted confirmed barge PCM: %d ms",
                                round(1000 * adopted / self.config.sample_rate),
                            )
                    if self._vad is not None and not word_cut_pcm_includes_current:
                        if not word_cut_vad_includes_current:
                            self._vad.accept_waveform(samples)
                        prior_vad_active = bool(segment.vad_active)
                        vad_active = bool(self._vad.is_speech_detected())
                        first_vad_onset = vad_active and not segment.speech_seen
                        pause = segment.observe_vad(vad_active, clock_now)
                        if (
                            diagnostic_frame_span is not None
                            and prior_vad_active != vad_active
                        ):
                            from ..diagnostic_bundle import DiagnosticStage

                            self._diagnostic_observe(
                                DiagnosticStage.VAD_TRANSITION,
                                at=clock_now,
                                bundle_span=diagnostic_frame_span,
                                boolean_value=vad_active,
                            )
                        if pause is not None and self._endpoint_policy is not None:
                            self._endpoint_policy.observe_pause(pause)
                            if diagnostic_frame_span is not None:
                                from ..diagnostic_bundle import DiagnosticStage

                                self._diagnostic_observe(
                                    DiagnosticStage.ENDPOINT_PAUSE_OBSERVED,
                                    at=clock_now,
                                    bundle_span=diagnostic_frame_span,
                                    numeric_value=float(pause),
                                )
                        if first_vad_onset:
                            if getattr(self.config,"asr_stop_observer","")=="silero_raw_v4":
                                segment.bind_input_cause(self._captured_input_cause())
                            acoustic_turn.ensure_started(segment.first_speech_at)
                            if diagnostic_frame_span is not None:
                                self._bind_diagnostic_span(
                                    acoustic_turn.current(emitted_at=clock_now),
                                    diagnostic_frame_span,
                                )
                            # The normal recognizer listens continuously so it
                            # can retain model lookback, but any hypothesis it
                            # formed before independent VAD onset belongs to no
                            # speech epoch. Rebase once at the first onset and
                            # replay only ASRSegment's bounded pre-roll; the
                            # current block still follows the ordinary path
                            # below exactly once. A word-cut prepend already
                            # marks speech_seen and therefore bypasses this reset.
                            replayed = self._rebase_normal_asr_stream(
                                recognizer, stream, segment
                            )
                            last_partial = ""
                            last_published_partial = ""
                            log.debug(
                                "normal ASR epoch rebased at VAD onset: preroll_ms=%d",
                                round(1000 * replayed / self.config.sample_rate),
                            )
                    if recovery_calibration_block is not None:
                        self._observe_recovery_calibration(
                            recovery_calibration_block,
                            speech_epoch_open=segment.speech_seen,
                        )
                    segment.observe_pre_gain_model_pcm(
                        pre_gain_samples,
                        self._speech_evidence_profile,
                        capture_generation=capture_generation,
                    )
                    segment.append(
                        samples,
                        asr_input_samples if self._aec_asr is not None else None,
                    ) if not word_cut_pcm_includes_current else None
                    # fix 2: the streaming recognizer reads the NS-off tap so
                    # near-end words survive; the owned primary segment + the
                    # floor/speaker gates keep the NS-on ``samples``.
                    if not word_cut_asr_includes_current:
                        stream.accept_waveform(
                            self.config.sample_rate,
                            asr_input_samples,
                        )
                        while recognizer.is_ready(stream):
                            recognizer.decode_stream(stream)
                    native_text = recognizer.get_result(stream)
                    logical_text = segment.logical_text(
                        native_text,
                        capture_epoch=capture_epoch,
                        capture_generation=capture_generation,
                    )
                    if native_text and native_text != last_partial:
                        last_partial = native_text
                        # Decoder advancement remains useful observability and is
                        # the fail-open speech clock when no VAD model exists. With
                        # VAD present it is NOT acoustic evidence: stable tokens
                        # during a long spoken word must not look like silence.
                        segment.observe_text(clock_now)
                        partials += 1
                    if (
                        logical_text
                        and self._vad is not None
                        and not segment.speech_seen
                    ):
                        # Do not leak idle decoder noise into the runtime's
                        # cancellation/continuation machinery. The first VAD
                        # onset resets this hypothesis before any fresh text
                        # can be published or finalized.
                        if self._recognized_text_logging_enabled():
                            log.debug(
                                "suppressing pre-VAD ASR partial: %r", logical_text
                            )
                    elif logical_text and logical_text != last_published_partial:
                        evidence_now = segment.speech_evidence_snapshot()
                        if not evidence_now.admitted:
                            # A partial cancels/supersedes work before the final.
                            # Hold it until independent pre-gain speech exists so
                            # a final we later reject cannot disrupt a valid turn.
                            if self._recognized_text_logging_enabled():
                                log.debug(
                                    "suppressing ASR partial without calibrated "
                                    "speech evidence: %r qualified=%d/%d run=%d/%d",
                                    logical_text,
                                    evidence_now.qualified_frames,
                                    evidence_now.required_qualified_frames,
                                    evidence_now.longest_qualified_run,
                                    evidence_now.required_consecutive_frames,
                                )
                        else:
                            # Casing only on partials (cheap, every block); the
                            # heavier punctuation model is reserved for the final.
                            shown = (
                                restore_casing(logical_text)
                                if self.config.asr_restore_casing
                                else logical_text
                            )
                            if self._recognized_text_logging_enabled():
                                log.debug("asr partial: %r", shown)
                            if not self._capture_epoch_is_current(capture_epoch):
                                continue
                            emitted_now = time.perf_counter()
                            partial_acoustic, partial_revision = acoustic_turn.partial(
                                emitted_at=emitted_now,
                                speech_start_at=segment.first_speech_at,
                            )
                            if self._cb.on_partial_result is not None:
                                partial_emitted = self._emit_capture_callback(
                                    self._cb.on_partial_result,
                                    PartialTranscript(
                                        shown,
                                        acoustic=partial_acoustic,
                                        revision=partial_revision,
                                    ),
                                    capture_epoch=capture_epoch,
                                )
                            else:
                                partial_emitted = self._emit_capture_callback(
                                    self._cb.on_partial,
                                    shown,
                                    capture_epoch=capture_epoch,
                                )
                            if partial_emitted and diagnostic_frame_span is not None:
                                from ..diagnostic_bundle import DiagnosticStage

                                self._diagnostic_observe(
                                    DiagnosticStage.ASR_PARTIAL,
                                    at=emitted_now,
                                    bundle_span=diagnostic_frame_span,
                                    acoustic=partial_acoustic,
                                    revision=partial_revision,
                                )
                            last_published_partial = logical_text
                    native_acoustic_endpoint = recognizer.is_endpoint(stream)
                    decision_now = clock_now
                    endpoint_silence = segment.trailing_silence(decision_now)
                    if segment.abandoned_without_text(
                        decision_now,
                        quiet_limit_sec=float(
                            getattr(self.config, "endpoint_max_silence_sec", 1.6)
                        ),
                    ):
                        recognizer.reset(stream)
                        self._confirm_handoff_stream_live = False
                        last_partial = ""
                        last_published_partial = ""
                        segment.reset()
                        self._abort_active_acoustic_turn(
                            acoustic_turn,
                            TranscriptAbortReason.ABANDONED,
                            capture_epoch=capture_epoch,
                            emitted_at=decision_now,
                        )
                        vad_reset = getattr(self._vad, "reset", None)
                        if callable(vad_reset):
                            vad_reset()
                        log.info("reset abandoned VAD episode with no current ASR text")
                        self._emit_capture_callback(
                            self._cb.on_metric,
                            "vad_abandoned_epoch_reset",
                            capture_epoch=capture_epoch,
                        )
                        continue
                    endpoint_boundary = None
                    acoustic_endpoint = native_acoustic_endpoint
                    if self.config.endpoint_reset_on_semantic_hold:
                        endpoint_boundary = segment.semantic_endpoint_boundary(
                            enabled=True,
                            native_acoustic_endpoint=native_acoustic_endpoint,
                            now=decision_now,
                            max_silence_sec=float(
                                self.config.endpoint_max_silence_sec
                            ),
                            rule3_min_utterance_length_sec=float(
                                self.config.asr_rule3_min_utterance_length
                            ),
                        )
                        acoustic_endpoint = (
                            endpoint_boundary.effective_acoustic_endpoint
                        )
                    endpoint_partial = logical_text
                    if (
                        self.config.endpoint_reset_on_semantic_hold
                        and not segment.speech_seen
                    ):
                        # The opt-in requires VAD precisely so idle decoder noise
                        # can never become retained cross-stream transcript state.
                        endpoint_partial = ""
                    owned_primary = owned_asr = None
                    if self._endpoint_audio_needed(
                        acoustic_endpoint=acoustic_endpoint,
                        partial=endpoint_partial,
                        silence_sec=endpoint_silence,
                        allow_early=segment.early_endpoint_allowed,
                    ):
                        owned_primary, owned_asr = segment.arrays()
                    endpoint_samples = (
                        owned_primary
                        if (owned_primary is not None and owned_primary.size)
                        else None
                    )
                    turn_observation, turn_decision = self._turn_evaluation(
                        acoustic_endpoint=acoustic_endpoint,
                        partial=endpoint_partial,
                        silence_sec=endpoint_silence,
                        samples=endpoint_samples,
                        allow_early=segment.early_endpoint_allowed,
                        vad_active=segment.vad_active,
                    )
                    if diagnostic_frame_span is not None:
                        from ..diagnostic_bundle import DiagnosticStage

                        self._diagnostic_observe(
                            DiagnosticStage.ENDPOINT_EVALUATED,
                            at=decision_now,
                            bundle_span=diagnostic_frame_span,
                            acoustic=acoustic_turn.current(
                                emitted_at=decision_now
                            ),
                            reason=turn_decision.endpoint_reason.value,
                            basis=turn_decision.basis.value,
                            completion_state=(
                                turn_observation.completion_state.value
                            ),
                            numeric_value=turn_observation.completion_score,
                            acoustic_endpoint=turn_observation.acoustic_endpoint,
                            vad_active=turn_observation.vad_active,
                            early_endpoint_allowed=(
                                turn_observation.early_endpoint_allowed
                            ),
                            trailing_silence_sec=(
                                turn_observation.trailing_silence_sec
                            ),
                            boolean_value=turn_decision.commit,
                            native_acoustic_endpoint=(
                                endpoint_boundary.native_acoustic_endpoint
                                if endpoint_boundary is not None
                                else None
                            ),
                            semantic_hold_active=(
                                endpoint_boundary.semantic_hold_active
                                if endpoint_boundary is not None
                                else None
                            ),
                            hard_boundary=(
                                endpoint_boundary.hard_boundary
                                if endpoint_boundary is not None
                                else None
                            ),
                            utterance_elapsed_sec=(
                                endpoint_boundary.utterance_elapsed_sec
                                if endpoint_boundary is not None
                                else None
                            ),
                        )
                    reset_held_endpoint = False
                    if self.config.endpoint_reset_on_semantic_hold:
                        from ..endpointing import TurnDecisionBasis

                        reset_held_endpoint = bool(
                            native_acoustic_endpoint
                            and turn_decision.basis
                            is TurnDecisionBasis.SEMANTIC_HOLD
                        )
                    if reset_held_endpoint:
                        native_held = native_text
                        reset_ordinal = segment.hold_native_endpoint(
                            native_held,
                            capture_epoch=capture_epoch,
                            capture_generation=capture_generation,
                        )
                        observer = self._logical_turn_shadow_observer()
                        if observer is not None:
                            if type(native_held) is str and native_held.strip():
                                self._logical_turn_shadow_observe(
                                    native_epoch=reset_ordinal,
                                    text=native_held,
                                    held=True,
                                )
                            elif type(native_held) is str:
                                self._logical_turn_shadow_observe_empty(
                                    native_epoch=reset_ordinal,
                                    held=True,
                                )
                            else:
                                self._logical_turn_shadow_observe(
                                    native_epoch=reset_ordinal,
                                    text=native_held,
                                    held=True,
                                )
                        recognizer.reset(stream)
                        self._confirm_handoff_stream_live = False
                        last_partial = ""
                        if diagnostic_frame_span is not None:
                            from ..diagnostic_bundle import DiagnosticStage

                            held_acoustic = acoustic_turn.current(
                                emitted_at=decision_now
                            )
                            self._bind_diagnostic_span(
                                held_acoustic, diagnostic_frame_span
                            )
                            self._diagnostic_observe(
                                DiagnosticStage.ENDPOINT_HELD_RESET,
                                at=decision_now,
                                bundle_span=diagnostic_frame_span,
                                acoustic=held_acoustic,
                                ordinal=reset_ordinal,
                                outcome="reset",
                            )
                    elif turn_decision.commit:
                        shadow_terminal_token: Optional[int] = None
                        current_native_final = recognizer.get_result(stream)
                        observer = self._logical_turn_shadow_observer()
                        if observer is not None:
                            native_epoch = segment.semantic_hold_reset_count + 1
                        raw_final = segment.consume_logical_final(
                            current_native_final,
                            capture_epoch=capture_epoch,
                            capture_generation=capture_generation,
                        )
                        if (
                            observer is not None
                            and type(raw_final) is str
                            and raw_final.strip()
                        ):
                            if (
                                type(current_native_final) is str
                                and current_native_final.strip()
                            ):
                                self._logical_turn_shadow_observe(
                                    native_epoch=native_epoch,
                                    text=current_native_final,
                                    held=False,
                                )
                            elif native_epoch > 1:
                                self._logical_turn_shadow_observe_empty(
                                    native_epoch=native_epoch,
                                    held=False,
                                )
                            elif type(current_native_final) is not str:
                                self._logical_turn_shadow_observe(
                                    native_epoch=native_epoch,
                                    text=current_native_final,
                                    held=False,
                                )
                            shadow_boundary = _logical_turn_shadow_boundary(
                                endpoint_boundary,
                                turn_decision.basis,
                                native_acoustic_endpoint=(native_acoustic_endpoint),
                            )
                            if shadow_boundary is None:
                                self._logical_turn_shadow_failure(observer)
                            else:
                                shadow_terminal_token = (
                                    self._logical_turn_shadow_compare(
                                        boundary=shadow_boundary,
                                        legacy_text=raw_final,
                                    )
                                )
                        elif observer is not None and type(raw_final) is not str:
                            self._logical_turn_shadow_failure(observer)
                        recognizer.reset(stream)
                        self._confirm_handoff_stream_live = False
                        last_partial = ""
                        last_published_partial = ""
                        if owned_primary is None:
                            owned_primary, owned_asr = segment.arrays()
                        # VAD supplies the real speech-end instant and duration;
                        # they drive latency metrics + the short-clip hallucination
                        # guard independently of pre-roll/endpoint padding.
                        speech_end_ts = segment.speech_end_at
                        speech_sec = segment.speech_duration_sec
                        admitted = segment.final_admitted
                        offline_recovery_authorized = bool(
                            segment.offline_recovery_authorized
                        )
                        owner_lineage_intact = bool(segment.owner_lineage_intact)
                        speech_evidence = segment.speech_evidence_snapshot()
                        seg = owned_primary if owned_primary.size else samples
                        asr_seg = owned_asr if self._aec_asr is not None else None
                        final_acoustic, final_revision = acoustic_turn.close(
                            speech_start_at=segment.first_speech_at,
                            speech_end_at=speech_end_ts,
                            endpoint_committed_at=decision_now,
                            sample_rate_hz=self.config.sample_rate,
                            owned_sample_count=int(owned_primary.size),
                            endpoint_reason=turn_decision.endpoint_reason,
                        )
                        if shadow_terminal_token is not None:
                            self._logical_turn_shadow_bind_terminal(
                                shadow_terminal_token,
                                final_acoustic,
                                final_revision,
                            )
                        self._bind_diagnostic_span(
                            final_acoustic, diagnostic_frame_span
                        )
                        if diagnostic_frame_span is not None:
                            from ..diagnostic_bundle import DiagnosticStage

                            self._diagnostic_observe(
                                DiagnosticStage.ENDPOINT_COMMITTED,
                                at=decision_now,
                                bundle_span=diagnostic_frame_span,
                                acoustic=final_acoustic,
                                revision=final_revision,
                                reason=turn_decision.endpoint_reason.value,
                                basis=turn_decision.basis.value,
                                completion_state=(
                                    turn_observation.completion_state.value
                                ),
                                numeric_value=turn_observation.completion_score,
                            )
                            self._diagnostic_observe(
                                DiagnosticStage.ASR_STREAMING_FINAL,
                                at=decision_now,
                                bundle_span=diagnostic_frame_span,
                                acoustic=final_acoustic,
                                revision=final_revision,
                                outcome=(
                                    "nonempty" if raw_final.strip() else "empty"
                                ),
                            )
                        pending_terminal_acoustic = final_acoustic
                        pending_terminal_revision = final_revision
                        final_input_cause = (
                            segment.input_cause if getattr(self.config,"asr_stop_observer","")=="silero_raw_v4" else
                            verified_source.cause_for_speech(segment.first_speech_at)
                            if verified_source is not None else None
                        )
                        segment.reset()
                        # sherpa VAD also retains completed segments for its
                        # front()/pop() API. This runtime consumes only the live
                        # speech state, so clear that queue/state at the same ASR
                        # ownership boundary; otherwise it grows across turns.
                        vad_reset = getattr(self._vad, "reset", None)
                        if callable(vad_reset):
                            try:
                                vad_reset()
                            except Exception:  # noqa: BLE001 - ASR final still wins
                                pass
                        recover_empty_streaming = bool(
                            admitted
                            and offline_recovery_authorized
                            and self._final_recognizer is not None
                        )
                        if admitted and (raw_final.strip() or recover_empty_streaming):
                            if not self._capture_epoch_is_current(capture_epoch):
                                self._diagnostic_final_aborted(
                                    final_acoustic,
                                    final_revision,
                                    "stale_fenced",
                                )
                                pending_terminal_acoustic = None
                                continue
                            if not self._speech_evidence_admits_final(
                                speech_evidence,
                                raw_final,
                                capture_epoch=capture_epoch,
                            ):
                                self._emit_transcript_abort(
                                    final_acoustic,
                                    final_revision,
                                    TranscriptAbortReason.INPUT_REJECTED,
                                    capture_epoch=capture_epoch,
                                )
                                pending_terminal_acoustic = None
                                continue
                            finals += 1
                            # Finalize (optional endpoint models + the echo-floor/
                            # speaker gates) and dispatch the single final.
                            # asr-tts-2: when the async worker is live, hand it the
                            # segment so model decode never stalls this real-time
                            # loop; otherwise finalize inline (legacy,
                            # byte-identical).
                            if self._final_stage is not None:
                                if recover_empty_streaming or not owner_lineage_intact:
                                    self._enqueue_final(
                                        seg,
                                        raw_final,
                                        speech_end_ts,
                                        asr_seg,
                                        speech_sec,
                                        offline_recovery_authorized=(
                                            recover_empty_streaming
                                        ),
                                        owner_lineage_intact=(owner_lineage_intact),
                                        capture_epoch=capture_epoch,
                                        capture_generation=capture_generation,
                                        acoustic=final_acoustic,
                                        revision=final_revision,
                                        **({"input_cause": final_input_cause} if verified_source is not None else {}),
                                    )
                                else:
                                    self._enqueue_final(
                                        seg,
                                        raw_final,
                                        speech_end_ts,
                                        asr_seg,
                                        speech_sec,
                                        capture_epoch=capture_epoch,
                                        capture_generation=capture_generation,
                                        acoustic=final_acoustic,
                                        revision=final_revision,
                                        **({"input_cause": final_input_cause} if verified_source is not None else {}),
                                    )
                            else:
                                if recover_empty_streaming or not owner_lineage_intact:
                                    self._finalize_and_dispatch(
                                        seg,
                                        raw_final,
                                        speech_end_ts,
                                        asr_seg,
                                        speech_sec,
                                        offline_recovery_authorized=(
                                            recover_empty_streaming
                                        ),
                                        owner_lineage_intact=(owner_lineage_intact),
                                        acoustic=final_acoustic,
                                        revision=final_revision,
                                        **({"input_cause": final_input_cause} if verified_source is not None else {}),
                                    )
                                else:
                                    self._finalize_and_dispatch(
                                        seg,
                                        raw_final,
                                        speech_end_ts,
                                        asr_seg,
                                        speech_sec,
                                        acoustic=final_acoustic,
                                        revision=final_revision,
                                        **({"input_cause": final_input_cause} if verified_source is not None else {}),
                                    )
                            pending_terminal_acoustic = None
                        else:
                            if raw_final.strip():
                                # Live 2026-07-10: near-zero idle capture emitted
                                # raw/final 'AND' every ~2 s and burned addressing LLM
                                # calls. A configured VAD observed no speech, so fail
                                # closed at the final seam before SenseVoice/brain.
                                if self._recognized_text_logging_enabled():
                                    log.info(
                                        "dropping final %r -- VAD observed no speech in segment",
                                        raw_final,
                                    )
                                if self._capture_callback_is_current(capture_epoch):
                                    self._emit_capture_callback(
                                        self._cb.on_metric,
                                        "vad_rejected_final",
                                        capture_epoch=capture_epoch,
                                    )
                            self._emit_transcript_abort(
                                final_acoustic,
                                final_revision,
                                TranscriptAbortReason.INPUT_REJECTED,
                                capture_epoch=capture_epoch,
                            )
                            pending_terminal_acoustic = None
                    asr_errors = 0
                except Exception:
                    # Recover from a transient decode error by resetting the
                    # stream; bail with a clear message if it keeps failing
                    # (almost always an ASR model/tokens mismatch -- re-run
                    # `python -m tools.setup_models`).
                    if verified_source is not None:
                        verified_source.reset_on_owner()
                    asr_errors += 1
                    self._confirm_handoff_stream_live = False
                    log.warning(
                        "ASR decode error #%d (resetting stream)",
                        asr_errors,
                        exc_info=(asr_errors == 1),
                    )
                    self._reset_keyword_stream_after_discontinuity()
                    last_partial = ""
                    last_published_partial = ""
                    segment.reset()
                    if pending_terminal_acoustic is not None:
                        self._emit_transcript_abort(
                            pending_terminal_acoustic,
                            pending_terminal_revision,
                            TranscriptAbortReason.DECODE_ERROR,
                            capture_epoch=capture_epoch,
                        )
                        pending_terminal_acoustic = None
                    else:
                        self._abort_active_acoustic_turn(
                            acoustic_turn,
                            TranscriptAbortReason.DECODE_ERROR,
                            capture_epoch=capture_epoch,
                        )
                    vad_reset = getattr(self._vad, "reset", None)
                    if callable(vad_reset):
                        try:
                            vad_reset()
                        except Exception:  # noqa: BLE001 - decode recovery is best-effort
                            pass
                    # Clear the denoiser's streaming state too, so a recovered
                    # stream starts the front-end fresh (best-effort; no-op when
                    # there's no denoiser).
                    if self._denoiser is not None:
                        self._denoiser.reset()
                    # Same for the AEC adaptive state + its far-end ring, so a
                    # recovered stream starts the canceller fresh (no stale echo
                    # tail subtracted from the first recovered block).
                    if self._aec is not None:
                        self._aec.reset()
                        self._clear_playback_reference()
                    if self._aec_asr is not None:
                        self._aec_asr.reset()
                    if isinstance(recognizer, SherpaStreamingDecodeOwner):
                        recognizer.rotate_decode_continuity(
                            DecodeLossReason.NATIVE_ERROR
                        )
                        stream = self._new_asr_stream(recognizer)
                        if verified_source is not None:
                            verified_source.bind_decoder(recognizer)
                        word_cut_stream = None
                        self._capture_callback_context.decode_identity = (
                            recognizer.identity
                        )
                    else:
                        try:
                            recognizer.reset(stream)
                        except Exception:
                            stream = self._new_asr_stream(recognizer)
                    if asr_errors >= 10:
                        log.error(
                            "ASR failed %d times in a row -- likely an ASR model/tokens "
                            "mismatch. Re-run `python -m tools.setup_models` to refetch.",
                            asr_errors,
                        )
                        self._running.clear()
                        break
        except Exception:
            # A daemon thread that dies silently is exactly what makes the app
            # look "stuck": surface the traceback instead of vanishing. A close
            # that interrupts a recovery backoff during intentional shutdown is
            # expected and must not be reported as a capture crash.
            if self._running.is_set():
                log.exception(
                    "capture loop crashed -- the assistant has stopped listening"
                )
            self._running.clear()
            if isinstance(recognizer, SherpaStreamingDecodeOwner):
                raise
        finally:
            # The native stream and its exact submitted-sample ledger have one
            # capture owner and one lifetime. No stopped/restarted run may
            # inherit either half, including re-entrant stop retention.
            self._retire_keyword_stream()
            if verified_source is not None:
                verified_source.close_on_owner()
            if effects_admitted:
                self._leave_capture_effects()
            if captured_in_flight is not None and callable(media_finish):
                media_finish(captured_in_flight)
                captured_in_flight = None
            try:
                del self._capture_callback_context.capture_effect_lease
            except AttributeError:
                pass
            try:
                del self._capture_callback_context.media_cancel_event
            except AttributeError:
                pass
            # Retire source ownership even when stop() has already fenced
            # external callbacks. On an unexpected loop exit the still-current
            # callback can publish SHUTDOWN; on intentional teardown the local
            # tracker nevertheless closes instead of retaining a phantom turn.
            shutdown_terminal = acoustic_turn.abort(emitted_at=time.perf_counter())
            if shutdown_terminal is not None:
                shutdown_acoustic, shutdown_revision = shutdown_terminal
                self._emit_transcript_abort(
                    shutdown_acoustic,
                    shutdown_revision,
                    TranscriptAbortReason.SHUTDOWN,
                    capture_epoch=capture_epoch,
                )
            if close_logical_turn_shadow:
                self._logical_turn_shadow_close()
            # A retained owner may finish an admitted block after stop()'s
            # bounded post-join clear. Its own terminal cleanup is therefore the
            # final authority that prevents confirm PCM/duck state surviving exit.
            self._end_barge_confirm()
            segment.reset()
            try:
                del self._capture_callback_context.epoch
            except AttributeError:
                pass
            try:
                del self._capture_callback_context.capture_generation
            except AttributeError:
                pass
            try:
                del self._capture_callback_context.decode_identity
            except AttributeError:
                pass

    def _reset_decode_frontends_after_native_error(self) -> None:
        """Drop DSP and playback-decode state without changing capture authority."""

        self._reset_keyword_stream_after_discontinuity()
        vad_reset = getattr(self._vad, "reset", None)
        if callable(vad_reset):
            try:
                vad_reset()
            except Exception:  # noqa: BLE001 - decode recovery stays best-effort
                pass
        for processor in (self._denoiser, self._aec, self._aec_asr):
            reset = getattr(processor, "reset", None)
            if callable(reset):
                try:
                    reset()
                except Exception:  # noqa: BLE001 - native owner remains fenced
                    pass
        if self._aec is not None:
            self._clear_playback_reference()
        self._word_cut_fed_stream = False
        self._word_cut_base = ""
        self._word_cut_quiet_run = 0
        self._word_cut_energy_run = 0
        self._clear_word_cut_candidate()
        self._clear_word_cut_vad_preroll()
        self._word_cut_pending_pcm.clear()
        self._word_cut_pending_samples = 0
        self._word_cut_pending_input_cause = None
        self._word_cut_pending_offline_recovery = False
        self._clear_word_cut_tail_stage()
        self._wc_reply_active = False
        self._end_barge_confirm()

    def _reset_capture_frontends_after_gap(
        self,
        *,
        capture_sample_rate: int,
    ) -> None:
        """Reset streaming state after lost PCM without changing authority.

        A mailbox/device overrun is a temporal discontinuity in the same
        physical capture domain. Reset every stateful processor that could
        bridge missing samples, but preserve calibration, route attestation,
        enrollment, and the open-speaker barge policy.
        """

        self._capture_sr = int(capture_sample_rate)
        self._resampler = (
            AudioResampler(
                self._capture_sr,
                self.config.sample_rate,
                quality=self.config.resampler_quality,
            )
            if self._capture_sr != self.config.sample_rate
            else None
        )
        self._pre_gain_resampler = (
            AudioResampler(
                self._capture_sr,
                self.config.sample_rate,
                quality=self.config.resampler_quality,
            )
            if self._capture_sr != self.config.sample_rate
            else None
        )
        if self._input_agc is not None:
            # InputAGC.reset() retires adaptive gain while preserving its
            # calibrated noise_floor_rms, so same-domain authority is unchanged.
            self._input_agc.reset()
        self._recovery_calibration_blocks.clear()

        for processor in (self._denoiser, self._aec, self._aec_asr):
            reset = getattr(processor, "reset", None)
            if callable(reset):
                try:
                    reset()
                except Exception:  # noqa: BLE001 - discontinuity stays terminal
                    pass
        vad_reset = getattr(self._vad, "reset", None)
        if callable(vad_reset):
            try:
                vad_reset()
            except Exception:  # noqa: BLE001 - recognizer reset still isolates
                pass

        self._word_cut_fed_stream = False
        self._word_cut_base = ""
        self._word_cut_quiet_run = 0
        self._word_cut_energy_run = 0
        self._virtual_near_end_above = False
        self._clear_word_cut_candidate()
        self._clear_word_cut_vad_preroll()
        self._word_cut_pending_pcm.clear()
        self._word_cut_pending_samples = 0
        self._word_cut_pending_input_cause = None
        self._word_cut_pending_offline_recovery = False
        self._clear_word_cut_tail_stage()
        self._wc_reply_active = False
        self._barge_sustain_reset_pending = True
        self._end_barge_confirm()
        self._confirm_handoff_pending = None
        self._confirm_handoff_stream_live = False

        dtd_boundary = getattr(self._dtd, "new_run", None)
        if not callable(dtd_boundary):
            dtd_boundary = getattr(self._dtd, "reset", None)
        if callable(dtd_boundary):
            try:
                dtd_boundary()
            except Exception:  # noqa: BLE001 - best-effort DSP reset
                pass
        coherence_reset = getattr(self._echo_coherence, "reset", None)
        if callable(coherence_reset):
            try:
                coherence_reset()
            except Exception:  # noqa: BLE001 - best-effort DSP reset
                pass
        delay_continuity_reset = getattr(self._aec_delay_cal, "reset_continuity", None)
        if callable(delay_continuity_reset):
            try:
                delay_continuity_reset()
            except Exception:  # noqa: BLE001 - retain the operating delay
                pass

    def _reset_capture_frontends_after_reopen(
        self,
        *,
        capture_sample_rate: Optional[int] = None,
    ) -> None:
        """Rebind state; preserve or relearn calibration before authority."""
        import sounddevice as sd

        old_sr = self._capture_sr
        old_resolution = self._capture_resolution
        old_calibration = self._last_calibration
        old_speech_evidence_profile = self._speech_evidence_profile
        old_ambient_rms = self._ambient_rms
        old_playback_floor_rms = self._playback_floor_rms
        old_raw_playback_floor_rms = self._raw_playback_floor_rms
        old_agc_floor = (
            float(self._input_agc.noise_floor_rms)
            if self._input_agc is not None
            else None
        )
        self._capture_sr = int(
            self._stream_in.actual_samplerate
            if capture_sample_rate is None
            else capture_sample_rate
        )
        self._resampler = (
            AudioResampler(
                self._capture_sr,
                self.config.sample_rate,
                quality=self.config.resampler_quality,
            )
            if self._capture_sr != self.config.sample_rate
            else None
        )
        self._pre_gain_resampler = (
            AudioResampler(
                self._capture_sr,
                self.config.sample_rate,
                quality=self.config.resampler_quality,
            )
            if self._capture_sr != self.config.sample_rate
            else None
        )
        if self._input_agc is not None:
            self._input_agc.reset()
        self._recovery_calibration_blocks.clear()
        self._recovery_calibration_target = 0
        self._recovery_calibration_retried = False

        for processor in (self._denoiser, self._aec, self._aec_asr):
            reset = getattr(processor, "reset", None)
            if callable(reset):
                try:
                    reset()
                except Exception:  # noqa: BLE001 - recovery remains fail-safe
                    pass
        self._clear_playback_reference()
        vad_reset = getattr(self._vad, "reset", None)
        if callable(vad_reset):
            try:
                vad_reset()
            except Exception:  # noqa: BLE001
                pass

        self._word_cut_route_verified = False
        self._os_echo_route_verified = False
        self._word_cut_fed_stream = False
        self._word_cut_base = ""
        self._word_cut_quiet_run = 0
        self._word_cut_energy_run = 0
        self._virtual_near_end_above = False
        self._clear_word_cut_candidate()
        self._clear_word_cut_vad_preroll()
        self._word_cut_pending_pcm.clear()
        self._word_cut_pending_samples = 0
        self._word_cut_pending_input_cause = None
        self._word_cut_pending_offline_recovery = False
        self._clear_word_cut_tail_stage()
        self._wc_reply_active = False
        self._barge_sustain_reset_pending = True
        self._end_barge_confirm()
        self._confirm_handoff_pending = None

        if self._speaker_gate is not None:
            self._speaker_gate.clear_enrollment()
        actual_selector = self._stream_in.actual_device
        # Resolve identity first with all playback-time authority fail-closed.
        # This comparison must happen before choosing whether learned floors and
        # the delay estimator describe the newly opened source.
        route_ok = self._resolve_capture_domain(
            sd,
            actual_selector,
            restore_authority=False,
        )
        new_resolution = self._capture_resolution
        same_domain = bool(
            old_resolution is not None
            and new_resolution is not None
            and old_resolution.route == new_resolution.route
            and old_resolution.capture_sample_rate == new_resolution.capture_sample_rate
            and old_resolution.model_sample_rate == new_resolution.model_sample_rate
            and old_resolution.resampler == new_resolution.resampler
            and old_resolution.voice_comm == new_resolution.voice_comm
        )

        if self._dtd is not None:
            dtd_boundary = (
                getattr(self._dtd, "new_run", None)
                if same_domain
                else getattr(self._dtd, "reset", None)
            )
            if not callable(dtd_boundary):
                dtd_boundary = getattr(self._dtd, "reset", None)
            if callable(dtd_boundary):
                try:
                    dtd_boundary()
                except Exception:  # noqa: BLE001 - capture stays fail-safe
                    pass
        coherence_reset = getattr(self._echo_coherence, "reset", None)
        if callable(coherence_reset):
            try:
                coherence_reset()
            except Exception:  # noqa: BLE001
                pass
        delay_boundary = getattr(
            self._aec_delay_cal,
            "reset_continuity" if same_domain else "reset",
            None,
        )
        if callable(delay_boundary):
            try:
                delay_boundary()
                current_delay = getattr(
                    self._aec_delay_cal,
                    "current_delay_samples",
                    None,
                )
                if callable(current_delay):
                    self._aec_ref_delay = int(current_delay())
            except Exception:  # noqa: BLE001 - retain the last safe delay
                pass

        needs_calibration = bool(
            self.config.input_calibrate
            and float(self.config.input_calibrate_sec) > 0.0
            and (
                self._input_agc is not None or self.config.final_speech_evidence_enabled
            )
        )
        calibration_state = "not configured"
        if same_domain:
            self._ambient_rms = old_ambient_rms
            self._playback_floor_rms = old_playback_floor_rms
            self._raw_playback_floor_rms = old_raw_playback_floor_rms
            self._last_calibration = old_calibration
            self._speech_evidence_profile = old_speech_evidence_profile
            if self._input_agc is not None and old_agc_floor is not None:
                self._input_agc.noise_floor_rms = old_agc_floor
            self._apply_capture_domain_authority(
                route_verified=route_ok,
                restore_authority=True,
            )
            calibration_state = "preserved"
        else:
            self._ambient_rms = 0.0
            self._playback_floor_rms = 0.0
            self._raw_playback_floor_rms = 0.0
            self._last_calibration = None
            self._speech_evidence_profile = None
            if self._input_agc is not None:
                self._input_agc.noise_floor_rms = float(
                    self.config.input_agc_noise_floor_rms
                )
            if needs_calibration:
                self._recovery_calibration_target = max(
                    1,
                    int(
                        round(
                            float(self.config.input_calibrate_sec)
                            / float(self.config.block_sec)
                        )
                    ),
                )
                route_ok = False
                calibration_state = (
                    f"pending {self._recovery_calibration_target} quiet blocks"
                )
            else:
                self._apply_capture_domain_authority(
                    route_verified=route_ok,
                    restore_authority=True,
                )
        log.warning(
            "capture reopened: %d -> %d Hz, device=%r; front ends reset, "
            "calibration=%s, speaker gate %s, word-cut route %s",
            old_sr,
            self._capture_sr,
            actual_selector,
            calibration_state,
            "revalidated"
            if self._speaker_gate and self._speaker_gate.is_enrolled
            else "fail-open",
            "verified"
            if route_ok
            else ("pending" if self._recovery_calibration_target else "disabled"),
        )

    def _observe_recovery_calibration(
        self,
        raw_block,
        *,
        speech_epoch_open: bool,
    ) -> None:
        """Learn a changed capture domain outside complete speech epochs.

        Instantaneous VAD may flicker false between phonemes. Once an epoch has
        opened, discard the candidate window and wait for the next fully idle
        segment rather than accumulating mid-utterance gaps as room tone.
        """
        if self._recovery_calibration_target <= 0:
            return
        if speech_epoch_open:
            self._recovery_calibration_blocks.clear()
            return
        block = np.asarray(raw_block, dtype="float32").reshape(-1)
        if not block.size:
            return
        self._recovery_calibration_blocks.append(block.copy())
        if len(self._recovery_calibration_blocks) < self._recovery_calibration_target:
            return

        from ..audio_frontend import compute_input_calibration

        calibration_pcm = tuple(self._recovery_calibration_blocks)
        calibration = compute_input_calibration(calibration_pcm)
        self._report_input_clipping(
            float(calibration.get("clipping_fraction", 0.0) or 0.0)
        )
        speech_contaminated = self._calibration_contains_vad_speech(calibration_pcm)
        evidence_stable = bool(
            not _calibration_has_suspicious_transient(calibration)
            and float(calibration.get("clipping_fraction", 0.0) or 0.0) <= 0.02
            and not speech_contaminated
        )
        candidate_profile = None
        if evidence_stable and self.config.final_speech_evidence_enabled:
            candidate_profile = self._build_speech_evidence_profile(
                calibration,
                calibration_pcm,
            )
            evidence_stable = candidate_profile is not None
        self._recovery_calibration_blocks.clear()
        if not evidence_stable:
            self._last_calibration = None
            self._speech_evidence_profile = None
            if not self._recovery_calibration_retried:
                self._recovery_calibration_retried = True
                log.warning(
                    "recovered ambient window was contaminated/unstable; "
                    "discarding it and measuring one fresh idle window"
                )
                try:
                    self._emit_capture_callback(
                        self._cb.on_metric,
                        "speech_evidence_calibration_retry",
                    )
                except Exception:  # noqa: BLE001 - telemetry is best-effort
                    pass
                return
            self._recovery_calibration_target = 0
            self._last_calibration = None
            log.warning(
                "recovered ambient retry was contaminated/unstable; "
                "evidence remains unavailable and authority remains cleared"
            )
            try:
                self._emit_capture_callback(
                    self._cb.on_metric,
                    "speech_evidence_calibration_unstable",
                )
            except Exception:  # noqa: BLE001 - telemetry is best-effort
                pass
            return

        self._recovery_calibration_target = 0
        self._recovery_calibration_retried = False
        self._last_calibration = calibration
        if self._input_agc is not None:
            self._input_agc.reset()
            self._input_agc.noise_floor_rms = calibration["noise_floor_rms"]
        if self.config.final_speech_evidence_enabled:
            self._activate_speech_evidence_profile(candidate_profile)
        else:
            self._speech_evidence_profile = None

        route_ok = False
        try:
            import sounddevice as sd

            if self._stream_in is not None:
                route_ok = self._resolve_capture_domain(
                    sd, self._stream_in.actual_device
                )
        except Exception:  # noqa: BLE001 - normal ASR remains fail-open
            self._word_cut_route_verified = False
            self._os_echo_route_verified = False
            self._word_cut_energy_run = 0
            if self._speaker_gate is not None:
                self._speaker_gate.clear_enrollment()
            log.exception(
                "capture recalibrated but authority revalidation failed; "
                "normal listening remains fail-open"
            )
        log.warning(
            "capture recalibrated online: ambient_rms=%.4f noise_floor=%.4f; "
            "word-cut route %s",
            calibration["ambient_rms"],
            calibration["noise_floor_rms"],
            "verified" if route_ok else "disabled",
        )
        try:
            self._emit_capture_callback(self._cb.on_metric, "capture_recalibrated")
        except Exception:  # noqa: BLE001 - telemetry is best-effort
            pass

    def _on_capture_state(self, state, message: str) -> None:
        """Queue lifecycle state in O(1); the processor emits callbacks."""

        lane = self._capture_control_lane
        if lane is None:
            return
        generation, device = self._capture_source_identity()
        lane.offer(
            state,
            message,
            capture_epoch=self._capture_epoch,
            source_generation=generation,
            source_device=device,
        )

    def _native_capture_work_math(self) -> Optional[tuple[int, float, int]]:
        """Return validated sample rate, block seconds, and per-feed sample cap."""

        sample_rate = self.config.sample_rate
        if (
            isinstance(sample_rate, bool)
            or not isinstance(sample_rate, int)
            or sample_rate <= 0
        ):
            return None
        configured_block_sec = self.config.block_sec
        configured_queue_ms = self.config.media_pcm_queue_ms
        if isinstance(configured_block_sec, bool) or isinstance(
            configured_queue_ms, bool
        ):
            return None
        try:
            sample_rate_math = float(sample_rate)
            block_sec = float(configured_block_sec)
            queue_ms = float(configured_queue_ms)
        except (TypeError, ValueError, OverflowError):
            return None
        if (
            not math.isfinite(sample_rate_math)
            or sample_rate_math <= 0.0
            or not math.isfinite(block_sec)
            or block_sec <= 0.0
            or not math.isfinite(queue_ms)
            or queue_ms < 0.0
        ):
            return None
        feed_sec = max(block_sec, queue_ms / 1000.0)
        feed_samples = _checked_ceil_size(sample_rate_math * feed_sec)
        if feed_samples is None or feed_samples <= 0:
            return None
        return sample_rate, block_sec, feed_samples

    def _native_capture_feed_sample_limit(self) -> Optional[int]:
        """Maximum samples one KWS/confirm invocation may feed natively."""

        work_math = self._native_capture_work_math()
        return None if work_math is None else work_math[2]

    def _barge_confirm_work_limits(
        self,
        now: float,
    ) -> Optional[_BargeConfirmWorkLimits]:
        """Derive one finite confirm-window budget without mutating engine state."""

        if isinstance(now, bool):
            return None
        work_math = self._native_capture_work_math()
        if work_math is None:
            return None
        sample_rate, block_sec, feed_samples = work_math
        configured_window_value = self.config.barge_confirm_window_sec
        configured_retry_value = self.config.barge_confirm_retry_suppress_sec
        configured_duck_gain_value = self.config.barge_confirm_duck_gain
        if any(
            isinstance(value, bool)
            for value in (
                configured_window_value,
                configured_retry_value,
                configured_duck_gain_value,
            )
        ):
            return None
        try:
            at = float(now)
            configured_window = float(configured_window_value)
            configured_retry = float(configured_retry_value)
            configured_duck_gain = float(configured_duck_gain_value)
        except (TypeError, ValueError, OverflowError):
            return None
        if (
            not math.isfinite(at)
            or at < 0.0
            or not math.isfinite(configured_window)
            or not math.isfinite(configured_retry)
            or not math.isfinite(configured_duck_gain)
        ):
            return None
        window_sec = max(0.1, configured_window)
        retry_suppress_sec = max(0.0, configured_retry)
        duck_gain = min(1.0, max(0.0, configured_duck_gain))
        deadline = at + window_sec
        sample_rate_math = float(sample_rate)
        window_samples = _checked_ceil_size(sample_rate_math * window_sec)
        invocation_base = _checked_ceil_size(window_sec / block_sec)
        if (
            not math.isfinite(deadline)
            or window_samples is None
            or invocation_base is None
            or window_samples > sys.maxsize - feed_samples
            or invocation_base >= sys.maxsize
        ):
            return None
        return _BargeConfirmWorkLimits(
            sample_rate=sample_rate,
            window_sec=window_sec,
            retry_suppress_sec=retry_suppress_sec,
            duck_gain=duck_gain,
            deadline=deadline,
            feed_samples=feed_samples,
            domain_samples=window_samples + feed_samples,
            invocations=invocation_base + 1,
        )

    def _poll_keywords(
        self,
        samples,
        *,
        guard_private_route: bool = False,
        require_os_echo_route: bool = False,
        speaking: Optional[bool] = None,
        allow_publish: bool = True,
        detected_at: Optional[float] = None,
        os_echo_route_verified: Optional[bool] = None,
        control_authority: Optional[_KwsControlAuthority] = None,
    ) -> bool:
        """Publish one current, playback-safe keyword terminal.

        Production capture supplies ``control_authority`` from the reader-time
        block context.  A hit may outlive native decode, so callback admission
        rechecks and atomically claims that exact source/playback scope. Direct
        helper calls retain the legacy no-token path for deterministic fixtures.
        """
        if self._verified_stop_enabled():
            return False  # No prefix detector may consume the ordinary ASR source.
        kws = self._kws
        if kws is None or self._kws_stream is None:
            return False
        if (
            control_authority is not None
            and type(control_authority) is not _KwsControlAuthority
        ):
            self._mark_keyword_continuity_dirty()
            return False
        playback_scoped = (
            control_authority.speaking
            if control_authority is not None
            else (self._speaking.is_set() if speaking is None else bool(speaking))
        )
        playback_stop_callback = None
        if playback_scoped:
            playback_stop_callback = self._cb.on_control_stop_result
            if not callable(playback_stop_callback):
                self._mark_keyword_continuity_dirty()
                return False
        if detected_at is not None:
            if isinstance(detected_at, bool) or not isinstance(
                detected_at, (int, float)
            ):
                raise _CaptureBlockRejected("KWS detection time is invalid")
            try:
                detected_at = float(detected_at)
            except (TypeError, ValueError, OverflowError) as exc:
                raise _CaptureBlockRejected("KWS detection time is invalid") from exc
            if not math.isfinite(detected_at) or detected_at < 0.0:
                raise _CaptureBlockRejected("KWS detection time is invalid")
        feed_limit = self._native_capture_feed_sample_limit()
        try:
            source_pcm = np.asarray(samples)
            if source_pcm.ndim != 1:
                raise ValueError("KWS PCM must be one-dimensional")
            sample_count = int(source_pcm.size)
            if feed_limit is None or sample_count <= 0 or sample_count > feed_limit:
                raise _CaptureBlockRejected(
                    "KWS feed is empty or exceeds its capture-work limit"
                )
            owned_pcm = np.array(
                source_pcm,
                dtype="float32",
                order="C",
                copy=True,
            ).reshape(-1)
            if owned_pcm.size != sample_count or not bool(
                np.all(np.isfinite(owned_pcm))
            ):
                raise ValueError("KWS PCM must be finite")
        except _CaptureBlockRejected:
            log.warning("KWS feed rejected: invalid or oversized capture block")
            raise
        except Exception as exc:  # noqa: BLE001 - reject the whole capture block
            raise _CaptureBlockRejected("KWS feed has invalid PCM") from exc
        if not allow_publish:
            # A guarded/stale block is a real hole in the submitted clock. It is
            # skipped entirely and forces a new native+ledger time origin even
            # when the preceding gap already left an empty fresh stream.
            self._mark_keyword_continuity_dirty()
            return False
        if control_authority is not None:
            if not self._kws_control_authority_is_current(control_authority):
                self._mark_keyword_continuity_dirty()
                return False
            if not self._prepare_kws_submission(control_authority):
                return False
        else:
            self._retire_keyword_continuity_if_active()
        # Scope/adjacency preparation may have replaced the native stream.
        ks = self._kws_stream
        if ks is None:
            return False
        keyword = ""
        decoded_tokens = None
        resolved_binding = None
        own_tts_ambiguous = False
        speaker_regions = None
        decisions = ()
        speaker_action_deadline = None
        try:
            feed_sample_rate = (
                control_authority.kws_sample_rate_hz
                if control_authority is not None
                else self.config.sample_rate
            )
            ks.accept_waveform(feed_sample_rate, owned_pcm)
            if control_authority is not None:
                self._append_kws_submitted_pcm(owned_pcm, control_authority)
            _drain_native_ready_bounded(kws, ks)
            keyword = kws.get_result(ks)
            if type(keyword) is not str:
                raise TypeError("KWS result must be an exact string")
            if keyword and self._verified_stop_enabled() and (
                playback_scoped or self._unconfirmed_stop_text(keyword)
                or normalize_command(keyword) in {"wait", "hold on"}
            ):
                # A phrase spotter has no proof that a longer utterance ended.
                # Let the full-source control stream observe the same real PCM.
                return False
            if (
                keyword
                and playback_scoped
                and control_authority is not None
                and bool(getattr(self, "_kws_phrase_bindings", ()))
            ):
                token_reader = getattr(kws, "tokens", None)
                if not callable(token_reader):
                    raise TypeError("KWS token binding is unavailable")
                decoded_tokens = token_reader(ks)
            if keyword:
                normalized_hit = (
                    keyword if playback_scoped else normalize_command(keyword)
                )
                if (
                    playback_scoped
                    and control_authority is not None
                    and normalized_hit in {"stop", "wait"}
                ):
                    resolved_binding = resolve_kws_stop_binding(
                        getattr(self, "_kws_phrase_bindings", ()),
                        result_label=normalized_hit,
                        tokens=decoded_tokens,
                    )
                    if resolved_binding is not None:
                        ambiguity_surfaces = tuple(
                            dict.fromkeys(
                                (
                                    resolved_binding.surface,
                                    *collapsed_label_surfaces(normalized_hit),
                                )
                            )
                        )
                        own_tts_ambiguous = bool(
                            ambiguity_surfaces
                            and any(
                                self._reads_like_own_speech(text)
                                for text in ambiguity_surfaces
                            )
                        )
                        if (
                            own_tts_ambiguous
                            and control_authority.speaker_authority_available
                            and control_authority.speaker_authority is not None
                        ):
                            timestamp_reader = getattr(kws, "timestamps", None)
                            if not callable(timestamp_reader):
                                raise TypeError("KWS token timestamps are unavailable")
                            speaker_regions = self._kws_word_pcm_regions(
                                resolved_binding,
                                timestamp_reader(ks),
                            )
                self._reset_keyword_stream_after_discontinuity()
                if self._kws_stream is None:
                    return False
        except Exception:  # noqa: BLE001 - KWS is independent command authority
            log.warning(
                "KWS native decode failed or exceeded its work limit; "
                "resetting the keyword stream and abstaining",
                exc_info=True,
            )
            self._reset_keyword_stream_after_discontinuity()
            return False
        if not keyword:
            # This block was already accepted by native KWS.  If its exact
            # authority was lost while decode ran, retire the prefix here;
            # callers must not be required to notice the transient before a
            # later apparently-equal scope resumes feeding.
            if (
                control_authority is not None
                and not self._kws_control_authority_is_current(control_authority)
            ):
                self._mark_keyword_continuity_dirty()
            return False
        if control_authority is not None and not self._kws_control_authority_is_current(
            control_authority
        ):
            return False

        normalized_label = keyword if playback_scoped else normalize_command(keyword)
        if playback_scoped:
            # During playback KWS is a closed STOP/WAIT interrupt floor. Generic
            # configured labels retain their established idle behavior, but may
            # never reach confirmation/mode/tool/final routing from TTS-bearing
            # audio. The exact six-row token binding is mandatory in production.
            if normalized_label not in {"stop", "wait"}:
                return False
            if control_authority is not None:
                if resolved_binding is None:
                    return False

            # A collapsed result label hides aliases such as BE QUIET -> stop
            # and HOLD ON -> wait. Fail closed if the exact row OR any sibling
            # alias reads like current/recent TTS. The exact phrase PCM is
            # speaker-scored below; word-cut keeps its independent evidence.
            ambiguity_surfaces = collapsed_label_surfaces(normalized_label)
            if resolved_binding is not None:
                ambiguity_surfaces = tuple(
                    dict.fromkeys((resolved_binding.surface, *ambiguity_surfaces))
                )
            if not ambiguity_surfaces:
                return False
            if own_tts_ambiguous or any(
                self._reads_like_own_speech(text) for text in ambiguity_surfaces
            ):
                speaker_authority = (
                    control_authority.speaker_authority
                    if control_authority is not None
                    else None
                )
                if (
                    speaker_authority is not None
                    and speaker_regions is not None
                    and len(speaker_regions) == len(resolved_binding.word_token_counts)
                    and control_authority.speaker_authority_available
                ):
                    speaker_action_deadline = (
                        time.monotonic() + _KWS_SPEAKER_INFERENCE_TIMEOUT_SEC
                    )
                    prepared = self._prepare_kws_speaker_pcm_batch(
                        speaker_regions,
                        speaker_authority,
                    )
                    # The worker receives only prepared owned word clips. Drop
                    # native KWS/feed/ledger views before waiting on it.
                    ks = None
                    source_pcm = None
                    owned_pcm = None
                    speaker_regions = None
                    decisions = self._run_kws_speaker_inference(
                        prepared,
                        expected_authority=speaker_authority,
                        control_authority=control_authority,
                        deadline=speaker_action_deadline,
                    )
                    prepared = ()
                if (
                    not decisions
                    or len(decisions) != len(resolved_binding.word_token_counts)
                    or any(
                        decision.status is not _SpeakerPcmStatus.ACCEPT
                        for decision in decisions
                    )
                    or control_authority is None
                    or not self._kws_control_authority_is_current(control_authority)
                ):
                    self._kws_own_echo_suppressions += 1
                    log.info(
                        "KWS hit %r suppressed: own-TTS ambiguity lacked "
                        "current per-word speaker authority",
                        keyword,
                    )
                    return False

        # Native KWS has consumed the feed, and ambiguous speaker authority has
        # been reduced to immutable status above. Release every extra KWS-owned
        # PCM reference before an external typed STOP callback can re-enter.
        ks = None
        source_pcm = None
        owned_pcm = None
        speaker_regions = None
        decisions = ()

        route_guard = (
            self._virtual_route_failure_lock if guard_private_route else nullcontext()
        )
        with route_guard:
            if guard_private_route and (
                self._virtual_route_failure or self._virtual_route_failure_in_progress
            ):
                return False
            if require_os_echo_route:
                captured_route_verified = (
                    bool(getattr(self, "_os_echo_route_verified", False))
                    if os_echo_route_verified is None
                    else type(os_echo_route_verified) is bool and os_echo_route_verified
                )
                if not (
                    captured_route_verified
                    and bool(getattr(self, "_os_echo_route_verified", False))
                ):
                    return False

            claim = None
            if control_authority is not None:
                if (
                    speaker_action_deadline is not None
                    and time.monotonic() >= speaker_action_deadline
                ):
                    self._latch_kws_speaker_inference_disabled(
                        control_authority.capture_epoch
                    )
                    return False
                claim = self._claim_playback_kws_if_current(
                    control_authority,
                    stop_only=playback_scoped,
                )
                if claim is None:
                    return False
            elif not self._capture_callback_is_current():
                return False
            published_keyword = "stop" if playback_scoped else keyword
            try:
                return self._emit_command_callback(
                    published_keyword,
                    detected_at=detected_at,
                    capture_epoch=(
                        control_authority.capture_epoch
                        if control_authority is not None
                        else None
                    ),
                    stop_only=playback_scoped,
                    control_stop_callback=playback_stop_callback,
                    admission_check=(
                        (
                            lambda: self._kws_speaker_publication_is_current(
                                control_authority,
                                claim,
                                speaker_action_deadline,
                            )
                        )
                        if speaker_action_deadline is not None
                        and control_authority is not None
                        and claim is not None
                        else None
                    ),
                )
            finally:
                if claim is not None:
                    self._release_playback_kws_claim(claim)

    def _enqueue_play(
        self,
        text: str,
        on_done: Optional[Callable[[], None]],
        directives: Optional[dict] = None,
        ticket: Optional[_TrackedPlaybackCall] = None,
    ) -> None:
        # Stamp the sentence with the current generation (rc-3): if a barge bumps
        # the generation before this sentence is dequeued, the worker drops it.
        # ``directives`` (opt-in expressive markup) rides alongside to _synthesize.
        with self._gen_lock:
            kws_claim = getattr(self, "_playback_kws_claim", None)
            claim_pending = bool(
                getattr(self, "_confirmed_barge_claim", None) is not None
                or (
                    kws_claim is not None
                    and (
                        type(kws_claim) is not _PlaybackKwsClaim
                        or type(kws_claim.stop_only) is not bool
                        or kws_claim.stop_only
                    )
                )
            )
            gen = self._speak_gen
        if claim_pending:
            # Runtime cancellation runs inside confirmed-barge/playback-STOP
            # callbacks. Reject reentrant/new speech until that callback and its
            # stop effect complete; otherwise a sentence stamped after another
            # concurrent stop could be drained by this older claimed KWS hit.
            # Idle generic KWS claims are not STOP authority and may enqueue a
            # response; _begin_playback_run_if_current defers its actual start.
            if on_done:
                on_done()
            self._queue_direct_receipt(ticket, PlaybackOutcome.DROPPED)
            return
        # Echo-filter provenance begins only after the generation claim admits
        # this sentence. A STOP-claim rejection was never enqueued or spoken and
        # must not poison later own-TTS ambiguity checks. Append before queue
        # publication so a fast playback worker cannot expose the sentence first.
        # getattr keeps markup fixtures that bypass __init__ compatible.
        spoken_ring = getattr(self, "_recent_spoken", None)
        if spoken_ring is not None:
            spoken_ring.append(text)
        item = (text, on_done, gen, directives, ticket)
        try:
            self._play_q.put_nowait(item)
        except queue.Full:
            # Drop the oldest queued sentence rather than block or lag playback.
            dropped = None
            try:
                dropped = self._play_q.get_nowait()
            except queue.Empty:
                pass
            if dropped is not None:
                self._queue_direct_receipt(dropped[4], PlaybackOutcome.DROPPED)
            try:
                self._play_q.put_nowait(item)
            except queue.Full:
                if on_done:
                    on_done()
                self._queue_direct_receipt(ticket, PlaybackOutcome.DROPPED)

    def _drain_play_q(self) -> None:
        try:
            while True:
                item = self._play_q.get_nowait()
                self._queue_direct_receipt(item[4], PlaybackOutcome.DROPPED)
        except queue.Empty:
            pass

    def _claim_utterance(self, item_gen: int) -> Optional[int]:
        """Claim a dequeued sentence for playback, or reject it as stale (rc-3).

        Returns the utterance's generation -- and CLEARS ``_stop_speaking`` -- when
        the sentence is current (``item_gen == self._speak_gen``). Returns ``None``
        WITHOUT touching ``_stop_speaking`` when a barge/stop has bumped the
        generation since the sentence was enqueued, so the pending stop is not
        wiped and the playback worker skips the stale sentence. Factored out of
        ``_playback_loop`` (which needs a real device) so this load-bearing
        wipe-race guard is unit-testable.
        """
        with self._gen_lock:
            if (
                getattr(self, "_confirmed_barge_claim", None) is not None
                or item_gen != self._speak_gen
            ):
                return None
            self._stop_speaking.clear()
            return item_gen

    def _begin_playback_run_if_current(self, item_gen: int) -> Optional[bool]:
        """Atomically publish speaking state or reject a stale sentence.

        Returns the prior speaking state when accepted. A KWS callback may have
        claimed either an idle or active generation after dequeue; wait outside
        ``_receipt_lock`` until that callback resolves, then compare its STOP
        generation and publish ``_playback_generation`` + ``_speaking`` in the
        same critical section. This closes both the dequeue/start seam and the
        idle-token versus new-run transition gap.
        """

        if type(item_gen) is not int:
            return None
        with self._gen_condition:
            while (
                self._playback_kws_claim is not None
                and not self._playback_stopping.is_set()
            ):
                self._gen_condition.wait()
            if (
                self._playback_kws_claim is not None
                or self._confirmed_barge_claim is not None
                or item_gen != self._speak_gen
                or self._playback_stopping.is_set()
            ):
                return None
            was_speaking = self._speaking.is_set()
            if not was_speaking:
                self._playback_generation += 1
                onset_at = time.monotonic()
                self._playback_synthesis_onset = (
                    self._playback_generation,
                    onset_at,
                )
                self._playback_onset_at = onset_at
                self._speaking.set()
            return was_speaking

    def _playback_onset_for_generation(self, generation: int) -> float:
        """Read only onset facts belonging to one snapshotted playback run.

        The worker publishes synthesis onset under the generation lock; the
        callback publishes audible onset as one atomic tuple. Audible onset
        wins for that reply, including all later fragments and dry gaps. A
        stale callback tuple never overwrites the worker's successor fallback.
        """
        audible = getattr(self, "_playback_audible_onset", None)
        if audible is not None and audible[0] == generation:
            return audible[1]
        synthesis = getattr(self, "_playback_synthesis_onset", None)
        if synthesis is not None:
            return synthesis[1] if synthesis[0] == generation else 0.0
        # Inline fixtures historically inject only this scalar, without
        # admitting a production playback run.
        return float(getattr(self, "_playback_onset_at", 0.0))

    def _audio_cb(self, outdata, frames, time_info, status) -> None:
        """PortAudio output callback -- runs on a HIGH-PRIORITY audio thread.

        This is the single place the far-end AEC reference is pushed, and that is
        the whole point of the callback rewrite: the block we tee here is the EXACT
        block PortAudio is about to play, so :class:`FarEndRing`'s write head tracks
        TRUE acoustic playback (not the producer's run-ahead into a blocking
        ``out.write()``). That collapses the far->near lag from a 50..1200 ms
        output-buffer race down to the small, STABLE physical speaker->mic +
        fixed-output latency -- inside DTLN's +/-60 ms tolerance -- so the deep
        canceller works live.

        HARD REAL-TIME RULES (kept as tight as the design allows): no Python
        logging, no f-strings, no exception may escape into PortAudio (bare
        try/except around the whole body), no ``_out_lock``/``_tts_lock``, no
        ``_play_q``, no ``FIFO.write``, no blocking wait. ``status`` contributes
        only a separate native-output-underflow counter; application FIFO
        starvation remains the silent zero-fill returned by ``read_into``.

        Locks taken here are all short copy locks: the FIFO's own (+ a
        non-blocking notify) and ``FarEndRing``'s (a microsecond slice copy,
        shared with the reader's bounded context snapshot). Coherence is not
        ingested here: the reader snapshots the same reference timeline into
        each captured block, and the processor feeds that immutable window.
        This keeps the detector's longer lock completely off the real-time
        callback. Allocation-light but not alloc-free: one small stateful
        play_sr->model-rate resample for the reference timeline."""
        view = outdata[:, 0]
        try:
            fifo = self._fifo
            # Production FIFO spans bind onset to the actual consumed PCM
            # under the existing copy lock. Retain a generation snapshot only
            # for unscoped inline fixtures / simple injected FIFO stand-ins.
            playback_generation = self._playback_generation
            playback_was_speaking = self._speaking.is_set()
            if fifo is None:
                view[:] = 0.0
                return
            # Drain the FIFO into the device buffer (zero-fills any underrun tail)
            # and learn how many of those samples are REAL audio (vs zero-fill).
            # The reference timeline below tees the FULL callback frame: silence
            # advances the playback clock too, which is required to snapshot the
            # exact far coordinate for a later-processed capture block.
            playback_scope = self._playback_read_scope
            if isinstance(fifo, PlaybackFIFO):
                n = fifo.read_into(view, playback_scope_out=playback_scope)
            else:
                playback_scope[0] = None
                n = fifo.read_into(view)
            # PortAudio reports an output-device/route scheduling miss separately
            # from an application FIFO read that returned short.  Count only on
            # this RT thread; the playback worker reports the per-reply delta.
            try:
                if status is not None and bool(status.output_underflow):
                    self._native_output_underflow_blocks += 1
            except Exception:  # noqa: BLE001 - status telemetry must not break audio
                pass
            # Duck-then-confirm barge gate: while a confirm window is open the
            # capture thread sets _duck_gain < 1.0 and playback is attenuated
            # IN PLACE, BEFORE the echo-reference tees below -- so the far-end
            # AEC reference and the coherence reference describe the DUCKED
            # signal that actually leaves the speaker. Real-time safe: one float
            # read + one in-place multiply, no allocation. 1.0 = no-op.
            duck = self._duck_gain
            if duck != 1.0 and n > 0:
                view[:n] *= duck
            # Underrun diagnostic: the FIFO ran dry PARTWAY through this block while
            # still speaking -> PortAudio plays the zero-filled tail as a gap (the
            # buzzy/glitchy artifact). Count only -- no logging on this thread. A
            # full empty read (n == 0) is the normal end-of-utterance, not a glitch.
            if 0 < n < frames and self._speaking.is_set():
                self._underrun_blocks += 1
            elif (
                n == 0
                and self._synth_active
                and self._speaking.is_set()
                and self._last_playback_at > 0.0
            ):
                # Fully-empty block while a sentence is still being produced and
                # this reply has already played audio: an inter-sentence dry gap
                # (dead air), invisible to the partial-read counter above. Plain
                # attribute reads + int increment only -- real-time safe.
                self._drygap_blocks += 1
            if n > 0:
                played = view[:n]
                # Mirror the producer's old per-chunk bookkeeping, but now driven
                # by ACTUAL playback: the level EWMA (barge-in reference), the
                # coherence echo reference, and the AEC far-end ring.
                self._note_playback_level(played)
                self._last_playback_at = time.monotonic()
                scope = playback_scope[0]
                if scope is not None:
                    playback_generation, onset_offset = scope
                else:
                    onset_offset = 0
                audible_onset = self._playback_audible_onset
                if (scope is not None or playback_was_speaking) and (
                    audible_onset is None or audible_onset[0] != playback_generation
                ):
                    onset_at = self._last_playback_at
                    if onset_offset and self._play_sr > 0:
                        onset_at += onset_offset / self._play_sr
                    self._playback_audible_onset = (playback_generation, onset_at)
                # Stamp TTS_FIRST_AUDIO at the TRUE first-played instant (moved
                # here from the producer so the metric means "first audible", and
                # a flushed/stopped utterance that never plays never stamps it).
                if self._first_audio_pending:
                    self._first_audio_pending = False
                    self._cb.on_metric(TTS_FIRST_AUDIO)
            reference_ring = (
                self._far_ref if self._far_ref is not None else self._playback_ref
            )
            if reference_ring is not None and self._play_sr:
                played_timeline = view[:frames]
                if self._play_sr != self.config.sample_rate:
                    reference_resampler = self._playback_reference_resampler
                    if (
                        reference_resampler is None
                        or reference_resampler.src_sr != self._play_sr
                        or reference_resampler.dst_sr != self.config.sample_rate
                    ):
                        # One-time/domain-change allocation. The callback is the
                        # sole mutator after publication, so phase cannot reset
                        # between ordinary callback blocks or replies.
                        reference_resampler = _PlaybackReferenceResampler(
                            self._play_sr,
                            self.config.sample_rate,
                        )
                        self._playback_reference_resampler = reference_resampler
                    ref16 = reference_resampler.process(played_timeline)
                else:
                    ref16 = played_timeline
                reference_ring.push(ref16)
        except Exception:  # noqa: BLE001 - a transient must never kill the audio thread
            pass

    @staticmethod
    def _barge_watch_active_at(
        now: float,
        *,
        speaking: bool,
        first_audio_pending: bool,
        playback_level: float,
        last_playback_at: float,
    ) -> bool:
        if not speaking:
            return False
        if not first_audio_pending:
            return True
        if not (
            math.isfinite(playback_level)
            and playback_level > 1e-5
            and last_playback_at > 0.0
        ):
            return False
        return now - last_playback_at <= _BARGE_TAIL_FRESH_SEC

    def _barge_watch_active(self) -> bool:
        """Whether playback-time barge-in has a real acoustic reference.

        ``_speaking`` flips at synthesis start so ASR is gated as soon as the
        assistant has committed to a reply, but the first audible block can arrive
        later. Before that block, coherence/DTD/ref-floor gates are ref-empty and
        a VAD blip can only produce misleading "during playback" barge diagnostics
        or a false cut. Once the audio callback has played anything,
        ``_first_audio_pending`` clears. Between queued sentences it may be armed
        for the next utterance while the prior tail is still audible; a recent
        playback block plus playback level keeps the watch enabled for that gap.
        """
        return self._barge_watch_active_at(
            time.monotonic(),
            speaking=self._speaking.is_set(),
            first_audio_pending=self._first_audio_pending,
            playback_level=self._playback_level,
            last_playback_at=getattr(self, "_last_playback_at", 0.0),
        )

    def _playback_loop(self) -> None:
        out = None
        output_failed = False
        try:
            import sounddevice as sd
            while self._running.is_set() and self._output_state is OutputState.READY:
                try:
                    text, on_done, item_gen, directives, ticket = self._play_q.get(
                        timeout=0.1
                    )
                except queue.Empty:
                    continue
                if text is None:  # shutdown sentinel from stop()
                    break
                # rc-3: claim the sentence for playback, or skip it as stale. A
                # barge/stop after it was enqueued bumped _speak_gen (and drained
                # the queue); a sentence that slipped past the drain is stale and
                # _claim_utterance returns None WITHOUT clearing _stop_speaking
                # (so the pending barge isn't wiped). A current sentence is
                # claimed (clearing the flag for this fresh utterance).
                with self._receipt_lock:
                    my_gen = self._claim_utterance(item_gen)
                    if my_gen is not None and ticket is not None:
                        ticket.claimed = True
                if my_gen is None:
                    if on_done:
                        on_done()
                    self._queue_direct_receipt(ticket, PlaybackOutcome.DROPPED)
                    continue
                playback_generation_for_item = self._playback_generation
                # Reset the one-barge-in-per-run latch only on the silent->
                # speaking transition (a genuinely NEW reply), NOT per dequeued
                # sentence: _speaking is set per sentence but clears only when the
                # queue drains (below), so an unconditional reset would reopen
                # firing mid-reply and reintroduce the self-storm. A fresh
                # interruption after the assistant goes idle still re-enables.
                was_speaking = self._begin_playback_run_if_current(my_gen)
                if was_speaking is None:
                    if on_done:
                        on_done()
                    self._queue_direct_receipt(ticket, PlaybackOutcome.DROPPED)
                    continue
                # What is audibly playing RIGHT NOW -- the primary reference for
                # the barge-confirm echo filter. The _recent_spoken ring holds
                # ENQUEUED sentences, and a long reply queues more than the ring
                # holds, evicting the currently-playing (older) one -- live bug
                # run-20260702-223217: the current sentence's garbled echo passed
                # the filter and false-confirmed a barge. Bare str write.
                self._now_playing = text
                # A sentence is now being produced: arm the dry-gap window for the
                # audio callback (cleared in the finally once the queue drains,
                # BEFORE the drain wait, so the natural tail drain never counts).
                self._synth_active = True
                if not was_speaking:
                    self._barge_in_fired_this_run = False
                    self._reset_word_cut_energy_epoch()
                    self._underrun_at_reply_start = self._underrun_blocks
                    self._native_output_underflow_at_reply_start = (
                        self._native_output_underflow_blocks
                    )
                    self._drygap_at_reply_start = self._drygap_blocks
                    # Fresh reply: drop the playback resampler's FIR tail from the
                    # previous (possibly barged) reply so it can't bleed into this
                    # one's first block. Worker-thread only, same thread as write().
                    if self._play_resampler is not None:
                        self._play_resampler.reset()
                    # The generation admission preserves pre-audio word-cut
                    # grace. The callback re-anchors it at actual reply onset;
                    # a slow synthesis must not consume the audible echo grace.
                    # Re-arm the per-reply barge state on the silent->speaking
                    # transition (2026-06-10 self-interrupt fix). Clearing the
                    # BargeSustain window (via the cross-thread flag) means the
                    # prior reply's residual fires can't prime a 2-fire burst into
                    # this reply's onset echo. Re-bootstrapping the learned echo
                    # floors means the residual-floor gate in _looks_like_user
                    # measures THIS reply's echo level, not a stale one -- so a
                    # reply-onset echo transient (which sits at the floor) is
                    # rejected, while a real talk-over (well above it) still cuts.
                    self._barge_sustain_reset_pending = True
                    self._playback_floor_rms = 0.0
                    self._raw_playback_floor_rms = 0.0
                # Arm the per-utterance first-audio stamp; the audio callback
                # clears it and stamps TTS_FIRST_AUDIO when real audio first plays.
                self._first_audio_pending = True
                self._cb.on_speech_start()
                log.debug("speaking: %r (queue depth=%d)", text, self._play_q.qsize())

                fifo_for_item: Optional[PlaybackFIFO] = None
                play_sr_for_item = 0
                tts_sr_for_item = 0
                resampler_for_item: Optional[AudioResampler] = None

                def superseded() -> bool:
                    # The single source for "this item's audio must not be
                    # enqueued": barged / a newer generation claimed playback.
                    return self._stop_speaking.is_set() or self._speak_gen != my_gen

                def abort_write() -> bool:
                    # FIFO producer release condition: superseded OR shutdown.
                    return superseded() or not self._running.is_set()

                def write(samples) -> None:
                    # Producer side of the playback FIFO (runs on this worker
                    # thread, NOT the audio callback). All the echo-reference tees
                    # (level EWMA, coherence ref, far-end ring) and the
                    # TTS_FIRST_AUDIO stamp have MOVED into _audio_cb so they fire
                    # off ACTUAL playback, not synthesis -- that alignment is the
                    # whole point of the rewrite. Here we just resample to play_sr
                    # and hand the samples to the FIFO, which BLOCKS when full
                    # (backpressure that paces synthesis to real-time playback).
                    if superseded():
                        return  # barged / superseded chunk: never enqueue it
                    if play_sr_for_item != tts_sr_for_item:
                        samples = _resample_playback(
                            samples,
                            tts_sr_for_item,
                            play_sr_for_item,
                            resampler_for_item,
                        )
                    if fifo_for_item is not None:
                        # should_abort releases a producer blocked on a full FIFO
                        # the instant a barge-in (_stop_speaking / a generation
                        # bump) or shutdown (not _running) is requested -- no
                        # deadlock on teardown.
                        fifo_for_item.write(
                            samples,
                            should_abort=abort_write,
                            tag=ticket,
                            playback_generation=playback_generation_for_item,
                        )

                try:
                    if out is None:
                        owner = self._output_cleanup
                        if owner is not None and not owner.snapshot().closed:
                            raise RuntimeError("output cleanup remains uncertain")
                        out_dev = _norm_device(self.config.output_device)
                        self._tts_sr = (
                            int(getattr(self._tts, "sample_rate", 0)) or 22050
                        )
                        # Callback-driven stream: PortAudio pulls audio from
                        # _audio_cb (which drains the FIFO + tees the far ring from
                        # the true playback position), instead of us pushing via a
                        # blocking out.write(). latency="low" keeps the callback
                        # period << the FIFO depth so barge-in residual stays small.
                        # Choose a rate the device ACTUALLY supports BEFORE opening.
                        # `check_output_settings` reliably RAISES on an unsupported
                        # rate; `OutputStream(...).start()` does NOT on some ALSA
                        # backends -- it prints "paInvalidSampleRate" to stderr but
                        # opens anyway, then the hardware runs at its own rate while
                        # we feed tts_sr-rate frames => wrong speed / pitch (the
                        # ALC285 rejects 22050 but only sometimes raised). Prefer the
                        # TTS rate (no resample), else the device default, else a
                        # common rate -- portable across devices, deterministic.
                        try:
                            default_sr = int(
                                sd.query_devices(out_dev, kind="output")[
                                    "default_samplerate"
                                ]
                            )
                        except Exception:  # noqa: BLE001 - fall back to a safe common rate
                            default_sr = 44100
                        play_sr = default_sr
                        for cand in (self._tts_sr, default_sr, 48000, 44100):
                            try:
                                sd.check_output_settings(
                                    device=out_dev,
                                    samplerate=cand,
                                    channels=1,
                                    dtype="float32",
                                )
                                play_sr = cand
                                break
                            except Exception:  # noqa: BLE001 - try the next candidate
                                continue
                        self._output_open_uncertain = True
                        out = sd.OutputStream(
                            channels=1,
                            samplerate=play_sr,
                            dtype="float32",
                            device=out_dev,
                            latency="low",
                            callback=self._audio_cb,
                        )
                        self._output_open_uncertain = False
                        # PortAudio/ALSA creates the PipeWire stream in the
                        # constructor. Prove its *initial* target while it is
                        # still stopped; never activate then move a wrong route.
                        self._prepare_virtual_playback_route()
                        with self._out_lock:
                            self._out_stream = out
                        out.start()
                        self._authorize_virtual_playback_route()
                        self._play_sr = play_sr
                        self._playback_reference_resampler = (
                            _PlaybackReferenceResampler(
                                play_sr,
                                self.config.sample_rate,
                            )
                            if play_sr != self.config.sample_rate
                            else None
                        )
                        # Anti-imaging playback resampler for the producer write()
                        # path (worker thread). Built here so it always matches the
                        # FINAL play_sr (incl. reopens at a new rate); the linear
                        # far-ref tee in _audio_cb is unaffected. None when the
                        # device accepts the TTS rate (the common case).
                        self._play_resampler = (
                            AudioResampler(
                                self._tts_sr,
                                play_sr,
                                quality=self.config.resampler_quality,
                            )
                            if play_sr != self._tts_sr
                            else None
                        )
                        if play_sr == self._tts_sr:
                            log.info(
                                "playback opened at %d Hz on device %s (callback)",
                                play_sr,
                                out_dev if out_dev is not None else "default",
                            )
                        else:
                            log.info(
                                "playback opened at %d Hz on device %s (callback; "
                                "resampling from %d Hz TTS -- device rejects %d Hz)",
                                play_sr,
                                out_dev if out_dev is not None else "default",
                                self._tts_sr,
                                self._tts_sr,
                            )
                        # Allocate the FIFO once the FINAL play_sr is known (so it
                        # survives the 22050->44100 reopen). The producer write()
                        # resamples tts_sr->play_sr before pushing, so the FIFO and
                        # outdata are both play_sr. The audio callback may already
                        # be firing (zero-filling) before this assignment -- that's
                        # fine: it checks `self._fifo is None` and emits silence.
                        new_fifo = PlaybackFIFO(
                            int(self._play_sr * self._playback_fifo_sec_cur),
                            event_queue=self._receipt_events,
                        )
                        with self._out_lock:
                            self._fifo = new_fifo
                            self._out_stream = out
                    elif not out.active:
                        # Rare safety net: with the callback path a barge-in only
                        # flushes the FIFO (the stream stays open playing silence),
                        # so the stream is normally already active here. Restart it
                        # only if something stopped it.
                        if self._virtual_audio_binder is not None:
                            detail = (
                                "virtual playback stream became inactive; "
                                "restart is forbidden"
                            )
                            self._fail_virtual_route(detail)
                            raise RuntimeError(detail)
                        # A stopped native stream breaks the callback sample
                        # coordinate. Drop the retired reference and restart its
                        # rational phase exactly here, not on ordinary callbacks
                        # or silent/reply boundaries.
                        self._clear_playback_reference()
                        self._playback_reference_resampler = (
                            _PlaybackReferenceResampler(
                                self._play_sr,
                                self.config.sample_rate,
                            )
                            if self._play_sr != self.config.sample_rate
                            else None
                        )
                        out.start()
                    fifo_for_item = self._fifo
                    play_sr_for_item = int(self._play_sr)
                    tts_sr_for_item = int(self._tts_sr)
                    resampler_for_item = self._play_resampler
                    bind_rejection: Optional[PlaybackOutcome] = None
                    if ticket is not None:
                        with self._receipt_lock:
                            if (
                                ticket.terminal_queued
                                or ticket.terminal_sent
                                or self._playback_stopping.is_set()
                                or self._stop_speaking.is_set()
                                or self._speak_gen != my_gen
                                or not self._running.is_set()
                            ):
                                bind_rejection = PlaybackOutcome.INTERRUPTED
                            elif fifo_for_item is None:
                                bind_rejection = PlaybackOutcome.FAILED
                            elif not fifo_for_item.open_tag(ticket):
                                bind_rejection = PlaybackOutcome.FAILED
                            else:
                                ticket.fifo_bound = True
                                ticket.output_sample_rate = play_sr_for_item
                        if bind_rejection is not None:
                            self._queue_direct_receipt(ticket, bind_rejection)

                    if bind_rejection is None:
                        self._synthesize(text, write, my_gen, directives)
                        # Sentence end: emit the stateful resampler's FIR tail
                        # into the FIFO under the SAME ticket, so tracked
                        # receipts keep counting exactly round(n_in * ratio)
                        # output-domain samples and one sentence's tail can
                        # never bleed into the next. Skipped when barged /
                        # superseded (the reply-start reset drops the tail).
                        # (resampler_for_item is non-None only when the stream
                        # opened with play_sr != tts_sr, so no rate re-check.)
                        if (
                            resampler_for_item is not None
                            and fifo_for_item is not None
                            and not abort_write()
                        ):
                            tail = resampler_for_item.flush()
                            if tail.size:
                                fifo_for_item.write(
                                    tail,
                                    should_abort=abort_write,
                                    tag=ticket,
                                    playback_generation=playback_generation_for_item,
                                )
                        if ticket is not None and fifo_for_item is not None:
                            terminal_status = (
                                PlaybackOutcome.COMPLETED
                                if (
                                    self._running.is_set()
                                    and not self._stop_speaking.is_set()
                                    and self._speak_gen == my_gen
                                )
                                else PlaybackOutcome.INTERRUPTED
                            )
                            fifo_for_item.close_tag(ticket, terminal_status)
                    # (true barge-in-stop is stamped in stop_speaking() at the
                    # abort() instant -- the moment audio actually goes silent.)
                except BaseException:
                    output_failed = True
                    self._fail_output()
                    if ticket is not None and fifo_for_item is not None:
                        with self._receipt_lock:
                            fifo_for_item.interrupt_tags(PlaybackOutcome.FAILED)
                    else:
                        self._queue_direct_receipt(ticket, PlaybackOutcome.FAILED)
                    raise
                finally:
                    if on_done:
                        on_done()
                    # Only fall idle once the queue drains, so the capture loop
                    # doesn't flap ASR/barge-in on/off between adjacent sentences.
                    if not output_failed and self._play_q.empty():
                        # The reply's last sentence is fully produced: close the
                        # dry-gap window BEFORE the drain wait so the natural
                        # tail drain's zero-reads are never counted as gaps.
                        self._synth_active = False
                        # Wait for the FIFO to actually PLAY OUT before tearing
                        # down the echo refs: with the callback path the producer
                        # has handed the last samples to the FIFO but the audio
                        # thread is still draining them. Bounded by a deadline +
                        # broken by not-_running / _stop_speaking so a wedged or
                        # unplugged device can never hang the worker (mirrors the
                        # 1.0s join guards in stop()). A barge-in flush makes
                        # count()==0 immediately, so this returns at once then.
                        playback_drained = self._wait_for_playback_drain()
                        self._speaking.clear()
                        # Acoustic-artifact diagnostic (off the real-time thread):
                        # if the FIFO underran during this reply the listener heard
                        # gaps/static. Surface it so a glitchy reply is visible in
                        # the bundle instead of silently zero-filled.
                        _ur = self._underrun_blocks - self._underrun_at_reply_start
                        if _ur > 2:
                            log.warning(
                                "playback underran %d blocks this reply -- TTS synth not "
                                "keeping the output buffer full (CPU contention from the "
                                "ASR/second-pass worker?); raises buzzy/glitchy artifacts",
                                _ur,
                            )
                            self._cb.on_metric("playback_underrun")
                        _native_ur = (
                            self._native_output_underflow_blocks
                            - self._native_output_underflow_at_reply_start
                        )
                        if _native_ur > 0:
                            log.warning(
                                "playback native output underflowed %d callbacks this "
                                "reply -- the output device/route missed its callback "
                                "deadline (distinct from TTS FIFO starvation)",
                                _native_ur,
                            )
                            self._cb.on_metric("playback_native_output_underflow")
                        # Inter-sentence dry gaps: fully-empty blocks while a later
                        # sentence was still being synthesized -- audible dead air
                        # the underrun counter above cannot see (whole-clip leveler
                        # synth pays full-clip latency per sentence). Same >2-block
                        # noise floor as the underrun warning.
                        _dg = self._drygap_blocks - self._drygap_at_reply_start
                        if _dg > 2:
                            log.warning(
                                "playback dry-gapped %d blocks this reply -- the FIFO "
                                "fully emptied between sentences while synthesis was "
                                "still producing (whole-clip synth or CPU contention "
                                "outpaced playback); the listener heard dead air",
                                _dg,
                            )
                            self._cb.on_metric("playback_dry_gap")
                        # Fix 5b: self-size the FIFO lead from THIS reply's partial
                        # underrun and dry-gap counts -- grow when either says it
                        # starved, slow-decay toward the seed
                        # when clean. Recreated HERE only: the queue is empty and the
                        # drain wait above completed, so the old FIFO is spent and the
                        # audio callback (which snapshots self._fifo then zero-fills an
                        # empty one) is safe across the swap. Takes effect next reply.
                        seed = float(self.config.playback_fifo_sec)
                        prev = self._playback_fifo_sec_cur
                        self._playback_fifo_sec_cur = self._next_fifo_sec(
                            prev, _ur, _dg, seed
                        )
                        if (
                            playback_drained
                            and abs(self._playback_fifo_sec_cur - prev) > 1e-3
                            and self._play_sr > 0
                        ):
                            self._fifo = PlaybackFIFO(
                                int(self._play_sr * self._playback_fifo_sec_cur),
                                event_queue=self._receipt_events,
                            )
                            log.info(
                                "playback FIFO lead -> %.2fs (seed %.2fs, underran "
                                "%d, dry-gapped %d)",
                                self._playback_fifo_sec_cur,
                                seed,
                                _ur,
                                _dg,
                            )
                        self._playback_level = 0.0  # nothing playing -> no echo ref
                        self._last_playback_at = 0.0
                        self._last_speaking_end = (
                            time.monotonic()
                        )  # arm the L2 refractory
                        if self._echo_coherence is not None:
                            self._echo_coherence.reset()  # drop the stale reference
                        if self._dtd is not None:
                            # Run boundary, NOT a full reset: the learned echo charts
                            # persist across replies (2026-06-10 contamination fix --
                            # the per-reply re-warm-up seeded on the user talking at
                            # reply onset). Only the candidate run clears.
                            self._dtd.new_run()
                        # Drop the far-end reference + reset the canceller so a
                        # cut-off sentence's stale tail isn't subtracted from the
                        # next near-end block once playback resumes.
                        self._clear_playback_reference()
                        if self._aec is not None:
                            self._aec.reset()
                        if self._aec_asr is not None:
                            self._aec_asr.reset()
                        # Hand the output device back when asked (so a co-located
                        # process -- e.g. the acoustic test's synthetic user -- can
                        # open it for its turn). Flush the FIFO + drop the shared
                        # handle under the lock FIRST so a concurrent stop_speaking()
                        # can't flush a stream we're closing; stop()/close() (NOT
                        # abort) joins the callback so none fires post-close. Clear
                        # _fifo so the next utterance re-allocates a clean one.
                        if self.config.release_output_when_idle and out is not None:
                            if self._fifo is not None:
                                self._fifo.flush()
                            self._output_quarantine = True
                            self._speaking.set()
                            with self._out_lock:
                                self._out_stream = None
                            if not self._close_output_exact(out):
                                self._fail_output()
                                raise RuntimeError("output cleanup remains uncertain")
                            self._output_quarantine = False
                            self._speaking.clear()
                            out = None
                            self._fifo = None
                            # The next open may negotiate a different play_sr;
                            # never reuse either resampler/sample clock bound to
                            # the old native output domain.
                            self._play_resampler = None
                            self._playback_reference_resampler = None
                        self._cb.on_speech_end()
        except BaseException:
            if self._virtual_audio_binder is not None:
                self._fail_virtual_route("virtual playback worker failed closed")
            log.error("playback worker failed; output unavailable")
            output_failed = True
            self._fail_output()
            with self._receipt_lock:
                self._drain_play_q()
                fifo = self._fifo
                if fifo is not None:
                    fifo.interrupt_tags(PlaybackOutcome.FAILED)
                self._terminalize_unbound_receipts(
                    claimed_outcome=PlaybackOutcome.FAILED
                )
        finally:
            if (
                not output_failed and self._running.is_set()
                and not self._playback_stopping.is_set()
                and self._output_state is OutputState.READY
            ):
                output_failed = True
                self._fail_output()
            # `_running` is shared with capture recovery/fatal state. The loop
            # can therefore end without raising here while tracked audio is
            # still queued. Terminalize that ownership before dropping the FIFO
            # pointer; explicit engine stop is an interruption, while an
            # independent capture/playback liveness loss is a sink failure.
            exit_outcome = (
                PlaybackOutcome.INTERRUPTED
                if self._playback_stopping.is_set()
                else PlaybackOutcome.FAILED
            )
            with self._receipt_lock:
                if not output_failed:
                    self._drain_play_q()
                fifo = self._fifo
                if fifo is not None:
                    fifo.interrupt_tags(exit_outcome)
                self._terminalize_unbound_receipts(claimed_outcome=exit_outcome)
            # Drop the shared handle before teardown so a concurrent
            # stop_speaking() can't flush a stream we're closing. Clear the FIFO
            # too so a never-restarted loop holds no playback buffer. stop()/
            # close() (NOT abort) joins the callback before close.
            if not self._capture_resource_hold.is_set():
                with self._out_lock:
                    # stop() may already have atomically claimed this exact
                    # stream.  Only the owner still published in shared state
                    # may close it here, otherwise both threads can race a
                    # native stop/close on the same PortAudio handle.
                    claimed_out = out if self._out_stream is out else None
                    if claimed_out is not None:
                        self._out_stream = None
                        self._fifo = None
                clean = True
                if claimed_out is not None:
                    clean = self._close_output_exact(claimed_out)
                elif out is not None:
                    if self._virtual_audio_binder is None:
                        # A concurrent stop may have claimed the shared handle
                        # before publishing its closer. The exact local identity
                        # joins/creates that same owner, never a second close.
                        clean = self._close_output_exact(out)
                    else:
                        owner = self._output_cleanup
                        clean = bool(owner is not None and owner.stream is out and owner.snapshot().closed)
                if output_failed:
                    self._finish_output_failure(clean)
            elif out is not None:
                # stop() sets the hold before clearing _running, so seeing it
                # here is ordinary coordinated teardown.  stop() emits ERROR
                # only if the capture/playback owner genuinely remains active
                # after its bounded joins.
                log.debug(
                    "deferring output stream teardown while capture resources are held"
                )

    def _wait_for_playback_drain(self, timeout_sec: Optional[float] = None) -> bool:
        """Wait for queued playback to drain before reopening ASR.

        Returns True when no queued FIFO audio remains. If the output callback stalls
        past the adaptive deadline while the session is otherwise healthy, fail and
        flush the unplayed tail before ``_speaking`` clears; otherwise that tail can
        play after ASR reopens and be transcribed as a user final. A deliberate cut
        gets only the much shorter de-click-fade grace and retains interruption status.
        """
        fifo = self._fifo
        if fifo is None:
            return True
        deliberate_stop = self._stop_speaking.is_set()
        if timeout_sec is None:
            timeout_sec = (
                max(0.05, self.config.barge_fade_ms / 1000.0 + 0.05)
                if deliberate_stop
                else self._playback_fifo_sec_cur + 0.5
            )
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        while (
            fifo is not None
            and fifo.count() > 0
            and self._running.is_set()
            and (deliberate_stop or not self._stop_speaking.is_set())
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
            fifo = self._fifo
        if fifo is None or fifo.count() <= 0:
            return True
        if deliberate_stop:
            # The callback stalled before consuming the retained de-click fade.
            # Hard-drop only what remains after the bounded grace so a cut can
            # never leave an accepted receipt pending forever.
            fifo.interrupt_tags(PlaybackOutcome.INTERRUPTED)
            return False
        if self._running.is_set() and not self._stop_speaking.is_set():
            remaining = fifo.count()
            fifo.interrupt_tags(PlaybackOutcome.FAILED)
            log.warning(
                "playback FIFO did not drain before idle deadline; flushed %d queued "
                "samples before reopening ASR",
                remaining,
            )
            try:
                self._cb.on_metric("playback_drain_timeout")
            except Exception:  # noqa: BLE001 - metric is best-effort
                pass
        return False

    @staticmethod
    def _next_fifo_sec(prev: float, ur: int, drygap: int, seed: float) -> float:
        """Self-size playback lead from one reply's starvation counts (fix 5b).

        Grow (multiplicatively, fast converge) when the reply STARVED: more than
        two partial-read underruns or more than two fully-empty dry-gap callbacks.
        One or two partial reads remain the benign end-of-utterance straddle.
        Slow-decay toward the ``seed`` floor only when neither starvation signal
        fired, bounded by the ``_FIFO_SEC_MAX`` UX-latency ceiling. Pure + static
        so the control law is unit-tested without driving the audio loop. No
        per-machine operating value: the operating depth is derived from this
        box's observed playback starvation."""
        if ur > 2 or drygap > 2:
            return min(_FIFO_SEC_MAX, prev * _FIFO_GROW)
        if prev > seed:
            return max(seed, prev * _FIFO_DECAY)
        return prev

    def _dc_block(self, samples, sr: int):
        """DC-block a synth chunk/clip with the long-lived one-pole high-pass.

        Applied FIRST in both synth paths so declick/leveler/normalize and every
        level/peak metric see the DC-free signal. The single instance is built
        lazily at the output rate and reused across chunks + sentences (state
        continuity), rebuilt only if the rate changes. No-op when disabled or the
        rate is unusable (DCBlocker returns the input unchanged)."""
        if not self.config.tts_dc_block:
            return samples
        # getattr default: markup/barge fixtures build the engine bypassing
        # __init__, so the handle may be unset on the first call.
        blk = getattr(self, "_tts_dc_blocker", None)
        if blk is None or getattr(self, "_tts_dc_sr", 0) != int(sr):
            blk = DCBlocker(int(sr), self.config.tts_dc_block_hz)
            self._tts_dc_blocker = blk
            self._tts_dc_sr = int(sr)
        return blk.process(samples)

    def _synthesize(
        self,
        text: str,
        write: Callable[[object], None],
        gen: Optional[int] = None,
        directives: Optional[dict] = None,
    ) -> None:
        """Synthesize ``text``, handing callback chunks to ``write`` when the
        model makes them available. This API does not guarantee within-sentence
        generation; current batch voices can deliver only after full synthesis.
        A conclusively callback-less API uses the finished-waveform path without
        entering generation twice. Once generation starts, all errors propagate.

        ``gen`` is the per-utterance generation (rc-3): when set, synthesis stops
        if a barge bumps :attr:`_speak_gen` past it, even if the worker's
        clear-vs-set ordering momentarily wiped ``_stop_speaking``. ``None``
        (direct callers/tests) keeps the legacy ``_stop_speaking``-only check."""
        import numpy as np

        def retired() -> bool:
            return self._stop_speaking.is_set() or (
                gen is not None and self._speak_gen != gen
            )

        if retired():
            return
        tts = self._tts
        if self.config.tts_markup:
            parsed_text, parsed_directives = parse_tts_markup(
                text,
                voices=self.config.tts_speaker_voices.keys(),
                emotions=self.config.tts_emotion_speed_map.keys(),
            )
            if parsed_text != text:
                text = parsed_text
                if not text:
                    return
            if parsed_directives:
                merged_directives = dict(parsed_directives)
                if directives:
                    merged_directives.update(directives)
                directives = merged_directives
        sid = self.config.tts_speaker_id
        speed = self.config.tts_speed
        # Opt-in expressive markup: map this utterance's parsed directives to a
        # per-sentence (sid, speed). Fail-soft + clamped (resolve_tts_params);
        # ``directives`` is None on the default path -> defaults unchanged.
        if directives:
            sid, speed = resolve_tts_params(
                directives,
                default_sid=self.config.tts_speaker_id,
                default_speed=self.config.tts_speed,
                voice_map=self.config.tts_speaker_voices,
                emotion_speed_map=self.config.tts_emotion_speed_map,
                num_speakers=int(getattr(tts, "num_speakers", 0) or 0),
                speed_min=self.config.tts_speed_min,
                speed_max=self.config.tts_speed_max,
                lock_speaker_id=self.config.tts_lock_speaker_id,
            )
        target_rms = self.config.tts_target_rms
        leveler_on = self.config.tts_output_leveler
        lowpass_hz = self.config.tts_output_lowpass_hz
        try:
            stream_sr = int(getattr(tts, "sample_rate", 0) or self._tts_sr or 22050)
        except (TypeError, ValueError):
            stream_sr = 22050
        # Serialize entered native generation (including its callbacks) with
        # startup warm; cancellation never lends the lock to a successor early.
        with self._tts_lock:
            # A stop may win while warm/another owner held the native model.
            # Never spend a new native render on an already retired generation.
            if retired():
                return
            # Read the warm seed only after acquiring the model lock. A startup
            # warm may have established it while this first reply waited here;
            # sampling before the lock would retain stale None and redundantly
            # force another whole-clip render.
            carried_gain = getattr(self, "_tts_normalize_gain", None)
            signature_cache = getattr(self, "_tts_callback_signature", None)
            model_id = id(tts)
            cached_support = (
                signature_cache[1]
                if signature_cache is not None and signature_cache[0] == model_id
                else None
            )
            # A rebuilt model must not inherit an old model's capability, even
            # if an obsolete preflight publishes after the build's reset. Only
            # primitive identity/support values are retained; no model/method.
            callback_capable = (
                self._tts_can_stream
                if signature_cache is None
                else cached_support is not False
            )
            streaming_candidate = bool(
                callback_capable
                and not leveler_on
                and (
                    target_rms <= 0.0 or (target_rms > 0.0 and carried_gain is not None)
                )
            )
            if streaming_candidate and cached_support is None:
                supported = not _tts_generate_rejects_callback(tts.generate)
                self._tts_callback_signature = (model_id, supported)
                self._tts_can_stream = supported
                streaming_candidate = supported
            log.info(
                "tts resolved: %s",
                json.dumps(
                    {
                        "text": text,
                        "sid": sid,
                        "speed": round(float(speed), 4),
                        "directives": directives or {},
                        "sample_rate": stream_sr,
                        "streaming_candidate": streaming_candidate,
                        "lowpass_hz": round(float(lowpass_hz), 1),
                        "target_rms": round(float(target_rms), 4),
                        "leveler": bool(leveler_on),
                        "declick": bool(self.config.tts_declick),
                    },
                    sort_keys=True,
                    ensure_ascii=True,
                    default=str,
                ),
            )
            # Callback delivery path (chunk timing remains model-dependent).
            # The output_leveler still owns a whole-clip AGC2-style
            # stage and stays non-streaming. normalize_rms can stream after the
            # first target_rms>0 sentence seeds _tts_normalize_gain; lowpass_hz can
            # stream through a fresh per-utterance IIR filter. The filter is not
            # carried across sentence boundaries so one sentence's tail cannot
            # color the onset of the next sentence.
            _norm_gain = (
                float(carried_gain)
                if target_rms > 0.0 and carried_gain is not None
                else None
            )
            if streaming_candidate:
                _lowpass = StreamingLowpass(stream_sr, lowpass_hz)
                _raw_sumsq = 0.0
                _raw_count = 0
                # Cheap running accumulators for the post-DSP "tts audio quality"
                # summary below -- scalar-only (no spectral metrics): a per-chunk
                # FFT would need Welch-style aggregation across non-uniform chunk
                # sizes, and buffering the whole clip just to measure it would
                # add storage to the callback path. Actual first-chunk timing is
                # model-dependent. The whole-clip path below logs the
                # full metric set (incl. hf_ratio/spectral_flatness) instead.
                _q_sum = 0.0
                _q_sumsq = 0.0
                _q_peak = 0.0
                _q_clip = 0
                _q_n = 0

                def on_chunk(samples, *_progress) -> int:
                    nonlocal \
                        _raw_sumsq, \
                        _raw_count, \
                        _q_sum, \
                        _q_sumsq, \
                        _q_peak, \
                        _q_clip, \
                        _q_n
                    if retired():
                        return 0
                    raw = np.asarray(samples, dtype="float32").reshape(-1)
                    # DC-block FIRST so the raw-RMS/peak/dc metrics + normalize all
                    # see a centred signal (state carries across chunks + sentences).
                    raw = self._dc_block(raw, stream_sr)
                    if retired():
                        return 0
                    blk = raw
                    if _norm_gain is not None:
                        if raw.size:
                            raw64 = raw.astype("float64")
                            _raw_sumsq += float(np.dot(raw64, raw64))
                            _raw_count += int(raw.size)
                        blk = np.asarray(
                            apply_gain_soft_limit(raw, _norm_gain),
                            dtype="float32",
                        ).reshape(-1)
                    if self.config.tts_declick:  # repair VITS impulse spikes
                        blk = np.asarray(
                            declick(blk, threshold=self.config.tts_declick_threshold),
                            dtype="float32",
                        ).reshape(-1)
                    if _lowpass.enabled:
                        blk = np.asarray(
                            _lowpass.process(blk), dtype="float32"
                        ).reshape(-1)
                        # A causal filter can overshoot after upstream limiting; keep
                        # the actual PortAudio feed finite and inside float full-scale.
                        blk = np.nan_to_num(blk, nan=0.0, posinf=0.0, neginf=0.0)
                        np.clip(blk, -1.0, 1.0, out=blk)
                    if blk.size:
                        blk64 = blk.astype("float64")
                        _q_sum += float(np.sum(blk64))
                        _q_sumsq += float(np.dot(blk64, blk64))
                        _q_peak = max(_q_peak, float(np.max(np.abs(blk64))))
                        _q_clip += int(np.count_nonzero(np.abs(blk64) >= 0.99))
                        _q_n += int(blk64.size)
                    if retired():
                        return 0
                    write(blk)
                    return 0 if retired() else 1

                if retired():
                    return
                tts.generate(text, sid=sid, speed=speed, callback=on_chunk)
                # Cancellation does not release this lock while native generate
                # is entered. Only its true return reaches this checkpoint.
                if retired():
                    return
                if _norm_gain is not None and _raw_count > 0:
                    r = math.sqrt(_raw_sumsq / float(_raw_count))
                    if r > 1e-6:
                        self._tts_normalize_gain = min(float(target_rms) / r, 20.0)
                if _q_n > 0:
                    log.info(
                        "tts audio quality: %s",
                        json.dumps(
                            {
                                "mode": "streaming",
                                "rms": round(math.sqrt(_q_sumsq / _q_n), 5),
                                "peak": round(_q_peak, 5),
                                "clip_pct": round(100.0 * _q_clip / _q_n, 3),
                                "dc_offset": round(_q_sum / _q_n, 6),
                                "hf_ratio": None,
                                "spectral_flatness": None,
                                "n_samples": _q_n,
                            },
                            sort_keys=True,
                            ensure_ascii=True,
                            default=str,
                        ),
                    )
                return

            if retired():
                return
            audio = tts.generate(text, sid=sid, speed=speed)
        # Batch models may ignore cancellation until their native call returns.
        # Do not then copy/filter/measure their already retired waveform.
        if retired():
            return
        samples = np.asarray(audio.samples, dtype="float32").reshape(-1)
        sr = int(getattr(audio, "sample_rate", 0)) or 22050
        # DC-block FIRST (before declick/leveler/normalize + their level metrics).
        if retired():
            return
        samples = self._dc_block(samples, sr)
        if retired():
            return
        if leveler_on:
            # OUTPUT LEVELER path: declick FIRST (so the limiter's true-peak
            # estimate is not driven by a VITS impulse spike declick would have
            # removed), THEN the fused perceptual-loudness + true-peak limiter
            # OWNS loudness + peak (normalize_rms is SKIPPED -- its linear-RMS
            # target would fight the perceptual target). The applied gain is
            # carried across sentences (self._tts_level_gain_db) so loudness slews
            # smoothly across a multi-sentence reply.
            if self.config.tts_declick:  # repair VITS impulse spikes first
                samples = np.asarray(
                    declick(samples, threshold=self.config.tts_declick_threshold),
                    dtype="float32",
                ).reshape(-1)
            if retired():
                return
            samples, next_level_gain_db = output_leveler(
                samples,
                target_dbfs=self.config.tts_loudness_target_dbfs,
                true_peak_dbtp=self.config.tts_true_peak_dbtp,
                sr=sr,
                prev_gain_db=self._tts_level_gain_db,
                max_slew_db_per_s=self.config.tts_loudness_slew_db_per_s,
            )
            if retired():
                return
            self._tts_level_gain_db = next_level_gain_db
            samples = np.asarray(samples, dtype="float32").reshape(-1)
        else:
            # Legacy whole-clip path: normalize_rms needs the full clip's RMS.
            # Capture the raw (pre-gain) RMS so we can carry the applied gain to
            # subsequent sentences -- enabling the streaming path above from
            # sentence 2 onward (feed-forward with this session's established level).
            raw_rms = rms_of(samples) if target_rms > 0.0 else 0.0
            samples = np.asarray(
                normalize_rms(samples, target_rms), dtype="float32"
            ).reshape(-1)
            if retired():
                return
            if target_rms > 0.0 and raw_rms > 1e-6:
                # Store the actual linear gain applied; subsequent sentences can
                # use the streaming path with this as their feed-forward seed.
                self._tts_normalize_gain = min(float(target_rms) / raw_rms, 20.0)
            if self.config.tts_declick:  # repair VITS impulse spikes
                samples = np.asarray(
                    declick(samples, threshold=self.config.tts_declick_threshold),
                    dtype="float32",
                ).reshape(-1)
        # HF roll-off (final stage, after loudness): tame a bright voice's highs so
        # they don't overdrive a small/cheap open speaker into a buzzy rasp. Whole-
        # clip fallback uses the zero-phase FFT filter; the streaming callback path
        # above uses StreamingLowpass chunk-by-chunk.
        if lowpass_hz > 0.0:
            samples = np.asarray(
                lowpass_soft(
                    samples,
                    sr,
                    lowpass_hz,
                    width_hz=self.config.tts_output_lowpass_width_hz,
                ),
                dtype="float32",
            ).reshape(-1)
            # The FFT low-pass is linear and can overshoot the leveler's ceiling.
            # Keep the final playback buffer finite and inside float full-scale.
            samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
            np.clip(samples, -1.0, 1.0, out=samples)
        if retired():
            return
        # Final-signal quality snapshot -- the EXACT samples about to reach the
        # FIFO/speaker, at the TTS's native rate (see audio_quality_metrics'
        # docstring for why this is more trustworthy than the .ref.wav AEC tap).
        log.info(
            "tts audio quality: %s",
            json.dumps(
                {"mode": "whole_clip", **audio_quality_metrics(samples, sr)},
                sort_keys=True,
                ensure_ascii=True,
                default=str,
            ),
        )
        chunk = max(1, int(sr * 0.1))
        for i in range(0, len(samples), chunk):
            if retired():
                break
            write(samples[i : i + chunk])

    def _dtd_residual_level(self, samples, mic_raw) -> float:
        """RMS of the signal the DTD's *residual* feature (and its floor gate)
        should read for this block.

        A LINEAR echo canceller (nlms/dtln, or headphones with no echo) removes
        only the far-end reference it has -- it CANNOT cancel the near-end USER
        (the user is not in the reference), so the user's voice lands in the
        post-AEC residual, which is therefore the strongest barge feature (DTD
        weight 1.0). The always-on WebRTC APM, however, ALSO runs ML noise
        suppression on every block (``_apm_owns_ns``); during double-talk that NS
        attenuates the near-end user in the residual, so the residual goes BLIND
        to a real talk-over -- the documented open-speaker "user had to scream /
        0 fired" miss (``_apm_owns_ns`` profiles: e.g. ``open_speaker``). The RAW
        pre-AEC/pre-NS mic still carries the user, so under ``_apm_owns_ns`` the
        residual feature is read from ``mic_raw`` instead of the suppressed
        ``samples`` (and the caller pairs it with the raw-mic floor,
        ``_raw_playback_floor_rms``). Non-APM paths are byte-identical
        (``_apm_owns_ns`` is False). MUST be the single source of truth shared by
        the gate (``_looks_like_user``) and the echo-learning tap
        (``observe_echo`` in the capture loop), so the chart the DTD calibrates
        and the value it scores against it always come from the SAME signal --
        otherwise a chart learned on the near-silent post-NS floor would make the
        raw-mic level a z-outlier and self-interrupt on echo-only.

        NOTE: DTLN is NOT linear -- it is a spectral-MASKING canceller that, like
        the APM's NS, attenuates the near-end user during double-talk (live proof:
        run-20260704-143112 z_resid pinned at 0 on a loud talk-over -> D capped
        ~1.5 < K, barge never fired). So ``_resid_blind`` covers DTLN + APM-NS, not
        just ``_apm_owns_ns``; only a genuinely linear canceller (nlms/headphones)
        leaves the user in the residual and reads ``samples``."""
        return rms(mic_raw) if getattr(self, "_resid_blind", False) else rms(samples)

    def _looks_like_user(
        self,
        samples,
        mic_raw=None,
        *,
        playback_level: Optional[float] = None,
    ) -> bool:
        # Is playback-time mic voice a genuine barge-in (vs the assistant's own TTS
        # echo)? IDENTITY-FREE: speaker/user detection is a SEPARATE feature used
        # only to gate FINALS (``_should_act_on_final``); the interrupt must never
        # depend on it (the enrolled embedder is unreliable -- measured 2026-06-01
        # it scored the user's OWN voice ~0.15 -- and the brief is "no user
        # detection in the interrupt").
        #
        # ARCHITECTURE (2026-06-07 redesign -- see the barge-in audit). The PRIMARY
        # trigger is scale-invariant reference COHERENCE on the RAW pre-AEC mic
        # (``mic_raw``): "does the mic contain sound the played reference can't
        # explain?" The user adds such sound; the assistant's own echo does not.
        # Coherence is volume-INDEPENDENT and structurally rejects the echo, so it
        # has the clean operating point a residual LEVEL gate can never have on an
        # open NONLINEAR speaker (where post-AEC residual echo spikes overlap real-
        # voice levels -- no threshold both ignores echo and catches a talk-over).
        # It MUST see the RAW mic: AEC removes the very correlation coherence keys
        # on, so feeding it the post-AEC residual made it misread cancelled echo as
        # "user" (the old self-interrupt; that is why coherence was wrongly thought
        # to "conflict with AEC"). The in-detector ``confirm_frames`` hysteresis +
        # the self-calibrating control chart reject one-off nonlinear-echo spikes.
        #   decide() -> True  : user barge        -> fire
        #            -> False : echo-only         -> reject
        #            -> None  : no reference yet / TTS silence -> fall through to the
        #                       level-gate FALLBACK below (never worse than before).
        # The level gates (residual-floor / ambient / output-margin) are retained
        # ONLY as that fallback, for the moments coherence cannot decide. The barge
        # gate does NOT re-align the AEC reference from coherence's delay estimate:
        # on a nonlinear speaker that peak is noisy and re-aligning every block
        # destabilises the canceller. The reference stays at the current AEC
        # operating delay; AecDelayCalibrator alone may replace its configured seed.
        if mic_raw is None:
            mic_raw = samples  # single-arg callers (legacy/tests): no separate raw tee
        # DEVICE-ADAPTIVE PRIMARY (open speaker, AEC on): the fused z-score DTD.
        # No fixed margin -- each feature (raw-mic energy, post-AEC residual energy,
        # coherence incoherent-fraction) is a self-calibrated outlier from THIS
        # device's echo-only chart, and a real talk-over is the JOINT outlier whose
        # summed z-scores cross the dimensionless threshold K. This escapes BOTH the
        # self-interrupt (coherence alone overlaps voice on a nonlinear speaker) AND
        # the scream-to-stop (a fixed dB over a loud echo) failure modes that the
        # prior single-feature gates hit live. The coherence detector still runs --
        # but only to PRODUCE the incoherent-fraction feature, not to decide. See
        # core/engines/_dtd.py.
        if self._dtd is not None:
            det = self._echo_coherence
            coh_verdict = None
            incoh = 0.0
            if det is not None:
                coh_verdict = det.decide(mic_raw)
                incoh = float(det.last_incoherent_fraction)
            # Which signal carries the user for the DTD's "residual" feature + its
            # floor gate. A linear AEC (nlms/dtln, or headphones with no echo)
            # leaves the near-end user IN the post-AEC residual; the always-on APM
            # additionally runs ML noise suppression on EVERY block
            # (``_apm_owns_ns``) and attenuates the user there, so under APM the
            # residual goes BLIND to a real talk-over -- read the raw pre-NS mic +
            # its floor instead. See ``_dtd_residual_level``. (Non-APM paths are
            # byte-identical: ``_apm_owns_ns`` is False.)
            resid_rms = self._dtd_residual_level(samples, mic_raw)
            resid_floor = (
                self._raw_playback_floor_rms
                if getattr(self, "_resid_blind", False)
                else self._playback_floor_rms
            )
            fired = self._dtd.decide(
                raw_rms=rms(mic_raw),
                resid_rms=resid_rms,
                incoherent_fraction=incoh,
            )
            # Coherence echo veto (2026-06-27 self-interrupt fix). DTD's shipped
            # weights currently ignore coherence (w_coh=0.0), so a DTLN residual
            # spike from nonlinear laptop-speaker echo can cross K even when the
            # reference-coherence detector explicitly classified the frame as
            # echo-only. Honor that explicit False only as a veto: True and None
            # keep the prior DTD behavior, so a real coherence-confirmed talk-over
            # still cuts and no-reference moments still fall back to the DTD.
            # Coherence echo veto: honor an explicit echo-only verdict as a veto.
            # (Reverted 2026-07-04: disabling it under _resid_blind removed the only
            # echo guard on the raw-mic path and caused the APM self-interrupt --
            # the raw-mic DTD collapses to a loudness gate that fires on the
            # assistant's own loud narration syllables. See the permanent-plan doc.)
            coh_veto = bool(
                fired
                and getattr(self.config, "dtd_coherence_echo_veto", True)
                and coh_verdict is False
            )

            # Residual-floor gate (2026-06-10 self-interrupt fix). On a starved mic
            # the z-scores BLOAT against a near-silent warmup baseline, so a 2-fire
            # reply-onset echo burst can fire the DTD even though the absolute
            # residual barely lifts off the echo floor (run-20260609-234435: echo
            # fires at resid 0.0008-0.0018). A genuine talk-over stands clearly
            # above the LEARNED residual echo floor (run-20260609-203236: resid
            # 0.0024-0.0128). Require the post-AEC residual to clear
            # dtd_residual_floor_margin_db above the floor before a DTD fire counts
            # -- RELATIVE to the per-reply-learned floor, never a fixed energy. The
            # floor is re-bootstrapped each reply (speaking-START reset) so it is the
            # CURRENT reply's echo level, not a stale prior one. Fail-open until the
            # floor is learned (cold start) and when the margin is 0 (disabled), so
            # an echo-free / non-AEC setup is unchanged.
            floored = fired and not coh_veto
            if (
                floored
                and self.config.dtd_residual_floor_margin_db > 0.0
                and resid_floor > 0.0
                and not loudness_admits(
                    resid_rms,
                    resid_floor,
                    margin_db=self.config.dtd_residual_floor_margin_db,
                )
            ):
                floored = False  # DTD said barge, but the residual is at the echo floor
            # Log EVERY evaluation (not just fires) so a run bundle shows the full D
            # distribution -- echo-only D vs talk-over D -- to calibrate K per device.
            # ``gated`` reflects the post-floor verdict the caller acts on.
            ref_delay_ms = (
                1000.0
                * float(getattr(self, "_aec_ref_delay", 0))
                / max(1, int(self.config.sample_rate))
            )
            log.debug(
                "dtd: D=%.2f K=%.1f fired=%s gated=%s (z_raw=%.2f z_resid=%.2f z_coh=%.2f) "
                "raw=%.4f resid=%.4f incoh=%.2f resid_floor=%.4f consec=%d "
                "coh=%s coh_veto=%s ref_delay=%.0fms",
                self._dtd.last_D,
                self._dtd.k,
                fired,
                floored,
                self._dtd.last_z_raw,
                self._dtd.last_z_resid,
                self._dtd.last_z_coh,
                rms(mic_raw),
                resid_rms,
                incoh,
                resid_floor,
                self._dtd.last_consec,
                coh_verdict,
                coh_veto,
                ref_delay_ms,
            )
            return floored
        det = self._echo_coherence
        if det is not None:
            verdict = det.decide(mic_raw)
            if verdict is False:
                return False  # coherence is confident this is echo-only
            if verdict is True:
                # Coherence says "user" -- but on an OPEN speaker the nonlinear echo
                # can FOOL coherence: its raw-mic incoherent fraction overlaps a real
                # voice (measured on the ALC285: echo p50~0.88, p95~0.98, NEGATIVE
                # safety headroom -> intermittent self-interrupt). Confirm with an
                # ORTHOGONAL ENERGY signal -- but on the RAW pre-AEC mic, NOT the
                # post-AEC residual: DTLN suppresses the near-end (user) voice during
                # double-talk, so the residual barely rises on a real talk-over and
                # the gate rejected EVERY barge (live: 0 fired / 7 rejected, user had
                # to scream). On the raw mic the echo-only level is a steady floor and
                # a talk-over genuinely adds the user's energy on top, so the +Nd B
                # elevation the gate looks for actually exists there. Echo = incoherent
                # but no raw elevation -> rejected; user = incoherent AND raw-loud ->
                # fires. (AEC off -- headphones, no echo -- coherence alone fires;
                # raw floor not learned yet -> coherence alone.)
                if (
                    self._aec is not None
                    and self.config.barge_in_residual_margin_db > 0.0
                    and self._raw_playback_floor_rms > 0.0
                    and not loudness_admits(
                        rms(mic_raw),
                        self._raw_playback_floor_rms,
                        margin_db=self.config.barge_in_residual_margin_db,
                    )
                ):
                    return False  # coherence said user, but the RAW mic is at the echo floor
                log.debug(
                    "coherence barge: incoherent=%.2f baseline=%.2f eff_margin=%.2f "
                    "delay=%.0fms consec=%d raw=%.4f raw_floor=%.4f residual=%.4f",
                    det.last_incoherent_fraction,
                    det.last_baseline,
                    det.last_effective_margin,
                    det.last_delay_ms,
                    det.last_consec,
                    rms(mic_raw),
                    self._raw_playback_floor_rms,
                    rms(samples),
                )
                return True
            # verdict is None -> coherence abstains (no reference yet / TTS silence);
            # fall through to the level-gate fallback so behaviour is never worse.

        # FALLBACK 1 -- AEC on, auto-calibrated residual FLOOR. With the echo
        # cancelled the residual during echo-only sits at _playback_floor_rms
        # (learned online during playback; freeze-on-burst -> adapts to speaker
        # volume + room noise); a real barge stands barge_in_residual_margin_db
        # ABOVE it. Fails closed until the floor is learned (no warmup self-fire).
        if self._aec is not None and self.config.barge_in_residual_margin_db > 0.0:
            if self._playback_floor_rms <= 0.0:
                return False
            return loudness_admits(
                rms(samples),
                self._playback_floor_rms,
                margin_db=self.config.barge_in_residual_margin_db,
            )
        # FALLBACK 2 -- AEC on, ambient-floor loudness gate (residual vs the quiet
        # floor the capture loop maintains when input_loudness_margin_db > 0).
        if self._aec is not None and self._input_loudness_margin_db > 0.0:
            return loudness_admits(
                rms(samples),
                self._ambient_rms,
                margin_db=self._input_loudness_margin_db,
            )
        # FALLBACK 3 -- no AEC (the echo is still in `samples`): the playback-
        # relative output-margin gate. With AEC the smaller aec_relaxed_margin_db.
        margin_db = (
            self.config.aec_relaxed_margin_db
            if self._aec is not None
            else self.config.barge_in_output_margin_db
        )
        if margin_db > 0.0:
            return passes_output_margin(
                rms(samples),
                (self._playback_level if playback_level is None else playback_level),
                margin_db=margin_db,
            )
        # No discriminator configured -> fail open (any playback-time voice is a
        # barge). Identity is intentionally NOT consulted here: it gates FINALS.
        return True

    def _note_playback_level(self, samples) -> None:
        """Update the EWMA of the level we're currently playing.

        Called from the playback thread per chunk; read lock-free by the
        capture thread as the echo reference for the unenrolled barge-in
        gate. The EWMA smooths over silent gaps between phonemes so a brief
        trough doesn't momentarily open the gate to the assistant's own tail."""
        level = rms(samples)
        prev = self._playback_level
        # Fast attack (track loud output quickly), slow-ish release.
        alpha = 0.5 if level >= prev else 0.2
        self._playback_level = prev + alpha * (level - prev)

    # Online residual-floor tracking. The floor EWMA-tracks the post-AEC echo+noise
    # level within +6 dB (BURST_RATIO) and FREEZES above it -- a real barge is a
    # large outlier that must NOT raise its own bar (mirrors the coherence chart and
    # _ambient_rms "ignore upward excursions" rule).
    _PLAYBACK_FLOOR_BURST_RATIO = 2.0  # +6 dB
    _PLAYBACK_FLOOR_ALPHA = 0.05

    def _update_playback_floor(self, level: float) -> None:
        """Online estimate of the post-AEC residual echo+noise floor during
        playback (capture thread only). Bootstrap on the first block; then EWMA-
        track the floor within +6 dB so it follows the current speaker volume + room
        noise up and down; FREEZE on a larger burst so a genuine talk-over (the
        thing the barge gate fires on) can never drag the floor up to itself. Pure
        and side-effect-free apart from the single float write -> unit-testable."""
        if level < 0.0 or not math.isfinite(level):
            return
        f = self._playback_floor_rms
        if f <= 0.0:
            self._playback_floor_rms = level  # bootstrap to the first echo level
            return
        if level <= f * self._PLAYBACK_FLOOR_BURST_RATIO:
            a = self._PLAYBACK_FLOOR_ALPHA
            self._playback_floor_rms = (1.0 - a) * f + a * level
        # else: a >+6 dB burst -- likely a real barge -> freeze the floor.

    def _update_raw_playback_floor(self, level: float) -> None:
        """Same online floor estimate as :meth:`_update_playback_floor`, but on the
        RAW pre-AEC mic. This is the echo-only level the assistant's own TTS couples
        into the mic before cancellation; the barge energy-confirmation requires a
        real talk-over to stand barge_in_residual_margin_db above it. Bootstrap on
        the first block, EWMA within +6 dB, FREEZE on a larger burst (the talk-over
        itself must not raise its own bar). Capture thread only; single float write."""
        if level < 0.0 or not math.isfinite(level):
            return
        f = self._raw_playback_floor_rms
        if f <= 0.0:
            self._raw_playback_floor_rms = level
            return
        if level <= f * self._PLAYBACK_FLOOR_BURST_RATIO:
            a = self._PLAYBACK_FLOOR_ALPHA
            self._raw_playback_floor_rms = (1.0 - a) * f + a * level
        # else: a >+6 dB burst -- likely a real talk-over -> freeze the floor.

    # --- duck-then-confirm barge gate (word-gated interrupt) -----------------
    # The LiveKit/Pipecat word-gate pattern, sliced for this engine: an acoustic
    # trigger ducks playback (reversible, one callback period) and opens a short
    # confirm window during which the capture loop feeds the streaming recognizer;
    # only real transcribed words -- that don't read as the assistant's own ducked
    # echo -- hard-fire the barge. See the barge_confirm_* config block.

    def _barge_confirm_active(self) -> bool:
        # getattr default: barge fixtures may build the engine bypassing
        # __init__; a missing stamp reads as "no window open".
        return getattr(self, "_confirm_until", 0.0) > 0.0

    def _barge_confirm_origin_is_current(self) -> bool:
        """Whether the open window still belongs to the same playback run."""

        with self._gen_lock:
            return bool(
                self._confirm_speak_generation == self._speak_gen
                and self._confirm_playback_generation == self._playback_generation
            )

    def _claim_barge_confirm_if_current(
        self,
        *,
        now: float,
    ) -> Optional[_ConfirmedBargeClaim]:
        """Atomically validate and irreversibly claim the confirmed playback.

        The callback is external and may re-enter :meth:`stop_speaking`, so it
        cannot run while ``_gen_lock`` is held. Instead this linearization sets
        the stop fence, advances the cancellation generation, and installs a
        short-lived playback-admission barrier under that lock. A playback-run
        transition ordered before this claim makes validation fail; one ordered
        after it is rejected until the callback/stop effect has returned.
        """

        with self._gen_lock:
            origin_speak = self._confirm_speak_generation
            origin_playback = self._confirm_playback_generation
            if (
                self._confirmed_barge_claim is not None
                or getattr(self, "_playback_kws_claim", None) is not None
                or origin_speak != self._speak_gen
                or origin_playback != self._playback_generation
            ):
                return None
            claimed_speak = self._speak_gen + 1
            claim = _ConfirmedBargeClaim(
                origin_speak_generation=int(origin_speak),
                origin_playback_generation=int(origin_playback),
                claimed_speak_generation=claimed_speak,
            )
            self._confirmed_barge_claim = claim
            self._stop_speaking.set()
            self._speak_gen = claimed_speak
            self._barge_in_fired_this_run = True
            self._barge_in_suppressed_until = float(now) + max(
                0.0,
                self.config.barge_in_suppress_sec,
            )
            return claim

    def _release_barge_confirm_claim(self, claim: _ConfirmedBargeClaim) -> None:
        """Release only the exact callback-complete admission barrier."""

        with self._gen_lock:
            if self._confirmed_barge_claim is claim:
                self._confirmed_barge_claim = None

    def _abort_barge_confirm_without_evidence(
        self,
        recognizer,
        stream,
        *,
        reason: str,
    ) -> bool:
        """Discard a structurally invalid window without labeling its audio."""

        log.warning("barge-confirm aborted without evidence: %s", reason)
        self._end_barge_confirm()
        if isinstance(recognizer, SherpaStreamingDecodeOwner):
            raise _BargeConfirmContinuityFault(reason)
        try:
            recognizer.reset(stream)
        except Exception:  # noqa: BLE001 - legacy reset remains best-effort
            pass
        return False

    def _begin_barge_confirm(
        self,
        recognizer,
        stream,
        now: float,
        *,
        speak_generation: Optional[int] = None,
        playback_generation: Optional[int] = None,
    ) -> None:
        """Open the confirm window: duck playback + snapshot the partial base.

        The base snapshot means only words transcribed AFTER the trigger count
        as confirmation -- residue already in the stream (a pre-reply partial
        tail) can't confirm by itself."""
        limits = self._barge_confirm_work_limits(now)
        if limits is None:
            log.warning(
                "barge-confirm trigger rejected: invalid clock or work-bound math"
            )
            return
        raw_cause_mode=getattr(self.config,"asr_stop_observer","")=="silero_raw_v4"
        input_cause=self._captured_input_cause() if raw_cause_mode else None
        if raw_cause_mode and not self._raw_input_cause_is_live(input_cause):
            # A partial raw-model window is not yet an observed input. Defer
            # without ducking, opening a window, or claiming playback state.
            return
        at = float(now)
        try:
            with self._gen_lock:
                origin_speak_generation = (
                    self._speak_gen
                    if speak_generation is None
                    else int(speak_generation)
                )
                origin_playback_generation = (
                    self._playback_generation
                    if playback_generation is None
                    else int(playback_generation)
                )
        except (TypeError, ValueError, OverflowError):
            log.warning("barge-confirm trigger rejected: invalid playback generation")
            return
        self._confirm_handoff_stream_live = False
        self._confirm_handoff_pending = None
        self._confirm_input_cause=input_cause
        self._confirm_input_cause_bound=raw_cause_mode
        self._confirm_primary_pcm.clear()
        self._confirm_alternate_pcm.clear()
        self._confirm_primary_samples = 0
        self._confirm_alternate_samples = 0
        self._confirm_invocations = 0
        self._confirm_sample_rate = limits.sample_rate
        self._confirm_feed_sample_limit = limits.feed_samples
        self._confirm_sample_limit = limits.domain_samples
        self._confirm_invocation_limit = limits.invocations
        self._confirm_last_at = at
        self._confirm_window_sec = limits.window_sec
        self._confirm_retry_suppress_sec = limits.retry_suppress_sec
        self._confirm_audio_started_at = None
        self._confirm_audio_ended_at = None
        self._confirm_echo_obs.clear()
        with self._gen_lock:
            self._confirm_speak_generation = origin_speak_generation
            self._confirm_playback_generation = origin_playback_generation
        self._confirm_until = limits.deadline
        base = ""
        try:
            base = (recognizer.get_result(stream) or "").strip()
        except Exception as exc:  # noqa: BLE001 - native baseline is exact
            self._end_barge_confirm()
            if isinstance(recognizer, SherpaStreamingDecodeOwner):
                raise _BargeConfirmContinuityFault(
                    "confirm baseline result failed"
                ) from exc
            try:
                recognizer.reset(stream)
            except Exception:  # noqa: BLE001 - legacy reset is best-effort
                pass
            return
        self._confirm_base_text = base
        self._duck_gain = limits.duck_gain
        log.info(
            "barge-in: acoustic trigger -- ducking playback, awaiting speech "
            "confirmation (%.1fs window)",
            limits.window_sec,
        )
        if self._capture_callback_is_current():
            self._emit_capture_callback(self._cb.on_metric, "barge_in_duck")

    def _barge_confirm_step(
        self,
        recognizer,
        stream,
        samples,
        now: float,
        mic_raw=None,
        *,
        control_effect_guard: Optional[Callable[[], bool]] = None,
        capture_epoch: Optional[int] = None,
        diagnostic_span=None,
    ) -> bool:
        """One capture block inside an active confirm window.

        Feeds the recognizer (playback is ducked, so the block is mostly the
        USER if anyone is talking) and decides: enough NEW words that aren't the
        assistant's own echo -> hard-fire the barge (True). A stop command
        confirms alone. Window expired with no evidence -> restore volume, reset
        the stream (drop any echo it was fed), arm the retry suppress, teach the
        DTD charts the window's (verified-echo) levels, and keep speaking (False)."""
        if (getattr(self.config,"asr_stop_observer","")=="silero_raw_v4"
            and (not getattr(self,"_confirm_input_cause_bound",False)
                or not self._raw_input_cause_is_live(getattr(self,"_confirm_input_cause",None)))):
            self._end_barge_confirm()
            try:
                recognizer.reset(stream)
            except Exception as exc:
                if isinstance(recognizer,SherpaStreamingDecodeOwner):
                    raise _BargeConfirmContinuityFault("confirm input source reset failed") from exc
            return False
        if not self._barge_confirm_origin_is_current() or (
            control_effect_guard is not None and not control_effect_guard()
        ):
            self._end_barge_confirm()
            try:
                recognizer.reset(stream)
            except Exception as exc:  # noqa: BLE001 - stale playback fails closed
                if isinstance(recognizer, SherpaStreamingDecodeOwner):
                    raise _BargeConfirmContinuityFault(
                        "confirm stale-playback reset failed"
                    ) from exc
                pass
            return False
        if isinstance(now, bool):
            return self._abort_barge_confirm_without_evidence(
                recognizer,
                stream,
                reason="invalid confirm clock state",
            )
        try:
            at = float(now)
            last_at = float(self._confirm_last_at)
            deadline = float(self._confirm_until)
            window_sec = float(self._confirm_window_sec)
            retry_suppress_sec = float(self._confirm_retry_suppress_sec)
        except (TypeError, ValueError, OverflowError):
            return self._abort_barge_confirm_without_evidence(
                recognizer,
                stream,
                reason="invalid confirm clock state",
            )
        feed_limit = self._confirm_feed_sample_limit
        sample_limit = self._confirm_sample_limit
        invocation_limit = self._confirm_invocation_limit
        sample_rate = self._confirm_sample_rate
        primary_samples = self._confirm_primary_samples
        alternate_samples = self._confirm_alternate_samples
        invocations = self._confirm_invocations
        if (
            not math.isfinite(at)
            or at < 0.0
            or not math.isfinite(last_at)
            or at <= last_at
            or not math.isfinite(deadline)
            or deadline <= 0.0
            or not math.isfinite(window_sec)
            or window_sec < 0.1
            or not math.isfinite(retry_suppress_sec)
            or retry_suppress_sec < 0.0
            or isinstance(sample_rate, bool)
            or not isinstance(sample_rate, int)
            or sample_rate <= 0
            or isinstance(feed_limit, bool)
            or not isinstance(feed_limit, int)
            or feed_limit <= 0
            or feed_limit > sys.maxsize
            or isinstance(sample_limit, bool)
            or not isinstance(sample_limit, int)
            or sample_limit < feed_limit
            or sample_limit > sys.maxsize
            or isinstance(invocation_limit, bool)
            or not isinstance(invocation_limit, int)
            or invocation_limit <= 0
            or invocation_limit > sys.maxsize
            or isinstance(primary_samples, bool)
            or not isinstance(primary_samples, int)
            or primary_samples < 0
            or primary_samples > sample_limit
            or isinstance(alternate_samples, bool)
            or not isinstance(alternate_samples, int)
            or alternate_samples < 0
            or alternate_samples > sample_limit
            or isinstance(invocations, bool)
            or not isinstance(invocations, int)
            or invocations < 0
            or invocations > invocation_limit
        ):
            return self._abort_barge_confirm_without_evidence(
                recognizer,
                stream,
                reason="non-finite, non-advancing, or invalid confirm bounds",
            )
        retry_suppress_until = at + retry_suppress_sec
        if not math.isfinite(retry_suppress_until):
            return self._abort_barge_confirm_without_evidence(
                recognizer,
                stream,
                reason="confirm retry deadline is not finite",
            )
        if mic_raw is None:
            mic_raw = samples
        decode_src = mic_raw if getattr(self, "_resid_blind", False) else samples
        try:
            primary_size = int(np.asarray(samples).size)
            raw_size = int(np.asarray(mic_raw).size)
            alternate_size = int(np.asarray(decode_src).size)
        except Exception:  # noqa: BLE001 - malformed PCM cannot reach native code
            return self._abort_barge_confirm_without_evidence(
                recognizer,
                stream,
                reason="invalid confirm PCM",
            )
        if (
            primary_size <= 0
            or raw_size <= 0
            or alternate_size <= 0
            or primary_size > feed_limit
            or raw_size > feed_limit
            or alternate_size > feed_limit
            or invocations >= invocation_limit
            or primary_size > sample_limit - primary_samples
            or alternate_size > sample_limit - alternate_samples
        ):
            return self._abort_barge_confirm_without_evidence(
                recognizer,
                stream,
                reason="confirm PCM or invocation budget exhausted",
            )
        try:
            primary_block = np.asarray(samples, dtype="float32").reshape(-1)
            alternate_block = np.asarray(decode_src, dtype="float32").reshape(-1)
        except Exception:  # noqa: BLE001 - malformed PCM cannot reach native code
            return self._abort_barge_confirm_without_evidence(
                recognizer,
                stream,
                reason="confirm PCM conversion failed",
            )
        self._confirm_last_at = at
        self._confirm_invocations = invocations + 1
        self._confirm_primary_samples = primary_samples + primary_size
        self._confirm_alternate_samples = alternate_samples + alternate_size
        # Bank this block's levels as a POTENTIAL echo observation -- committed
        # to the DTD charts only if the window expires unconfirmed (then it was
        # echo by definition; a confirmed window is user-contaminated -> discard).
        if self._dtd is not None:
            det = self._echo_coherence
            incoh = float(det.last_incoherent_fraction) if det is not None else 0.0
            self._confirm_echo_obs.append(
                (rms(mic_raw), self._dtd_residual_level(samples, mic_raw), incoh)
            )
        text = ""
        self._confirm_primary_pcm.append(primary_block.copy())
        self._confirm_alternate_pcm.append(alternate_block.copy())
        if self._confirm_audio_started_at is None:
            self._confirm_audio_started_at = at
        self._confirm_audio_ended_at = at
        try:
            # C (masking-canceller path): decode the RAW mic, not the DTLN/NS-masked
            # residual. Playback is ducked to barge_confirm_duck_gain during the
            # window, so the raw mic is user-dominated and the words SURVIVE -- the
            # masked residual would erase them and the window could never confirm.
            stream.accept_waveform(sample_rate, decode_src)
            _drain_native_ready_bounded(recognizer, stream)
            text = (recognizer.get_result(stream) or "").strip()
        except _NativeDecodeStepLimitExceeded as exc:
            self._end_barge_confirm()
            if isinstance(recognizer, SherpaStreamingDecodeOwner):
                raise _BargeConfirmContinuityFault(
                    "confirm native decode-step limit exceeded"
                ) from exc
            try:
                recognizer.reset(stream)
            except Exception:  # noqa: BLE001 - legacy reset is best-effort
                pass
            return False
        except Exception as exc:  # noqa: BLE001 - native continuity is exact
            self._end_barge_confirm()
            if isinstance(recognizer, SherpaStreamingDecodeOwner):
                raise _BargeConfirmContinuityFault(
                    "confirm native decode failed"
                ) from exc
            try:
                recognizer.reset(stream)
            except Exception:  # noqa: BLE001 - legacy reset is best-effort
                pass
            return False
        base = self._confirm_base_text
        new_text = text[len(base) :].strip() if base and text.startswith(base) else text
        words = [w for w in new_text.split() if any(ch.isalpha() for ch in w)]
        confirmed = bool(new_text) and not (
            self._verified_stop_enabled() and self._unconfirmed_stop_text(new_text)
        ) and (
            is_stop_command(new_text)
            or (
                len(words) >= max(1, self.config.barge_confirm_min_words)
                and not self._reads_like_own_speech(new_text)
            )
        )
        if confirmed:
            # The context guard may itself race a playback transition. Run it
            # before the lock-owned compare-and-claim below; the claim repeats
            # generation validation atomically with the irreversible stop fence.
            if control_effect_guard is not None and not control_effect_guard():
                self._end_barge_confirm()
                try:
                    recognizer.reset(stream)
                except Exception as exc:  # noqa: BLE001 - stale playback fails closed
                    if isinstance(recognizer, SherpaStreamingDecodeOwner):
                        raise _BargeConfirmContinuityFault(
                            "confirm stale-claim reset failed"
                        ) from exc
                    pass
                return False
            handoff_primary = tuple(self._confirm_primary_pcm)
            handoff_alternate = tuple(self._confirm_alternate_pcm)
            handoff_start = (
                float(self._confirm_audio_started_at)
                if self._confirm_audio_started_at is not None
                else at
            )
            handoff_end = (
                float(self._confirm_audio_ended_at)
                if self._confirm_audio_ended_at is not None
                else at
            )
            if (getattr(self.config,"asr_stop_observer","")=="silero_raw_v4"
                and not self._raw_input_cause_is_live(getattr(self,"_confirm_input_cause",None))):
                self._end_barge_confirm()
                try:
                    recognizer.reset(stream)
                except Exception as exc:
                    if isinstance(recognizer,SherpaStreamingDecodeOwner):
                        raise _BargeConfirmContinuityFault("confirm revoked input reset failed") from exc
                return False
            claim = self._claim_barge_confirm_if_current(now=at)
            if claim is None:
                self._end_barge_confirm()
                try:
                    recognizer.reset(stream)
                except Exception as exc:  # noqa: BLE001 - stale playback fails closed
                    if isinstance(recognizer, SherpaStreamingDecodeOwner):
                        raise _BargeConfirmContinuityFault(
                            "confirm rejected-claim reset failed"
                        ) from exc
                    pass
                return False
            handoff_input_cause=getattr(self,"_confirm_input_cause",None)
            handoff_input_bound=getattr(self,"_confirm_input_cause_bound",False)
            self._end_barge_confirm()
            log.info("barge-in confirmed by speech: %r", new_text[:80])
            try:
                if not self._capture_callback_is_current():
                    return False
                if not self._emit_capture_callback(
                    self._cb.on_metric, "barge_in_confirmed"
                ):
                    return False
                # Keep the exact legacy log line so run-bundle tooling
                # (grep "barge-in detected") sees confirmed barges too.
                log.info("barge-in detected")
                if not self._emit_barge_in_callback(
                    detected_at=at,
                    speech_start_at=handoff_start,
                    capture_epoch=capture_epoch,
                    diagnostic_span=diagnostic_span,
                    **({"input_cause":handoff_input_cause,"input_cause_bound":True} if handoff_input_bound else {}),
                ):
                    return False
                # The confirm-window audio is already IN the stream: the user's
                # first words become the head of the next final (free pre-roll)
                # once _speaking clears and the normal ASR path resumes.
                if not self._publish_confirm_handoff_if_current(
                    handoff_primary,
                    handoff_alternate,
                    speech_at=handoff_start,
                    speech_end_at=handoff_end,
                    **({"input_cause":handoff_input_cause,"input_cause_bound":True} if handoff_input_bound else {}),
                ):
                    return False
                return True
            finally:
                self._release_barge_confirm_claim(claim)
        if at >= deadline:
            # Echo (or a transient) tripped the acoustics but nobody is talking:
            # TEACH the DTD charts this window's levels before restoring. An
            # unconfirmed window is the one reliably-labeled echo sample this box
            # produces (its TTS echo always reads as VAD-speech, starving the
            # normal VAD-quiet observe_echo tap) -- so the chart baseline rises
            # to the true echo level and the trigger flood decays instead of
            # re-ducking every few seconds (run-223217: 14 triggers/45s).
            echo_obs = tuple(self._confirm_echo_obs)
            self._end_barge_confirm()
            # Restore volume and keep speaking. Reset the stream so any ducked
            # echo it was fed can't pollute the next real final, and suppress
            # re-triggers so an echo-heavy reply can't pump the volume.
            try:
                recognizer.reset(stream)
            except Exception as exc:  # noqa: BLE001 - native continuity is exact
                if isinstance(recognizer, SherpaStreamingDecodeOwner):
                    raise _BargeConfirmContinuityFault(
                        "confirm expiry reset failed"
                    ) from exc
                return False
            if self._dtd is not None:
                for obs in echo_obs:
                    self._dtd.observe_echo(*obs)
            self._barge_in_suppressed_until = retry_suppress_until
            log.info(
                "barge-in NOT confirmed (no talk-over speech in %.1fs) -- "
                "restoring volume",
                window_sec,
            )
            if self._capture_callback_is_current():
                self._emit_capture_callback(self._cb.on_metric, "barge_in_unconfirmed")
        return False

    def _end_barge_confirm(self) -> None:
        """Close the window + restore full volume (idempotent, any thread)."""
        self._confirm_until = 0.0
        self._confirm_base_text = ""
        self._confirm_speak_generation = None
        self._confirm_playback_generation = None
        self._confirm_handoff_stream_live = False
        self._confirm_handoff_pending = None
        self._confirm_input_cause=None
        self._confirm_input_cause_bound=False
        self._confirm_primary_pcm.clear()
        self._confirm_alternate_pcm.clear()
        self._confirm_primary_samples = 0
        self._confirm_alternate_samples = 0
        self._confirm_invocations = 0
        self._confirm_sample_rate = 0
        self._confirm_feed_sample_limit = 0
        self._confirm_sample_limit = 0
        self._confirm_invocation_limit = 0
        self._confirm_last_at = None
        self._confirm_window_sec = 0.0
        self._confirm_retry_suppress_sec = 0.0
        self._confirm_audio_started_at = None
        self._confirm_audio_ended_at = None
        self._duck_gain = 1.0
        obs = getattr(self, "_confirm_echo_obs", None)
        if obs:
            obs.clear()

    def _barge_word_cut_active(self, *, route_verified: Optional[bool] = None) -> bool:
        """Whether the continuous no-duck word-cut path is safely live.

        This is an explicitly configured OS-capture path, not a fallback for an
        in-app AEC that failed to build: both the configured AEC intent and the
        runtime object must be absent. Silero VAD is load-bearing too -- without
        it the recognizer would ingest every playback block and could accumulate
        short garbled echo fragments across an entire reply. Fail closed unless
        all three invariants hold. ``getattr`` keeps partial fixtures inert.
        """
        return (
            bool(getattr(self.config, "barge_word_cut_enabled", False))
            and not bool(getattr(self.config, "aec_enabled", False))
            and self._aec is None
            and self._vad is not None
            and bool(
                getattr(self, "_word_cut_route_verified", False)
                if route_verified is None
                else route_verified
            )
        )

    def _clear_word_cut_candidate(
        self, *, preserve_speaker_retry: bool = False
    ) -> None:
        """Discard the current playback-time speech-burst PCM (capture thread)."""
        self._word_cut_candidate_pcm.clear()
        self._word_cut_candidate_input_cause=None
        self._word_cut_candidate_input_bound=False
        self._word_cut_candidate_samples = 0
        self._word_cut_candidate_speaker_authorized = False
        if not preserve_speaker_retry:
            self._word_cut_candidate_observed_samples = 0
            self._word_cut_speaker_last_decision_observed_samples = 0

    def _clear_word_cut_vad_preroll(self) -> None:
        self._word_cut_vad_preroll_pcm.clear()
        self._word_cut_vad_preroll_samples = 0

    def _append_word_cut_vad_preroll(self, samples) -> None:
        """Keep only the short PCM lookback Silero needs before VAD onset."""
        block = np.asarray(samples, dtype="float32").reshape(-1)
        if not block.size:
            return
        limit = max(
            int(block.size),
            int(
                self.config.sample_rate
                * max(
                    0.0,
                    float(getattr(self.config, "barge_word_cut_vad_preroll_sec", 0.3)),
                )
            ),
        )
        self._word_cut_vad_preroll_pcm.append(block.copy())
        self._word_cut_vad_preroll_samples += int(block.size)
        while self._word_cut_vad_preroll_samples > limit:
            excess = self._word_cut_vad_preroll_samples - limit
            first = self._word_cut_vad_preroll_pcm[0]
            if first.size <= excess:
                self._word_cut_vad_preroll_pcm.popleft()
                self._word_cut_vad_preroll_samples -= int(first.size)
            else:
                self._word_cut_vad_preroll_pcm[0] = first[excess:].copy()
                self._word_cut_vad_preroll_samples -= int(excess)

    def _asr_utterance_limit_samples(self) -> int:
        """Configured rule-3 speech span plus configured endpoint/pre-roll room.

        Rule 3 is the recognizer's forced long-utterance boundary. The segment and
        word-cut PCM bounds must hold at least that much speech, plus the larger of
        the configured endpoint tail and barge pre-roll windows. Deriving the cap
        keeps a 20 s rule-3 setup from being silently truncated by an unrelated
        fixed 10 s buffer while remaining bounded on every profile.
        """
        speech_sec = max(
            float(self.config.block_sec),
            float(getattr(self.config, "asr_rule3_min_utterance_length", 0.0) or 0.0),
        )
        tail_sec = max(
            float(self.config.block_sec),
            float(getattr(self.config, "endpoint_max_silence_sec", 0.0) or 0.0),
            float(getattr(self.config, "barge_confirm_window_sec", 0.0) or 0.0),
        )
        return max(1, int(self.config.sample_rate * (speech_sec + tail_sec)))

    def _append_word_cut_candidate(self, samples) -> None:
        """Append one VAD-speech block to the bounded current-burst PCM buffer."""
        block = np.asarray(samples, dtype="float32").reshape(-1)
        if not block.size:
            return
        if (getattr(self.config,"asr_stop_observer","")=="silero_raw_v4"
            and not self._word_cut_candidate_pcm and not getattr(self,"_word_cut_candidate_input_bound",False)):
            self._word_cut_candidate_input_cause=self._captured_input_cause()
            self._word_cut_candidate_input_bound=True
        block = block.copy()
        limit = self._asr_utterance_limit_samples()
        self._word_cut_candidate_pcm.append(block)
        self._word_cut_candidate_samples += int(block.size)
        self._word_cut_candidate_observed_samples = int(
            getattr(self, "_word_cut_candidate_observed_samples", 0) or 0
        ) + int(block.size)
        trimmed = 0
        while self._word_cut_candidate_samples > limit:
            excess = self._word_cut_candidate_samples - limit
            first = self._word_cut_candidate_pcm[0]
            if first.size <= excess:
                self._word_cut_candidate_pcm.popleft()
                self._word_cut_candidate_samples -= int(first.size)
                trimmed += int(first.size)
            else:
                self._word_cut_candidate_pcm[0] = first[excess:].copy()
                self._word_cut_candidate_samples -= int(excess)
                trimmed += int(excess)
        st = self._wc_stats
        st["candidate_peak_samples"] = max(
            st.get("candidate_peak_samples", 0), self._word_cut_candidate_samples
        )
        if trimmed:
            st["pcm_trimmed_samples"] = st.get("pcm_trimmed_samples", 0) + trimmed

    def _trim_word_cut_candidate_to_limit(self, limit: int) -> None:
        """Keep only the newest ``limit`` candidate samples, with telemetry."""
        limit = max(1, int(limit))
        trimmed = 0
        while self._word_cut_candidate_samples > limit:
            excess = self._word_cut_candidate_samples - limit
            first = self._word_cut_candidate_pcm[0]
            if first.size <= excess:
                self._word_cut_candidate_pcm.popleft()
                self._word_cut_candidate_samples -= int(first.size)
                trimmed += int(first.size)
            else:
                self._word_cut_candidate_pcm[0] = first[excess:].copy()
                self._word_cut_candidate_samples -= int(excess)
                trimmed += int(excess)
        if trimmed:
            st = self._wc_stats
            st["pcm_trimmed_samples"] = st.get("pcm_trimmed_samples", 0) + trimmed

    def _trim_word_cut_candidate_to_lookback(self) -> None:
        """Bound PCM retained while a folded echo partial remains unchanged.

        A held recognizer prefix contributes no new words, but its newest blocks
        may contain the onset of a user who has not reached the decoder yet. Keep
        only the configured VAD pre-roll window: enough onset for a later command,
        never an unbounded own-TTS prefix in the promoted normal-ASR segment.
        """
        limit = max(
            int(self.config.sample_rate * float(self.config.block_sec)),
            int(
                self.config.sample_rate
                * max(
                    0.0,
                    float(getattr(self.config, "barge_word_cut_vad_preroll_sec", 0.3)),
                )
            ),
        )
        self._trim_word_cut_candidate_to_limit(limit)

    def _word_cut_stop_decision(
        self,
        new_text: str,
        full_text: str,
        *,
        reads_like_own_speech: bool,
    ) -> _WordCutStopDecision:
        """Classify a canonical stop in the NEW playback-time ASR suffix.

        Exact stop-class commands retain their existing behavior. The one
        owner-attested corrupt transcript is repaired exactly; every other
        non-command remains ordinary talk-over text. Whether either form
        resembles current/recent TTS is fused here so every word-cut boundary
        applies the same enrolled-speaker requirement to own-speech ambiguity.
        """
        del full_text  # reserved for future recognizer provenance metadata
        kind = _WordCutStopKind.NONE
        normalized_words = tuple(normalize_command(new_text).split())
        if is_stop_command(new_text):
            kind = _WordCutStopKind.EXACT
        elif normalized_words in _ATTESTED_WORD_CUT_STOP_REPAIRS:
            kind = _WordCutStopKind.ATTESTED_REPAIR
        tts_contains_stop = False
        if kind is _WordCutStopKind.ATTESTED_REPAIR:
            candidates = (getattr(self, "_now_playing", ""),) + tuple(
                getattr(self, "_recent_spoken", ())
            )
            tts_contains_stop = any(
                "stop" in normalize_command(str(spoken)).split()
                for spoken in candidates
            )
        return _WordCutStopDecision(
            kind=kind,
            reads_like_own_speech=bool(reads_like_own_speech or tts_contains_stop),
        )

    def _prepare_explicit_speaker_pcm(
        self,
        pcm,
        *,
        min_sec: float,
        window_sec: Optional[float] = None,
        sample_rate: Optional[int] = None,
    ) -> _SpeakerPcmDecision:
        """Prepare caller-owned PCM with the unchanged word-cut voiced rule."""

        sample_rate = (
            getattr(self.config, "sample_rate", None)
            if sample_rate is None
            else sample_rate
        )
        if (
            isinstance(sample_rate, bool)
            or not isinstance(sample_rate, int)
            or sample_rate <= 0
            or isinstance(min_sec, bool)
        ):
            return _SpeakerPcmDecision(_SpeakerPcmStatus.ERROR)
        try:
            required_sec = float(min_sec)
            candidate = np.asarray(
                pcm,
                dtype="float32",
                order="C",
            ).reshape(-1)
            block_sec = float(self.config.block_sec)
            configured_window_sec = (
                float(window_sec)
                if window_sec is not None
                else float(
                    getattr(
                        self.config,
                        "barge_word_cut_speaker_window_sec",
                        2.0,
                    )
                )
            )
        except (TypeError, ValueError, OverflowError, MemoryError):
            return _SpeakerPcmDecision(_SpeakerPcmStatus.ERROR)
        if (
            not math.isfinite(required_sec)
            or not math.isfinite(block_sec)
            or not math.isfinite(configured_window_sec)
        ):
            return _SpeakerPcmDecision(_SpeakerPcmStatus.ERROR)
        required_sec = max(0.0, required_sec)
        min_samples = max(0, int(sample_rate * required_sec))
        raw_samples = int(candidate.size)
        if raw_samples <= 0 or (min_samples > 0 and raw_samples < min_samples):
            return _SpeakerPcmDecision(
                _SpeakerPcmStatus.INSUFFICIENT,
                raw_samples=raw_samples,
            )
        window_samples = max(
            1,
            int(sample_rate * max(block_sec, configured_window_sec)),
        )
        if candidate.size > window_samples:
            candidate = candidate[-window_samples:]
        identity = np.array(
            trim_to_voiced_region(candidate, sample_rate),
            dtype="float32",
            order="C",
            copy=True,
        )
        if identity.ndim != 1:
            return _SpeakerPcmDecision(_SpeakerPcmStatus.ERROR)
        frame = max(1, int(round(sample_rate * 0.02)))
        framed = (candidate.size // frame) * frame
        voiced_samples = 0
        if framed:
            frames = candidate[:framed].reshape(-1, frame).astype("float64")
            energies = np.sqrt(np.mean(frames * frames, axis=1))
            peak = float(np.max(energies)) if energies.size else 0.0
            if peak > 1e-8:
                voiced_samples = (
                    int(np.count_nonzero(energies >= max(1e-5, peak * 0.15))) * frame
                )
        identity.setflags(write=False)
        if min_samples > 0 and voiced_samples < min_samples:
            return _SpeakerPcmDecision(
                _SpeakerPcmStatus.INSUFFICIENT,
                identity_pcm=identity,
                raw_samples=raw_samples,
                voiced_samples=voiced_samples,
            )
        return _SpeakerPcmDecision(
            _SpeakerPcmStatus.DEFER,
            identity_pcm=identity,
            raw_samples=raw_samples,
            voiced_samples=voiced_samples,
        )

    def _prepare_kws_speaker_pcm_batch(
        self,
        pcm_regions: tuple[np.ndarray, ...],
        expected_authority: _KwsSpeakerAuthority,
    ) -> tuple[_SpeakerPcmDecision, ...]:
        """Prepare exact owned word clips; run no speaker inference."""

        if type(pcm_regions) is not tuple or not 0 < len(pcm_regions) <= 2:
            return (_SpeakerPcmDecision(_SpeakerPcmStatus.ERROR),)
        if type(
            expected_authority
        ) is not _KwsSpeakerAuthority or not self._kws_speaker_policy_is_valid(
            expected_authority.policy
        ):
            return tuple(
                _SpeakerPcmDecision(_SpeakerPcmStatus.STALE) for _ in pcm_regions
            )
        gate = getattr(self, "_speaker_gate", None)
        if gate is None or gate is not expected_authority.gate:
            return tuple(
                _SpeakerPcmDecision(_SpeakerPcmStatus.UNAVAILABLE) for _ in pcm_regions
            )
        try:
            enrolled = bool(gate.is_enrolled)
        except Exception:  # noqa: BLE001 - authority fails closed
            enrolled = False
        if not enrolled:
            return tuple(
                _SpeakerPcmDecision(_SpeakerPcmStatus.UNAVAILABLE) for _ in pcm_regions
            )
        if not bool(getattr(self, "_speaker_gate_warmed", False)):
            return tuple(
                _SpeakerPcmDecision(_SpeakerPcmStatus.COLD) for _ in pcm_regions
            )
        prepared = tuple(
            self._prepare_explicit_speaker_pcm(
                region,
                min_sec=expected_authority.policy.min_sec,
                window_sec=expected_authority.policy.window_sec,
                sample_rate=expected_authority.policy.sample_rate,
            )
            for region in pcm_regions
        )
        if any(item.status is not _SpeakerPcmStatus.DEFER for item in prepared):
            return prepared
        if not self._kws_speaker_authority_is_current(expected_authority):
            return tuple(
                replace(item, status=_SpeakerPcmStatus.STALE) for item in prepared
            )
        return prepared

    def _reduce_kws_speaker_pcm_batch(
        self,
        prepared: tuple[_SpeakerPcmDecision, ...],
        receipt: SpeakerSimilarityBatchReceipt,
        expected_authority: _KwsSpeakerAuthority,
    ) -> tuple[_SpeakerPcmDecision, ...]:
        """Capture-side reduction of one raw worker receipt under current policy."""

        if type(prepared) is not tuple or not 0 < len(prepared) <= 2:
            return (_SpeakerPcmDecision(_SpeakerPcmStatus.ERROR),)
        if any(item.status is not _SpeakerPcmStatus.DEFER for item in prepared):
            return prepared
        gate = getattr(self, "_speaker_gate", None)
        try:
            if (
                type(expected_authority) is not _KwsSpeakerAuthority
                or not self._kws_speaker_policy_is_valid(expected_authority.policy)
                or gate is not expected_authority.gate
                or not isinstance(gate, SpeakerGate)
                or type(receipt) is not SpeakerSimilarityBatchReceipt
                or type(receipt.authority) is not SpeakerGateAuthority
                or type(receipt.similarities) is not tuple
                or len(receipt.similarities) != len(prepared)
                or type(receipt.authority.threshold) is not float
                or not math.isfinite(receipt.authority.threshold)
                or not 0.0 <= receipt.authority.threshold <= 1.0
                or receipt.authority != expected_authority.gate_authority
                or not SpeakerGate.authority_is_current(gate, receipt.authority)
                or not self._kws_speaker_authority_is_current(expected_authority)
            ):
                return tuple(
                    replace(item, status=_SpeakerPcmStatus.STALE) for item in prepared
                )
            threshold = expected_authority.policy.accept_threshold
            reject_threshold = expected_authority.policy.reject_threshold
            if (
                not math.isfinite(threshold)
                or not 0.0 <= threshold <= 1.0
                or not math.isfinite(reject_threshold)
                or not 0.0 <= reject_threshold <= threshold
            ):
                raise ValueError("speaker policy threshold is invalid")
            decisions: list[_SpeakerPcmDecision] = []
            for item, raw_similarity in zip(
                prepared,
                receipt.similarities,
                strict=True,
            ):
                if type(raw_similarity) is not float:
                    raise TypeError("speaker similarity must be an exact float")
                if (
                    not math.isfinite(raw_similarity)
                    or not -1.0 <= raw_similarity <= 1.0
                ):
                    raise ValueError("speaker similarity is out of range")
                if raw_similarity >= threshold:
                    status = _SpeakerPcmStatus.ACCEPT
                elif raw_similarity > reject_threshold:
                    status = _SpeakerPcmStatus.DEFER
                else:
                    status = _SpeakerPcmStatus.REJECT
                decisions.append(
                    replace(
                        item,
                        status=status,
                        similarity=raw_similarity,
                        threshold=threshold,
                        reject_threshold=reject_threshold,
                        authority=receipt,
                    )
                )
            return tuple(decisions)
        except Exception:  # noqa: BLE001 - explicit authority fails closed
            return tuple(
                replace(item, status=_SpeakerPcmStatus.ERROR) for item in prepared
            )

    def _run_kws_speaker_inference(
        self,
        prepared: tuple[_SpeakerPcmDecision, ...],
        *,
        expected_authority: _KwsSpeakerAuthority,
        control_authority: _KwsControlAuthority,
        deadline: float,
    ) -> tuple[_SpeakerPcmDecision, ...]:
        """Run one bounded owner task; capture retains every authority decision."""

        if (
            type(prepared) is not tuple
            or not 0 < len(prepared) <= 2
            or any(item.status is not _SpeakerPcmStatus.DEFER for item in prepared)
        ):
            return prepared
        if self._kws_speaker_inference_is_disabled(control_authority.capture_epoch):
            return tuple(
                replace(item, status=_SpeakerPcmStatus.UNAVAILABLE) for item in prepared
            )
        if time.monotonic() >= deadline:
            self._latch_kws_speaker_inference_disabled(control_authority.capture_epoch)
            return tuple(
                replace(item, status=_SpeakerPcmStatus.ERROR) for item in prepared
            )
        clips = tuple(item.identity_pcm for item in prepared)
        if any(type(clip) is not np.ndarray for clip in clips):
            return tuple(
                replace(item, status=_SpeakerPcmStatus.ERROR) for item in prepared
            )
        gate = expected_authority.gate
        lock = getattr(self, "_kws_speaker_inference_lock", None)
        context = lock if lock is not None else nullcontext()
        with context:
            prior = getattr(self, "_kws_speaker_inference_owner", None)
            if prior is not None:
                if prior.try_reap():
                    if self._kws_speaker_inference_owner is prior:
                        self._kws_speaker_inference_owner = None
                else:
                    return tuple(
                        replace(item, status=_SpeakerPcmStatus.BUSY)
                        for item in prepared
                    )
        try:
            owner = try_claim_kws_speaker_inference_owner(
                gate,
                clips,
                expected_authority.policy.sample_rate,
                deadline=deadline,
            )
        except Exception:  # noqa: BLE001 - task construction fails closed
            self._latch_kws_speaker_inference_disabled(control_authority.capture_epoch)
            return tuple(
                replace(item, status=_SpeakerPcmStatus.ERROR) for item in prepared
            )
        if owner is None:
            return tuple(
                replace(item, status=_SpeakerPcmStatus.BUSY) for item in prepared
            )
        ticket = owner.ticket
        try:
            with context:
                # Linearize the last authority check and Thread.start against
                # stop's capture-epoch fence. Stop releases this Condition
                # before taking the inference lock, so the lock order remains
                # inference -> capture with no reverse hold.
                with self._capture_effect_condition:
                    if (
                        self._capture_stopping.is_set()
                        or self._capture_epoch != control_authority.capture_epoch
                    ):
                        owner.abandon(KwsSpeakerInferenceOutcome.STOPPED)
                        return tuple(
                            replace(item, status=_SpeakerPcmStatus.STALE)
                            for item in prepared
                        )
                    if time.monotonic() >= deadline:
                        owner.abandon(KwsSpeakerInferenceOutcome.TIMEOUT)
                        if self._capture_epoch == control_authority.capture_epoch:
                            self._kws_speaker_inference_disabled_epoch = (
                                control_authority.capture_epoch
                            )
                        return tuple(
                            replace(item, status=_SpeakerPcmStatus.ERROR)
                            for item in prepared
                        )
                    if not self._kws_control_authority_is_current(
                        control_authority
                    ) or not self._kws_speaker_authority_is_current(expected_authority):
                        owner.abandon(KwsSpeakerInferenceOutcome.STOPPED)
                        return tuple(
                            replace(item, status=_SpeakerPcmStatus.STALE)
                            for item in prepared
                        )
                    self._kws_speaker_inference_owner = owner
                    ticket = owner.start()
            result = owner.receive(ticket)
        except BaseException as exc:
            owner.abandon(KwsSpeakerInferenceOutcome.ERROR)
            if isinstance(exc, Exception):
                self._latch_kws_speaker_inference_disabled(
                    control_authority.capture_epoch
                )
                return tuple(
                    replace(item, status=_SpeakerPcmStatus.ERROR) for item in prepared
                )
            raise
        finally:
            with context:
                if (
                    owner.try_reap()
                    and getattr(
                        self,
                        "_kws_speaker_inference_owner",
                        None,
                    )
                    is owner
                ):
                    self._kws_speaker_inference_owner = None
        if type(result) is not KwsSpeakerInferenceResult:
            self._latch_kws_speaker_inference_disabled(control_authority.capture_epoch)
            return tuple(
                replace(item, status=_SpeakerPcmStatus.ERROR) for item in prepared
            )
        if result.outcome is KwsSpeakerInferenceOutcome.COMPLETED:
            if time.monotonic() >= deadline or result.receipt is None:
                self._latch_kws_speaker_inference_disabled(
                    control_authority.capture_epoch
                )
                return tuple(
                    replace(item, status=_SpeakerPcmStatus.ERROR) for item in prepared
                )
            reduced = self._reduce_kws_speaker_pcm_batch(
                prepared,
                result.receipt,
                expected_authority,
            )
            if any(item.status is _SpeakerPcmStatus.ERROR for item in reduced):
                self._latch_kws_speaker_inference_disabled(
                    control_authority.capture_epoch
                )
            return reduced
        if result.outcome in (
            KwsSpeakerInferenceOutcome.TIMEOUT,
            KwsSpeakerInferenceOutcome.ERROR,
        ):
            self._latch_kws_speaker_inference_disabled(control_authority.capture_epoch)
        status = (
            _SpeakerPcmStatus.BUSY
            if result.outcome is KwsSpeakerInferenceOutcome.BUSY
            else _SpeakerPcmStatus.ERROR
        )
        return tuple(replace(item, status=status) for item in prepared)

    def _score_explicit_speaker_pcm_batch(
        self,
        pcm_regions: tuple[np.ndarray, ...],
        *,
        min_sec: float,
        window_sec: Optional[float] = None,
        expected_authority: Optional[_KwsSpeakerAuthority] = None,
    ) -> tuple[_SpeakerPcmDecision, ...]:
        """Score one/two explicit regions without caller-state mutation or wait."""

        if type(pcm_regions) is not tuple or not 0 < len(pcm_regions) <= 2:
            return (_SpeakerPcmDecision(_SpeakerPcmStatus.ERROR),)
        if expected_authority is not None:
            if type(
                expected_authority
            ) is not _KwsSpeakerAuthority or not self._kws_speaker_policy_is_valid(
                expected_authority.policy
            ):
                return tuple(
                    _SpeakerPcmDecision(_SpeakerPcmStatus.STALE) for _ in pcm_regions
                )
            min_sec = expected_authority.policy.min_sec
            window_sec = expected_authority.policy.window_sec
            score_sample_rate = expected_authority.policy.sample_rate
        else:
            score_sample_rate = getattr(self.config, "sample_rate", None)
        gate = getattr(self, "_speaker_gate", None)
        if gate is None:
            return tuple(
                _SpeakerPcmDecision(_SpeakerPcmStatus.UNAVAILABLE) for _ in pcm_regions
            )
        try:
            enrolled = bool(gate.is_enrolled)
        except Exception:  # noqa: BLE001 - authority fails closed
            enrolled = False
        if not enrolled:
            return tuple(
                _SpeakerPcmDecision(_SpeakerPcmStatus.UNAVAILABLE) for _ in pcm_regions
            )
        if not bool(getattr(self, "_speaker_gate_warmed", False)):
            return tuple(
                _SpeakerPcmDecision(_SpeakerPcmStatus.COLD) for _ in pcm_regions
            )
        prepared = tuple(
            self._prepare_explicit_speaker_pcm(
                region,
                min_sec=min_sec,
                window_sec=window_sec,
                sample_rate=score_sample_rate,
            )
            for region in pcm_regions
        )
        if any(item.status is not _SpeakerPcmStatus.DEFER for item in prepared):
            return prepared
        if expected_authority is not None:
            if (
                type(expected_authority) is not _KwsSpeakerAuthority
                or gate is not expected_authority.gate
                or not isinstance(gate, SpeakerGate)
                or not self._kws_speaker_authority_is_current(expected_authority)
            ):
                return tuple(
                    replace(item, status=_SpeakerPcmStatus.STALE) for item in prepared
                )
        identities = tuple(item.identity_pcm for item in prepared)
        try:
            self._reap_finished_owned_kws_speaker_inference()
            if expected_authority is not None:
                receipt = SpeakerGate.try_similarity_batch(
                    gate,
                    identities,
                    score_sample_rate,
                )
                if receipt is None:
                    return tuple(
                        replace(item, status=_SpeakerPcmStatus.BUSY)
                        for item in prepared
                    )
                if type(receipt) is not SpeakerSimilarityBatchReceipt:
                    raise TypeError("speaker batch receipt has an invalid type")
                similarities = receipt.similarities
                gate_threshold = receipt.authority.threshold
                if (
                    type(receipt.authority) is not SpeakerGateAuthority
                    or type(similarities) is not tuple
                    or len(similarities) != len(prepared)
                    or type(gate_threshold) is not float
                    or not math.isfinite(gate_threshold)
                    or not 0.0 <= gate_threshold <= 1.0
                    or not SpeakerGate.authority_is_current(
                        gate,
                        receipt.authority,
                    )
                ):
                    return tuple(
                        replace(item, status=_SpeakerPcmStatus.STALE)
                        for item in prepared
                    )
                if (
                    receipt.authority != expected_authority.gate_authority
                    or not self._kws_speaker_authority_is_current(expected_authority)
                ):
                    return tuple(
                        replace(item, status=_SpeakerPcmStatus.STALE)
                        for item in prepared
                    )
            else:
                if len(prepared) != 1:
                    return tuple(
                        replace(item, status=_SpeakerPcmStatus.UNAVAILABLE)
                        for item in prepared
                    )
                try_similarity = getattr(gate, "try_similarity", None)
                if not callable(try_similarity):
                    return (replace(prepared[0], status=_SpeakerPcmStatus.UNAVAILABLE),)
                raw_similarity = try_similarity(identities[0], score_sample_rate)
                if raw_similarity is None:
                    return (replace(prepared[0], status=_SpeakerPcmStatus.BUSY),)
                similarities = (float(raw_similarity),)
                gate_threshold = float(gate.threshold)
                receipt = None
            if expected_authority is not None:
                threshold = expected_authority.policy.accept_threshold
                reject_threshold = expected_authority.policy.reject_threshold
            else:
                configured_threshold = max(
                    0.0,
                    min(
                        1.0,
                        float(
                            getattr(
                                self.config,
                                "barge_word_cut_speaker_threshold",
                                gate_threshold,
                            )
                        ),
                    ),
                )
                threshold = (
                    max(gate_threshold, configured_threshold)
                    if bool(getattr(self.config, "speaker_gate_input", True))
                    else configured_threshold
                )
                reject_threshold = max(
                    0.0,
                    min(
                        threshold,
                        float(
                            getattr(
                                self.config,
                                "barge_word_cut_speaker_reject_threshold",
                                0.22,
                            )
                        ),
                    ),
                )
            if (
                not math.isfinite(threshold)
                or not 0.0 <= threshold <= 1.0
                or not math.isfinite(reject_threshold)
                or not 0.0 <= reject_threshold <= threshold
            ):
                raise ValueError("speaker policy threshold is invalid")
            decisions: list[_SpeakerPcmDecision] = []
            for item, raw_similarity in zip(prepared, similarities, strict=True):
                if type(raw_similarity) is not float:
                    raise TypeError("speaker similarity must be an exact float")
                similarity = raw_similarity
                if not math.isfinite(similarity) or not -1.0 <= similarity <= 1.0:
                    raise ValueError("speaker similarity is out of range")
                if similarity >= threshold:
                    status = _SpeakerPcmStatus.ACCEPT
                elif similarity > reject_threshold:
                    status = _SpeakerPcmStatus.DEFER
                else:
                    status = _SpeakerPcmStatus.REJECT
                decisions.append(
                    replace(
                        item,
                        status=status,
                        similarity=similarity,
                        threshold=threshold,
                        reject_threshold=reject_threshold,
                        authority=receipt,
                    )
                )
            return tuple(decisions)
        except Exception:  # noqa: BLE001 - explicit authority fails closed
            return tuple(
                replace(item, status=_SpeakerPcmStatus.ERROR) for item in prepared
            )

    def _word_cut_speaker_decision(
        self,
        *,
        min_sec: Optional[float] = None,
        identity_required: bool = False,
    ) -> str:
        """Return ``legacy``, ``defer``, ``accept``, or ``reject`` for a cut.

        Text cannot reliably distinguish a near-homophonic command from nonlinear
        TTS echo. When production requires speaker authority, use the compatible
        enrolled embedding on the bounded candidate PCM. Missing/error authority
        fails closed for generic talk-over when the optional filter is enabled.
        ``identity_required`` preserves ADR-0042 independently: a STOP-class
        control resembling current/recent TTS must obtain speaker authority even
        when generic word-cut is enrollment-free. Novel canonical controls remain
        immediate.
        """
        if not identity_required and not bool(
            getattr(self.config, "barge_word_cut_require_speaker", False)
        ):
            return "legacy"
        gate = self._speaker_gate
        st = self._wc_stats
        if gate is None or not gate.is_enrolled:
            st["speaker_unavailable"] = st.get("speaker_unavailable", 0) + 1
            if not st.get("_speaker_unavailable_warned"):
                st["_speaker_unavailable_warned"] = True
                log.warning(
                    "word-cut speaker authority unavailable; identity-gated cut deferred"
                )
            return "defer"
        required_sec = (
            float(min_sec)
            if min_sec is not None
            else float(getattr(self.config, "barge_word_cut_speaker_min_sec", 0.35))
        )
        min_samples = max(
            0,
            int(self.config.sample_rate * max(0.0, required_sec)),
        )
        if self._word_cut_candidate_samples <= 0 or (
            min_samples > 0 and self._word_cut_candidate_samples < min_samples
        ):
            st["speaker_deferred"] = st.get("speaker_deferred", 0) + 1
            return "defer"
        if not self._speaker_gate_warmed:
            st["speaker_cold_deferred"] = st.get("speaker_cold_deferred", 0) + 1
            if not st.get("_speaker_cold_warned"):
                st["_speaker_cold_warned"] = True
                log.warning(
                    "word-cut speaker authority not warmed; identity-gated cut deferred"
                )
            return "defer"
        if st.get("_speaker_error"):
            return "defer"
        retry_samples = max(
            1,
            int(
                self.config.sample_rate
                * max(
                    0.0,
                    float(
                        getattr(self.config, "barge_word_cut_speaker_retry_sec", 0.25)
                    ),
                )
            ),
        )
        last_decision = int(
            getattr(
                self,
                "_word_cut_speaker_last_decision_observed_samples",
                0,
            )
            or 0
        )
        if (
            last_decision > 0
            and self._word_cut_candidate_observed_samples - last_decision
            < retry_samples
        ):
            st["speaker_deferred"] = st.get("speaker_deferred", 0) + 1
            return "defer"
        try:
            candidate = np.concatenate(list(self._word_cut_candidate_pcm))
        except Exception:  # noqa: BLE001 - enrolled authority fails closed
            st["_speaker_error"] = True
            st["speaker_errors"] = st.get("speaker_errors", 0) + 1
            log.warning(
                "word-cut speaker decision failed; identity-gated cut deferred",
                exc_info=True,
            )
            return "defer"
        decision = self._score_explicit_speaker_pcm_batch(
            (candidate,),
            min_sec=required_sec,
        )[0]
        if decision.status in (
            _SpeakerPcmStatus.INSUFFICIENT,
            _SpeakerPcmStatus.COLD,
            _SpeakerPcmStatus.UNAVAILABLE,
            _SpeakerPcmStatus.BUSY,
        ):
            st["speaker_deferred"] = st.get("speaker_deferred", 0) + 1
            if decision.status is _SpeakerPcmStatus.BUSY:
                st["speaker_busy_deferred"] = st.get("speaker_busy_deferred", 0) + 1
            return "defer"
        if decision.status is _SpeakerPcmStatus.ERROR:
            st["_speaker_error"] = True
            st["speaker_errors"] = st.get("speaker_errors", 0) + 1
            log.warning("word-cut speaker decision failed; identity-gated cut deferred")
            return "defer"
        if decision.status is _SpeakerPcmStatus.STALE:
            return "defer"
        similarity = decision.similarity
        threshold = decision.threshold
        reject_threshold = decision.reject_threshold
        identity = decision.identity_pcm
        if (
            similarity is None
            or threshold is None
            or reject_threshold is None
            or identity is None
        ):
            st["_speaker_error"] = True
            st["speaker_errors"] = st.get("speaker_errors", 0) + 1
            return "defer"
        lst = st.setdefault("speaker_similarities", [])
        lst.append(round(similarity, 4))
        if len(lst) > 300:  # a very long reply can't grow unbounded
            del lst[:100]
        self._word_cut_speaker_last_decision_observed_samples = int(
            self._word_cut_candidate_observed_samples
        )
        accepted = decision.status is _SpeakerPcmStatus.ACCEPT
        if accepted:
            # Identity authorizes only the exact voiced/model-bounded PCM it saw.
            # Never let an older echo prefix or trimmed silence ride into normal
            # ASR behind a valid owner suffix.
            authorized = np.asarray(identity, dtype="float32").reshape(-1).copy()
            trimmed = max(0, self._word_cut_candidate_samples - authorized.size)
            self._word_cut_candidate_pcm = deque([authorized])
            self._word_cut_candidate_samples = int(authorized.size)
            self._word_cut_candidate_speaker_authorized = True
            if trimmed:
                st["pcm_trimmed_samples"] = st.get("pcm_trimmed_samples", 0) + trimmed
        ambiguous = decision.status is _SpeakerPcmStatus.DEFER
        if ambiguous:
            st["speaker_deferred"] = st.get("speaker_deferred", 0) + 1
            st["speaker_ambiguous"] = st.get("speaker_ambiguous", 0) + 1
        else:
            key = "speaker_accepts" if accepted else "speaker_rejects"
            st[key] = st.get(key, 0) + 1
        log.info(
            "word-cut speaker: decision=%s similarity=%.2f reject=%.2f "
            "threshold=%.2f pcm_ms=%d",
            "accept" if accepted else ("defer" if ambiguous else "reject"),
            similarity,
            reject_threshold,
            threshold,
            round(1000 * self._word_cut_candidate_samples / self.config.sample_rate),
        )
        if ambiguous:
            # The scored PCM is explicitly neither owner-authorized nor a clear
            # reject.  It may not ride ahead of a later owner-like suffix and be
            # replayed as if the later aggregate score attested every word.
            # Keep only the monotonic retry clock; the next decision must earn a
            # fresh minimum-duration PCM window from after this boundary.
            self._clear_word_cut_candidate(preserve_speaker_retry=True)
            self._word_cut_energy_run = 0
            st["speaker_ambiguous_candidate_clears"] = (
                st.get("speaker_ambiguous_candidate_clears", 0) + 1
            )
        return "accept" if accepted else ("defer" if ambiguous else "reject")

    def _word_cut_authority_min_words(self) -> int:
        """Lexical evidence required before a generic word-cut may fire.

        Lexical evidence must first prove that the playback recognizer heard
        something command-like rather than an empty or short garbled echo burst.
        Local floor values from zero through three therefore may not reopen the
        known 2-3-word echo failure, with or without optional speaker filtering.
        STOP-class controls are handled by their typed decision and do not use
        this floor.
        """
        configured_generic = int(getattr(self.config, "barge_word_cut_min_words", 4))
        optional_speaker_floor = (
            int(getattr(self.config, "barge_word_cut_speaker_min_words", 0))
            if bool(getattr(self.config, "barge_word_cut_require_speaker", False))
            else 0
        )
        return max(4, configured_generic, optional_speaker_floor)

    def _word_cut_new_text(self, text: str) -> str:
        """Text added after the most recent own-speech fold/burst boundary."""
        base = self._word_cut_base
        return text[len(base) :].strip() if base and text.startswith(base) else text

    def _clear_word_cut_tail_stage(self) -> None:
        self._word_cut_tail_staged = False
        self._word_cut_tail_words = 0
        self._word_cut_tail_text = ""
        self._word_cut_tail_deadline = 0.0
        self._word_cut_tail_vad_reset_ok = False

    def _drop_word_cut_tail(
        self, recognizer, detect_stream, *, reason: str, text: str = ""
    ) -> None:
        """Discard a non-authoritative playback tail and its throw-away stream."""
        try:
            if detect_stream is not None:
                recognizer.reset(detect_stream)
        except Exception:  # noqa: BLE001 - stream is discarded regardless
            if isinstance(recognizer, SherpaStreamingDecodeOwner):
                raise
            pass
        self._clear_word_cut_candidate()
        self._clear_word_cut_vad_preroll()
        self._clear_word_cut_tail_stage()
        self._word_cut_fed_stream = False
        self._word_cut_base = ""
        self._word_cut_quiet_run = 0
        self._word_cut_energy_run = 0
        words = [w for w in text.split() if any(ch.isalpha() for ch in w)]
        st = self._wc_stats
        st["tail_drops"] = st.get("tail_drops", 0) + 1
        key = f"tail_drop_{reason}"
        st[key] = st.get(key, 0) + 1
        log.info(
            "word-cut tail drop: reason=%s words=%d %r",
            reason,
            len(words),
            text[:80],
        )

    def _promote_word_cut_candidate(
        self,
        recognizer,
        detect_stream,
        normal_stream,
        *,
        reason: str,
        text: str,
    ) -> bool:
        """Move current-burst PCM into normal ASR + pending finalizer pre-roll.

        ``detect_stream`` is the dedicated playback stream, which may contain an
        own-echo prefix. The normal stream is reset and seeded exclusively from
        candidate PCM, so the final transcript cannot inherit that prefix. The
        same blocks remain pending for a one-shot splice into ``utterance``.
        """
        if not self._word_cut_candidate_pcm or self._word_cut_candidate_samples <= 0:
            return False
        if (getattr(self.config,"asr_stop_observer","")=="silero_raw_v4"
            and (not getattr(self,"_word_cut_candidate_input_bound",False)
                or not self._raw_input_cause_is_live(getattr(self,"_word_cut_candidate_input_cause",None)))):
            self._drop_word_cut_tail(recognizer,detect_stream,reason="input",text=text)
            return False
        blocks = list(self._word_cut_candidate_pcm)
        samples_n = self._word_cut_candidate_samples
        offline_recovery_authorized = bool(self._word_cut_candidate_speaker_authorized)
        input_cause=getattr(self,"_word_cut_candidate_input_cause",None)
        self._clear_word_cut_candidate()
        self._clear_word_cut_vad_preroll()

        replay_ok = normal_stream is not None
        if normal_stream is not None:
            try:
                recognizer.reset(normal_stream)
                for block in blocks:
                    normal_stream.accept_waveform(self.config.sample_rate, block)
                    while recognizer.is_ready(normal_stream):
                        recognizer.decode_stream(normal_stream)
            except Exception:  # noqa: BLE001 - the cut still wins; PCM reaches 2nd pass
                if isinstance(recognizer, SherpaStreamingDecodeOwner):
                    raise
                replay_ok = False
                self._wc_stats["handoff_replay_errors"] = (
                    self._wc_stats.get("handoff_replay_errors", 0) + 1
                )
                log.warning("word-cut %s handoff: normal-stream replay failed", reason)
                try:
                    recognizer.reset(normal_stream)
                except Exception:  # noqa: BLE001 - next live block may still recover
                    if isinstance(recognizer, SherpaStreamingDecodeOwner):
                        raise
                    pass
        self._word_cut_last_replay_ok = replay_ok

        # The detection stream is throw-away. Never reset it when a direct unit
        # caller supplied the same object as the normal stream.
        if (
            normal_stream is not None
            and detect_stream is not None
            and detect_stream is not normal_stream
        ):
            try:
                recognizer.reset(detect_stream)
            except Exception:  # noqa: BLE001 - it is discarded after this reply
                if isinstance(recognizer, SherpaStreamingDecodeOwner):
                    raise
                pass

        if (getattr(self.config,"asr_stop_observer","")=="silero_raw_v4"
            and not self._raw_input_cause_is_live(input_cause)):
            self._drop_word_cut_tail(recognizer,detect_stream,reason="input",text=text)
            return False
        if self._word_cut_pending_pcm:
            # This should be impossible (one handoff per reply), but replacing a
            # stale pending copy is safer than joining two users/turns together.
            self._wc_stats["pending_overwrites"] = (
                self._wc_stats.get("pending_overwrites", 0) + 1
            )
        self._word_cut_pending_pcm = deque(blocks)
        self._word_cut_pending_samples = samples_n
        self._word_cut_pending_input_cause=input_cause
        self._word_cut_pending_offline_recovery = offline_recovery_authorized
        self._clear_word_cut_tail_stage()
        self._word_cut_fed_stream = False
        self._word_cut_base = ""
        self._word_cut_quiet_run = 0
        self._word_cut_energy_run = 0

        words = [w for w in text.split() if any(ch.isalpha() for ch in w)]
        st = self._wc_stats
        st["handoffs"] = st.get("handoffs", 0) + 1
        st["preroll_samples"] = st.get("preroll_samples", 0) + samples_n
        if reason == "tail":
            st["tail_handoffs"] = st.get("tail_handoffs", 0) + 1
        log.info(
            "word-cut %s handoff: words=%d pcm_ms=%d replay=%s %r",
            reason,
            len(words),
            round(1000 * samples_n / self.config.sample_rate),
            replay_ok,
            text[:80],
        )
        return True

    def _finish_word_cut_reply(
        self, recognizer, detect_stream, normal_stream, *, now: Optional[float] = None
    ) -> bool:
        """Resolve playback-end state without weakening the four-word floor.

        Stop-class or floor-clearing text can hand off immediately. Novel 1-3-word
        text is only STAGED: the dedicated stream and PCM survive briefly, but
        normal ASR remains untouched until a VAD-active post-playback block adds
        another word. Empty, own, stale, or non-continuing tails are discarded.
        Returns True only for an immediate authoritative handoff.
        """
        if self._barge_in_fired_this_run:
            # The cut already promoted the authoritative owner PCM. Playback-stop
            # propagation is cross-thread; discard any detector residue captured
            # in that brief boundary without touching the pending handoff.
            self._clear_word_cut_candidate()
            self._clear_word_cut_vad_preroll()
            self._clear_word_cut_tail_stage()
            self._word_cut_fed_stream = False
            self._word_cut_base = ""
            self._word_cut_quiet_run = 0
            self._word_cut_energy_run = 0
            return False
        if not self._word_cut_fed_stream:
            self._clear_word_cut_candidate()
            self._clear_word_cut_tail_stage()
            self._word_cut_base = ""
            self._word_cut_quiet_run = 0
            self._word_cut_energy_run = 0
            return False

        text = ""
        try:
            text = (recognizer.get_result(detect_stream) or "").strip()
        except Exception:  # noqa: BLE001 - treat an unreadable tail as unsafe
            if isinstance(recognizer, SherpaStreamingDecodeOwner):
                raise
            self._wc_stats["decode_errors"] = self._wc_stats.get("decode_errors", 0) + 1
        new_text = self._word_cut_new_text(text)
        words = [w for w in new_text.split() if any(ch.isalpha() for ch in w)]
        reads_like_own = bool(new_text) and self._reads_like_own_speech(new_text)
        if self._verified_stop_enabled() and self._unconfirmed_stop_text(new_text):
            self._drop_word_cut_tail(recognizer, detect_stream, reason="unconfirmed_stop", text=new_text)
            return False
        stop = self._word_cut_stop_decision(
            new_text,
            text,
            reads_like_own_speech=reads_like_own,
        )
        debounce = max(
            1, int(getattr(self.config, "barge_word_cut_reset_quiet_blocks", 3))
        )
        if self._word_cut_quiet_run >= debounce:
            drop_reason = "stale"
        elif not words:
            # A fully folded own-speech partial has no NEW words by design; keep
            # that distinct from a recognizer that emitted nothing at all.
            drop_reason = "own" if text and self._word_cut_base else "empty"
        elif (
            not bool(getattr(self.config, "barge_word_cut_require_speaker", False))
            and reads_like_own
            and not stop.requested
        ):
            drop_reason = "own"
        elif not self._word_cut_candidate_pcm:
            drop_reason = "empty"
        else:
            floor = self._word_cut_authority_min_words()
            speaker_required = bool(
                getattr(self.config, "barge_word_cut_require_speaker", False)
            )
            stop_requested = stop.requested
            stop_needs_speaker = stop.needs_speaker
            speaker_decision = "legacy"
            generic_ready = not stop_requested and len(words) >= floor
            if stop_needs_speaker or (speaker_required and generic_ready):
                speaker_decision = self._word_cut_speaker_decision(
                    min_sec=(
                        float(
                            getattr(
                                self.config,
                                "barge_word_cut_stop_speaker_min_sec",
                                0.10,
                            )
                        )
                        if stop_needs_speaker
                        else None
                    ),
                    identity_required=stop_needs_speaker,
                )
            stop_authorized = stop_requested and (
                not stop_needs_speaker or speaker_decision == "accept"
            )
            generic_authorized = generic_ready and speaker_decision in (
                "legacy",
                "accept",
            )
            if stop_authorized or generic_authorized:
                return self._promote_word_cut_candidate(
                    recognizer,
                    detect_stream,
                    normal_stream,
                    reason="tail",
                    text=new_text,
                )
            if speaker_decision == "reject":
                drop_reason = "speaker"
            else:
                now = time.monotonic() if now is None else float(now)
                probation_sec = max(
                    float(self.config.block_sec),
                    float(getattr(self.config, "endpoint_max_silence_sec", 0.0) or 0.0),
                )
                self._word_cut_tail_staged = True
                self._word_cut_energy_run = 0
                self._word_cut_tail_words = len(words)
                self._word_cut_tail_text = new_text
                self._word_cut_tail_deadline = now + probation_sec
                # Do not inherit playback-time VAD hangover as proof of fresh
                # post-playback speech. A new VAD epoch must observe the continuing
                # user; the short PCM lookback below preserves its onset meanwhile.
                reset = getattr(self._vad, "reset", None)
                try:
                    if callable(reset):
                        reset()
                        self._word_cut_tail_vad_reset_ok = not bool(
                            self._vad.is_speech_detected()
                        )
                except Exception:  # noqa: BLE001 - no fresh epoch => fail closed
                    self._word_cut_tail_vad_reset_ok = False
                self._clear_word_cut_vad_preroll()
                self._wc_stats["tail_stages"] = self._wc_stats.get("tail_stages", 0) + 1
                log.info(
                    "word-cut tail staged: words=%d await_postplay_continuation %r",
                    len(words),
                    new_text[:80],
                )
                return False

        self._drop_word_cut_tail(
            recognizer, detect_stream, reason=drop_reason, text=new_text
        )
        return False

    def _word_cut_tail_probation_step(
        self,
        recognizer,
        detect_stream,
        normal_stream,
        samples,
        now: float,
    ) -> str:
        """Resolve a staged sub-floor tail from post-playback continuation.

        Returns ``waiting``, ``promoted``, or ``dropped``. Every block reaches the
        dedicated stream so its endpoint can fire; only VAD-active PCM joins the
        candidate. Generic authority requires both fresh lexical progress and the
        configured four-word floor; a typed STOP-class exception may resolve on
        its deliberately shorter evidence path.
        """
        if not self._word_cut_tail_staged:
            return "dropped"
        self._append_word_cut_vad_preroll(samples)
        self._vad.accept_waveform(samples)
        voiced = bool(self._vad.is_speech_detected())
        if voiced and self._word_cut_tail_vad_reset_ok:
            onset_blocks = list(self._word_cut_vad_preroll_pcm)
            self._clear_word_cut_vad_preroll()
            for block in onset_blocks:
                self._append_word_cut_candidate(block)
        text = ""
        decode_ok = True
        try:
            detect_stream.accept_waveform(self.config.sample_rate, samples)
            while recognizer.is_ready(detect_stream):
                recognizer.decode_stream(detect_stream)
            text = (recognizer.get_result(detect_stream) or "").strip()
        except Exception:  # noqa: BLE001 - endpoint/deadline still resolve safely
            if isinstance(recognizer, SherpaStreamingDecodeOwner):
                raise
            decode_ok = False
            self._wc_stats["decode_errors"] = self._wc_stats.get("decode_errors", 0) + 1
        new_text = self._word_cut_new_text(text)
        words = [w for w in new_text.split() if any(ch.isalpha() for ch in w)]
        speaker_required = bool(
            getattr(self.config, "barge_word_cut_require_speaker", False)
        )
        floor = self._word_cut_authority_min_words()
        if self._verified_stop_enabled() and self._unconfirmed_stop_text(new_text):
            return "waiting"
        stop = self._word_cut_stop_decision(
            new_text,
            text,
            reads_like_own_speech=self._reads_like_own_speech(new_text),
        )
        stop_requested = stop.requested
        stop_needs_speaker = stop.needs_speaker
        generic_ready = not stop_requested and len(words) >= floor
        continuation = (
            decode_ok
            and voiced
            and self._word_cut_tail_vad_reset_ok
            and (stop_requested or generic_ready)
        )
        if continuation:
            speaker_decision = (
                self._word_cut_speaker_decision(
                    min_sec=(
                        float(
                            getattr(
                                self.config,
                                "barge_word_cut_stop_speaker_min_sec",
                                0.10,
                            )
                        )
                        if stop_needs_speaker
                        else None
                    ),
                    identity_required=stop_needs_speaker,
                )
                if stop_needs_speaker or (speaker_required and generic_ready)
                else "legacy"
            )
            if speaker_decision == "reject":
                self._drop_word_cut_tail(
                    recognizer, detect_stream, reason="speaker", text=new_text
                )
                return "dropped"
            authorized = (
                (stop_requested and not stop_needs_speaker)
                or (stop_needs_speaker and speaker_decision == "accept")
                or (generic_ready and speaker_decision == "accept")
                or (
                    generic_ready
                    and speaker_decision == "legacy"
                    and not speaker_required
                    and not self._reads_like_own_speech(new_text)
                )
            )
            if authorized:
                self._wc_stats["tail_continuations"] = (
                    self._wc_stats.get("tail_continuations", 0) + 1
                )
                promoted=self._promote_word_cut_candidate(
                    recognizer,
                    detect_stream,
                    normal_stream,
                    reason="tail",
                    text=new_text,
                )
                # Only the raw-cause recipe can refuse a promotion here.
                return ("promoted" if promoted
                        or getattr(self.config, "asr_stop_observer", "") != "silero_raw_v4"
                        else "dropped")

        endpoint = False
        try:
            endpoint = bool(recognizer.is_endpoint(detect_stream))
        except Exception:  # noqa: BLE001 - deadline is the bounded fallback
            if isinstance(recognizer, SherpaStreamingDecodeOwner):
                raise
            pass
        if endpoint or now >= self._word_cut_tail_deadline:
            self._drop_word_cut_tail(
                recognizer,
                detect_stream,
                reason="no_continuation",
                text=self._word_cut_tail_text,
            )
            return "dropped"
        return "waiting"

    def _splice_word_cut_preroll(
        self, utterance: list, asr_utterance: Optional[list] = None
    ) -> int:
        """Splice pending pre-roll into finalizer PCM exactly once."""
        if not self._word_cut_pending_pcm:
            return 0
        blocks = list(self._word_cut_pending_pcm)
        samples_n = self._word_cut_pending_samples
        self._word_cut_pending_pcm.clear()
        self._word_cut_pending_samples = 0
        self._word_cut_pending_input_cause=None
        self._word_cut_pending_offline_recovery = False
        utterance.extend(blocks)
        if asr_utterance is not None:
            asr_utterance.extend(blocks)
        self._wc_stats["spliced_samples"] = (
            self._wc_stats.get("spliced_samples", 0) + samples_n
        )
        log.info(
            "word-cut pre-roll splice: pcm_ms=%d blocks=%d",
            round(1000 * samples_n / self.config.sample_rate),
            len(blocks),
        )
        return samples_n

    def _word_cut_energy_fallback_voiced(
        self,
        energy_samples,
        *,
        allow_admission: bool = True,
    ) -> bool:
        """Whether sustained calibrated near-end energy may supplement VAD.

        This is only an *ingest* decision for the lexical word-cut recognizer.
        It never fires a cut by level and is inert unless capture is on the
        already attested OS echo route and this capture epoch owns a complete,
        stable pre-gain calibration. ``energy_samples`` is in that same post-OS-
        EC, pre-InputAGC/pre-denoiser domain; processed ASR PCM is never compared
        against the pre-gain floor.
        """
        cal = getattr(self, "_last_calibration", None)
        agc = getattr(self, "_input_agc", None)
        try:
            enabled = bool(
                getattr(
                    self.config,
                    "barge_word_cut_energy_fallback_enabled",
                    False,
                )
            )
            margin_db = float(
                getattr(self.config, "barge_word_cut_energy_margin_db", 0.0)
            )
            block_sec = float(self.config.block_sec)
            calibrate_sec = float(self.config.input_calibrate_sec)
            floor = float((cal or {}).get("noise_floor_rms", 0.0) or 0.0)
            calibrated_blocks = int((cal or {}).get("n_blocks", 0) or 0)
            clipping = float((cal or {}).get("clipping_fraction", 1.0))
            minimum = int(getattr(self.config, "barge_word_cut_energy_min_blocks", 3))
        except (TypeError, ValueError, OverflowError):
            self._word_cut_energy_run = 0
            self._virtual_near_end_above = False
            return False
        if (
            not enabled
            or margin_db <= 0.0
            or not math.isfinite(margin_db)
            or agc is None
            or not bool(getattr(self.config, "input_calibrate", False))
            or not isinstance(cal, dict)
            or calibrate_sec <= 0.0
            or block_sec <= 0.0
            or not math.isfinite(calibrate_sec)
            or not math.isfinite(block_sec)
            or floor <= 0.0
            or not math.isfinite(floor)
            or clipping < 0.0
            or clipping > 0.02
            or not math.isfinite(clipping)
            or energy_samples is None
            or not bool(getattr(self, "_word_cut_route_verified", False))
        ):
            self._word_cut_energy_run = 0
            self._virtual_near_end_above = False
            return False

        expected_blocks = max(1, int(round(calibrate_sec / block_sec)))
        if calibrated_blocks < expected_blocks:
            self._word_cut_energy_run = 0
            self._virtual_near_end_above = False
            return False

        level = float(rms(energy_samples))
        # Bound a malformed local override before exponentiation; an absurdly
        # high margin should make the fallback unreachable, never crash capture.
        threshold = floor * (10.0 ** (min(120.0, margin_db) / 20.0))
        above = bool(math.isfinite(level) and level >= threshold)
        if self._virtual_audio_binder is not None:
            if above and not self._virtual_near_end_above:
                log.info("[autotest-route] near-end onset")
            self._virtual_near_end_above = above
        if not allow_admission:
            # Silero owns ingest for this block. The independent marker above is
            # still the harness capture-arrival clock, but neither debounce nor
            # fallback telemetry may warm on VAD-positive PCM.
            self._word_cut_energy_run = 0
            return False
        if above:
            self._word_cut_energy_run += 1
            st = self._wc_stats
            st["energy_above_floor"] = st.get("energy_above_floor", 0) + 1
            st["energy_run_max"] = max(
                st.get("energy_run_max", 0), self._word_cut_energy_run
            )
        else:
            self._word_cut_energy_run = 0
            return False

        minimum = max(1, minimum)
        if self._word_cut_energy_run < minimum:
            return False
        st = self._wc_stats
        st["energy_fallback_blocks"] = st.get("energy_fallback_blocks", 0) + 1
        if self._word_cut_energy_run == minimum:
            st["energy_fallback_starts"] = st.get("energy_fallback_starts", 0) + 1
        return True

    def _reset_word_cut_energy_epoch(self) -> None:
        """Drop fallback debounce and the private capture-onset edge latch."""

        self._word_cut_energy_run = 0
        self._virtual_near_end_above = False

    def _barge_word_cut_step(
        self,
        recognizer,
        stream,
        samples,
        now: float,
        *,
        normal_stream=None,
        energy_samples=None,
        playback_onset_at: Optional[float] = None,
        speaker_authority_available: Optional[bool] = None,
        allow_control_effect: bool = True,
        control_effect_guard: Optional[Callable[[], bool]] = None,
        capture_epoch: Optional[int] = None,
        diagnostic_span=None,
    ) -> bool:
        """One playback block on the continuous no-duck word-cut path. Feeds the
        recognizer THIS block (OS-cancelled mic, clean of the assistant's echo) and
        hard-cuts the instant enough NEW non-own-speech words appear since the burst
        started -- or a stop command. No ducking / no volume change: word CONTENT
        decides, not level. Returns True when it fired the cut."""
        st = self._wc_stats
        if self._barge_in_fired_this_run:
            # on_barge_in stops playback on another control path. Until `_speaking`
            # clears, later capture blocks can still enter this method; never let
            # them rebuild detector/candidate state and overwrite the promoted PCM.
            self._clear_word_cut_candidate()
            self._clear_word_cut_vad_preroll()
            self._word_cut_fed_stream = False
            self._word_cut_base = ""
            self._word_cut_energy_run = 0
            return False
        self._append_word_cut_vad_preroll(samples)
        # Feed the VAD THIS block BEFORE consulting it (live fix, run-20260706-
        # 231226): the word-cut branch `continue`s before the acoustic path's
        # accept_waveform, so nothing else updates the VAD during playback.
        # is_speech_detected() stayed frozen at its pre-reply (quiet) state and
        # the burst gate below starved the recognizer for the WHOLE reply --
        # zero words ever fed, so the live talk-over batch could not cut.
        # Mirrors the acoustic path's per-block accept.
        if self._vad is not None:
            self._vad.accept_waveform(samples)
        vad_voiced = bool(self._vad is not None and self._vad.is_speech_detected())
        # Evaluate the calibrated pre-gain threshold on every block so the
        # private harness sees the true capture-arrival edge. A real
        # Silero-positive block still needs no substitute and is explicitly
        # forbidden from warming a future fallback run.
        energy_voiced = self._word_cut_energy_fallback_voiced(
            energy_samples,
            allow_admission=not vad_voiced,
        )
        # Near-end evidence uses the same pre-gain domain as calibration. This is
        # the only valid comparison for distinguishing "voice never survived the
        # canceller" from "voice arrived but VAD never accepted it as speech".
        self._wc_window_update(energy_samples, now, vad_voiced=vad_voiced)
        # Bound accumulation to ONE speech burst: after ENOUGH CONSECUTIVE
        # VAD-quiet blocks (barge_word_cut_reset_quiet_blocks) reset the stream +
        # base so a prior burst's echo/user text can't pile up toward the word
        # floor and streaming prefix-revision can't flip text.startswith(base)
        # into feeding the whole reply's echo blob (the streaming recognizer never
        # self-resets during a reply). Debounced because the OS canceller gates
        # the near-end in and out during double-talk: a single quiet block is VAD
        # flicker mid-sentence, not a burst boundary, and the old hair-trigger
        # wiped the very words a talk-over had accumulated. Once a burst has fed
        # voiced PCM, its first one or two genuinely quiet blocks are fed only as
        # a bounded decoder flush. They never join candidate/speaker evidence;
        # the existing third-quiet reset remains the hard burst boundary.
        decode_blocks = None
        if not (vad_voiced or energy_voiced):
            st["skipped_quiet"] = st.get("skipped_quiet", 0) + 1
            self._word_cut_quiet_run += 1
            debounce = max(
                1, int(getattr(self.config, "barge_word_cut_reset_quiet_blocks", 3))
            )
            if self._word_cut_fed_stream and self._word_cut_quiet_run >= debounce:
                lost = ""
                try:
                    txt = (recognizer.get_result(stream) or "").strip()
                    base = self._word_cut_base
                    lost = (
                        txt[len(base) :].strip()
                        if base and txt.startswith(base)
                        else txt
                    )
                except Exception:  # noqa: BLE001 - telemetry is best-effort
                    if isinstance(recognizer, SherpaStreamingDecodeOwner):
                        raise
                    pass
                try:
                    recognizer.reset(stream)
                except Exception:  # noqa: BLE001 - reset is best-effort
                    if isinstance(recognizer, SherpaStreamingDecodeOwner):
                        raise
                    pass
                self._word_cut_fed_stream = False
                self._word_cut_base = ""
                self._word_cut_energy_run = 0
                self._clear_word_cut_candidate()
                self._clear_word_cut_vad_preroll()
                st["resets"] = st.get("resets", 0) + 1
                lost_words = [w for w in lost.split() if any(ch.isalpha() for ch in w)]
                if lost_words:
                    # A burst boundary wiped words a cut could have used -- the
                    # smoking gun for "user words swallowed by the reset".
                    st["dropped_words"] = st.get("dropped_words", 0) + len(lost_words)
                    log.info(
                        "word-cut burst reset: dropped %d word(s) %r",
                        len(lost_words),
                        lost[:60],
                    )
                return False
            # Do not let the first N-1 above-threshold blocks bypass the energy
            # fallback's consecutive-block admission merely because an earlier
            # burst left a recognizer stream alive. Only truly below-threshold
            # quiet may flush already-attested voiced content.
            if not self._word_cut_fed_stream or self._word_cut_energy_run:
                return False
            # This block was appended to the VAD lookback before the decision.
            # It may advance the decoder, but must never ride into a later
            # speaker/candidate window if speech resumes before the reset.
            self._clear_word_cut_vad_preroll()
            if self._word_cut_candidate_samples <= 0:
                return False
            flush_limit = min(2, max(0, debounce - 1))
            if self._word_cut_quiet_run > flush_limit:
                return False
            flush = np.asarray(samples, dtype="float32").reshape(-1)
            real_flush_samples = int(flush.size)
            if self._word_cut_quiet_run == 1:
                try:
                    flush_sec = float(
                        getattr(
                            self.config,
                            "barge_word_cut_decoder_flush_sec",
                            0.4,
                        )
                    )
                except (TypeError, ValueError, OverflowError):
                    flush_sec = 0.0
                if math.isfinite(flush_sec) and flush_sec > 0.0:
                    target = min(
                        int(self.config.sample_rate * 0.5),
                        max(
                            flush.size,
                            int(self.config.sample_rate * flush_sec),
                        ),
                    )
                    if target > flush.size:
                        flush = np.concatenate(
                            (
                                flush,
                                np.zeros(target - flush.size, dtype="float32"),
                            )
                        )
            decode_blocks = [flush]
            st["quiet_flush_blocks"] = st.get("quiet_flush_blocks", 0) + 1
            st["quiet_flush_samples"] = st.get("quiet_flush_samples", 0) + int(
                flush.size
            )
            st["quiet_flush_padding_samples"] = st.get(
                "quiet_flush_padding_samples", 0
            ) + max(0, int(flush.size) - real_flush_samples)
        else:
            self._word_cut_quiet_run = 0
            self._word_cut_fed_stream = True
            onset_blocks = list(self._word_cut_vad_preroll_pcm)
            self._clear_word_cut_vad_preroll()
            for block in onset_blocks:
                self._append_word_cut_candidate(block)
            decode_blocks = onset_blocks
            if len(onset_blocks) > 1:
                st["vad_preroll_blocks"] = st.get("vad_preroll_blocks", 0) + (
                    len(onset_blocks) - 1
                )
        st["fed"] = st.get("fed", 0) + len(decode_blocks)
        text = ""
        try:
            for block in decode_blocks:
                stream.accept_waveform(self.config.sample_rate, block)
                while recognizer.is_ready(stream):
                    recognizer.decode_stream(stream)
            text = (recognizer.get_result(stream) or "").strip()
        except Exception:  # noqa: BLE001 - decode errors must not break capture
            if isinstance(recognizer, SherpaStreamingDecodeOwner):
                raise
            # Without this trace a recognizer failure is indistinguishable from
            # "no user words" (the run-20260706-231226 lesson). Warn once per
            # reply; keep counting silently after that.
            st["decode_errors"] = st.get("decode_errors", 0) + 1
            if not st.get("_decode_warned"):
                st["_decode_warned"] = True
                log.warning("word-cut: recognizer decode failed during playback")
            return False
        new_text = self._word_cut_new_text(text)
        words = [w for w in new_text.split() if any(ch.isalpha() for ch in w)]
        if len(words) > st.get("max_words", 0):
            # Novel words appeared on the cancelled mic during playback -- the
            # positive half of the funnel. One line per per-reply high-water
            # mark, so a long reply cannot spam the bundle.
            st["max_words"] = len(words)
            log.info("word-cut trace: %d word(s) %r", len(words), new_text[:80])
        # SAME guards the acoustic path honours -- suppress the CUT only: one-cut-
        # per-run latch, debounce suppress window, post-speaking refractory (just-
        # cancelled tail), 0.4s playback-onset grace (reply-onset echo transient).
        grace = self.config.barge_in_playback_onset_grace_sec
        onset = (
            self._playback_onset_for_generation(getattr(self, "_playback_generation", 0))
            if playback_onset_at is None
            else playback_onset_at
        )
        if (
            self._barge_in_fired_this_run
            or now < self._barge_in_suppressed_until
            or self._in_post_speaking_refractory(now)
            or (grace > 0.0 and onset > 0.0 and now < onset + grace)
        ):
            st["guard_suppressed"] = st.get("guard_suppressed", 0) + 1
            # Suppressed playback audio is not future authority. In particular,
            # reply-onset echo accumulated during the grace window must not ride
            # ahead of a later owner suffix into the accepted speaker window or
            # normal-ASR handoff. A user already talking simply builds a fresh
            # bounded candidate once the guard expires.
            try:
                recognizer.reset(stream)
            except Exception:  # noqa: BLE001 - state still fails closed
                if isinstance(recognizer, SherpaStreamingDecodeOwner):
                    raise
                pass
            self._word_cut_fed_stream = False
            self._word_cut_base = ""
            self._word_cut_quiet_run = 0
            self._word_cut_energy_run = 0
            if self._word_cut_candidate_pcm:
                st["guard_candidate_clears"] = st.get("guard_candidate_clears", 0) + 1
            self._clear_word_cut_candidate()
            self._clear_word_cut_vad_preroll()
            return False
        # WORD-CUT floor (barge_word_cut_min_words, default 4) -- higher than the
        # shared min_words=2 because nonlinear-speaker echo transcribes as garbled
        # 2-3 word fragments that don't match the played text (so _reads_like_own_
        # speech can't reject them). A real talk-over sentence clears 4; a bare
        # "stop" cuts alone via is_stop_command.
        floor = self._word_cut_authority_min_words()
        reads_like_own = bool(new_text) and self._reads_like_own_speech(new_text)
        speaker_required = bool(
            getattr(self.config, "barge_word_cut_require_speaker", False)
        )
        if self._verified_stop_enabled() and self._unconfirmed_stop_text(new_text):
            return False
        stop = self._word_cut_stop_decision(
            new_text,
            text,
            reads_like_own_speech=reads_like_own,
        )
        stop_requested = bool(text) and stop.requested
        stop_needs_speaker = bool(text) and stop.needs_speaker
        speaker_decision = "legacy"
        generic_ready = not stop_requested and len(words) >= floor
        if stop_needs_speaker or (speaker_required and generic_ready):
            if speaker_authority_available is False:
                speaker_decision = "unavailable"
            else:
                speaker_decision = self._word_cut_speaker_decision(
                    min_sec=(
                        float(
                            getattr(
                                self.config,
                                "barge_word_cut_stop_speaker_min_sec",
                                0.10,
                            )
                        )
                        if stop_needs_speaker
                        else None
                    ),
                    identity_required=stop_needs_speaker,
                )
        confirmed = (
            (stop_requested and not stop_needs_speaker)
            or (stop_needs_speaker and speaker_decision == "accept")
            or (generic_ready and speaker_decision == "accept")
            or (
                generic_ready
                and bool(new_text)
                and speaker_decision == "legacy"
                and not reads_like_own
            )
        )
        if not confirmed:
            if speaker_decision == "reject":
                # A compatible enrolled gate identified non-owner playback-time
                # voice. Reset the throw-away detector stream instead of carrying
                # its unstable prefix forward: a later owner command then starts
                # with clean text and PCM, even if echo ASR revises every token.
                try:
                    recognizer.reset(stream)
                except Exception:  # noqa: BLE001 - state still fails closed
                    if isinstance(recognizer, SherpaStreamingDecodeOwner):
                        raise
                    pass
                self._word_cut_fed_stream = False
                self._word_cut_base = ""
                self._word_cut_energy_run = 0
                st["speaker_resets"] = st.get("speaker_resets", 0) + 1
                if self._word_cut_candidate_pcm:
                    st["candidate_clears"] = st.get("candidate_clears", 0) + 1
                self._clear_word_cut_candidate()
                self._clear_word_cut_vad_preroll()
                return False
            if speaker_required:
                # Under enrolled authority, lexical similarity is never allowed
                # to discard an owner command before enough PCM exists to decide.
                # The candidate remains bounded by the utterance cap/quiet reset.
                return False
            # Fold pure-echo text (reads as own speech) into the base so it can't
            # pile up and swamp the next block's novelty test; a real user (novel)
            # is NOT folded -> their words accumulate toward the floor.
            if new_text and reads_like_own:
                st["own_folds"] = st.get("own_folds", 0) + 1
                self._word_cut_base = text
                self._word_cut_energy_run = 0
                # The detection stream may retain this echo as a prefix, but PCM
                # promoted into normal ASR must begin AFTER the fold.
                if self._word_cut_candidate_pcm:
                    st["candidate_clears"] = st.get("candidate_clears", 0) + 1
                self._clear_word_cut_candidate()
            elif not new_text and self._word_cut_base:
                self._trim_word_cut_candidate_to_lookback()
            return False
        if not allow_control_effect or (
            control_effect_guard is not None and not control_effect_guard()
        ):
            return False
        if (getattr(self.config,"asr_stop_observer","")=="silero_raw_v4"
            and (not getattr(self,"_word_cut_candidate_input_bound",False)
                or not self._raw_input_cause_is_live(getattr(self,"_word_cut_candidate_input_cause",None)))):
            self._drop_word_cut_tail(recognizer,stream,reason="input",text=new_text)
            return False
        # Virtual route proof can be revoked by its monitor concurrently with
        # capture. Its lock makes the final proof check and user-visible cut one
        # linearized authority action: a loss that started first wins and blocks
        # the callback; a loss that starts later observes an already-valid cut.
        route_guard = (
            self._virtual_route_failure_lock
            if self._virtual_audio_binder is not None
            else nullcontext()
        )
        with route_guard:
            route_valid = bool(self._word_cut_route_verified)
            if self._virtual_audio_binder is not None:
                route_valid = bool(
                    route_valid
                    and not self._virtual_route_failure
                    and not self._virtual_route_failure_in_progress
                )
            if not route_valid:
                try:
                    recognizer.reset(stream)
                except Exception:  # noqa: BLE001 - revoked route fails closed
                    if isinstance(recognizer, SherpaStreamingDecodeOwner):
                        raise
                    pass
                self._word_cut_fed_stream = False
                self._word_cut_base = ""
                self._word_cut_energy_run = 0
                self._clear_word_cut_candidate()
                self._clear_word_cut_vad_preroll()
                st["route_revoked"] = st.get("route_revoked", 0) + 1
                return False

            raw_cause_mode = getattr(self.config, "asr_stop_observer", "") == "silero_raw_v4"
            if not raw_cause_mode:
                st["cuts"] = st.get("cuts", 0) + 1
            # Seed the CLEAN normal stream from candidate USER PCM before firing.
            # The dedicated detection stream may contain a folded own-echo prefix
            # and is discarded by the handoff.
            promoted=self._promote_word_cut_candidate(
                recognizer, stream, normal_stream, reason="cut", text=new_text
            )
            if raw_cause_mode:
                if not promoted:
                    return False
                st["cuts"] = st.get("cuts", 0) + 1
            self._barge_in_fired_this_run = True
            self._barge_in_suppressed_until = now + max(
                0.0, self.config.barge_in_suppress_sec
            )
            log.info("barge-in confirmed by speech (word-cut): %r", new_text[:80])
            if not self._capture_callback_is_current():
                return False
            if not self._emit_capture_callback(
                self._cb.on_metric, "barge_in_confirmed"
            ):
                return False
            # Keep the exact legacy log line so run-bundle tooling (grep
            # "barge-in detected") sees word-cut barges too.
            log.info("barge-in detected")
            pending_sec = float(self._word_cut_pending_samples) / float(
                self.config.sample_rate
            )
            if not self._emit_barge_in_callback(
                detected_at=now,
                speech_start_at=max(0.0, now - pending_sec),
                capture_epoch=capture_epoch,
                diagnostic_span=diagnostic_span,
                **({"input_cause":getattr(self,"_word_cut_pending_input_cause",None),"input_cause_bound":True}
                    if getattr(self.config,"asr_stop_observer","")=="silero_raw_v4" else {}),
            ):
                return False
            return True

    def _wc_window_update(
        self, energy_samples, now: float, *, vad_voiced: Optional[bool] = None
    ) -> None:
        """Accumulate the ~2s near-end evidence window while word-cut is live and
        emit one "word-cut near-end:" INFO line per window: post-OS-EC, pre-gain
        mic RMS (avg + peak), the VAD-active fraction, and its calibrated floor.
        This is the capture-side ground truth the failed live batch lacked --
        rms above floor with vad_frac ~0 says the canceller passed energy the
        VAD never accepted as speech; rms at the floor says the near-end never
        survived capture at all. Capture-thread only; scalar math per block."""
        if energy_samples is None:
            return
        w = self._wc_win
        if not w:
            w.update(start=now, rms_sum=0.0, rms_peak=0.0, blocks=0, vad=0)
        r = float(rms(energy_samples))
        w["rms_sum"] += r
        w["rms_peak"] = max(w["rms_peak"], r)
        w["blocks"] += 1
        if (
            bool(vad_voiced)
            if vad_voiced is not None
            else bool(self._vad is not None and self._vad.is_speech_detected())
        ):
            w["vad"] += 1
        if now - w["start"] < 2.0:
            return
        blocks = max(1, int(w["blocks"]))
        avg = w["rms_sum"] / blocks
        vad_frac = w["vad"] / blocks
        cal = self._last_calibration or {}
        floor = float(cal.get("noise_floor_rms", 0.0) or 0.0)
        log.info(
            "word-cut near-end: rms_avg=%.4f rms_peak=%.4f vad_frac=%.2f "
            "floor=%.4f blocks=%d",
            avg,
            w["rms_peak"],
            vad_frac,
            floor,
            blocks,
        )
        st = self._wc_stats
        st.setdefault("win_rms", []).append(round(avg, 5))
        if len(st["win_rms"]) > 300:  # a very long reply can't grow unbounded
            del st["win_rms"][:100]
        self._wc_win = {}

    def _emit_word_cut_funnel(self) -> None:
        """One INFO line per reply summarizing the ADR-0013 word-cut funnel:
        blocks fed vs VAD-skipped, burst resets (+ words they dropped), the
        per-reply word high-water mark, own-speech folds, guard suppressions,
        decode errors, cuts, and near-end RMS percentiles. Every count of zero
        is meaningful: fed=0 means the VAD gate starved the recognizer (the
        run-20260706-231226 failure mode); max_words=0 with rms above floor
        means the recognizer transcribed nothing from real energy."""
        st = self._wc_stats
        wins = st.get("win_rms") or []
        p50 = p95 = 0.0
        if wins:
            ordered = sorted(wins)
            p50 = ordered[len(ordered) // 2]
            p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
        # Owner-vs-echo speaker-similarity distribution for this reply. Only
        # appended when at least one word-cut speaker decision scored a
        # similarity -- the funnel line must stay byte-identical (for existing
        # log-parsing tests) on replies where speaker gating never ran.
        sims = st.get("speaker_similarities") or []
        sim_fmt = ""
        sim_args: tuple = ()
        if sims:
            ordered_sims = sorted(sims)
            sim_p50 = ordered_sims[len(ordered_sims) // 2]
            sim_p95 = ordered_sims[
                min(len(ordered_sims) - 1, int(len(ordered_sims) * 0.95))
            ]
            sim_fmt = (
                " speaker_sim_p50=%.4f speaker_sim_p95=%.4f "
                "speaker_sim_min=%.4f speaker_sim_max=%.4f speaker_sim_n=%d"
            )
            sim_args = (
                sim_p50,
                sim_p95,
                ordered_sims[0],
                ordered_sims[-1],
                len(sims),
            )
        log.info(
            "word-cut funnel: fed=%d skipped_quiet=%d quiet_flush=%d "
            "quiet_flush_ms=%d quiet_flush_pad_ms=%d energy_above=%d "
            "energy_fallback=%d energy_starts=%d energy_run_max=%d "
            "resets=%d dropped_words=%d "
            "max_words=%d own_folds=%d guard_suppressed=%d decode_errors=%d "
            "cuts=%d nearend_rms_p50=%.4f nearend_rms_p95=%.4f "
            "handoffs=%d tail_handoffs=%d tail_drops=%d tail_stages=%d "
            "tail_continuations=%d preroll_samples=%d spliced_samples=%d "
            "pcm_trimmed_samples=%d replay_errors=%d "
            "speaker_accepts=%d speaker_rejects=%d speaker_deferred=%d "
            "speaker_unavailable=%d speaker_cold_deferred=%d "
            "speaker_errors=%d speaker_resets=%d" + sim_fmt,
            st.get("fed", 0),
            st.get("skipped_quiet", 0),
            st.get("quiet_flush_blocks", 0),
            round(1000 * st.get("quiet_flush_samples", 0) / self.config.sample_rate),
            round(
                1000
                * st.get("quiet_flush_padding_samples", 0)
                / self.config.sample_rate
            ),
            st.get("energy_above_floor", 0),
            st.get("energy_fallback_blocks", 0),
            st.get("energy_fallback_starts", 0),
            st.get("energy_run_max", 0),
            st.get("resets", 0),
            st.get("dropped_words", 0),
            st.get("max_words", 0),
            st.get("own_folds", 0),
            st.get("guard_suppressed", 0),
            st.get("decode_errors", 0),
            st.get("cuts", 0),
            p50,
            p95,
            st.get("handoffs", 0),
            st.get("tail_handoffs", 0),
            st.get("tail_drops", 0),
            st.get("tail_stages", 0),
            st.get("tail_continuations", 0),
            st.get("preroll_samples", 0),
            st.get("spliced_samples", 0),
            st.get("pcm_trimmed_samples", 0),
            st.get("handoff_replay_errors", 0),
            st.get("speaker_accepts", 0),
            st.get("speaker_rejects", 0),
            st.get("speaker_deferred", 0),
            st.get("speaker_unavailable", 0),
            st.get("speaker_cold_deferred", 0),
            st.get("speaker_errors", 0),
            st.get("speaker_resets", 0),
            *sim_args,
        )
        self._wc_stats = {}
        self._wc_win = {}

    def _reads_like_own_speech(self, text: str) -> bool:
        """Does confirm-window text read as the assistant's own (ducked) echo?

        Token-overlap against the recently synthesized sentences: when most of
        the transcribed words appear in something the assistant just said, the
        recognizer is hearing the speaker, not the user. Conservative on ties --
        an empty/inaudible transcription is treated as echo (not confirmation)."""
        words = set(re.findall(r"[a-z']+", text.lower()))
        if not words:
            return True
        candidates = (getattr(self, "_now_playing", ""),) + tuple(
            getattr(self, "_recent_spoken", ())
        )
        for spoken in candidates:
            spoken_words = set(re.findall(r"[a-z']+", str(spoken).lower()))
            if spoken_words and len(words & spoken_words) / len(words) >= 0.6:
                return True
        return False

    def _barge_in_fire_eligible(
        self,
        samples,
        mic_raw=None,
        *,
        now: Optional[float] = None,
        playback_onset_at: Optional[float] = None,
        playback_level: Optional[float] = None,
    ) -> bool:
        """Whether this block may *start/continue* arming a barge-in.

        Combines the one-per-run latch with the VAD + coherence/level gate.
        ``samples`` is the post-AEC block (VAD + level-floor fallback); ``mic_raw``
        is the RAW pre-AEC block the coherence detector needs (it defaults to
        ``samples`` for single-arg callers/tests). Factored out of the capture loop
        so the latch behaviour is unit-testable without an audio device. The latch
        (``_barge_in_fired_this_run``) hard-caps a speaking run to a single
        interrupt: open speakers with no AEC make the VAD re-fire many times per
        utterance on the assistant's own echo, and without the latch each one
        re-cancels the (already-cancelled) turn. The latch is reset on the
        silent->speaking transition in ``_playback_loop`` so a genuinely new
        interruption still fires."""
        if self._barge_in_fired_this_run:
            return False
        # L3 playback-onset grace: while within the grace window of this reply's
        # first audible sample, the echo-coherence reference ring is still filling
        # and reads the assistant's OWN echo as a barge. Suppress here -- the one
        # chokepoint every fire path crosses -- WITHOUT stopping reference ingest /
        # chart learning (those run earlier), so the detector is calibrated the
        # instant the window lifts. A real talk-over past the window still fires.
        grace = self.config.barge_in_playback_onset_grace_sec
        # Inline fixtures may lack generation-bound onset facts; the helper
        # preserves their injected scalar or a missing stamp's inert 0.0.
        onset = (
            self._playback_onset_for_generation(getattr(self, "_playback_generation", 0))
            if playback_onset_at is None
            else playback_onset_at
        )
        decision_at = time.monotonic() if now is None else now
        if grace > 0.0 and onset > 0.0 and decision_at < onset + grace:
            return False
        if self._vad is None or not self._vad.is_speech_detected():
            return False
        return self._looks_like_user(
            samples,
            mic_raw,
            playback_level=playback_level,
        )

    def note_barge_in_storm(self) -> None:
        """Hook for the watchdog: a barge-in storm was detected (gate flapping,
        likely TTS leaking into the mic). Arm the debounce window so the rapid
        repeats collapse into one interrupt instead of a rattling string of
        them. Safe to call from the watchdog thread (single float write)."""
        self._barge_in_suppressed_until = time.monotonic() + max(
            0.0, self.config.barge_in_suppress_sec
        )

    def _final_above_floor(self, samples) -> bool:
        """L1 echo gate: True iff this completed final stands clearly above the
        device's LEARNED echo/quiet floor -- i.e. it is real speech, not the
        assistant's own residual echo or ambient noise the recognizer turned into
        words. The reference is ``max(_ambient_rms, _playback_floor_rms)``: an
        echo-borne final sits AT the playback residual-echo floor and an ambient-
        noise final at the quiet floor, while real speech is many dB above BOTH.
        Both floors are learned online per device/room, so the bar is RELATIVE (a
        dB margin), never an absolute RMS. Fail OPEN until a floor is learned (cold
        start) so the first real turn is never dropped; disabled when
        ``final_floor_margin_db <= 0`` (the dataclass default).

        NB a learned floor exists only when AEC is on (``_playback_floor_rms``) or
        ``input_loudness_margin_db > 0`` (``_ambient_rms``); with NEITHER the gate
        is inert (fail-open) -- fine for an echo-free setup, and ``_build`` logs a
        warning if the gate is configured ON with no source. The open-speaker
        configs that actually cascade run AEC, so the gate is live exactly there."""
        margin = self.config.final_floor_margin_db
        if margin <= 0.0:
            return True
        floor = max(self._ambient_rms, self._playback_floor_rms)
        if floor <= 0.0:
            return True
        return loudness_admits(rms(samples), floor, margin_db=margin)

    def _in_post_speaking_refractory(self, now: float) -> bool:
        """L2: True while within ``barge_in_refractory_sec`` of the last
        ``_speaking``->clear (a turn ended or a barge cancelled it). Used to
        suppress a re-fired barge-in on the just-cancelled utterance's echo TAIL.
        ``barge_in_refractory_sec <= 0`` disables it (the deadline is then never in
        the future, since ``_last_speaking_end`` is a past stamp)."""
        return now < self._last_speaking_end + self.config.barge_in_refractory_sec

    def _speaker_decision_for_final(self, samples) -> _FinalSpeakerDecision:
        """Return admission separately from an explicit identity verdict.

        Disabled/unavailable/error paths remain usable but UNKNOWN. A loudness
        rescue may admit a clip whose enrolled-speaker comparison REJECTED it;
        that distinction is security-relevant and must survive into the typed
        final rather than being flattened into one truthy admission boolean.
        """
        if not self.config.speaker_gate_input:
            return _FinalSpeakerDecision(True, OwnerVerification.UNKNOWN)
        gate = self._speaker_gate
        if gate is None or not gate.is_enrolled:
            return _FinalSpeakerDecision(True, OwnerVerification.UNKNOWN)
        # Enrollment strips its fixed recording head/tail before embedding. Use
        # the identical voiced envelope here so bounded ASR pre-roll and endpoint
        # padding do not move live speech into a different identity domain. The
        # echo-floor decision deliberately ran on the untrimmed owned segment.
        try:
            identity_samples = trim_to_voiced_region(samples, self.config.sample_rate)
            self._reap_finished_owned_kws_speaker_inference()
            exact_similarity = getattr(gate, "try_verification_similarity", None)
            if callable(exact_similarity):
                similarity = exact_similarity(identity_samples, self.config.sample_rate)
                if similarity is None or not math.isfinite(float(similarity)):
                    self._emit_capture_callback(
                        self._cb.on_metric, "speaker_gate_unusable_fail_open"
                    )
                    return _FinalSpeakerDecision(True, OwnerVerification.UNKNOWN)
                accepted = float(similarity) >= float(gate.threshold)
                exact_verdict = True
            else:
                # A legacy/custom gate without process-wide nonblocking
                # admission must never queue behind a retained KWS call. Final
                # admission remains fail-open but cannot mint owner authority.
                self._emit_capture_callback(
                    self._cb.on_metric, "speaker_gate_unusable_fail_open"
                )
                return _FinalSpeakerDecision(True, OwnerVerification.UNKNOWN)
        except Exception:  # noqa: BLE001 - identity failure must never eat owner speech
            log.warning(
                "speaker-ID decision failed; admitting final (fail-open)",
                exc_info=True,
            )
            try:
                self._emit_capture_callback(
                    self._cb.on_metric, "speaker_gate_error_fail_open"
                )
            except Exception:  # noqa: BLE001 - observability is best-effort
                pass
            return _FinalSpeakerDecision(True, OwnerVerification.UNKNOWN)
        if accepted:
            return _FinalSpeakerDecision(
                True,
                (
                    OwnerVerification.VERIFIED
                    if exact_verdict
                    else OwnerVerification.UNKNOWN
                ),
            )
        # Identity DIPPED. The optional loudness gate can still admit a LOUD
        # near-field speaker (the user close to the mic) -- so a wavering embedding
        # never wrongly drops the user. Only when configured (margin > 0); otherwise
        # identity-only (unchanged).
        if self._input_loudness_margin_db > 0.0:
            return _FinalSpeakerDecision(
                loudness_admits(
                    rms(identity_samples),
                    self._ambient_rms,
                    margin_db=self._input_loudness_margin_db,
                ),
                OwnerVerification.REJECTED,
            )
        return _FinalSpeakerDecision(False, OwnerVerification.REJECTED)

    def _should_act_on_final(self, samples) -> bool:
        """Compatibility predicate for tests/adapters needing admission only."""
        return self._speaker_decision_for_final(samples).admitted
