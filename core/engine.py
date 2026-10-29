from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Callable, Optional

from always_on_agent.acoustic import AcousticLineage
from always_on_agent.input_causes import InputObservationPort, SourceCause


def _noop(*_args, **_kwargs) -> None:
    pass


def _noop_text(*_args, **_kwargs) -> None:
    pass



class OutputState(str, Enum):
    """Fixed output-only lifecycle; capture liveness is independent."""

    READY = "ready"
    UNAVAILABLE = "unavailable"
    RECOVERABLE = "recoverable"
    POISONED = "poisoned"
    STOPPED = "stopped"


class PlaybackOutcome(str, Enum):
    """Terminal result for one opt-in tracked speech fragment."""

    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    DROPPED = "dropped"
    FAILED = "failed"


class OwnerVerification(str, Enum):
    """Speaker-identity verdict attached to one final transcript.

    ``UNKNOWN`` includes every fail-open/advisory admission path.  Only a
    completed enrolled-speaker comparison may produce ``VERIFIED``; a rejected
    final is normally dropped before it reaches the runtime.
    """

    UNKNOWN = "unknown"
    VERIFIED = "verified"
    REJECTED = "rejected"


class TranscriptAbortReason(str, Enum):
    """Why a typed acoustic turn ended without a final transcript."""

    ABANDONED = "abandoned"
    BACKPRESSURE = "backpressure"
    CAPTURE_RECOVERY = "capture_recovery"
    DECODE_ERROR = "decode_error"
    ECHO_REJECTED = "echo_rejected"
    EMPTY_FINAL = "empty_final"
    INPUT_REJECTED = "input_rejected"
    INTERNAL_ERROR = "internal_error"
    SHUTDOWN = "shutdown"
    SPEAKER_REJECTED = "speaker_rejected"


@dataclass(frozen=True)
class FinalTranscript:
    """A final ASR transcript plus explicit input provenance.

    The legacy text-only callback remains available for engines that cannot
    attest identity.  Those inputs intentionally arrive as UNKNOWN/unverified.
    """

    text: str
    owner_verification: OwnerVerification = OwnerVerification.UNKNOWN
    origin: str = "unknown"
    acoustic: Optional[AcousticLineage] = None
    revision: int = 0
    input_cause: SourceCause | None = None

    def __post_init__(self) -> None:
        if self.input_cause is not None and type(self.input_cause) is not SourceCause:
            raise TypeError("input_cause must be a SourceCause or None")
        if self.acoustic is not None and not isinstance(
            self.acoustic, AcousticLineage
        ):
            raise TypeError("acoustic must be an AcousticLineage or None")
        if isinstance(self.revision, bool) or not isinstance(self.revision, int):
            raise TypeError("revision must be an integer")
        if self.revision < 0:
            raise ValueError("revision must be non-negative")
        if self.acoustic is None and self.revision != 0:
            raise ValueError("revision requires acoustic lineage")

    @property
    def owner_verified(self) -> bool:
        return self.owner_verification is OwnerVerification.VERIFIED


@dataclass(frozen=True)
class PartialTranscript:
    """A provisional ASR transcript with acoustic correlation."""

    text: str
    acoustic: Optional[AcousticLineage] = None
    revision: int = 0

    def __post_init__(self) -> None:
        if self.acoustic is not None and not isinstance(
            self.acoustic, AcousticLineage
        ):
            raise TypeError("acoustic must be an AcousticLineage or None")
        if isinstance(self.revision, bool) or not isinstance(self.revision, int):
            raise TypeError("revision must be an integer")
        if self.revision < 0:
            raise ValueError("revision must be non-negative")
        if self.acoustic is None and self.revision != 0:
            raise ValueError("revision requires acoustic lineage")


@dataclass(frozen=True)
class AcousticSignal:
    """A non-text acoustic event such as a confirmed barge-in."""

    acoustic: Optional[AcousticLineage] = None
    revision: int = 0
    detected_at: Optional[float] = None
    input_cause: SourceCause | None = None

    def __post_init__(self) -> None:
        if self.input_cause is not None and type(self.input_cause) is not SourceCause:
            raise TypeError("input_cause must be a SourceCause or None")
        if self.acoustic is not None and not isinstance(
            self.acoustic, AcousticLineage
        ):
            raise TypeError("acoustic must be an AcousticLineage or None")
        if isinstance(self.revision, bool) or not isinstance(self.revision, int):
            raise TypeError("revision must be an integer")
        if self.revision < 0:
            raise ValueError("revision must be non-negative")
        if self.acoustic is None and self.revision != 0:
            raise ValueError("revision requires acoustic lineage")
        if self.detected_at is not None and (
            isinstance(self.detected_at, bool)
            or not isinstance(self.detected_at, (int, float))
            or not math.isfinite(float(self.detected_at))
            or float(self.detected_at) < 0.0
        ):
            raise ValueError("detected_at must be a finite non-negative clock")


class StopBoundaryKind(str, Enum):
    """Producer-owned complete-source boundary, never a partial text marker."""

    ASR_ENDPOINT = "asr_endpoint"
    VAD_END = "vad_end"
    SOURCE_COMPLETE = "source_complete"


@dataclass(frozen=True)
class VerifiedStopResult:
    """A complete two-recognizer proposal; only runtime may claim its cause.

    Producer still owns floor/speaker/echo/source proof. This DTO grants no
    action/owner trust, and its strings are excluded from routine repr.
    """

    raw_text: str = field(repr=False)
    verifier_text: str = field(repr=False)
    acoustic: AcousticLineage
    revision: int
    input_cause: SourceCause
    boundary: StopBoundaryKind
    owned_samples: int
    sample_rate: int
    speaker_verification: OwnerVerification = OwnerVerification.UNKNOWN

    def __post_init__(self) -> None:
        if any(type(t) is not str or not t or len(t) > 4096 for t in (self.raw_text, self.verifier_text)):
            raise ValueError("verified STOP text is invalid")
        if type(self.input_cause) is not SourceCause or not isinstance(self.acoustic, AcousticLineage):
            raise TypeError("verified STOP source identity is invalid")
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError("verified STOP revision is invalid")
        if type(self.boundary) is not StopBoundaryKind or type(self.speaker_verification) is not OwnerVerification:
            raise TypeError("verified STOP boundary or speaker verdict is invalid")
        if (type(self.owned_samples) is not int or self.owned_samples <= 0
            or type(self.sample_rate) is not int or self.sample_rate <= 0):
            raise ValueError("verified STOP PCM ownership is invalid")


@dataclass(frozen=True)
class CommandDetection:
    """An engine-detected control phrase and its optional acoustic lineage."""

    text: str
    acoustic: Optional[AcousticLineage] = None
    revision: int = 0

    def __post_init__(self) -> None:
        if self.acoustic is not None and not isinstance(
            self.acoustic, AcousticLineage
        ):
            raise TypeError("acoustic must be an AcousticLineage or None")
        if isinstance(self.revision, bool) or not isinstance(self.revision, int):
            raise TypeError("revision must be an integer")
        if self.revision < 0:
            raise ValueError("revision must be non-negative")
        if self.acoustic is None and self.revision != 0:
            raise ValueError("revision requires acoustic lineage")


@dataclass(frozen=True)
class TranscriptAbort:
    """Terminal acoustic event for a turn that intentionally produced no text."""

    acoustic: AcousticLineage
    revision: int
    reason: TranscriptAbortReason

    def __post_init__(self) -> None:
        if not isinstance(self.acoustic, AcousticLineage):
            raise TypeError("acoustic must be an AcousticLineage")
        if isinstance(self.revision, bool) or not isinstance(self.revision, int):
            raise TypeError("revision must be an integer")
        if self.revision < 0:
            raise ValueError("revision must be non-negative")
        if not isinstance(self.reason, TranscriptAbortReason):
            raise TypeError("reason must be a TranscriptAbortReason")


@dataclass(frozen=True)
class SpeechStyle:
    """Engine-independent, immutable synthesis hints for one fragment.

    The values stay symbolic until an engine resolves them against its local
    voice/emotion configuration.  A missing field means "use the engine
    default"; callers snapshot the effective style before queueing so later
    reply changes cannot restyle an already-admitted fragment.
    """

    voice: Optional[str] = None
    emotion: Optional[str] = None
    rate: Optional[float] = None


@dataclass(frozen=True)
class TrackedSpeech:
    """One engine-independent text fragment whose playback is tracked.

    ``fragment_id`` is an opaque, runtime-owned identifier.  Engines must copy
    it unchanged into the corresponding :class:`PlaybackReceipt`; it must not
    contain transcript text or other user data. ``style`` is an admission-time
    snapshot; an engine may ignore unsupported hints but must never mutate it.
    """

    fragment_id: str
    text: str
    style: Optional[SpeechStyle] = None


@dataclass(frozen=True)
class PlaybackReceipt:
    """Engine attestation of the terminal playback state of one fragment.

    ``safe_text_prefix`` is text the engine can prove reached its playback sink,
    after any engine-side sanitization.  It is deliberately text, rather than a
    character count into :class:`TrackedSpeech`, because the queued input is not
    proof of what played.  An engine without text/audio alignment must report the
    full sanitized fragment only on completion and an empty prefix on a partial
    interruption; callers must never infer a prefix from the sample ratio.

    Sample counts are optional because deterministic/no-audio engines can attest
    text completion without inventing an acoustic sample rate.  When present,
    both counts use ``output_sample_rate`` and ``played_samples`` never exceeds
    ``total_samples``.
    """

    fragment_id: str
    outcome: PlaybackOutcome
    safe_text_prefix: str = ""
    played_samples: Optional[int] = None
    total_samples: Optional[int] = None
    output_sample_rate: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.fragment_id:
            raise ValueError("playback receipt requires a fragment_id")
        for name, value in (
            ("played_samples", self.played_samples),
            ("total_samples", self.total_samples),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} must be non-negative")
        if (
            self.played_samples is not None
            and self.total_samples is not None
            and self.played_samples > self.total_samples
        ):
            raise ValueError("played_samples cannot exceed total_samples")
        if self.output_sample_rate is not None and self.output_sample_rate <= 0:
            raise ValueError("output_sample_rate must be positive")

    @property
    def completed(self) -> bool:
        return self.outcome is PlaybackOutcome.COMPLETED

    @property
    def interrupted(self) -> bool:
        return self.outcome is PlaybackOutcome.INTERRUPTED


@dataclass(frozen=True)
class PlaybackCapabilities:
    """Opt-in playback facts an :class:`AudioEngine` can guarantee.

    The all-false value is the backwards-compatible default.  Runtime code must
    capability-check instead of fabricating receipts from legacy ``on_done``
    callbacks, whose meaning differs among existing adapters.
    """

    tracked_terminal: bool = False
    exact_started: bool = False
    sample_counts: bool = False
    # The engine accepts ``TrackedSpeech.style`` as the authoritative directive
    # carrier. Runtimes must leave textual markup intact for engines that do not
    # opt in, especially legacy speak()-overriding subclasses.
    speech_style_hints: bool = False


NO_PLAYBACK_CAPABILITIES = PlaybackCapabilities()


@dataclass
class EngineCallbacks:
    """Events an :class:`AudioEngine` raises into the runtime.

    All callbacks may be invoked from an audio/worker thread, so handlers must
    be cheap and thread-safe (the runtime just publishes onto the event bus).
    """

    on_partial: Callable[[str], None] = _noop_text
    on_final: Callable[[str], None] = _noop_text
    # Typed final path. Production engines prefer it when bound; legacy engines
    # continue to call ``on_final`` and therefore cannot accidentally mint
    # owner trust from an untyped boolean/admission decision.
    on_final_result: Optional[Callable[[FinalTranscript], None]] = None
    on_barge_in: Callable[[], None] = _noop
    on_speech_start: Callable[[], None] = _noop
    on_speech_end: Callable[[], None] = _noop
    # Command fast-path: a spotted control keyword (e.g. "stop") that the brain
    # should act on directly, skipping ASR-text -> analyzer -> LLM. The argument
    # is the matched keyword phrase; the runtime maps it to a control event.
    on_command: Callable[[str], None] = _noop_text
    # Latency instrumentation: the engine reports stage boundaries it alone can
    # time precisely (user speech end, first TTS audio, barge-in stop) by name;
    # the runtime forwards them to its MetricsRecorder. See ``core.metrics``.
    # Accepts an optional ``at=<perf_counter>`` kwarg so an engine can stamp a
    # stage at a known earlier instant (e.g. SPEECH_END at the true silence
    # onset, before the endpointer's trailing-silence wait elapses).
    on_metric: Callable[..., None] = _noop_text
    # Liveness signal: the engine fires this from its capture loop on its
    # existing heartbeat cadence. The runtime's watchdog uses it to detect a
    # crashed/stalled capture thread. Engines without an audio loop leave the
    # default no-op (the watchdog then silently skips its silence check).
    on_heartbeat: Callable[[], None] = _noop
    # Capture-stream lifecycle signal: ``state`` is one of "open" / "recovering"
    # / "fatal" (mirroring :class:`core.engines._recovering_input.StreamState`).
    # The runtime publishes it as an AgentEvent so the brain knows a silent
    # gap is a device error, not a user pause; the watchdog uses it to
    # suppress its "audio thread stalled" warning during legitimate reopens.
    on_capture_state: Callable[[str, str], None] = lambda state, message: None
    # Typed additive paths. Engines prefer these when bound and otherwise emit
    # the legacy callbacks above exactly once. They are appended so positional
    # construction of the established callback surface remains compatible.
    on_partial_result: Optional[Callable[[PartialTranscript], None]] = None
    on_barge_in_result: Optional[Callable[[AcousticSignal], None]] = None
    on_command_result: Optional[Callable[[CommandDetection], None]] = None
    on_transcript_abort: Optional[Callable[[TranscriptAbort], None]] = None
    # Closed playback-time STOP path. Unlike ``on_command_result``, this callback
    # is never dispatched through a mutable command map; engines must abstain if
    # the runtime does not bind it.
    on_control_stop_result: Optional[Callable[[CommandDetection], None]] = None
    # Advisory output transition code; concurrent transitions may supersede it.
    # Consumers re-read engine.output_state before display/recovery. Never an
    # exception string or transcript, and never native-cleanup authority.
    on_output_state: Callable[[str], None] = _noop_text
    # Strict verified-STOP mode only. Readers copy the immutable cell value;
    # they never call the registry or an arbitrary callback while reading.
    input_observer: InputObservationPort | None = None
    on_verified_stop_result: Optional[Callable[[VerifiedStopResult], bool]] = None


class AudioEngine(ABC):
    """Boundary between the audio/STT/TTS stack and the control-plane brain.

    An engine owns everything real-time and acoustic: capture, VAD, streaming
    ASR, endpointing, barge-in detection, and TTS playback. It turns microphone
    audio into ``on_partial``/``on_final`` text and plays text via ``speak``.

    This is the seam that replaces the hand-rolled ``utils/audio.py``. The
    production implementation is :class:`core.engines.sherpa.SherpaOnnxEngine`;
    tests use :class:`core.engines.scripted.ScriptedEngine`.
    """

    @abstractmethod
    def start(self, callbacks: EngineCallbacks) -> None:
        """Begin capturing and recognizing; wire callbacks for transcripts."""

    @abstractmethod
    def stop(self) -> None:
        """Stop capture/playback and release devices."""

    @abstractmethod
    def speak(self, text: str, on_done: Optional[Callable[[], None]] = None) -> None:
        """Synthesize and play ``text``. Non-blocking; ``on_done`` fires when done."""

    @abstractmethod
    def stop_speaking(self) -> None:
        """Immediately halt playback (used on confirmed barge-in)."""

    @property
    def output_state(self) -> OutputState:
        return OutputState.READY

    def recover_output(self) -> bool:
        """Try explicit nonblocking output recovery; default engines decline."""
        return False

    @property
    def is_speaking(self) -> bool:
        return False

    @property
    def playback_capabilities(self) -> PlaybackCapabilities:
        """Playback attestations implemented by this engine.

        Kept non-abstract so every existing engine remains source-compatible.
        Engines that opt in must give every accepted ``speak_tracked`` call one
        and only one terminal callback, including rejection, interruption,
        queue eviction, shutdown, and failure paths.  ``on_started`` is optional
        and fires at most once, before the terminal callback, only after playback
        reaches the engine's sink.  Either callback may run synchronously; a
        hardware engine must not invoke them from its hard real-time audio
        callback.
        """

        return NO_PLAYBACK_CAPABILITIES

    def speak_tracked(
        self,
        speech: TrackedSpeech,
        *,
        on_terminal: Callable[[PlaybackReceipt], None],
        on_started: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Play an opt-in tracked fragment.

        Legacy engines intentionally raise instead of adapting ``speak`` or
        ``on_done`` into a receipt: queue admission and synthesis completion are
        not evidence that audio played.  Callers must check
        :attr:`playback_capabilities` first.
        """

        raise NotImplementedError("this audio engine does not support tracked speech")

    def warm(self) -> None:
        """Exercise the engine's models once so the first turn isn't cold.

        Optional (default no-op; the production engine overrides it). Called off
        the hot path -- the runtime's background warm thread, after ``start()``
        has built the models -- so a slow JIT pass never blocks bring-up."""
