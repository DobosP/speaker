from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field, replace
from numbers import Real
from typing import Callable, Optional

from always_on_agent.acoustic import AcousticSource, EndpointReason

from ..audio_frontend import AudioResampler
from ..engine import (
    NO_PLAYBACK_CAPABILITIES,
    AcousticSignal,
    AudioEngine,
    EngineCallbacks,
    FinalTranscript,
    PartialTranscript,
    OwnerVerification,
    StopBoundaryKind,
    VerifiedStopResult,
    PlaybackCapabilities,
    PlaybackOutcome,
    PlaybackReceipt,
    SpeechStyle,
    TrackedSpeech,
    TranscriptAbort,
    TranscriptAbortReason,
)
from ..metrics import BARGE_IN_STOP, SPEECH_END, TTS_FIRST_AUDIO
from ..tts_markup import (
    prepare_speech_style,
    resolve_tts_params,
    style_to_directives,
)
from ._endpoint_lease import require_endpoint_models_retired, retire_endpoint_models
from ._sherpa_models import (
    build_final_recognizer,
    build_final_verifier,
    build_punctuation,
    build_recognizer,
    build_tts,
    create_recognizer_stream,
)
from ._acoustic_turn import AcousticTurnTracker
from .sherpa import (
    FinalTranscriptDecision,
    SherpaConfig,
    _attested_interrupt_repair,
    _resolve_final_transcript,
    _transcribe_final_text,
)

log = logging.getLogger("speaker.file_replay")

_FILE_REPLAY_PLAYBACK_CAPABILITIES = PlaybackCapabilities(
    tracked_terminal=True,
    exact_started=True,
    speech_style_hints=True,
)


@dataclass(eq=False)
class _TrackedReplayCall:
    speech: TrackedSpeech
    on_terminal: Callable[[PlaybackReceipt], None]
    on_started: Optional[Callable[[str], None]]
    terminal: bool = False


@dataclass(frozen=True)
class _TrackedReplayDelivery:
    on_started: Optional[Callable[[str], None]]
    on_terminal: Callable[[PlaybackReceipt], None]
    receipt: PlaybackReceipt


@dataclass(frozen=True)
class ReplayAsrResult:
    """Private in-memory ASR decisions from one diagnostic replay.

    Hypotheses are deliberately excluded from the representation.  The
    recording evaluator reduces them to aggregate counters immediately and
    never sends them through runtime callbacks.
    """

    decisions: tuple[FinalTranscriptDecision, ...] = field(repr=False)


# Headless engine: runs the REAL sherpa-onnx recognizer and TTS over a recorded
# waveform instead of a live mic + sound card, so the full ASR -> LLM -> TTS
# pipeline can run on a server/CI CPU and be measured. It reuses the same
# SherpaConfig and model builders as SherpaOnnxEngine -- only the audio
# transport differs (an in-memory array in, a null sink out).
#
# This is the production path's measurement twin: it shares the recognition
# config and the model objects, but is driven by ``replay_samples`` from the
# bench harness rather than by a capture thread.



class _ReplayStopDecoder:
    """Extra stream on the resident model; only the replay owner calls native code.

    A lexical tail is allowed exclusively by finish_source after all original
    caller PCM was collected. It never enters source proof or claims native EOU.
    """
    def __init__(self, engine):
        self.engine = engine
        self._owned = {}
        self._source_samples = 0
        self._last_text = ""

    def new_stream(self):
        stream = create_recognizer_stream(self.engine._recognizer, self.engine.config)
        self._owned[id(stream)] = stream
        self._source_samples = 0
        self._last_text = ""
        return stream

    def _decode(self, stream, pcm, rate, *, tail):
        from ._verified_stop import DecoderObservation
        if self._owned.get(id(stream)) is not stream:
            raise RuntimeError("replay control stream is not owned")
        stream.accept_waveform(rate, pcm)
        for _ in range(64):
            if not self.engine._recognizer.is_ready(stream):
                break
            self.engine._recognizer.decode_stream(stream)
        else:
            if self.engine._recognizer.is_ready(stream):
                return DecoderObservation("", False, False)
        text = self.engine._recognizer.get_result(stream)
        if type(text) is not str or len(text) > 4096:
            return DecoderObservation("", False, False)
        if text and text != self._last_text:
            self._last_text = text
            self.engine._observe_control_partial(text, self._source_samples / rate, tail)
        return DecoderObservation(text, True, False)

    def feed(self, stream, pcm, sample_rate):
        self._source_samples += pcm.size
        return self._decode(stream, pcm, sample_rate, tail=False)

    def finish_source(self, stream):
        import numpy as np
        rate = self.engine.config.sample_rate
        remaining = int(rate * self.engine.trailing_silence_sec)
        result = None
        while remaining:
            count = min(remaining, max(1, int(rate * .1)))
            result = self._decode(stream, np.zeros(count, dtype="float32"), rate, tail=True)
            if result.budget_complete is not True:
                return result
            remaining -= count
        if result is None:
            from ._verified_stop import DecoderObservation
            result = DecoderObservation(self.engine._recognizer.get_result(stream), True, False)
        return result

    def retire_stream(self, stream):
        if self._owned.pop(id(stream), None) is not stream:
            raise RuntimeError("replay control retirement is uncertain")
        return None

class FileReplayEngine(AudioEngine):
    """Replay recorded audio through the real recognizer + TTS, no audio device.

    ``replay_samples`` feeds a waveform in 0.1s blocks through the streaming
    recognizer (firing ``on_partial``/``on_final`` exactly as the live engine
    does) and then a tail of silence so the endpointer declares end-of-speech.
    ``speak`` synthesizes with the real TTS model but discards the audio,
    stamping ``tts_first_audio`` when the clip is ready -- which, for the
    non-streaming offline TTS, is when playback would begin.
    """

    def __init__(
        self,
        config: SherpaConfig,
        *,
        trailing_silence_sec: float = 0.6,
        asr_only: bool = False,
    ):
        self.config = config
        self.trailing_silence_sec = trailing_silence_sec
        self._asr_only = bool(asr_only)
        self._cb = EngineCallbacks()
        self._recognizer = None
        self._final_recognizer = None
        self._final_verifier = None
        self._punct = None
        self._tts = None
        self._stream = None
        self._verified_worker = None
        self._verified_collector = None
        self._verified_channel = None
        self._verified_observer = None
        self._verified_source_token = None
        self._verified_domain_token = object()
        self._verified_case = 0
        self._verified_sequence = 0
        self._verified_current_cause = None
        self._verified_applied_cause = None
        self._verified_acoustic_receipt = None
        self._verified_counts = {}
        self._verified_raw_partial_observer = None
        self._simulated_played_reference = ""
        self._replay_speaker_verification = OwnerVerification.UNKNOWN
        self._speaking = threading.Event()
        self._stop_speaking = threading.Event()
        self._receipt_lock = threading.RLock()
        self._generate_lock = threading.Lock()
        self._started = False
        self._stopping = False
        self._play_generation = 0
        self._tracked_busy = False
        self._active_tracked: Optional[_TrackedReplayCall] = None
        self._replay_sequence = 0
        # Observability for the bench harness: what the assistant tried to say
        # this run, and the most recent recognized utterance.
        self.spoken: list[str] = []
        self.finals: list[str] = []
        self.last_final: str = ""

    # --- AudioEngine ---
    def _tts_params(self, tts, style: Optional[SpeechStyle]) -> tuple[int, float]:
        if not self.config.tts_markup or style is None:
            return self.config.tts_speaker_id, self.config.tts_speed
        return resolve_tts_params(
            style_to_directives(style),
            default_sid=self.config.tts_speaker_id,
            default_speed=self.config.tts_speed,
            voice_map=self.config.tts_speaker_voices,
            emotion_speed_map=self.config.tts_emotion_speed_map,
            num_speakers=int(getattr(tts, "num_speakers", 0) or 0),
            speed_min=self.config.tts_speed_min,
            speed_max=self.config.tts_speed_max,
            lock_speaker_id=self.config.tts_lock_speaker_id,
        )

    def start(self, callbacks: EngineCallbacks) -> None:
        if self._verified_stop_enabled():
            if (self._started
                or (self._verified_worker is not None and not self._verified_worker.closed)
                or (self._verified_collector is not None and not self._verified_collector.closed)):
                raise RuntimeError("previous strict replay owner has not closed")
            from always_on_agent.input_causes import InputObservationPort
            if (type(callbacks.input_observer) is not InputObservationPort
                or not callable(callbacks.on_verified_stop_result)):
                raise RuntimeError("strict replay STOP ports are unavailable")
        retire_endpoint_models(self, getattr(self, "_final_recognizer", None), getattr(self, "_final_verifier", None))
        require_endpoint_models_retired(self)
        recognizer = build_recognizer(self.config)
        if recognizer is None:
            raise SystemExit(
                "FileReplayEngine needs an ASR model: set sherpa.asr_encoder/"
                "decoder/joiner/tokens (see tools/bench, which fetches them)."
            )
        final_recognizer = final_verifier = None
        try:
            tts = None if self._asr_only else build_tts(self.config)
            final_recognizer = build_final_recognizer(self.config)
            final_verifier = build_final_verifier(self.config)
            punctuation = build_punctuation(self.config)
            stream = create_recognizer_stream(recognizer, self.config)
        except BaseException:
            retire_endpoint_models(self, final_recognizer, final_verifier)
            raise
        with self._receipt_lock:
            self._stop_speaking.set()
            delivery = self._claim_active_tracked_locked(
                PlaybackOutcome.INTERRUPTED
            )
            self._cb = callbacks
            self._recognizer = recognizer
            self._final_recognizer = final_recognizer
            self._final_verifier = final_verifier
            self._punct = punctuation
            self._tts = tts
            self._stream = stream
            self._play_generation += 1
            self._stopping = False
            self._started = True
        if self._verified_stop_enabled():
            try:
                self._start_verified_stop()
            except BaseException:
                self.stop()
                raise
        if delivery is not None:
            fatal_error = self._deliver_tracked(delivery)
            if fatal_error is not None:
                raise fatal_error

    def stop(self) -> None:
        with self._receipt_lock:
            self._play_generation += 1
            self._stop_speaking.set()
            self._stopping = True
            self._started = False
            delivery = self._claim_active_tracked_locked(
                PlaybackOutcome.INTERRUPTED
            )
        self._close_verified_stop()
        retire_endpoint_models(self, getattr(self, "_final_recognizer", None), getattr(self, "_final_verifier", None))
        if delivery is not None:
            fatal_error = self._deliver_tracked(delivery)
            if fatal_error is not None:
                raise fatal_error

    def speak(self, text: str, on_done: Optional[Callable[[], None]] = None) -> None:
        # Synchronous: the bench drives one turn at a time, and synthesizing on
        # the calling (bus) thread keeps the metric stamp ordering deterministic.
        with self._receipt_lock:
            generation = self._play_generation
        try:
            style = None
            if self.config.tts_markup:
                prepared = prepare_speech_style(
                    text,
                    style=None,
                    voices=self.config.tts_speaker_voices.keys(),
                    emotions=self.config.tts_emotion_speed_map.keys(),
                )
                text = prepared.text
                style = prepared.style
                if not text or not text.strip():
                    return
            # FileReplay owns one non-thread-safe OfflineTts model.  Dropping a
            # concurrent legacy request is safer than queueing stale work past a
            # later cut, and makes callback re-entry non-blocking.
            if not self._generate_lock.acquire(blocking=False):
                return
            try:
                with self._receipt_lock:
                    if (
                        generation != self._play_generation
                        or self._stopping
                        or not self._started
                        or self._tts is None
                        or self._tracked_busy
                    ):
                        return
                    tts = self._tts
                    callbacks = self._cb
                    self._stop_speaking.clear()

                self._speaking.set()
                try:
                    self.spoken.append(text)
                    callbacks.on_speech_start()
                    try:
                        with self._receipt_lock:
                            cut = (
                                generation != self._play_generation
                                or self._stop_speaking.is_set()
                            )
                        if cut:
                            callbacks.on_metric(BARGE_IN_STOP)
                            return
                        sid, speed = self._tts_params(tts, style)
                        tts.generate(
                            text,
                            sid=sid,
                            speed=speed,
                        )
                        with self._receipt_lock:
                            cut = (
                                generation != self._play_generation
                                or self._stop_speaking.is_set()
                            )
                        if cut:
                            callbacks.on_metric(BARGE_IN_STOP)
                            return
                        # Offline TTS returns the whole clip; "first audio" is
                        # now the point where a player would start. No sound card.
                        callbacks.on_metric(TTS_FIRST_AUDIO)
                    finally:
                        callbacks.on_speech_end()
                finally:
                    self._speaking.clear()
            finally:
                self._generate_lock.release()
        finally:
            if on_done:
                on_done()

    @property
    def playback_capabilities(self) -> PlaybackCapabilities:
        if (
            type(self).speak is not FileReplayEngine.speak
            and type(self).speak_tracked is FileReplayEngine.speak_tracked
        ):
            return NO_PLAYBACK_CAPABILITIES
        return _FILE_REPLAY_PLAYBACK_CAPABILITIES

    def speak_tracked(
        self,
        speech: TrackedSpeech,
        *,
        on_terminal: Callable[[PlaybackReceipt], None],
        on_started: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Synthesize one fragment into the deterministic in-memory null sink.

        FileReplay has no acoustic output callback or output sample domain. A
        non-empty OfflineTts clip accepted by its null sink is one exact
        start/completion boundary, but carries no acoustic sample counts. Stops
        claim the active ticket immediately while native generation unwinds; a
        concurrent call is dropped rather than overlapping the non-thread-safe
        TTS model.
        """

        if not speech.fragment_id:
            raise ValueError("tracked speech requires a fragment_id")
        if self.config.tts_markup:
            prepared = prepare_speech_style(
                speech.text,
                style=speech.style,
                voices=self.config.tts_speaker_voices.keys(),
                emotions=self.config.tts_emotion_speed_map.keys(),
            )
            speech = TrackedSpeech(
                fragment_id=speech.fragment_id,
                text=prepared.text,
                style=prepared.style,
            )
        ticket = _TrackedReplayCall(
            speech=speech,
            on_terminal=on_terminal,
            on_started=on_started,
        )
        if not speech.text.strip():
            self._finish_tracked(ticket, PlaybackOutcome.DROPPED)
            return
        with self._receipt_lock:
            generation = self._play_generation
        if not self._generate_lock.acquire(blocking=False):
            self._finish_tracked(ticket, PlaybackOutcome.DROPPED)
            return
        rejection: Optional[PlaybackOutcome] = None
        activated = False
        reservation_started = False
        try:
            with self._receipt_lock:
                if (
                    generation != self._play_generation
                    or self._stopping
                    or not self._started
                ):
                    rejection = PlaybackOutcome.DROPPED
                elif self._tts is None:
                    rejection = PlaybackOutcome.FAILED
                elif self._tracked_busy:
                    rejection = PlaybackOutcome.DROPPED
                else:
                    reservation_started = True
                    tts = self._tts
                    callbacks = self._cb
                    self._stop_speaking.clear()
                    self._active_tracked = ticket
                    self._tracked_busy = True
                    activated = True
        except BaseException:
            with self._receipt_lock:
                if reservation_started:
                    if self._active_tracked is ticket:
                        self._active_tracked = None
                    self._tracked_busy = False
            activated = False
            raise
        finally:
            if not activated:
                self._generate_lock.release()
        if not activated:
            assert rejection is not None
            self._finish_tracked(ticket, rejection)
            return

        outcome = PlaybackOutcome.FAILED
        fatal_error: Optional[BaseException] = None
        speech_lifecycle_invoked = False
        try:
            try:
                try:
                    self._speaking.set()
                    self.spoken.append(speech.text)
                except Exception as exc:  # internal bookkeeping must not leak
                    log.exception("FileReplay tracked admission bookkeeping failed")
                    fatal_error = exc
                except BaseException as exc:
                    fatal_error = exc
                if fatal_error is None:
                    speech_lifecycle_invoked = True
                    fatal_error = self._invoke_tracked_callback(
                        callbacks.on_speech_start,
                        log_message="FileReplay on_speech_start callback raised",
                    )
                if fatal_error is None:
                    if self._stop_speaking.is_set():
                        metric_fatal = self._invoke_tracked_callback(
                            callbacks.on_metric,
                            BARGE_IN_STOP,
                            log_message=(
                                "FileReplay barge-stop metric callback raised"
                            ),
                        )
                        if fatal_error is None:
                            fatal_error = metric_fatal
                        outcome = PlaybackOutcome.INTERRUPTED
                    else:
                        try:
                            sid, speed = self._tts_params(tts, speech.style)
                            generated = tts.generate(
                                speech.text,
                                sid=sid,
                                speed=speed,
                            )
                            if self._valid_generated_clip(generated):
                                outcome = PlaybackOutcome.COMPLETED
                        except Exception:  # noqa: BLE001 - receipt owns failure
                            log.exception("FileReplay tracked TTS generation failed")
                        except BaseException as exc:
                            fatal_error = exc
                        if (
                            self._stop_speaking.is_set()
                            and outcome is PlaybackOutcome.COMPLETED
                        ):
                            outcome = PlaybackOutcome.INTERRUPTED
            finally:
                try:
                    self._speaking.clear()
                except BaseException as exc:
                    if fatal_error is None:
                        fatal_error = exc
                try:
                    with self._receipt_lock:
                        delivery = self._claim_tracked_locked(ticket, outcome)
                finally:
                    self._generate_lock.release()

            # External callbacks run after the ticket is immutable and the model
            # lock is free. ``_tracked_busy`` stays set until delivery finishes,
            # so callback re-entry is rejected instead of overtaking this receipt.
            if delivery is not None:
                if outcome is PlaybackOutcome.COMPLETED:
                    metric_fatal = self._invoke_tracked_callback(
                        callbacks.on_metric,
                        TTS_FIRST_AUDIO,
                        log_message="FileReplay first-audio metric callback raised",
                    )
                    if fatal_error is None:
                        fatal_error = metric_fatal
                started_fatal = self._deliver_tracked_started(delivery)
                if fatal_error is None:
                    fatal_error = started_fatal
            if speech_lifecycle_invoked:
                end_fatal = self._invoke_tracked_callback(
                    callbacks.on_speech_end,
                    log_message="FileReplay on_speech_end callback raised",
                )
                if fatal_error is None:
                    fatal_error = end_fatal
            if delivery is not None:
                terminal_fatal = self._deliver_tracked_terminal(delivery)
                if fatal_error is None:
                    fatal_error = terminal_fatal
        finally:
            with self._receipt_lock:
                self._tracked_busy = False
        if fatal_error is not None:
            raise fatal_error

    def _claim_tracked(
        self,
        ticket: Optional[_TrackedReplayCall],
        outcome: PlaybackOutcome,
    ) -> Optional[_TrackedReplayDelivery]:
        if ticket is None:
            return None
        with self._receipt_lock:
            return self._claim_tracked_locked(ticket, outcome)

    def _claim_tracked_locked(
        self,
        ticket: _TrackedReplayCall,
        outcome: PlaybackOutcome,
    ) -> Optional[_TrackedReplayDelivery]:
        if ticket.terminal:
            return None
        receipt = PlaybackReceipt(
            fragment_id=ticket.speech.fragment_id,
            outcome=outcome,
            safe_text_prefix=(
                ticket.speech.text if outcome is PlaybackOutcome.COMPLETED else ""
            ),
        )
        ticket.terminal = True
        if self._active_tracked is ticket:
            self._active_tracked = None
        return _TrackedReplayDelivery(
            on_started=(
                ticket.on_started if outcome is PlaybackOutcome.COMPLETED else None
            ),
            on_terminal=ticket.on_terminal,
            receipt=receipt,
        )

    def _claim_active_tracked_locked(
        self,
        outcome: PlaybackOutcome,
    ) -> Optional[_TrackedReplayDelivery]:
        active = self._active_tracked
        if active is None:
            return None
        return self._claim_tracked_locked(active, outcome)

    @staticmethod
    def _valid_generated_clip(generated) -> bool:
        samples = getattr(generated, "samples", None)
        sample_rate = getattr(generated, "sample_rate", None)
        try:
            if samples is None or int(sample_rate) <= 0:
                return False
            shape = getattr(samples, "shape", None)
            if shape is not None:
                if len(shape) != 1 or int(shape[0]) <= 0:
                    return False
                dtype_kind = getattr(getattr(samples, "dtype", None), "kind", None)
                if dtype_kind is not None:
                    return dtype_kind in {"f", "i", "u"}
            if len(samples) == 0:
                return False
            return all(
                isinstance(sample, Real) and not isinstance(sample, bool)
                for sample in samples
            )
        except (IndexError, TypeError, ValueError):
            return False

    @staticmethod
    def _invoke_tracked_callback(
        callback: Callable[..., None],
        *args,
        log_message: str,
    ) -> Optional[BaseException]:
        try:
            callback(*args)
        except Exception:  # noqa: BLE001 - tracked receipts must still resolve
            log.exception(log_message)
        except BaseException as exc:
            return exc
        return None

    @classmethod
    def _deliver_tracked_started(
        cls,
        delivery: _TrackedReplayDelivery,
    ) -> Optional[BaseException]:
        if delivery.on_started is None:
            return None
        return cls._invoke_tracked_callback(
            delivery.on_started,
            delivery.receipt.fragment_id,
            log_message="FileReplay tracked on_started callback raised",
        )

    @classmethod
    def _deliver_tracked_terminal(
        cls,
        delivery: _TrackedReplayDelivery,
    ) -> Optional[BaseException]:
        return cls._invoke_tracked_callback(
            delivery.on_terminal,
            delivery.receipt,
            log_message="FileReplay tracked terminal callback raised",
        )

    @classmethod
    def _deliver_tracked(
        cls,
        delivery: _TrackedReplayDelivery,
    ) -> Optional[BaseException]:
        started_fatal = cls._deliver_tracked_started(delivery)
        terminal_fatal = cls._deliver_tracked_terminal(delivery)
        return started_fatal if started_fatal is not None else terminal_fatal

    def _finish_tracked(
        self,
        ticket: Optional[_TrackedReplayCall],
        outcome: PlaybackOutcome,
    ) -> None:
        delivery = self._claim_tracked(ticket, outcome)
        if delivery is not None:
            fatal_error = self._deliver_tracked(delivery)
            if fatal_error is not None:
                raise fatal_error

    def stop_speaking(self) -> None:
        with self._receipt_lock:
            self._play_generation += 1
            self._stop_speaking.set()
            delivery = self._claim_active_tracked_locked(
                PlaybackOutcome.INTERRUPTED
            )
        if delivery is not None:
            fatal_error = self._deliver_tracked(delivery)
            if fatal_error is not None:
                raise fatal_error

    @property
    def is_speaking(self) -> bool:
        return self._speaking.is_set()

    # --- replay driver (called by the bench harness) ---
    def replay_samples(
        self,
        samples,
        sample_rate: int,
        *,
        speech_sec: Optional[float] = None,
    ) -> None:
        """Feed a waveform through streaming endpointing and production finals.

        ``speech_sec`` is optional independent ownership evidence from a corpus
        manifest. Raw array duration is never promoted to attested timing.
        """
        if self._verified_stop_enabled():
            self._replay_verified_samples(samples, sample_rate, speech_sec=speech_sec)
        else:
            self._decode_samples(
                samples,
                sample_rate,
                speech_sec=speech_sec,
                publish=True,
            )

    def _verified_stop_enabled(self):
        return str(getattr(self.config, "asr_stop_confirmation", "") or "") == "complete_source_v1"

    def _count_verified(self, name):
        self._verified_counts[name] = self._verified_counts.get(name, 0) + 1

    def _start_verified_stop(self):
        from always_on_agent.input_causes import InputObservationPort
        from ._verified_stop import StopVerifierWorker
        observer = self._cb.input_observer
        if (type(observer) is not InputObservationPort
            or not callable(self._cb.on_verified_stop_result)
            or self._final_verifier is None
            or not callable(getattr(self._final_verifier, "try_transcribe_warmed", None))):
            raise RuntimeError("strict replay STOP ports are unavailable")
        self._final_verifier.warm()
        self._verified_observer = observer
        self._verified_collector = None  # prior closed owner cannot be re-entered on a successor thread
        self._verified_channel = observer.open_channel()
        self._verified_worker = StopVerifierWorker(
            self._final_verifier, observer, self._verified_candidate_current,
            self._publish_verified_replay_vote,
        )
        if not self._verified_worker.start():
            raise RuntimeError("strict replay STOP worker is unavailable")
        if not self.reset_verified_stop_case():
            raise RuntimeError("strict replay STOP source reset is unavailable")

    def _verified_frame_current(self, frame):
        return bool(self._started and not self._stopping
                    and frame.source_token is self._verified_source_token
                    and frame.domain_token is self._verified_domain_token
                    and frame.origin is AcousticSource.FILE_REPLAY)

    def _verified_candidate_current(self, candidate):
        return bool(self._started and not self._stopping
                    and candidate.source_token is self._verified_source_token
                    and candidate.domain_token is self._verified_domain_token
                    and candidate.origin is AcousticSource.FILE_REPLAY)

    def reset_verified_stop_case(self, timeout=3.0):
        """Start an independent recorded source on fresh stream state.

        Model/lease identities remain resident. Native reset() can deliberately
        preserve encoder context, which belongs to the previous recording here.
        """
        if not self._started or self._stopping or self._recognizer is None:
            return False
        if not self._verified_stop_enabled():
            self._stream = create_recognizer_stream(self._recognizer, self.config)
            return True
        worker = self._verified_worker
        if worker is None:
            return False
        worker.revoke()
        if not worker.wait_idle(timeout):
            return False
        collector = self._verified_collector
        if collector is not None and not collector.close_on_owner():
            return False
        observer = self._verified_observer
        if self._verified_channel is not None:
            observer.close_channel(self._verified_channel)
        self._verified_channel = observer.open_channel()
        self._stream = create_recognizer_stream(self._recognizer, self.config)
        self._verified_case += 1
        self._verified_source_token = object()
        self._verified_current_cause = self._verified_applied_cause = None
        self._verified_acoustic_receipt = None
        self._simulated_played_reference = ""
        self._replay_speaker_verification = OwnerVerification.UNKNOWN
        from ._verified_stop import StopBurstCollector, StopCollectorConfig
        rate = self.config.sample_rate
        self._verified_collector = StopBurstCollector(
            _ReplayStopDecoder(self), observer, self._verified_channel,
            StopCollectorConfig(sample_rate=rate, gate_sample_rate=rate,
                max_samples=22 * rate, max_frame_samples=max(1, int(rate * .1)), initial_boundary_owned=True,
                preroll_samples=0, allow_replay_source_complete=True),
            source_is_current=self._verified_frame_current,
        )
        return True

    def wait_verified_stop_idle(self, timeout=3.0):
        worker = self._verified_worker
        return True if worker is None else worker.wait_idle(timeout)

    def verified_stop_snapshot(self):
        return {"enabled":self._verified_stop_enabled(), "case":self._verified_case,
                "counts":dict(self._verified_counts),
                "worker":None if self._verified_worker is None else self._verified_worker.snapshot(),
                "collector":None if self._verified_collector is None else self._verified_collector.snapshot()}

    def set_simulated_played_reference(self, text):
        """Null-replay fixture only: the source is a known played reference.

        This never reaches a recognizer or prompt. With UNKNOWN speaker it is
        deliberately ambiguous. It is not an acoustic echo/identity attestation.
        """
        if type(text) is not str or len(text) > 4096:
            raise ValueError("invalid simulated replay reference")
        self._simulated_played_reference = text

    def set_replay_raw_partial_observer(self, callback):
        """Optional measurement-only changed CONTROL-stream snapshot sink."""
        if callback is not None and not callable(callback):
            raise TypeError("invalid replay observation sink")
        self._verified_raw_partial_observer = callback

    def _observe_control_partial(self, text, source_seconds, tail):
        from always_on_agent.stop_admission import canonical_stop
        self._count_verified("raw_partial_changes")
        if canonical_stop(text):
            self._count_verified("raw_partial_stop")
        callback = self._verified_raw_partial_observer
        if callback is not None:
            try:
                callback(text, source_seconds, bool(tail))
            except Exception:
                self._count_verified("observation_error")

    def _publish_verified_replay_vote(self, vote):
        candidate = vote.candidate
        if not self._verified_candidate_current(candidate):
            return False
        if (self._simulated_played_reference
            and self._replay_speaker_verification is not OwnerVerification.VERIFIED):
            self._count_verified("simulated_reference_rejected")
            return False
        receipt = self._verified_acoustic_receipt
        if (receipt is None or receipt[0] is not candidate.source_token
            or receipt[1] is not candidate.cause or receipt[4] != candidate.asr_pcm.size
            or receipt[5] != candidate.sample_rate):
            self._count_verified("source_receipt_rejected")
            return False
        acoustic, revision = receipt[2], receipt[3]
        result = VerifiedStopResult(candidate.raw_text, vote.verifier_text, acoustic, revision,
            candidate.cause, StopBoundaryKind.SOURCE_COMPLETE, int(candidate.asr_pcm.size),
            candidate.sample_rate, self._replay_speaker_verification)
        applied = self._cb.on_verified_stop_result(result)
        if applied is True:
            self._verified_applied_cause = candidate.cause
            self._count_verified("applied")
            return True
        self._count_verified("runtime_rejected")
        return False

    def _replay_verified_samples(self, samples, sample_rate, *, speech_sec=None):
        import numpy as np
        from ._verified_stop import StopSourceFrame
        values = np.asarray(samples)
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError("strict replay requires one complete finite source")
        rate = int(sample_rate)
        if rate != self.config.sample_rate:
            values = AudioResampler(rate, self.config.sample_rate, quality=self.config.resampler_quality).process(values, last=True)
            rate = self.config.sample_rate
        values = np.asarray(values, dtype="float32")
        collector = self._verified_collector
        if collector is None or collector.snapshot()["last_sequence"] is not None:
            raise RuntimeError("strict replay needs a settled logical source reset")
        context = self._verified_observer.context_cell.value
        block = max(1, int(rate * .1))
        for start in range(0, values.size, block):
            part = values[start:start+block]
            self._verified_sequence += 1
            collector.observe(StopSourceFrame(
                self._verified_sequence, start, start+part.size, part, part,
                context, self._verified_source_token, self._verified_domain_token,
                AcousticSource.FILE_REPLAY, False,
            ))
            if self._verified_current_cause is None:
                self._verified_current_cause = collector.active_cause
        # Source owner seals the immutable acoustic receipt BEFORE decoder-tail
        # completion or asynchronous voting. A later publisher cannot mint a
        # fresh apparent source after this input has become stale.
        cause = collector.active_cause or self._verified_current_cause
        if cause is not None:
            tracker = AcousticTurnTracker(f"file-replay-control-{self._verified_case}", source=AcousticSource.FILE_REPLAY)
            tracker.rotate_capture(capture_epoch=0, capture_generation=self._verified_case)
            end_at = values.size / rate
            tracker.partial(emitted_at=0.0)
            acoustic, revision = tracker.close(
                speech_end_at=end_at, endpoint_committed_at=end_at, emitted_at=end_at,
                sample_rate_hz=rate, owned_sample_count=int(values.size),
                endpoint_reason=EndpointReason.UNKNOWN,
            )
            self._verified_acoustic_receipt = (self._verified_source_token, cause, acoustic, revision, int(values.size), rate)
        candidate = collector.complete_replay_source_on_owner(int(values.size))
        self._verified_current_cause = collector.last_cause or self._verified_current_cause
        if candidate is not None:
            self._verified_worker.submit(candidate)
        if not self.wait_verified_stop_idle(3.0):
            raise RuntimeError("strict replay STOP verification did not settle")
        if self._verified_applied_cause is self._verified_current_cause and self._verified_current_cause is not None:
            self._count_verified("ordinary_primary_skipped_after_applied_stop")
            return
        callbacks = self._cb
        def final_with_cause(result):
            forwarded = replace(result, input_cause=self._verified_current_cause)
            if callbacks.on_final_result is not None:
                callbacks.on_final_result(forwarded)
            else:
                callbacks.on_final(forwarded.text)
        self._cb = replace(callbacks, on_final_result=final_with_cause)
        try:
            self._decode_samples(values, rate, speech_sec=speech_sec, publish=True)
        finally:
            self._cb = callbacks

    def _close_verified_stop(self):
        self._verified_source_token = None
        self._verified_acoustic_receipt = None
        worker, collector = self._verified_worker, self._verified_collector
        if worker is not None:
            worker.close(2.0)
        if collector is not None and not collector.closed:
            collector.request_close()
            try:
                collector.close_on_owner()
            except Exception:
                self._count_verified("collector_close_pending_owner")
        observer = self._verified_observer
        if observer is not None and self._verified_channel is not None:
            observer.close_channel(self._verified_channel)
            self._verified_channel = None

    def evaluate_samples(
        self,
        samples,
        sample_rate: int,
        *,
        speech_sec: Optional[float] = None,
    ) -> ReplayAsrResult:
        """Return private raw/selected decisions without publishing a turn.

        This is the ASR-only measurement seam.  It shares recognizer creation,
        resampling, block cadence, endpointing, second-pass selection, and
        attested repair with :meth:`replay_samples`, but invokes no partial,
        final, or metric callback and does not mutate ``finals``/``last_final``.
        """
        return ReplayAsrResult(
            self._decode_samples(
                samples,
                sample_rate,
                speech_sec=speech_sec,
                publish=False,
            )
        )

    def _decode_samples(
        self,
        samples,
        sample_rate: int,
        *,
        speech_sec: Optional[float],
        publish: bool,
    ) -> tuple[FinalTranscriptDecision, ...]:
        acoustic_turn = None
        if publish:
            self._replay_sequence += 1
            acoustic_turn = AcousticTurnTracker(
                f"file-replay-{self._replay_sequence}",
                source=AcousticSource.FILE_REPLAY,
            )
            acoustic_turn.rotate_capture(
                capture_epoch=0,
                capture_generation=self._replay_sequence,
            )
        try:
            return self._decode_samples_impl(
                samples,
                sample_rate,
                speech_sec=speech_sec,
                publish=publish,
                acoustic_turn=acoustic_turn,
            )
        except Exception:
            if (
                publish
                and acoustic_turn is not None
                and acoustic_turn.active
            ):
                aborted = acoustic_turn.abort(
                    emitted_at=acoustic_turn.last_emitted_at or 0.0
                )
                if (
                    aborted is not None
                    and self._cb.on_transcript_abort is not None
                ):
                    aborted_acoustic, aborted_revision = aborted
                    try:
                        self._cb.on_transcript_abort(
                            TranscriptAbort(
                                acoustic=aborted_acoustic,
                                revision=aborted_revision,
                                reason=TranscriptAbortReason.DECODE_ERROR,
                            )
                        )
                    except Exception:  # noqa: BLE001 - terminal already attempted
                        log.exception(
                            "replay abort callback failed after terminal handoff"
                        )
            raise

    def _decode_samples_impl(
        self,
        samples,
        sample_rate: int,
        *,
        speech_sec: Optional[float],
        publish: bool,
        acoustic_turn: AcousticTurnTracker | None,
    ) -> tuple[FinalTranscriptDecision, ...]:
        """Shared recorded transport for ordinary and diagnostic replay."""
        import numpy as np

        recognizer = self._recognizer
        stream = self._stream
        if recognizer is None or stream is None:
            raise RuntimeError("replay_samples called before start()")

        sample_rate = int(sample_rate)
        if sample_rate <= 0:
            raise ValueError("replay sample_rate must be positive")
        samples = np.asarray(samples, dtype="float32").reshape(-1)
        if sample_rate != self.config.sample_rate:
            # Match the live capture contract: both streaming and offline ASR
            # see one configured-rate, anti-aliased waveform. Resampling the
            # caller-owned PCM before block/endpoint accounting also keeps the
            # two passes on exactly the same sample timeline.
            samples = AudioResampler(
                sample_rate,
                self.config.sample_rate,
                quality=self.config.resampler_quality,
            ).process(samples, last=True)
            sample_rate = self.config.sample_rate
        block = max(1, int(sample_rate * 0.1))
        last_partial = ""
        segment_parts = []
        endpoint_count = 0
        decisions: list[FinalTranscriptDecision] = []
        tail = np.zeros(int(sample_rate * self.trailing_silence_sec), dtype="float32")
        full = np.concatenate([samples, tail])
        for i in range(0, len(full), block):
            chunk = full[i : i + block]
            chunk_end_at = (i + len(chunk)) / sample_rate
            # Retain only caller-owned PCM for the offline final. The synthetic
            # endpoint-flush tail is transport scaffolding, not utterance audio.
            # Reset after each endpoint so a multi-utterance replay cannot feed
            # an earlier utterance into a later second pass.
            source_end = min(i + len(chunk), len(samples))
            if i < source_end:
                segment_parts.append(samples[i:source_end])
            stream.accept_waveform(sample_rate, chunk)
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
            text = recognizer.get_result(stream)
            if text and text != last_partial:
                last_partial = text
                if publish:
                    partial_acoustic, partial_revision = acoustic_turn.partial(
                        emitted_at=chunk_end_at
                    )
                    if self._cb.on_partial_result is not None:
                        self._cb.on_partial_result(
                            PartialTranscript(
                                text,
                                acoustic=partial_acoustic,
                                revision=partial_revision,
                            )
                        )
                    else:
                        self._cb.on_partial(text)
            if recognizer.is_endpoint(stream):
                raw_final = recognizer.get_result(stream)
                segment = (
                    np.concatenate(segment_parts)
                    if segment_parts
                    else np.zeros(0, dtype="float32")
                )
                endpoint_count += 1
                if speech_sec is not None and endpoint_count > 1:
                    raise RuntimeError(
                        "speech_sec attestation is valid for one replayed "
                        "utterance, but this waveform produced multiple endpoints"
                    )
                final_text = ""
                if raw_final.strip():
                    if publish:
                        final_text = _transcribe_final_text(
                            self.config,
                            self._final_recognizer,
                            self._punct,
                            segment,
                            raw_final,
                            final_verifier=self._final_verifier,
                            speech_sec=speech_sec,
                            segment_sample_rate=sample_rate,
                            attested_repair=_attested_interrupt_repair,
                        )
                if not publish and (raw_final.strip() or segment.size):
                    decision = _resolve_final_transcript(
                        self.config,
                        self._final_recognizer,
                        self._punct,
                        segment,
                        raw_final,
                        final_verifier=self._final_verifier,
                        speech_sec=speech_sec,
                        segment_sample_rate=sample_rate,
                        attested_repair=_attested_interrupt_repair,
                    )
                    decisions.append(decision)
                    final_text = decision.selected
                recognizer.reset(stream)
                segment_parts.clear()
                last_partial = ""
                if publish and final_text.strip():
                    # Metrics are external callbacks, not terminal transcript
                    # handoff. Keep the acoustic turn active until this returns
                    # so a failure can still publish one DECODE_ERROR abort.
                    self._cb.on_metric(SPEECH_END)
                    final_acoustic, final_revision = acoustic_turn.close(
                        speech_end_at=source_end / sample_rate,
                        endpoint_committed_at=chunk_end_at,
                        emitted_at=chunk_end_at,
                        sample_rate_hz=sample_rate,
                        owned_sample_count=int(segment.size),
                        endpoint_reason=EndpointReason.ASR,
                    )
                    self.last_final = final_text
                    self.finals.append(final_text)
                    if self._cb.on_final_result is not None:
                        self._cb.on_final_result(
                            FinalTranscript(
                                final_text,
                                acoustic=final_acoustic,
                                revision=final_revision,
                            )
                        )
                    else:
                        self._cb.on_final(final_text)
                elif publish:
                    final_acoustic, final_revision = acoustic_turn.close(
                        speech_end_at=source_end / sample_rate,
                        endpoint_committed_at=chunk_end_at,
                        emitted_at=chunk_end_at,
                        sample_rate_hz=sample_rate,
                        owned_sample_count=int(segment.size),
                        endpoint_reason=EndpointReason.ASR,
                    )
                    if self._cb.on_transcript_abort is not None:
                        self._cb.on_transcript_abort(
                            TranscriptAbort(
                                acoustic=final_acoustic,
                                revision=final_revision,
                                reason=TranscriptAbortReason.EMPTY_FINAL,
                            )
                        )

        # Always inspect the current post-endpoint stream. A very short clip may
        # never endpoint, and a second caller-owned segment can remain after an
        # earlier endpoint. Gating this flush on whether *any* prior final was
        # emitted silently dropped that trailing segment and let a one-utterance
        # duration attestation escape its reuse check.
        raw_final = recognizer.get_result(stream)
        segment = (
            np.concatenate(segment_parts)
            if segment_parts
            else np.zeros(0, dtype="float32")
        )
        text = ""
        if raw_final.strip():
            if speech_sec is not None and endpoint_count:
                raise RuntimeError(
                    "speech_sec attestation was already consumed by an "
                    "earlier replay endpoint"
                )
            if publish:
                text = _transcribe_final_text(
                    self.config,
                    self._final_recognizer,
                    self._punct,
                    segment,
                    raw_final,
                    final_verifier=self._final_verifier,
                    speech_sec=speech_sec,
                    segment_sample_rate=sample_rate,
                    attested_repair=_attested_interrupt_repair,
                )
        if not publish and (raw_final.strip() or segment.size):
            if speech_sec is not None and endpoint_count:
                raise RuntimeError(
                    "speech_sec attestation was already consumed by an "
                    "earlier replay endpoint"
                )
            decision = _resolve_final_transcript(
                self.config,
                self._final_recognizer,
                self._punct,
                segment,
                raw_final,
                final_verifier=self._final_verifier,
                speech_sec=speech_sec,
                segment_sample_rate=sample_rate,
                attested_repair=_attested_interrupt_repair,
            )
            decisions.append(decision)
            text = decision.selected
        recognizer.reset(stream)
        if publish and text.strip():
            # As above, a metric failure precedes terminal handoff and must
            # remain abortable. Once close() returns, final callback failures
            # are post-handoff and must not produce a second terminal event.
            self._cb.on_metric(SPEECH_END)
            final_acoustic, final_revision = acoustic_turn.close(
                speech_end_at=len(samples) / sample_rate,
                endpoint_committed_at=len(full) / sample_rate,
                emitted_at=len(full) / sample_rate,
                sample_rate_hz=sample_rate,
                owned_sample_count=int(segment.size),
                endpoint_reason=EndpointReason.MAX_WAIT,
            )
            self.last_final = text
            self.finals.append(text)
            if self._cb.on_final_result is not None:
                self._cb.on_final_result(
                    FinalTranscript(
                        text,
                        acoustic=final_acoustic,
                        revision=final_revision,
                    )
                )
            else:
                self._cb.on_final(text)
        elif publish and acoustic_turn.active:
            aborted = acoustic_turn.abort(emitted_at=len(full) / sample_rate)
            if aborted is not None and self._cb.on_transcript_abort is not None:
                aborted_acoustic, aborted_revision = aborted
                self._cb.on_transcript_abort(
                    TranscriptAbort(
                        acoustic=aborted_acoustic,
                        revision=aborted_revision,
                        reason=TranscriptAbortReason.ABANDONED,
                    )
                )
        return tuple(decisions)

    def barge_in(self) -> None:
        """Simulate the user talking over playback (for barge-in benchmarks)."""
        if self._cb.on_barge_in_result is not None:
            self._cb.on_barge_in_result(AcousticSignal())
        else:
            self._cb.on_barge_in()


def load_waveform(path: str) -> tuple["object", int]:
    """Load a fixture as ``(float32 mono samples, sample_rate)``.

    Supports the ``.npy`` arrays in ``tests/fixture_audio`` (16 kHz mono float32)
    and plain PCM ``.wav`` files. Returns a numpy array.
    """
    import numpy as np

    if path.endswith(".npy"):
        arr = np.load(path).astype("float32").reshape(-1)
        return arr, 16000
    if path.endswith(".wav"):
        import wave

        with wave.open(path, "rb") as wf:
            sample_rate = wf.getframerate()
            n = wf.getnframes()
            raw = wf.readframes(n)
            width = wf.getsampwidth()
            channels = wf.getnchannels()
        if width != 2:
            raise ValueError(f"{path}: only 16-bit PCM WAV is supported")
        data = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
        return data, sample_rate
    raise ValueError(f"Unsupported fixture format: {path} (use .npy or .wav)")
