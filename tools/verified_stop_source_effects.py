"""Actual source-end publisher/Runtime effects over explicitly scripted PCM.

Only transport, blocked local work and a tracked null output are fixtures. The
engine's publisher, floor/speaker/currentness checks and Runtime control path
are inherited unchanged. No replay EOF completion or ordinary-ASR coverage.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
from queue import Empty, Queue
import threading
import time
from typing import Callable

import numpy as np

from always_on_agent.acoustic import AcousticSource
from always_on_agent.events import EventKind, Mode
from always_on_agent.models import IntentDecision, IntentKind
from core.media_session import CapturedBlock, CaptureStamp
from core.realtime_media_stage import CaptureScope
from core.engines.sherpa import SherpaOnnxEngine
from core.engines._sherpa_streaming_decode_owner import SherpaStreamingDecodeOwner
from core.engines._sherpa_verified_stop import SherpaVerifiedStopSource
from tools.verified_stop_effect_eval import (
    ProductEffectSession,
    PUBLIC_SEED_QUERY,
    PUBLIC_HELD_OUTPUT,
)
from tools.verified_stop_effects import EffectTrace, pump_until
from tools.verified_stop_source_output import (
    source_output_engine_type as _source_output_engine_type,
)

RATE = 16000
BLOCK = 1600
MAX_SOURCE_SAMPLES = 180 * RATE


class SourceEffectError(RuntimeError):
    """Fixed detail-free fixture/protocol failure."""


def _owned_pcm(value):
    # Match production: finite DSP overshoot is valid and remains bit-exact.
    # This fixture never clips, rescales, resamples or expands the source.
    if (
        type(value) is not np.ndarray
        or value.dtype != np.dtype("float32")
        or value.ndim != 1
        or not 0 < value.size <= MAX_SOURCE_SAMPLES
        or not np.isfinite(value).all()
    ):
        raise SourceEffectError("source_effect_PCM")
    return np.frombuffer(value.tobytes(order="C"), dtype="float32")


@dataclass
class _Request:
    kind: str
    pcm: np.ndarray | None = field(default=None, repr=False)
    paced: bool = True
    done: threading.Event = field(default_factory=threading.Event, repr=False)
    result: dict | None = None
    failed: bool = False


class _ScriptedInput:
    """Logical reader identity only; no native audio handle or device proof."""

    def __init__(self, wake):
        self.generation = 1
        self.actual_device = "scripted-pcm-source"
        self.actual_samplerate = RATE
        self._wake = wake

    def request_close(self):
        self._wake()

    def abort_read(self, **_kwargs):
        self.request_close()
        return True

    def close(self, **_kwargs):
        self.request_close()
        return True


class _RawObservationTap:
    """Return the model's exact immutable windows; record numbers only."""

    def __init__(self, raw, engine):
        self.raw = raw
        self.engine = engine
        self.base = None
        self.reset_calls = 0
        self.windows = []

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def reset(self):
        self.reset_calls += 1
        self.base = None
        return self.raw.reset()

    def feed(self, pcm, *, context=None):
        if self.base is None:
            self.base = self.engine._feeding_source_start
        windows = self.raw.feed(pcm, context=context)
        for window in windows:
            self.windows.append(
                {
                    "source_start_sample": self.base + window.start_sample,
                    "source_end_sample": self.base + window.end_sample,
                    "probability": window.probability,
                    "context_mixed": window.context_mixed,
                    "context_unknown": window.context_unknown,
                }
            )
        return windows  # no reconstruction, reordering, filtering or proof/classifier mutation


class _SourceJournal:
    """Bounded numbers only, with exact delegation and no authority of its own.

    All callable ports below are observation wrappers. They invoke their saved
    original exactly once and return the identical object/value. No predicate
    is reevaluated to explain an outcome. Errors/overflow invalidate benchmark
    infrastructure after the delegated call, never manufacture a control vote.
    """

    MAX_UNITS = 2048
    MAX_EVENTS = 64

    def __init__(self, engine, enabled=True):
        self.engine, self.enabled = engine, enabled
        self._lock = threading.Lock()
        self._local = threading.local()
        self.reset()

    def reset(self):
        with self._lock:
            self._rows, self._streams, self._raw_units, self._geometry = [], {}, {}, {}
            self._errors = []
            self._overflow = False
        self._local.unit = None
        self._local.last_stream_unit = None

    @property
    def failed(self):
        with self._lock:
            return bool(self._errors or self._overflow)

    def _safe(self, operation):
        if not self.enabled:
            return None
        try:
            return operation()
        except Exception as error:
            with self._lock:
                if len(self._errors) < 8:
                    self._errors.append(type(error).__name__)
            return None

    def _new(self):
        with self._lock:
            if len(self._rows) >= self.MAX_UNITS:
                self._overflow = True
                return None
            row = {
                "unit_ordinal": len(self._rows),
                "events": [],
                "source_start_sample": None,
                "source_end_sample": None,
                "owned_samples": None,
                "owned_ASR_sha256": None,
                "owned_gate_sha256": None,
                "Giga_nonempty": None,
                "Giga_canonical_STOP": None,
                "Giga_text_length": None,
                "Giga_budget_complete": None,
                "Giga_native_eou": None,
                "Giga_covers_owned_PCM": None,
                "decoder_feed_calls": 0,
                "decoder_samples": 0,
                "decoder_ASR_sha256": None,
                "candidate_created": None,
                "completed": False,
                "raw_unit": None,
                "first_potential_playback_context": None,
                "predicate_observations": {},
                "voter_status": None,
                "voter_attempt_counts": {},
                "voter_canonical_STOP": None,
                "voter_nonempty": None,
                "voter_text_length": None,
                "worker_outcome": None,
                "publisher_wrapper_returned": None,
                "actual_publisher_entered": False,
                "actual_publisher_returned": None,
                "Runtime_callback_entered": False,
                "Runtime_returned": None,
                "semantic_STOP_APPLIED": False,
            }
            self._rows.append(row)
            return row["unit_ordinal"]

    def _event(self, unit, stage, **values):
        if unit is None:
            return
        with self._lock:
            row = self._rows[unit]
            if len(row["events"]) >= self.MAX_EVENTS:
                self._overflow = True
                return
            row["events"].append(
                {
                    "stage": stage,
                    "source_prefix_samples": self.engine._source_delivered,
                    "wall_seconds": time.perf_counter()
                    - self.engine._source_wall_start,
                    **values,
                }
            )

    def _update(self, unit, **values):
        if unit is not None:
            with self._lock:
                self._rows[unit].update(values)

    def _predicate(self, unit, stage, result):
        if unit is None:
            return
        observed = result if type(result) is bool else None
        with self._lock:
            counts = self._rows[unit]["predicate_observations"].setdefault(
                stage, {"calls": 0, "true": 0, "false": 0, "unknown": 0, "last": None}
            )
            counts["calls"] += 1
            counts[
                "unknown" if observed is None else "true" if observed else "false"
            ] += 1
            counts["last"] = observed
            first_false = observed is False and counts["false"] == 1
        if first_false:
            self._event(unit, stage, returned=False)

    def _coverage(self, unit):
        if unit is not None:
            with self._lock:
                row = self._rows[unit]
                row["Giga_covers_owned_PCM"] = (
                    row["owned_samples"] is not None
                    and row["decoder_samples"] == row["owned_samples"]
                    and row["decoder_ASR_sha256"] == row["owned_ASR_sha256"]
                )

    def _raw(self, unit):
        key = (id(unit), unit.sequence, unit.source_start)
        ordinal = self._raw_units.get(key)
        if ordinal is None:
            ordinal = self._new()
            if ordinal is not None:
                self._raw_units[key] = ordinal
        self._update(
            ordinal,
            raw_unit={
                "eligible": unit.eligible,
                "tainted": unit.tainted,
                "positive": unit.positive,
                "released": unit.released,
                "closed": unit.closed,
                "cause_present": unit.cause is not None,
                "intent_reader_epoch": unit.reader.epoch,
                "intent_reader_barrier": unit.reader.barrier,
                "audio_origin_reader_epoch": unit.origin.context.input_observation.epoch,
                "audio_origin_reader_barrier": unit.origin.context.input_observation.barrier,
                "A_anchor_fields_available": all(
                    hasattr(unit, name)
                    for name in (
                        "cause_sequence",
                        "intent_source_start",
                        "intent_at",
                        "potential_sequence",
                        "observed_end_sequence",
                    )
                ),
                "cause_sequence": getattr(unit, "cause_sequence", None),
                "intent_source_start": getattr(unit, "intent_source_start", None),
                "intent_at": getattr(unit, "intent_at", None),
                "potential_sequence": getattr(unit, "potential_sequence", None),
                "observed_end_sequence": getattr(unit, "observed_end_sequence", None),
                "audio_first_sequence": unit.sequence,
                "last_sequence": unit.end_sequence,
            },
            source_start_sample=unit.source_start,
            source_end_sample=unit.source_end,
            owned_samples=unit.samples,
            owned_ASR_sha256=unit.asr_hash.hexdigest(),
            owned_gate_sha256=unit.gate_hash.hexdigest(),
        )
        self._coverage(ordinal)
        return ordinal

    def _candidate(self, candidate):
        key = (
            candidate.source_start,
            candidate.source_end,
            candidate.start_sequence,
            candidate.end_sequence,
        )
        return self._geometry.get(key)

    def _geometry_for(self, unit, frames):
        if unit is None or not frames:
            return
        asr, gate = hashlib.sha256(), hashlib.sha256()
        samples = 0
        for frame in frames:
            asr.update(frame.asr_pcm.tobytes())
            gate.update(frame.gate_pcm.tobytes())
            samples += frame.asr_pcm.size
        key = (
            frames[0].source_start,
            frames[-1].source_end,
            frames[0].sequence,
            frames[-1].sequence,
        )
        self._geometry[key] = unit
        self._update(
            unit,
            source_start_sample=key[0],
            source_end_sample=key[1],
            owned_samples=int(samples),
            owned_ASR_sha256=asr.hexdigest(),
            owned_gate_sha256=gate.hexdigest(),
        )
        self._coverage(unit)

    def decoder_factory(self, owner):
        from core.engines._sherpa_verified_stop import _ControlDecoder

        journal, original = self, _ControlDecoder(owner)

        class Decoder:
            def __getattr__(self, name):
                return getattr(original, name)

            def new_stream(self):
                unit = getattr(journal._local, "unit", None)
                if unit is None:
                    unit = journal._safe(journal._new)
                journal._local.last_stream_unit = unit
                try:
                    stream = original.new_stream()
                except BaseException as error:
                    error_type = type(error).__name__
                    journal._safe(
                        lambda: journal._event(
                            unit,
                            "decoder_stream_construction_error",
                            error_type=error_type,
                        )
                    )
                    raise

                def record():
                    if unit is not None:
                        journal._streams[id(stream)] = (unit, hashlib.sha256())
                        journal._event(unit, "decoder_stream_created")

                journal._safe(record)
                return stream

            def feed(self, stream, pcm, sample_rate):
                observation = original.feed(stream, pcm, sample_rate)

                def record():
                    from always_on_agent.stop_admission import canonical_stop

                    unit, digest = journal._streams[id(stream)]
                    digest.update(pcm.tobytes())
                    with journal._lock:
                        row = journal._rows[unit]
                        row["decoder_feed_calls"] += 1
                        row["decoder_samples"] += int(pcm.size)
                    journal._update(
                        unit,
                        decoder_ASR_sha256=digest.hexdigest(),
                        Giga_nonempty=bool(observation.full_text),
                        Giga_canonical_STOP=canonical_stop(observation.full_text),
                        Giga_text_length=min(len(observation.full_text), 4097),
                        Giga_budget_complete=observation.budget_complete,
                        Giga_native_eou=observation.native_eou,
                    )

                journal._safe(record)
                return observation

            def retire_stream(self, stream):
                return original.retire_stream(stream)

        return Decoder()

    def install_collector(self, collector):
        if not self.enabled:
            return
        complete, invalidate = collector._complete, collector.invalidate

        def active():
            entry = self._streams.get(id(collector._stream))
            if entry is not None:
                return entry[0]
            unit = getattr(self._local, "unit", None)
            return (
                unit
                if unit is not None
                else (
                    getattr(self._local, "last_stream_unit", None)
                    if collector._frames
                    else None
                )
            )

        def completed(boundary):
            unit = self._safe(active)
            self._safe(lambda: self._geometry_for(unit, collector._frames))
            result = complete(boundary)

            def record():
                self._update(unit, candidate_created=result is not None, completed=True)
                self._event(
                    unit,
                    "collector_complete",
                    candidate_created=result is not None,
                    boundary=boundary.value,
                )

            self._safe(record)
            return result

        def invalidated(reason="invalid_source"):
            unit = self._safe(active)
            self._safe(lambda: self._geometry_for(unit, collector._frames))
            result = invalidate(reason)
            self._safe(
                lambda: self._event(
                    unit,
                    "collector_invalidated",
                    reason=reason
                    if reason
                    in {
                        "gap",
                        "trim",
                        "fold",
                        "domain",
                        "budget",
                        "overflow",
                        "decode",
                        "invalid_source",
                        "cause_stale",
                    }
                    else "unknown",
                )
            )
            return result

        collector._complete, collector.invalidate = completed, invalidated
        source_current = collector._source_current

        def observed_current(frame):
            result = source_current(frame)
            self._safe(
                lambda: self._predicate(active(), "collector_source_current", result)
            )
            return result

        collector._source_current = observed_current
        if hasattr(collector, "consume"):
            consume = collector.consume

            def consumed(action):
                unit = (
                    None
                    if action.unit is None
                    else self._safe(lambda: self._raw(action.unit))
                )
                previous = getattr(self._local, "unit", None)
                self._local.unit = unit
                try:
                    result = consume(action)
                finally:
                    self._local.unit = previous

                def record():
                    if action.unit is not None:
                        self._raw(action.unit)
                        if action.end:
                            self._event(
                                unit,
                                "raw_unit_end",
                                candidate_created=result is not None,
                                proof_invalid=action.proof.invalid,
                                proof_forced=action.proof.forced,
                                proof_quiet=action.proof.quiet,
                            )
                            self._update(
                                unit,
                                completed=True,
                                candidate_created=result is not None,
                            )

                self._safe(record)
                return result

            collector.consume = consumed

    def worker_factory(self, verifier, observer, source_current, publish, report):
        from core.engines._verified_stop import StopVerifierWorker

        journal = self

        class Verifier:
            def try_transcribe_warmed(self, pcm, rate, **kwargs):
                result = verifier.try_transcribe_warmed(pcm, rate, **kwargs)

                def record():
                    from always_on_agent.stop_admission import canonical_stop

                    unit = getattr(journal._local, "unit", None)
                    value = result.value
                    text = getattr(value, "text", None)
                    if unit is not None:
                        with journal._lock:
                            counts = journal._rows[unit]["voter_attempt_counts"]
                            counts[result.status.value] = (
                                counts.get(result.status.value, 0) + 1
                            )
                    journal._update(
                        unit,
                        voter_status=result.status.value,
                        voter_canonical_STOP=canonical_stop(text)
                        if type(text) is str
                        else None,
                        voter_nonempty=bool(text) if type(text) is str else None,
                        voter_text_length=min(len(text), 4097)
                        if type(text) is str
                        else None,
                    )

                journal._safe(record)
                return result

        def current(candidate):
            result = source_current(candidate)
            journal._safe(
                lambda: journal._predicate(
                    journal._candidate(candidate), "worker_source_current", result
                )
            )
            return result

        def published(vote):
            unit = journal._safe(lambda: journal._candidate(vote.candidate))
            actual = getattr(publish, "__self__", None) is journal.engine
            journal._safe(lambda: journal._event(unit, "publisher_wrapper_entered"))
            if actual:
                journal._safe(
                    lambda: journal._update(unit, actual_publisher_entered=True)
                )
                journal._safe(lambda: journal._event(unit, "actual_publisher_entered"))
            result = publish(vote)
            journal._safe(
                lambda: journal._update(
                    unit,
                    publisher_wrapper_returned=result if type(result) is bool else None,
                )
            )
            journal._safe(
                lambda: journal._event(
                    unit,
                    "publisher_wrapper_returned",
                    returned=result if type(result) is bool else None,
                )
            )
            if actual:
                journal._safe(
                    lambda: journal._update(
                        unit,
                        actual_publisher_returned=result
                        if type(result) is bool
                        else None,
                    )
                )
                journal._safe(
                    lambda: journal._event(
                        unit,
                        "actual_publisher_returned",
                        returned=result if type(result) is bool else None,
                    )
                )
            return result

        worker = StopVerifierWorker(Verifier(), observer, current, published, report)
        vote, submit = worker._vote, worker.submit

        def voted(serial, candidate):
            unit = journal._safe(lambda: journal._candidate(candidate))
            previous = getattr(journal._local, "unit", None)
            journal._local.unit = unit
            try:
                result = vote(serial, candidate)
            finally:
                journal._local.unit = previous
            journal._safe(lambda: journal._update(unit, worker_outcome=result.value))
            return result

        def submitted(candidate):
            unit = journal._safe(lambda: journal._candidate(candidate))
            result = submit(candidate)
            journal._safe(
                lambda: journal._event(
                    unit,
                    "worker_submit",
                    returned=result if type(result) is bool else None,
                )
            )
            return result

        worker._vote, worker.submit = voted, submitted
        return worker

    def install_publisher(self, helper):
        if not self.enabled:
            return
        original = helper._publisher

        def published(vote):
            unit = self._safe(lambda: self._candidate(vote.candidate))
            self._safe(lambda: self._update(unit, actual_publisher_entered=True))
            self._safe(lambda: self._event(unit, "actual_publisher_entered"))
            result = original(vote)
            self._safe(
                lambda: self._update(
                    unit,
                    actual_publisher_returned=result if type(result) is bool else None,
                )
            )
            self._safe(
                lambda: self._event(
                    unit,
                    "actual_publisher_returned",
                    returned=result if type(result) is bool else None,
                )
            )
            return result

        helper._publisher = published
        source_current = helper.is_current

        def current(candidate):
            result = source_current(candidate)
            self._safe(
                lambda: self._predicate(
                    self._candidate(candidate), "publisher_source_current", result
                )
            )
            return result

        helper.is_current = current
        if helper._raw is not None:
            covered = helper._captured_constraints_covered

            def constraints(*args, **kwargs):
                result = covered(*args, **kwargs)
                self._safe(
                    lambda: self._predicate(
                        getattr(self._local, "unit", None),
                        "captured_constraints_covered",
                        result,
                    )
                )
                return result

            helper._captured_constraints_covered = constraints
            playback = helper._raw.playback_origin_for

            def anchor(*args, **kwargs):
                result = playback(*args, **kwargs)

                def record():
                    unit = getattr(self._local, "unit", None)
                    self._predicate(
                        unit, "playback_origin_available", result is not None
                    )
                    if result is not None:
                        context = result.context
                        self._update(
                            unit,
                            first_potential_playback_context={
                                "playback_generation": context.playback_generation,
                                "speak_generation": context.speak_generation,
                                "reader_epoch": context.input_observation.epoch,
                                "reader_barrier": context.input_observation.barrier,
                            },
                        )

                self._safe(record)
                return result

            helper._raw.playback_origin_for = anchor

    def finish_owner(self, collector):
        entry = self._streams.get(id(collector._stream))
        unit = (
            entry[0]
            if entry is not None
            else getattr(self._local, "last_stream_unit", None)
        )
        self._geometry_for(unit, collector._frames)
        raw_unit = getattr(collector, "_unit", None)
        if raw_unit is not None:
            self._raw(raw_unit)
        producer = self.engine._verified_stop_source._raw
        pending_unit = None if producer is None else producer._unit
        if pending_unit is not None:
            # A potential in the last unclassified real window may not have
            # produced a consume action. Observe it without completing EOF.
            self._raw(pending_unit)

    def admission_context(self, start, end):
        with self._lock:
            row = next(
                (
                    row
                    for row in self._rows
                    if row["source_start_sample"] == start
                    and row["source_end_sample"] == end
                ),
                None,
            )
            value = None if row is None else row["first_potential_playback_context"]
            return None if value is None else dict(value)

    def runtime(self, result, returned=None, semantic=False):
        # Called by the pre-existing Runtime callback/event observation hooks.
        with self._lock:
            unit = next(
                (
                    r["unit_ordinal"]
                    for r in self._rows
                    if r["source_start_sample"] is not None
                    and r["source_start_sample"] == result[0]
                    and r["source_end_sample"] == result[1]
                ),
                None,
            )
        self._update(unit, Runtime_callback_entered=True)
        self._event(
            unit,
            "semantic_STOP_APPLIED"
            if semantic
            else "Runtime_callback_returned"
            if returned is not None
            else "Runtime_callback_entered",
            returned=returned if type(returned) is bool else None,
        )
        if returned is not None:
            self._update(
                unit, Runtime_returned=returned if type(returned) is bool else None
            )
        if semantic:
            self._update(unit, semantic_STOP_APPLIED=True)

    def snapshot(self):
        import copy

        with self._lock:
            return {
                "enabled": self.enabled,
                "units": copy.deepcopy(self._rows),
                "overflow": self._overflow,
                "observer_error_types": list(self._errors),
                "fine_rejection_reason_if_unobserved": None,
                "max_units": self.MAX_UNITS,
                "max_events_per_unit": self.MAX_EVENTS,
            }


class SourceEffectEngine(SherpaOnnxEngine):
    """Real engine authority with one managed source-only decoder owner.

    This is not full capture/DSP or ordinary final ASR. Model construction uses
    actual factories unless explicit unit-test seams are supplied.
    """

    def __init__(
        self,
        cfg,
        *,
        asr_only=True,
        recognizer_factory=None,
        verifier_factory=None,
        vad_factory=None,
        raw_factory=None,
        journal_enabled=True,
    ):
        if type(journal_enabled) is not bool:
            raise SourceEffectError("source_effect_journal_setting")
        if (
            not asr_only
            or cfg.sample_rate != RATE
            or int(round(cfg.block_sec * RATE)) != BLOCK
        ):
            raise SourceEffectError("source_effect_scope")
        super().__init__(cfg)
        self._source_factories = (
            recognizer_factory,
            verifier_factory,
            vad_factory,
            raw_factory,
        )
        self.model_factories_injected = any(
            value is not None for value in self._source_factories
        )
        self._source_requests = Queue(maxsize=1)
        self._source_call_lock = threading.Lock()
        self._source_tick: Callable[[int], None] | None = None
        self._source_sequence = 0
        self._source_cursor = 0
        self._source_wall_start = 0.0
        self._source_delivered = 0
        self._started = False
        self._source_recipe = None
        self._raw_tap = None
        self._feeding_source_start = 0
        self._source_contexts = []
        self._source_owner_saved = None
        self._source_health_metrics = set()
        self._source_processor_errors = []
        self._source_close_proof = None
        self._source_eof_observed = threading.Event()
        self._source_speaker_guard = None
        self._source_journal = _SourceJournal(self, journal_enabled)

    def _wake_source(self):
        try:
            self._source_requests.put_nowait(None)
        except Exception:
            pass

    def start(self, callbacks):
        if self._started or self._streaming_decode_owner is not None:
            raise SourceEffectError("source_effect_duplicate_start")
        if callbacks.input_observer is None or not callable(
            callbacks.on_verified_stop_result
        ):
            raise SourceEffectError("source_effect_Runtime_required")
        if self.config.speaker_gate_input or self.config.barge_word_cut_require_speaker:
            raise SourceEffectError(
                "source_effect_mandatory_identity_unavailable_on_scripted_route"
            )
        from core.engines._sherpa_models import build_recognizer, build_final_verifier
        from tools.verified_stop_source_diagnostic import native_recipe

        recognize, verify, vad, raw = self._source_factories

        def observe_metric(name, *args, **kwargs):
            if name in {
                "verified_stop_source_unavailable",
                "verified_stop_verifier_unavailable",
            }:
                self._source_health_metrics.add(name)
            return callbacks.on_metric(name, *args, **kwargs)

        self._cb = replace(callbacks, on_metric=observe_metric)
        self._playback_stopping.clear()
        with self._capture_effect_condition:
            self._capture_epoch += 1
            self._capture_stopping.clear()
        self._stream_in = _ScriptedInput(self._wake_source)
        self._capture_sr = RATE
        self._capture_resolution = (
            object()
        )  # opaque SCRIPTED transport domain, no route attestation
        self._capture_authority_source_generation = self._stream_in.generation
        self._capture_authority_source_device = self._stream_in.actual_device
        self._initialize_scripted_speaker_guard()
        try:
            self._recognizer = (recognize or build_recognizer)(self.config)
            if self._recognizer is None:
                raise SourceEffectError("source_effect_decoder_missing")
            self._source_recipe = native_recipe(self._recognizer, self.config)
            self._final_verifier = (verify or build_final_verifier)(self.config)
            if self._final_verifier is None:
                raise SourceEffectError("source_effect_verifier_missing")
            self._final_verifier.warm()
            kwargs = {"source_kind": AcousticSource.SCRIPTED}
            if self._source_journal.enabled:
                kwargs.update(
                    decoder_factory=self._source_journal.decoder_factory,
                    worker_factory=self._source_journal.worker_factory,
                )
            if vad is not None:
                kwargs["vad_factory"] = vad
            if self.config.asr_stop_observer == "silero_raw_v4":

                def tapped_raw(engine):
                    from core.engines._silero_raw_v4 import RawV4Observer

                    value = (
                        raw(engine)
                        if raw is not None
                        else RawV4Observer(engine.config.vad_model)
                    )
                    self._raw_tap = _RawObservationTap(value, self)
                    return self._raw_tap

                kwargs["raw_factory"] = tapped_raw
            elif raw is not None:
                raise SourceEffectError("source_effect_unselected_raw_factory")
            self._verified_stop_source = SherpaVerifiedStopSource(self, **kwargs)
            if self._source_journal.enabled:
                helper = self._verified_stop_source
                original_bind = helper.bind_decoder

                def observed_bind(owner):
                    result = original_bind(owner)
                    self._source_journal._safe(
                        lambda: self._source_journal.install_collector(
                            helper._collector
                        )
                    )
                    return result

                helper.bind_decoder = observed_bind
                self._source_journal.install_publisher(helper)
            session = self._claim_streaming_decode_session()
            if session is None:
                raise SourceEffectError("source_effect_decode_ownership")
            self._decode_run_sequence += 1
            owner = SherpaStreamingDecodeOwner(
                session,
                run_id=self._decode_run_sequence,
                capture_scope=CaptureScope(
                    self._capture_epoch, self._stream_in.generation
                ),
                processor=self._process_source,
                thread_name="speaker-scripted-source-effects",
            )
            self._streaming_decode_owner = owner
            self._source_owner_saved = owner
            self._capture_thread = owner.thread
            self._running.set()
            owner.start(30)
            self._started = True
        except BaseException:
            self.stop()
            raise

    def _initialize_scripted_speaker_guard(self):
        # Exactly the production lazy capability + unverified-route authority
        # path. No embedding reference is parsed, loaded or made compatible.
        from core.engines.speaker_gate import (
            resolve_speaker_identity_activation,
            sherpa_speaker_gate,
        )

        c = self.config
        active = resolve_speaker_identity_activation(
            speaker_enroll_embedding=c.speaker_enroll_embedding,
            speaker_enroll_wav=c.speaker_enroll_wav,
            barge_in_enabled=c.barge_in_enabled,
            barge_word_cut_enabled=c.barge_word_cut_enabled,
            aec_enabled=c.aec_enabled,
            barge_word_cut_require_speaker=c.barge_word_cut_require_speaker,
        )
        if active.active and c.speaker_embedding_model:
            self._replace_speaker_gate(
                sherpa_speaker_gate(
                    c.speaker_embedding_model,
                    threshold=c.speaker_threshold,
                    num_threads=c.resolved_asr_threads,
                    provider=c.provider,
                )
            )
        self._apply_capture_domain_authority(
            route_verified=False, restore_authority=True
        )
        identities = {}
        from pathlib import Path

        for role, value in (
            ("speaker_model", c.speaker_embedding_model),
            ("enrollment_embedding", c.speaker_enroll_embedding),
            ("enrollment_waveform", c.speaker_enroll_wav),
        ):
            path = Path(value).resolve() if value else None
            row = {"configured": bool(value), "exists": bool(path and path.exists())}
            if path is not None and path.is_file():
                before = path.stat()
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    while block := stream.read(1024 * 1024):
                        digest.update(block)
                after = path.stat()
                if (
                    before.st_dev,
                    before.st_ino,
                    before.st_size,
                    before.st_mtime_ns,
                    before.st_ctime_ns,
                ) != (
                    after.st_dev,
                    after.st_ino,
                    after.st_size,
                    after.st_mtime_ns,
                    after.st_ctime_ns,
                ):
                    raise SourceEffectError("source_effect_speaker_dependency_changed")
                row.update(bytes=after.st_size, sha256=digest.hexdigest())
            identities[role] = row
        gate = self._speaker_gate
        self._source_speaker_guard = {
            "configured_reference_available": active.enrollment_reference_available,
            "lazy_configured_capability_installed": gate is not None,
            "reference_loaded_or_compatible": False,
            "enrolled": bool(gate is not None and gate.is_enrolled),
            "speaker_warmed": self._speaker_gate_warmed,
            "OS_echo_route_verified": self._os_echo_route_verified,
            "word_cut_route_verified": self._word_cut_route_verified,
            "dependency_identities": identities,
        }
        if (
            self._source_speaker_guard["enrolled"]
            or self._source_speaker_guard["speaker_warmed"]
        ):
            raise SourceEffectError("source_effect_scripted_identity_authority")

    def _bind_source_owner_context(self, owner):
        self._capture_callback_context.epoch = self._capture_epoch
        self._capture_callback_context.capture_generation = self._stream_in.generation
        self._capture_callback_context.decode_identity = owner.identity

    def _process_source(self, owner):
        helper = self._verified_stop_source
        self._bind_source_owner_context(owner)
        helper.bind_decoder(owner)
        owner.publish_processor_ready()
        try:
            while self._running.is_set():
                try:
                    request = self._source_requests.get(timeout=0.05)
                except Empty:
                    continue
                if request is None:
                    break
                try:
                    if request.kind == "reset":
                        if not helper.wait_idle(5):
                            raise SourceEffectError("source_effect_prior_vote_busy")
                        self._feeding_source_start = 0
                        helper.reset_on_owner()
                        self._source_journal.reset()
                        if self._raw_tap is not None:
                            self._raw_tap.windows.clear()
                        self._stream_in.generation += 1
                        self._capture_authority_source_generation = (
                            self._stream_in.generation
                        )
                        owner.rotate_capture_scope(
                            CaptureScope(
                                self._capture_epoch, self._stream_in.generation
                            )
                        )
                        self._bind_source_owner_context(owner)
                        helper.bind_decoder(owner)
                        self._source_cursor = 0
                        request.result = {}
                    else:
                        request.result = self._feed_source(request)
                except BaseException as error:
                    self._source_processor_errors.append(type(error).__name__)
                    request.failed = True
                finally:
                    request.done.set()
        finally:
            helper.close_on_owner()

    def _feed_source(self, request):
        pcm = request.pcm
        self._source_eof_observed.clear()
        if not self.source_health()["healthy"]:
            raise SourceEffectError("source_effect_producer_unhealthy")
        self._source_wall_start = time.perf_counter()
        self._source_delivered = 0
        processing = pacing = 0.0
        contexts = []
        self._source_contexts = []
        raw_resets_before = 0 if self._raw_tap is None else self._raw_tap.reset_calls
        for start in range(0, pcm.size, BLOCK):
            if self._capture_stopping.is_set() or not self._running.is_set():
                raise SourceEffectError("source_effect_source_stopped")
            if self._source_tick is not None:
                self._source_tick(start)
            reader = (
                self._cb.input_observer.context_cell.value
            )  # BEFORE simulated blocking read
            real = pcm[start : start + BLOCK]
            target = self._source_wall_start + (start + real.size) / RATE
            if request.paced:
                at = time.perf_counter()
                if self._capture_stopping.wait(max(0.0, target - at)):
                    raise SourceEffectError("source_effect_source_stopped")
                pacing += time.perf_counter() - at
            at = time.perf_counter()
            source_start = self._source_cursor
            source_end = source_start + real.size
            stamp = CaptureStamp(
                RATE,
                int(real.size),
                self._source_wall_start + source_start / RATE,
                self._source_wall_start + source_end / RATE,
                self._capture_epoch,
                self._stream_in.generation,
                self._stream_in.actual_device,
                source_start,
                source_end,
                reader,
            )
            context = self._snapshot_capture_context(stamp)
            captured = CapturedBlock(
                real,
                RATE,
                self._source_sequence,
                stamp.captured_at,
                stamp.capture_epoch,
                stamp.source_generation,
                self._stream_in.generation,
                stamp.captured_started_at,
                stamp.source_device,
                source_start,
                source_end,
                context,
            )
            if not self._captured_source_is_current(captured):
                raise SourceEffectError("source_effect_source_changed")
            self._source_delivered = int(start + real.size)
            self._source_contexts.append(
                {
                    "source_start_sample": int(source_start),
                    "source_end_sample": int(source_end),
                    "playback_generation": context.playback_generation,
                    "speak_generation": context.speak_generation,
                    "speaking": context.speaking,
                    "reader_epoch": reader.epoch,
                    "reader_barrier": reader.barrier,
                }
            )
            self._feeding_source_start = int(source_start)
            self._verified_stop_source.observe(captured, context, real, real)
            if not self.source_health()["healthy"]:
                raise SourceEffectError("source_effect_producer_unhealthy")
            self._source_cursor = int(source_end)
            self._source_sequence += 1
            contexts.append((reader.epoch, reader.barrier))
            self._cb.on_heartbeat()
            processing += time.perf_counter() - at
        # Exact last frame only: no EOF completion, tail, padding or extra quiet.
        self._source_journal._safe(
            lambda: self._source_journal.finish_owner(
                self._verified_stop_source._collector
            )
        )
        eof = self._verified_stop_source.snapshot()
        self._source_eof_observed.set()  # observation only; never feeds/completes a source
        if not self._verified_stop_source.wait_idle(5):
            raise SourceEffectError("source_effect_vote_timeout")
        health = self.source_health()
        if not health["healthy"]:
            raise SourceEffectError("source_effect_producer_unhealthy")
        return {
            "source_samples": int(pcm.size),
            "source_seconds": pcm.size / RATE,
            "source_clock_wall_start": self._source_wall_start,
            "paced": request.paced,
            "processing_seconds": processing,
            "pacing_wait_seconds": pacing,
            "elapsed_wall_seconds": time.perf_counter() - self._source_wall_start,
            "EOF_snapshot_before_vote_wait": eof,
            "EOF_completion_called": False,
            "source_health": health,
            "source_kind": AcousticSource.SCRIPTED.value,
            "reader_context_coordinates": contexts,
            "raw_model_resets_during_stream": 0
            if self._raw_tap is None
            else self._raw_tap.reset_calls - raw_resets_before,
            "_raw_window_trace": []
            if self._raw_tap is None
            else list(self._raw_tap.windows),
            "_capture_context_trace": list(self._source_contexts),
        }

    def _call_source(self, request, timeout):
        with self._source_call_lock:
            if not self._started or not self._running.is_set():
                raise SourceEffectError("source_effect_not_started")
            self._source_requests.put_nowait(request)
            if not request.done.wait(timeout):
                raise SourceEffectError("source_effect_processor_timeout")
            if request.failed or request.result is None:
                raise SourceEffectError("source_effect_processor_failed")
            return request.result

    def reset_verified_stop_case(self, timeout=5):
        self._call_source(_Request("reset"), timeout)
        return True

    def wait_verified_stop_idle(self, timeout=5):
        return self._verified_stop_source.wait_idle(timeout)

    def verified_stop_snapshot(self):
        value = self._verified_stop_source.snapshot()
        return {"enabled": not self._verified_stop_source.closed, **value}

    def replay_source(self, pcm, *, paced=True):
        owned = _owned_pcm(pcm)
        return self._call_source(
            _Request("source", owned, paced), owned.size / RATE + 60
        )

    def source_health(self):
        snapshot = self._verified_stop_source.snapshot()
        raw = snapshot.get("raw") or {}
        collector = snapshot.get("collector") or {}
        worker = snapshot.get("worker") or {}
        failures = {
            "raw_failed": bool(raw.get("failed")),
            "collector_uncertain": bool(collector.get("uncertain")),
            "worker_error": bool((worker.get("counts") or {}).get("error")),
            "source_or_verifier_unavailable": bool(self._source_health_metrics),
            "source_journal_failed": self._source_journal.failed,
        }
        return {"healthy": not any(failures.values()), "failures": failures}

    def source_lifecycle_receipt(self):
        owner = self._source_owner_saved
        snap = None if owner is None else owner.snapshot()
        proof = {
            "owner_terminal": snap is None or snap.terminal,
            "owner_thread_alive": False if snap is None else snap.thread_alive,
            "native_session_closed": snap is None or snap.session_closed,
            "owner_cleanup_error_type": "" if snap is None else snap.cleanup_error_type,
            "owner_processor_error_type": ""
            if snap is None
            else snap.processor_error_type,
            "request_processor_error_types": list(self._source_processor_errors),
            "raw_observer_closed": self._raw_tap is None or self._raw_tap.closed,
            "scripted_input_released": self._stream_in is None,
            "capture_effects_idle": self._capture_effects_are_idle(),
        }
        proof["all_closed"] = bool(
            proof["owner_terminal"]
            and not proof["owner_thread_alive"]
            and proof["native_session_closed"]
            and not proof["owner_cleanup_error_type"]
            and proof["raw_observer_closed"]
            and proof["scripted_input_released"]
            and proof["capture_effects_idle"]
        )
        proof["qualification_closed_cleanly"] = bool(
            proof["all_closed"]
            and not proof["owner_processor_error_type"]
            and not proof["request_processor_error_types"]
        )
        return proof

    def stop(self):
        super().stop()  # actual epoch/effect/model/owner fences and cleanup
        self._source_close_proof = self.source_lifecycle_receipt()
        self._started = not self._source_close_proof["all_closed"]


class _SourceTrace(EffectTrace):
    def __init__(self, observe):
        super().__init__()
        self._observe = observe

    def record(self, stage, **kwargs):
        kwargs.setdefault("at", time.perf_counter())
        accepted = super().record(stage, **kwargs)
        if accepted:
            self._observe(stage, kwargs["at"])
        return accepted


class SourceEffectSession(ProductEffectSession):
    """Real controller effects, with fixture scheduling that adds no input epoch."""

    def __init__(
        self,
        cfg,
        *,
        recognizer_factory=None,
        verifier_factory=None,
        vad_factory=None,
        raw_factory=None,
        public_output=PUBLIC_HELD_OUTPUT,
        journal_enabled=True,
    ):
        if type(public_output) is not str or not 0 < len(public_output) <= 4096:
            raise SourceEffectError("source_effect_public_output")
        self._public_output = public_output
        self._attempt_lock = threading.RLock()
        self._attempts = []
        self._cuts = []
        self._stray_stop_events = 0
        self._rearm_audit = []
        self._cancel_observations = {}
        self._cause_ordinals = {}
        self._pending_rearm_task = None
        self._source_close_attempted = False
        factories = (recognizer_factory, verifier_factory, vad_factory, raw_factory)

        class ConfiguredSourceEngine(SourceEffectEngine):
            def __init__(self, config, *, asr_only=True):
                super().__init__(
                    config,
                    asr_only=asr_only,
                    recognizer_factory=factories[0],
                    verifier_factory=factories[1],
                    vad_factory=factories[2],
                    raw_factory=factories[3],
                    journal_enabled=journal_enabled,
                )

        super().__init__(
            cfg,
            engine_base=ConfiguredSourceEngine,
            output_engine_factory=_source_output_engine_type,
        )
        self.trace = _SourceTrace(self._observe_trace)
        self.provider.trace = self.trace
        self.engine.effect_trace = self.trace
        self.engine.held_output.trace = self.trace
        self.engine.held_output.bind_runtime(self.runtime, self._record_cut)
        self.engine._source_tick = self._rearm_tick

    def _wire_observers(self):
        super()._wire_observers()
        prior = self.engine._cb

        def verified(result):
            if any(
                span.source is not AcousticSource.SCRIPTED
                for span in result.acoustic.spans
            ):
                raise SourceEffectError("source_effect_provenance")
            if result.boundary.value == "source_complete":
                raise SourceEffectError("source_effect_EOF_authority")
            span = result.acoustic.spans[0]
            start = int(
                round((span.speech_start_at - self.engine._source_wall_start) * RATE)
            )
            captured_context = next(
                (
                    row
                    for row in self.engine._source_contexts
                    if row["source_start_sample"] == start
                ),
                None,
            )
            seed = self.provider.seed
            with self.engine.held_output._lock:
                ticket = self.engine.held_output._ticket
            context = (
                self.runtime._playback_history.fragment_context(
                    ticket.speech.fragment_id
                )
                if ticket
                else None
            )
            end = start + result.owned_samples
            raw_state = self.engine._verified_stop_source.snapshot().get("raw") or {}
            base = None if self.engine._raw_tap is None else self.engine._raw_tap.base

            def owned_anchor(name):
                value = raw_state.get(name)
                point = None if base is None or type(value) is not int else base + value
                return point if point is not None and start <= point <= end else None

            admission = self.engine._source_journal._safe(
                lambda: self.engine._source_journal.admission_context(start, end)
            )
            attempt = {
                "first_potential_playback_generation": None
                if admission is None
                else admission["playback_generation"],
                "first_potential_reader_epoch": None
                if admission is None
                else admission["reader_epoch"],
                "start_sample": start,
                "end_sample": end,
                "last_positive_window_end_sample": owned_anchor(
                    "last_positive_window_end"
                ),
                "proven_natural_release_window_end_sample": owned_anchor(
                    "last_clean_release_window_end"
                ),
                "capture_epoch": span.capture_epoch,
                "capture_generation": span.capture_generation,
                "captured_playback_generation": None
                if captured_context is None
                else captured_context["playback_generation"],
                "current_playback_generation_before_callback": self.engine._playback_generation,
                "cause": result.input_cause,
                "seed": seed,
                "fragment_id": ticket.speech.fragment_id if ticket else None,
                "binding_id": None if context is None else context.binding_id,
                "task_cancel_generation": None
                if context is None
                else context.cancel_generation,
                "task_speech_epoch": None if context is None else context.epoch,
                "cause_live_before_callback": self.runtime._input_causes.observer.is_live(
                    result.input_cause
                ),
                "seed_ready": bool(
                    seed
                    and ticket is not None
                    and ticket.started_sent
                    and not seed.cancel.is_set()
                    and not seed.finished.is_set()
                    and not ticket.terminal_queued
                    and not ticket.terminal_sent
                    and context is not None
                    and context.task_id == seed.task_id
                ),
                "accepted": None,
                "semantic_at": None,
                "before_epoch": self.runtime.supervisor.input_epoch,
                "callback_at": time.perf_counter(),
                "boundary": result.boundary.value,
            }
            with self._attempt_lock:
                attempt["cause_ordinal"] = self._cause_ordinals.setdefault(
                    result.input_cause, len(self._cause_ordinals)
                )
                self._attempts.append(attempt)
            self.engine._source_journal._safe(
                lambda: self.engine._source_journal.runtime((start, end))
            )
            accepted = prior.on_verified_stop_result(result) is True
            self.engine._source_journal._safe(
                lambda: self.engine._source_journal.runtime(
                    (start, end), returned=accepted
                )
            )
            with self._attempt_lock:
                attempt["accepted"] = accepted
                attempt["after_epoch"] = self.runtime.supervisor.input_epoch
            return accepted

        self.engine._cb = replace(prior, on_verified_stop_result=verified)

    def _event(self, event):
        if (
            event.kind is not EventKind.STOP_APPLIED
            or event.payload.get("reason") != "verified_stop"
        ):
            return
        self.trace.record("semantic_stop_applied")
        with self._attempt_lock:
            pending = next(
                (
                    a
                    for a in self._attempts
                    if a["semantic_at"] is None and a["accepted"] is not False
                ),
                None,
            )
            if pending is None:
                self._stray_stop_events += 1
            else:
                pending["semantic_at"] = time.perf_counter()
                self.engine._source_journal._safe(
                    lambda: self.engine._source_journal.runtime(
                        (pending["start_sample"], pending["end_sample"]), semantic=True
                    )
                )

    def _observe_trace(self, stage, at):
        if stage == "task_cancel_observed" and self.provider.seed is not None:
            with self._attempt_lock:
                self._cancel_observations[self.provider.seed.task_id] = at

    def _record_cut(self, fragment_id, context, at):
        with self._attempt_lock:
            self._cuts.append(
                {
                    "fragment_id": fragment_id,
                    "task_id": None if context is None else context.task_id,
                    "binding_id": None if context is None else context.binding_id,
                    "cancel_generation": None
                    if context is None
                    else context.cancel_generation,
                    "at": at,
                }
            )

    def _rearm_tick(self, source_prefix):
        # Same lock/order as real STOP: a genuine concurrent epoch advance must
        # not be misreported as a rearm mutation. No PCM/task readiness wait.
        with self.runtime._terminal_effect_lock:
            pending = self._pending_rearm_task
            if pending is not None:
                entered = self.provider.seed
                if (
                    entered is not None
                    and entered.task_id == pending.task_id
                    and entered.started.is_set()
                ):
                    self._pending_rearm_task = None
                elif (
                    self.runtime.supervisor.session_actor.identity_for_task(
                        pending.task_id
                    )
                    is None
                ):
                    self._pending_rearm_task = None
                else:
                    return
            seed = self.provider.seed
            if seed is not None and not seed.finished.is_set():
                return
            before = self.runtime._input_causes.context_cell.value
            epoch = self.runtime.supervisor.input_epoch
            self.provider.arm(self._public_output)
            decision = IntentDecision(
                IntentKind.ASSISTANT,
                1.0,
                PUBLIC_SEED_QUERY,
                "scripted_output_fixture",
                mode=Mode.ASSISTANT,
            )
            task = self.runtime.supervisor.tasks.create_task(decision)
            started = self.runtime.supervisor._start_task(
                task, expected_epoch=self.runtime.supervisor.speech_epoch
            )
            if started:
                self._pending_rearm_task = task
            after = self.runtime._input_causes.context_cell.value
            self._rearm_audit.append(
                {
                    "source_prefix_samples": source_prefix,
                    "started": started,
                    "input_epoch_before": epoch,
                    "input_epoch_after": self.runtime.supervisor.input_epoch,
                    "reader_context_same": before is after,
                }
            )
            if before is not after or epoch != self.runtime.supervisor.input_epoch:
                raise SourceEffectError("source_effect_rearm_mutated_input")

    def replay_source(self, pcm, *, paced=True):
        if self._closed:
            raise SourceEffectError("source_effect_session_closed")
        self.trace.finish()
        self.runtime.supervisor.cancel_all()
        self.provider.release()
        self.engine.stop_speaking()
        if not pump_until(
            self.runtime,
            lambda: self.provider.seed is None or self.provider.seed.finished.is_set(),
            5,
        ):
            raise SourceEffectError("source_effect_old_fixture_busy")
        if not pump_until(self.runtime, self.runtime.bus.idle, 5):
            raise SourceEffectError("source_effect_old_bus_busy")
        if not self.runtime.wait_idle(timeout=5):
            raise SourceEffectError("source_effect_old_task_binding_busy")
        self.engine.reset_verified_stop_case()
        with self._attempt_lock:
            self._attempts = []
            self._cuts = []
            self._stray_stop_events = 0
            self._cancel_observations = {}
            self._cause_ordinals = {}
        self._rearm_audit = []
        self._pending_rearm_task = None
        epoch_at_start = self.runtime.supervisor.input_epoch
        self.trace.begin()
        value = self.engine.replay_source(pcm, paced=paced)
        if not pump_until(self.runtime, self.runtime.bus.idle, 5):
            raise SourceEffectError("source_effect_bus_busy")
        with self._attempt_lock:
            cancelled_seeds = {
                a["seed"].task_id: a["seed"]
                for a in self._attempts
                if a["seed"] is not None and a["seed"].cancel.is_set()
            }
        for seed in cancelled_seeds.values():
            if not seed.finished.wait(2):
                raise SourceEffectError("source_effect_cancel_not_observed")
        trace = self.trace.finish()
        with self._attempt_lock:
            attempts = []
            for ordinal, item in enumerate(self._attempts):
                seed = item["seed"]
                cut = next(
                    (
                        c
                        for c in self._cuts
                        if c["fragment_id"] == item["fragment_id"]
                        and seed is not None
                        and c["task_id"] == seed.task_id
                        and c["binding_id"] == item["binding_id"]
                        and c["cancel_generation"] == item["task_cancel_generation"]
                        and c["at"] >= item["callback_at"]
                    ),
                    None,
                )
                cancelled = bool(seed and seed.cancel.is_set())
                attempts.append(
                    {
                        "attempt_ordinal": ordinal,
                        "source_start_sample": item["start_sample"],
                        "source_end_sample": item["end_sample"],
                        "capture_epoch": item["capture_epoch"],
                        "last_positive_window_end_sample": item[
                            "last_positive_window_end_sample"
                        ],
                        "proven_natural_release_window_end_sample": item[
                            "proven_natural_release_window_end_sample"
                        ],
                        "capture_generation": item["capture_generation"],
                        "boundary": item["boundary"],
                        # Compatibility field is the full AUDIO origin. Raw A
                        # admission uses the separately observed intent anchor.
                        "captured_playback_generation": item[
                            "captured_playback_generation"
                        ],
                        "audio_origin_playback_generation": item[
                            "captured_playback_generation"
                        ],
                        "first_potential_playback_generation": item[
                            "first_potential_playback_generation"
                        ],
                        "first_potential_reader_epoch": item[
                            "first_potential_reader_epoch"
                        ],
                        "current_playback_generation_before_callback": item[
                            "current_playback_generation_before_callback"
                        ],
                        "cause_ordinal": item["cause_ordinal"],
                        "cause_live_before_callback": item[
                            "cause_live_before_callback"
                        ],
                        "seed_binding_id": item["binding_id"],
                        "seed_cancel_generation": item["task_cancel_generation"],
                        "seed_speech_epoch": item["task_speech_epoch"],
                        "seed_task_sha256": None
                        if seed is None
                        else hashlib.sha256(seed.task_id.encode()).hexdigest(),
                        "output_fragment_sha256": None
                        if item["fragment_id"] is None
                        else hashlib.sha256(item["fragment_id"].encode()).hexdigest(),
                        "runtime_applied": item["accepted"],
                        "semantic_STOP_APPLIED_observed": item["semantic_at"]
                        is not None,
                        "semantic_observed_wall_seconds": None
                        if item["semantic_at"] is None
                        else item["semantic_at"] - value["source_clock_wall_start"],
                        "seed_ready": item["seed_ready"],
                        "seed_cancel_requested": cancelled,
                        "seed_cancel_observed_wall_seconds": None
                        if seed is None or seed.task_id not in self._cancel_observations
                        else self._cancel_observations[seed.task_id]
                        - value["source_clock_wall_start"],
                        "exact_seed_null_cut": cut is not None,
                        "null_cut_observed_wall_seconds": None
                        if cut is None
                        else cut["at"] - value["source_clock_wall_start"],
                        "complete_positive_effect": bool(
                            item["accepted"]
                            and item["semantic_at"] is not None
                            and item["seed_ready"]
                            and cancelled
                            and cut is not None
                        ),
                        "input_epoch_before": item["before_epoch"],
                        "input_epoch_after": item.get("after_epoch"),
                    }
                )
            stray = self._stray_stop_events
        return {
            "scope": "scripted_transport_actual_source_end_Runtime",
            **value,
            "attempts": attempts,
            "source_unit_journal": self.engine._source_journal.snapshot(),
            "stray_verified_stop_events": stray,
            "rearm_audit": list(self._rearm_audit),
            "effect_trace": trace,
            "input_epoch_at_start": epoch_at_start,
            "input_epoch_at_end": self.runtime.supervisor.input_epoch,
            "ordinary_ASR_WER_coverage": False,
            "physical_or_live_validation": False,
            "model_factories_injected": self.engine.model_factories_injected,
            "publisher_guard_state": {
                "ambient_floor_rms": self.engine._ambient_rms,
                "playback_floor_rms": self.engine._playback_floor_rms,
                "floor_margin_db": self.engine.config.final_floor_margin_db,
                "learned_physical_floor_or_calibration_claim": False,
                "enrolled_speaker_or_OS_route_authority_claim": False,
                "actual_speaker_guard": self.engine._source_speaker_guard,
            },
        }

    def close(self):
        if self._source_close_attempted and not self._closed:
            self.engine.stop()  # explicit bounded retry for a previously retained real owner
        self._source_close_attempted = True
        receipt = super().close()
        proof = self.engine.source_lifecycle_receipt()
        receipt["source_lifecycle"] = proof
        receipt["engine_stopped"] = proof["all_closed"]
        self._lifecycle_receipt = receipt
        if not proof["qualification_closed_cleanly"]:
            self._closed = False
            raise SourceEffectError("source_effect_retained_or_failed_owner")
        return receipt


@dataclass(frozen=True, slots=True)
class GeneratedRecordingSequence:
    pcm: np.ndarray = field(repr=False)
    _manifest: bytes = field(repr=False)

    @property
    def manifest(self):
        import json

        return json.loads(self._manifest)

    @property
    def manifest_sha256(self):
        return hashlib.sha256(self._manifest).hexdigest()

    def validate(self):
        manifest = self.manifest
        if (
            self.pcm.flags.writeable
            or self.pcm.dtype != np.dtype("float32")
            or self.pcm.ndim != 1
            or self.pcm.size != manifest["source_samples"]
            or hashlib.sha256(memoryview(self.pcm).cast("B")).hexdigest()
            != manifest["source_pcm_sha256"]
        ):
            raise SourceEffectError("source_sequence_changed")
        return manifest


def build_recording_sequence(cohort, components):
    """New declared stimulus only; never padding/relabeling an original file."""
    import json
    import re

    expected = {"mic6": 6, "owner37": 37}
    if (
        cohort not in expected
        or type(components) not in (tuple, list)
        or len(components) != expected[cohort]
    ):
        raise SourceEffectError("source_sequence_cohort")
    rows = []
    arrays = []
    total = 24000
    for ordinal, item in enumerate(components):
        if type(item) not in (tuple, list) or len(item) != 2:
            raise SourceEffectError("source_sequence_component")
        wav_sha, pcm = item
        if type(wav_sha) is not str or re.fullmatch("[0-9a-f]{64}", wav_sha) is None:
            raise SourceEffectError("source_sequence_component_digest")
        pcm = _owned_pcm(pcm)
        if pcm.size > 30 * RATE:
            raise SourceEffectError("source_sequence_component_bound")
        start = total
        total += int(pcm.size)
        rows.append(
            {
                "ordinal": ordinal,
                "wav_sha256": wav_sha,
                "pcm_sha256": hashlib.sha256(memoryview(pcm).cast("B")).hexdigest(),
                "start_sample": start,
                "end_sample": total,
            }
        )
        arrays.append(pcm)
        total += 24000
        if total > MAX_SOURCE_SAMPLES:
            raise SourceEffectError("source_sequence_duration_bound")
    pcm = np.zeros(total, dtype="float32")
    for row, array in zip(rows, arrays):
        pcm[row["start_sample"] : row["end_sample"]] = array
    pcm = np.frombuffer(pcm.tobytes(), dtype="float32")
    manifest = {
        "schema_version": 1,
        "kind": "declared_generated_recording_sequence",
        "cohort": cohort,
        "transport_acoustic_source": "scripted",
        "sample_rate": RATE,
        "block_samples": BLOCK,
        "source_samples": total,
        "source_pcm_sha256": hashlib.sha256(memoryview(pcm).cast("B")).hexdigest(),
        "components": rows,
        "original_component_samples": sum(x.size for x in arrays),
        "generated_quiet_samples": (len(rows) + 1) * 24000,
        "recipe": {
            "startup_quiet_samples": 24000,
            "between_quiet_samples": 24000,
            "after_last_quiet_samples": 24000,
            "component_PCM_unmodified": True,
            "source_paced": True,
            "resets_between_components": False,
        },
        "original_recording_or_physical_evidence": False,
        "EOF_completion": False,
    }
    return GeneratedRecordingSequence(
        pcm, json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    )


def score_source_effects(manifest, result, expected_stop):
    """Labels enter only after replay; false semantics never require a seed."""
    components = manifest["components"]
    if (
        type(expected_stop) not in (tuple, list)
        or len(expected_stop) != len(components)
        or any(type(value) is not bool for value in expected_stop)
    ):
        raise SourceEffectError("source_effect_scoring_labels")
    events = [[] for _ in components]
    unassigned = []
    for attempt in result["attempts"]:
        if not attempt["semantic_STOP_APPLIED_observed"]:
            continue
        start, end = attempt["source_start_sample"], attempt["source_end_sample"]
        overlaps = [
            row["ordinal"]
            for row in components
            if max(start, row["start_sample"]) < min(end, row["end_sample"])
        ]
        if len(overlaps) == 1:
            events[overlaps[0]].append(attempt)
        else:
            unassigned.append(attempt["attempt_ordinal"])
    positive = [
        bool(label and any(a["complete_positive_effect"] for a in rows))
        for label, rows in zip(expected_stop, events)
    ]
    false_components = sum(
        not label and bool(rows) for label, rows in zip(expected_stop, events)
    )
    false_events = sum(
        len(rows) for label, rows in zip(expected_stop, events) if not label
    )
    counts = {
        "components": len(components),
        "expected_STOP": sum(expected_stop),
        "expected_negative": len(components) - sum(expected_stop),
        "true_STOP_effects": sum(positive),
        "missed_STOP_effects": sum(expected_stop) - sum(positive),
        "false_STOP_components": false_components,
        "false_STOP_events": false_events,
        "semantic_STOP_events": sum(len(rows) for rows in events),
        "positive_semantic_without_complete_effect": sum(
            label and bool(rows) and not good
            for label, rows, good in zip(expected_stop, events, positive)
        ),
        "semantic_events_without_ready_seed": sum(
            not a["seed_ready"] for rows in events for a in rows
        ),
        "duplicate_semantic_events": sum(max(0, len(rows) - 1) for rows in events),
        "unassigned_semantic_events": len(unassigned)
        + result["stray_verified_stop_events"],
        "model_resets_during_stream": result.get("raw_model_resets_during_stream", 0),
        "applied_callback_without_semantic_event": sum(
            a.get("runtime_applied") is True and not a["semantic_STOP_APPLIED_observed"]
            for a in result["attempts"]
        ),
    }
    signed_component_end_latency = []
    for row, label, attempts in zip(components, expected_stop, events):
        if not label:
            continue
        for attempt in attempts:
            if not attempt["complete_positive_effect"]:
                continue
            end_seconds = row["end_sample"] / RATE
            clocks = {
                "STOP_APPLIED_observed": attempt["semantic_observed_wall_seconds"],
                "seed_cancel_observed": attempt["seed_cancel_observed_wall_seconds"],
                "exact_null_cut_observed": attempt["null_cut_observed_wall_seconds"],
            }
            anchors = {
                "actual_source_boundary": attempt["source_end_sample"],
                "last_positive_raw_VAD_window": attempt.get(
                    "last_positive_window_end_sample"
                ),
                "proven_natural_raw_release": attempt.get(
                    "proven_natural_release_window_end_sample"
                ),
            }
            signed_component_end_latency.append(
                {
                    "component_ordinal": row["ordinal"],
                    "attempt_ordinal": attempt["attempt_ordinal"],
                    "signed_seconds_after_component_end": {
                        key: value - end_seconds
                        for key, value in clocks.items()
                        if value is not None
                    },
                    "signed_seconds_after_source_anchors": {
                        name: {
                            key: value - point / RATE
                            for key, value in clocks.items()
                            if value is not None
                        }
                        for name, point in anchors.items()
                        if point is not None
                    },
                }
            )
    anchor_n = {
        name: sum(
            name in row["signed_seconds_after_source_anchors"]
            for row in signed_component_end_latency
        )
        for name in (
            "actual_source_boundary",
            "last_positive_raw_VAD_window",
            "proven_natural_raw_release",
        )
    }
    return {
        "counts": counts,
        "latency_anchor_observations": anchor_n,
        "per_component_semantic_event_counts": [len(rows) for rows in events],
        "positive_effect_mask": positive,
        "unassigned_attempt_ordinals": unassigned,
        "signed_component_end_latencies": signed_component_end_latency,
        "latency_scope": "model_source_and_observed_Runtime_events_not_human_EOU_or_DAC",
        "passed": counts["true_STOP_effects"] == counts["expected_STOP"]
        and counts["false_STOP_events"]
        == counts["unassigned_semantic_events"]
        == counts["duplicate_semantic_events"]
        == counts["applied_callback_without_semantic_event"]
        == counts["model_resets_during_stream"]
        == 0,
    }


def source_effects_source_binding(root):
    from pathlib import Path
    import json

    root = Path(root).resolve(strict=True)
    rows = {}
    for name in (
        "tools/verified_stop_source_effects.py",
        "tests/test_verified_stop_source_effects.py",
        "tools/verified_stop_source_output.py",
        "tests/test_verified_stop_source_output.py",
    ):
        path = root / name
        if (
            path.resolve(strict=True) != path
            or not path.is_file()
            or path.stat().st_size > 1024**2
        ):
            raise SourceEffectError("source_effect_source_binding")
        rows[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "files": rows,
        "sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
