"""Generation-faithful, no-sample output for scripted controller experiments.

Real Sherpa tickets, generation claims and receipt dispatch remain authoritative.
Only the output transport is replaced. No audio or physical onset is claimed.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
import time

from core.engine import PlaybackCapabilities, PlaybackOutcome
from core.engines.sherpa import PlaybackFIFOEvent, _TrackedPlaybackCall


class SourceOutputError(RuntimeError):
    """Fixed detail-free output-fixture protocol failure."""


@dataclass(frozen=True, slots=True)
class _Admission:
    generation: int
    cut_serial: int


class _SourceNullOutput:
    """One logical slot, atomically installed/detached under the receipt lock.

    No receipt lock spans the waitable playback-begin method, Runtime history,
    trace, terminal callback or delegated stop. A stop changes the serial before
    those operations, so an older admission cannot install after that cut.
    """

    def __init__(self, engine, trace):
        self.engine = engine
        self.trace = trace
        self._lock = engine._receipt_lock
        self._ticket = self._context = None
        self._runtime = self._record_cut = None
        self._cut_serial = self._cut_depth = 0
        self._closing = False
        self.started = threading.Event()

    @property
    def active(self):
        with self._lock:
            ticket = self._ticket
            return bool(ticket is not None and not ticket.terminal_queued and not ticket.terminal_sent)

    def bind_runtime(self, runtime, record_cut):
        if runtime is None or not callable(record_cut):
            raise SourceOutputError("source_output_runtime_required")
        with self._lock:
            if self._runtime is not None or self._closing:
                raise SourceOutputError("source_output_runtime_rebind")
            self._runtime, self._record_cut = runtime, record_cut

    def _stamp(self, ticket):
        with self._lock:
            if (self._closing or self._cut_depth or ticket.terminal_queued
                or ticket.terminal_sent or self._ticket is ticket):
                return None
            with self.engine._gen_lock:
                return _Admission(self.engine._speak_gen, self._cut_serial)

    def admit_ticket(self, ticket):
        if type(ticket) is not _TrackedPlaybackCall or self._runtime is None:
            raise SourceOutputError("source_output_tracked_ticket_required")
        # Stamp BEFORE any external history lookup: a stop during that lookup
        # must not let an older request borrow its newly advanced generation.
        stamp = self._stamp(ticket)
        context = None
        if stamp is not None:
            context = self._runtime._playback_history.fragment_context(ticket.speech.fragment_id)
            if context is None:
                raise SourceOutputError("source_output_fragment_context_required")
        may_claim = False
        with self._lock:
            if (stamp is not None and not self._closing and not self._cut_depth
                and stamp.cut_serial == self._cut_serial and not ticket.terminal_queued
                and not ticket.terminal_sent):
                may_claim = True
        # Use the original generation, never one borrowed after a stop. The
        # production compare rejects a newer cut even if it wins this gap.
        # Keep even test/reentrant claim hooks outside the receipt lock.
        claimed = self.engine._claim_utterance(stamp.generation) if may_claim else None
        with self._lock:
            if (claimed is not None and not self._closing and not self._cut_depth
                and stamp.cut_serial == self._cut_serial and not ticket.terminal_queued
                and not ticket.terminal_sent):
                ticket.claimed = True
            else:
                claimed = None
        # May wait on a production KWS claim. Never hold the receipt lock here.
        begun = None if claimed is None else self.engine._begin_playback_run_if_current(claimed)
        previous = None
        accepted = False
        at = None
        with self._lock:
            with self.engine._gen_lock:
                accepted = bool(
                    stamp is not None and begun is not None and not self._closing
                    and not self._cut_depth and stamp.cut_serial == self._cut_serial
                    and claimed == self.engine._speak_gen
                    and not self.engine._stop_speaking.is_set()
                    and not self.engine._playback_stopping.is_set()
                    and self.engine._running.is_set()
                    and not ticket.terminal_queued and not ticket.terminal_sent
                )
                if accepted:
                    previous = self._ticket
                    self._ticket, self._context = ticket, context
                    self.engine._now_playing = ticket.speech.text
                    self.engine._recent_spoken.append(ticket.speech.text)
                    self.engine._receipt_events.append(PlaybackFIFOEvent(kind="started", tag=ticket))
                    at = time.perf_counter()
                    self.started.set()
        # Only the real dispatcher calls started/terminal callbacks. Queue and
        # trace outside locks: _queue_direct_receipt can dispatch inline at close.
        if not accepted:
            self.engine._queue_direct_receipt(ticket, PlaybackOutcome.DROPPED)
            return False
        self.trace.record("simulated_output_started", at=at)
        if previous is not None and previous is not ticket:
            self.engine._queue_direct_receipt(previous, PlaybackOutcome.DROPPED)
        return True

    def _begin_cut(self, *, closing=False):
        with self._lock:
            self._cut_serial += 1
            self._cut_depth += 1
            self._closing = self._closing or closing
            self.engine._source_output_cut_depth = self._cut_depth
            value = (self._ticket, self._context, time.perf_counter())
            self._ticket = self._context = None
            self.started.clear()
            return value

    def _finish_cut(self, value):
        with self._lock:
            self._cut_depth -= 1
            self.engine._source_output_cut_depth = self._cut_depth
        ticket, context, at = value
        self.trace.record("null_output_stop", at=at)
        if ticket is not None:
            if self._record_cut is not None:
                self._record_cut(ticket.speech.fragment_id, context, at)
            self.engine._queue_direct_receipt(ticket, PlaybackOutcome.INTERRUPTED)

    def cut(self):
        """Detach this exact logical slot without inventing a controller STOP."""
        self._finish_cut(self._begin_cut())


def source_output_engine_type(base):
    class SourceOutput(base):
        def __init__(self, *args, trace, **kwargs):
            super().__init__(*args, **kwargs)
            self.effect_trace = trace
            self._source_output_cut_depth = 0
            self.held_output = _SourceNullOutput(self, trace)

        @property
        def playback_capabilities(self):
            return PlaybackCapabilities(tracked_terminal=True, exact_started=True,
                sample_counts=False, speech_style_hints=False)

        def _submit_playback(self, text, *, on_done, ticket, style):
            self.held_output.admit_ticket(ticket)

        def stop_speaking(self):
            value = self.held_output._begin_cut()
            try:
                return super().stop_speaking()
            finally:
                self.held_output._finish_cut(value)

        def stop(self):
            value = self.held_output._begin_cut(closing=True)
            try:
                return super().stop()
            finally:
                self.held_output._finish_cut(value)

    return SourceOutput
