"""Local-only, no-model fixtures for effectful STOP qualification.

The output sink is explicitly simulated: tracked logical starts/terminals have
no TTS, acoustic samples, device or DAC meaning. Models/controllers are supplied
by the actual product factory and are never replaced here.
"""

from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Callable

STAGES = frozenset(
    {
        "pcm_available",
        "raw_partial_stop",
        "raw_partial_other",
        "verified_callback",
        "verified_applied",
        "semantic_stop_applied",
        "ordinary_preemption",
        "task_started",
        "task_cancel_observed",
        "simulated_output_started",
        "null_output_stop",
        "callback_rejected",
        "source_reset",
    }
)


class EffectTrace:
    def __init__(self):
        self._lock = threading.Lock()
        self._token = None
        self._origin = 0.0
        self._counts = Counter()
        self._first = {}
        self._prefix = None

    def begin(self):
        with self._lock:
            self._token = object()
            self._origin = time.perf_counter()
            self._counts = Counter()
            self._first = {}
            self._prefix = None
            return self._token

    def finish(self):
        with self._lock:
            value = {
                "counts": dict(self._counts),
                "first_elapsed_seconds": dict(self._first),
                "first_raw_STOP_source_prefix_seconds": self._prefix,
            }
            self._token = None
            return value

    def record(self, stage, *, token=None, at=None, source_prefix=None):
        if stage not in STAGES:
            raise ValueError("invalid_effect_stage")
        at = time.perf_counter() if at is None else at
        if type(at) not in (int, float) or not math.isfinite(at):
            raise ValueError("invalid_effect_clock")
        if source_prefix is not None and (
            type(source_prefix) not in (int, float)
            or not math.isfinite(source_prefix)
            or source_prefix < 0
        ):
            raise ValueError("invalid_source_clock")
        with self._lock:
            if self._token is None or (token is not None and token is not self._token):
                return False
            elapsed = at - self._origin
            if elapsed < 0:
                raise ValueError("effect_clock_precedes_PCM")
            self._counts[stage] += 1
            self._first.setdefault(stage, elapsed)
            if stage == "raw_partial_stop" and self._prefix is None:
                self._prefix = source_prefix
            return True


@dataclass
class ProviderRun:
    task_id: str
    cancel: threading.Event = field(repr=False)
    started: threading.Event = field(default_factory=threading.Event, repr=False)
    finished: threading.Event = field(default_factory=threading.Event, repr=False)
    cancelled: threading.Event = field(default_factory=threading.Event, repr=False)


class BlockedPublicAssistant:
    """One real registered local provider, deliberately no LLM/network backend."""

    def __init__(self, trace):
        self.trace = trace
        self._lock = threading.Lock()
        self._text = ""
        self._armed = False
        self.seed = None
        self._release = threading.Event()
        self.failures = 0

    def arm(self, public_played_text):
        if (
            type(public_played_text) is not str
            or not 0 < len(public_played_text) <= 4096
        ):
            raise ValueError("invalid_public_fixture_output")
        with self._lock:
            if self.seed is not None and not self.seed.finished.is_set():
                raise RuntimeError("previous_fixture_provider_active")
            self._text = public_played_text
            self._armed = True
            self.seed = None
            self._release = threading.Event()

    def __call__(self, query, context):
        from always_on_agent.capabilities import CapabilityResult

        with self._lock:
            if not self._armed:
                return CapabilityResult(False, "", error="headless_followup_refused")
            self._armed = False
            text = self._text
            cancel = context.get("cancel_event")
            task = context.get("task_id")
            if not isinstance(cancel, threading.Event) or type(task) is not str:
                raise RuntimeError("missing_controller_fixture_context")
            run = ProviderRun(task, cancel)
            self.seed = run
            release = self._release
        emit = context.get("emit_speech")
        if not callable(emit):
            raise RuntimeError("missing_real_speech_emitter")
        emit(text)
        run.started.set()
        self.trace.record("task_started")
        try:
            while not release.is_set():
                if cancel.wait(0.005):
                    run.cancelled.set()
                    self.trace.record("task_cancel_observed")
                    break
            return CapabilityResult(False, "", error="headless_fixture_finished")
        finally:
            run.finished.set()

    def release(self):
        self._release.set()


def refuse_external_capability(query, context):
    from always_on_agent.capabilities import CapabilityResult

    return CapabilityResult(False, "", error="headless_capability_refused")


@dataclass
class _HeldTicket:
    speech: object = field(repr=False)
    terminal: Callable = field(repr=False)
    on_done: Callable | None = field(default=None, repr=False)


class HeldNullOutput:
    """A finite logical output facet; no synthesis, samples or hardware calls."""

    def __init__(self, engine, trace):
        self.engine = engine
        self.trace = trace
        self._lock = threading.Lock()
        self._ticket = None
        self.started = threading.Event()
        self.serial = 0

    def admit(self, speech, terminal, started=None, on_done=None):
        from core.engine import PlaybackOutcome, PlaybackReceipt

        with self._lock:
            old = self._ticket
            self._ticket = _HeldTicket(speech, terminal, on_done)
            self.engine._speaking.set()
            self.serial += 1
        if old is not None:
            old.terminal(
                PlaybackReceipt(old.speech.fragment_id, PlaybackOutcome.DROPPED)
            )
        if started is not None:
            started(speech.fragment_id)
        self.started.set()
        self.trace.record("simulated_output_started")

    def cut(self):
        from core.engine import PlaybackOutcome, PlaybackReceipt

        with self._lock:
            ticket = self._ticket
            self._ticket = None
            self.engine._speaking.clear()
            self.started.clear()
        self.trace.record("null_output_stop")
        if ticket is not None:
            ticket.terminal(
                PlaybackReceipt(ticket.speech.fragment_id, PlaybackOutcome.INTERRUPTED)
            )
            if ticket.on_done is not None:
                ticket.on_done()

    @property
    def active(self):
        with self._lock:
            return self._ticket is not None


def held_output_engine_type(base):
    """Override OUTPUT ONLY; actual model construction/replay/worker methods remain."""

    class HeldOutputFileReplay(base):
        def __init__(self, *args, trace, **kwargs):
            super().__init__(*args, **kwargs)
            self.effect_trace = trace
            self.held_output = HeldNullOutput(self, trace)

        @property
        def playback_capabilities(self):
            from core.engine import PlaybackCapabilities

            return PlaybackCapabilities(
                tracked_terminal=True,
                exact_started=True,
                sample_counts=False,
                speech_style_hints=False,
            )

        def speak_tracked(self, speech, *, on_terminal, on_started=None):
            self.held_output.admit(speech, on_terminal, on_started)

        def speak(self, text, on_done=None):
            from core.engine import TrackedSpeech

            self.held_output.admit(
                TrackedSpeech(f"null-legacy-{self.held_output.serial + 1}", text),
                lambda receipt: None,
                on_done=on_done,
            )

        def stop_speaking(self):
            super().stop_speaking()
            self.held_output.cut()

    return HeldOutputFileReplay


def pump_until(runtime, predicate, timeout=3.0):
    """Poll an owned production bus; pump only an explicitly nonthreaded fake."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not runtime._bus_threaded:
            runtime.bus.drain()
        if predicate():
            return True
        time.sleep(0.002)
    if not runtime._bus_threaded:
        runtime.bus.drain()
    return bool(predicate())
