"""Bounded causal input ownership; observations never admit or cancel work.

Readers copy ``port.context_cell.value`` and their existing sequence into each
frame. That read takes no registry lock and invokes no callback. Register one
burst later, using its EARLIEST retained frame; quiet frames register nothing.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from threading import Lock, RLock


@dataclass(frozen=True, eq=False, repr=False)
class SourceCause:
    """Opaque registry-owned identity, never reconstructed from scalar fields."""
    _owner: object = field(repr=False)

    def __repr__(self) -> str:
        return "SourceCause(<opaque>)"


@dataclass(frozen=True, eq=False, repr=False)
class SourceChannel:
    _owner: object = field(repr=False)


@dataclass(frozen=True, eq=False)
class ReaderContext:
    epoch: int
    barrier: int
    _owner: object = field(repr=False)


class ReaderContextCell:
    """Read-only consumer view; owner publishes one immutable object reference."""
    __slots__ = ("_value",)

    def __init__(self, value: ReaderContext):
        self._value = value

    @property
    def value(self) -> ReaderContext:
        return self._value


@dataclass
class _Entry:
    channel: SourceChannel | None
    context: ReaderContext
    sequence: int
    order: tuple[int, int]
    epoch: int
    barrier: int
    consumed: bool = False
    promoted: bool = False


class InputObservationPort:
    """Producer view: observation and liveness only, never admission/actuation."""
    __slots__ = ("_registry", "context_cell")

    def __init__(self, registry: InputCauseRegistry):
        self._registry = registry
        self.context_cell = registry.context_cell

    def open_channel(self) -> SourceChannel:
        return self._registry._open_channel()

    def close_channel(self, channel: SourceChannel) -> None:
        self._registry._close_channel(channel)

    def register_audio(
        self, channel: SourceChannel, captured_context: ReaderContext,
        first_sequence: int,
    ) -> SourceCause | None:
        return self._registry._register_audio(channel, captured_context, first_sequence)

    def is_live(self, cause: SourceCause) -> bool:
        """Whether this observation may still verify/publish a STOP proposal."""
        return self._registry._stop_current(cause)

    def is_preserved(self, cause: SourceCause, original_reader_context: ReaderContext) -> bool:
        """Read one exact still-current own-barge continuation; grant no effect."""
        return self._registry._preserved(cause, original_reader_context)


class InputCauseRegistry:
    """One ordered source ledger; runtime serializes privileged effects itself.

    Audio generations may promote the SAME cause repeatedly. A later observed
    burst only withholds older STOP proposals; it cannot prevent older ordinary
    ASR admission. Explicit arrivals/source resets replace the reader context.
    Eviction advances a replay floor, so evicted source integers cannot revive.
    """
    def __init__(self, *, epoch: int = 0, max_causes: int = 64, effect_lock=None):
        if type(epoch) is not int or epoch < 0 or type(max_causes) is not int or not 1 <= max_causes <= 1024:
            raise ValueError("invalid input cause limits")
        if effect_lock is not None and not isinstance(effect_lock, type(RLock())):
            raise TypeError("input cause effects require an owned RLock")
        self._effect_lock = effect_lock if effect_lock is not None else nullcontext()
        self._owner = object()
        self.context_cell = ReaderContextCell(ReaderContext(epoch, 0, self._owner))
        self.observer = InputObservationPort(self)
        self._lock = Lock()
        self._capacity = max_causes
        self._channel: SourceChannel | None = None
        self._entries: dict[SourceCause, _Entry] = {}
        self._keys: dict[tuple[SourceChannel, ReaderContext, int], SourceCause] = {}
        self._floor = -1
        self._observed: tuple[int, int] | None = None
        self._admitted: tuple[int, int] | None = None

    def _reset_locked(self, epoch: int, *, keep_explicit: bool = False) -> None:
        old = self.context_cell.value
        explicit = next(((cause, entry) for cause, entry in self._entries.items()
                         if keep_explicit and entry.channel is None
                         and entry.order == self._admitted
                         and self._valid_locked(cause) is not None), None)
        self.context_cell._value = ReaderContext(epoch, old.barrier + 1, self._owner)
        self._entries.clear(); self._keys.clear()
        self._floor = -1
        self._observed = self._admitted = None
        if explicit is not None:
            cause, entry = explicit
            entry.barrier = self.context_cell.value.barrier
            self._insert_locked(cause, entry)
            self._admitted = entry.order

    def _valid_locked(self, cause: SourceCause) -> _Entry | None:
        entry = self._entries.get(cause) if type(cause) is SourceCause else None
        context = self.context_cell.value
        if (entry is None or entry.consumed or entry.epoch != context.epoch
            or entry.barrier != context.barrier
            or (entry.channel is not None and entry.channel is not self._channel)):
            return None
        return entry

    def _stop_current_locked(self, cause: SourceCause) -> bool:
        entry = self._valid_locked(cause)
        return bool(entry is not None and entry.channel is not None
                    and (self._observed is None or entry.order >= self._observed)
                    and (self._admitted is None or entry.order >= self._admitted))

    def _stop_current(self, cause: SourceCause) -> bool:
        with self._lock:
            return self._stop_current_locked(cause)

    def _preserved(self, cause: SourceCause, original_reader_context: ReaderContext) -> bool:
        # Registry facts only: no Runtime/effect lock, callback, admission,
        # generation change or inferred equivalence of reader integer fields.
        with self._lock:
            entry = self._valid_locked(cause)
            return bool(type(original_reader_context) is ReaderContext
                        and entry is not None and entry.channel is not None
                        and entry.promoted and entry.context is original_reader_context
                        and original_reader_context is not self.context_cell.value
                        and self._stop_current_locked(cause))

    def _insert_locked(self, cause: SourceCause, entry: _Entry) -> None:
        self._entries[cause] = entry
        if entry.channel is not None:
            self._keys[(entry.channel, entry.context, entry.sequence)] = cause
        while len(self._entries) > self._capacity:
            oldest = min(self._entries, key=lambda item: self._entries[item].order)
            removed = self._entries.pop(oldest)
            if removed.channel is not None:
                self._keys.pop((removed.channel, removed.context, removed.sequence), None)
                if removed.context is self.context_cell.value:
                    self._floor = max(self._floor, removed.sequence)

    def _open_channel(self) -> SourceChannel:
        with self._effect_lock, self._lock:
            self._reset_locked(self.context_cell.value.epoch, keep_explicit=True)
            self._channel = SourceChannel(self._owner)
            return self._channel

    def _close_channel(self, channel: SourceChannel) -> None:
        with self._effect_lock, self._lock:
            if type(channel) is SourceChannel and channel is self._channel:
                self._reset_locked(self.context_cell.value.epoch, keep_explicit=True)
                self._channel = None

    def _register_audio(self, channel, captured_context, first_sequence):
        if type(first_sequence) is not int or first_sequence < 0:
            return None
        with self._effect_lock, self._lock:
            if (type(channel) is not SourceChannel or channel is not self._channel
                or type(captured_context) is not ReaderContext):
                return None
            key = (channel, captured_context, first_sequence)
            existing = self._keys.get(key)
            if existing is not None:
                return existing if self._valid_locked(existing) is not None else None
            context = self.context_cell.value
            if captured_context is not context or first_sequence <= self._floor:
                return None
            cause = SourceCause(self._owner)
            entry = _Entry(channel, context, first_sequence,
                           (context.barrier, first_sequence), context.epoch, context.barrier)
            self._insert_locked(cause, entry)
            if self._observed is None or entry.order > self._observed:
                self._observed = entry.order
            return cause if self._valid_locked(cause) is not None else None

    def reserve_explicit(self) -> SourceCause:
        """An actual typed/manual arrival immediately reserves its new barrier."""
        with self._effect_lock, self._lock:
            self._reset_locked(self.context_cell.value.epoch)
            context = self.context_cell.value
            cause = SourceCause(self._owner)
            entry = _Entry(None, context, -1, (context.barrier, -1), context.epoch, context.barrier)
            self._insert_locked(cause, entry)
            self._admitted = entry.order
            return cause

    def can_admit(self, cause: SourceCause) -> bool:
        """Pure ordinary-input check; newer unadmitted observations do not veto."""
        with self._lock:
            entry = self._valid_locked(cause)
            return bool(entry is not None
                        and (self._admitted is None or entry.order >= self._admitted))

    def can_barge(self, cause: SourceCause) -> bool:
        """A current audio cause may preserve its own barge continuation once."""
        with self._lock:
            entry = self._valid_locked(cause)
            return bool(entry is not None and not entry.promoted
                        and self._stop_current_locked(cause))

    def admit(self, cause: SourceCause) -> bool:
        """Admit an input cause, not a numeric runtime generation. Idempotent."""
        with self._effect_lock, self._lock:
            entry = self._valid_locked(cause)
            if entry is None or (self._admitted is not None and entry.order < self._admitted):
                return False
            self._admitted = entry.order
            return True

    def claim_stop(self, cause: SourceCause) -> bool:
        """Consume once after runtime validates every other proof under its lock."""
        with self._effect_lock, self._lock:
            if not self._stop_current_locked(cause):
                return False
            self._entries[cause].consumed = True
            return True

    def advance_epoch(self, epoch: int, *, preserve_cause: SourceCause | None = None) -> bool:
        """Revoke old input; only an exact current own-barge cause may continue.

        Epoch always advances on a valid new epoch, even if preservation fails.
        The caller must not use a False preservation result as an admission.
        """
        with self._effect_lock, self._lock:
            if type(epoch) is not int or epoch <= self.context_cell.value.epoch:
                return False
            entry = self._valid_locked(preserve_cause)
            preserve = (entry is not None and entry.channel is not None
                        and not entry.promoted and self._stop_current_locked(preserve_cause))
            self._reset_locked(epoch)
            if preserve:
                entry.epoch = epoch; entry.barrier = self.context_cell.value.barrier
                entry.promoted = True
                self._insert_locked(preserve_cause, entry)
                self._observed = self._admitted = entry.order
            return bool(preserve_cause is None or preserve)
