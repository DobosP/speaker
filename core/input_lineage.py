"""Early stale-event rejection for typed acoustic transcript updates."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace

from always_on_agent.acoustic import AcousticLineage


@dataclass(frozen=True)
class _TurnState:
    revision: int
    closed: bool
    first_input_cursor: tuple[int, int] | None = None
    input_scope: tuple[int, int] | None = None


class AcousticRevisionGate:
    """Accept strictly increasing revisions and exactly one final per turn.

    The gate is intentionally independent from owner verification and runtime
    response generations. It rejects stale recognizer output before that output
    can allocate preprocessing work; it never upgrades trust.
    """

    def __init__(self, *, max_turns: int = 1024) -> None:
        self._max_turns = max(1, int(max_turns))
        self._turns: OrderedDict[tuple[str, int, int, str], _TurnState] = OrderedDict()
        self._stream_high_water: OrderedDict[str, int] = OrderedDict()

    def can_accept(
        self, acoustic: AcousticLineage | None, revision: int, *, final: bool,
        input_cursor: tuple[int, int] | None = None,
    ) -> bool:
        """Pure preflight matching accept; never advances revision/high-water."""
        if input_cursor is not None and not self._valid_input_pair(input_cursor, minimum_generation=0):
            return False
        if acoustic is None:
            return True
        if type(revision) is not int or revision < 0:
            return False
        high = {}
        for span in acoustic.spans:
            if span.turn_index is not None:
                latest = high.get(span.stream_id, self._stream_high_water.get(span.stream_id, -1))
                if span.turn_index < latest:
                    return False
                high[span.stream_id] = max(latest, span.turn_index)
            previous = self._turns.get(span.key)
            if previous is not None and (previous.closed or revision <= previous.revision):
                return False
        return True

    def accept(
        self,
        acoustic: AcousticLineage | None,
        revision: int,
        *,
        final: bool,
        input_cursor: tuple[int, int] | None = None,
    ) -> bool:
        if input_cursor is not None and not self._valid_input_pair(input_cursor, minimum_generation=0):
            return False
        if acoustic is None:
            return True
        if isinstance(revision, bool) or not isinstance(revision, int):
            return False
        if revision < 0:
            return False
        pending: list[tuple[tuple[str, int, int, str], _TurnState]] = []
        pending_high_water: dict[str, int] = {}
        for span in acoustic.spans:
            key = span.key
            if span.turn_index is not None:
                high_water = pending_high_water.get(
                    span.stream_id,
                    self._stream_high_water.get(span.stream_id, -1),
                )
                if span.turn_index < high_water:
                    return False
                pending_high_water[span.stream_id] = max(high_water, span.turn_index)
            previous = self._turns.get(key)
            if previous is not None and (
                previous.closed or revision <= previous.revision
            ):
                return False
            pending.append((key, _TurnState(
                revision, bool(final),
                previous.first_input_cursor if previous is not None else input_cursor,
                previous.input_scope if previous is not None else None,
            )))
        for key, state in pending:
            self._turns[key] = state
            self._turns.move_to_end(key)
        for stream_id, high_water in pending_high_water.items():
            self._stream_high_water[stream_id] = high_water
            self._stream_high_water.move_to_end(stream_id)
        while len(self._turns) > self._max_turns:
            self._turns.popitem(last=False)
        while len(self._stream_high_water) > self._max_turns:
            self._stream_high_water.popitem(last=False)
        return True

    @staticmethod
    def _valid_input_pair(pair: object, *, minimum_generation: int = 1) -> bool:
        return (
            type(pair) is tuple and len(pair) == 2
            and type(pair[0]) is int and pair[0] >= minimum_generation
            and type(pair[1]) is int and pair[1] >= 0
        )

    def _observed_partial_states(
        self, acoustic: AcousticLineage | None, revision: int,
    ) -> list[tuple[tuple[str, int, int, str], _TurnState]] | None:
        if acoustic is None or not isinstance(acoustic, AcousticLineage):
            return None
        if type(revision) is not int or revision < 0:
            return None
        states = []
        for span in acoustic.spans:
            previous = self._turns.get(span.key)
            if (
                previous is None or previous.closed or previous.revision != revision
                or (span.turn_index is not None
                    and span.turn_index < self._stream_high_water.get(span.stream_id, -1))
            ):
                return None
            states.append((span.key, previous))
        return states

    def observed_partial_scope(
        self, acoustic: AcousticLineage | None, revision: int,
        input_cursor: tuple[int, int],
    ) -> tuple[int, int] | None:
        """Read immutable input ownership, refusing an older unclaimed span.

        A previously ambient span may first claim a fence only if no intervening
        input arrived since its first observation. A claimed span always keeps
        its original pair, even if the runtime's global fence has been replaced.
        """
        if not self._valid_input_pair(input_cursor, minimum_generation=0):
            raise ValueError("partial input cursor is invalid")
        if acoustic is None:
            return None  # Legacy text keeps its unchanged EventBus policy.
        states = self._observed_partial_states(acoustic, revision)
        if states is None:
            raise ValueError("partial observation is not current")
        scopes = {state.input_scope for _, state in states if state.input_scope is not None}
        if len(scopes) > 1 or any(
            state.input_scope is None and state.first_input_cursor != input_cursor
            for _, state in states
        ):
            raise ValueError("partial observation has stale input ownership")
        return next(iter(scopes)) if scopes else None

    def bind_observed_partial_scope(
        self, acoustic: AcousticLineage | None, revision: int,
        input_cursor: tuple[int, int], input_scope: tuple[int, int],
    ) -> bool:
        """Claim an observed acoustic span once; never rebase an existing pair."""
        if not self._valid_input_pair(input_scope):
            return False
        if acoustic is None:
            return True  # Cannot turn text-only STOP into an admitted control.
        try:
            previous = self.observed_partial_scope(acoustic, revision, input_cursor)
        except ValueError:
            return False
        if previous is not None and previous != input_scope:
            return False
        states = self._observed_partial_states(acoustic, revision)
        for key, state in states:
            self._turns[key] = replace(state, input_scope=input_scope)
        return True

    def final_input_is_current(
        self, acoustic: AcousticLineage | None, input_cursor: tuple[int, int],
    ) -> bool:
        """A delayed final cannot mint a new input from an older observed span."""
        if not self._valid_input_pair(input_cursor, minimum_generation=0):
            return False
        if acoustic is None:
            return True
        for span in acoustic.spans:
            previous = self._turns.get(span.key)
            if previous is None:
                continue
            if previous.closed:
                return False
            bound = previous.input_scope or previous.first_input_cursor
            if bound is not None and bound != input_cursor:
                return False
        return True

    def close_observed_partial(
        self, acoustic: AcousticLineage | None, revision: int,
        *, input_scope: tuple[int, int] | None = None,
    ) -> bool:
        """Retire only the exact already-observed partial consumed by a control.

        No new turn/revision is fabricated. The optional expected pair must be
        the producer's already-bound scope; never a consumer's current counter.
        Runtime holds its terminal-effect lock while checking and committing.
        """
        states = self._observed_partial_states(acoustic, revision)
        if states is None:
            return False
        if input_scope is not None:
            if (not self._valid_input_pair(input_scope)
                or any(state.input_scope != input_scope for _, state in states)):
                return False
        for key, state in states:
            self._turns[key] = replace(state, closed=True)
            self._turns.move_to_end(key)
        return True

    def clear(self) -> None:
        self._turns.clear()
        self._stream_high_water.clear()
