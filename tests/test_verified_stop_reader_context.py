"""Causal frame metadata is copied before native reads without waiting on admission."""
import threading
import numpy as np
import pytest
from always_on_agent.input_causes import InputCauseRegistry
from core.media_session import CaptureMediaSession


class Source:
    actual_samplerate = 1000
    actual_device = 'public-fake-input'
    generation = 1

    def __init__(self, during_first_read=lambda: None):
        self.during_first_read = during_first_read
        self.release = threading.Event()
        self.reads = 0

    def read(self, frames):
        self.reads += 1
        if self.reads == 1:
            self.during_first_read()
            return np.zeros(frames, dtype='float32'), False
        self.release.wait(2.0)
        return np.zeros(frames, dtype='float32'), False


def test_new_input_during_read_cannot_retag_that_old_block_as_new_voice():
    registry = InputCauseRegistry()
    channel = registry.observer.open_channel()
    before = registry.context_cell.value
    source = Source(registry.reserve_explicit)
    session = CaptureMediaSession(source, block_seconds=.1,
        input_context_cell=registry.context_cell)
    session.start()
    try:
        block = session.take(timeout=1.0)
        assert block is not None
        assert block.context.input_observation is before
        assert block.context.input_observation is not registry.context_cell.value
        assert registry.observer.register_audio(channel, block.context.input_observation, block.sequence) is None
        session.finish(block)
    finally:
        session.request_stop()
        source.release.set()
        assert session.join(timeout=1.0)


def test_reader_snapshot_does_not_wait_on_the_registry_effect_lock():
    effect_lock = threading.RLock()
    registry = InputCauseRegistry(effect_lock=effect_lock)
    source = Source()
    session = CaptureMediaSession(source, block_seconds=.1,
        input_context_cell=registry.context_cell)
    with effect_lock:
        session.start()
        try:
            block = session.take(timeout=1.0)
            assert block is not None
            assert block.context.input_observation is registry.context_cell.value
            session.finish(block)
        finally:
            session.request_stop()
            source.release.set()
            assert session.join(timeout=1.0)


def test_untrusted_callback_or_property_cannot_run_in_the_reader():
    class Property:
        @property
        def value(self):
            raise AssertionError('untrusted reader callback executed')
    with pytest.raises(TypeError):
        CaptureMediaSession(Source(), block_seconds=.1, input_context_cell=Property())
