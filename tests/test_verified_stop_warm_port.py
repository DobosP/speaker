"""Warm-only verifier borrowing cannot construct or wait for a native model."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from core.engines._endpoint_lease import EndpointModelLease, EndpointTryStatus
from core.engines._sense_voice import SenseVoiceEndpointRecognizer


def test_cold_try_never_loads_and_warm_try_uses_same_handle():
    loads = []; native = object()
    lease = EndpointModelLease(lambda: loads.append(True) or native, lambda _native: None)
    assert lease.try_run_warmed(lambda _native: "forbidden").status is EndpointTryStatus.COLD
    assert loads == []
    lease.run(lambda _native: None)
    result = lease.try_run_warmed(lambda borrowed: borrowed is native)
    assert result.status is EndpointTryStatus.DECODED and result.value is True
    assert loads == [True]
    assert lease.retire()
    assert lease.wait_closed(1)


def test_blocked_warm_is_busy_without_waiting_or_loading_again():
    entered, release = threading.Event(), threading.Event()
    loads = []
    def load():
        loads.append(True); entered.set(); assert release.wait(2); return object()
    lease = EndpointModelLease(load, lambda _native: None)
    thread = threading.Thread(target=lambda: lease.run(lambda _native: None))
    thread.start()
    try:
        assert entered.wait(1)
        assert lease.try_run_warmed(lambda _native: "not entered").status is EndpointTryStatus.BUSY
        assert loads == [True]
    finally:
        release.set(); thread.join(1); lease.retire(); assert lease.wait_closed(1)


def test_entered_owner_retains_handle_until_return_after_retirement():
    entered, release = threading.Event(), threading.Event()
    freed, results = [], []
    native = object()
    lease = EndpointModelLease(lambda: native, lambda value: freed.append(value) or None)
    lease.run(lambda _native: None)
    def operation(value):
        assert value is native; entered.set(); assert release.wait(2); return "private result"
    thread = threading.Thread(target=lambda: results.append(lease.try_run_warmed(operation)))
    thread.start()
    try:
        assert entered.wait(1)
        assert lease.retire() is False
        assert not freed and not lease.closed
        assert lease.try_run_warmed(operation).status is EndpointTryStatus.RETIRED
    finally:
        release.set(); thread.join(1)
    assert results[0].status is EndpointTryStatus.RETIRED
    assert freed == [native] and lease.closed


def test_private_operation_exception_is_closed_error_and_does_not_escape(capsys, caplog):
    lease = EndpointModelLease(object, lambda _native: None); lease.run(lambda _native: None)
    def fail(_native): raise RuntimeError("PRIVATE ERROR DETAIL")
    result = lease.try_run_warmed(fail)
    assert result.status is EndpointTryStatus.ERROR and result.value is None
    assert "PRIVATE" not in repr(result) + caplog.text
    assert capsys.readouterr() == ("", "")
    lease.retire(); assert lease.wait_closed(1)


def test_reentrant_retire_and_release_run_without_state_lock():
    free_calls = []
    lease = None
    def release(_native):
        assert lease._state.acquire(blocking=False)
        lease._state.release(); free_calls.append(True)
    lease = EndpointModelLease(object, release); lease.run(lambda _native: None)
    def operation(_native):
        assert lease.retire() is False
        return "not publishable after retirement"
    assert lease.try_run_warmed(operation).status is EndpointTryStatus.RETIRED
    assert lease.closed and free_calls == [True]


def make_voter(tmp_path, *, fail=False):
    calls = {"loads": 0, "rates": [], "pcm": []}
    class Native:
        def create_stream(self):
            result = SimpleNamespace(text="Stop.")
            def accept(rate, pcm): calls["rates"].append(rate); calls["pcm"].append(pcm.copy())
            return SimpleNamespace(result=result, accept_waveform=accept)
        def decode_stream(self, _stream):
            if fail: raise RuntimeError("PRIVATE MODEL ERROR")
    def factory(**_kwargs): calls["loads"] += 1; return Native()
    voter = SenseVoiceEndpointRecognizer(tmp_path, model_validator=lambda path:path, model_factory=factory)
    return voter, calls


def test_sense_try_requires_warm_same_cpu_model_and_all_original_samples(tmp_path):
    voter, calls = make_voter(tmp_path)
    pcm = np.linspace(-.2, .2, 16000, dtype="float32")
    assert voter.try_transcribe_warmed(pcm, 16000).status is EndpointTryStatus.COLD
    assert calls["loads"] == 0
    voter.warm()
    result = voter.try_transcribe_warmed(pcm, 16000)
    assert result.status is EndpointTryStatus.DECODED and result.value.text == "Stop."
    assert calls["loads"] == 1 and calls["rates"] == [16000]
    assert np.array_equal(calls["pcm"][0], pcm)
    assert "Stop" not in repr(result)
    voter.close(); assert voter._endpoint_lease.wait_closed(1)


@pytest.mark.parametrize(("pcm", "rate"), [
    (np.zeros(0, dtype="float32"), 16000), (np.zeros(32, dtype="float32"), True),
(np.array([float('nan')], dtype="float32"), 16000),
    (np.zeros((2,16), dtype="float32"), 16000), (np.zeros(32, dtype="int16"), 16000),
])
def test_sense_try_invalid_input_never_loads_or_resamples(tmp_path, pcm, rate):
    voter, calls = make_voter(tmp_path)
    assert voter.try_transcribe_warmed(pcm, rate).status is EndpointTryStatus.ERROR
    assert calls["loads"] == 0
    voter.close(); assert voter._endpoint_lease.wait_closed(1)


def test_sense_native_error_is_detail_free_and_not_retried(tmp_path):
    voter, calls = make_voter(tmp_path, fail=True); voter.warm()
    result = voter.try_transcribe_warmed(np.zeros(32, dtype="float32"),16000)
    assert result.status is EndpointTryStatus.ERROR
    assert calls["loads"] == 1 and len(calls["rates"]) == 1
    assert "PRIVATE" not in repr(result)
    voter.close(); assert voter._endpoint_lease.wait_closed(1)


def test_sense_warm_try_resamples_full_48k_source_without_identity_domain_change(tmp_path):
    original = np.arange(48000, dtype="float32") / 48000
    before = original.copy()
    seen = []
    class Resampler:
        def __init__(self, source_rate, target_rate, *, quality):
            assert (source_rate, target_rate, quality) == (48000,16000,"VHQ")
        def process(self, pcm, *, last):
            assert last is True
            seen.append(pcm.copy())
            return pcm[::3].copy()
    native_inputs = []
    class Native:
        def create_stream(self):
            return SimpleNamespace(result=SimpleNamespace(text="Stop"),
                accept_waveform=lambda rate,pcm:native_inputs.append((rate,pcm.copy())))
        def decode_stream(self, stream): pass
    voter = SenseVoiceEndpointRecognizer(tmp_path, model_validator=lambda p:p,
        model_factory=lambda **kw:Native(),resampler_factory=Resampler)
    voter.warm()
    result = voter.try_transcribe_warmed(original,48000)
    assert result.status is EndpointTryStatus.DECODED and result.value.audio_seconds == 1
    assert np.array_equal(seen[0],before) and np.array_equal(original,before)
    assert native_inputs[0][0] == 16000 and np.array_equal(native_inputs[0][1],before[::3])
    voter.close(); assert voter._endpoint_lease.wait_closed(1)


def test_source_revalidation_happens_outside_lease_state_lock_before_native(tmp_path):
    voter,calls=make_voter(tmp_path);voter.warm()
    def stale():
        assert voter._endpoint_lease._state.acquire(blocking=False)
        voter._endpoint_lease._state.release()
        return False
    result=voter.try_transcribe_warmed(np.zeros(32,dtype="float32"),16000,is_current=stale)
    assert result.status is EndpointTryStatus.ERROR and calls["rates"]==[]
    voter.close();assert voter._endpoint_lease.wait_closed(1)
