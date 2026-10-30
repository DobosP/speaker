"""Research replay over the shared core-only pinned raw Silero implementation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
import time
import numpy as np

from core.engines._silero_raw_v4 import (
    MODEL_SHA256, MODEL_BYTES, RATE, WINDOW, MAX_FEED, MAX_REPLAY,
    THRESHOLD, NEGATIVE, MIN_SPEECH, MIN_SILENCE, MAX_SPEECH,
    FORCED_THRESHOLD, FORCED_SILENCE, RawVadError, WindowProbability,
    NativeAdmissionEmulator, RawPresenceTracker,
    _read_pinned_model, _pcm,
    RawV4Observer as _CoreRawV4Observer,
)


class RawV4Observer(_CoreRawV4Observer):
    """Research keeps its original strict unit-range input contract."""
    def __init__(self,model_path,*,session_factory=None):
        super().__init__(model_path,session_factory=session_factory,
            _model_reader=_read_pinned_model,_require_unit_range=True)


def _native_shadow(path):
    import sherpa_onnx
    config=sherpa_onnx.VadModelConfig()
    config.silero_vad.model=str(path);config.sample_rate=RATE;config.num_threads=1;config.provider="cpu"
    return sherpa_onnx.VoiceActivityDetector(config,buffer_size_in_seconds=30)


class RawSileroParitySession:
    def __init__(self,model_path,*,raw_factory=None,native_factory=None):
        self._owner=threading.current_thread();self._closed=False
        self._raw=self._native=None
        try:
            self._raw=(raw_factory or RawV4Observer)(model_path)
            _read_pinned_model(model_path)
            self._native=(native_factory or _native_shadow)(model_path)
            _read_pinned_model(model_path)
            c=self._native.config
            s=c.silero_vad
            if (c.sample_rate!=RATE or c.num_threads!=1 or c.provider!="cpu"
                or s.threshold!=THRESHOLD or s.min_silence_duration!=.5
                or s.min_speech_duration!=.25 or s.window_size!=WINDOW or s.max_speech_duration!=20):
                raise RawVadError("raw_vad_native_config")
        except BaseException as error:
            if self._raw is not None:self._raw.close()
            native=self._native;self._native=None;del native
            if isinstance(error,(KeyboardInterrupt,SystemExit)):raise
            raise RawVadError("raw_vad_setup_failed") from None

    def __repr__(self):return "RawSileroParitySession(<research only>)"
    def lifecycle_receipt(self):return {"raw_closed":self._raw.closed,"native_closed":self._native is None}
    def close(self):
        if threading.current_thread() is not self._owner:raise RawVadError("raw_vad_foreign_owner")
        self._closed=True;clean=self._raw.close();native=self._native;self._native=None;del native
        return clean

    def replay(self,pcm,*,block_samples=1600,trace=False):
        try:return self._replay(pcm,block_samples=block_samples,trace=trace)
        except BaseException as error:
            if threading.current_thread() is self._owner:self.close()
            if isinstance(error,(KeyboardInterrupt,SystemExit)):raise
            raise RawVadError("raw_vad_replay_failed") from None

    def _replay(self,pcm,*,block_samples=1600,trace=False):
        if threading.current_thread() is not self._owner or self._closed:raise RawVadError("raw_vad_replay_fenced")
        if type(block_samples) is not int or not 0<block_samples<=MAX_FEED or type(trace) is not bool:raise RawVadError("raw_vad_block")
        pcm=_pcm(pcm,MAX_REPLAY);self._raw.reset();self._native.reset()
        emulator=NativeAdmissionEmulator();presence=RawPresenceTracker();context=object()
        counts={"blocks":0,"windows":0,"raw_positive_windows":0,"native_admitted_blocks":0,
            "admission_mismatches":0,"queue_mismatches":0,"native_queue_segments":0,
            "raw_natural_releases":0,"forced_blocks":0,"midband_windows":0,"proven_low_history_windows":0}
        rows=[];block_rows=[];mismatches=[];at=time.perf_counter();last_raw=None
        for start in range(0,pcm.size,block_samples):
            real=pcm[start:start+block_samples]
            windows=self._raw.feed(real,context=context)
            result=emulator.accept_probabilities([w.probability for w in windows])
            self._native.accept_waveform(real);admitted=bool(self._native.is_speech_detected())
            popped=0
            while not self._native.empty() and popped<64:self._native.pop();popped+=1
            if not self._native.empty():raise RawVadError("raw_vad_native_queue_bound")
            bad_admission=admitted!=result["admitted"];bad_queue=popped!=result["queue_count_delta"]
            counts["blocks"]+=1;counts["windows"]+=len(windows)
            counts["native_admitted_blocks"]+=int(admitted);counts["native_queue_segments"]+=popped
            counts["admission_mismatches"]+=int(bad_admission);counts["queue_mismatches"]+=int(bad_queue)
            counts["forced_blocks"]+=int(result["forced_mode"])
            if trace:block_rows.append({"source_prefix_samples":start+real.size,
                "native_admitted":admitted,"emulated_admitted":result["admitted"],
                "native_queue_delta":popped,"emulated_queue_delta":result["queue_count_delta"],
                "emulator_forced_mode":result["forced_mode"],
                "unclassified_tail_samples":self._raw.snapshot()["carry_samples"]})
            if (bad_admission or bad_queue) and len(mismatches)<32:mismatches.append(start+real.size)
            for window in windows:
                last_raw=presence.observe(window,forced=result["forced_mode"])
                counts["raw_positive_windows"]+=int(last_raw["raw_positive"])
                counts["raw_natural_releases"]+=int(last_raw["natural_release_observed"])
                counts["midband_windows"]+=int(last_raw["midband"])
                counts["proven_low_history_windows"]+=int(last_raw["initial_quiet_history_ready"])
                if trace:rows.append({"start_sample":window.start_sample,"end_sample":window.end_sample,
                    "probability":window.probability,**last_raw})
        tail=self._raw.snapshot()["carry_samples"]
        return {"research_only":True,"authorization":False,"model_sha256":MODEL_SHA256,"model_bytes":MODEL_BYTES,
            "provider":"CPUExecutionProvider","threads":1,"block_samples":block_samples,
            "sample_rate":RATE,"source_samples":int(pcm.size),"source_seconds":pcm.size/RATE,
            "elapsed_compute_seconds":time.perf_counter()-at,"counts":counts,"first_mismatch_source_samples":mismatches,
            "parity_passed":counts["admission_mismatches"]==counts["queue_mismatches"]==0,
            "raw_presence_is_admission":False,"direct_native_probability_comparison":False,
            "unclassified_tail_samples":tail,"EOF_padded_or_flushed":False,
            "last_raw_state":last_raw,"current_quiet_proven":bool(last_raw and last_raw["initial_quiet_history_ready"] and not tail and not last_raw["forced_invalid"]),
            "trace":rows,"block_trace":block_rows}


def source_binding(root):
    root=Path(root).resolve(strict=True);rows={}
    for name in ("tools/raw_silero_v4_observer.py","tests/test_raw_silero_v4_observer.py"):
        path=root/name
        if path.resolve(strict=True)!=path or not path.is_file() or path.stat().st_size>1024**2:raise RawVadError("raw_vad_source_binding")
        rows[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    raw=json.dumps(rows,sort_keys=True,separators=(",",":")).encode()
    return {"files":rows,"sha256":hashlib.sha256(raw).hexdigest()}
