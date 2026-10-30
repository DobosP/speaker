"""Research-only pinned Silero probabilities and native admission parity.

Raw presence, admitted VAD, observed low-probability history and authorization
are separate concepts. This module emits no transcript, cause, endpoint ticket,
Runtime event or STOP proposal. It never pads/flushes incomplete audio windows.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import threading
import time

import numpy as np

MODEL_SHA256 = "a35ebf52fd3ce5f1469b2a36158dba761bc47b973ea3382b3186ca15b1f5af28"
MODEL_BYTES = 1807522
RATE = 16000
WINDOW = 512
MAX_FEED = 4800
MAX_REPLAY = 180*RATE
THRESHOLD = float(np.float32(.5))
NEGATIVE = float(np.float32(np.float32(.5)-np.float32(.15)))
MIN_SPEECH = 4000
MIN_SILENCE = 8000
MAX_SPEECH = 320000
FORCED_THRESHOLD = float(np.float32(.9))
FORCED_SILENCE = 1600


class RawVadError(RuntimeError):
    """Fixed private-detail-free research failure."""


def _fingerprint(s):
    return (s.st_dev,s.st_ino,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


def _read_pinned_model(path):
    path=Path(path).absolute()
    if path.resolve(strict=True)!=path:raise RawVadError("raw_vad_model_link")
    before=path.stat()
    if not stat.S_ISREG(before.st_mode) or before.st_size!=MODEL_BYTES:
        raise RawVadError("raw_vad_model_size")
    fd=os.open(path,os.O_RDONLY|getattr(os,"O_NOFOLLOW",0))
    with os.fdopen(fd,"rb") as stream:
        if _fingerprint(os.fstat(stream.fileno()))!=_fingerprint(before):raise RawVadError("raw_vad_model_changed")
        raw=stream.read(MODEL_BYTES+1)
        after=os.fstat(stream.fileno())
    if (_fingerprint(after)!=_fingerprint(before) or _fingerprint(path.stat())!=_fingerprint(before)
        or len(raw)!=MODEL_BYTES or hashlib.sha256(raw).hexdigest()!=MODEL_SHA256):
        raise RawVadError("raw_vad_model_binding")
    return raw


def _make_ort(raw):
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=options.inter_op_num_threads=1
    options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(raw,sess_options=options,providers=["CPUExecutionProvider"])


def _validate_session(session):
    if session.get_providers()!=["CPUExecutionProvider"]:raise RawVadError("raw_vad_provider")
    options=session.get_session_options()
    if options.intra_op_num_threads!=1 or options.inter_op_num_threads!=1 or int(options.execution_mode)!=0:
        raise RawVadError("raw_vad_threads")
    expected_in=[("input","tensor(float)",["batch","sequence"]),("sr","tensor(int64)",[]),
        ("h","tensor(float)",[2,"batch",64]),("c","tensor(float)",[2,"batch",64])]
    expected_out=[("output","tensor(float)",["batch",1]),("hn","tensor(float)",[2,"batch",64]),
        ("cn","tensor(float)",[2,"batch",64])]
    for actual,expected in ((session.get_inputs(),expected_in),(session.get_outputs(),expected_out)):
        if [(x.name,x.type,x.shape) for x in actual]!=expected:raise RawVadError("raw_vad_IO")


def _pcm(value,maximum):
    if (type(value) is not np.ndarray or value.dtype!=np.dtype("float32") or value.ndim!=1
        or not 0<value.size<=maximum or not np.isfinite(value).all() or np.max(np.abs(value))>1):
        raise RawVadError("raw_vad_PCM")
    return np.array(value,dtype="float32",order="C",copy=True)


@dataclass(frozen=True,slots=True)
class WindowProbability:
    start_sample: int
    end_sample: int
    probability: float = field(repr=False)
    first_context: object = field(repr=False)
    context_mixed: bool
    context_unknown: bool


class RawV4Observer:
    """One exact owner and one CPU1 session; pending source metadata is retained."""
    def __init__(self,model_path,*,session_factory=None):
        raw=_read_pinned_model(model_path)
        self._construction=threading.current_thread();self._owner=None
        self._lock=threading.Lock();self._active=False;self._closing=False;self._closed=False
        self._session=None;self._carry=np.empty(0,dtype="float32");self._fragments=[]
        self._processed=0;self._h=self._c=None
        session=None
        try:
            session=(session_factory or _make_ort)(raw)
            _validate_session(session)
        except BaseException as error:
            del session
            if isinstance(error,(KeyboardInterrupt,SystemExit)):raise
            raise RawVadError("raw_vad_setup_failed") from None
        self._session=session
        self._reset_data()

    def __repr__(self):return "RawV4Observer(<pinned local model>)"

    def _reset_data(self):
        self._carry=np.empty(0,dtype="float32");self._fragments=[];self._processed=0
        self._h=np.zeros((2,1,64),dtype="float32");self._c=np.zeros((2,1,64),dtype="float32")

    def _require_owner(self):
        caller=threading.current_thread()
        if self._owner is None:self._owner=caller
        if self._owner is not caller:raise RawVadError("raw_vad_foreign_owner")

    @property
    def closed(self):
        with self._lock:return self._closed

    def snapshot(self):
        with self._lock:
            return {"closed":self._closed,"closing":self._closing,"active":self._active,
                "carry_samples":int(self._carry.size),"processed_samples":self._processed}

    def reset(self):
        with self._lock:
            self._require_owner()
            if self._active or self._closing:raise RawVadError("raw_vad_reset_fenced")
            self._reset_data()

    def request_close(self):
        with self._lock:self._closing=True
        return self.closed

    def close(self):
        released=None
        with self._lock:
            self._closing=True
            caller=threading.current_thread()
            allowed=(self._owner is caller or (self._owner is None and self._construction is caller))
            if self._active or not allowed:return False
            released=self._session;self._session=None
            self._carry=np.empty(0,dtype="float32");self._fragments=[];self._h=self._c=None
            self._closed=True
        del released
        return True

    def _window_context(self):
        remaining=WINDOW;first=self._fragments[0][1];mixed=False;unknown=first is None
        while remaining:
            count,context=self._fragments[0]
            mixed=mixed or context is not first;unknown=unknown or context is None
            take=min(count,remaining);remaining-=take
            if take==count:self._fragments.pop(0)
            else:self._fragments[0]=(count-take,context)
        return first,mixed,unknown

    def feed(self,pcm,*,context=None):
        owned=_pcm(pcm,MAX_FEED)
        with self._lock:
            self._require_owner()
            if self._active or self._closing:raise RawVadError("raw_vad_feed_fenced")
            self._active=True;session=self._session
        records=[]
        try:
            self._fragments.append((int(owned.size),context))
            data=np.concatenate((self._carry,owned));position=0
            while data.size-position>=WINDOW:
                block=np.array(data[position:position+WINDOW],dtype="float32",copy=True).reshape(1,WINDOW)
                result=session.run(["output","hn","cn"],{"input":block,
                    "sr":np.array([RATE],dtype="int64"),"h":self._h,"c":self._c})
                if type(result) not in (list,tuple) or len(result)!=3:raise RawVadError("raw_vad_output")
                for value,shape in zip(result,((1,1),(2,1,64),(2,1,64))):
                    if (type(value) is not np.ndarray or value.dtype!=np.dtype("float32")
                        or value.shape!=shape or not np.isfinite(value).all()):raise RawVadError("raw_vad_state")
                probability=float(result[0][0,0])
                if not 0<=probability<=1:raise RawVadError("raw_vad_probability")
                with self._lock:
                    if self._closing:raise RawVadError("raw_vad_revoked")
                self._h=np.array(result[1],dtype="float32",copy=True,order="C")
                self._c=np.array(result[2],dtype="float32",copy=True,order="C")
                first,mixed,unknown=self._window_context()
                records.append(WindowProbability(self._processed,self._processed+WINDOW,probability,first,mixed,unknown))
                self._processed+=WINDOW;position+=WINDOW
            self._carry=np.array(data[position:],dtype="float32",copy=True)
            return tuple(records)
        except BaseException as error:
            self.request_close()
            if isinstance(error,(KeyboardInterrupt,SystemExit)):raise
            raise RawVadError("raw_vad_run_failed") from None
        finally:
            with self._lock:self._active=False;closing=self._closing
            if closing:self.close()


def _probabilities(values):
    if type(values) not in (tuple,list) or len(values)>16:raise RawVadError("raw_vad_probability_batch")
    result=[]
    for value in values:
        if type(value) not in (int,float,np.float32,np.float64) or not math.isfinite(value) or not 0<=value<=1:
            raise RawVadError("raw_vad_probability")
        result.append(float(np.float32(value)))
    return result


class NativeAdmissionEmulator:
    """Pinned native decision/outer-buffer semantics, never authorization."""
    def __init__(self):self.reset()
    def reset(self):
        self.current=self.temp_start=self.temp_end=self.tail=self.head=0
        self.triggered=False;self.start=-1;self.queued=0

    def _speech(self,p,threshold,min_silence):
        self.current+=WINDOW
        if p>threshold and self.temp_end!=0:self.temp_end=0
        if p>threshold and self.temp_start==0:
            self.temp_start=self.current;return False
        if p>threshold and self.temp_start!=0 and not self.triggered:
            if self.current-self.temp_start<MIN_SPEECH:return False
            self.triggered=True;return True
        if p<threshold and not self.triggered:
            self.temp_start=self.temp_end=0;return False
        negative=float(np.float32(np.float32(threshold)-np.float32(.15)))
        negative=max(negative,float(np.float32(.01)))
        if p>negative and self.triggered:return True
        if p>threshold and not self.triggered:
            self.triggered=True;return True
        if p<threshold and self.triggered:
            if self.temp_end==0:self.temp_end=self.current
            if self.current-self.temp_end<min_silence:return True
            self.temp_start=self.temp_end=0;self.triggered=False;return False
        return False

    def accept_probabilities(self,values):
        probabilities=_probabilities(values)
        forced=self.tail-self.head>MAX_SPEECH
        threshold=FORCED_THRESHOLD if forced else THRESHOLD
        silence=FORCED_SILENCE if forced else MIN_SILENCE
        flags=[];new_queue=0
        for p in probabilities:
            self.tail+=WINDOW;flags.append(self._speech(p,threshold,silence))
        if probabilities:
            if any(flags):
                if self.start==-1:self.start=max(self.tail-2*WINDOW-MIN_SPEECH,self.head)
            else:
                if self.start!=-1 and self.tail-self.head:
                    end=self.tail-silence;self.queued+=1;new_queue=1
                    self.head=end
                if self.start==-1:self.head+=max(0,self.tail-2*WINDOW-MIN_SPEECH-self.head)
                self.start=-1
        return {"admitted":self.start!=-1,"window_speech":tuple(flags),"queue_count_delta":new_queue,
            "forced_mode":forced,"threshold":threshold,"negative_threshold":max(float(np.float32(np.float32(threshold)-np.float32(.15))),float(np.float32(.01))),
            "min_silence_samples":silence,"processed_samples":self.current,
            "buffer_samples":self.tail-self.head,"segment_start":None if self.start==-1 else self.start}


class RawPresenceTracker:
    """Early observation plus explicit low history; false never means quiet."""
    def __init__(self):self.reset()
    def reset(self):
        self.active=False;self.pending=0;self.low_samples=0;self.forced_invalid=False;self.last_end=0

    def observe(self,window,*,forced=False):
        if type(window) is not WindowProbability or window.end_sample-window.start_sample!=WINDOW or window.start_sample!=self.last_end:
            raise RawVadError("raw_vad_window_sequence")
        p=_probabilities([window.probability])[0];self.last_end=window.end_sample
        uncertain=window.context_mixed or window.context_unknown
        self.forced_invalid=self.forced_invalid or forced
        low=p<=NEGATIVE
        self.low_samples=self.low_samples+WINDOW if low and not uncertain else 0
        positive=p>THRESHOLD;release=False
        if positive:
            self.active=True;self.pending=0
        elif self.active and low:
            if self.pending==0:self.pending=window.end_sample
            if window.end_sample-self.pending>=MIN_SILENCE:
                self.active=False;self.pending=0;release=True
        # Midband keeps activity and an existing pending timestamp, exactly as
        # native hysteresis; it is NOT low probability or initial quiet.
        state="forced_invalid" if self.forced_invalid else "source_uncertain" if uncertain else "natural_release" if release else "pending_end" if self.active and self.pending else "active" if self.active else "inactive"
        return {"state":state,"raw_positive":positive,"low_probability":low,
            "midband":NEGATIVE<p<=THRESHOLD,"pending_end_sample":self.pending or None,
            "natural_release_observed":release,"initial_low_samples":self.low_samples,
            "initial_quiet_history_ready":self.low_samples>=MIN_SILENCE and not self.active and not uncertain and not self.forced_invalid,
            "forced_invalid":self.forced_invalid,"source_uncertain":uncertain,
            "end_sample":window.end_sample,"authorization":False}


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
