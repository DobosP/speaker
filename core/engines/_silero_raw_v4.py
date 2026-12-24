"""Pinned CPU Silero v4 inference and pure observation/admission states.

No transcript, Runtime event or STOP authority lives here. Model windows retain
real source context; incomplete tails are never padded or treated as quiet.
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


def _pcm(value,maximum,*,unit_range=False):
    if (type(value) is not np.ndarray or value.dtype!=np.dtype("float32") or value.ndim!=1
        or not 0<value.size<=maximum or not np.isfinite(value).all()
        or (unit_range and np.max(np.abs(value))>1)):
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
    contexts: tuple[object, ...] = field(default=(), repr=False)


class RawV4Observer:
    """One exact owner and one CPU1 session; pending source metadata is retained."""
    def __init__(self,model_path,*,session_factory=None,_model_reader=None,_require_unit_range=False):
        raw=(_model_reader or _read_pinned_model)(model_path)
        self._require_unit_range=_require_unit_range
        self._construction=threading.current_thread();self._owner=None
        self._lock=threading.Lock();self._active=False;self._closing=False;self._closed=False
        self._failure_callback=None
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

    def bind_current_thread(self):
        with self._lock:
            self._require_owner()
            if self._closing: raise RawVadError("raw_vad_bind_fenced")

    def set_failure_callback(self,callback):
        if callback is not None and not callable(callback): raise ValueError("raw failure callback invalid")
        with self._lock:
            if self._active or self._closing: raise RawVadError("raw_vad_callback_fenced")
            self._failure_callback=callback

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
        remaining=WINDOW;first=self._fragments[0][1];mixed=False;unknown=first is None;contexts=[]
        while remaining:
            count,context=self._fragments[0]
            mixed=mixed or context is not first;unknown=unknown or context is None
            if not any(c is context for c in contexts):contexts.append(context)
            take=min(count,remaining);remaining-=take
            if take==count:self._fragments.pop(0)
            else:self._fragments[0]=(count-take,context)
        return first,mixed,unknown,tuple(contexts)

    def feed(self,pcm,*,context=None):
        owned=_pcm(pcm,MAX_FEED,unit_range=self._require_unit_range)
        with self._lock:
            self._require_owner()
            if self._active or self._closing:raise RawVadError("raw_vad_feed_fenced")
            self._active=True;session=self._session
        records=[]; fence_failed=False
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
                first,mixed,unknown,contexts=self._window_context()
                records.append(WindowProbability(self._processed,self._processed+WINDOW,probability,first,mixed,unknown,contexts))
                self._processed+=WINDOW;position+=WINDOW
            self._carry=np.array(data[position:],dtype="float32",copy=True)
            return tuple(records)
        except BaseException as error:
            # Native run has returned; no state/model lock is held. The trusted
            # source owner revokes queued effects before model cleanup begins.
            if self._failure_callback is not None:
                try: self._failure_callback()
                except BaseException as fence_error:
                    fence_failed=True; self.request_close()
                    if isinstance(fence_error,(KeyboardInterrupt,SystemExit)): raise
                    raise RawVadError("raw_vad_source_fence_failed") from None
            self.request_close()
            if isinstance(error,(KeyboardInterrupt,SystemExit)):raise
            raise RawVadError("raw_vad_run_failed") from None
        finally:
            with self._lock:self._active=False;closing=self._closing
            if closing and not fence_failed:self.close()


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



def validate_raw_v4_model(path) -> None:
    """Validate stable exact pinned bytes without creating any native model."""
    _read_pinned_model(path)


def validate_raw_v4_runtime() -> None:
    """Check CPU runtime/options only; never construct an InferenceSession."""
    try:
        import onnxruntime as ort
        if "CPUExecutionProvider" not in ort.get_available_providers():
            raise RawVadError("raw_vad_CPU_unavailable")
        options=ort.SessionOptions()
        options.intra_op_num_threads=options.inter_op_num_threads=1
        options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if int(options.execution_mode)!=0:raise RawVadError("raw_vad_runtime_ABI")
    except Exception:
        raise RawVadError("raw_vad_runtime_unavailable") from None
