"""Observational STOP-source traces and a declared generated continuous fixture.

No producer policy changes. Generated pauses are owned scripted test stimulus,
never physical quiet or additions to original recordings. References/labels are
not accepted by this API. Model construction remains explicit and lazy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import time
from types import SimpleNamespace

import numpy as np

from always_on_agent.stop_admission import canonical_stop
from core.engines._sherpa_verified_stop import _vad_for_engine
from tools.verified_stop_source_diagnostic import DiagnosticError, DiagnosticSession

SAMPLE_RATE = 16000
BLOCK_SAMPLES = 1600
QUIET_SAMPLES = 24000
PUBLIC_COMPONENTS = 32
MAX_FIXTURE_SAMPLES = 180*SAMPLE_RATE
MAX_ORIGINAL_SAMPLES = 30*SAMPLE_RATE
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


class ProbeSource(str, Enum):
    ORIGINAL = "original_recording"
    GENERATED_CONTINUOUS = "generated_continuous"


class ProbeError(DiagnosticError):
    """Fixed private-detail-free protocol failure."""


def _canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def _sha(pcm):return hashlib.sha256(memoryview(pcm).cast("B")).hexdigest()


def _owned(pcm,maximum):
    if (type(pcm) is not np.ndarray or pcm.dtype != np.dtype("float32")
        or pcm.ndim != 1 or not 0 < pcm.size <= maximum or not np.isfinite(pcm).all()):
        raise ProbeError("probe_invalid_PCM")
    value=np.array(pcm,dtype="float32",order="C",copy=True)
    value.setflags(write=False)
    return value


def _file_sha(value):
    if type(value) is not str or not _DIGEST.fullmatch(value):
        raise ProbeError("probe_invalid_source_digest")
    return value


@dataclass(frozen=True, slots=True)
class _FixtureReceipt:
    source: ProbeSource
    pcm_identity: int
    dtype: str
    shape: tuple
    strides: tuple
    manifest_bytes: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class ProbeFixture:
    source: ProbeSource
    pcm: np.ndarray = field(repr=False)
    _manifest_bytes: bytes = field(repr=False)
    _receipt: _FixtureReceipt = field(repr=False)

    def __post_init__(self):
        if (type(self.source) is not ProbeSource or type(self._manifest_bytes) is not bytes
            or type(self._receipt) is not _FixtureReceipt or type(self.pcm) is not np.ndarray
            or self._receipt != _FixtureReceipt(self.source,id(self.pcm),self.pcm.dtype.str,
                self.pcm.shape,self.pcm.strides,self._manifest_bytes)):
            raise ProbeError("probe_fixture_binding_changed")

    @property
    def manifest(self):return json.loads(self._manifest_bytes)
    @property
    def manifest_sha256(self):return hashlib.sha256(self._manifest_bytes).hexdigest()
    @property
    def component_spans(self):return self.manifest["components"]

    def validate(self):
        self.__post_init__()
        manifest=self.manifest
        if (type(self.source) is not ProbeSource or self.source.value!=manifest.get("source")
            or type(self.pcm) is not np.ndarray or self.pcm.dtype!=np.dtype("float32")
            or self.pcm.ndim!=1 or not self.pcm.flags.c_contiguous or self.pcm.flags.writeable
            or not 0<self.pcm.size<=MAX_FIXTURE_SAMPLES
            or self.pcm.size!=manifest.get("source_samples") or _sha(self.pcm)!=manifest.get("source_pcm_sha256")):
            raise ProbeError("probe_fixture_binding_changed")
        return manifest


def build_original_fixture(pcm,source_sha256):
    pcm=_owned(pcm,MAX_ORIGINAL_SAMPLES)
    manifest={"schema_version":1,"source":ProbeSource.ORIGINAL.value,"sample_rate":SAMPLE_RATE,
        "block_samples":BLOCK_SAMPLES,"source_samples":int(pcm.size),"source_pcm_sha256":_sha(pcm),
        "generated_quiet_samples":0,"original_component_samples":int(pcm.size),
        "components":[{"ordinal":0,"wav_sha256":_file_sha(source_sha256),"pcm_sha256":_sha(pcm),
            "start_sample":0,"end_sample":int(pcm.size)}],
        "resets_between_components":False,"EOF_completion":False,"padding":False}
    raw=_canonical(manifest)
    return ProbeFixture(ProbeSource.ORIGINAL,pcm,raw,_FixtureReceipt(ProbeSource.ORIGINAL,
        id(pcm),pcm.dtype.str,pcm.shape,pcm.strides,raw))


def build_continuous_fixture(components):
    if type(components) not in (list,tuple) or len(components)!=PUBLIC_COMPONENTS:
        raise ProbeError("probe_exact32_components_required")
    owned=[];rows=[];total=QUIET_SAMPLES;original=0
    for ordinal,item in enumerate(components):
        if type(item) not in (tuple,list) or len(item)!=2:
            raise ProbeError("probe_invalid_component")
        digest,pcm=item
        digest=_file_sha(digest);pcm=_owned(pcm,MAX_ORIGINAL_SAMPLES)
        start=total;total+=int(pcm.size)
        rows.append({"ordinal":ordinal,"wav_sha256":digest,"pcm_sha256":_sha(pcm),
            "start_sample":start,"end_sample":total})
        owned.append(pcm);original+=int(pcm.size);total+=QUIET_SAMPLES
        if total>MAX_FIXTURE_SAMPLES:raise ProbeError("probe_fixture_duration_bound")
    pcm=np.zeros(total,dtype="float32")
    for row,value in zip(rows,owned):pcm[row["start_sample"]:row["end_sample"]]=value
    pcm.setflags(write=False)
    manifest={"schema_version":1,"source":ProbeSource.GENERATED_CONTINUOUS.value,
        "sample_rate":SAMPLE_RATE,"block_samples":BLOCK_SAMPLES,"source_samples":total,
        "source_pcm_sha256":_sha(pcm),"generated_quiet_samples":(PUBLIC_COMPONENTS+1)*QUIET_SAMPLES,
        "original_component_samples":original,"components":rows,
        "recipe":{"component_count":PUBLIC_COMPONENTS,"startup_quiet_samples":QUIET_SAMPLES,
            "between_quiet_samples":QUIET_SAMPLES,"after_last_quiet_samples":QUIET_SAMPLES,
            "generated_quiet_value":0,"component_PCM_unmodified":True,"reblock_across_joins":True,
            "source_paced":True,"max_fixture_samples":MAX_FIXTURE_SAMPLES},
        "resets_between_components":False,"EOF_completion":False,"padding":False,
        "physical_or_original_recording_evidence":False}
    raw=_canonical(manifest)
    return ProbeFixture(ProbeSource.GENERATED_CONTINUOUS,pcm,raw,_FixtureReceipt(ProbeSource.GENERATED_CONTINUOUS,
        id(pcm),pcm.dtype.str,pcm.shape,pcm.strides,raw))


def probe_source_binding(root):
    root=Path(root).resolve(strict=True)
    names=("tools/verified_stop_continuous_probe.py","tests/test_verified_stop_continuous_probe.py")
    rows={}
    for name in names:
        path=root/name
        if path.resolve(strict=True)!=path or not path.is_file() or path.stat().st_size>1024**2:
            raise ProbeError("probe_source_binding_invalid")
        rows[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    return {"files":rows,"sha256":hashlib.sha256(_canonical(rows)).hexdigest()}


class _TraceVad:
    def __init__(self,native,state):self.native,self.state=native,state
    def accept_waveform(self,pcm):return self.native.accept_waveform(pcm)
    def is_speech_detected(self):return self.native.is_speech_detected()
    def empty(self):return self.native.empty()
    def pop(self):
        self.state["queue_pops"]+=1
        return self.native.pop()  # never inspect/copy cropped front.samples
    def reset(self):return self.native.reset()


@dataclass
class _ProbeRequest:
    pcm: object = field(repr=False)
    done: threading.Event = field(default_factory=threading.Event,repr=False)
    result: dict | None = None
    failed: bool = False


class ProbeSession(DiagnosticSession):
    def __init__(self,cfg,*,recognizer_factory=None,verifier_factory=None,vad_factory=None,
                 clock=None,pace_wait=None):
        self._clock=time.perf_counter if clock is None else clock
        self._pace_wait=(lambda duration:self._quit.wait(duration)) if pace_wait is None else pace_wait
        if not callable(self._clock) or not callable(self._pace_wait):raise ProbeError("probe_invalid_clock")
        if int(round(cfg.block_sec*SAMPLE_RATE))!=BLOCK_SAMPLES:
            raise ProbeError("probe_100ms_profile_required")
        self._probe_lock=threading.Lock()
        self._trace_state={"queue_pops":0}
        self._trace_votes=[]
        self._case_clock=0.0;self._case_start=0;self._delivered=0
        self._vad_recipe=None
        def traced_vad(engine):
            native=(vad_factory or _vad_for_engine)(engine)
            config=native.config.silero_vad
            self._vad_recipe={key:getattr(config,key) for key in (
                "threshold","min_silence_duration","min_speech_duration","window_size",
                "max_speech_duration")}
            self._vad_recipe["neg_threshold_available"]=hasattr(config,"neg_threshold")
            if self._vad_recipe["neg_threshold_available"]:
                self._vad_recipe["neg_threshold"]=config.neg_threshold
            return _TraceVad(native,self._trace_state)
        super().__init__(cfg,recognizer_factory=recognizer_factory,
            verifier_factory=verifier_factory,vad_factory=traced_vad)

    def _record_proposal(self,vote):
        candidate=vote.candidate
        with self._probe_lock:
            self._trace_votes.append({"candidate_start_sample":candidate.source_start-self._case_start,
                "candidate_end_sample":candidate.source_end-self._case_start,
                "owned_samples":int(candidate.asr_pcm.size),
                "delivered_source_prefix_samples":self._delivered,
                "vote_wall_seconds":self._clock()-self._case_clock})
        return True  # observational proposal agreement, no Runtime/cause claim

    def _bind_trace_decoder(self):
        decoder=self._helper._decoder;state=self._trace_state
        new_stream,feed,retire=decoder.new_stream,decoder.feed,decoder.retire_stream
        def traced_new():
            stream=new_stream();state["streams"]+=1;state["canonical"]=None
            return stream
        def traced_feed(stream,pcm,rate):
            result=feed(stream,pcm,rate)
            before=state["canonical"]
            state["budget_complete"]=result.budget_complete
            state["canonical"]=canonical_stop(result.full_text) if result.budget_complete else None
            state["raw_nonempty"]=bool(result.full_text) if result.budget_complete else None
            if state["canonical"]:
                state["canonical_observations"]+=1
                if state["first_canonical_sample"] is None:state["first_canonical_sample"]=self._delivered
            if before is True and state["canonical"] is False:state["retractions"]+=1
            return result
        def traced_retire(stream):
            result=retire(stream);state["retirements"]+=1
            return result
        decoder.new_stream,decoder.feed,decoder.retire_stream=traced_new,traced_feed,traced_retire

    def _diagnose_on_owner(self,fixture):
        manifest=fixture.validate();helper=self._helper
        if not helper.wait_idle(5):raise ProbeError("probe_previous_worker_busy")
        helper.reset_on_owner();helper.bind_decoder(self._owner)
        self._vad_wrapper.clear_observations()
        state=self._trace_state
        state.clear();state.update(queue_pops=0,streams=0,retirements=0,canonical=None,
            raw_nonempty=None,budget_complete=None,canonical_observations=0,
            first_canonical_sample=None,retractions=0)
        self._bind_trace_decoder()
        self._metrics.clear();self._trace_votes.clear()
        before=helper.snapshot();self._case_start=self._sample_offset
        self._case_clock=self._clock();self._delivered=0
        trace=[];processing=pacing=0.0;previous_vad=False;previous_context=None
        paced=fixture.source is ProbeSource.GENERATED_CONTINUOUS
        for start in range(0,fixture.pcm.size,BLOCK_SAMPLES):
            reader=self._registry.context_cell.value  # before simulated blocking read
            real=fixture.pcm[start:start+BLOCK_SAMPLES]
            if paced:
                target=self._case_clock+(start+real.size)/SAMPLE_RATE
                wait_at=self._clock()
                while True:
                    remaining=target-self._clock()
                    if remaining<=0:break
                    if self._pace_wait(min(.1,remaining)):raise ProbeError("probe_closed")
                pacing+=self._clock()-wait_at
            at=self._clock();source_start=self._sample_offset
            source_end=source_start+real.size;self._delivered=start+real.size
            captured=SimpleNamespace(pcm=real,sample_rate_hz=SAMPLE_RATE,sequence=self._sequence,
                captured_at=1+source_end/SAMPLE_RATE,capture_epoch=0,source_generation=1,
                capture_generation=0,captured_started_at=1+source_start/SAMPLE_RATE,
                source_device="headless",source_sample_start=source_start,source_sample_end=source_end,gap_before=None)
            context=SimpleNamespace(source_domain=self._shell._capture_resolution,
                authority_source_generation=1,authority_source_device="headless",
                os_echo_route_verified=False,word_cut_route_verified=False,
                speaker_authority_available=False,speaker_authority=None,speaking=False,
                barge_watch_active=False,speak_generation=0,playback_generation=0,
                input_observation=reader,played_texts=())
            pops=state["queue_pops"]
            helper.observe(captured,context,real,real)
            self._sequence+=1;self._sample_offset=source_end
            snap=helper.snapshot();collector=snap["collector"] or {}
            vad=bool(self._vad_wrapper._previous)
            cause=helper.current_cause
            trace.append({"source_prefix_samples":self._delivered,"vad_active":vad,
                "vad_onset":vad and not previous_vad,"vad_release":previous_vad and not vad,
                "queued_completions":state["queue_pops"]-pops,
                "collector_ready":bool(collector.get("ready")),"collector_active":bool(collector.get("active")),
                "canonical_STOP":state["canonical"] if collector.get("active") else None,
                "raw_nonempty":state["raw_nonempty"] if collector.get("active") else None,
                "decoder_budget_complete":state["budget_complete"],
                "context_changed":previous_context is not None and reader is not previous_context,
                "ordinary_cause_present":cause is not None,
                "ordinary_cause_live":cause is not None and self._registry.observer.is_live(cause),
                "source_schedule_lag_seconds":max(0,self._clock()-self._case_clock-self._delivered/SAMPLE_RATE) if paced else None})
            previous_vad,previous_context=vad,reader
            processing+=self._clock()-at
        # Snapshot exact real EOF BEFORE waiting for already-entered votes or cleanup.
        eof=dict(trace[-1]);eof["streams_started"]=state["streams"]
        if not helper.wait_idle(5):raise ProbeError("probe_worker_timeout")
        after=helper.snapshot()
        if any(m in {"verified_stop_source_unavailable","verified_stop_verifier_unavailable"} for m in self._metrics):
            raise ProbeError("probe_native_health_failed")
        def delta(which):
            old=(before.get(which) or {}).get("counts",{});new=(after.get(which) or {}).get("counts",{})
            return {k:v-old.get(k,0) for k,v in new.items() if v-old.get(k,0)}
        if delta("worker").get("error",0):raise ProbeError("probe_verifier_failed")
        fixture.validate()
        with self._probe_lock:votes=[dict(row) for row in self._trace_votes]
        return {"source":fixture.source.value,"fixture_manifest_sha256":fixture.manifest_sha256,
            "source_pcm_sha256":manifest["source_pcm_sha256"],"source_samples":int(fixture.pcm.size),
            "source_seconds":fixture.pcm.size/SAMPLE_RATE,"generated_quiet_samples":manifest["generated_quiet_samples"],
            "paced_to_source":paced,"capture_processing_seconds":processing,"pacing_wait_seconds":pacing,
            "elapsed_wall_seconds":self._clock()-self._case_clock,
            "native_recipe":dict(self._native_receipt),"VAD_recipe":dict(self._vad_recipe),
            "trace":trace,"EOF":eof,"queued_VAD_segments":state["queue_pops"],
            "queued_VAD_segment_is_authority":False,"native_EOU_authority":False,
            "canonical_STOP_observations":state["canonical_observations"],
            "first_canonical_STOP_sample":state["first_canonical_sample"],
            "canonical_STOP_retractions":state["retractions"],"collector_counts":delta("collector"),
            "worker_counts":delta("worker"),"proposal_agreements":votes,
            "physical_or_live_evidence":False,"original_recording_evidence":fixture.source is ProbeSource.ORIGINAL,
            "original_frames_unmodified":True,"EOF_completion_called":False,"resets_between_components":False}

    def _probe(self,fixture):
        fixture.validate()
        with self._call_lock:
            if self._closed or self._quit.is_set():raise ProbeError("probe_closed")
            request=_ProbeRequest(fixture)
            self._queue.put_nowait(request)
            timeout=fixture.pcm.size/SAMPLE_RATE+60
            deadline=time.monotonic()+timeout
            while not request.done.wait(min(1,max(0,deadline-time.monotonic()))):
                if time.monotonic()>=deadline:
                    self._quit.set();self._helper.request_close()
                    raise ProbeError("probe_timeout")
            if request.failed or request.result is None:raise ProbeError("probe_failed")
            return request.result

    def trace_original(self,pcm,source_sha256):
        return self._probe(build_original_fixture(pcm,source_sha256))

    def probe_continuous(self,fixture):
        if type(fixture) is not ProbeFixture or fixture.source is not ProbeSource.GENERATED_CONTINUOUS:
            raise ProbeError("probe_generated_fixture_required")
        return self._probe(fixture)

    def diagnose_clip(self,*args,**kwargs):
        raise ProbeError("probe_bound_fixture_required")
