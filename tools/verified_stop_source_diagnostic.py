"""Real-frame-only complete-source diagnostic; explicit simulated capture.

No Runtime, audio device, playback sink, Qwen, caller EOF completion, synthetic
quiet or transport tail. Real model factories are lazy and used only when the
caller explicitly constructs DiagnosticSession inside its isolated CPU worker.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from queue import Empty, Queue
import threading
import time
from types import SimpleNamespace

import numpy as np

from always_on_agent.input_causes import InputCauseRegistry
from core.engines._sherpa_verified_stop import SherpaVerifiedStopSource, _vad_for_engine
from core.engines._sherpa_streaming_decode import SherpaStreamingDecodeSession
from core.engines._sherpa_streaming_decode_owner import SherpaStreamingDecodeOwner
from core.realtime_media_stage import CaptureScope

MAX_SAMPLES = 30*16000


class DiagnosticError(RuntimeError):
    """Fixed detail-free failure; never include model hypotheses or paths."""


class _VadObservations:
    def __init__(self, vad):
        self._vad = vad
        self.clear_observations()

    def clear_observations(self):
        self.voiced_blocks = self.quiet_blocks = self.onsets = 0
        self.trailing_quiet_blocks = 0
        self.initial_quiet_blocks = 0
        self._seen_voice = False
        self._previous = False
        self._observed = False

    def accept_waveform(self, pcm):
        self._observed = False
        return self._vad.accept_waveform(pcm)

    def is_speech_detected(self):
        value = bool(self._vad.is_speech_detected())
        if not self._observed:
            self._observed = True
            self.voiced_blocks += int(value)
            if not value and not self._seen_voice:self.initial_quiet_blocks += 1
            if value:self._seen_voice = True
            self.quiet_blocks += int(not value)
            self.onsets += int(value and not self._previous)
            self.trailing_quiet_blocks = 0 if value else self.trailing_quiet_blocks+1
            self._previous = value
        return value

    def empty(self): return self._vad.empty()
    def pop(self): return self._vad.pop()
    def reset(self): return self._vad.reset()


def native_recipe(native, cfg):
    config = native.config
    actual = {"provider":config.model_config.provider_config.provider,
        "threads":config.model_config.num_threads,
        "decoding_method":config.decoding_method,"max_active_paths":config.max_active_paths}
    if actual != {"provider":"cpu","threads":2,"decoding_method":cfg.asr_decoding_method,
                   "max_active_paths":cfg.asr_max_active_paths}:
        raise DiagnosticError("source_diagnostic_native_recipe_mismatch")
    return actual


def _owned_pcm(pcm):
    if (type(pcm) is not np.ndarray or pcm.dtype != np.dtype("float32")
        or pcm.ndim != 1 or not 0 < pcm.size <= MAX_SAMPLES or not np.isfinite(pcm).all()):
        raise DiagnosticError("source_diagnostic_invalid_PCM")
    owned = np.array(pcm,dtype="float32",copy=True,order="C")
    owned.setflags(write=False)
    return owned


def _retire_verifier(verifier):
    if verifier is None:return True
    immediate=verifier.close()
    lease=getattr(verifier,"_endpoint_lease",None)
    wait=getattr(lease,"wait_closed",None)
    return bool(wait(5) if callable(wait) else immediate)


@dataclass
class _Request:
    pcm: np.ndarray = field(repr=False)
    done: threading.Event = field(default_factory=threading.Event,repr=False)
    result: dict | None = None
    failed: bool = False


class DiagnosticSession:
    """One actual managed decoder owner, VAD and shared warm voter per corpus.

    The shell supplies only explicit headless hardware/current metadata. All
    burst logic, VAD, CONTROL stream ownership and warm-only verification are
    the actual product implementations. A successful publisher here records a
    complete-source proposal agreement; it never claims a Runtime STOP effect.
    """
    def __init__(self,cfg,*,recognizer_factory=None,verifier_factory=None,vad_factory=None):
        if (cfg.provider!="cpu" or cfg.resolved_asr_threads!=2 or cfg.sample_rate!=16000
            or cfg.asr_stop_confirmation!="complete_source_v1"
            or cfg.asr_final_verifier_backend!="sense_voice"
            or cfg.asr_final_verifier_cpu_threads!=2
            or type(cfg.block_sec) not in (int,float) or not math.isfinite(cfg.block_sec)
            or not .005 <= cfg.block_sec <= .2):
            raise DiagnosticError("source_diagnostic_CPU_profile_required")
        from core.engines._sherpa_models import build_recognizer, build_final_verifier
        from core.engines.sherpa import SherpaOnnxEngine
        recognizer_factory = recognizer_factory or build_recognizer
        verifier_factory = verifier_factory or build_final_verifier
        self._queue = Queue(maxsize=1)
        self._quit = threading.Event()
        self._call_lock = threading.Lock()
        self._helper = self._owner = self._verifier = None
        self._native_receipt = None
        self._closed = False
        self._lifecycle = {"owner_closed":False,"worker_closed":False,"verifier_closed":False}
        self._votes = []
        self._metrics = []
        self._sample_offset = self._sequence = 0
        self._block_samples = int(round(cfg.block_sec*16000))
        self._registry = InputCauseRegistry()
        shell = SimpleNamespace(config=cfg,_cb=SimpleNamespace(input_observer=self._registry.observer,
            on_metric=self._metrics.append),_capture_resolution=object(),_gen_lock=threading.Lock(),
            _speak_gen=0,_playback_generation=0,_speaking=threading.Event())
        shell._asr_utterance_limit_samples=lambda:SherpaOnnxEngine._asr_utterance_limit_samples(shell)
        shell._capture_callback_is_current=lambda epoch:epoch==0 and not self._quit.is_set()
        shell._captured_source_is_current=lambda captured:captured.source_generation==1 and captured.source_device=="headless"
        shell._publish_verified_stop=self._record_proposal
        self._shell = shell
        self._vad_wrapper = None
        def observed_vad(engine):
            self._vad_wrapper = _VadObservations((vad_factory or _vad_for_engine)(engine))
            return self._vad_wrapper
        native = None
        try:
            self._verifier = verifier_factory(cfg)
            if self._verifier is None:
                raise DiagnosticError("source_diagnostic_verifier_unavailable")
            self._verifier.warm()
            shell._final_verifier = self._verifier
            native = recognizer_factory(cfg)
            if native is None:
                raise DiagnosticError("source_diagnostic_decoder_unavailable")
            self._native_receipt = native_recipe(native,cfg)
            session = SherpaStreamingDecodeSession(native)
            native = None
            self._helper = SherpaVerifiedStopSource(shell,vad_factory=observed_vad)
            shell._verified_stop_source = self._helper
            self._owner = SherpaStreamingDecodeOwner(session,run_id=1,
                capture_scope=CaptureScope(0,0),processor=self._process,
                thread_name="speaker-headless-source-diagnostic")
            self._owner.start(30)
        except BaseException:
            self._quit.set()
            try:self._queue.put_nowait(None)
            except Exception:pass
            if self._helper is not None:self._helper.request_close()
            if self._owner is not None:self._owner.close(1)
            elif 'session' in locals():session.close()
            _retire_verifier(self._verifier)
            raise DiagnosticError("source_diagnostic_start_failed") from None

    def __repr__(self):return "DiagnosticSession(<headless original PCM>)"

    def _record_proposal(self,vote):
        self._votes.append({"source_end_sample":vote.candidate.source_end,
            "owned_samples":int(vote.candidate.asr_pcm.size)})
        return True

    def _process(self,owner):
        self._helper.bind_decoder(owner)
        owner.publish_processor_ready()
        try:
            while not self._quit.is_set():
                try:request=self._queue.get(timeout=.1)
                except Empty:continue
                if request is None:break
                try:request.result=self._diagnose_on_owner(request.pcm)
                except BaseException:request.failed=True
                finally:request.done.set()
        finally:
            self._helper.close_on_owner()

    def _diagnose_on_owner(self,pcm):
        helper=self._helper
        if not helper.wait_idle(5):raise DiagnosticError("source_diagnostic_prior_worker_busy")
        helper.reset_on_owner();helper.bind_decoder(self._owner)
        self._vad_wrapper.clear_observations()
        self._votes.clear();self._metrics.clear()
        before=helper.snapshot();at=time.perf_counter()
        case_start=self._sample_offset
        blocks=0
        for start in range(0,pcm.size,self._block_samples):
            reader=self._registry.context_cell.value  # reader-time: before simulated read
            real=pcm[start:start+self._block_samples]
            source_start=self._sample_offset;source_end=source_start+real.size
            clock=1+source_start/16000
            captured=SimpleNamespace(pcm=real,sample_rate_hz=16000,sequence=self._sequence,
                captured_at=1+source_end/16000,capture_epoch=0,source_generation=1,capture_generation=0,
                captured_started_at=clock,source_device="headless",source_sample_start=source_start,
                source_sample_end=source_end,gap_before=None)
            context=SimpleNamespace(source_domain=self._shell._capture_resolution,
                authority_source_generation=1,authority_source_device="headless",
                os_echo_route_verified=False,word_cut_route_verified=False,
                speaker_authority_available=False,speaker_authority=None,speaking=False,
                barge_watch_active=False,speak_generation=0,playback_generation=0,
                input_observation=reader,played_texts=())
            helper.observe(captured,context,real,real)
            self._sequence+=1;self._sample_offset=source_end;blocks+=1
        # The clip ending is NOT a boundary. No flush/last/input_finished call,
        # invented quiet, EOF commitment or padding is offered to the helper.
        if not helper.wait_idle(5):raise DiagnosticError("source_diagnostic_worker_timeout")
        after=helper.snapshot();vad=self._vad_wrapper
        if any(metric in {"verified_stop_source_unavailable", "verified_stop_verifier_unavailable"}
               for metric in self._metrics):
            raise DiagnosticError("source_diagnostic_health_failed")
        def delta(which):
            old=(before.get(which) or {}).get("counts",{})
            new=(after.get(which) or {}).get("counts",{})
            return {key:value-old.get(key,0) for key,value in new.items() if value-old.get(key,0)}
        if delta("worker").get("error",0):
            raise DiagnosticError("source_diagnostic_verifier_failed")
        result={"source_samples":int(pcm.size),"source_blocks":blocks,"block_samples":self._block_samples,
            "source_seconds":pcm.size/16000,"elapsed_compute_seconds":time.perf_counter()-at,
            "vad_voiced_blocks":vad.voiced_blocks,"vad_quiet_blocks":vad.quiet_blocks,
            "vad_onsets":vad.onsets,"trailing_real_quiet_blocks":vad.trailing_quiet_blocks,
            "initial_real_quiet_blocks":vad.initial_quiet_blocks,
            "initial_quiet_boundary_observed":vad.initial_quiet_blocks>=3,
            "collector_counts":delta("collector"),"worker_counts":delta("worker"),
            "open_burst_at_source_end":bool((after.get("collector") or {}).get("active")),
            "initial_boundary_invented":False,"synthetic_samples":0,"source_complete_called":False,
            "native_eou_authority":False,"simulated_capture_metadata_only":True,
            "proposal_agreements":[{"source_prefix_samples":row["source_end_sample"]-case_start,
                "owned_samples":row["owned_samples"]} for row in self._votes],
            "health_metrics":sorted(set(self._metrics)),"native_recipe":dict(self._native_receipt)}
        return result

    def diagnose_clip(self,pcm,*,timeout=60):
        if (type(timeout) not in (int,float) or not math.isfinite(timeout) or not 0<timeout<=60):
            raise DiagnosticError("source_diagnostic_invalid_timeout")
        with self._call_lock:
            if self._closed or self._quit.is_set():raise DiagnosticError("source_diagnostic_closed")
            request=_Request(_owned_pcm(pcm))
            try:self._queue.put_nowait(request)
            except Exception:raise DiagnosticError("source_diagnostic_queue_busy") from None
            if not request.done.wait(timeout):
                self._quit.set();self._helper.request_close()
                raise DiagnosticError("source_diagnostic_timeout")
            if request.failed or request.result is None:raise DiagnosticError("source_diagnostic_failed")
            return request.result

    def lifecycle_receipt(self):
        return dict(self._lifecycle)

    def close(self):
        if self._closed:return all(self._lifecycle.values())
        self._closed=True;self._quit.set()
        if self._helper is not None:self._helper.request_close()
        try:self._queue.put_nowait(None)
        except Exception:pass
        owner_clean=self._owner is None or self._owner.close(5)
        worker_clean=self._helper is None or self._helper._worker.wait_closed(5)
        verifier_clean=_retire_verifier(self._verifier)
        self._lifecycle = {"owner_closed":bool(owner_clean),"worker_closed":bool(worker_clean),
                           "verifier_closed":bool(verifier_clean)}
        return all(self._lifecycle.values())
