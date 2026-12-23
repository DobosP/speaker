"""Actual controller STOP effects over recorded PCM; no audio device/DAC/real LLM.

Uses main-deliverable corpus/scorer modules and actual core app/profile/model
factories. Only the explicit output sink and capability backends are simulated.
"""

from __future__ import annotations
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path

PROFILES = ("qwen-sensevoice-cpu", "qwen-sensevoice-cpu-v2")
OPTIONAL_PROFILES = ("qwen-sensevoice-cpu-v3",)
SUPPORTED_PROFILES = PROFILES + OPTIONAL_PROFILES
PUBLIC_SEED_QUERY = "Tell me a public story."
PUBLIC_HELD_OUTPUT = "A public answer is in progress."


class ForbiddenLLM:
    def generate(self, *args, **kwargs):
        raise RuntimeError("headless_real_LLM_forbidden")


def source_identity(root):
    root = Path(root).resolve(strict=True)
    if subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain"],
        check=True,
        capture_output=True,
    ).stdout:
        raise ValueError("effect_source_dirty")
    head = (
        subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
        )
        .stdout.decode()
        .strip()
    )
    names = (
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "ls-files",
                "-z",
                "--",
                "core",
                "always_on_agent",
                "tools/verified_stop_effect_eval.py",
                "tools/verified_stop_effects.py",
                "tools/verified_stop_resource.py",
                "tools/run_verified_stop_benchmark.py",
                "tools/verified_stop_source_diagnostic.py",
                "tools/english_asr_benchmark.py",
                "tools/english_asr_scoring.py",
                "tools/_vendor",
            ],
            check=True,
            capture_output=True,
        )
        .stdout.decode()
        .split("\0")
    )
    rows = {}
    for name in sorted(n for n in names if n):
        p = root / name
        if p.is_symlink() or p.stat().st_size > 8 * 1024**2:
            raise ValueError("effect_source_invalid")
        rows[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return {
        "head": head,
        "sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def resolve_profile(config_root, asset_root, profile):
    from core.config import load_config, apply_device_profile, apply_final_stt_profile
    from core.performance import apply_performance_mode
    from core.engines.sherpa import SherpaConfig

    if profile not in SUPPORTED_PROFILES:
        raise ValueError("effect_profile_invalid")
    config_root = Path(config_root)
    asset_root = Path(asset_root)
    old = os.environ.get("SPEAKER_NO_LOCAL_CONFIG")
    os.environ["SPEAKER_NO_LOCAL_CONFIG"] = "0"
    try:
        config = load_config(
            str(config_root / "config.json"),
            local=str(config_root / "config.local.json"),
        )
    finally:
        if old is None:
            os.environ.pop("SPEAKER_NO_LOCAL_CONFIG", None)
        else:
            os.environ["SPEAKER_NO_LOCAL_CONFIG"] = old
    config = apply_device_profile(config, "cpu_laptop", strict=True)
    config, _ = apply_performance_mode(config, "current", root=config_root)
    config, metadata = apply_final_stt_profile(config, profile)
    cfg = SherpaConfig.from_dict(config["sherpa"])
    overlay = {}
    for key in (
        "asr_encoder",
        "asr_decoder",
        "asr_joiner",
        "asr_tokens",
        "asr_final_model",
        "asr_final_tokens",
        "asr_final_decoder",
        "asr_final_joiner",
        "asr_final_verifier_model",
        "punct_model",
        "vad_model",
    ):
        value = str(getattr(cfg, key, "") or "")
        if value and not Path(value).is_absolute():
            overlay[key] = str((asset_root / value).resolve(strict=True))
    if overlay:
        cfg = replace(cfg, **overlay)
    if (
        cfg.provider != "cpu"
        or cfg.resolved_asr_threads != 2
        or cfg.asr_final_backend != "qwen_cpu"
        or cfg.asr_final_verifier_backend != "sense_voice"
        or cfg.asr_final_verifier_cpu_threads != 2
    ):
        raise ValueError("effect_profile_not_CPU")
    if (profile in PROFILES[1:] + OPTIONAL_PROFILES) != (cfg.asr_stop_confirmation == "complete_source_v1"):
        raise ValueError("effect_profile_policy_mismatch")
    expected_observer = "silero_raw_v4" if profile in OPTIONAL_PROFILES else ""
    if getattr(cfg, "asr_stop_observer", "") != expected_observer:
        raise ValueError("effect_profile_observer_mismatch")
    return cfg, metadata


def fixture_runtime_config(cfg):
    # Explicit independent no-adapter fixture configuration. Actual runtime,
    # analyzer, task actor, capability authority and playback history remain.
    return {
        "sherpa": asdict(cfg),
        # Both compared profiles keep the ADR-0259/0260 repairs used by every
        # recorded packet; the ordinary application default leaves them off.
        "partial_stop_identity": True,
        "tts": {"streaming": True},
        "warm_on_start": False,
        "memory": {"backend": "session"},
        "input_gate": {"enabled": False},
        "cleanup": {"enabled": False},
        "web_search": {"enabled": False},
        "obsidian": {"enabled": False},
        "reminders": {"enabled": False},
        "trusted_apps": {"enabled": False},
        "gui_actions": {"enabled": False},
        "watch": {"enabled": False},
        "agent": {"planner": {"enabled": False}},
        "continuation": {"enabled": False},
        "followups": {"enabled": False},
        "task_timeouts": {"assistant": 1200, "research": 1200},
    }


def source_counter_delta(before, after):
    def delta(old, new):
        if type(old) is not dict or type(new) is not dict:
            raise ValueError("invalid_source_counter_map")
        result = {}
        for key, value in new.items():
            if (
                type(key) is not str
                or type(value) is not int
                or value < old.get(key, 0)
            ):
                raise ValueError("source_counter_regressed")
            amount = value - old.get(key, 0)
            if amount:
                result[key] = amount
        return result

    bworker = before.get("worker") or {}
    aworker = after.get("worker") or {}
    bcollector = before.get("collector") or {}
    acollector = after.get("collector") or {}
    return {
        "counts": delta(before.get("counts", {}), after.get("counts", {})),
        "worker_counts": delta(bworker.get("counts", {}), aworker.get("counts", {})),
        "collector_counts": delta(
            bcollector.get("counts", {}), acollector.get("counts", {})
        ),
        "worker_active_after": aworker.get("active", 0),
        "worker_pending_after": aworker.get("pending", 0),
    }


class ProductEffectSession:
    """One real engine/runtime/model set per corpus and recipe, never restarted per clip."""

    def __init__(self, cfg, *, engine_base=None, runtime_builder=None, output_engine_factory=None):
        from always_on_agent.events import Mode
        from core.app import build_runtime
        from core.engines.file_replay import FileReplayEngine
        from tools.verified_stop_effects import (
            EffectTrace,
            BlockedPublicAssistant,
            held_output_engine_type,
            refuse_external_capability,
        )

        self.trace = EffectTrace()
        self.provider = BlockedPublicAssistant(self.trace)
        self.own_ref = ""
        self._closed = False
        base = FileReplayEngine if engine_base is None else engine_base
        self.engine = (held_output_engine_type if output_engine_factory is None else output_engine_factory)(base)(
            cfg, asr_only=True, trace=self.trace
        )
        builder = build_runtime if runtime_builder is None else runtime_builder
        self.runtime = builder(
            fixture_runtime_config(cfg),
            engine=self.engine,
            llm=ForbiddenLLM(),
            fast_llm=None,
            router=None,
            start_mode=Mode.ASSISTANT,
            force_stream_tts=True,
        )
        registry = self.runtime.supervisor.capabilities
        for name in registry.names():
            registry.register(name, refuse_external_capability)
        registry.register("assistant.answer", self.provider)
        self._case_token = None
        self._private_lock = threading.Lock()
        self._final_texts = []
        self._verified_applied_texts = []
        self._verified_boundary_counts = {"callbacks": Counter(), "applied": Counter()}
        self._final_endpoint_reason_counts = Counter()
        self._source_duration = 0.0
        self.runtime.bus.subscribe(self._event)
        # Both recipes dispatch on the real production EventBus thread while
        # native decoding runs on this caller. Never drain that bus concurrently.
        self.runtime.start(run_bus=True)
        self._model_objects = (
            self.engine._recognizer,
            self.engine._final_recognizer,
            self.engine._final_verifier,
        )
        from core.engines._endpoint_lease import EndpointModelLease

        self._endpoint_leases = tuple(
            getattr(m, "_endpoint_lease")
            for m in self._model_objects
            if isinstance(getattr(m, "_endpoint_lease", None), EndpointModelLease)
        )
        self._lifecycle_receipt = None
        self._wire_observers()

    def _event(self, event):
        from always_on_agent.events import EventKind

        if event.kind is EventKind.STOP_APPLIED:
            self.trace.record("semantic_stop_applied")

    def _wire_observers(self):
        from always_on_agent.stop_admission import canonical_stop

        old = self.engine._cb

        def verified(result):
            self.trace.record("verified_callback")
            with self._private_lock:
                self._verified_boundary_counts["callbacks"][result.boundary.value] += 1
            applied = old.on_verified_stop_result(result)
            if applied is True:
                with self._private_lock:
                    self._verified_applied_texts.append(result.raw_text)
                    self._verified_boundary_counts["applied"][
                        result.boundary.value
                    ] += 1
            self.trace.record(
                "verified_applied" if applied is True else "callback_rejected"
            )
            return applied

        def partial(result):
            if not getattr(self.engine.config, "asr_stop_confirmation", ""):
                prefix = None
                if result.acoustic is not None and result.acoustic.spans:
                    prefix = min(
                        result.acoustic.spans[-1].emitted_at, self._source_duration
                    )
                self.trace.record(
                    "raw_partial_stop"
                    if canonical_stop(result.text)
                    else "raw_partial_other",
                    source_prefix=prefix,
                )
            before = (
                self.provider.seed.cancel.is_set()
                if self.provider.seed is not None
                else False
            )
            if old.on_partial_result is not None:
                old.on_partial_result(result)
            else:
                old.on_partial(result.text)
            if (
                not canonical_stop(result.text)
                and not before
                and self.provider.seed is not None
                and self.provider.seed.cancel.is_set()
            ):
                self.trace.record("ordinary_preemption")

        def final(result):
            with self._private_lock:
                self._final_texts.append(result.text)
                if result.acoustic is not None:
                    self._final_endpoint_reason_counts.update(
                        span.endpoint_reason.value for span in result.acoustic.spans
                    )
            before = (
                self.provider.seed.cancel.is_set()
                if self.provider.seed is not None
                else False
            )
            if old.on_final_result is not None:
                old.on_final_result(result)
            else:
                old.on_final(result.text)
            if (
                not canonical_stop(result.text)
                and not before
                and self.provider.seed is not None
                and self.provider.seed.cancel.is_set()
            ):
                self.trace.record("ordinary_preemption")

        self.engine._cb = replace(
            old,
            on_partial_result=partial,
            on_final_result=final,
            on_verified_stop_result=verified
            if old.on_verified_stop_result is not None
            else None,
        )
        if hasattr(self.engine, "set_replay_raw_partial_observer"):

            def raw(text, prefix, tail):
                self.trace.record(
                    "raw_partial_stop" if canonical_stop(text) else "raw_partial_other",
                    source_prefix=min(prefix, self._source_duration),
                )

            self.engine.set_replay_raw_partial_observer(raw)

    def _logical_reset(self):
        from always_on_agent.events import Mode
        from tools.verified_stop_effects import pump_until

        self.trace.finish()
        if not self.engine.wait_verified_stop_idle(5):
            raise RuntimeError("effect_control_worker_not_settled")
        self.runtime.supervisor.cancel_all()
        self.provider.release()
        self.engine.stop_speaking()
        if not pump_until(
            self.runtime,
            lambda: self.provider.seed is None or self.provider.seed.finished.is_set(),
            5,
        ):
            raise RuntimeError("effect_fixture_provider_not_settled")
        if not self.runtime.wait_idle(timeout=5):
            raise RuntimeError("effect_runtime_not_idle")
        self.runtime.supervisor.state.mode = Mode.ASSISTANT
        if not self.engine.reset_verified_stop_case(5):
            raise RuntimeError("effect_source_reset_failed")

    def replay(self, pcm, *, own_played_reference=None):
        from tools.verified_stop_effects import pump_until

        if self._closed:
            raise RuntimeError("effect_session_closed")
        if any(
            a is not b
            for a, b in zip(
                self._model_objects,
                (
                    self.engine._recognizer,
                    self.engine._final_recognizer,
                    self.engine._final_verifier,
                ),
            )
        ):
            raise RuntimeError("effect_resident_model_changed")
        prior_stream = self.engine._stream
        self._logical_reset()
        if self.engine._stream is prior_stream:
            raise RuntimeError("effect_source_reset_reused_primary_stream")
        prior_stream = None  # release on the replay owner before PCM timing
        public_output = (
            PUBLIC_HELD_OUTPUT if own_played_reference is None else own_played_reference
        )
        self.provider.arm(public_output)
        self.runtime._on_final(PUBLIC_SEED_QUERY)
        if not pump_until(
            self.runtime,
            lambda: (
                self.provider.seed is not None
                and self.provider.seed.started.is_set()
                and self.engine.held_output.active
            ),
            5,
        ):
            raise RuntimeError("effect_known_answer_not_armed")
        if own_played_reference is not None:
            self.engine.set_simulated_played_reference(own_played_reference)
        seed = self.provider.seed
        before_snapshot = self.engine.verified_stop_snapshot()
        with self._private_lock:
            self._final_texts = []
            self._verified_applied_texts = []
            self._verified_boundary_counts = {
                "callbacks": Counter(),
                "applied": Counter(),
            }
            self._final_endpoint_reason_counts = Counter()
            self._source_duration = len(pcm) / 16000
        token = self.trace.begin()
        self._case_token = token
        self.trace.record("pcm_available", token=token)
        at = time.perf_counter()
        self.engine.replay_samples(pcm, 16000)
        if not self.engine.wait_verified_stop_idle(5):
            raise RuntimeError("effect_control_worker_timeout")
        if not pump_until(self.runtime, self.runtime.bus.idle, 5):
            raise RuntimeError("effect_bus_not_settled")
        if seed.cancel.is_set() and not pump_until(
            self.runtime, seed.finished.is_set, 2
        ):
            raise RuntimeError("effect_cancelled_provider_did_not_finish")
        # idle includes executing handlers; the caller never drains a threaded bus.
        if not pump_until(self.runtime, self.runtime.bus.idle, 5):
            raise RuntimeError("effect_bus_not_settled")
        elapsed = time.perf_counter() - at
        result = self.trace.finish()
        with self._private_lock:
            finals = tuple(self._final_texts)
            applied = tuple(self._verified_applied_texts)
            boundaries = {
                lane: dict(counts)
                for lane, counts in self._verified_boundary_counts.items()
            }
            final_reasons = dict(self._final_endpoint_reason_counts)
        result.update(
            complete_call_seconds=elapsed,
            seed_cancelled=seed.cancel.is_set(),
            null_output_active=self.engine.held_output.active,
            source_control_snapshot_delta=source_counter_delta(
                before_snapshot, self.engine.verified_stop_snapshot()
            ),
            simulated_output_only=True,
            fresh_primary_stream=True,
            selected_final_count=len(finals),
            verified_applied_text_count=len(applied),
            verified_boundary_counts=boundaries,
            final_endpoint_reason_counts=final_reasons,
            seed_cancelled_without_semantic_stop=seed.cancel.is_set()
            and not bool(result["counts"].get("semantic_stop_applied", 0)),
            concurrent_controller_bus=True,
            _final_texts=finals,
            _verified_applied_texts=applied,
        )
        return result

    def close(self):
        if self._closed:
            return self._lifecycle_receipt
        self.trace.finish()
        self.provider.release()
        self.runtime.stop()
        closed = sum(lease.wait_closed(5) for lease in self._endpoint_leases)
        snapshot = self.engine.verified_stop_snapshot()
        worker = snapshot.get("worker") or {}
        collector = snapshot.get("collector") or {}
        self._lifecycle_receipt = {
            "endpoint_leases_total": len(self._endpoint_leases),
            "endpoint_leases_closed": closed,
            "control_worker_closed": not snapshot.get("enabled", False)
            or worker.get("closed", False),
            "control_collector_closed": not snapshot.get("enabled", False)
            or collector.get("closed", False),
            "model_objects_unchanged": all(
                a is b
                for a, b in zip(
                    self._model_objects,
                    (
                        self.engine._recognizer,
                        self.engine._final_recognizer,
                        self.engine._final_verifier,
                    ),
                )
            ),
            "concurrent_controller_bus": True,
            "controller_bus_stopped": not self.runtime._bus_threaded,
            "engine_stopped": not self.engine._started,
        }
        self._closed = True
        if closed != len(self._endpoint_leases):
            raise RuntimeError("effect_exact_endpoint_cleanup_failed")
        return self._lifecycle_receipt
