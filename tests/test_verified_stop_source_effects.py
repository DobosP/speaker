"""Actual Runtime/source publisher effects with explicit no-model seams."""

from types import SimpleNamespace as NS
import ast
from pathlib import Path
import numpy as np
import pytest

from core.engines.sherpa import SherpaConfig, SherpaOnnxEngine
from core.engines._endpoint_lease import EndpointTryResult, EndpointTryStatus
from core.engines._sense_voice import SenseVoiceResult
from tools.verified_stop_source_effects import SourceEffectSession


class Stream:
    def accept_waveform(self, rate, pcm):
        assert rate == 16000

    def input_finished(self):
        raise AssertionError("EOF must not finish the live source stream")


class Native:
    def __init__(self, text="stop"):
        self.text = text
        self.config = NS(
            model_config=NS(provider_config=NS(provider="cpu"), num_threads=2),
            decoding_method="modified_beam_search",
            max_active_paths=4,
        )

    def create_stream(self):
        return Stream()

    def is_ready(self, stream):
        return False

    def decode_stream(self, stream):
        pass

    def get_result(self, stream):
        return self.text

    def is_endpoint(self, stream):
        return False

    def reset(self, stream):
        pass


class Verifier:
    def __init__(self, text="stop"):
        self.text = text

    def warm(self):
        pass

    def try_transcribe_warmed(self, pcm, rate, *, is_current=None):
        return EndpointTryResult(
            EndpointTryStatus.DECODED, SenseVoiceResult(self.text, pcm.size / rate)
        )

    def close(self):
        return True


class Vad:
    def __init__(self):
        self.voiced = False

    def accept_waveform(self, pcm):
        self.voiced = bool(np.max(np.abs(pcm)) > 0.05)

    def is_speech_detected(self):
        return self.voiced

    def empty(self):
        return True

    def pop(self):
        raise AssertionError("no cropped VAD segment reuse")

    def reset(self):
        self.voiced = False


def session(text="stop", verifier="stop"):
    cfg = SherpaConfig(
        sample_rate=16000,
        block_sec=0.1,
        provider="cpu",
        asr_num_threads=2,
        asr_stop_confirmation="complete_source_v1",
        asr_decoding_method="modified_beam_search",
        asr_max_active_paths=4,
        barge_word_cut_require_speaker=False,
        speaker_gate_input=False,
    )
    return SourceEffectSession(
        cfg,
        recognizer_factory=lambda _cfg: Native(text),
        verifier_factory=lambda _cfg: Verifier(verifier),
        vad_factory=lambda _engine: Vad(),
    )


def clip(*, tail=True):
    return np.concatenate(
        [
            np.zeros(8000, dtype="float32"),
            np.full(8000, 0.1, dtype="float32"),
            np.zeros(16000 if tail else 0, dtype="float32"),
        ]
    )


def test_real_source_publisher_Runtime_cancels_exact_fixture_and_null_output():
    s = session()
    try:
        assert (
            s.engine._publish_verified_stop.__func__
            is SherpaOnnxEngine._publish_verified_stop
        )
        value = s.replay_source(clip(), paced=True)
        assert value["source_kind"] == "scripted" and not value["EOF_completion_called"]
        assert (
            value["physical_or_live_validation"] is False
            and value["ordinary_ASR_WER_coverage"] is False
        )
        assert len(value["attempts"]) == 1
        event = value["attempts"][0]
        assert event["boundary"] == "vad_end"
        assert event["runtime_applied"] and event["semantic_STOP_APPLIED_observed"]
        assert (
            event["seed_ready"]
            and event["seed_cancel_requested"]
            and event["exact_seed_null_cut"]
        )
        assert event["complete_positive_effect"]
        assert event["input_epoch_after"] == event["input_epoch_before"] + 1
        assert all(
            row["reader_context_same"]
            and row["input_epoch_before"] == row["input_epoch_after"]
            for row in value["rearm_audit"]
        )
    finally:
        receipt = s.close()
        assert receipt["control_worker_closed"] and receipt["control_collector_closed"]
        assert receipt["controller_bus_stopped"] and receipt["engine_stopped"]


def test_harness_never_constructs_voice_control_proofs_or_finishes_EOF():
    source = Path(
        __import__("tools.verified_stop_source_effects", fromlist=["__file__"]).__file__
    ).read_text()
    tree = ast.parse(source)
    forbidden = {
        "CompletedStopCandidate",
        "VerifiedStopVote",
        "VerifiedStopResult",
        "AcousticLineage",
        "AcousticSpan",
    }
    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in forbidden
        for node in ast.walk(tree)
    )
    assert "complete_replay_source" not in source and "input_finished(" not in source


def test_scheduler_rearm_alone_preserves_reader_context_and_input_epoch():
    from tools.verified_stop_effects import pump_until

    s = session()
    try:
        reader = s.runtime._input_causes.context_cell.value
        epoch = s.runtime.supervisor.input_epoch
        s._rearm_tick(0)
        assert pump_until(
            s.runtime,
            lambda: s.provider.seed is not None and s.provider.seed.started.is_set(),
            2,
        )
        assert s.runtime._input_causes.context_cell.value is reader
        assert s.runtime.supervisor.input_epoch == epoch
        assert s._rearm_audit == [
            {
                "source_prefix_samples": 0,
                "started": True,
                "input_epoch_before": epoch,
                "input_epoch_after": epoch,
                "reader_context_same": True,
            }
        ]
    finally:
        s.close()


def test_original_EOF_and_disagreeing_vote_do_not_create_Runtime_STOP():
    for text, verifier, tail in [
        ("stop", "stop", False),
        ("stop", "other", True),
        ("ordinary", "stop", True),
    ]:
        s = session(text, verifier)
        try:
            value = s.replay_source(clip(tail=tail), paced=False)
            assert not any(
                x["semantic_STOP_APPLIED_observed"] for x in value["attempts"]
            )
            assert value["stray_verified_stop_events"] == 0
            assert value["effect_trace"]["counts"].get("semantic_stop_applied", 0) == 0
        finally:
            s.close()


def test_recording_sequence_is_separate_declared_immutable_stimulus():
    from tools.verified_stop_source_effects import build_recording_sequence

    components = [("a" * 64, np.full(1600, i / 10, dtype="float32")) for i in range(6)]
    fixture = build_recording_sequence("mic6", components)
    manifest = fixture.validate()
    assert manifest["generated_quiet_samples"] == 7 * 24000
    assert manifest["original_component_samples"] == 6 * 1600
    assert manifest["original_recording_or_physical_evidence"] is False
    assert manifest["recipe"]["resets_between_components"] is False
    for row, (_sha, pcm) in zip(manifest["components"], components):
        assert np.array_equal(fixture.pcm[row["start_sample"] : row["end_sample"]], pcm)
    import pytest

    with pytest.raises(ValueError):
        fixture.pcm.setflags(write=True)
    changed = fixture.manifest
    changed["source_samples"] = 0
    assert fixture.manifest["source_samples"] > 0


def test_false_semantic_STOP_counts_even_when_seed_unavailable_and_no_effect_tuple():
    from tools.verified_stop_source_effects import score_source_effects

    manifest = {"components": [{"ordinal": 0, "start_sample": 0, "end_sample": 16000}]}
    event = {
        "attempt_ordinal": 0,
        "source_start_sample": 0,
        "source_end_sample": 16000,
        "semantic_STOP_APPLIED_observed": True,
        "seed_ready": False,
        "complete_positive_effect": False,
    }
    value = score_source_effects(
        manifest, {"attempts": [event], "stray_verified_stop_events": 0}, [False]
    )
    assert (
        value["counts"]["false_STOP_components"]
        == value["counts"]["false_STOP_events"]
        == 1
    )
    assert value["counts"]["semantic_events_without_ready_seed"] == 1
    assert value["passed"] is False


def test_positive_effect_does_not_credit_semantics_alone_or_clamp_signed_latency():
    from tools.verified_stop_source_effects import score_source_effects

    manifest = {"components": [{"ordinal": 0, "start_sample": 0, "end_sample": 16000}]}
    event = {
        "attempt_ordinal": 0,
        "source_start_sample": 0,
        "source_end_sample": 16000,
        "semantic_STOP_APPLIED_observed": True,
        "seed_ready": True,
        "complete_positive_effect": False,
        "semantic_observed_wall_seconds": 0.5,
        "seed_cancel_observed_wall_seconds": 0.51,
        "null_cut_observed_wall_seconds": 0.49,
    }
    value = score_source_effects(
        manifest, {"attempts": [event], "stray_verified_stop_events": 0}, [True]
    )
    assert value["counts"]["true_STOP_effects"] == 0 and value["passed"] is False
    event["complete_positive_effect"] = True
    value = score_source_effects(
        manifest, {"attempts": [event], "stray_verified_stop_events": 0}, [True]
    )
    assert value["passed"] and value["counts"]["true_STOP_effects"] == 1
    assert value["signed_component_end_latencies"][0][
        "signed_seconds_after_component_end"
    ] == {
        "STOP_APPLIED_observed": -0.5,
        "seed_cancel_observed": -0.49,
        "exact_null_cut_observed": -0.51,
    }


def test_semantic_false_stop_is_retained_even_when_no_fixture_seed_exists():
    from tools.verified_stop_source_effects import score_source_effects

    s = session()
    try:
        s.engine._source_tick = lambda _prefix: (
            None
        )  # unavailable work fixture, not a source/publisher bypass
        value = s.replay_source(clip(), paced=False)
        assert value["attempts"][0]["semantic_STOP_APPLIED_observed"]
        assert not value["attempts"][0]["complete_positive_effect"]
        assert not value["attempts"][0]["seed_ready"]
        manifest = {
            "components": [{"ordinal": 0, "start_sample": 0, "end_sample": 32000}]
        }
        scores = score_source_effects(manifest, value, [False])
        assert scores["counts"]["false_STOP_events"] == 1 and not scores["passed"]
    finally:
        s.close()


def test_actual_publisher_learned_floor_and_identity_required_policies_reject():
    for guard in ("learned_floor", "required_speaker"):
        s = session()
        try:
            if guard == "learned_floor":
                s.engine.config.final_floor_margin_db = 6
                s.engine._ambient_rms = 0.3  # explicitly learned test state; actual floor method remains active
            else:
                s.engine.config.barge_word_cut_require_speaker = True
            value = s.replay_source(clip(), paced=True)
            assert value["attempts"] == []
            assert value["effect_trace"]["counts"].get("semantic_stop_applied", 0) == 0
        finally:
            s.close()


def test_public_output_cross_alias_does_not_bypass_actual_speaker_policy():
    from tools.verified_stop_source_effects import SourceEffectSession

    cfg = SherpaConfig(
        sample_rate=16000,
        block_sec=0.1,
        provider="cpu",
        asr_num_threads=2,
        asr_stop_confirmation="complete_source_v1",
        asr_decoding_method="modified_beam_search",
        asr_max_active_paths=4,
        barge_word_cut_require_speaker=False,
        speaker_gate_input=False,
    )
    s = SourceEffectSession(
        cfg,
        recognizer_factory=lambda _cfg: Native("stop"),
        verifier_factory=lambda _cfg: Verifier("stop"),
        vad_factory=lambda _engine: Vad(),
        public_output="Cancel.",
    )
    try:
        value = s.replay_source(clip(), paced=True)
        assert value["attempts"] == [] and value["stray_verified_stop_events"] == 0
        assert value["effect_trace"]["counts"].get("semantic_stop_applied", 0) == 0
    finally:
        s.close()


class Raw:
    """Fake probabilities, preserving exact window/context carry contracts."""

    def __init__(self):
        self.closed = False
        self.reset()

    def reset(self):
        self.parts = []
        self.samples = 0
        self.cursor = 0

    def snapshot(self):
        return {"carry_samples": self.samples}

    def request_close(self):
        self.closed = True

    def close(self):
        self.closed = True
        return True

    def feed(self, pcm, *, context=None):
        from core.engines._silero_raw_v4 import WindowProbability

        self.parts.append([np.array(pcm, copy=True), context])
        self.samples += len(pcm)
        windows = []
        while self.samples >= 512:
            remaining = 512
            arrays = []
            contexts = []
            while remaining:
                array, owner = self.parts[0]
                take = min(remaining, len(array))
                arrays.append(array[:take])
                contexts.append(owner)
                if take == len(array):
                    self.parts.pop(0)
                else:
                    self.parts[0][0] = array[take:]
                remaining -= take
            value = np.concatenate(arrays)
            p = 0.99 if np.max(np.abs(value)) > 0.05 else 0.01
            first = contexts[0]
            mixed = any(owner is not first for owner in contexts)
            windows.append(
                WindowProbability(
                    self.cursor,
                    self.cursor + 512,
                    p,
                    first,
                    mixed,
                    any(owner is None for owner in contexts),
                )
            )
            self.cursor += 512
            self.samples -= 512
        return tuple(windows)


def test_v3_actual_raw_source_producer_reaches_Runtime_effects_without_model_reset():
    cfg = SherpaConfig(
        sample_rate=16000,
        block_sec=0.1,
        provider="cpu",
        asr_num_threads=2,
        asr_stop_confirmation="complete_source_v1",
        asr_stop_observer="silero_raw_v4",
        asr_decoding_method="modified_beam_search",
        asr_max_active_paths=4,
        barge_word_cut_require_speaker=False,
        speaker_gate_input=False,
    )
    s = SourceEffectSession(
        cfg,
        recognizer_factory=lambda _cfg: Native("stop"),
        verifier_factory=lambda _cfg: Verifier("stop"),
        raw_factory=lambda _engine: Raw(),
    )
    data = np.concatenate(
        [
            np.zeros(24000, dtype="float32"),
            np.full(8000, 0.1, dtype="float32"),
            np.zeros(24000, dtype="float32"),
        ]
    )
    try:
        value = s.replay_source(data, paced=True)
        assert (
            len(value["attempts"]) == 1
            and value["attempts"][0]["complete_positive_effect"]
        )
        assert value["attempts"][0]["semantic_STOP_APPLIED_observed"]
        assert value["raw_model_resets_during_stream"] == 0
        assert value["_raw_window_trace"]
        assert value["attempts"][0]["last_positive_window_end_sample"] is not None
        assert (
            value["attempts"][0]["proven_natural_release_window_end_sample"] is not None
        )
        assert (
            value["attempts"][0]["last_positive_window_end_sample"]
            < value["attempts"][0]["proven_natural_release_window_end_sample"]
        )
        assert value["input_epoch_at_end"] == value["input_epoch_at_start"] + 1
        assert all(a["reader_context_same"] for a in value["rearm_audit"])
    finally:
        s.close()


def test_continuous_v3_two_stops_keep_model_and_source_continuous_with_only_real_epochs():
    cfg = SherpaConfig(
        sample_rate=16000,
        block_sec=0.1,
        provider="cpu",
        asr_num_threads=2,
        asr_stop_confirmation="complete_source_v1",
        asr_stop_observer="silero_raw_v4",
        asr_decoding_method="modified_beam_search",
        asr_max_active_paths=4,
        barge_word_cut_require_speaker=False,
        speaker_gate_input=False,
    )
    s = SourceEffectSession(
        cfg,
        recognizer_factory=lambda _cfg: Native("stop"),
        verifier_factory=lambda _cfg: Verifier("stop"),
        raw_factory=lambda _engine: Raw(),
    )
    quiet = np.zeros(24000, dtype="float32")
    voice = np.full(8000, 0.1, dtype="float32")
    data = np.concatenate([quiet, voice, quiet, voice, quiet])
    try:
        owner = s.engine._streaming_decode_owner
        value = s.replay_source(data, paced=True)
        assert len(value["attempts"]) == 2
        assert all(
            a["complete_positive_effect"] and a["cause_live_before_callback"]
            for a in value["attempts"]
        )
        assert len({a["cause_ordinal"] for a in value["attempts"]}) == 2
        assert len({a["seed_task_sha256"] for a in value["attempts"]}) == 2
        assert len({a["output_fragment_sha256"] for a in value["attempts"]}) == 2
        assert value["input_epoch_at_end"] == value["input_epoch_at_start"] + 2
        assert value["raw_model_resets_during_stream"] == 0
        assert all(
            r["reader_context_same"]
            and r["input_epoch_before"] == r["input_epoch_after"]
            for r in value["rearm_audit"]
        )
        assert s.engine._streaming_decode_owner is owner
        assert len({a["capture_epoch"] for a in value["attempts"]}) == 1
        assert len({a["capture_generation"] for a in value["attempts"]}) == 1
        assert len({a["captured_playback_generation"] for a in value["attempts"]}) == 2
        assert all(
            a["captured_playback_generation"] > 0
            and a["captured_playback_generation"]
            == a["current_playback_generation_before_callback"]
            for a in value["attempts"]
        )
        assert not s.engine._stop_speaking.is_set()
    finally:
        s.close()


def test_null_output_rearm_uses_actual_generation_claims_and_clears_stop_flag():
    from tools.verified_stop_effects import pump_until

    s = session()
    try:
        s.engine.stop_speaking()
        assert s.engine._stop_speaking.is_set()
        pg = s.engine._playback_generation
        s._rearm_tick(0)
        assert pump_until(s.runtime, lambda: s.engine.held_output.active, 2)
        assert s.engine._playback_generation == pg + 1
        assert s.engine._speaking.is_set() and not s.engine._stop_speaking.is_set()
    finally:
        s.close()


def test_null_output_stale_generation_claim_does_not_start_or_publish_context(
    monkeypatch,
):
    from tools.verified_stop_effects import pump_until

    s = session()
    try:
        claim = s.engine._claim_utterance

        def stop_race(item_gen):
            s.engine.stop_speaking()
            return claim(item_gen)

        monkeypatch.setattr(s.engine, "_claim_utterance", stop_race)
        pg = s.engine._playback_generation
        s._rearm_tick(0)
        assert pump_until(
            s.runtime,
            lambda: s.provider.seed is not None and s.provider.seed.started.is_set(),
            2,
        )
        assert pump_until(s.runtime, s.runtime.bus.idle, 2)
        assert s.engine._playback_generation == pg
        assert not s.engine.held_output.active and not s.engine._speaking.is_set()
        assert s.engine._stop_speaking.is_set() and s.engine._now_playing == ""
    finally:
        s.close()


def test_stop_after_generation_begin_before_null_bind_cannot_resurrect(monkeypatch):
    import threading
    from tools.verified_stop_effects import pump_until

    s = session()
    begun = threading.Event()
    release = threading.Event()
    try:
        original = s.engine._begin_playback_run_if_current

        def pause(item_gen):
            value = original(item_gen)
            begun.set()
            assert release.wait(3)
            return value

        monkeypatch.setattr(s.engine, "_begin_playback_run_if_current", pause)
        s._rearm_tick(0)
        assert begun.wait(2)
        s.engine.stop_speaking()
        release.set()
        assert pump_until(s.runtime, s.runtime.bus.idle, 3)
        assert not s.engine.held_output.active and not s.engine._speaking.is_set()
        assert s.engine._stop_speaking.is_set()
        assert s.engine._now_playing == ""
    finally:
        release.set()
        s.close()


def test_delayed_provider_entry_has_only_one_pending_rearm():
    import threading
    from tools.verified_stop_effects import pump_until

    s = session()
    entered = threading.Event()
    release = threading.Event()
    original = s.provider

    def delayed(query, context):
        entered.set()
        assert release.wait(3)
        return original(query, context)

    s.runtime.supervisor.capabilities.register("assistant.answer", delayed)
    try:
        s._rearm_tick(0)
        assert entered.wait(2)
        for tick in (1600, 3200, 4800):
            s._rearm_tick(tick)
        assert len(s._rearm_audit) == 1
        assert s.runtime.supervisor.tasks.active_count == 1
        release.set()
        assert pump_until(
            s.runtime,
            lambda: s.provider.seed is not None and s.provider.seed.started.is_set(),
            2,
        )
    finally:
        release.set()
        s.close()


def test_configured_enrollment_is_refused_before_model_construction():
    import pytest
    from tools.verified_stop_source_effects import SourceEffectError

    cfg = SherpaConfig(
        asr_stop_confirmation="complete_source_v1",
        asr_num_threads=2,
        asr_decoding_method="modified_beam_search",
        speaker_enroll_embedding="public-reference.json",
    )
    called = []
    with pytest.raises(
        SourceEffectError, match="mandatory_identity_unavailable_on_scripted_route"
    ):
        SourceEffectSession(cfg, recognizer_factory=lambda _cfg: called.append(True))
    assert called == [] and cfg.speaker_enroll_embedding == "public-reference.json"


def test_producer_health_failure_cannot_become_zero_false_quality_pass():
    import pytest
    from tools.verified_stop_source_effects import SourceEffectError

    s = session()
    s.engine._source_health_metrics.add("verified_stop_source_unavailable")
    try:
        with pytest.raises(SourceEffectError, match="processor_failed"):
            s.replay_source(clip(), paced=False)
    finally:
        with pytest.raises(SourceEffectError, match="retained_or_failed_owner"):
            s.close()
        proof = s.engine.source_lifecycle_receipt()
        assert proof["all_closed"] and not proof["qualification_closed_cleanly"]
        assert proof["request_processor_error_types"]


def test_configured_optional_speaker_capability_uses_real_lazy_unverified_route(
    tmp_path,
):
    from dataclasses import asdict

    model = tmp_path / "public-model.onnx"
    model.write_bytes(b"not-a-real-model-never-loaded")
    reference = tmp_path / "public-reference.json"
    reference.write_text('{"must_not_be_parsed":true}')
    cfg = SherpaConfig(
        sample_rate=16000,
        block_sec=0.1,
        provider="cpu",
        asr_num_threads=2,
        asr_stop_confirmation="complete_source_v1",
        asr_decoding_method="modified_beam_search",
        asr_max_active_paths=4,
        speaker_gate_input=False,
        barge_word_cut_require_speaker=False,
        speaker_embedding_model=str(model),
        speaker_enroll_embedding=str(reference),
    )
    before = asdict(cfg)
    s = SourceEffectSession(
        cfg,
        recognizer_factory=lambda _cfg: Native(),
        verifier_factory=lambda _cfg: Verifier(),
        vad_factory=lambda _engine: Vad(),
    )
    try:
        state = s.engine._source_speaker_guard
        assert (
            state["configured_reference_available"]
            and state["lazy_configured_capability_installed"]
        )
        assert (
            not state["reference_loaded_or_compatible"]
            and not state["enrolled"]
            and not state["speaker_warmed"]
        )
        assert (
            not state["OS_echo_route_verified"] and not state["word_cut_route_verified"]
        )
        assert state["dependency_identities"]["enrollment_embedding"]["sha256"]
        assert asdict(cfg) == before
    finally:
        s.close()


def test_helper_closed_is_not_native_decode_owner_cleanup_proof(monkeypatch):
    import threading
    import pytest
    from tools.verified_stop_source_effects import SourceEffectError

    s = session()
    owner = s.engine._source_owner_saved
    entered = threading.Event()
    release = threading.Event()
    close = owner._session.close

    def blocked_close():
        entered.set()
        assert release.wait(10)
        return close()

    monkeypatch.setattr(owner._session, "close", blocked_close)
    try:
        with pytest.raises(SourceEffectError, match="retained_or_failed_owner"):
            s.close()
        assert entered.is_set() and s.engine._verified_stop_source.closed
        proof = s.engine.source_lifecycle_receipt()
        assert not proof["all_closed"] and not proof["owner_terminal"]
        assert proof["owner_thread_alive"] and not proof["native_session_closed"]
        assert s.engine._started  # no false stopped claim while real cleanup is entered
    finally:
        release.set()
        owner.thread.join(3)
        receipt = s.close()
        assert receipt["source_lifecycle"]["qualification_closed_cleanly"]
        assert not receipt["source_lifecycle"]["owner_thread_alive"]
        assert receipt["source_lifecycle"]["native_session_closed"]


def test_actual_source_currentness_rejects_generation_and_new_input_races():
    import threading

    for change in ("source_generation", "new_input"):
        entered = threading.Event()
        release = threading.Event()
        answer = {}

        class BlockedVerifier(Verifier):
            def try_transcribe_warmed(self, pcm, rate, *, is_current=None):
                entered.set()
                assert release.wait(4)
                return super().try_transcribe_warmed(pcm, rate, is_current=is_current)

        cfg = SherpaConfig(
            sample_rate=16000,
            block_sec=0.1,
            provider="cpu",
            asr_num_threads=2,
            asr_stop_confirmation="complete_source_v1",
            asr_decoding_method="modified_beam_search",
            asr_max_active_paths=4,
            speaker_gate_input=False,
            barge_word_cut_require_speaker=False,
        )
        s = SourceEffectSession(
            cfg,
            recognizer_factory=lambda _cfg: Native(),
            verifier_factory=lambda _cfg: BlockedVerifier(),
            vad_factory=lambda _engine: Vad(),
        )

        def run():
            try:
                answer["value"] = s.replay_source(clip(), paced=False)
            except BaseException as error:
                answer["error"] = error

        thread = threading.Thread(target=run)
        thread.start()
        try:
            assert entered.wait(2)
            assert s.engine._source_eof_observed.wait(2)
            if change == "source_generation":
                s.engine._stream_in.generation += 1
            else:
                s.runtime._on_final("A different public request.")
            release.set()
            thread.join(4)
            assert not thread.is_alive() and "error" not in answer
            value = answer["value"]
            assert value["attempts"] == []
            assert value["stray_verified_stop_events"] == 0
            assert value["effect_trace"]["counts"].get("semantic_stop_applied", 0) == 0
        finally:
            release.set()
            thread.join(4)
            s.close()


def test_finite_DSP_overshoot_is_owned_bit_exact_without_clipping():
    from tools.verified_stop_source_effects import _owned_pcm

    pcm = np.array([0.0, 1.4631473, -1.4631473, 0.1], dtype="float32")
    owned = _owned_pcm(pcm)
    assert owned.tobytes() == pcm.tobytes()
    assert np.max(np.abs(owned)) > 1 and not owned.flags.writeable




@pytest.mark.parametrize(
    "pcm",
    [
        np.array([np.nan], dtype="float32"),
        np.array([np.inf], dtype="float32"),
        np.array([-np.inf], dtype="float32"),
        np.zeros(1, dtype="float64"),
        np.zeros(1, dtype="int16"),
        np.zeros((1, 1), dtype="float32"),
        np.zeros(0, dtype="float32"),
        np.zeros(180 * 16000 + 1, dtype="float32"),
    ],
)
def test_source_input_still_refuses_nonfinite_wrong_dtype_shape_or_size(pcm):
    from tools.verified_stop_source_effects import _owned_pcm, SourceEffectError

    with pytest.raises(SourceEffectError, match="source_effect_PCM"):
        _owned_pcm(pcm)
