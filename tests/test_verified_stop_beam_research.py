"""No-model invariants for separately declared strict beam research recipes."""

from dataclasses import asdict, replace
from types import SimpleNamespace as NS

import pytest

from core.engines.sherpa import SherpaConfig
from tools.verified_stop_beam_research import (
    BeamResearchError,
    attest_research_native,
    build_research_giga,
    research_config,
    research_source_binding,
)


@pytest.fixture
def base():
    return SherpaConfig(
        provider="cpu",
        asr_num_threads=2,
        asr_stop_confirmation="complete_source_v1",
        asr_decoding_method="modified_beam_search",
        asr_max_active_paths=4,
        asr_hotwords="",
        asr_encoder="encoder",
        asr_decoder="decoder",
        asr_joiner="joiner",
        asr_tokens="tokens",
    )


def native_for(kwargs):
    return NS(
        config=NS(
            model_config=NS(
                transducer=NS(
                    **{k: kwargs[k] for k in ("encoder", "decoder", "joiner")}
                ),
                tokens=kwargs["tokens"],
                provider_config=NS(provider=kwargs["provider"]),
                num_threads=kwargs["num_threads"],
                modeling_unit=kwargs["modeling_unit"],
                bpe_vocab=kwargs["bpe_vocab"],
            ),
            feat_config=NS(
                sampling_rate=kwargs["sample_rate"],
                feature_dim=kwargs["feature_dim"],
                low_freq=kwargs["low_freq"],
                high_freq=kwargs["high_freq"],
                dither=kwargs["dither"],
                normalize_samples=kwargs["normalize_samples"],
                snip_edges=kwargs["snip_edges"],
            ),
            endpoint_config=NS(
                rule1=NS(min_trailing_silence=kwargs["rule1_min_trailing_silence"]),
                rule2=NS(min_trailing_silence=kwargs["rule2_min_trailing_silence"]),
                rule3=NS(min_utterance_length=kwargs["rule3_min_utterance_length"]),
            ),
            enable_endpoint=kwargs["enable_endpoint_detection"],
            decoding_method=kwargs["decoding_method"],
            max_active_paths=kwargs["max_active_paths"],
            hotwords_file=kwargs["hotwords_file"],
            hotwords_score=kwargs["hotwords_score"],
            lm_config=NS(model=kwargs["lm"]),
            rule_fsts=kwargs["rule_fsts"],
            rule_fars=kwargs["rule_fars"],
            reset_encoder=kwargs["reset_encoder"],
            blank_penalty=kwargs["blank_penalty"],
            temperature_scale=kwargs["temperature_scale"],
        )
    )


@pytest.mark.parametrize("beam", [4, 8])
def test_research_delta_only_beam_and_base_immutable(base, beam):
    before = asdict(base)
    cfg, recipe = research_config(base, beam)
    assert asdict(base) == before
    assert cfg is not base and cfg.asr_max_active_paths == beam
    expected = dict(before, asr_max_active_paths=beam)
    assert asdict(cfg) == expected
    assert (
        recipe["research_only"]
        and not recipe["production_factory_or_profile_guard_modified"]
    )
    assert recipe["base_profile_max_active_paths"] == 4
    assert not recipe["hotwords_hints_labels_repairs"]


@pytest.mark.parametrize("beam", [True, False, 0, 2, 16, 8.0, "8", None])
def test_unreviewed_beams_rejected(base, beam):
    with pytest.raises(BeamResearchError, match="width_invalid"):
        research_config(base, beam)


@pytest.mark.parametrize(
    "delta",
    [
        {"provider": "cuda"},
        {"asr_num_threads": 1},
        {"asr_num_threads": 2.0},
        {"asr_stop_confirmation": ""},
        {"asr_decoding_method": "greedy_search"},
        {"asr_max_active_paths": 8},
        {"asr_max_active_paths": 4.0},
        {"asr_hotwords": "STOP"},
        {"asr_hotwords": None},
    ],
)
def test_base_profile_cannot_be_silently_reinterpreted(base, delta):
    with pytest.raises(BeamResearchError, match="base_profile_invalid"):
        research_config(replace(base, **delta), 8)


@pytest.mark.parametrize("beam", [4, 8])
def test_all_roles_validated_before_direct_constructor(base, beam):
    cfg, _ = research_config(base, beam)
    events = []
    seen = {}

    def pins(roles):
        events.append("pins")
        assert roles == {
            "encoder": "encoder",
            "decoder": "decoder",
            "joiner": "joiner",
            "tokens": "tokens",
        }

    def constructor(**kwargs):
        events.append("constructor")
        seen.update(kwargs)
        return native_for(kwargs)

    native = build_research_giga(cfg, constructor=constructor, pin_validator=pins)
    assert events == ["pins", "constructor"]
    assert (
        seen["max_active_paths"] == beam
        and seen["provider"] == "cpu"
        and seen["num_threads"] == 2
    )
    assert seen["enable_endpoint_detection"] is True
    assert (
        seen["hotwords_file"]
        == seen["lm"]
        == seen["hr_lexicon"]
        == seen["rule_fsts"]
        == ""
    )
    receipt = attest_research_native(native, cfg)
    assert receipt["all_four_model_role_paths_match_pins"]
    assert receipt["research_only_not_production_profile"]
    assert receipt["native_endpoint_enabled_but_not_source_authority"]


def test_invalid_pins_never_construct_native(base):
    def pins(_roles):
        raise BeamResearchError("injected_pin_failure")

    def constructor(**_kwargs):
        pytest.fail("native constructed after pin failure")

    with pytest.raises(BeamResearchError, match="injected_pin_failure"):
        build_research_giga(base, constructor=constructor, pin_validator=pins)


def test_pin_override_cannot_select_default_native_constructor(base):
    with pytest.raises(BeamResearchError, match="test_validator_requires_constructor"):
        build_research_giga(base, pin_validator=lambda _roles: None)


@pytest.mark.parametrize(
    "delta",
    [
        {"provider": "cuda"},
        {"asr_num_threads": 4},
        {"asr_stop_confirmation": ""},
        {"asr_decoding_method": "greedy_search"},
        {"asr_max_active_paths": 16},
        {"asr_max_active_paths": 8.0},
        {"asr_hotwords": "cancel"},
    ],
)
def test_invalid_research_recipe_stops_before_pins_or_constructor(base, delta):
    def forbidden(*_args, **_kwargs):
        pytest.fail("invalid recipe reached native seam")

    with pytest.raises(BeamResearchError, match="recipe_invalid"):
        build_research_giga(
            replace(base, **delta), constructor=forbidden, pin_validator=forbidden
        )


@pytest.mark.parametrize(
    "path,value",
    [
        ("model_config.provider_config.provider", "cuda"),
        ("model_config.num_threads", 4),
        ("model_config.transducer.encoder", "different"),
        ("model_config.transducer.decoder", "different"),
        ("model_config.transducer.joiner", "different"),
        ("model_config.tokens", "different"),
        ("max_active_paths", 4),
        ("decoding_method", "greedy_search"),
        ("feat_config.sampling_rate", 8000),
        ("feat_config.feature_dim", 40),
        ("feat_config.normalize_samples", False),
        ("feat_config.snip_edges", True),
        ("enable_endpoint", False),
        ("hotwords_file", "hint-file"),
        ("hotwords_score", 9.0),
        ("model_config.bpe_vocab", "hint-vocab"),
        ("model_config.modeling_unit", "bpe"),
        ("lm_config.model", "hidden-LM"),
        ("rule_fsts", "constraint"),
        ("rule_fars", "constraint"),
        ("reset_encoder", True),
        ("blank_penalty", 0.5),
        ("temperature_scale", 1.0),
        ("endpoint_config.rule2.min_trailing_silence", 0.1),
        ("feat_config.dither", float("nan")),
    ],
)
def test_actual_native_mismatch_is_rejected(base, path, value):
    cfg, _ = research_config(base, 8)

    def constructor(**kwargs):
        native = native_for(kwargs)
        obj = native.config
        parts = path.split(".")
        for part in parts[:-1]:
            obj = getattr(obj, part)
        setattr(obj, parts[-1], value)
        return native

    with pytest.raises(BeamResearchError, match="native_.*mismatch"):
        build_research_giga(
            cfg, constructor=constructor, pin_validator=lambda _roles: None
        )


def test_missing_native_is_not_a_successful_factory(base):
    with pytest.raises(BeamResearchError, match="native_missing"):
        build_research_giga(
            base, constructor=lambda **_kwargs: None, pin_validator=lambda _roles: None
        )


def test_production_complete_source_guard_still_refuses_eight(base):
    from core.engines._sherpa_models import build_recognizer

    cfg, _ = research_config(base, 8)
    with pytest.raises(ValueError, match="verified_stop_streaming_recipe_invalid"):
        build_recognizer(cfg)


def test_research_source_binding_detects_content_change_and_symlink(tmp_path):
    names = (
        "tools/verified_stop_beam_research.py",
        "tests/test_verified_stop_beam_research.py",
    )
    for name in names:
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        p.write_text("first")
    before = research_source_binding(tmp_path)
    p = tmp_path / names[1]
    p.write_text("second")
    assert research_source_binding(tmp_path)["sha256"] != before["sha256"]
    p.unlink()
    p.symlink_to(tmp_path / names[0])
    with pytest.raises(BeamResearchError, match="source_binding_invalid"):
        research_source_binding(tmp_path)


def test_actual_cpp_empty_config_metadata_without_models(base):
    pytest.importorskip("sherpa_onnx")
    from sherpa_onnx.lib import _sherpa_onnx as n

    cfg, _ = research_config(base, 8)
    native_config = n.OnlineRecognizerConfig(
        feat_config=n.FeatureExtractorConfig(sampling_rate=16000, feature_dim=80),
        model_config=n.OnlineModelConfig(
            transducer=n.OnlineTransducerModelConfig(
                encoder=cfg.asr_encoder, decoder=cfg.asr_decoder, joiner=cfg.asr_joiner
            ),
            tokens=cfg.asr_tokens,
            num_threads=2,
            provider_config=n.ProviderConfig(provider="cpu"),
            modeling_unit="cjkchar",
        ),
        endpoint_config=n.EndpointConfig(
            rule1_min_trailing_silence=cfg.asr_rule1_min_trailing_silence,
            rule2_min_trailing_silence=cfg.asr_rule2_min_trailing_silence,
            rule3_min_utterance_length=cfg.asr_rule3_min_utterance_length,
        ),
        enable_endpoint=True,
        decoding_method="modified_beam_search",
        max_active_paths=8,
        hotwords_score=1.5,
    )
    receipt = attest_research_native(NS(config=native_config), cfg)
    assert receipt["actual_native_config"]["max_active_paths"] == 8
