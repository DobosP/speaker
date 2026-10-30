"""Explicit research-only beam4/8 Giga construction; production guard unchanged.

Only an operator-created research config may select this factory. No live
profile, native endpoint authority, hints, repair, or model-selection fallback
is added. Every role is checksum-validated before direct native construction.
"""

from dataclasses import asdict, replace
import hashlib
import json
import math


class BeamResearchError(ValueError):
    """Fixed errors never include hypotheses, paths, or native diagnostics."""


def research_config(base, beam):
    if type(beam) is not int or beam not in (4, 8):
        raise BeamResearchError("beam_research_width_invalid")
    if (
        base.asr_stop_confirmation != "complete_source_v1"
        or base.provider != "cpu"
        or type(base.resolved_asr_threads) is not int
        or base.resolved_asr_threads != 2
        or base.asr_decoding_method != "modified_beam_search"
        or type(base.asr_max_active_paths) is not int
        or base.asr_max_active_paths != 4
        or base.asr_hotwords != ""
    ):
        raise BeamResearchError("beam_research_base_profile_invalid")
    cfg = replace(base, asr_max_active_paths=beam)
    old, new = asdict(base), asdict(cfg)
    delta = {k: {"base": old[k], "research": new[k]} for k in old if old[k] != new[k]}
    if delta != (
        {"asr_max_active_paths": {"base": 4, "research": 8}} if beam == 8 else {}
    ):
        raise BeamResearchError("beam_research_unexpected_config_delta")
    recipe = {
        "name": f"public32_same_source_giga_beam{beam}_research_v1",
        "research_only": True,
        "base_profile": "qwen-sensevoice-cpu-v2",
        "base_profile_max_active_paths": 4,
        "research_max_active_paths": beam,
        "config_delta": delta,
        "provider": "cpu",
        "threads": 2,
        "decoding_method": "modified_beam_search",
        "hotwords_hints_labels_repairs": False,
        "native_endpoint_or_EOF_source_authority": False,
        "production_factory_or_profile_guard_modified": False,
        "effective_research_config_sha256": hashlib.sha256(
            json.dumps(new, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    return cfg, recipe


def _close_enough(actual, expected):
    return (
        type(actual) in (float, int)
        and math.isfinite(actual)
        and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-6)
    )


def attest_research_native(native, cfg):
    c = native.config
    m = c.model_config
    f = c.feat_config
    e = c.endpoint_config
    roles = {
        role: getattr(m.transducer, role) for role in ("encoder", "decoder", "joiner")
    }
    roles["tokens"] = m.tokens
    expected_roles = {
        role: getattr(cfg, "asr_" + role)
        for role in ("encoder", "decoder", "joiner", "tokens")
    }
    if roles != expected_roles:
        raise BeamResearchError("beam_research_native_role_mismatch")
    observed = {
        "provider": m.provider_config.provider,
        "threads": m.num_threads,
        "decoding_method": c.decoding_method,
        "max_active_paths": c.max_active_paths,
        "sample_rate": f.sampling_rate,
        "feature_dim": f.feature_dim,
        "enable_endpoint": c.enable_endpoint,
        "hotwords_file": c.hotwords_file,
        "hotwords_score": c.hotwords_score,
        "modeling_unit": m.modeling_unit,
        "bpe_vocab": m.bpe_vocab,
        "LM_model": c.lm_config.model,
        "rule_fsts": c.rule_fsts,
        "rule_fars": c.rule_fars,
        "reset_encoder": c.reset_encoder,
        "blank_penalty": c.blank_penalty,
        "temperature_scale": c.temperature_scale,
        "low_freq": f.low_freq,
        "high_freq": f.high_freq,
        "dither": f.dither,
        "normalize_samples": f.normalize_samples,
        "snip_edges": f.snip_edges,
        "rule1_min_trailing_silence": e.rule1.min_trailing_silence,
        "rule2_min_trailing_silence": e.rule2.min_trailing_silence,
        "rule3_min_utterance_length": e.rule3.min_utterance_length,
    }
    exact = {
        "provider": "cpu",
        "threads": 2,
        "decoding_method": "modified_beam_search",
        "max_active_paths": cfg.asr_max_active_paths,
        "sample_rate": 16000,
        "feature_dim": 80,
        "enable_endpoint": True,
        "hotwords_file": "",
        "modeling_unit": "cjkchar",
        "bpe_vocab": "",
        "LM_model": "",
        "rule_fsts": "",
        "rule_fars": "",
        "reset_encoder": False,
        "normalize_samples": True,
        "snip_edges": False,
    }
    floats = {
        "hotwords_score": 1.5,
        "blank_penalty": 0.0,
        "temperature_scale": 2.0,
        "low_freq": 20.0,
        "high_freq": -400.0,
        "dither": 0.0,
        "rule1_min_trailing_silence": cfg.asr_rule1_min_trailing_silence,
        "rule2_min_trailing_silence": cfg.asr_rule2_min_trailing_silence,
        "rule3_min_utterance_length": cfg.asr_rule3_min_utterance_length,
    }
    if any(observed[k] != v for k, v in exact.items()) or any(
        not _close_enough(observed[k], v) for k, v in floats.items()
    ):
        raise BeamResearchError("beam_research_native_recipe_mismatch")
    return {
        "actual_native_config": observed,
        "all_four_model_role_paths_match_pins": True,
        "role_path_sha256": hashlib.sha256(
            json.dumps(roles, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "research_only_not_production_profile": True,
        "native_endpoint_enabled_but_not_source_authority": True,
    }


def build_research_giga(cfg, *, constructor=None, pin_validator=None):
    if (
        cfg.asr_stop_confirmation != "complete_source_v1"
        or cfg.provider != "cpu"
        or type(cfg.resolved_asr_threads) is not int
        or cfg.resolved_asr_threads != 2
        or cfg.asr_decoding_method != "modified_beam_search"
        or type(cfg.asr_max_active_paths) is not int
        or cfg.asr_max_active_paths not in (4, 8)
        or cfg.asr_hotwords != ""
    ):
        raise BeamResearchError("beam_research_recipe_invalid")
    if constructor is None and pin_validator is not None:
        raise BeamResearchError("beam_research_test_validator_requires_constructor")
    if pin_validator is None:
        from core.engines._qwen_assets import validate_giga_streaming_paths

        pin_validator = validate_giga_streaming_paths
    roles = {
        role: getattr(cfg, "asr_" + role)
        for role in ("encoder", "decoder", "joiner", "tokens")
    }
    pin_validator(
        roles
    )  # all four exact source roles verified before native construction
    if constructor is None:
        import sherpa_onnx

        constructor = sherpa_onnx.OnlineRecognizer.from_transducer
    native = constructor(
        **roles,
        num_threads=2,
        provider="cpu",
        sample_rate=16000,
        feature_dim=80,
        low_freq=20.0,
        high_freq=-400.0,
        dither=0.0,
        normalize_samples=True,
        snip_edges=False,
        enable_endpoint_detection=True,
        decoding_method="modified_beam_search",
        max_active_paths=cfg.asr_max_active_paths,
        rule1_min_trailing_silence=cfg.asr_rule1_min_trailing_silence,
        rule2_min_trailing_silence=cfg.asr_rule2_min_trailing_silence,
        rule3_min_utterance_length=cfg.asr_rule3_min_utterance_length,
        hotwords_file="",
        hotwords_score=1.5,
        blank_penalty=0.0,
        temperature_scale=2.0,
        lm="",
        model_type="",
        modeling_unit="cjkchar",
        bpe_vocab="",
        rule_fsts="",
        rule_fars="",
        reset_encoder=False,
        debug=False,
        hr_dict_dir="",
        hr_rule_fsts="",
        hr_lexicon="",
        lodr_fst="",
        lodr_scale=0.0,
    )
    if native is None:
        raise BeamResearchError("beam_research_native_missing")
    attest_research_native(native, cfg)
    return native


def research_source_binding(root):
    from pathlib import Path

    root = Path(root).resolve(strict=True)
    rows = {}
    for name in (
        "tools/verified_stop_beam_research.py",
        "tests/test_verified_stop_beam_research.py",
    ):
        path = root / name
        if (
            path.resolve(strict=True) != path
            or not path.is_file()
            or path.stat().st_size > 1024**2
        ):
            raise BeamResearchError("beam_research_source_binding_invalid")
        rows[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "files": rows,
        "sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
