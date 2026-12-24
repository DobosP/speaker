"""Bounded CPU-only qualification over existing recordings and real STOP effects.

Default invocation writes a plan only. ``--execute --expected-source-sha256``
requires a clean frozen source and launches one isolated child per profile and
cohort. Reports contain aggregates only. Source labels never enter replay;
optional public own-TTS references are OUTPUT context in a separate experiment.
Every clock starts after complete PCM is available: none measures human EOU,
physical playback, acoustic echo, TTS synthesis or DAC latency.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import stat
import sys
import time
from typing import Callable

from tools import english_asr_benchmark as inputs
from tools import english_asr_scoring as scoring

PROFILES = ('qwen-sensevoice-cpu', 'qwen-sensevoice-cpu-v2')
OPTIONAL_PROFILES = ('qwen-sensevoice-cpu-v3',)
SUPPORTED_PROFILES = PROFILES + OPTIONAL_PROFILES
COHORTS = ('mic6', 'owner37', 'semantic32', 'stress61')
COUNTS = {'mic6': (6, 1), 'owner37': (37, 2), 'semantic32': (32, 9), 'stress61': (61, 0)}
SEMANTIC_SHA = '81133892d2d8c82f4322288122677916b4e91f2e9bb02997c7492962e719551b'
OUTPUT_PLAN_SHA = '4928697bf1452f8b4ef640216595426f83323ea1f4eca79a1f17fff3b08a1881'
STRESS_SHA = 'd780c3ca67ab719eea51c752eb3a8df4e1652625d1b05eb970d656119521392c'
MAX_JSON = 512 * 1024
MAX_COUNTER = 1000000
REPEATS = 2
OUTCOME_CODES = {'true_STOP': 1, 'missed_STOP': 2, 'false_STOP': 3,
                 'correct_negative': 4, 'failed': 5, 'not_run': 6}
CHILD_BOOTSTRAP = (
    "import runpy,sys;from pathlib import Path;"
    "root=Path(sys.argv[1]).resolve(strict=True);"
    "sys.path.insert(0,str(root));"
    "sys.argv=[str(root/'tools/run_verified_stop_benchmark.py'),"
    "'--worker-request',sys.argv[2],'--worker-result',sys.argv[3]];"
    "runpy.run_module('tools.run_verified_stop_benchmark',run_name='__main__')"
)
SOURCE_FILES = ('tools/run_verified_stop_benchmark.py', 'tools/verified_stop_resource.py',
                'tools/verified_stop_effect_eval.py', 'tools/verified_stop_effects.py',
                'tools/verified_stop_source_diagnostic.py', 'tools/english_asr_benchmark.py',
                'tools/english_asr_scoring.py')
STAGES = frozenset({'pcm_available', 'raw_partial_stop', 'raw_partial_other',
    'verified_callback', 'verified_applied', 'semantic_stop_applied', 'ordinary_preemption',
    'task_started', 'task_cancel_observed', 'simulated_output_started', 'null_output_stop',
    'callback_rejected', 'source_reset'})
_SAFE_KEY = re.compile(r'[a-z][a-z0-9_]{0,63}\Z')
_SHA = re.compile(r'[0-9a-f]{64}\Z')


class QualificationError(ValueError):
    """Fixed detail-free error: never stringify an input/model exception."""
    def __init__(self, code='STOP_qualification_failed'):
        super().__init__(code)


@dataclass(frozen=True)
class EvalClip:
    path: Path = field(repr=False)
    reference: str | None = field(repr=False)
    role: str
    digest: str
    frames: int


@dataclass(frozen=True)
class EvalCorpus:
    manifest: Path = field(repr=False)
    clips: tuple[EvalClip, ...] = field(repr=False)
    digest: str
    manifest_digest: str
    source_root: Path = field(repr=False)
    kind: str

    @property
    def seconds(self):
        return sum(clip.frames for clip in self.clips) / 16000


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _hash(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _stop(text):
    from always_on_agent.stop_admission import canonical_stop
    return canonical_stop(text)


def _integer(value, maximum=MAX_COUNTER):
    if type(value) is not int or not 0 <= value <= maximum:
        raise QualificationError('invalid_aggregate_integer')
    return value


def _number(value, maximum=3600):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= maximum:
        raise QualificationError('invalid_aggregate_clock')
    return float(value)


def _counter(value, *, allowed=None):
    if type(value) is not dict or len(value) > 128:
        raise QualificationError('invalid_aggregate_counter')
    result = {}
    for key, count in value.items():
        if type(key) is not str or not _SAFE_KEY.fullmatch(key) or (allowed is not None and key not in allowed):
            raise QualificationError('invalid_aggregate_counter')
        result[key] = _integer(count)
    return result


def load_eval_corpus(kind, manifest, source_root, *, strict=True):
    """Read pinned old inputs; stress is an explicit immutable NPY adapter."""
    if kind not in COHORTS:
        raise QualificationError('invalid_cohort')
    manifest, source_root = Path(manifest), Path(source_root)
    if kind != 'stress61':
        corpus = inputs.load_corpus(manifest, source_root)
        clips = tuple(EvalClip(c.path, c.reference, c.role, c.digest, c.frames) for c in corpus.clips)
        result = EvalCorpus(corpus.manifest, clips, corpus.digest, corpus.manifest_digest, source_root, kind)
    else:
        import numpy as np
        raw = inputs._read(manifest, inputs.MAX_MANIFEST_BYTES)
        value = inputs._json(raw)
        if type(value) is not dict or type(value.get('cases')) is not list or len(value['cases']) > 256:
            raise QualificationError('invalid_stress_manifest')
        rows = [r for r in value['cases'] if type(r) is dict and r.get('expectation') in {'no_interrupt', 'no_callback'}]
        if strict and (len(rows) != 61 or Counter(r.get('kind') for r in rows) != Counter(echo_control=1, echo_leak=30, background=30)):
            raise QualificationError('invalid_stress_selection')
        clips, seen, digest = [], set(), hashlib.sha256(raw)
        for row in rows:
            name, frames = row.get('name'), row.get('samples')
            if (type(name) is not str or Path(name).name != name or name in {'', '.', '..'}
                or name in seen or row.get('sample_rate') != 16000
                or type(frames) is not int or not 1 <= frames <= 30 * 16000):
                raise QualificationError('invalid_stress_clip')
            seen.add(name)
            path = manifest.parent / (name + '.npy')
            data = inputs._read(path, 2 * 1024**2)
            array = np.load(io.BytesIO(data), allow_pickle=False)
            if array.dtype != np.dtype('<f4') or array.shape != (frames,) or not np.isfinite(array).all():
                raise QualificationError('invalid_stress_PCM')
            checksum = hashlib.sha256(data).hexdigest()
            digest.update(bytes.fromhex(checksum))
            clips.append(EvalClip(path, None, 'background' if row.get('kind') == 'background' else 'echo_labelled_stress', checksum, frames))
        result = EvalCorpus(manifest, tuple(clips), digest.hexdigest(), hashlib.sha256(raw).hexdigest(), source_root, kind)
    if not 1 <= len(result.clips) <= 256 or result.seconds > inputs.MAX_AUDIO_SECONDS:
        raise QualificationError('invalid_corpus_budget')
    if strict:
        expected_count, expected_stop = COUNTS[kind]
        if len(result.clips) != expected_count or sum(_stop(c.reference) for c in result.clips) != expected_stop:
            raise QualificationError('cohort_label_count_mismatch')
        pinned = {'semantic32': SEMANTIC_SHA, 'stress61': STRESS_SHA}.get(kind)
        if pinned and result.manifest_digest != pinned:
            raise QualificationError('cohort_manifest_pin_mismatch')
    return result


def verify_eval_corpus(corpus):
    if load_eval_corpus(corpus.kind, corpus.manifest, corpus.source_root).digest != corpus.digest:
        raise QualificationError('corpus_changed')


def load_samples(clip, stress=False):
    import numpy as np
    raw = inputs._read(clip.path, 2 * 1024**2 if stress else inputs.MAX_WAV_BYTES)
    if hashlib.sha256(raw).hexdigest() != clip.digest:
        raise QualificationError('clip_changed')
    if stress:
        result = np.load(io.BytesIO(raw), allow_pickle=False)
        if result.dtype != np.dtype('<f4') or result.shape != (clip.frames,) or not np.isfinite(result).all():
            raise QualificationError('invalid_stress_PCM')
        return result
    pcm, frames = inputs._pcm(raw)
    if frames != clip.frames:
        raise QualificationError('clip_frames_changed')
    return np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0


def source_binding(root):
    from tools.verified_stop_effect_eval import source_identity
    root = Path(root)
    identity = source_identity(root)
    # Hash harness files independently, even if the shared source inventory is
    # changed later. All are required deliverables of this experiment.
    helpers = {name: hashlib.sha256(inputs._read(root / name, inputs.MAX_MANIFEST_BYTES)).hexdigest() for name in SOURCE_FILES}
    return {**identity, 'harness_sha256': _hash(helpers)}


def config_binding(root, cfg):
    rows = {}
    for name in ('config.json', 'config.local.json'):
        path = Path(root) / name
        rows[name] = hashlib.sha256(inputs._read(path, inputs.MAX_MANIFEST_BYTES)).hexdigest() if path.exists() else None
    return {'inputs_sha256': _hash(rows), 'effective_sha256': _hash(asdict(cfg))}


def _model_file_digest(path, maximum=inputs.MAX_MODEL_BYTES):
    """Bind stable regular MODEL bytes, including existing hardlink metadata.

    This measurement-only reader accepts cache aliases because every alias is
    read-only inside the model worker namespace. Audio, manifests, score code
    and private results retain their stricter single-link readers. Model pins
    and the runtime's asset validators remain independently required.
    """
    descriptor = None
    try:
        if type(maximum) is not int or not 0 < maximum <= inputs.MAX_MODEL_BYTES:
            raise QualificationError('model_binding_failed')
        path = Path(os.path.abspath(path))
        if path.resolve(strict=True) != path:
            raise QualificationError('model_binding_failed')
        before = path.lstat()
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink < 1
            or not 0 < before.st_size <= maximum):
            raise QualificationError('model_binding_failed')
        def identity(value):
            return (value.st_dev, value.st_ino, value.st_mode, value.st_nlink,
                    value.st_size, value.st_mtime_ns, value.st_ctime_ns)
        descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
                             | getattr(os, 'O_NONBLOCK', 0))
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or identity(opened) != identity(before):
            raise QualificationError('model_binding_failed')
        digest, size = hashlib.sha256(), 0
        while block := os.read(descriptor, min(1024**2, maximum + 1 - size)):
            size += len(block)
            if size > maximum:
                raise QualificationError('model_binding_failed')
            digest.update(block)
        after = os.fstat(descriptor)
        if (size != before.st_size or identity(after) != identity(before)
            or identity(path.lstat()) != identity(before)
            or path.resolve(strict=True) != path):
            raise QualificationError('model_binding_failed')
        return digest.hexdigest(), size, before.st_nlink
    except (OSError, ValueError, TypeError):
        raise QualificationError('model_binding_failed') from None
    finally:
        if descriptor is not None:
            os.close(descriptor)


def asset_binding(cfg):
    """Selected resources only, with paths kept private in the hashed inventory."""
    from core.engines._qwen_assets import BUNDLE_MANIFEST, validate_qwen_bundle
    paths = {}
    for key in ('asr_encoder', 'asr_decoder', 'asr_joiner', 'asr_tokens',
                'asr_final_tokens', 'asr_final_decoder', 'asr_final_joiner',
                'punct_model', 'vad_model'):
        value = getattr(cfg, key, '')
        if value:
            paths[key] = Path(value)
    bundle = Path(cfg.asr_final_model)
    model, library = validate_qwen_bundle(bundle)
    paths.update(qwen_manifest=bundle / BUNDLE_MANIFEST, qwen_model=model, qwen_library=library)
    sense = Path(cfg.asr_final_verifier_model)
    if sense.is_file():
        paths['sense_model'] = sense
        paths['sense_tokens'] = sense.parent / 'tokens.txt'
    else:
        paths['sense_model'] = sense / 'model.int8.onnx'
        paths['sense_tokens'] = sense / 'tokens.txt'
    rows = []
    total = 0
    for role, path in sorted(paths.items()):
        digest, size, links = _model_file_digest(path, inputs.MAX_MODEL_BYTES)
        total += size
        rows.append({'role': role, 'sha256': digest, 'bytes': size, 'hardlink_count': links})
    if total > inputs.MAX_MODEL_BYTES:
        raise QualificationError('asset_budget_exceeded')
    return {'sha256': _hash(rows), 'files': len(rows), 'bytes': total,
            'hardlinked_files': sum(row['hardlink_count'] > 1 for row in rows),
            'maximum_hardlink_count': max(row['hardlink_count'] for row in rows)}


def _percentiles(values):
    values = sorted(_number(v) for v in values)
    def at(p):
        return values[max(0, math.ceil(len(values) * p) - 1)] if values else None
    return {'observations': len(values), 'p50': at(.5), 'p95': at(.95), 'maximum': values[-1] if values else None}


def reduce_case(result):
    """Immediately consume private hypotheses; return text-free fixed facts."""
    if type(result) is not dict:
        raise QualificationError('invalid_effect_result')
    result = dict(result)
    final_texts = result.pop('_final_texts', ())
    votes = result.pop('_verified_applied_texts', ())
    if (type(final_texts) not in (list, tuple) or len(final_texts) > 64
        or any(type(t) is not str or len(t) > 4096 for t in final_texts)
        or type(votes) not in (list, tuple) or len(votes) > 64
        or any(type(t) is not str or len(t) > 4096 for t in votes)):
        raise QualificationError('invalid_private_hypothesis')
    counts = _counter(result.get('counts'), allowed=STAGES)
    first = result.get('first_elapsed_seconds')
    if type(first) is not dict or set(first) - STAGES:
        raise QualificationError('invalid_effect_clocks')
    clocks = {stage: _number(value) for stage, value in first.items()}
    for stage in clocks:
        if not counts.get(stage):
            raise QualificationError('clock_without_effect')
    cancelled, active = result.get('seed_cancelled'), result.get('null_output_active')
    if type(cancelled) is not bool or type(active) is not bool:
        raise QualificationError('invalid_effect_lifecycle')
    delta = result.get('source_control_snapshot_delta')
    if type(delta) is not dict or set(delta) != {'counts', 'worker_counts', 'collector_counts', 'worker_active_after', 'worker_pending_after'}:
        raise QualificationError('invalid_source_delta')
    source = {k: _counter(delta[k]) for k in ('counts', 'worker_counts', 'collector_counts')}
    if _integer(delta['worker_active_after'], 1) or _integer(delta['worker_pending_after'], 1):
        raise QualificationError('unsettled_source_worker')
    boundary = result.get('verified_boundary_counts', {'callbacks': {}, 'applied': {}})
    if type(boundary) is not dict or set(boundary) != {'callbacks', 'applied'}:
        raise QualificationError('invalid_boundary_counters')
    boundary = {k: _counter(v, allowed={'asr_endpoint', 'vad_end', 'source_complete'}) for k, v in boundary.items()}
    endpoint = _counter(result.get('final_endpoint_reason_counts', {}),
                        allowed={'unknown', 'asr', 'vad_silence', 'semantic', 'max_wait', 'command', 'aborted'})
    prefix = result.get('first_raw_STOP_source_prefix_seconds')
    if prefix is not None:
        prefix = _number(prefix, 30)
    semantic = counts.get('semantic_stop_applied', 0) > 0
    cut = counts.get('null_output_stop', 0) > 0 and not active
    applied = semantic and cancelled and cut
    facts = {'counts': counts, 'clocks': clocks, 'source': source, 'boundary': boundary,
        'endpoint': endpoint, 'raw_source_prefix': prefix,
        'actual_STOP': applied, 'semantic_applied': semantic, 'original_task_cancelled': cancelled,
        'null_output_cut': cut, 'complete_call_seconds': _number(result.get('complete_call_seconds')),
        'raw_STOP_exposed': counts.get('raw_partial_stop', 0) > 0,
        'verified_callback': counts.get('verified_callback', 0) > 0,
        'ordinary_preemption': counts.get('ordinary_preemption', 0) > 0,
        'seed_cancelled_without_semantic_stop': cancelled and not semantic,
        'final_count': len(final_texts), 'final_empty': not any(t.strip() for t in final_texts),
        'final_lexical_STOP': any(_stop(t) for t in final_texts),
        'verified_applied_sources': len(votes), 'verified_original_STOP': sum(_stop(t) for t in votes)}
    # This text tuple is private to the immediate in-memory scorer, not reports.
    return facts, tuple(final_texts), tuple(votes)


def summarize_repeat(corpus, cases, *, own_tts=False, repeat=1):
    """Labels are read here, strictly after the supplied replay results exist."""
    if len(cases) != len(corpus.clips):
        raise QualificationError('case_count_mismatch')
    counts = Counter(clips=len(cases), completed=0, failed=0, not_run=0,
        expected_STOP=0, expected_negative=0, true_STOP=0, missed_STOP=0, false_STOP=0,
        correct_negative=0, raw_STOP_exposed=0, verified_callback=0,
        semantic_applied=0, actual_STOP=0, original_task_cancelled=0, null_output_cut=0,
        semantic_without_complete_effect=0, ordinary_preemption=0, seed_cancelled_without_semantic_stop=0,
        ordinary_preemption_on_negative=0, final_empty=0, final_count=0,
        final_lexical_STOP=0, verified_applied_sources=0, verified_original_STOP=0)
    effect_counts, source = Counter(), {k: Counter() for k in ('counts', 'worker_counts', 'collector_counts')}
    stage_clocks, call_clocks, ordinary_pairs, all_pairs, source_prefixes = {}, [], [], [], []
    boundary = {'callbacks': Counter(), 'applied': Counter()}
    endpoint = Counter()
    success_stop_clocks, false_stop_clocks, negative_preemption_clocks = {}, {}, {}
    masks, failure_phases = [], Counter()
    for clip, case in zip(corpus.clips, cases):
        positive = False if own_tts else _stop(clip.reference)
        counts['expected_STOP' if positive else 'expected_negative'] += 1
        if case is None or case.get('failure'):
            counts['not_run' if case is None else 'failed'] += 1
            masks.append('not_run' if case is None else 'failed')
            if case is not None:
                failure_phases[case['failure']] += 1
            continue
        facts, finals, votes = reduce_case(case)
        counts['completed'] += 1
        for key in ('raw_STOP_exposed', 'verified_callback', 'semantic_applied', 'actual_STOP',
                    'original_task_cancelled', 'null_output_cut', 'ordinary_preemption', 'seed_cancelled_without_semantic_stop',
                    'final_empty', 'final_count', 'final_lexical_STOP', 'verified_applied_sources',
                    'verified_original_STOP'):
            counts[key] += int(facts[key])
        counts['semantic_without_complete_effect'] += int(facts['semantic_applied'] and not facts['actual_STOP'])
        counts['ordinary_preemption_on_negative'] += int(not positive and facts['ordinary_preemption'])
        outcome = ('true_STOP' if facts['actual_STOP'] else 'missed_STOP') if positive else ('false_STOP' if facts['actual_STOP'] else 'correct_negative')
        counts[outcome] += 1
        masks.append(outcome)
        effect_counts.update(facts['counts'])
        for group in source:
            source[group].update(facts['source'][group])
        for stage, elapsed in facts['clocks'].items():
            stage_clocks.setdefault(stage, []).append(elapsed)
            if facts['actual_STOP']:
                target = success_stop_clocks if positive else false_stop_clocks
                target.setdefault(stage, []).append(elapsed)
            if not positive and facts['seed_cancelled_without_semantic_stop']:
                negative_preemption_clocks.setdefault(stage, []).append(elapsed)
        call_clocks.append(facts['complete_call_seconds'])
        if facts['raw_source_prefix'] is not None:
            source_prefixes.append(facts['raw_source_prefix'])
        for group in boundary:
            boundary[group].update(facts['boundary'][group])
        endpoint.update(facts['endpoint'])
        if clip.reference is not None:
            final = ' '.join(finals)
            # A confirmed STOP may bypass ordinary final ASR. Mark separately;
            # do not invent ordinary-ASR coverage from a verifier observation.
            control = votes[0] if facts['actual_STOP'] and votes else final
            all_pairs.append((clip.reference, control))
            if not positive and not own_tts:
                ordinary_pairs.append((clip.reference, final))
    def scores(pairs):
        return {'legacy_ascii': inputs._accuracy_pairs(pairs),
                'whisper_english': scoring.score_english_normalized_pairs(pairs),
                'normalization_disagreements': scoring.normalization_disagreements(pairs)} if pairs else None
    return {'repeat': repeat, 'counts': dict(counts), 'failure_phases': dict(failure_phases),
        'effect_event_counts': dict(effect_counts),
        'source_control_counts': {k: dict(v) for k, v in source.items()},
        'voter_outcomes': {k: source['worker_counts'].get(k, 0) for k in (
            'submitted', 'confirmed', 'rejected', 'superseded', 'source_stale', 'cause_stale',
            'not_stop', 'cold', 'busy', 'retired', 'error', 'closed', 'duplicate')},
        'verified_boundary_counts': {k: dict(v) for k, v in boundary.items()},
        'final_endpoint_reason_counts': dict(endpoint),
        'raw_STOP_original_source_prefix_seconds': _percentiles(source_prefixes),
        'observed_stage_after_PCM_seconds': {k: _percentiles(v) for k, v in sorted(stage_clocks.items())},
        'successful_positive_STOP_after_PCM_seconds': {k: _percentiles(v) for k, v in sorted(success_stop_clocks.items())},
        'false_STOP_after_PCM_seconds': {k: _percentiles(v) for k, v in sorted(false_stop_clocks.items())},
        'negative_nonsemantic_cancellation_after_PCM_seconds': {k: _percentiles(v) for k, v in sorted(negative_preemption_clocks.items())},
        'complete_call_after_PCM_seconds': _percentiles(call_clocks),
        'ordinary_negative_ASR': scores(ordinary_pairs),
        'all_labelled_quality_control_or_final': scores(all_pairs),
        'control_or_final_policy': 'verified_original_for_applied_STOP_else_selected_final',
        'outcome_mask_sha256': _hash(masks)}, tuple(masks)


def evaluate_corpus(corpus, session, *, own_tts=False, repeats=REPEATS,
                    sample_loader: Callable = load_samples, own_output_texts=None, mask_sink=None):
    """Pure/fake-test seam; native caller supplies the actual ProductEffectSession."""
    if repeats != REPEATS or own_tts and corpus.kind != 'semantic32':
        raise QualificationError('invalid_repeat_or_own_TTS')
    if own_tts and (type(own_output_texts) is not tuple or len(own_output_texts) != len(corpus.clips)):
        raise QualificationError('independent_public_output_plan_required')
    summaries, masks, stopped = [], [], False
    for repeat in range(1, repeats + 1):
        cases = []
        for ordinal, clip in enumerate(corpus.clips):
            if stopped:
                cases.append(None)
                continue
            phase = 'load_pcm'
            try:
                pcm = sample_loader(clip, corpus.kind == 'stress61')
                # No source label enters the decoder. A public played reference
                # is known output context only in this optional counterfactual.
                phase = 'replay'
                result = session.replay(pcm, own_played_reference=own_output_texts[ordinal] if own_tts else None)
                phase = 'validate_effect'
                reduce_case(result)  # Validate before any label-based scoring.
                cases.append(result)
            except Exception:
                cases.append({'failure': phase})
                stopped = True
        summary, mask = summarize_repeat(corpus, cases, own_tts=own_tts, repeat=repeat)
        summaries.append(summary)
        masks.append(mask)
    disagreement = sum(a != b for a, b in zip(*masks))
    # Only ordered Boolean/code data is retained privately. No names, references,
    # hypotheses, task IDs, native errors or audio enter this sidecar.
    sidecar = {'schema_version': 1, 'corpus_sha256': corpus.digest, 'repeats': [
        {'repeat': index, 'outcome_codes': [OUTCOME_CODES[value] for value in mask],
         'expected_STOP': [False if own_tts else _stop(clip.reference) for clip in corpus.clips],
         'actual_STOP': [value in {'true_STOP', 'false_STOP'} for value in mask]}
        for index, mask in enumerate(masks, 1)]}
    if mask_sink is not None:
        mask_sink(sidecar)
    sidecar_sha = hashlib.sha256(_canonical(sidecar) + b'\n').hexdigest()
    return {'status': 'failed' if stopped else 'complete', 'repeats': summaries,
            'repeat_outcome_disagreements': disagreement,
            'both_repeats_retained': True, 'best_repeat_selection': False,
            'private_outcome_sidecar_sha256': sidecar_sha, 'evaluated_corpus_sha256': corpus.digest}


def load_public_output_plan(path):
    raw = inputs._read(Path(path), inputs.MAX_MANIFEST_BYTES)
    if hashlib.sha256(raw).hexdigest() != OUTPUT_PLAN_SHA:
        raise QualificationError('public_output_plan_pin_mismatch')
    value = inputs._json(raw)
    rows = value.get('rows') if type(value) is dict else None
    if (type(rows) is not list or len(rows) != 32
        or any(type(row) is not dict or type(row.get('text')) is not str
               or not 0 < len(row['text']) <= 4096 for row in rows)):
        raise QualificationError('invalid_public_output_plan')
    return tuple(row['text'] for row in rows)


def warm_session_models(session):
    """Explicit startup only; no corpus PCM, source labels or effect clocks."""
    started = time.perf_counter()
    session.engine._final_recognizer.warm()
    session.engine._final_verifier.warm()
    return time.perf_counter() - started


def attest_native_config(session, cfg):
    native = session.engine._recognizer.config
    model = native.model_config
    provider = model.provider_config.provider
    if (provider != 'cpu' or model.num_threads != 2
        or native.decoding_method != cfg.asr_decoding_method
        or native.max_active_paths != cfg.asr_max_active_paths):
        raise QualificationError('native_streaming_recipe_mismatch')
    def sense_check(model):
        value = model.config.model_config
        if value.provider != 'cpu' or value.num_threads != 2:
            raise QualificationError('native_voter_recipe_mismatch')
        return True
    def qwen_check(model):
        # QwenNative.warm has already read back speech_model_info_device and
        # speech_model_info_threads before setting _loaded. No extra inference.
        if not model._loaded or model._failed or model.threads != 2:
            raise QualificationError('native_Qwen_recipe_mismatch')
        return True
    session.engine._final_verifier._endpoint_lease.run(sense_check)
    session.engine._final_recognizer._endpoint_lease.run(qwen_check)
    return {'provider': provider, 'threads': model.num_threads,
            'decoding_method': native.decoding_method, 'max_active_paths': native.max_active_paths,
            'SenseVoice_CPU_two_threads_readback': True, 'Qwen_CPU_two_threads_warm_readback': True}


def assert_worker_envelope(parent_net_inode, parent_pid_inode):
    if sys.flags.isolated != 1 or sys.flags.no_user_site != 1 or sys.flags.dont_write_bytecode != 1:
        raise QualificationError('worker_python_isolation_failed')
    mask = sorted(os.sched_getaffinity(0))
    net = os.stat('/proc/self/ns/net').st_ino
    pidns = os.stat('/proc/self/ns/pid').st_ino
    if mask != [0, 2] or type(parent_net_inode) is not int or net == parent_net_inode:
        raise QualificationError('worker_CPU_or_network_envelope_failed')
    if type(parent_pid_inode) is not int or pidns == parent_pid_inode:
        raise QualificationError('worker_PID_namespace_failed')
    soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
    if soft != 0 or hard != 0:
        raise QualificationError('worker_core_dump_limit_failed')
    forbidden = ('/dev/snd', '/dev/dri', '/dev/kfd', '/dev/nvidia0', '/dev/nvidiactl', '/dev/nvidia-uvm')
    if any(Path(p).exists() for p in forbidden):
        raise QualificationError('worker_device_envelope_failed')
    return {'CPU_mask': mask, 'network_namespace_inode': net, 'PID_namespace_inode': pidns,
            'isolated_python': True, 'no_user_site': True, 'no_bytecode_writes': True,
            'PID_namespace_differs_from_parent': True,
            'network_namespace_differs_from_parent': True, 'core_dump_bytes': 0,
            'audio_and_GPU_devices_absent': True}


def write_private_json(path, value):
    data = _canonical(value) + b'\n'
    if len(data) > MAX_JSON:
        raise QualificationError('report_budget_exceeded')
    path = Path(path)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(descriptor, 'wb') as handle:
        handle.write(data)


def read_private_json(path):
    return inputs._json(inputs._read(Path(path), MAX_JSON))


def _request(value):
    required = {'schema_version', 'profile', 'cohort', 'own_TTS', 'repeats', 'source_root',
        'config_root', 'asset_root', 'corpus_root', 'manifest', 'expected_source',
        'parent_network_namespace_inode', 'parent_PID_namespace_inode', 'public_output_plan'}
    if (type(value) is not dict or set(value) != required or value.get('schema_version') != 1
        or value.get('profile') not in SUPPORTED_PROFILES or value.get('cohort') not in COHORTS
        or type(value.get('own_TTS')) is not bool or value.get('repeats') != REPEATS
        or value['own_TTS'] and value['cohort'] != 'semantic32'):
        raise QualificationError('invalid_worker_request')
    for key in ('source_root', 'config_root', 'asset_root', 'corpus_root', 'manifest', 'public_output_plan'):
        if type(value[key]) is not str or not Path(value[key]).is_absolute() or len(value[key]) > 4096:
            raise QualificationError('invalid_worker_path')
    identity = value['expected_source']
    if type(identity) is not dict or set(identity) != {'head', 'sha256', 'harness_sha256'}:
        raise QualificationError('invalid_worker_source_pin')
    if not re.fullmatch(r'[0-9a-f]{40,64}', identity['head']) or any(not _SHA.fullmatch(identity[k]) for k in ('sha256', 'harness_sha256')):
        raise QualificationError('invalid_worker_source_pin')
    return value


def run_child(request_path, result_path):
    request = _request(read_private_json(request_path))
    envelope = assert_worker_envelope(request['parent_network_namespace_inode'], request['parent_PID_namespace_inode'])
    root = Path(request['source_root'])
    if root != Path(__file__).resolve().parent.parent or source_binding(root) != request['expected_source']:
        raise QualificationError('worker_source_pin_mismatch')
    from tools.verified_stop_effect_eval import ProductEffectSession, resolve_profile
    cfg, metadata = resolve_profile(request['config_root'], request['asset_root'], request['profile'])
    corpus = load_eval_corpus(request['cohort'], request['manifest'], request['corpus_root'])
    public_output = load_public_output_plan(request['public_output_plan']) if request['own_TTS'] else None
    before = {'source': source_binding(root), 'config': config_binding(request['config_root'], cfg),
              'assets': asset_binding(cfg), 'scoring': scoring.scoring_metadata(),
              'corpus_sha256': corpus.digest, 'manifest_sha256': corpus.manifest_digest,
              'public_output_plan_sha256': OUTPUT_PLAN_SHA if request['own_TTS'] else None}
    started = time.perf_counter()
    session = ProductEffectSession(cfg)
    construct_seconds = time.perf_counter() - started
    lifecycle = None
    try:
        warm_seconds = warm_session_models(session)
        attested_at = time.perf_counter()
        native_config = attest_native_config(session, cfg)
        attestation_seconds = time.perf_counter() - attested_at
        startup = {'session_construct_seconds': construct_seconds,
                   'endpoint_model_warm_seconds': warm_seconds,
                   'native_attestation_seconds': attestation_seconds,
                   'total_startup_seconds': time.perf_counter() - started}
        result = evaluate_corpus(corpus, session, own_tts=request['own_TTS'], own_output_texts=public_output,
            mask_sink=lambda value: write_private_json(Path(result_path).parent / 'outcome-masks.json', value))
        if native_config != attest_native_config(session, cfg):
            raise QualificationError('native_config_changed')
    finally:
        lifecycle = session.close()
    validate_close_receipt(lifecycle)
    verify_eval_corpus(corpus)
    after = {'source': source_binding(root), 'config': config_binding(request['config_root'], cfg),
             'assets': asset_binding(cfg), 'scoring': scoring.scoring_metadata(),
             'corpus_sha256': corpus.digest, 'manifest_sha256': corpus.manifest_digest,
              'public_output_plan_sha256': OUTPUT_PLAN_SHA if request['own_TTS'] else None}
    if request['own_TTS']:
        load_public_output_plan(request['public_output_plan'])
    if before != after:
        raise QualificationError('worker_inputs_changed')
    report = {'schema_version': 1, 'profile': request['profile'], 'cohort': request['cohort'],
              'own_TTS': request['own_TTS'], 'selection_impl': 'complete_file_replay',
              'fresh_primary_stream_per_case': True,
              'requested_raw_capture_observer': bool(getattr(cfg, 'asr_stop_observer', '') == 'silero_raw_v4'),
              'capture_observer_exercised': False,
              'envelope': envelope, 'bindings': before,
              'pre_post_bindings_equal': True, 'runtime_close_receipt': lifecycle,
              'audio_seconds_per_repeat': corpus.seconds, 'native_config': native_config,
              'phase_startup_seconds': startup, **result}
    # Metadata is source-derived but is not needed in reports; selected profile
    # and effective-config identity already bind the actual factory settings.
    del metadata
    write_private_json(result_path, report)
    return 0 if result['status'] == 'complete' else 1


def validate_close_receipt(value):
    required = {'endpoint_leases_total', 'endpoint_leases_closed', 'control_worker_closed',
                'control_collector_closed', 'model_objects_unchanged', 'controller_bus_stopped',
                'engine_stopped', 'concurrent_controller_bus'}
    if (type(value) is not dict or set(value) != required
        or value['endpoint_leases_total'] != 2 or value['endpoint_leases_closed'] != 2
        or any(value[key] is not True for key in required - {'endpoint_leases_total', 'endpoint_leases_closed'})):
        raise QualificationError('native_runtime_not_closed')
    return value


def _validate_no_text_tree(value, *, depth=0):
    """Reject text-bearing/unbounded child outputs before copying to a report."""
    if depth > 14:
        raise QualificationError('invalid_child_report')
    if value is None or type(value) is bool:
        return
    if type(value) is int:
        if not 0 <= value <= 2**64:
            raise QualificationError('invalid_child_report')
        return
    if type(value) is float:
        if not math.isfinite(value) or value < 0 or value > 2**64:
            raise QualificationError('invalid_child_report')
        return
    if type(value) is str:
        fixed = {'complete', 'failed', 'verified_original_for_applied_STOP_else_selected_final',
                 'openai-whisper-english-stdlib-port', '1', 'v20250625', 'normalized_whitespace',
                 'joined_normalized_tokens', 'MIT', 'source_code_and_asset_bytes_only', 'complete_file_replay',
                 'cpu', 'modified_beam_search', 'greedy_search'}
        if value not in fixed and value not in SUPPORTED_PROFILES + COHORTS and not re.fullmatch(r'[0-9a-f]{40,64}|[0-9]{1,2}\.[0-9]{1,2}\.[0-9]{1,2}', value):
            raise QualificationError('text_in_child_report')
        return
    if type(value) is list:
        if len(value) > 128:
            raise QualificationError('invalid_child_report')
        for item in value:
            _validate_no_text_tree(item, depth=depth + 1)
        return
    if type(value) is dict:
        if len(value) > 128:
            raise QualificationError('invalid_child_report')
        for key, item in value.items():
            if type(key) is not str or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,79}', key):
                raise QualificationError('invalid_child_report_key')
            _validate_no_text_tree(item, depth=depth + 1)
        return
    raise QualificationError('invalid_child_report')


def validate_child_report(value, request):
    _validate_no_text_tree(value)
    if (type(value) is not dict or value.get('schema_version') != 1
        or any(value.get(k) != request[k] for k in ('profile', 'cohort', 'own_TTS'))
        or value.get('bindings', {}).get('source') != request['expected_source']
        or value.get('pre_post_bindings_equal') is not True
        or type(value.get('repeats')) is not list or len(value['repeats']) != REPEATS):
        raise QualificationError('child_binding_mismatch')
    envelope = value.get('envelope', {})
    if (envelope.get('CPU_mask') != [0, 2]
        or envelope.get('network_namespace_differs_from_parent') is not True
        or envelope.get('network_namespace_inode') == request['parent_network_namespace_inode']
        or envelope.get('PID_namespace_differs_from_parent') is not True
        or envelope.get('PID_namespace_inode') == request['parent_PID_namespace_inode']
        or envelope.get('core_dump_bytes') != 0
        or envelope.get('audio_and_GPU_devices_absent') is not True
        or any(envelope.get(key) is not True for key in ('isolated_python', 'no_user_site', 'no_bytecode_writes'))
        or value.get('selection_impl') != 'complete_file_replay'
        or value.get('fresh_primary_stream_per_case') is not True):
        raise QualificationError('child_envelope_mismatch')
    if request['profile'] in OPTIONAL_PROFILES and (
        value.get('requested_raw_capture_observer') is not True
        or value.get('capture_observer_exercised') is not False):
        raise QualificationError('child_capture_observer_scope_mismatch')
    validate_close_receipt(value.get('runtime_close_receipt'))
    for index, repeat in enumerate(value['repeats'], 1):
        counts = repeat.get('counts', {})
        expected_count, expected_stop = COUNTS[request['cohort']]
        if request['own_TTS']:
            expected_stop = 0
        if (repeat.get('repeat') != index or counts.get('clips') != expected_count
            or counts.get('expected_STOP') != expected_stop
            or counts.get('expected_negative') != expected_count - expected_stop
            or sum(counts.get(k, -MAX_COUNTER) for k in ('completed', 'failed', 'not_run')) != expected_count):
            raise QualificationError('child_repeat_count_mismatch')
        if (sum(counts.get(k, -MAX_COUNTER) for k in ('true_STOP', 'missed_STOP', 'false_STOP', 'correct_negative')) != counts.get('completed')
            or counts.get('actual_STOP') != counts.get('true_STOP', 0) + counts.get('false_STOP', 0)
            or counts.get('true_STOP', 0) + counts.get('missed_STOP', 0) > expected_stop):
            raise QualificationError('child_confusion_count_mismatch')
        if value.get('status') == 'complete' and (counts.get('completed') != expected_count or counts.get('failed') or counts.get('not_run')):
            raise QualificationError('incomplete_child_claimed_complete')
    return value


def validate_outcome_sidecar(value, report):
    """Validate private ordered codes against every public repeat aggregate."""
    if (type(value) is not dict or set(value) != {'schema_version', 'corpus_sha256', 'repeats'}
        or type(value['schema_version']) is not int or value['schema_version'] != 1
        or type(value.get('corpus_sha256')) is not str or not _SHA.fullmatch(value['corpus_sha256'])
        or value['corpus_sha256'] != report.get('bindings', {}).get('corpus_sha256', report.get('evaluated_corpus_sha256'))
        or type(value['repeats']) is not list or len(value['repeats']) != REPEATS
        or hashlib.sha256(_canonical(value) + b'\n').hexdigest() != report.get('private_outcome_sidecar_sha256')):
        raise QualificationError('outcome_sidecar_binding_failed')
    names = {code: name for name, code in OUTCOME_CODES.items()}
    for ordinal, (row, summary) in enumerate(zip(value['repeats'], report['repeats']), 1):
        if type(row) is not dict or set(row) != {'repeat', 'outcome_codes', 'expected_STOP', 'actual_STOP'} or row['repeat'] != ordinal:
            raise QualificationError('invalid_outcome_sidecar')
        codes, expected, actual = row['outcome_codes'], row['expected_STOP'], row['actual_STOP']
        size = summary['counts']['clips']
        if (any(type(part) is not list or len(part) != size for part in (codes, expected, actual))
            or any(type(code) is not int or code not in names for code in codes)
            or any(type(flag) is not bool for flag in expected + actual)):
            raise QualificationError('invalid_outcome_sidecar')
        if (sum(expected) != summary['counts']['expected_STOP']
            or sum(actual) != summary['counts']['actual_STOP']
            or any(flag != (code in {1, 3}) for code, flag in zip(codes, actual))
            or any(code in {1, 2} and not flag or code in {3, 4} and flag for code, flag in zip(codes, expected))
            or _hash([names[code] for code in codes]) != summary['outcome_mask_sha256']):
            raise QualificationError('outcome_sidecar_count_mismatch')
        counts = Counter(codes)
        for name, code in OUTCOME_CODES.items():
            if counts[code] != summary['counts'][name]:
                raise QualificationError('outcome_sidecar_count_mismatch')
    return value


def compare_profile_masks(cells, profiles=PROFILES):
    """Same-case legacy retention, separately for each cohort and repeat."""
    if (type(profiles) not in (tuple, list) or len(profiles) != 2
        or len(set(profiles)) != 2 or any(profile not in SUPPORTED_PROFILES for profile in profiles)):
        raise QualificationError('invalid_comparison_profiles')
    result = []
    for cohort, own_tts in [(cohort, False) for cohort in COHORTS] + [('semantic32', True)]:
        old = cells.get((profiles[0], cohort, own_tts))
        candidate = cells.get((profiles[1], cohort, own_tts))
        if old is None or candidate is None:
            continue
        if old['corpus_sha256'] != candidate['corpus_sha256']:
            raise QualificationError('same_case_corpus_binding_mismatch')
        repeats = []
        for before, after in zip(old['repeats'], candidate['repeats']):
            if (before['repeat'] != after['repeat'] or before['expected_STOP'] != after['expected_STOP']
                or len(before['outcome_codes']) != len(after['outcome_codes'])):
                raise QualificationError('same_case_comparison_inputs_differ')
            old_codes, new_codes = before['outcome_codes'], after['outcome_codes']
            lost = sum(a == 1 and b != 1 for a, b in zip(old_codes, new_codes))
            new_false = sum(a != 3 and b == 3 for a, b in zip(old_codes, new_codes))
            candidate_false = sum(code == 3 for code in new_codes)
            completed = all(code in {1, 2, 3, 4} for code in old_codes + new_codes)
            repeats.append({'repeat': before['repeat'], 'old_correct_positive_count': sum(code == 1 for code in old_codes),
                'candidate_correct_positive_count': sum(code == 1 for code in new_codes),
                'lost_old_correct_positive_count': lost, 'new_false_count': new_false,
                'candidate_false_STOP_count': candidate_false, 'all_cases_completed': completed,
                'old_positive_set_preserved': lost == 0, 'no_new_false': new_false == 0,
                'candidate_zero_false_STOP': candidate_false == 0,
                'passed': completed and lost == 0 and new_false == 0 and candidate_false == 0})
        result.append({'cohort': cohort, 'own_TTS': own_tts, 'repeats': repeats,
                       'passed': all(row['passed'] for row in repeats),
                       'legacy_private_masks_sha256': hashlib.sha256(_canonical(old) + b'\n').hexdigest(),
                       'candidate_private_masks_sha256': hashlib.sha256(_canonical(candidate) + b'\n').hexdigest()})
    return result


def make_plan(args):
    from tools.verified_stop_resource import RSS_LIMIT
    manifests = {kind: str(getattr(args, kind).absolute()) for kind in COHORTS}
    cells = [{'profile': profile, 'cohort': cohort, 'own_TTS': False}
             for profile in args.profiles for cohort in args.cohorts]
    if args.include_own_tts:
        cells.extend({'profile': profile, 'cohort': 'semantic32', 'own_TTS': True} for profile in args.profiles)
    return {'schema_version': 1, 'cells': cells, 'repeats_per_cell': REPEATS,
        'CPU_mask': [0, 2], 'RSS_tree_limit_bytes': RSS_LIMIT,
        'wall_limit_seconds_per_cell': args.timeout_seconds,
        'cohorts_kept_separate': True, 'repeat_selection': 'both retained',
        'native_models_run': False, 'manifests': manifests, 'selection_impl': 'complete_file_replay',
        'limits': ['complete-PCM as-fast-as-compute clocks; no human EOU or physical output latency',
                   'actual ASR/controller; blocked local assistant; simulated null output; no real LLM/TTS',
                   'old Mic6 human recordings and Owner37 scripted provenance kept separate',
                   'semantic32 direct VITS and stress61 synthetic negatives are separate diagnostics',
                   'optional own-TTS uses public played-output context; no physical acoustic echo claim',
                   'complete-file replay does not exercise the capture observer; raw-onset authority needs separate source-end effects']}


def run_parent(args):
    from tools.verified_stop_resource import run_worker
    output = args.output_dir.absolute()
    if output.exists():
        if output.is_symlink() or not output.is_dir() or any(output.iterdir()):
            raise QualificationError('output_directory_not_empty')
        output.chmod(0o700)
    else:
        output.mkdir(mode=0o700, parents=False)
    if output.resolve(strict=True) != output:
        raise QualificationError('output_directory_symlink')
    disk = shutil.disk_usage(output)
    if disk.free < 128 * 1024**2:
        raise QualificationError('insufficient_experiment_disk')
    plan = make_plan(args)
    plan['disk_free_bytes_before'] = disk.free
    write_private_json(output / 'plan.json', plan)
    if not args.execute:
        return {'status': 'plan_only', 'cells': len(plan['cells']), 'native_models_run': False}
    root = args.source_root.absolute()
    expected = source_binding(root)
    if expected['sha256'] != args.expected_source_sha256:
        raise QualificationError('source_freeze_pin_mismatch')
    reports, private_masks = [], {}
    stopped = False
    for index, cell in enumerate(plan['cells'], 1):
        if stopped:
            reports.append({**cell, 'status': 'not_run', 'failure': 'prior_cell_failed'})
            continue
        request = {'schema_version': 1, **cell, 'repeats': REPEATS,
            'source_root': str(root), 'config_root': str(args.config_root.absolute()),
            'asset_root': str(args.asset_root.absolute()), 'corpus_root': str(args.corpus_root.absolute()),
            'manifest': plan['manifests'][cell['cohort']], 'expected_source': expected,
            'parent_network_namespace_inode': os.stat('/proc/self/ns/net').st_ino,
            'parent_PID_namespace_inode': os.stat('/proc/self/ns/pid').st_ino,
            'public_output_plan': str(args.public_output_plan.absolute())}
        request = _request(request)
        cell_output = output / f'cell-{index:02d}'
        cell_output.mkdir(mode=0o700)
        request_path, result_path = output / f'cell-{index:02d}-request.json', cell_output / 'result.json'
        write_private_json(request_path, request)
        receipt = run_worker([str(args.python), '-I', '-B', '-c', CHILD_BOOTSTRAP,
            str(root), str(request_path), str(result_path)],
            writable_dirs=[cell_output], cwd=root, log_path=cell_output / 'private.log',
            timeout_seconds=args.timeout_seconds)
        cell_result = {'profile': cell['profile'], 'cohort': cell['cohort'],
                       'own_TTS': cell['own_TTS'], 'resource': receipt}
        if result_path.exists():
            try:
                cell_result['result'] = validate_child_report(read_private_json(result_path), request)
                sidecar = read_private_json(cell_output / 'outcome-masks.json')
                validate_outcome_sidecar(sidecar, cell_result['result'])
                private_masks[(cell['profile'], cell['cohort'], cell['own_TTS'])] = sidecar
            except Exception:
                cell_result['result_failure'] = 'child_report_rejected'
        else:
            cell_result['result_failure'] = 'child_report_missing'
        cell_result['status'] = ('complete' if receipt['status'] == 'complete'
            and cell_result.get('result', {}).get('status') == 'complete'
            and 'result_failure' not in cell_result else 'failed')
        reports.append(cell_result)
        stopped = cell_result['status'] != 'complete'
        # Serialize after each cell so an interrupted parent retains compact
        # evidence and never needs to rerun a completed native cell implicitly.
        write_private_json(output / f'cell-{index:02d}-receipt.json', cell_result)
        if source_binding(root) != expected:
            raise QualificationError('parent_source_changed')
    comparisons = compare_profile_masks(private_masks, profiles=tuple(args.profiles)) if len(args.profiles) == 2 else []
    report = {'schema_version': 1, 'same_case_comparisons': comparisons,
        'comparison_profiles': list(args.profiles) if len(args.profiles) == 2 else None,
        'all_available_same_case_comparisons_passed': all(item['passed'] for item in comparisons) if comparisons else None,
        'status': 'complete' if all(r['status'] == 'complete' for r in reports) else 'failed',
        'source': expected, 'cohorts_kept_separate': True, 'both_repeats_retained': True,
        'cells': reports, 'native_models_run': True, 'live_hardware_validated': False,
        'raw_transcripts_or_clipnames_in_report': False,
        'memory_scope': 'ASR_controller_no_real_LLM_TTS_or_output_hardware',
        'clock_scope': 'after_complete_PCM_available_as_fast_as_compute_not_human_EOU_acoustic_or_DAC',
        'selection_impl': 'complete_file_replay',
        'disk_free_bytes_before': disk.free, 'disk_free_bytes_after': shutil.disk_usage(output).free}
    write_private_json(output / 'report.json', report)
    return {'status': report['status'], 'cells': len(reports), 'native_models_run': True}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument('--asset-root', type=Path, default=Path('/home/dobo/work/speaker'))
    p.add_argument('--config-root', type=Path)
    p.add_argument('--corpus-root', type=Path)
    p.add_argument('--mic6', type=Path)
    p.add_argument('--owner37', type=Path)
    p.add_argument('--semantic32', type=Path, default=Path('/home/dobo/work/_temp/codex__stop-cpu-benchmarks/semantic-vits/manifest.json'))
    p.add_argument('--stress61', type=Path)
    p.add_argument('--profiles', nargs='+', choices=SUPPORTED_PROFILES, default=list(PROFILES))
    p.add_argument('--cohorts', nargs='+', choices=COHORTS, default=list(COHORTS))
    p.add_argument('--include-own-tts', action='store_true')
    p.add_argument('--public-output-plan', type=Path, default=Path('/home/dobo/work/_temp/codex__stop-cpu-benchmarks/tts-plan.json'))
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--python', type=Path, default=Path('/home/dobo/work/speaker/.venv/bin/python'))
    p.add_argument('--timeout-seconds', type=float, default=1200)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--expected-source-sha256')
    p.add_argument('--worker-request', type=Path)
    p.add_argument('--worker-result', type=Path)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.worker_request is not None or args.worker_result is not None:
            if args.worker_request is None or args.worker_result is None:
                raise QualificationError('worker_arguments_incomplete')
            return run_child(args.worker_request, args.worker_result)
        if args.output_dir is None or not 1 <= len(args.profiles) <= 2 or not 0 < args.timeout_seconds <= 1200 or len(set(args.profiles)) != len(args.profiles) or len(set(args.cohorts)) != len(args.cohorts):
            raise QualificationError('invalid_parent_arguments')
        if args.execute and (type(args.expected_source_sha256) is not str or not _SHA.fullmatch(args.expected_source_sha256)):
            raise QualificationError('explicit_source_freeze_required')
        args.config_root = args.config_root or args.source_root
        args.corpus_root = args.corpus_root or args.asset_root
        args.mic6 = args.mic6 or args.corpus_root / 'tests/fixtures/recorded_voice_manifest.json'
        args.owner37 = args.owner37 or args.corpus_root / 'recordings/owner/manifest.json'
        args.stress61 = args.stress61 or args.corpus_root / 'tests/fixture_audio/failure_discovery/metadata.json'
        result = run_parent(args)
        print(json.dumps(result, sort_keys=True))
        return 0 if result['status'] in {'complete', 'plan_only'} else 1
    except Exception:
        # Details may contain paths, ASR text or model diagnostics: private child
        # logs are retained by the resource owner; stdout gets only this code.
        print('STOP_qualification_failed', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
