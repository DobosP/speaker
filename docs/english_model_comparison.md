# English model research and local recording benchmarks

Valid until: a model/runtime/profile changes or fresh disjoint device evidence supersedes this comparison — then treat as history.

Latest software/replay verification:2026-10-29, [ADR-0256](adr/0256-corroborated-qwen-dialogue-selection.md).
Historical October4 experiment scope: [ADR-0216](adr/0216-english-model-candidates-and-recording-benchmarks.md).
Current runtime selection: [STATUS](../STATUS.md).

## CPU Qwen selector improvement — verified 2026-10-29

[ADR-0256](adr/0256-corroborated-qwen-dialogue-selection.md) records a selected
transcript improvement with the existing `qwen-sensevoice-cpu` option. The
previous selector required two complete transcripts to match. The revised
fallback can retain a Qwen correction when the independent verifier supports
that exact change but makes a separate error elsewhere. It returns Qwen's
original complete rendering; every changed span must have exact support at the
same streaming positions. Ambiguous alignment, deletion, token migration,
one/two-token streaming fragments, empty sources and controls abstain. Exact
whole-transcript consensus remains the first choice. There is no new model,
extra inference pass, CPU-thread increase or default/profile activation.

Changed final text still loses owner/direct-instruction action authority.
Typed audio now retains the conversation-cue filter after its origin becomes
unknown, closing an admission bypass that could let corrected room fragments
cancel a reply. Echo, speaker, capture/cancellation, empty-recovery and
STOP/confirm/deny/mode fences remain. These are deterministic software checks;
they do not prove acoustic room-noise or open-speaker behavior.

Fresh actual production FileReplay compared clean BEFORE `fa59d9d` and AFTER
`7a9c58d`, with the same frozen benchmark `899201c`, installed profile, config,
model/library/scorer bytes, CPU affinity `[0,2]` and two native threads. All four
cells ran twice on original unchanged PCM in network/PID namespaces without
GPU or audio devices. References entered scoring only after decoding.

| Selected result per repeat | Before | After |
|---|---:|---:|
| Mic6 legacy errors /25; normalized /25 | 3;4 | 3;4 |
| Owner37 legacy errors /212; normalized /213 | 22;21 | 18;17 |
| Owner37 normalized WER | 9.86% | 7.98% |
| Owner37 exact normalized clips /37 | 26 | 29 |
| Mic6 STOP hits /1; Owner37 STOP hits /2 | 0;1 | 0;1 |
| Benign false controls in either corpus | 0 | 0 |
| Owner37 complete-call compute p50 /p95 s | 2.607 /4.280 | 2.473 /3.213 |
| Owner37 worker peak RSS, decimal GB | 1.850 | 1.850 |

Both repeats produced these scores: four fewer Owner37 normalized errors, a
19% relative error reduction. Three corroborated Qwen decisions replace three
previous ties per repeat; eight ties remain. Complete raw recognizer score
fields and controls, selected controls, endpoint/decision/missing/multiple and
all four empty-decision counts match BEFORE/AFTER. There are zero empty joined
clips; Owner37 still has39 decisions/37 clips, two selected-empty decisions and
one multiple-final clip per repeat. Mic6 has six decisions and no native
endpoint. The declared selector comparison passes; **STOP remains red**, with
one guarded miss per corpus/repeat. No new control exception admits either miss.

Clocks measure unpaced complete `evaluate_samples` work after PCM, excluding
stream creation, capture, endpoint waiting, LLM, TTS and DAC. The sequential
nonexclusive host run does not prove a causal speedup or live response latency.
Owner37 RTF was1.008→0.946; CPU407.001→387.690s across both repeats. Mic6 call
p50/p95 was2.287/2.914→2.149/2.378s. STOP-clip complete-call p50/p95 statistics span roughly
1.7–2.2s; they do not measure a delivered STOP callback, including for misses.
Constructor checks prewarm disk cache; no physically cold-start claim follows.

The [14,043-byte comparison packet](evidence/qwen-selection-comparison-2026-10-29.json),
SHA `a82ed9672d855337da90d74b0b3cad4e10628fbb1c07185c0185feb5135e9c76`,
binds all four reports, prospective plans, both source phases, configuration,
assets, corpora, scoring, separate repeats and resource/cleanup receipts without
raw recordings, references, hypotheses or clip names. Every model lease closed
and each worker exited/reaped. The measured harness is retained at `899201c` on
local research branch `codex/qwen-selection-benchmarks` (final docs-only
`b92f496`); `docs/qwen_selection_benchmark_plan.md` and
`tools/run_qwen_selection_comparison.py` there preserve the protocol. Direct
`tools/english_feature_asr_benchmark.py` accepts fresh output/scratch paths for
reproduction; existing immutable results must not be overwritten.

The combined full headless CI-style gate passed12,897 tests,40 skipped,
9 warnings in279.71s on `4c90042`, excluding the two documented LiveKit files.
This includes concurrent `1d3e8bd` evaluation tools/tests. The earlier `54104f6`
gate passed12,738/40; its changes from measured `7a9c58d` were a deterministic
test-fixture repair and documentation. Production `core/`, `always_on_agent/`,
configuration and model-setup code still match the measured version; added
benchmark/scorer files are outside that runtime scope. The new scorer bytes
match those used in the recorded comparison. Independent source/result review
passed. Original recordings, baseline assets and stored configuration remain.
Mic6 is old human-verified development audio; Owner37 provenance remains
unverified. Neither is a disjoint holdout. No microphone, speaker, doctor,
physical STOP, phone or other-OS test ran, and live readiness is not established.
Selection/rollback instructions below remain applicable to the existing option.

## Historical CPU model screen and pre-ADR-0256 selector — 2026-10-29

[ADR-0255](adr/0255-portable-qwen-sensevoice-asr.md) governs the explicit
`qwen-sensevoice-cpu` option. Qwen3-ASR0.6B Q8 had the lowest recorded raw
English errors in this new CPU screen; SenseVoice is its much faster independent
voter. The complete production selector retains exact quorum and control guards.
This is a usable non-CUDA final-ASR option, **not a selected-accuracy promotion**
or a default change. Existing SenseVoice remains the fastest/smallest screened
component. Linuxx86_64 is the only pinned Qwen native tuple; Windows/macOS and
physical microphone/speaker behavior remain unqualified.

Fourteen raw CPU cells and four actual production FileReplay cells completed
(two repeats each,774 total clip calls). Mic6 and Owner37 are separate existing
development corpora; Owner37 human/TTS provenance remains unattested. References
enter scoring after inference, never as prompts. All cells use CPU mask `[0,2]`
and two requested native threads, private network/PID namespaces and no audio
devices. Measurements are unpaced after-PCM work, excluding capture, endpoint
waiting, LLM, TTS and DAC. Host/source phases are recorded and not assumed to be
identical machine-load conditions. RTF uses original audio duration; scores below
are per repeat and never pooled across the two corpora.

| Raw CPU recognizer | Mic6 normalized errors /25 | Owner37 legacy /212; normalized /213 | Owner p50 /p95 s | Worker peak RSS, decimal GB |
|---|---:|---:|---:|---:|
| Qwen3-ASR0.6B Q8 | 0 | 12;9 | 1.695 /3.787 | 1.154 |
| Granite470M English Q8 | 1 | 35;15 | 0.406 /0.667 | 0.615 |
| Distil-Whisper Small.en INT8 | 1 | 25;15 | 2.046 /2.513 | 0.584 |
| Faster-Whisper Small.en INT8 | 0 | 22;13 | 2.218 /2.623 | 0.790 |
| Parakeet TDT v3 INT8 | 0 | 16;13 | 0.432 /0.566 | 1.194 |
| SenseVoice INT8 | 0 | 30;19 | 0.079 /0.107 | 0.451 |
| Granite470M multilingual Q8, Oct21 weights | 0 | 19;12 | 0.455 /1.248 | 0.615 |

Both repeats had the displayed counts. All components had zero empty clips and
no false controls in the benign subset. English Granite and Distil missed the
single Mic6 STOP; Qwen, Small.en, Parakeet, SenseVoice and multilingual Granite
recognized it. These small positive-control counts cannot qualify noise,
bystander or live STOP reliability. Qwen's original training weights are
January2026; speech.cpp0.9.0 is the October runtime, not new October Qwen training.
The faster latest Granite export remains a research alternative; one SDK enters
the operational option.

Actual production selection, including original segmentation, streaming ASR
and independent voting, differs from standalone decoding:

| Optional pair | Mic6 selected legacy /25; normalized /25 | Owner37 selected legacy /212; normalized /213 | Owner p50 /p95 s | Owner worker peak RSS, decimal GB |
|---|---:|---:|---:|---:|
| Qwen + SenseVoice CPU | 3;4 | 22;21 | 4.058 /8.368 | 1.849 |
| Qwen + Parakeet CPU, experimental | 3;4 | 25;22 | 4.044 /10.643 | 2.447 |

These are complete FileReplay call timings, not real-time speech-end or agent
response latency. Both pairs retain one missed STOP behind `control_guard` in
each cohort/repeat, even when both offline models recognized it. Owner37 has
39 selection decisions over37 clips per repeat, including two selected-empty
decisions; joined clip outputs are nonempty. No false controls or missing clip
results occurred. Exact endpoint leases closed and all processes were reaped.
The historical prior selected control was3/4 Mic6 and24/20 Owner37 errors
(legacy/normalized). Neither new pair establishes a selected normalized-quality
win. The larger Parakeet voter improved its own transcript but worsened the
composed selected score, tail latency and memory. It is retained only as an
advanced experimental explicit variant; it is not recommended or part of normal
compact installation. The guards were not tuned to labels or weakened to admit
a favourable result.

The [9,737-byte aggregate packet](evidence/cpu-asr-comparison-2026-10-29.json),
SHA `fe6598a29959e61e8685b9ca0c4b6f39d32ebe78428d16009ea98b9cdf2dd3d6`,
retains every cell report hash, source phase, corpus/model/config/scorer identity,
per-repeat raw/selected/control counts and resource scope. It contains no raw
recordings, references, hypotheses or private clip names. Historical source
worktrees in underlying receipts describe executed origins, not a promise those
paths survive cleanup. The executable integration and setup live in this repo;
the wider model-screening sources remain retained research branches.

### Install, select and roll back the explicit CPU option

From the canonical repository, reuse the already verified local cache:

```bash
cd /home/dobo/work/speaker
.venv/bin/python -m tools.setup_portable_asr \
  --config-root /home/dobo/work/speaker \
  --cache-root /home/dobo/work/speaker/pretrained_models/sherpa/benchmarks/english-2026-10-28/noncuda \
  --bundle-dir /home/dobo/work/speaker/pretrained_models/sherpa/qwen_cpu \
  --sense-voice-dir /home/dobo/work/speaker/pretrained_models/sherpa/sense_voice \
  --install-profile
```

This verifies pinned bytes and adds `qwen-sensevoice-cpu` to `config.local.json`;
it neither copies weights nor activates a profile. It preserves legacy/default,
enrollment and unrelated settings, including an existing opaque two-profile map.
The bundle references regular local Qwen/library files in the canonical model
keeper; that active backing cache must remain available and must not be pruned
as transient scratch. The authorized normal installation adds only the compact
entry to the canonical local profile map. Qualification used private config
copies; those unchanged-canonical-config observations are historical, not a
claim that installing the optional entry preserves final config bytes. On a fresh install, `--download` replaces `--cache-root`
for explicit pinned public Qwen downloads; the existing pinned SenseVoice model
must also be provisioned. Constructors never fetch models or contact a service.

For a session that is separately authorized, pass
`--final-stt-profile qwen-sensevoice-cpu` through the existing core/launcher
interface. Selection alone does not authorize starting a microphone or speaker.
A configuration-only check constructs no model and opens no device:

```python
from core.config import load_config, apply_device_profile, apply_final_stt_profile

config = apply_device_profile(load_config(), "cpu_laptop", strict=True)
config, identity = apply_final_stt_profile(config, "qwen-sensevoice-cpu")
assert config["sherpa"]["asr_num_threads"] == 2
assert config["sherpa"]["asr_final_verifier_backend"] == "sense_voice"
```

Omit that session flag to retain the pre-existing configured selection, or select
an already provisioned legacy profile explicitly (`sense-voice` or
`parakeet-faster-whisper`) to roll back. Setup does not change the stored default.
`--verifier parakeet --parakeet-dir <verified-existing-TDTv3-directory>` adds the
separate experimental profile for advanced reproduction only; it is unnecessary
for normal compact installation and requires more memory. No new default,
Windows/macOS support, acoustic authority or live quality is implied.

### Exact integrated assets and public sources

- [Qwen official model/card](https://huggingface.co/Qwen/Qwen3-ASR-0.6B/tree/5eb144179a02acc5e5ba31e748d22b0cf3e303b0), Apache2.0;
  [measured Q8 conversion](https://huggingface.co/sakasegawa/Qwen3-ASR-0.6B-GGUF/tree/ee78f8709547f39bea3b924a16c72403826cac92),841,502,336bytes,
  SHA `416e10c15b4a3d9002bd337d18fc450233fdf68502b6e10d1379d2789838afd0`.
- [speech.cpp0.9.0](https://github.com/nyosegawa/speech.cpp/releases/tag/v0.9.0), MIT;
  pinned LinuxCPU ZIP SHA `e2e9a260fde6242e43f7fa57c658321c798d4f1f855b1adf973dd50361b5805b`,
  executed library SHA `935cf967511af4d4baf8e80a865edbcfa70ec4b305aa00695ea9cc191aa03b93`.
- [SenseVoice export](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html)
  and [upstream](https://huggingface.co/FunAudioLLM/SenseVoiceSmall), Apache2.0;
  installed INT8 model SHA `c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51`,
  token SHA `f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc`.
  The advanced [TDTv3 export](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/tree/2bda32ec70b097a55adaa07d9a7173915b43cc78)
  is670,478,772bytes/4files, CC-BY-4.0; every exact pin is in `_qwen_assets.py`.

- The research-only [latest Granite multilingual conversion](https://huggingface.co/17slever17/granite-speech-5.0-470m-turboctc-multilingual-GGUF/tree/62f64d9d5ad35989b06caf199cafe7155944a22b)
  uses publisher weights dated2026-10-21, upstream revision
  `1dd23f46f6d4e6eae2531982ba2e33220086dd97`; model SHA
  `f3efdc05b85b3a764bb5bb7022e69f61cafcecc11605c881c6396a6ed07ec91b`.
  The [older English conversion](https://huggingface.co/handy-computer/granite-speech-5.0-470m-turboctc-gguf/tree/0cf5be9f4bcd479989e6a24d142094d34d552daa)
  is a separate measured model, not the latest multilingual weights.

Full CI-style headless gate on `2512106241e8da496ddbc408afe070e0af08edff`:
12,628passed,40skipped,9warnings in278.37seconds. No physical test ran; no raw
model score is a live, held-out or selected-accuracy promotion.

## Historical October4 comparisons

The remaining tables are the unchanged October4 experiment, with its own source,
thread/scoring/transport conditions. New October29 rows above do not retroactively
change those receipts or turn cross-date timings into a causal comparison.

The practical result is a targeted resource trial, not a wholesale latest-model upgrade.
The INT8 version of the current Zipformer cuts process memory and CPU cost substantially.
SenseVoice is the fastest measured final recognizer; Parakeet improves the scripted-set WER
at about a gigabyte of process memory. The installed VITS voice starts PCM much sooner than
Kokoro or the newer TTS candidates. MiniCPM5-2B doubles process memory and is slower than the
current 1B in this CPU canary. New candidates are installed and benchmark tools are executable;
existing live defaults and original recordings are preserved.

## Inputs and measurement conditions

The owner set has 37 provided script references, 101.1 seconds of mono 16 kHz PCM16 audio.
The five-item owner_subset duplicates that set and was not counted as independent evidence.
The recording tool can save real microphone takes or simulated TTS using the same manifest
shape, so these labels do not attest human provenance or a fresh held-out set. Separately,
six existing microphone clips total 12.9 seconds; all original WAV SHA-256 values match their
committed label manifest. They are older development clips, not new held-out/live evidence.
The 31 session turn records have no usable reference text and were not invented into labels.

The models processed local files only. Native stdout/stderr and decoded/reference text were
suppressed; reports contain aggregate counters, checksums, latency and memory only. Each
model ran sequentially in an isolated CPU process, with three repetitions, explicit settings,
timeouts and immutable pre/post source/model binding. Final ASR runs sample every native
thread mask; this is sampled coverage, not continuous/cgroup network or CPU isolation.
CPU-only Linux desktop measurements do not establish phone, GPU, thermal, battery or audible
latency results. Python network hooks and offline/local-file flags are explicit; OS network
sandboxing is not attested.

Four unchanged offline owner rows come from the initial six-complete-cell report; corrected
streaming/Moonshine rows come from a separate four-cell report on the same 37 clips. Their
source reports are independently hash-bound in the aggregate summary. The initial unpadded
Zipformer rows are retained diagnostics and excluded from this comparison. The corrected
Python-example flush appends 10,560 float32 zero samples before input_finished for both
Zipformer precisions. Other model inputs have no caller padding. Original WAVs stay unchanged;
RTF uses original audio seconds. No 37/6 score is pooled.

## Speech recognition results

| Model | Owner37 WER | Mic6 WER | Owner p50 / p95 decode ms | Owner process peak MiB | Owner commands exact |
|---|---:|---:|---:|---:|---:|
| Zipformer FP32 | 19.81% | 20.00% | 883 / 1460 | 386.1 | 3/5 |
| Zipformer INT8 | 19.81% | 24.00% | 520 / 856 | 177.9 | 3/5 |
| SenseVoice INT8 | 14.15% | 0.00% | 107 / 146 | 438.4 | 5/5 |
| Parakeet Unified English INT8 | 8.02% | 0.00% | 484 / 800 | 1168.8 | 5/5 |
| Parakeet TDT v3 INT8 | 7.55% | 0.00% | 534 / 848 | 1148.8 | 5/5 |
| Faster-Whisper Small CPU INT8 | 10.85% | 0.00% | 3474 / 4307 | 748.4 | 5/5 |
| Moonshine Tiny Streaming 0.1.5 / ORT single-thread | 25.00% | 40.00% | 298 / 508 | 241.4 | 2/5 |
| Moonshine Small Streaming 0.1.5 / ORT single-thread | 16.51% | 28.00% | 618 / 908 | 497.4 | 3/5 |

Lower WER is better. Decode p50/p95 measures complete-utterance native work, excluding live
capture, endpoint wait, DSP, authority, answering and playback. Owner accuracy is from the
first repetition; timing covers all calls except each model's first. Peak RSS belongs to the
whole isolated process, not just model weights. The initial report's thread-scope label
incorrectly mentioned post-call samples; those original rows have only before/after-load
samples. The corrected report fixes that label and adds actual native-mask sampling.

INT8 and FP32 have the same owner word-error count 42/212; INT8 has one extra word error on
Mic6 (6/25 versus 5/25). That is a memory/speed tradeoff, not universal quality improvement.
Numerical ITN, disfluencies and scripted references affect WER; these scores do not measure
intent/slot success. Five positive command clips cannot establish false-positive rate.

Moonshine's stock 0.1.5 runtime failed the intended resource budget: a diagnostic observed 117
threads, 115 outside the requested mask, across 32 CPUs. The supported
MOONSHINE_ORT_SINGLE_THREAD=1 variant used two process threads within two CPUs and completed
cleanly. Both new Moonshine rows explicitly bind this variant. Their quality does not beat
the existing final recognizers here; prior 0.1.0 rejection remains separate unchanged history.

## Speech synthesis results

All 111 generations per model use the same 37 provided reference phrases. PCM stays in memory;
no capture or playback device is used. Speaker 0, speed 1, CPU threads 2 and no output DSP are
bound; Supertonic uses eight generation steps. First nonzero PCM is a native callback metric,
not actual audibility. These distributions include the separately reported cold-first call.

| Model | p50 / p95 first nonzero PCM ms | p50 synth RTF | Peak process MiB |
|---|---:|---:|---:|
| Kokoro INT8 v 1.1 (current) | 2325 / 3377 | 1.401 | 470.4 |
| VITS/Piper libritts_r medium (installed) | 134 / 215 | 0.087 | 253.1 |
| Kitten Nano 0.8 INT8 (new) | 693 / 961 | 0.311 | 193.3 |
| Supertonic 3 INT8 (new) | 1950 / 2339 | 0.849 | 296.9 |

All four returned finite, nonzero waveforms. Kitten had four samples at or above full scale
out of 5,548,840 samples; the other three had none. This is waveform sanity, not an audibility,
clipping or naturalness certification. For these short phrases, callbacks
usually arrived only at full synthesis return, so a callback API alone did not provide useful
within-phrase streaming. VITS is the strongest latency option; Kitten is the smallest process
and about 3.4 times faster than Kokoro for first PCM, but slower than VITS. Voice quality and
speaker preference need listening. The current Kokoro aliases have identical model, voices
and token hashes, so counting them twice would not be a new-model comparison.

## Local text-model comparison

Both GGUFs ran with llama-cpp-python 0.3.33, GPU layers 0, context 1024, maximum 64 reply tokens,
greedy decoding and thinking requested off through each embedded template. Eight reference
prompts span the provided script groups; four public canaries give 36 generations per model.
Prompt tokenization respects the formatter's existing special tokens. Source hashes precede
model load, so load timings are not disk-cold measurements. Throughput retokenizes visible
completion text and includes prefill+generation, rather than claiming raw decoder token speed.

| Model | p50 / p95 first visible text ms | p50 completion ms | Peak process MiB | Retokenized completion tokens/s |
|---|---:|---:|---:|---:|
| minicpm5-1b-q8 | 377 / 540 | 1328 | 1285.1 | 11.47 |
| minicpm5-2b-q4km | 895 / 1230 | 2717 | 2601.5 | 6.60 |

The original canaries asked open questions while scoring a narrower output format; those
counts are not used as intelligence rankings. A separate explicit-format public-only run
passed 9/12 strict cases for each model (three repetitions each); both missed the arithmetic
format check, while city, spelling and literal READY passed. These four constraints do not
qualify tool calling, memory, factual dialogue or a model default. The newer 2B has no
latency/resource advantage in this test and is retained as a candidate rather than replacing 1B.

## VAD comparison

The installed Silero export is v 4-era (2023-09-18 source); the new canonical 6.2 weights come
from the checksum-pinned 6.2.3 wheel. That wrapper release is mostly dependency packaging.
Both actually load and execute in installed Sherpa 1.13.3. Python exposes no neg_threshold
setter, so the benchmark explicitly binds the unmodifiable native default and refuses a
nondefault request. Common settings:512 new samples, threshold 0.5, minimum speech 0.25 s,
minimum silence 0.3 s and maximum speech 20 s; reset per clip and flush without additional audio.

| Model | p50 / p95 API callback ms | Callback RTF | Process peak MiB | Detected segments across repeats |
|---|---:|---:|---:|---:|
| silero-v4-installed | 0.173 / 0.270 | 0.0073 | 75.6 | 123 |
| silero-v6.2-wheel | 0.144 / 0.237 | 0.0059 | 79.9 | 114 |

These are API callback/segmentation descriptors, not VAD precision, onset or endpoint scores.
V 6 may fill its 576-sample internal window on the first callback without inference; flush does
not guarantee posterior coverage of residual audio. Counts include three repetitions; fewer
segments are not automatically better. Missing frame and identity labels also prevent speaker,
KWS, natural-turn and live barge-in qualification from this corpus.

## Primary-source research and installed candidates

| Family | New/current source evidence | Action and limits |
|---|---|---|
| Zipformer | [English export](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26), revision `672fbf1b30579d6585301139bb363f42a0ad4a24`; INT8 tuple 74,207,237 bytes, Apache-2.0. | Installed and measured. It is a precision variant, not new training. Old Kroko mirror licensing/export withdrawal is unresolved, so excluded. |
| Moonshine | [SDK 0.1.5](https://pypi.org/project/moonshine-voice/0.1.5/), 2026-08-24; [August export revision](https://huggingface.co/moonshine-ai/moonshine-voice-assets/commit/0bf2f2e5aff22e6fbba4300b00a4e00bbc4f8aae); Tiny 45,233,659 and Small 142,300,974 bytes, MIT. | Isolated runtime installed; explicit single-thread variant measured. Stock oversubscription rejected. |
| Parakeet | [Unified English](https://huggingface.co/nvidia/parakeet-unified-en-0.6b), NVIDIA Open Model License; [TDT v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), CC-BY-4.0. [Exact existing v3 export](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/commit/2bda32ec70b097a55adaa07d9a7173915b43cc78) is 670,478,772 bytes. | Existing weights compared separately; v3 is not newly downloaded. Realtime EOU 120M prior gate remains rejected. |
| Whisper/Qwen | [Distil-Large-v3.5 CT2](https://huggingface.co/distil-whisper/distil-large-v3.5-ct2), MIT, roughly 1.52 GB; [Qwen3-ASR 0.6B native export](https://k2-fsa.github.io/sherpa/onnx/qwen3-asr/pretrained.html), about 0.94 GB plus tokenizer, Apache-2.0 upstream. | Larger desktop references. Not installed in this low-resource batch; Small CPU already exceeds realtime on these clips. |
| Kitten | [Nano 0.8 INT8](https://huggingface.co/KittenML/kitten-tts-nano-0.8-int8), Apache-2.0; [Sherpa archive](https://github.com/k2-fsa/sherpa-onnx/releases/expanded_assets/tts-models), 2026-05-12, 45,652,547 extracted bytes. | Installed and measured; explicit runtime backend in [ADR-0217](adr/0217-explicit-kitten-tts-backend.md). Smallest measured TTS process. |
| Supertonic/Pocket | [Supertonic 3](https://github.com/supertone-oss-archive/supertonic), archived 2026-09-09, OpenRAIL-M weights/MIT code. [Pocket original weights](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/blob/d4fdd22ae8c8e1cb3634e150ebeff1dab2d16df3/README.md) say CC-BY-4.0; newest release adds contact gating. | Supertonic installed/measured as restricted open weights, not an unrestricted open-source recommendation. Pocket skipped; no contacts or gated consent accepted. |
| MiniCPM/Gemma | [MiniCPM5-2B Q4_K_M](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/blob/2079a22f3beaa4e306449978533478fe0522f4b3/MiniCPM5-2B-Q4_K_M.gguf), 2026-09-07, 1,561,318,368 bytes, Apache-2.0. [Gemma 4 E2B](https://developers.google.com/edge/litert-lm/models/gemma-4) has official LiteRT support, approximately 2.59 GB bundle. | MiniCPM installed/measured; 1B retained. Gemma 4 requires a separate phone/runtime integration and thermal test. |
| Silero | [Release history](https://github.com/snakers4/silero-vad/releases), [6.2.3 wheel](https://pypi.org/project/silero-vad/6.2.3/), MIT; canonical ONNX 2,327,524 bytes. | Installed and executed as descriptive candidate; no accuracy/default promotion. |
| Denoising | [GTCRN](https://github.com/Xiaobin-Rong/gtcrn) current checkpoint family unchanged; [UL-UNAS](https://github.com/Xiaobin-Rong/ul-unas/tree/main/ulunas_onnx) successor 2026-02 with streaming ONNX, MIT. [DPDFNet](https://huggingface.co/Ceva-IP/DPDFNet) Apache-2.0 but higher compute. | New cache/STFT adapters and raw/clean paired input are needed. No double-denoising or quality claim from unlabeled processed captures. |
| Speaker/KWS/turn | [3D-Speaker](https://github.com/modelscope/3D-Speaker) current CAM++7.2M; ERes2NetV2 is 17.8M. [Smart Turn 3.2](https://huggingface.co/pipecat-ai/smart-turn-v3) current, BSD-2-Clause. [KWS export](https://k2-fsa.github.io/sherpa/onnx/kws/pretrained_models/index.html) already 2025-12-20. | No verified smaller new speaker checkpoint; per-weight rights remain separate from toolkit license. KWS weight-license clarification unresolved. No new authority/default selected. |

The native-thread failure follows [ORT's documented defaults](https://onnxruntime.ai/docs/performance/tune-performance/threading.html): unset counts can create affinitized per-session pools with spinning. Caller affinity alone is not proof of a hard all-thread CPU budget. This is a resource-policy issue, not a rejection of the newer weights from a generic worker error.

## Reproduce and try the installed options

Commands and complete artifact hashes are in WORKLOG.md and the aggregate evidence summary.
Actual recordings and detailed local receipts remain under ignored recordings/log directories.
The new tools are tools.english_asr_benchmark, tools.english_tts_benchmark,
tools.english_llm_benchmark and tools.english_vad_benchmark. Their help names the bound
manifest/model/config/scratch/output arguments. Models stay in the ignored
pretrained_models/sherpa/benchmarks/english-2026-10-04 cache; the shared production venv was not
changed. Moonshine owns a separate runtime. Candidate install availability is not live adoption.

The installed Kitten overlay is
`pretrained_models/sherpa/benchmarks/english-2026-10-04/kitten-runtime-overlay.json`.
It selects the new backend explicitly, locks speaker 0, uses two TTS threads and CPU.
Its shared `provider` also applies to ASR. It does not overwrite `config.local.json`.
The production factory has actually generated the public phrase sample at
`logs/runs/english-model-benchmarks-20261004/kitten-public-sample.wav` (24 kHz,
6.566 seconds); no playback was performed. A construction-only check from the repo root is:

```python
import json
from pathlib import Path
from core.engines.sherpa import SherpaConfig
from core.engines._sherpa_models import build_tts

overlay = Path("pretrained_models/sherpa/benchmarks/english-2026-10-04/kitten-runtime-overlay.json")
settings = json.loads(overlay.read_text())["sherpa"]
tts = build_tts(SherpaConfig.from_dict(settings))
assert tts is not None
```

Run that check with the existing `.venv/bin/python`. Production configuration layering
and physical sessions remain governed by [ADR-0217](adr/0217-explicit-kitten-tts-backend.md)
and the existing `./live.sh` doctor/owner route gates.

The low-resource trial priority is INT8 streaming plus a fast final recognizer and VITS; Kitten
is a smaller-memory voice option with an explicit backend. Keep current 1B for the CPU fast
text tier. Validate command/noise negatives, a disjoint owner holdout and the intended physical
route before any default change. Do not add isolated process peaks to predict simultaneous
app RSS: library sharing, mmap, KV, DSP and concurrent arenas need a whole-session measurement.

No raw recording, hypothesis, private label or individual clip identity is committed or uploaded
by these benchmark workers. No actual hardware listening/playback, phone thermal test, repaired
bare-speaker A/B or fully offline physical-device acceptance ran in this environment.

## CPU STOP qualification,2026-10-30

[ADR0258](adr/0258-verified-cpu-stop-profile.md) records the optional complete-
source CPU recipe and the [aggregate evidence](evidence/cpu-stop-qualification-2026-10-30.json).
On the two old recording cohorts, complete-file applied STOP improves0→1/1 Mic6
and1→2/2 Owner37, with zero false STOP on their5/35 other clips in both repeats.
Synthetic semantic recall improves6→7/9 and false STOP falls5→0/23; synthetic
stress stays0/61 and known public played-output STOP falls11→0/32. No old
correct STOP is lost and no new false STOP is introduced in those fixed sets.

Owner ordinary-negative ASR worsens15→17/210 errors despite unchanged total
17/213; Mic control/final errors improve4→0/25. Ordinary played-output task
preemption remains24/32, so false STOP and generic cancellation are separate.
V2 recorded-control compute-to-effect is0.68–0.79s Mic, and Owner p95 reaches
0.79/0.92s; these are complete-PCM/null-output clocks. Effect-worker peaks are
1.58–1.65GiB v2, with no real LLM/TTS/DAC in the resource scope.

All applied v2 STOPs used explicit complete-file completion. Original-frame
source agreements remain0/1,0/2,0/9, frequently with VAD bursts open at file end.
Continuous listening/live boundaries therefore remain unqualified; more source
tracing is pending. The two real/synthetic cohorts and both repeats are retained
separately. No microphone/live/phone validation or canonical/default activation
followed from this qualification.
