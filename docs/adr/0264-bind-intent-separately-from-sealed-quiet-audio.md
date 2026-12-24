# ADR-0264: Bind intent separately from sealed quiet audio

Date: 2026-10-30
Status: experimental opt-in with failed native qualification; live start is refused (ADR-0267)

## Context

ADR-0263's first v3 source candidate failed actual qualification. Identical
audio produced different recognition input spans after STOP callbacks advanced
the logical ReaderContext. One lost command had two fresh-reader frames before
potential speech in one repeat and three in the other, despite identical VAD
probabilities and the same already-completed physical pause. Requiring another
three frames after that logical transition introduced a scheduling dependency.

This is separate from the remaining Giga model losses. Independent fixed-input
EOS/transport-tail experiments recovered no words; no production finalization
or padding change is accepted. All rejected evidence remains retained.

## Decision

Separate two immutable anchors in the experimental raw source:

- The audio anchor owns the original full real PCM, physical sample bounds,
  sequence, origin and acoustic lineage. Fully proven quiet preroll can remain
  audio data across a logical input-context transition.
- The intent anchor owns the earliest unknown/potential-speech frame's original
  reader context and sequence. Only that anchor may register the new cause;
  old quiet never supplies intent or a current-reader substitute.

Physical ready state may survive a logical transition only when it was already
fully sealed by the unchanged low-probability silence interval and at least
three real quiet frames/4800 samples. There must be no active/pending speech,
unknown/midband prefix, forced mode, gap, changed physical/DSP domain or other
taint. This preserves the acoustic guard; it does not shorten the pause.

An old-reader incomplete window that later becomes potential speech invalidates
the whole burst. Never search past it to find a current reader or retain only a
suffix. Context changes during potential/active input remain ineligible until
fresh genuine physical quiet. A physical discontinuity still resets state and
revokes old causes before native retirement.

Original full audio, origin and captured negative identity/TTS constraints remain
intact. Preserved-barge queries bind to the cause's original intent reader,
rather than an older quiet frame's reader. The two complete raw ASR votes,
floor/speaker/own-TTS checks and atomic Runtime claim remain unchanged.

## Ordinary speech and barge handoffs

A late ordinary final cannot find a newer cause by overlapping an old quiet
timestamp. The raw producer issues an opaque capture reference for its accepted
actual frame. Ordinary ASR binds its cause once at segment birth and retains it
through endpoint/async work. Confirmed and word-cut handoffs retain their original
binding; neither processing-time current context nor a newer frame can replace
an unavailable original binding. Legacy non-raw lookup behavior remains intact.

## Observational diagnosis

The scripted qualification harness records bounded numeric per-unit stages and
actual input hashes to distinguish producer eligibility, decoder canonical
output, voter status and publication effects. It delegates actual calls once,
returns the same objects/results, and never re-evaluates a side-effectful
predicate for logging. No text, transcript hash, selected hypothesis or model
hint enters the journal. Overflow or observer failure refuses the experiment.

## Required qualification

Reproduce both recorded timing cases and assert identical complete audio spans;
reject old/mixed potential carry, incomplete quiet, active/forced context
changes and stale ordinary/barge callbacks. Check full negative constraints,
source/intent anchor integrity and journal-on/off equivalence. Then run the full
logic gate and matched CPU-only actual-source replay, preserving both repeats,
the v2 positive set, false-trigger readiness coverage and all rejected history.

No native quality win, live test, default selection or promotion is claimed by
this implementation decision. ADR-0263's rejected candidate stays historical.

## Software checkpoint

The final nine-file affected gate passed566 tests in34.78s. The four recorded
timing probes now pass with stable full-source geometry/hashes. Opaque reference,
bind-once `None`, ordinary lookback, stale-input and confirm/word-cut handoff
cases are covered. Independent source review found no remaining blocker.

Review caught and fixed two boundary cases before native testing: a clean new
reader's first positive window after sealed zero-carry quiet must not be treated
as old/mixed speech, while an old-reader64-sample potential tail must still be
refused. An unavailable/revoked raw cause now defers confirm opening or aborts
before irreversible generation/stop/latch effects. Native decode/reset can yield
to explicit input, so the original bound cause is checked again immediately
before promotion/claim; callers honor refusal before latch/metrics/callbacks.
These prechecks add refusal only; Runtime's final atomic check stays authoritative.

The numeric journal's focused source/output gate passed54 tests in25.66s and
independent review GO. Tests compare journal on/off model calls, PCM, actual
effects, epochs and returned object identity. Unknown fields remain explicitly
unavailable; source and intent/playback anchors are labelled separately.
The thin next-run operator keeps all seven prior stimuli/config/resource/stage
declarations; only the new source binding and bounded journal sidecars change.

## Recorded CPU qualification

The matched runtime02 replays ran on `50681b17840dfe96a0aee13792484f26ba41e9a0`
on two CPU cores in isolated workers. Capture supplied real fixture PCM in
100 ms blocks. Each counted STOP required the verified Runtime event, exact
seed cancellation and exact tracked fragment cut. Output used a null sink and
scripted, unverified speaker authority.

| Cohort | Verified STOPs per repeat | False STOPs per repeat |
| --- | ---: | ---: |
| Public speech, CPU v2 | 6/9 | 0/23 |
| Public speech, raw v3 | 6/9 | 0/23 |
| Old microphone clips, raw v3 | 0/1 | 0/5 |
| Old owner-set clips, raw v3 | 1/2 | 0/35 |
| Untouched positive clips, raw v3 | 0/3 | — |
| Stress, raw v3 | — | 0/61 |
| Assistant-playback context, raw v3 | — | 0/32 |

All v3 sequence cases were ready at component start in both repeats. The v2
first public repeat was ready at 31/32, including every negative. The v3
candidate gained one short command, lost a different baseline success and
missed three public positives in both repeats. Those three and the two
missed positives in the recording sequences all had complete eligible PCM.
The first raw Giga rendering failed canonical STOP, so none reached the
independent verifier. The untouched originals each ended with an open raw
unit. The owner and microphone sequences retain every original component
and add separately declared 1.5 s pauses. Owner-set speech provenance is
unverified.

The successful owner-set command was applied 428/362 ms after owned closure
and 1,324/1,258 ms after the last positive raw VAD window. It took 1,318/1,252 ms
from recording component end. The public v3 successes took 287–454 ms from
owned closure and 1,127–1,342 ms from the last positive window across the two
repeats. Peak v3 worker-tree RSS across these cells was 787,349,504 bytes.
These clocks describe paced replay with a null sink.

The CI-style logic gate on the same source passed 13,722 tests with 41 skips
and nine inherited warnings in 361.07 s, excluding two LiveKit test files.
Its log SHA-256 is `bc13527123e4ad4f89e492a4584174abb88f730ce9dab51732af0aed01d47da5`.
The private packet `logs/runs/stop-cpu-20261029/verified-policy/source-runtime-02`
retains the frozen inputs, numeric reports and independent audits. Its
remaining-cohort summary SHA-256 is
`f993469f4baaddf3c0d8f1a08e3bbb5122ce8220a57ffe44956cf7df92dfb78d`.
All owners and model leases closed and all workers were reaped. Qualification
failed on positive recognition and baseline preservation. The experimental
profile and physical test remain gated.

## Exact full-span model screen

On 2026-11-08, CPU-only workers repeated all 43 eligible spans from the
microphone and owner-set replays. Each input was reconstructed from the
retained recordings, checked against the actual collector and decoder PCM
hashes and supplied whole to each model. Expected labels were joined after
decoding and cleanup. The original files contributed no eligible closed spans.
The historical generated public and own-TTS audio tree had already been
pruned. Its manifests and numeric results retain the earlier verdict.

| Raw model agreement | Mic STOP | Owner STOP | Raw false matches, Mic + Owner | Positive summed wall compute |
| --- | ---: | ---: | ---: | ---: |
| SenseVoice + Parakeet TDT v3 | 1/1 | 2/2 | 0/40 | 0.803–2.037 s |
| SenseVoice + Qwen3-ASR 0.6B Q8 | 1/1 | 2/2 | 0/40 | 1.984–7.291 s |
| SenseVoice + Granite TurboCTC Q8 | 1/1 | 2/2 | 0/40 | 1.402–3.771 s |
| SenseVoice + June26 Zipformer INT8 | 0/1 | 1/2 | 0/40 | incremental decode |

Both repeats gave identical classification masks per model. SenseVoice and
Parakeet also each had zero raw false matches on 37 eligible stress spans in
each repeat. The streaming June26 model recovered the missed owner-set
command and lost the existing successful command. Its isolated worker peaked
at 380 MB, compared with 555 MB for SenseVoice, 706 MB for Granite, 1,212 MB
for Qwen and 1,228 MB for Parakeet. These are separate worker-tree peaks.

The recorded sample-coordinate gaps between complete STOP closure and the
next potential input were 1.10 s, 1.40 s and 0.70 s across the three positive
cases. The offline timings are sums from separate model calls under heavy
host load. Even the observed process CPU work divided by two ideal cores
exceeded the microphone and shortest owner-set gaps for the offline pairs.
Later capture can invalidate the original cause before two votes return.
These are timing comparisons against source coordinates. Paced Runtime
effects were measured for the existing v3 route above.

Retain the existing source, identity, playback and causal checks. The
smaller streaming model failed recognition and baseline preservation.
The offline pairs cleared the lexical screen and lacked timing margin.
Keep all alternatives in research and require matched paced qualification
before selecting a replacement.

The private CPU packets under `logs/runs/stop-cpu-20261029/verified-policy`
retain the workers and numeric evidence. All seven workers closed and
were reaped. The three result digests bind the retained summaries.

- `exact-owned-stop-screen-01/compact-verified-summary.json` SHA-256
  `dd78d32f15e5ce6d3ae034485576103241d061a7963afd23cf4c41a5be2ec860`.
- `june26-exact-stop-screen-01/cell/result.json` SHA-256
  `e21700056992c7a0f73dc61325eea1456f4e43f1927fed484acc47be55522787`.
- `granite-exact-owned-stop-screen-01/main-summary.json` SHA-256
  `94e0a079653def506a2c9eab24661d472f000749059a717999c5fae6a11b1996`.

## Compact models and direct paired CPU measurements

The next screen used the same 43 eligible recording spans in each repeat and
a clean `f2d3e52ca5dd46b35c5a3678679ba2fd8f6fd939` source with code identical
to `50681b1`. Each model received the full span unchanged. The two
Parakeet 110M exports use separate decoder heads of one NVIDIA checkpoint
and were screened separately against independent SenseVoice. The publisher
release SHA-256 values and per-file pins are retained in the private plans.
[Parakeet weights](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) ·
[Sherpa-ONNX CTC export](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-ctc/nemo/english.html)

| Raw pair | Mic STOP | Owner STOP | False matches on recording negatives |
| --- | ---: | ---: | ---: |
| Parakeet 110M CTC + SenseVoice | 0/1 | 2/2 | 0/40 |
| Parakeet 110M TDT + SenseVoice | 0/1 | 1/2 | 0/40 |
| Moonshine Base + SenseVoice | 0/1 | 1/2 | 0/40 |
| SenseVoice + Parakeet TDT v3 | 1/1 | 2/2 | 0/40 |

Both repeats gave identical recognition masks. CTC recovered one missed
owner-set command while preserving the existing success. It also yielded
zero raw false matches on 37 eligible stress spans per repeat. TDT 110M
and Moonshine Base recovered the same miss and lost the incumbent success.
The original microphone miss persists in all three compact models.

The CTC-first worker held both models warm and called SenseVoice only for
the four canonical first votes across 86 rows. Combined successful decode
time was 268–457 ms. Peak sampled worker-tree RSS was 757,035,008 bytes.
The SenseVoice-first worker called Parakeet v3 on six rows and recovered
every positive. Its compute took 1.062/1.106 s on the microphone command,
0.872/0.836 s on the recovered owner-set command, and 1.319/1.073 s on the
existing owner-set success. The corresponding next-input sample-coordinate
gaps were 1.10, 1.40 and 0.70 s. Peak sampled worker-tree RSS was
1,535,897,600 bytes. The larger pair still lacks timing margin.

These co-resident measurements time decode and lexical agreement.
Paced Runtime effects still require a separate qualifying run. Each CPU-only
worker closed and was reaped. Keep the model selections in research and
retain the existing complete-source, two-vote and final effect checks.

The ignored packets under `logs/runs/stop-cpu-20261029/verified-policy`
retain the plans, CPU-only workers, numeric evidence and asset pins.

- `parakeet-110m-ctc-sense-warm-pair-01/summary.json` SHA-256
  `9ade6b0a4a2f2c00d2e9114237c2e37e82a294a5db810fb0118f075d0bb991ed`.
- `sense-parakeet-v3-warm-pair-01/summary.json` SHA-256
  `6734dfaafff2b65a76a6aa28479d5bd4cdb5be1ae1bdfd0d60b10a8cef5c1645`.
- `moonshine-base-exact-stop-screen-01/main-summary.json` SHA-256
  `7948bec45a8c77b7e94c7173e2bedb3b13a6249970a85ed38f0198d2d895bee8`.
