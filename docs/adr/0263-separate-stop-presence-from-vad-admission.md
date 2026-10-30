# ADR-0263: Separate STOP observation from ordinary VAD admission

Date: 2026-10-30
Status: accepted for experimental implementation; source qualification pending

## Evidence and scope

The frozen B11 research packet ran on CPU0,2 with a4GiB sampled process-tree
bound, no GPU/audio devices or network. Both repeats of all43 original files,
the separately generated public32 stream and a fixed25.031875s duration stress
matched native Silero admission/queue behavior exactly. Independent accounting
recomputed13,262 probability windows and4,288 block decisions with no differences;
17 forced-duration blocks were actually observed in each stress repeat.

The two public onset misses had peak speech probabilities.998115 and.994464,
but their longest positive run had8 windows:256ms of coverage and224ms between
the first and last window-end clocks. Native250ms admission needs a later
positive window. Thus the misses have strong acoustic evidence; lowering the
speech-confidence threshold or ordinary minimum speech duration is unnecessary.
The third public miss had13 consecutive positive windows and native admission,
but no canonical STOP transcript. Beam4 and beam8 both remained6/9 agreements,
with0/23 false agreements, in both repeats. Beam8 is not adopted.

The packet is private under
`logs/runs/stop-cpu-20261029/verified-policy/raw-beam-research-01/`.
Plan SHA:04236208a1463e0b7e129269e31c0d50c201ca3999801b9cc9bb8d9c91e1cd3b.
Report SHA:c270dc089b468aa80718ab9d0f4e3738f02e5f2b146d4c36049dbdb75399066f.
Independent review SHA:ad46191ed092e2d05a677dea240e1900508087a36f668ec0db4757901791fc6a.
This is VAD parity and source-agreement research, not Runtime STOP effects,
physical echo, microphone or live qualification. Original files were not padded,
resampled, clipped or completed at EOF. Generated stimulus remains separately
labelled. Existing Owner accuracy and ordinary-cancellation tradeoffs remain.

## Experimental decision

An explicit `qwen-sensevoice-cpu-v3` profile may select
`asr_stop_observer=silero_raw_v4` alongside `complete_source_v1`. It keeps the
pinned Giga CPU2 beam4 model, Qwen final primary, independent SenseVoice voter,
existing grammar and every final control safeguard. Old profile bodies/digests
and default selections remain intact. Applying v2 clears a preceding raw
observer choice so that choice cannot escape its declared profile identity.

The observer uses the same pinned1,807,522-byte Silero v4 model with exact
512-sample windows, native h/c state and CPU-only sequential ORT1-thread
inference. It replaces only the strict STOP observer; ordinary ASR retains its
native VAD and250ms admission. The optional CPU dependency is recorded in
`requirements-stop-cpu.txt`; no package is installed by this change.

Only the existing logical16k input with100ms blocks is eligible initially. Selection/readiness
refuse other logical rates or chunk timing instead of changing capture, AEC or enrolled-speaker
domains. Physical capture may still use the existing upstream48k-to16k frontend.
Missing/incompatible pinned VAD or CPU runtime fails before native ASR/capture.

Raw presence is observation only. Full-source authorization still requires
the original complete canonical Giga transcript and an independent complete
canonical SenseVoice vote over the identical real PCM, plus the unchanged
source/floor/speaker/own-TTS/currentness and atomic Runtime cause claim.
No alias, spelling repair, model hint, partial control or synthetic completion
is introduced. A better raw probability cannot itself stop or admit input.

## Producer requirements before qualification

Preserve unknown, potential speech, proven quiet, natural release and forced
invalidation separately. A Boolean native false or incomplete window is not
quiet proof. Initial quiet requires real consecutive low-probability windows at
the unchanged negative threshold for the full silence interval. Preserve exact
native hysteresis/pending-end semantics and the extra three real quiet blocks.
Partial/short frames additionally cannot reduce those quiet samples below300ms.
Every forced-duration altered-threshold burst is ineligible; only fresh normal
quiet can recover eligibility. Midband/unknown prefixes cannot be cropped into
a qualified STOP suffix.

Defer owned frames until completed windows cover their ends, with bounded
buffers and separate arrival/emission cursors. Preserve earliest immutable
reader/capture metadata across carry and use all overlapping window evidence.
EOF leaves incomplete frames unclassified. Positive observations must withhold
older STOP work promptly without admitting a generation or playback effect.
Preserve the exact still-live own-barge cause across its own context promotion;
explicit/unrelated context changes must not rebase an old physical burst.

Already-proven continuous physical quiet can cross an input-context change as
DATA when there is no pending/active voice, unknown prefix, forced or physical
taint. Keep its acoustic history, drop old-context preroll PCM and still require
three fully classified fresh-context quiet frames. Actual STOP advances its
input epoch; a headless fixture must not add another advance merely to rearm.

Playing-origin raw STOP work may continue through exactly its own preserved
barge cut. The read-only `InputObservationPort.is_preserved` checks the exact
audio cause, its original reader object, one actual promotion and every current
STOP fence. Query outside model/generation locks, then require the identical
playback generation, exactly one speak-generation advance and the stop flag.
No new Runtime action or weaker hardware/source check is introduced. New
playback invalidates STOP eligibility while continuous ordinary speech keeps
its physical cause; a physical gap revokes that cause before native cleanup.

Physical gaps/invalid PCM revoke the causal channel before uncertain native
retirement and require a fresh boundary. Native failure latches unavailable;
it cannot reload/retry into a successor. Finite DSP overshoot is passed unchanged
to the same model, with no hidden clipping or scaling.

## Verification state

The profile/preflight/installer and adjacent readiness/capture/setup gate passed
363 tests; the added dependency-refusal/installer cases passed in the30-test
raw-profile gate. The first adjacent run had one expected profile-enumeration
fixture failure; its exact supported-name list now includes v3. All old profile
identity checks remain. Scoped Ruff and whitespace checks pass.

Producer implementation, independent safety review, full logic gate and actual
source-end STOP/false-trigger/latency benchmarks remain required. No v3 model
run, default/profile activation, microphone, doctor or live test is claimed.

## Raw Qwen/Sense alternative screen

A separate frozen-B11 CPU experiment decoded32 fixed generated public-component
intervals with800ms of their existing declared quiet on each side. Raw Qwen and
raw Sense outputs were independent and unhinted; no selected/repaired text,
natural-EOU proof, Runtime effect or original-recording claim was made.
Both repeats gave Qwen8/9 and Sense8/9, with disjoint misses; their required
agreement was7/9 with0/23 false. Sense vetoed the public cancel case that Qwen
recognized. This pair is not adopted as a remedy and its veto stays intact.

Successful pair sequential compute, n7 per repeat: p50/p95 2.007/2.443s and
2.000/3.193s. Startup4.341s; peak1.412GiB, CPU0,2; every model/worker closed and
was reaped. These are generated-input compute times, not live response latency.
Report SHA:4cdf3922e7774dead320f30da53bab65710a36b70e66ca416f1003f12d230397.
Summary SHA:a12266681748cbd32a9e28d3fdbed95eb5754c936d118762ed55e681c1c0c1b0.
An initial parent-affinity preflight failure occurred before any child/model;
its receipt and empty directory were retained separately before the identical
frozen run used the correct parent affinity. No quality result was selected away.

## Producer and scripted-effect implementation checkpoint

The core implementation passed314 affected fake tests in5.72s, including67
raw-source cases. Independent review passed150 pure cases in4.15s and found no
remaining producer issue. Deferred actions are one-use/FIFO, closed source
geometry and PCM hashes are bound to the original unit, and shared frame
validation rejects synthetic/cropped/folded/discontinuous data before inference.
The original engine publisher remains unchanged. A raw-only wrapper can add
vetoes for immutable captured speaker/TTS constraints from every source frame;
it cannot supply owner authority or upgrade a rejected publication.

All-quiet preroll may retain an older playback context. The immutable first
potential-speech playback anchor supplies only generation-currentness facts;
original origin, lineage, PCM, identity and TTS evidence remain untouched.
Playback changes during potential/voiced input still veto STOP, while ordinary
ASR keeps its physical cause. Captured constraints cannot disappear merely
because the current/recent TTS ring changes.

The new scripted source-effect harness uses the actual managed decoder owner,
helper, publisher, Runtime registry, scheduler and exact tracked null-output
receipts. It creates no candidate/vote/verified result or voice lineage itself.
Its output facet uses actual generation claims and tracks starts/cuts atomically;
callbacks stay outside receipt locks. STOP-induced epoch changes remain real;
fixture rearming adds none. A positive requires verified STOP_APPLIED, the exact
seed's cancellation and its fragment's cut. Every negative semantic STOP counts
as false even when no seed is available. Health/cleanup errors refuse execution.

The configured lazy speaker capability and settings remain intact. Actual
unverified SCRIPTED-route authority defers enrollment trust; this gives UNKNOWN
identity and cold room floors, not physical owner/calibration equivalence.
Unsupported mandatory identity recipes refuse before model execution. The
focused source/output/tool gate passed91 tests in23.12s after correcting one
race fixture: source generation now rotates only after a read-only EOF-observed
event while the verifier stays blocked. That event cannot complete an input.

Full logic and native source/effect qualification remain pending at this
checkpoint. No original waveform is modified or completed at EOF. Separately
declared generated Mic6/Owner37 sequences preserve full component PCM with
fixed pauses; their provenance does not establish original or physical quiet.

## Pre-native contract correction

The full CI-shaped logic gate onbfadeb9 passed13,671 tests,41 skipped and9
inherited warnings in289.47s. It used read-only code, private temporary logs,
a minimal CPU environment and no network/GPU/audio devices. Log SHA:
e47c6d8f6b2b784240a61801843e87d57fc72771d359dcbd513eb58893fc8d1d.

Metadata preflight then found one of61 existing synthetic stress clips has
finite float32 magnitude1.4631472826. The production inferencer already accepts
finite DSP overshoot unchanged; the source-effect fixture had unnecessarily
copied the narrower research-observer unit-range check. Only that harness check
is removed. No decoder, confidence, identity, boundary or controller guard is
changed, and no sample is clipped, rescaled, replaced or excluded. The focused
source/output contract gate passed33 tests, including9 new bit-exact overshoot
and nonfinite/type/rank/size refusal cases. No native results had been observed.
The source gets a new freeze and full-gate receipt before model execution.
