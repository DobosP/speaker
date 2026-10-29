# ADR-0262: Share complete STOP grammar and own full-source verification

Date: 2026-10-29
Status: accepted shared grammar; source collector/worker integration pending

## Context

The model-only screen can recognize a true STOP while adding false provisional
STOP prefixes. A safer explicit CPU profile needs the original complete STOP
and a distinct complete SenseVoice STOP vote over the same full owned source.
It must not create a control by rewriting text, treating a prefix as completion,
or treating speaker identity alone as proof of intent. The recording prototype
supports this design, not physical acoustic or product qualification.

## Shared grammar checkpoint

`always_on_agent.stop_admission` supplies one pure `canonical_stop` predicate
and a monotonic `complete_stop_vote(original, verifier)` veto. Both complete
renderings must already have the existing controller-owned semantic STOP class.
Unicode-preserving words/symbols must equal the existing controller-normalized
rendering, so erased extra-language words/symbols and changed accented words
cannot create STOP. Ordinary case/punctuation and existing semantic aliases
retain their meaning. Malformed UTF-8 strings and over4096-character inputs
abstain. There is no new alias or repair list, no reference/hint input and no
`core` dependency in this control-plane module.

`stop_alias_ambiguity` checks current/recent TTS against the same existing STOP
aliases, without substring matching ordinary words. Invalid/oversized context
requires conservative ambiguity handling. A producer must additionally check
both recognizer renderings against its current/captured own-TTS context and
require actual compatible speaker verification whenever identity is required.
This helper grants no source, owner, model, playback or action authority.

The shared grammar gate passed **36 tests in0.26s**, with model-free public
strings covering all existing STOP aliases, Unicode preservation, non-STOP
prefixes, independent-vote veto and malformed TTS context. Independent peer
static review GO. No native model, microphone, playback device, runtime policy
activation or model/profile promotion ran at this checkpoint.

## Remaining source/worker implementation

The authorized source and warmed-verifier implementations are isolated on this
branch and will receive their own exact-source verification and appended record
before integration. The parent owns Sherpa/media/FileReplay/profile hooks and
all physical admission/publication gates. This shared checkpoint does not claim
those product paths already use the new source/worker or that a live test passes.

## Full-source collector and warmed verifier checkpoint

`core/engines/_verified_stop.py` now owns a bounded contiguous real-ASR burst
collector with a fresh CONTROL-stream decoder port on the existing primary
model/capture owner. Gate PCM and its rate remain separate from intent PCM.
The root-owned physical-source channel is shared with ordinary ASR; register
one cause per burst using the earliest retained reader context/sequence, outside
all collector/model/engine locks, and recheck source after registration.
No model constructor, ordinary ASR queue or runtime input fence is used here.

The live collector completes only at the existing three-real-quiet boundary or
an owned native endpoint with all decoder-budget work complete. It never pads,
crops a live prefix, strips a folded base, or treats a duration/flush as intent
completion. Gaps, trims, folds, domain/source changes, overflow and budget
cutoffs abstain until a fresh owned boundary. Ambiguous stream construction or
retirement quarantines the exact source/handle and blocks successor collectors.
The caller must provide metadata-only origin receipts, not whole captured-frame
PCM hidden in an origin object. Completed candidates bind original text and full
ASR/gate bytes; the worker rejects changed/prefix-cloned payloads.

One persistent verifier worker owns at most one entered call plus the latest
pending candidate. It borrows the already-selected warm SenseVoice lease;
`EndpointModelLease.try_run_warmed` acquires only a nonblocking operation slot,
never calls the loader, and returns decoded/cold/busy/retired/error. The new
SenseVoice facade prepares full owned PCM with its existing VHQ resampler when
needed, preserving the capture/AEC/speaker domain. Original `run` and regular
`transcribe` bodies are unchanged. Source predicates run outside lease state
locks before native boundaries. Only unentered BUSY may be retried within a
bounded wait; an accepted candidate's job receipt cannot be reused after worker
restart. Entered handles/PCM survive revocation until native return.

The worker checks source/cause/own-job liveness before and after verification
and before a synchronous publisher, with no external callback under its lock.
It emits only a confirmed vote or an aggregate abstention; the root publisher
still owns actual floor, strict speaker identity when ambiguous/multivoice,
current/recent TTS alias checks, original source/playback proof and atomic
runtime cause claim. Closing/reentrant stop never self-joins or frees models.
Uncertain worker launch/terminal remains retained and prevents replacement.
`revoke` and `wait_idle` settle only this worker's provisional work and never
retire/reload the shared model or disturb ordinary final-ASR work.

## Explicit FileReplay source-complete contract

The root separately approved a default-disabled replay-only SOURCE_COMPLETE
path. Every owned frame must have FILE_REPLAY origin; retain the entire bounded
caller source and verify its exact expected sample count before the fixed port's
`finish_source` call. Its existing lexical transport tail may finish decoding,
but those synthetic samples never enter owned PCM/proof and never establish
ASR_ENDPOINT/native-EOU authority. The output is explicitly SOURCE_COMPLETE;
runtime must accept that kind only for FileReplay. Live capture never enables
this flag. An unowned `flush` abstains instead of inventing a boundary.

## Verification and limits of this checkpoint

Final affected fake gate: **184 passed in2.48s**, covering source/worker/warm
ports/shared grammar/causal DTOs plus existing endpoint lease, SenseVoice and
Qwen adapter regressions. Scope includes real preroll/quiet source bytes,
source/domain/gap/trim/fold/overflow/budget rejection, source swaps around
registration/native entry, separate48k gate data and full-wave resampling,
blocked warm/retirement, one active/latest pending, Qwen independence,
revocation while entered, exact data lifetime, reentrant close, uncertain
launch/cleanup, one-use jobs, callback lock safety and private representations.
An earlier expanded139-pass/2-failure fake run had two fixture errors: a custom
non-RLock effect mock rejected by the foundation, and a retirement mock that
returned False instead of the port's required None. Correcting those fake
expectations changed no production behavior; the successful complete successor
is retained. Scoped Ruff E9/F63/F7/F82, whitespace and docs checks pass.

This is source-only integration evidence. Sherpa/media/FileReplay wiring,
strict profile installation, effectful/native recording qualification and full
combined logic checks remain parent-owned. No microphone, playback device,
model inference, acoustic/live validation or default activation ran in this
implementation lane. Original rejected model-only screens are not promoted by
these fake tests or the distinct replay completion contract.


## Capture-owner adapter and immutable source interpretation

The separate `core/engines/_sherpa_verified_stop.py` adapter now observes every
real pre-KWS ASR/gate block, including while TTS plays. It owns one independent
small Silero VAD state over the existing model file, with CPU1/16k feature input
and only a data resampler when the existing capture domain differs. Capture,
AEC and enrolled-speaker domains remain unchanged. This adds VAD-state/native
allocation overhead; no ASR or SenseVoice model is duplicated/reloaded. The
CONTROL stream is fresh on the already-loaded exact primary owner. Its bounded
64-step decoder returns no hypothesis after exhaustion. This live adapter
**deliberately provides no native-EOU authority**: completion requires three
real VAD-quiet blocks; it never flushes, pads or uses forced-duration endpoints.

Ordinary speech registers the same earliest retained reader context/sequence
independently of STOP readiness, preserving the first utterance before any quiet
boundary. The bounded32-interval map supplies original causes to ordinary finals
and qualified generic barge-in; ambiguous lookup abstains. Real preroll is the
maximum of final-ASR preroll (default800ms), configured barge preroll and300ms.
No processing-time context is substituted for reader-time context. Physical
source/domain/sequence discontinuities revoke the worker, close the old source
channel, retire the CONTROL collector on its owner, and open a new channel.
The triggering old-context block is dropped; no old ordinary cause remains
admittable. External managed-owner rotation must call `reset_on_owner` before
retiring streams and `bind_decoder` afterward.

Original immutable origins contain only capture/context metadata, original
lineage/revision and bounded TTS strings. CapturedBlock, effect leases, PCM and
far-reference arrays are not retained through metadata. Initial lineage records
UNKNOWN endpoint reason; the separate completed-boundary proof supplies VAD_END.
Hardware capture-current failure is unconditional; Runtime input-epoch cause
preservation never substitutes for a hardware fence. Original active-playback
identity is checked, while idle-to-speaking completion of older ordinary ASR
alone does not rebase or invalidate the newer cause. Publisher-side current TTS,
physical floor and strict identity checks remain parent-owned.

Candidate interpretation now binds full ndarray identities, dtype/shape/strides,
rates, source ranges, boundary, cause/source/domain/origin identities and hashes
to the original one-use receipt. Array reinterpretation and dataclass replacement
of ownership metadata fail before native entry. An explicit stable origin token
allows metadata-only snapshots from one trusted source envelope; changing a
generic origin without that envelope invalidates continuity. One latched safe
health metric per run reports uncertain source ownership or a cold/retired warm
verifier. Metrics run outside locks, carry no private details and grant no input
or playback authority; ordinary proposal abstentions remain aggregate counters.

Affected model-free gate after adapter/integrity/health changes: **214 passed
in3.18s** across9files. It includes first-utterance cause availability, real
preroll/quiet and same PCM at the voter, source-channel revocation, missing/stale
reader context, PCM-free origins, exact capture-owner teardown, same worker/VAD
across reset, unrelated input/capture epochs, full-frame geometry, bounded cause
history, budget exhaustion and latched unavailable health without input effects.
The first expanded run was87pass/1failure because the existing prefix-forgery
fixture expected a worker rejection after construction; the stronger receipt
now rejects the same forgery at construction. A later210pass/1failure exposed
floating endpoint overlap in an adjacent-burst fixture; conservative half-open
clock boundaries now abstain at the previous endpoint rather than alias causes.
No acoustic/native/live qualification or default/profile activation is claimed.


## Reader-context rollover correction (2026-10-30)

A deterministic pre-native review found that idle preroll retained the preceding
ReaderContext after STOP or explicit input replaced it. With fewer than800ms of
new quiet, the next utterance's first voiced frame could attempt registration
using stale quiet and be lost. A queued old-context voiced block could also fail
registration and then incorrectly acquire a new cause on its following fresh
frame, rebasing an ongoing physical burst after explicit input.

The capture owner now observes context identity changes separately from source
continuity. Idle old-context preroll is dropped in both the helper and collector;
the first new ordinary voiced frame can register at its own original onset.
STOP eligibility requires three new real quiet blocks; old/queued quiet cannot
supply them. This never closes/reopens the physical source channel and never
substitutes the processing-time context into a captured frame.

An ongoing exact cause preserved across its own qualified barge-in remains the
same cause with the same full PCM and stream. A revoked or unregistrable voiced
burst remains held under its old cause (or no cause), through continued voiced
frames, until three real quiet blocks end it. New explicit input winning during
registration receives the same hold treatment. Ordinary old finals remain
unadmittable; the subsequent separate burst can register using its own retained
fresh reader coordinates. Pending verification still checks registry cause
liveness; no model reload, ordinary final-stage retirement, input fence or new
control authority is introduced.

The new probes first reproduced **4 failures/25 passes in0.51s** on4c0269:
three first-onset losses after0/1/2 fresh quiet blocks and one queued-voice
rebase. Final affected nine-file fake gate: **226 passed in2.07s**, including
source-level stale quiet rejection, same-cause own-barge full-PCM retention,
revoked-continuation hold and registration-time explicit-input race recovery.
Scoped Ruff/whitespace/docs checks pass. Product/native qualification remains
pending and no recording inference or live/device test ran in this correction.
