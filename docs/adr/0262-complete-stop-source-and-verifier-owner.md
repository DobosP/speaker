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
