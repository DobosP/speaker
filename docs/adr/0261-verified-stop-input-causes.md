# ADR-0261: Preserve causal input identity across verified STOP work

Date: 2026-10-29
Status: protocol and opt-in controller software accepted; combined source/product qualification pending

## Context

A provisional STOP must not advance input generations, acoustic revision water
marks, preprocessing or ordinary ASR retirement. Yet a valid complete STOP must
still cancel an older ordinary ASR request whose final happens to promote its
numeric generation while verification runs. Comparing the later control to a
fresh consumer generation cannot distinguish that promotion from a genuinely
newer user input. Scalar rebasing is not authority.

ADR-0260 remains the unchanged legacy/default provenance path. This decision
adds a separate opt-in foundation; no runtime mode is enabled by this phase.
The completed linguistic veto experiment is research evidence only: all accepted
STOPs used forced replay completion, not microphone/VAD source authority.

## Protocol foundation

`always_on_agent.input_causes.InputCauseRegistry` owns opaque `SourceCause`
objects in one finite registry (default64, maximum1024). `InputObservationPort`
is the producer view. Readers copy its `context_cell.value` immutable
`ReaderContext` plus their already-owned sequence before reading/retaining
frames. This property read takes no registry lock or arbitrary callback.
Register one actual burst later using its **earliest retained** context/sequence;
quiet frames never register a cause. Do not stamp delayed/preroll audio with the
context at model dequeue or completion.

`open_channel`/`close_channel` invalidate the old source incarnation. Explicit
typed/manual reservation immediately advances the context barrier. Captured old
contexts cannot register new audio afterward. Ordinary audio registration and
admission do not change the cell. Same-channel audio cause order uses the
original reader sequence within its context; registration can occur out of
order without relabelling older audio as newer.

Observation is not admission. Registering B may withhold older STOP proposals,
but ordinary A may still admit/promote its **same cause** while B is unvalidated.
`admit(A)` checks only newer admitted/reserved causes. `is_live(B)` and the
privileged one-shot `claim_stop(B)` additionally refuse a newer observed burst.
Neither operation manufactures numeric runtime generations or owner/action
trust. The producer port exposes no admit, epoch-advance or claim method.

Explicit causes are never voice STOP claims. An audio device reset does not
discard the current same-epoch reserved explicit input unrelated to that device;
old audio tickets and queued frame contexts are still revoked. Advancing the
input epoch revokes all causes except the exact current audio cause explicitly
preserved for its own accepted barge continuation. Preservation is once-only;
other/older/explicit causes cannot borrow that epoch. Exact cause identity stays
stable through ordinary generation promotions and that own-barge continuation.
Eviction uses source order plus a replay floor; missing/evicted objects, copied
objects, forged contexts, wrong registry/session, duplicates and retired sources
fail closed. Numeric fields alone can never recreate an evicted ticket.

## Engine DTOs

Append optional `input_cause` to `FinalTranscript` and `AcousticSignal`, retaining
all established positional arguments. Add `StopBoundaryKind` members
`ASR_ENDPOINT`, `VAD_END`, `SOURCE_COMPLETE` and `VerifiedStopResult` with original
raw/voter strings excluded from repr, original acoustic lineage/revision, opaque
cause, complete-boundary kind, owned sample count/rate and explicit speaker
verdict. Fields are structurally validated; a DTO itself grants no authority.
A bounded-source enum does not turn an always-listening microphone EOF/tail into
an owned boundary.

Append `EngineCallbacks.input_observer` and synchronous boolean-returning
`on_verified_stop_result`. Only runtime may atomically claim a verified proposal
once every causal/source/current/grammar/producer proof passes. Producer-owned
floor, speaker and own-TTS checks remain necessary. No LLM/final queue, semantic
partial publication, generic command-map route or consumer rescoping may be used
as a substitute. Runtime wiring is a separately reviewed successor to this
small protocol checkpoint.

## Verification and limits

The foundation/DTO fake gate passed **45 tests in0.45s**; scoped Ruff and
whitespace checks passed. It covers older ordinary ASR promotion during newer
STOP verification, observed-but-unadmitted newer audio, explicit arrival and
old preroll, source/epoch/registry resets, exact duplicate identity, eviction,
scalar reconstruction refusal, own-barge continuation, read-only lock-free
cell access and repr-safe DTO validation. An initial DTO fixture used positional
AcousticSpan arguments incorrectly: two tests failed before fixture correction;
negative DTO cases now construct a valid source fixture before checking rejection.
No model, audio device, capture, actual source authority, product policy or live
behavior was exercised or enabled. Independent review and strict runtime/event
wiring remain pending before any combined adoption.

## Foundation source and effect synchronization follow-up

Independent source review found that an uninitialized `channel=None` compared
equal to the registry's absent channel and could mint an ordinary-admittable
unbound observation. Registration now requires the exact issued SourceChannel
type and current non-null identity before any lookup; None/forged channels
abstain. This never qualified as a voice claim, and no runtime mode was enabled.

The registry optionally accepts the runtime's trusted existing terminal RLock.
Every mutation, including processor-side burst registration/source lifecycle,
serializes effect-lock then short registry-lock. Thus a newer explicit
reservation cannot enter between an older STOP claim and its epoch/cancellation
commit and be silently cleared. It waits, then reserves its own fresh context.
Old buffered frame contexts waiting across that epoch conservatively abstain;
they are never retagged. Pure `is_live` takes only the short registry lock;
reader cell access still takes neither lock. Producers must call mutating port
methods outside collector/engine/model locks, then recheck their own source.
No registry lock is held over a callback, model call or cancellation effect.

The revised foundation/DTO gate passed **48 tests in0.76s**, with scoped Ruff
and whitespace clean. Two barrier-controlled thread tests cover queued explicit
intent preservation and observed stale-frame refusal across a held effect
section. Runtime supplies the shared lock only in the future opt-in mode.


## Opt-in controller wiring checkpoint

`VoiceRuntime(verified_stop_required=True)` exposes the observation port and
synchronous verified-result callback. Its default remains False. Strict raw
voice partials, aborts and original STOP finals become UI-only observations
before Runtime, EventBus or Supervisor revision/high-water/semantic processing.
Legacy voice string and command/KWS callbacks cannot claim manual authority.
Ordinary admitted finals retain echo, conversation, origin and owner boundaries;
their causal admission follows pure acoustic preflight and dynamic rejection
checks. Stale rejected-owner finals cannot clear a newer grant or advance the
admitted cause. Ordinary ASR promotion does not invalidate a newer STOP cause.

The complete callback uses the shared ADR-0262 lossless grammar and validates
source-boundary kind, rate/carrier bounds, speaker rejection, dynamic self-echo,
current source cause and original acoustic revision under the existing terminal
effect lock. SOURCE_COMPLETE is restricted to FILE_REPLAY. Pure acoustic
preflight runs before one-use cause claim, then final revision acceptance and
closed STOP effects run in that same section. No queue, LLM, command-map lookup,
owner/action bit or previous-final metadata grants this authority.

Supervisor epoch changes update the registry under the same lock; a single
accepted generic barge may preserve only its own continuing audio cause.
Explicit manual reservation, mapping and effect share one section, so an older
command cannot cancel typed intent admitted during a mapping gap. Existing
explicit semantic aliases remain available. STOP_APPLIED is a data-only trace
published after completed command/analyzer/verified effects, with fixed reasons
command_stop/analyzer_stop/verified_stop. It never fences a span, enters analyzer
state or clears grants; legacy control acknowledgments remain compatible.

The final nine-file model-free gate passed **369 tests in14.71s**, including
37 new controller cases, with scoped Ruff and whitespace clean. The earlier
363-test gate predates the last stale-proof/manual-race/effect-receipt cases.
One intermediate expanded run exposed a closed EventKind fixture needing the
two declared data kinds; its corrected gate passed. These checks use fake
engines and real controller cancellation only. They prove neither hardware
source ownership, model quality, acoustic end-of-utterance, live self-echo nor
physical playback latency. Capture/worker/publisher integration, independent
review and the combined effectful recorded gate remain required; no default
profile or live session is enabled here.
