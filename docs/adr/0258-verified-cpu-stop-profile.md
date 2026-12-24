# ADR-0258: Add an explicit CPU profile with complete-source STOP verification

Date: 2026-10-29
Status: accepted as an explicit opt-in; recorded qualification is red and live start is refused (ADR-0267)

## Context

The current narrow streaming model misses the three STOP commands in the two
old recording cohorts. Its transient hypotheses can also make ordinary longer
speech look like STOP. Merely changing weights or beam width improves some
recognition while introducing different false controls. Counts alone conceal
those newly introduced false cases. The owner requires CPU-only operation and
recording qualification before any live microphone test.

ADR-0259 fixes already-known self-echo partial admission. ADR-0260 binds legacy
partial STOP to its own input observation rather than a previous ordinary final.
Neither repair turns a partial hypothesis into proof that a complete command
ended. ADR-0261 defines separate causal observation, admission and actuation;
ADR-0262 owns the complete-source collector and shared warmed-verifier worker.

## Decision

Add a separately named `qwen-sensevoice-cpu-v2` profile. Keep all existing
profile bodies and hashes, selected/default settings, enrollment and unrelated
local overlay keys. Installation only adds the optional profile; selecting it
is a separate explicit session choice. No old profile silently acquires a new
model or control meaning.

The new recipe pins the matching ALL-INT8 encoder, decoder, joiner and tokens
from the LibriSpeech+GigaSpeech English Zipformer export dated2023-06-21, fixed
CPU provider, two requested ASR threads, modified beam search and four active
paths. These are broader older weights, not a new2026 model launch. Verify all
four sizes and SHA-256 hashes before entering native construction. No hotwords,
recording references or command-biased decoding are allowed in this recipe.
The fixed model uses16kHz spectral features; a different capture/AEC/enrollment
rate remains unchanged and is passed honestly to waveform acceptance.

Preserve the existing Qwen primary plus independent SenseVoice final selector
and the0.5s ordinary final minimum. Controls have a separate lane: an original
complete streaming rendering must already be a canonical semantic STOP, and
SenseVoice must independently return a complete STOP over exactly the same
full owned PCM. The second recognizer may only veto; it cannot create STOP
from ordinary text, a selected Qwen correction, a repaired prefix or an empty
stream. The shared Unicode-preserving grammar refuses text whose extra words,
numbers or symbols would disappear in controller normalization.

In this explicit mode, all raw voice partials are nonsemantic observations.
They do not advance acoustic policy high-water, reserve/admit an input, cancel
work, clear conversational grants or drive the intent analyzer. Unconfirmed
STOP finals, voice KWS/command callbacks and short STOP word-cut/confirm/tail
shortcuts likewise cannot apply control. A STOP proposal never enters the
ordinary bounded ASR queue and cannot evict an earlier ordinary final. Qualified
ordinary talk-over and explicit local text/manual controls retain their paths.

Use one physical-source observation channel shared by ordinary ASR and control.
The native reader snapshots an immutable causal context before its blocking
read, without acquiring the runtime's effect lock or invoking a callback.
The capture owner registers a burst using its earliest retained real frame;
newer unadmitted audio withholds older STOP proposals but cannot cancel or
retire older ordinary ASR. Numeric final-generation promotion does not replace
a newer source cause. Explicit new input, source/epoch resets and eviction
revoke old causes. Only the synchronous runtime claim may apply cancellation,
with the claim and terminal effects serialized together. An applied STOP trace
is observational data, so delayed trace delivery cannot invalidate newer work.

The live producer keeps full contiguous real intent PCM separately from the
NS-on floor/speaker PCM. It never borrows the deliberately cropped, folded or
zero-flushed word-cut suffix. Its extra CONTROL stream uses the existing online
model and its exact capture-thread owner. A small independent VAD state is
needed because the legacy branch-owned VAD is not advanced uniformly at this
earlier full-source tap; it does not change the existing primary VAD's state.
Gaps, domain changes, trimming, overflow, incomplete decode budgets and
uncertain native stream lifecycle fail closed. No synthetic flush or live EOF
is completion authority.

One bounded worker shares the already warmed SenseVoice lease. Cold, busy,
retired, unavailable and failed voters abstain. The worker neither lazily loads
a model nor retires ordinary ASR, spawns per command, retries an entered native
call or makes a runtime input claim. An entered call retains its exact source
and model ownership until native return; the latest pending proposal is bounded.

At publication, retain source/capture/playback and domain checks, the original
acoustic lineage/revision, NS-on floor and speaker gates. A rejected identity
cannot become control through loudness rescue. Compare both recognizer
renderings and all existing STOP aliases against captured and current/recent
assistant speech. Ambiguity, an actual enrolled input filter, or configured
mandatory playback speaker authority requires a current compatible finite
speaker receipt at unchanged thresholds. The default input-filter flag alone
does not require enrollment when no gate is enrolled; unambiguous novel speech
remains usable without enrollment. Speaker identity never proves standalone
intent and never grants the STOP transcript broader owner/action trust.

FileReplay has a distinct explicit complete-file contract. Only its declared
caller-owned PCM may enter the proof; its existing lexical transport tail is
excluded from owned samples. Completion is `SOURCE_COMPLETE` with FILE_REPLAY
lineage, never a native or physical end-of-utterance claim. The runtime refuses
that boundary for live, remote or scripted acoustic spans. Diagnostic
`evaluate_samples` remains callback/effect-free. FileReplay ordering and null
output effects must be named honestly in any benchmark report.

All inference and recordings remain machine-local, with no CUDA dependency or
raw-audio upload. This preserves `docs/target_architecture.md` section9.7 and
ADR-0097. No microphone, doctor, physical playback, mobile or other-OS test is
implied by this change.

## Qualification plan and current software checks

Compare the old profile and explicit v2 on the same final integrated source,
same original Mic6 and Owner37 recordings, fixed public semantic32 and existing
synthetic stress61, two repeats, separately reported. Bind code, configuration,
model assets, source PCM, scorer and resource envelope. Report recognized and
actually applied STOP separately, false semantic STOP, ordinary preemption,
missing/failed votes, computation latency and peak process-tree memory. Null
output and a local blocked assistant capability isolate cancellation effects;
they do not measure a real LLM, TTS first audio or DAC latency. Replay completion
is not physical speech-end latency or acoustic echo validation.

Initial root gates passed325/1skipped for legacy barge/confirm/KWS/final-worker/
model/decode-owner paths,46 for profile/reader/media contracts, and140 for the
combined source/warm grammar/profile/reader/fast-path matrix before the last
feature-rate and speaker-publication refinements. Independent final review,
full logic CI, exact-source effect benchmarks and real-frame completion
diagnostics remain required before software/recording acceptance. Live open-
speaker A/B remains a later owner session.

## Integrated source-freeze checkpoint

The strict recipe does not construct an unused KWS model. Prefix hits must not
consume ordinary confirmation/mode utterances before complete ASR classification;
other controls continue through their ordinary final paths. Explicit software
command aliases remain available. Existing profiles retain their KWS behavior.
The configured actually-enrolled speaker filter warms synchronously after capture
domain resolution and refuses readiness if its compatible receipt is unavailable.
No enrollment is required merely by the default input-filter flag. Publication
rechecks newly enabled filtering/enrollment as well as TTS and captured authority.

The integrated25-file targeted gate reached762passes/1skip with one failure: a
source-inventory metadata fixture expected34files after six transitive producer
sources were added. Its expectation now40 and explicit six-path inclusion
regressions pass2/2. Root's subsequent strict-KWS/readiness slice passed238tests;
independent publisher matrix passed20, and actual CONTROL-role/decode-budget
tests4passed. All changed Python sources parse and scoped Ruff/whitespace/docs
checks pass. Native recorded qualification and full logic CI remain pending.

The native runner uses the actual concurrent controller bus for both profiles,
with a deliberately blocked local capability and held null output. Warm startup
phases are timed separately. A complete effect requires semantic STOP applied,
original provider cancellation and a null-output cut; attempted callbacks and
ordinary request preemption are separate. Per-repeat private outcome masks bind
ordered sources so counts cannot conceal losing an old correct positive or
introducing a different false case. Source/config/model/corpus/scorer metadata
will be frozen prospectively, with both repeats retained and no best-run choice.

A separate real-frame diagnostic uses the actual managed owner, source helper,
Silero VAD and warm SenseVoice voter with simulated hardware metadata. It uses
no Qwen/Runtime/output effects, invented initial quiet, caller EOF commitment or
synthetic tail. The actual live CONTROL adapter deliberately never treats native
endpoint/duration guesses as authority: completion is real VAD quiet3 only.
A complete-file replay pass therefore cannot substitute for this diagnostic.

## Metadata preparation amendment before any native run

The first metadata-only preparation on1c3146a stopped before inference because
the older shared benchmark reader requires a single filesystem link. The pinned
6,001,680-byte Qwen CPU library legitimately has two cache hardlinks; all model
bytes still match their validators. A dedicated model-only reader now binds
regular bounded bytes and stable dev/inode/mode/link-count/size/mtime/ctime across
named/open/after checks. All model aliases are read-only inside the worker.
The audio/scorer single-link readers and application model pins are unchanged;
no duplicate model copy or model/configuration/threshold change was introduced.
Six targeted hardlink regressions raise the runner fake gate to46passes.

ADR0262's pre-native rollover correction is integrated: stale idle context no
longer drops first new ordinary speech or lets old continued voice acquire a
new cause. The integrated ten-file source/controller/measurement gate now passes
265tests in5.18s, including exact own-barge preservation and source revocation.
No native recording inference or live test preceded these amendments.

## Native setup attestation correction

The first isolated grid on52cb521 stopped in the first Mic6 cell before the
recording replay loop. Model construction/warm completed under the monitored
CPU envelope; the benchmark then read the online provider-config property from
the offline SenseVoice configuration. Sherpa1.13.3 exposes these differently:
online `model_config.provider_config.provider`, offline `model_config.provider`.
A no-text localization run confirmed that exact AttributeError call site.
The verifier attestation now reads the actual offline field, retaining CPU2
validation. A regression uses the installed C++ model-configuration types
without loading any weights; the runner gate passes47tests in0.85s.

The failed grid and localization both exited/reaped, with zero affinity
violations/unknown samples, peak sampled process-tree RSS below1.71GB and
maximum sample gaps below38ms. They supply setup evidence only, not recognition
results. The failed packet and original prospective envelope remain history.
The revised source and input packet must be frozen again before recorded
qualification; no decoder/model/corpus/control threshold changed for this fix.

## Independent-recording stream isolation

A static transport review during effects-02 found the logical case reset did not
replace the ordinary online stream. Sherpa Reset serves successive utterances
and can retain encoder state; it cannot establish pristine state for unrelated
recording files. The grid was interrupted after its first cell, before any
quality values were reviewed or used to change a parameter. The interrupted
child was killed/reaped and earlier packets remain superseded history.

The explicit recorded-source reset now creates a fresh ordinary stream for
BOTH profiles via the existing resident recognizer. The strict CONTROL stream
was already fresh per source. No ASR model/lease reload, inner endpoint change,
data-only decoder AST change or live pipeline change follows. The effect
session asserts object replacement while model identities remain unchanged;
source reports explicitly attest fresh_primary_stream_per_case. Focused
transport/effects/runner68tests pass2.66s; independent methodology review GO.
Native comparison must be rerun from its amended prospective source packet.

## Full logic inventory and isolated logging follow-up

The first full CI-shaped gate on a0c96d9 completed13369passes/40skips/9inherited
warnings and five failures in290.66s. Four were metadata fixtures: one optional
profile-name enumeration and three eager-import/audit inventory checks. The
remaining console smoke tried its normal production log directory inside a
read-only source mount; the next isolated gate uses the existing
SPEAKER_RUN_LOG_DIR=/tmp override for that owned test output.

The full generic audit inventory remains40files, including all five lazy
verified-STOP policy modules. A separate declared exact eager subset35 lets
clean-import equality remain strict without falsely claiming lazy execution.
AMI similarly retains66fully bound audit files and61exact eager imports;
Microsoft retains the policy files in its full audit set. Mutation regressions
prove each lazy policy file still changes the audit digest. An automatic
approval rejection of removal was followed by this stronger coverage-preserving
split; no removal/bypass occurred. Corrective gates passed58tests and153tests
(with2installed-native probes deliberately deselected), respectively. No voice
policy, model, decoder parameter or threshold changed in these corrections.

## Shared-process signal fixture isolation

The corrected full gate on351b9e1 reached8344passes/31skips before an inherited
real-SIGINT fixture interrupted pytest at62percent. pthread_sigmask affects only
the calling thread; pytest-timeout's thread timer or another suite/native thread
can accept a process-directed signal while the main thread expects it pending.
A controlled fake-only probe reproduced that delivery with the main still
masked, so no production signal or voice code was changed.

The nine real OS-signal assertions now execute unchanged in a plain clean child
interpreter, whose single native task is verified before os.kill. Parent failure
propagates on any child assertion/signal; private tmp-path, mask, cleanup and
0600 commit assertions remain intact. A parent unblocked-thread regression proves
the isolation. Full PriMock test file116passes6.57s; the10real-signal cases repeat
green4.52s. Root independently reviewed the test-only fixture change. A fresh
full gate remains required; no interrupted run is called a full pass.

## Frozen native qualification on4da37b1

The full isolated CI-shaped gate passed **13377tests,40skipped,9inheritedwarnings
in292.98s** on4da37b1721884aa0da1d81e1d4f5671355d724ec. No microphone, doctor
or physical playback was used. Prospective packet
11a842c92566e5a85e419655f8df96b413459a172853d37513d15bdde15695ca
preceded the native recording run. Ten complete-file cells and four original-
frame diagnostic cells completed, every child/worker/owner/exact verifier lease
closed and reaped. All source, profiles/configuration, assets, corpora, scorer
and installed native binary hashes remained unchanged at final recheck.

Both repeats agree. Applied STOP on Mic6 improves0/1→1/1, Owner37 improves1/2→2/2,
and direct synthetic semantic32 improves6/9→7/9. False STOP remains0/5 Mic,0/35
Owner and0/61 synthetic stress; semantic non-STOP false controls fall5/23→0/23.
Public synthetic played-OUTPUT context false STOP falls11/32→0/32. Private
ordered masks prove no lost old correct STOP and no newly false STOP in each
cohort/context and repeat. These are small development sets, not heldout or
physical acoustic evidence. Own-output ordinary nonsemantic preemption remains
24/32 for v2 versus21/32 legacy; zero false STOP is not zero generic cancellation.

Selected control/final normalized Mic errors fall4→0/25, Owner total stays17/213,
and semantic errors fall22→17/76. **Owner ordinary-negative errors regress
15→17/210**, with one fewer exact ordinary-negative transcript. This tradeoff
must remain separate from improved STOP recall and the unchanged total.

V2 successful STOP after complete PCM is0.679/0.785s on Mic (one eachrepeat);
Owner p50/p95 is0.412/0.787 then0.359/0.917s (two each); semantic p50/p95 is
0.306/0.342 then0.260/0.328s (seven each). These use an actual concurrent
controller and null logical output; they measure neither human speech-end nor
real LLM/TTS/DAC latency. Peak sampled effect-process-tree RSS is1.649GiB v2
versus1.729GiB legacy; whole cohort times are approximately unchanged. These
peaks exclude real LLM/TTS/output hardware. All model processes stayed onCPU0,2
under the4GiB sampled limit with zero affinity/unknown-root monitor failures.

**Every v2 applied STOP used FILE_REPLAY/SOURCE_COMPLETE.** The real original-
frame helper diagnostic produced0/1 Mic,0/2 Owner and0/9 semantic agreements,
with zero false agreements. Initial VAD-classified quiet existed in every clip,
but many positive bursts were still open at real EOF; there was no added quiet,
flush or EOF commitment. This does NOT qualify the always-listening source.
The frozen Silero detector includes0.5s silence hangover and0.25s onset minimum;
our quiet3 follows its release. More source tracing and a separately declared
generated continuous stimulus are needed to distinguish trimmed-file limits
from producer defects. No model/threshold change or live promotion is justified
by complete-file results alone. Defaults and canonical profile map stay unchanged.

Compact aggregate evidence is docs/evidence/cpu-stop-qualification-2026-10-30.json
(SHAc404ae358c54a8f9752740eeb3a3aa84479a7736045f8ef5353225b02e479ebd).
Private effect reportSHA97cfda08c5e1a8113699b002701c291eaf4b1ab50825e3596e6035b3722d8035;
real-frame reportSHAcc7fc0a74efbffb276f717822a0eea25f159aa72d92052b092e78415af961e8e.
Independent accounting/artifact-integrity review found no discrepancy. All
historical packets/logs remain; no historical raw artifact tree was pruned.

## Additive boundary-trace and generated continuous probe

The follow-up leaves producer/model/VAD/control policies unchanged. Exact three
original positive clips receive boolean-only100ms source traces without crop,
append, flush or EOF completion. VAD state/onset/release, queued segment counts
(without copying front.samples), decoder-budget/canonical-control availability,
source/cause and completion/vote counters diagnose why no candidate can exist
before a trimmed file ends. Labels are not accepted by the probe API.

A separate explicitly GENERATED_CONTINUOUS stimulus owns the unmodified32public
VITS components and33predeclared1.5s zero-quiet intervals:388255component samples
plus792000generated quiet samples =1180255samples/73.7659375s. Its immutable
manifest binds file hashes, normalized float32 PCM hashes, exact numeric spans
and recipe. Blocks are repacked across joins and paced at source-time100ms with
interruptible waits, so the asynchronous existing voter receives natural source
time. No component-boundary barrier or source reset can manufacture a pass.
Both repeats remain separate; generated quiet is never physical quiet or
additional evidence on the unmodified original recordings.

The additive diagnostic exposes separate source-prefix, active-processing and
wall/vote clocks and keeps text private. New module/test40fakes plus actual empty
installed VAD-config ABI checks pass3.11s; scoped Ruff and whitespace pass. Root
review found no policy change. The operator independently binds new module/test
and external-worker bytes pre/post in addition to existing source/inputs; final
freeze and root grant precede native use. Quiet-only/cross-component or duplicate
proposal assignments prohibit a generated success claim. No Runtime/output
effects or physical/live qualification follows from this probe.
