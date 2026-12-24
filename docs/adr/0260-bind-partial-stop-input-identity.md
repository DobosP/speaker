# ADR-0260: Bind partial STOP to its original input identity

Date: 2026-10-29
Status: accepted software repair; off by default behind `partial_stop_identity` until its false triggers are measured (ADR-0267)

## Context

A normal answered turn leaves its final input generation in supervisor turn
metadata. A new typed partial opens the runtime's newer partial fence, but the
partial event previously carried no input generation/epoch. An analyzer STOP
therefore inherited the previous final's generation and was correctly rejected
as stale by the runtime. Conversely, delaying that same partial until a newer
final was processed could lend the newer final's identity to old speech and
cancel the newer answer. Removing the runtime's stale checks would make this
race worse.

Two deterministic tests against unchanged canonical CF4095c reproduced both
actual effects: a novel typed partial STOP failed to cut an ordinary held
answer, and a queued old STOP incorrectly cut the newer answer. The exact
source packet and compact failed-result receipt are retained in this task's
private scratch; the run was two failures/22 deselected in0.37seconds. It used
ScriptedEngine/EchoLLM and real event/runtime/controller paths, no native model
or audio device. The same two cases pass with this repair.

## Decision

Add an optional strict pair of `input_generation` and `input_epoch` fields to
`AgentEvent.partial`. Both must be exact integers (generation
positive, epoch nonnegative); partial/invalid/string/bool pairs cannot downgrade
to an unscoped control. The existing unscoped legacy event shape remains and
EventBus still rejects unscoped actionable acoustic partials.

The runtime records the epoch when its partial fence is created. Subsequent
updates retain that pair without changing `_begin_partial_fence`'s existing
one-time reservation/preemption semantics. Clearing/retiring a fence clears its
epoch too. Before enqueue, each substantive partial copies its own immutable
producer scope; it never obtains a newer scope from the consumer's current
state or the previous final's metadata.

Extend the existing bounded `AcousticRevisionGate` turn state with the first
observation's arrival cursor and an optional once-only claimed input pair.
Later acoustic revisions preserve both. An older claimed span cannot acquire a
replacement global fence's scope. A previously ambient, unclaimed span may
first claim a fence only if no intervening input arrived after its first
observation. Mixed/stale ownership abstains before allocating a fresh input or
preempting work. This uses the existing bounded turn registry, not an unbounded
history or a second recognizer. No identity/action authority is stored there.

The supervisor extracts immutable per-event control scope and rejects malformed,
stale-epoch or stale-generation partials. A current partial STOP publishes only
that original input pair, acoustic lineage and observed revision. It does not
read, copy, clean up or replace the previous final's owner, origin, action or
continuation metadata. Final controls and ordinary unscoped direct supervisor
callers keep their established paths. Comparison with current counters remains
a refusal check, never a source from which to mint replacement authority.

Mark the STOP as consuming an observed partial. Under the runtime's existing
terminal-effect lock and after unchanged control-identity checks, close only
the exact already-open, already-observed acoustic revision with the already
bound input pair. No extra revision/turn is fabricated. A newer non-STOP
revision, later stream turn or closed observation rejects the queued STOP.
A rejected observed revision cannot even disarm a post-barge/conversation grant;
its validation and all admitted STOP effects share the existing terminal lock.
Final arrival also checks an existing span's immutable producer receipt before
allocating any fresh input. Thus a delayed final after either an applied STOP or
a rejected old queued STOP cannot open
a fresh generation and supersede a later answer. The existing final and
engine-attested STOP paths remain separate and unchanged.

## Safeguards and limits

No raw transcript selection, decoder/model, cloud boundary, action permission,
owner verification, acoustic floor, speaker rule, endpoint, timing threshold,
command map or generation rejection check is weakened. No new model, worker,
resource pool, device operation or deployment default is introduced. Confirm,
deny and mode remain final-only; partial scope never grants those capabilities.
The narrow confirmed-self-echo repair is a separate ADR-0259 branch and is not
silently copied into this decision.

Making a previously broken partial STOP work can expose already-measured false
provisional STOP hypotheses. This repair alone does **not** establish fewer
false STOP effects, safe live behavior, corrected recognition or permission to
promote a model. Original model-only rejected verdicts remain unchanged. The
combined product needs a separately prospective complete-boundary/control
verification policy and effectful false-trigger gate before adoption; existing
partial-prefix risks cannot be waived using this provenance repair.

## Verification

The initial24 model-free tests passed in0.71seconds. An initial focused five-file control,
event bus, runtime, supervisor and final-preprocessing gate passed **239 tests
in14.30seconds**. Tests cover the normal answered-turn STOP effect, delayed old
STOP/new answer race, same-fence updates, creation-time epoch, duplicate and
reordered revisions, exact observed-revision closure, old owned/ambient spans,
late old finals, malformed scope, untouched final trust metadata, shutdown,
engine-attested STOP and the unscoped EventBus refusal. The final successor adds both-grant preservation and the rejected-old-STOP/late-final
producer receipt barrier. Its **33 new cases plus the same four existing files
passed248 tests in16.31seconds**. Independent static review of all four source
files returned GO after that successor; it did not claim a second test run.
Scoped Ruff E9/F63/F7/F82, AST, whitespace and documentation checks are recorded
before commit. A combined exact-source full suite and product effect gate remain
root-owned and pending.
No microphone, playback device, real model, live latency or acoustic behavior
was tested by this implementation lane.
