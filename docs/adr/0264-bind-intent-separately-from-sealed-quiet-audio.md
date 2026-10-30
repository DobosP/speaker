# ADR-0264: Bind intent separately from sealed quiet audio

Date: 2026-10-30
Status: experimental implementation; native qualification pending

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

Full logic and matched native qualification remain pending at this checkpoint.
