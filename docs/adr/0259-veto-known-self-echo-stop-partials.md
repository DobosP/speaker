# ADR-0259: Keep known self-echo STOP partials outside semantic control

Date: 2026-10-29
Status: accepted software repair; off by default behind `partial_stop_identity` (ADR-0267)

## Context

`VoiceRuntime._on_partial` previews the existing self-echo classifier before
allocating a new input generation or notifying the final dispatcher. Its
preview-positive branch still published an `STT_PARTIAL` observation. A typed
acoustic partial with exact STOP meaning is effectful: the downstream analyzer
can emit STOP even when this producer already classified it as known TTS echo.
Thus a partial observed as echo could cancel a valid reply through the bus.
An unscoped legacy text-only STOP partial is independently rejected by the bus;
the confirmed reproduction uses the actual typed acoustic lineage path.

## Decision

Inside that existing preview-positive branch, return immediately when the
original full text has `exact_control_class(text) == ("stop", "")`. Publish no
partial event and allocate no generation, dispatcher notification or action.
Use the same complete semantic STOP class as the consumer, including its
existing aliases; do not substitute the narrower command-map vocabulary.
Keep the classifier, timing window, thresholds and non-STOP observation path
unchanged. The preview remains observational and does not increment the final
echo-drop counter. No new stability threshold, debounce, rewrite, alias,
identity downgrade or trust flag is introduced.

The capture/runtime stale-revision and shutdown checks still precede this
branch. A non-previewed partial retains its existing route. Engine-attested
`on_control_stop_result` remains authoritative after the engine's acoustic
admission, even when text history is ambiguous. KWS, word-cut, speaker, echo
routes and model/decoder choices are outside this change. This fixes one known
runtime channel, not engine false-STOP behavior or physical echo rejection.

## Verification and explicit follow-up

Before changing production code, the typed known-echo regression failed1 in
0.39s: after real `ResumeTracker` rendered/playback-end evidence and an admitted
`Stop` partial, the fake engine's active held reply was cancelled. The four-line
runtime guard then passed the echo/alias/pending-work/attested-control/stale/
shutdown/non-STOP scope:28passed with3 broader probes deselected in0.89s.
The pending-work fixture explicitly enables the existing echo guard; its
`ResumeConfig` dataclass default is disabled. No model/native/device run is
represented by these deterministic fake runtime tests.

The three normal-turn novel/expired/disabled-preview STOP probes also exposed
a separate pre-existing input-identity defect. A non-echo partial advances an
arrival fence, but its STOP decision can inherit the preceding final's stale
input generation and be rejected by the unchanged control-consumer guard.
Do not weaken that guard or call a manual playback smoke test normal-turn
usability proof. ADR-0260 is reserved for the separate producer-owned identity
fix, with all three normal-turn probes required green after integration.

At the parent's explicit direction the complete31-case test source was saved
as an unmerged follow-up packet under
`~/work/_temp/codex__stop-self-echo-fence/red-repro/test_self_echo_stop_partial.py`
SHA `904fd68ba8f489e40cc35f41de2f4832fab6d08511eb64f3b61ad1a9d94a5da9`.
Only those three out-of-scope generation probes are absent from this narrow
branch. They remain required session work, with no xfail, consumer bypass or
claim of passing recognition/normal-turn STOP. The parent will resolve the
follow-up and run combined verification before landing.

The final focused gate on this narrow branch passed **324 tests in11.46s**:
`tests/test_self_echo_stop_partial.py`, `test_resume.py`, `test_core_runtime.py`,
`test_final_preprocessing_cancel.py`, `test_conversation_admission.py`,
`test_acoustic_lineage.py` and `test_rejected_partial_final.py`, with no skipped
or deselected cases in that invocation. The three normal-turn generation
probes remain intact in the explicit follow-up packet and are required after
ADR-0260 integration. Scoped Ruff E9/F63/F7/F82, whitespace and the39-file docs
check pass. Parent-owned combined verification and independent review remain
separate; no microphone, native model inference or engine false-STOP proof ran.
