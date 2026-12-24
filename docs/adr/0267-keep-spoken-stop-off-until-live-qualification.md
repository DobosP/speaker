# ADR-0267: Keep spoken STOP off and refuse to start it until live qualification

Date: 2026-12-23
Status: accepted

## Decision

Land the verified STOP work (ADR-0258 to ADR-0265) switched off.

- No committed configuration selects a STOP recipe. The two CPU profiles exist only after an
  explicit installer call and an explicit selection.
- A physical engine refuses to start any STOP recipe before device or model work. The list of
  qualified recipes in `core/engines/_sherpa_models.py` is empty on purpose. Readiness reports
  the same refusal. LiveKit always refuses because it has no complete-source producer.
- `SPEAKER_STOP_LIVE_TRIAL=1` lifts the refusal for one process. It is only for a live trial
  that the owner attends. A configuration file cannot set it.
- The partial STOP repairs of ADR-0259 and ADR-0260, their `STOP_APPLIED` receipt and the
  matching final-input check are behind `partial_stop_identity`, default `false`. The complete
  STOP path does not need them. Evaluation tools set the switch explicitly, so recorded packets
  keep their measurement conditions.
- A recipe enters the qualified list only through a later ADR that cites a recorded pass and an
  owner-attended live pass, both with zero false STOPs on negatives.

## Context / why

The recorded evidence is still red. The paced v3 path applies 0 of 1 microphone STOPs and 1 of 2
owner STOPs, with zero false STOPs on 40 negatives. A selected profile would therefore miss real
commands, and until now nothing stopped one from opening a microphone.

ADR-0259 and ADR-0260 had changed the ordinary partial path for everyone. ADR-0260 states that it
can make false provisional STOPs effective. That risk was never measured on the default profile, so
it needs its own owner decision.

Bounded offline checks on 2026-12-23 (CPU only, no download, no threshold change) explain the three
open points and close none of them:

| Open point | Result |
|---|---|
| Microphone STOP missed when paced | The streaming model recognizes the command from the bare clip and in 5 of 5 runs with room-level noise around it. It misses it after every tested length of digital silence (100 to 800 ms). Owner command 7 behaves differently and is missed with noise (0 of 5). The added noise level came from the first 100 ms of each clip and may be too loud. The result depends on the surrounding sound, which a recording cannot settle. |
| Larger verifier pair lacks timing margin | SenseVoice then Parakeet v3 needs about 2.2 s for the 4.0 s microphone span and the next input starts after 1.10 s. For owner command 9 it needs about 1.75 s and has 0.70 s. More threads (2, 4, 8) did not help. The computer was heavily loaded (four runs per cell), so these are pessimistic values. |
| Owner ordinary errors 15 to 17 of 210 | Reproduced exactly. The profile also replaces the ordinary streaming model, and the final text falls back to it when the two stronger models disagree. Five owner clips change: three get worse and two get better. Using the new streaming model only for the control lane would probably remove this, but needs a second native recognizer lifecycle. |

The false-STOP arm of the noise experiment did not finish, so no noise-based repair is supported.

Why not leave the branch unmerged: its evaluation tools, ownership tests and evidence would keep
drifting from `main`. Why not a warning instead of a refusal: a missed STOP is a safety failure and a
warning is easy to miss.

## Known blockers for a live trial

An independent review on 2026-12-23 found no default change, no way around the refusal, no wrong or
repeated STOP and, by reading the code, no deadlock. It found these limits inside the opt-in path. Solve or accept each one
before setting `SPEAKER_STOP_LIVE_TRIAL=1`:

- After one failure of the raw observer (v3), all speech is ignored and only a metric says so. The next
  capture gap then ends the capture loop with "the assistant has stopped listening". Ignoring that error
  would remove the only visible sign. It needs a designed recovery or a spoken notice.
- If the shared verifier is busy with an ordinary final for more than 0.1 s, a real STOP is dropped
  without a retry or a notice. The older STOP routes are off in this mode.
- With an enrolled speaker and input gating on, every STOP needs a voice match (ADR-0258). With no
  enrolled speaker, any person can stop the assistant.
- Immediate barge-in under v2 looked up its cause at the end of the frame and never found one. This is
  fixed and tested at the callback, but not through a complete live capture loop. If two speech bursts
  overlap by a few milliseconds, the lookup still finds no single cause and ignores that barge-in.

## Consequences

- Ordinary users see the `main` behaviour. `tests/test_stop_default_off.py` guards this.
- The live questions stay open: whether spoken STOP works in a real room, whether it stays silent
  on real conversation and playback, and what timing margin exists on a quiet computer.
- Next work, in order: an owner decision on `partial_stop_identity`, a control-only streaming model,
  then an owner-attended live trial after live testing resumes.
