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
