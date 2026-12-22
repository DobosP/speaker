# ADR-0266: Remove raw recordings and run logs from the current public tree

Date: 2026-12-22
Status: accepted

## Decision
Track nothing under `recordings/` or `logs/`. On 2026-12-22 the owner's recorded sessions and the
committed run logs, voice-ID clips and real-usage reports left the current tree, together with a
stray notebook checkpoint. **History was not rewritten: commits made before this change still
contain these files.** `.gitignore` ignores both directories without exceptions, and
`tests/test_no_private_media_tracked.py` fails when the index holds anything under them, a raw
audio file, or a `.npy` outside `tests/fixture_audio/`. This supersedes the D-B part of ADR-0008
(tracked `logs/runs/` bundles stay committed); D-A is unchanged.

## Context / why
The repository is public and the README says raw audio never leaves the machine, yet the tree still
carried the owner's voice as `.npy` arrays, verbatim transcripts and machine details. ADR-0083 had
removed the `.wav`/`.mp3` files from history but not these. No code or test reads the removed files.
A complete, hash-checked copy of all history is on the owner's NAS. Why no second history rewrite:
the owner asked for a current-tree cleanup only.

## Consequences
- Updating an existing checkout deletes the previously tracked files from its working tree; ignored
  local run bundles stay.
- Run bundles are diagnosed in place and are no longer shared through the repository.
- The removed data remains reachable in public history until the owner decides on a rewrite or a
  fresh repository.
- Transcript-bearing test fixtures under `tests/fixtures/` are not covered by this decision.
