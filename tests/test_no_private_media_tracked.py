"""The public tree holds no raw audio and nothing under logs/ or recordings/ (ADR-0266).

Reads the git index, so a ``git add -f`` past .gitignore still fails here.
"""
from __future__ import annotations

import subprocess
from pathlib import Path, PurePosixPath

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PRIVATE_DIRS = ("logs", "recordings")
_PLACEHOLDERS = {".gitkeep"}
_AUDIO_SUFFIXES = {
    ".aac", ".f32le", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".pcm", ".wav", ".webm",
}
# .npy also carries audio and voice embeddings: only the reviewed fixtures may.
_NPY_FIXTURES = "tests/fixture_audio/"


def _tracked_files() -> list[str]:
    if not (_REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=_REPO_ROOT, capture_output=True, check=True, timeout=30
    )
    return [name for name in out.stdout.decode("utf-8").split("\0") if name]


def _is_private(name: str) -> bool:
    path = PurePosixPath(name)
    if path.parts[0].lower() in _PRIVATE_DIRS:
        return path.name not in _PLACEHOLDERS
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return not name.startswith(_NPY_FIXTURES)
    return suffix in _AUDIO_SUFFIXES


def test_index_holds_no_raw_audio_or_run_artifacts():
    offenders = [name for name in _tracked_files() if _is_private(name)]
    assert not offenders, f"{len(offenders)} private files tracked, e.g. {offenders[:5]}"
