"""Pure complete-phrase STOP grammar; no acoustic or action authority."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import unicodedata

from .speech_analyzer import _STOP_PHRASES, exact_control_class
from .text import normalize_text

MAX_STOP_TEXT = 4096


def _preserved_tokens(text: str) -> tuple[str, ...]:
    """Keep Unicode words and symbols when comparing controller normalization."""
    words: list[str] = []
    current: list[str] = []
    def flush():
        if current:
            words.append("".join(current))
            current.clear()
    for char in unicodedata.normalize("NFKC", text).casefold():
        category = unicodedata.category(char)
        if char.isalnum() or category.startswith("M"):
            current.append(char)
        elif char in {"'", "’"} and current:
            current.append("'")
        elif category.startswith("S"):
            flush(); words.append(char)
        else:
            flush()
    flush()
    return tuple(words)


def _index_stop_aliases() -> dict[str, list[tuple[str, ...]]]:
    by_first_token: dict[str, list[tuple[str, ...]]] = {}
    for phrase in _STOP_PHRASES:
        tokens = _preserved_tokens(phrase)
        by_first_token.setdefault(tokens[0], []).append(tokens)
    return by_first_token


_STOP_ALIASES_BY_FIRST = _index_stop_aliases()


def canonical_stop(text: object) -> bool:
    """Only the original complete semantic STOP, without erased words/symbols.

    This is the prototype's Unicode-preservation predicate. Case, ordinary
    punctuation and compatibility characters retain their established meaning;
    this does not invent aliases or repair a non-STOP transcript.
    """
    if type(text) is not str or not text or len(text) > MAX_STOP_TEXT:
        return False
    try:
        text.encode("utf-8", errors="strict")
        return (exact_control_class(text) == ("stop", "")
                and _preserved_tokens(text) == _preserved_tokens(normalize_text(text)))
    except Exception:
        return False


def complete_stop_vote(original: object, verifier: object) -> bool:
    """An independent complete vote may veto an original STOP, never create one."""
    return canonical_stop(original) and canonical_stop(verifier)


def stop_alias_ambiguity(spoken: Iterable[str]) -> bool:
    """Whether current/recent TTS contains any existing complete STOP alias.

    Publisher combines this with both recognizer renderings' own-TTS similarity
    and actual speaker authority. WHO alone never establishes complete intent.
    Invalid/oversized TTS context conservatively requires ambiguity handling.
    """
    if isinstance(spoken, (str, bytes, Mapping)):
        return True
    try:
        count = 0
        for text in spoken:
            count += 1
            if count > 64 or type(text) is not str or len(text) > 8192:
                return True
            words = _preserved_tokens(text)
            for i, word in enumerate(words):
                for alias in _STOP_ALIASES_BY_FIRST.get(word, ()):
                    if words[i:i + len(alias)] == alias:
                        return True
        return False
    except Exception:
        return True
