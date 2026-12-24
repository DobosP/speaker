"""Original complete STOP may be vetoed, never created by text normalization."""
import pytest

from always_on_agent.speech_analyzer import _STOP_PHRASES
from always_on_agent.stop_admission import canonical_stop, complete_stop_vote, stop_alias_ambiguity


@pytest.mark.parametrize("phrase", sorted(_STOP_PHRASES))
def test_all_existing_complete_stop_aliases_keep_case_punctuation_meaning(phrase):
    assert canonical_stop(phrase)
    assert canonical_stop("  " + phrase.upper() + "!  ")


@pytest.mark.parametrize("text", [
    "Don't stop", "do not stop talking", "stop sign", "nonstop", "stopwatch",
    "never mind the weather", "stop 中", "stop £", "stóp", "stop🙂", "stop ²",
    "", None, 1, "Stop" * 1025, "stop\ud800",
])
def test_noncanonical_missing_or_erased_unicode_cannot_create_stop(text):
    assert not canonical_stop(text)
    assert not complete_stop_vote(text, "Stop")
    assert not complete_stop_vote("Stop", text)


def test_independent_complete_vote_can_only_veto_original_control_class():
    assert complete_stop_vote("Stop.", "Be quiet")
    assert not complete_stop_vote("stop sign", "Stop")
    assert not complete_stop_vote("Stop", "stop sign")


@pytest.mark.parametrize("text", ["You may say stop.", "Try be quiet to interrupt", "Never mind.", "Use cancel that"])
def test_any_existing_stop_alias_in_tts_requires_ambiguity_handling(text):
    assert stop_alias_ambiguity((text,))


def test_tts_alias_check_does_not_substring_match_benign_words():
    assert not stop_alias_ambiguity(("A stopwatch is useful.", "The quietness of night."))
    assert stop_alias_ambiguity(("ordinary text", None))
    assert stop_alias_ambiguity(("x" * 8193,))


@pytest.mark.parametrize("context",["Stop",b"Stop",{"text":"Stop"},None])
def test_malformed_tts_context_cannot_erase_alias_ambiguity(context):
    assert stop_alias_ambiguity(context)


@pytest.mark.parametrize("phrase", sorted(_STOP_PHRASES))
def test_tts_alias_index_covers_every_controller_phrase(phrase):
    assert stop_alias_ambiguity((f"Try saying {phrase.upper()} if you need to.",))


@pytest.mark.parametrize(
    ("context", "expected"),
    [
        (("never", "mind"), False),
        (("never later mind",), False),
        (("never + mind",), False),
        (("never' mind",), False),
        (("never, mind",), True),
        (("ｎｅｖｅｒ　ＭＩＮＤ",), True),
        (("ordinary",) * 64, False),
        (("ordinary",) * 65, True),
        (("x" * 8192,), False),
    ],
)
def test_tts_alias_index_preserves_token_and_context_boundaries(context, expected):
    assert stop_alias_ambiguity(context) is expected


def test_tts_alias_index_still_fails_closed_if_context_iteration_raises():
    def broken_context():
        yield "ordinary"
        raise RuntimeError("malformed context")

    assert stop_alias_ambiguity(broken_context())
