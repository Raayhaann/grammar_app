import pytest

from grammar_app.text_utils import split_sentences


def sentences(text):
    return [s for s, _ in split_sentences(text)]


def test_two_sentences():
    assert sentences("She go to school. She was late.") == ["She go to school.", "She was late."]


def test_abbreviation_and_number_do_not_split():
    assert sentences("Dr. Ali paid 3.5 dinars. He left.") == ["Dr. Ali paid 3.5 dinars.", "He left."]


def test_new_line_splits():
    assert sentences("Dear Sir\nI am write to you.") == ["Dear Sir", "I am write to you."]


@pytest.mark.parametrize("text", ["", "  ", "Hi", "A.  B!\n\n C? d", "\n Hello. \n", "Wait... what? No."])
def test_no_text_is_lost(text):
    assert "".join(s + space for s, space in split_sentences(text)) == text
