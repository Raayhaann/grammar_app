"""Tests with the real model. They are skipped if the model is not downloaded yet."""
import pytest

from grammar_app.corrector import MODEL_DIR, GrammarCorrector

pytestmark = pytest.mark.skipif(not (MODEL_DIR / "config.json").exists(), reason="no model yet")


@pytest.fixture(scope="module")
def corrector():
    return GrammarCorrector()


def test_fixes_the_report_example(corrector):
    assert corrector.correct("She go to school yesterday.") == "She went to school yesterday."


@pytest.mark.parametrize("text", ["", "   ", "12345", "مرحبا بك.", "word " * 400])
def test_text_it_cannot_handle_is_unchanged(corrector, text):
    assert corrector.correct(text) == text


def test_spaces_and_new_lines_are_kept(corrector):
    result = corrector.correct("\n She was late.\n\n12345\n")
    assert result.startswith("\n ") and result.endswith("\n\n12345\n")
