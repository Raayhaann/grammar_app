"""The diagram must show the same result as the grammar checker, with valid numbers."""
import pytest

from grammar_app.corrector import MODEL_DIR, PREFIX, GrammarCorrector
from grammar_app.diagram_page import render
from grammar_app.explain import explain, first_sentence

SENTENCE = "She go to school yesterday."
needs_model = pytest.mark.skipif(not (MODEL_DIR / "config.json").exists(), reason="no model yet")


@pytest.fixture(scope="module")
def corrector():
    return GrammarCorrector()


@pytest.fixture(scope="module")
def data(corrector):
    return explain(corrector, SENTENCE)


def test_first_sentence():
    assert first_sentence("\n She go. He left.") == "She go."
    assert first_sentence("  ") == ""


def test_prefix_is_the_one_the_model_was_trained_with():
    assert PREFIX == "grammar: "


@needs_model
def test_same_result_as_the_checker(corrector, data):
    assert data["corrected"] == corrector.correct(SENTENCE)


@needs_model
def test_attention_sizes_and_sums(data):
    n, m = len(data["input"]), len(data["steps"])
    for key, rows, columns in [
        ("encoder_attention", n, n), ("cross_attention", m, n), ("decoder_attention", m, m),
    ]:
        for layer in data[key]:
            for head in layer:
                assert len(head) == rows
                for row in head:
                    assert len(row) == columns
                    assert sum(row) == pytest.approx(1000, abs=columns)  # weights sum to 100%


@needs_model
def test_decoder_never_looks_ahead(data):
    for layer in data["decoder_attention"]:
        for head in layer:
            assert all(w == 0 for i, row in enumerate(head) for w in row[i + 1:])


@needs_model
def test_probabilities(data):
    for step in data["steps"]:
        values = [c["p"] for c in step["top"]]
        assert values == sorted(values, reverse=True) and sum(values) <= 1.0001
        assert 0 <= step["chosen"]["p"] <= values[0] + 1e-6
    assert data["steps"][-1]["chosen"]["text"] == "</s>"


@needs_model
def test_bad_input_is_refused(corrector):
    with pytest.raises(ValueError):
        explain(corrector, "word " * 60)
    with pytest.raises(ValueError):
        explain(corrector, "مرحبا بك.")


def test_text_cannot_break_the_page():
    page = render({"sentence": '</script><img src=x onerror="alert(1)">'})
    assert "&lt;/script&gt;&lt;img" not in page
