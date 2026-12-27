from grammar_app.diff_utils import edit_table, get_edits, highlight

WRONG = "She go to school yesterday."
RIGHT = "She went to school yesterday."


def test_replace():
    assert get_edits(WRONG, RIGHT) == [(1, 2, "went")]
    assert highlight(WRONG, RIGHT) == [
        ("She ", None), ("go ", "removed"), ("went ", "added"), ("to school yesterday.", None),
    ]


def test_insert_and_delete():
    assert edit_table("He is engineer.", "He is an engineer.") == [["(nothing)", "an"]]
    assert edit_table("It is more better.", "It is better.") == [["more", "(deleted)"]]


def test_same_text_has_no_edits():
    assert get_edits(RIGHT, RIGHT) == []
