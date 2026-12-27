"""Compare the original text with the corrected one, word by word."""
import re
from difflib import SequenceMatcher

# A token is a word (don't, 2020) or one punctuation mark, plus the spaces after it.
TOKEN = re.compile(r"(\w+(?:['’]\w+)*|[^\w\s])(\s*)")


def tokenize(text: str) -> list[tuple[str, str]]:
    return TOKEN.findall(text)


def _opcodes(original: str, corrected: str):
    a, b = tokenize(original), tokenize(corrected)
    matcher = SequenceMatcher(None, [w for w, _ in a], [w for w, _ in b], autojunk=False)
    return a, b, matcher.get_opcodes()


def highlight(original: str, corrected: str) -> list[tuple[str, str | None]]:
    """Segments for the web page: label None = same, 'removed' or 'added' = changed."""
    a, b, opcodes = _opcodes(original, corrected)
    segments = []
    for tag, a1, a2, b1, b2 in opcodes:
        if tag == "equal":
            segments.append(("".join(w + s for w, s in b[b1:b2]), None))
            continue
        if a2 > a1:
            segments.append(("".join(w + s for w, s in a[a1:a2]), "removed"))
        if b2 > b1:
            segments.append(("".join(w + s for w, s in b[b1:b2]), "added"))
    return segments


def get_edits(original: str, corrected: str) -> list[tuple[int, int, str]]:
    """Edits as (start, end, new words), where start and end are positions in the original."""
    _, b, opcodes = _opcodes(original, corrected)
    return [
        (a1, a2, " ".join(w for w, _ in b[b1:b2]))
        for tag, a1, a2, b1, b2 in opcodes
        if tag != "equal"
    ]


def edit_table(original: str, corrected: str) -> list[list[str]]:
    """Rows for the page: [original words, corrected words]."""
    words = [w for w, _ in tokenize(original)]
    return [
        [" ".join(words[a1:a2]) or "(nothing)", new or "(deleted)"]
        for a1, a2, new in get_edits(original, corrected)
    ]
