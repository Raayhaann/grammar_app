"""Segmentation: split a text into sentences without losing spaces or new lines."""
import re

# Words that end with a dot but do not end a sentence.
ABBREVIATIONS = {
    "dr.", "mr.", "mrs.", "ms.", "prof.", "st.", "vs.", "etc.", "e.g.", "i.e.", "no.", "fig.",
}

# A possible sentence end: . ! or ? (plus closing quotes), then spaces; or a new line.
BOUNDARY = re.compile(r"[.!?]+[\"')\]]*\s+|\s*\n\s*")


def split_sentences(text: str) -> list[tuple[str, str]]:
    """Return (sentence, spaces_after_it) pairs. Joining all pairs gives the original text."""
    pairs = []
    start = len(text) - len(text.lstrip())
    if start:
        pairs.append(("", text[:start]))  # spaces before the first sentence
    for match in BOUNDARY.finditer(text):
        piece = text[start:match.end()]
        sentence = piece.rstrip()
        if not sentence:
            continue
        last_word = sentence.split()[-1].lower().lstrip("(\"'")
        next_char = text[match.end():match.end() + 1]
        is_new_line = "\n" in match.group()
        if not is_new_line and (last_word in ABBREVIATIONS or next_char.islower()):
            continue  # not a real sentence end, keep reading
        pairs.append((sentence, piece[len(sentence):]))
        start = match.end()
    rest = text[start:]
    if rest:
        sentence = rest.rstrip()
        pairs.append((sentence, rest[len(sentence):]))
    return pairs
