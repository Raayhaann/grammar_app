# PLAN: Grammar Checker (T5 + LanguageTool)

This file is the source of truth for the project. Cursor implements **one step at a time**, uses the code as written, runs the check, and then stops.

## What we are building

A local web page. The user writes English text and sees the corrected text with every change highlighted. The main system is a T5 encoder-decoder model. A rule-based tool, LanguageTool, is the baseline we compare it with.

```text
text -> split into sentences -> add "grammar: " -> token IDs -> T5 encoder-decoder -> corrected sentence
     -> join the sentences -> compare word by word with the original -> show the changes
```

## Fixed decisions

| Decision | Choice | Reason |
|---|---|---|
| Main model | `vennify/t5-base-grammar-correction` | Ready-made, about 220M parameters, fine-tuned on JFLEG |
| Baseline | LanguageTool 6.8 through `language-tool-python` 4.0.0 | Rule-based, runs locally, needs Java 17+ |
| Page | Gradio 5.50.0 | A web page in pure Python |
| Python | 3.12 | All pinned versions have Windows packages for it |
| Decoding | Beam search, 5 beams, no sampling | The setting recommended for the model; same input gives same output |

Versions are pinned on purpose. Gradio 6 needs a newer `huggingface-hub` than transformers 4 allows, so do not upgrade one package alone.

## Final structure

```text
grammar-checker/
  PLAN.md
  README.md
  requirements.txt
  .gitignore
  .cursor/rules/project.mdc
  app.py                  web page
  download_model.py       run once, with internet
  try_model.py            quick test in the terminal
  evaluate.py             compares the two systems
  data/test_sentences.csv 15 wrong sentences + 5 correct ones
  grammar_app/
    __init__.py           empty file
    text_utils.py         segmentation
    corrector.py          T5 model
    baseline.py           LanguageTool
    diff_utils.py         word-by-word comparison
    metrics.py            Precision, Recall, F0.5
  tests/                  automatic tests
  models/                 created by download_model.py (about 900 MB, not in git)
  results/                created by evaluate.py
```

## Step 1. Project setup

**Goal:** a clean project folder with the right library versions.

**File: `requirements.txt`**

```text
torch==2.16.0
transformers==4.57.6
sentencepiece==0.2.3
protobuf==7.37.1
gradio==5.50.0
language-tool-python==4.0.0
pytest==9.2.0
```

**File: `.gitignore`**

```text
.venv/
models/
results/
__pycache__/
.pytest_cache/
.gradio/
```

**File: `.cursor/rules/project.mdc`**

```markdown
---
description: Rules for the grammar checker project
alwaysApply: true
---

- PLAN.md is the source of truth. Implement only the step I ask for, then stop.
- Use the code in PLAN.md exactly as written. If you think it needs a change, tell me why first.
- Windows, PowerShell, Python virtual environment in .venv. Run Python as `python` after activation.
- Do not add libraries that are not in requirements.txt, and do not change its versions.
- The app must work with no internet once the model is downloaded. Never call an online API.
- Keep the code simple. I must be able to explain every line in a presentation.
- After each step, run the check listed for it and show me the real output.
```

**Check:**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import torch, transformers, gradio; print(torch.__version__, transformers.__version__, gradio.__version__)"
```

**Done when:** the last command prints `2.16.0 4.57.6 5.50.0` (torch may add `+cpu`). Also create the empty file `grammar_app/__init__.py` in this step.

---

## Step 2. Segmentation

**Goal:** split a text into sentences and keep every space and new line.

**File: `grammar_app/text_utils.py`**

```python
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
```

**File: `tests/test_text_utils.py`**

```python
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
```

**Check:**

```powershell
python -m pytest -q tests/test_text_utils.py
```

**Done when:** all tests pass.

---

## Step 3. The T5 model

**Goal:** download the model once, then correct sentences with it.

**File: `grammar_app/corrector.py`**

```python
"""The main model: a T5 encoder-decoder that rewrites a sentence with fewer errors."""
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from grammar_app.text_utils import split_sentences

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "t5-grammar"
PREFIX = "grammar: "      # the model was trained with this prefix
MAX_INPUT_TOKENS = 256    # longer sentences are left unchanged
BATCH_SIZE = 4            # sentences corrected together


class GrammarCorrector:
    def __init__(self, model_dir: Path = MODEL_DIR):
        if not (Path(model_dir) / "config.json").exists():
            raise FileNotFoundError("Model not found. Run: python download_model.py")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True)
        self.model.eval()  # inference mode, no training

    def correct(self, text: str) -> str:
        """Correct a whole text, sentence by sentence, keeping its spaces and new lines."""
        pairs = split_sentences(text)
        sentences = [sentence for sentence, _ in pairs]
        results = list(sentences)
        to_fix = [i for i, s in enumerate(sentences) if self._should_correct(s)]
        for start in range(0, len(to_fix), BATCH_SIZE):
            batch = to_fix[start:start + BATCH_SIZE]
            outputs = self._generate([sentences[i] for i in batch])
            for i, output in zip(batch, outputs):
                results[i] = output or sentences[i]  # never replace a sentence with nothing
        return "".join(result + spaces for result, (_, spaces) in zip(results, pairs))

    def _should_correct(self, sentence: str) -> bool:
        if not any(ch.isalpha() for ch in sentence):
            return False
        ids = self.tokenizer(PREFIX + sentence).input_ids
        # An unknown symbol (Arabic letters, for example) would be lost, so skip the sentence.
        return len(ids) <= MAX_INPUT_TOKENS and self.tokenizer.unk_token_id not in ids

    def _generate(self, sentences: list[str]) -> list[str]:
        # 1) text -> token IDs
        inputs = self.tokenizer([PREFIX + s for s in sentences], return_tensors="pt", padding=True)
        # 2) the encoder reads the sentence, the decoder writes the corrected one
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                num_beams=5,             # keep the 5 best candidates while writing
                do_sample=False,         # same input always gives the same output
                max_new_tokens=inputs.input_ids.shape[1] + 32,
            )
        # 3) token IDs -> text
        decoded = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        return [d.strip() for d in decoded]
```

**File: `download_model.py`**

```python
"""Run once, with internet: saves the model inside the project so it works offline later."""
from huggingface_hub import snapshot_download

from grammar_app.corrector import MODEL_DIR

if __name__ == "__main__":
    snapshot_download("vennify/t5-base-grammar-correction", local_dir=MODEL_DIR)
    print("Model saved in:", MODEL_DIR)
```

**File: `try_model.py`**

```python
"""Quick test of the model from the terminal."""
import time

from grammar_app.corrector import GrammarCorrector

SENTENCES = [
    "This sentences has has bads grammar.",
    "She go to school yesterday. She was late.",
    "The library opens at nine in the morning.",
]

if __name__ == "__main__":
    corrector = GrammarCorrector()
    for text in SENTENCES:
        start = time.perf_counter()
        print("IN :", text)
        print("OUT:", corrector.correct(text), f"({time.perf_counter() - start:.1f} s)\n")
```

**File: `tests/test_corrector.py`**

```python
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
```

**Check:**

```powershell
python download_model.py
python try_model.py
python -m pytest -q tests/test_corrector.py
```

**Done when:** `try_model.py` prints a corrected version of the wrong sentences. If `test_fixes_the_report_example` fails, do not edit the test or the code to force it: report the real output. The model is ready-made and may correct that sentence differently.

---

## Step 4. Compare and highlight

**Goal:** find what changed between the original and the corrected text.

**File: `grammar_app/diff_utils.py`**

```python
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
```

**File: `tests/test_diff.py`**

```python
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
```

**Check:**

```powershell
python -m pytest -q tests/test_diff.py
```

**Done when:** all tests pass.

---

## Step 5. The rule-based baseline

**Goal:** run LanguageTool on the same sentences.

**File: `grammar_app/baseline.py`**

```python
"""The baseline: LanguageTool, a rule-based checker that runs locally and needs Java 17+."""


class RuleBasedCorrector:
    def __init__(self):
        import language_tool_python  # imported here so the app still opens without Java

        self.tool = language_tool_python.LanguageTool("en-US")

    def correct(self, text: str) -> str:
        return self.tool.correct(text)

    def close(self) -> None:
        self.tool.close()
```

**Check:**

```powershell
java -version
python -c "from grammar_app.baseline import RuleBasedCorrector as R; r = R(); print(r.correct('He don\'t like coffee.')); r.close()"
```

**Done when:** it prints `He doesn't like coffee.` The first run downloads LanguageTool (about 260 MB).

---

## Step 6. The web page

**Goal:** one page that shows the corrected text, the highlighted changes, and the baseline result.

**File: `app.py`**

```python
"""The web page. Run: python app.py, then open http://127.0.0.1:7860"""
import os

# Must be set before importing the libraries: no online calls during the presentation.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr

from grammar_app.baseline import RuleBasedCorrector
from grammar_app.corrector import GrammarCorrector
from grammar_app.diff_utils import edit_table, highlight

MAX_CHARS = 3000
COLORS = {"removed": "red", "added": "green"}
EXAMPLES = [
    "She go to school yesterday. She was late.",
    "He don't like coffee, but he drink tea every days.",
    "The library opens at nine in the morning.",
]

print("Loading the T5 model...")
model = GrammarCorrector()
model.correct("This is ready.")  # the first call is slow, so do it before the page opens

try:
    print("Starting LanguageTool...")
    rules = RuleBasedCorrector()
    rules.correct("This is ready.")
except Exception as error:  # Java is missing, or LanguageTool was never downloaded
    print("LanguageTool is not available:", error)
    rules = None


def check(text: str, compare: bool):
    text = text.strip()
    if not text:
        raise gr.Error("Please write some text first.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"The text is too long. The limit is {MAX_CHARS} characters.")
    corrected = model.correct(text)
    edits = edit_table(text, corrected)
    message = f"**{len(edits)} change(s) found.**" if edits else "**No changes needed.**"
    if not compare:
        rules_text = ""
    elif rules is None:
        rules_text = "LanguageTool is not available. Install Java 17 or newer, then restart."
    else:
        rules_text = rules.correct(text)
    return message, highlight(text, corrected), corrected, edits, rules_text


# System fonts only, so the page looks the same with no internet.
theme = gr.themes.Default(font=["Arial", "sans-serif"], font_mono=["Consolas", "monospace"])

with gr.Blocks(title="Grammar Checker", theme=theme) as page:
    gr.Markdown("# Grammar Checker\nWrite English text. The model corrects it and shows every change.")
    text_box = gr.Textbox(label="Your text", lines=5, placeholder="She go to school yesterday.")
    compare_box = gr.Checkbox(label="Also show the rule-based result (LanguageTool)", value=False)
    button = gr.Button("Check grammar", variant="primary")
    gr.Examples(EXAMPLES, inputs=text_box)
    message_box = gr.Markdown()
    diff_box = gr.HighlightedText(label="Changes", color_map=COLORS, show_legend=True)
    result_box = gr.Textbox(label="Corrected text (T5 model)", lines=4, show_copy_button=True)
    table_box = gr.Dataframe(headers=["Original", "Corrected"], label="List of changes")
    rules_box = gr.Textbox(label="Rule-based result (LanguageTool)", lines=4)
    button.click(
        check,
        inputs=[text_box, compare_box],
        outputs=[message_box, diff_box, result_box, table_box, rules_box],
    )

if __name__ == "__main__":
    page.launch(server_name="127.0.0.1", server_port=7860, share=False)
```

**Check:**

```powershell
python app.py
```

**Done when:** http://127.0.0.1:7860 opens; the three examples work; an empty text shows an error message. A `DeprecationWarning` about `theme` is expected and harmless.

---

## Step 7. Evaluation

**Goal:** measure both systems on the same 20 sentences.

**File: `grammar_app/metrics.py`**

```python
"""Precision, Recall and F0.5, counted on word edits."""
from grammar_app.diff_utils import get_edits


def count_edits(original: str, prediction: str, reference: str) -> tuple[int, int, int]:
    """Return (right edits, wrong edits, missed edits)."""
    predicted = set(get_edits(original, prediction))
    expected = set(get_edits(original, reference))
    return len(predicted & expected), len(predicted - expected), len(expected - predicted)


def precision_recall_f05(right: int, wrong: int, missed: int) -> tuple[float, float, float]:
    precision = right / (right + wrong) if right + wrong else 1.0
    recall = right / (right + missed) if right + missed else 1.0
    if precision + recall == 0:
        return 0.0, 0.0, 0.0
    f05 = 1.25 * precision * recall / (0.25 * precision + recall)
    return precision, recall, f05
```

**File: `data/test_sentences.csv`**

```csv
id,type,original,reference
1,verb tense,She go to school yesterday.,She went to school yesterday.
2,agreement,He don't like coffee.,He doesn't like coffee.
3,agreement,The students was late for class.,The students were late for class.
4,verb form,I have saw that movie before.,I have seen that movie before.
5,preposition,She is interested on music.,She is interested in music.
6,preposition,He arrived to the airport at noon.,He arrived at the airport at noon.
7,article,I bought a umbrella this morning.,I bought an umbrella this morning.
8,article,My brother is engineer.,My brother is an engineer.
9,plural,There are many childs in the park.,There are many children in the park.
10,plural,She gave me some useful advices.,She gave me some useful advice.
11,word form,He speaks English very good.,He speaks English very well.
12,comparison,This book is more better than that one.,This book is better than that one.
13,spelling,I recieved your message last night.,I received your message last night.
14,agreement,They has been working here since 2020.,They have been working here since 2020.
15,preposition,We discussed about the problem yesterday.,We discussed the problem yesterday.
16,correct,The library opens at nine in the morning.,The library opens at nine in the morning.
17,correct,She has lived in Benghazi for ten years.,She has lived in Benghazi for ten years.
18,correct,"I would like a cup of tea, please.","I would like a cup of tea, please."
19,correct,"If it rains tomorrow, we will stay at home.","If it rains tomorrow, we will stay at home."
20,correct,The report was written by three students.,The report was written by three students.
```

**File: `tests/test_metrics.py`**

```python
import pytest

from grammar_app.metrics import count_edits, precision_recall_f05

WRONG = "She go to school yesterday."
RIGHT = "She went to school yesterday."


def test_counts():
    assert count_edits(WRONG, RIGHT, RIGHT) == (1, 0, 0)       # fixed
    assert count_edits(WRONG, WRONG, RIGHT) == (0, 0, 1)       # missed
    assert count_edits(RIGHT, "She went to a school yesterday.", RIGHT) == (0, 1, 0)  # damaged


def test_f05_prefers_precision():
    high_precision = precision_recall_f05(5, 0, 5)[2]
    high_recall = precision_recall_f05(5, 5, 0)[2]
    assert high_precision > high_recall
    assert precision_recall_f05(8, 2, 8)[2] == pytest.approx(0.7143, abs=1e-3)
    assert precision_recall_f05(0, 1, 1) == (0.0, 0.0, 0.0)
```

**File: `evaluate.py`**

```python
"""Test both systems on data/test_sentences.csv and save the results."""
import csv
from pathlib import Path

from grammar_app.baseline import RuleBasedCorrector
from grammar_app.corrector import GrammarCorrector
from grammar_app.metrics import count_edits, precision_recall_f05

ROOT = Path(__file__).resolve().parent


def evaluate(name, corrector, rows):
    right = wrong = missed = fixed = damaged = 0
    outputs = []
    for row in rows:
        prediction = corrector.correct(row["original"])
        r, w, m = count_edits(row["original"], prediction, row["reference"])
        right, wrong, missed = right + r, wrong + w, missed + m
        is_exact = prediction == row["reference"]
        if row["type"] == "correct":
            damaged += not is_exact
        else:
            fixed += is_exact
        outputs.append({"system": name, **row, "prediction": prediction, "exact": is_exact})
    n_correct = sum(row["type"] == "correct" for row in rows)
    precision, recall, f05 = precision_recall_f05(right, wrong, missed)
    print(f"\n{name}")
    print(f"  Wrong sentences fully fixed : {fixed} / {len(rows) - n_correct}")
    print(f"  Correct sentences damaged   : {damaged} / {n_correct}")
    print(f"  Precision {precision:.2f} | Recall {recall:.2f} | F0.5 {f05:.2f}")
    return outputs


if __name__ == "__main__":
    with open(ROOT / "data" / "test_sentences.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    outputs = evaluate("T5 model", GrammarCorrector(), rows)
    try:
        rules = RuleBasedCorrector()
    except Exception as error:
        print("\nLanguageTool skipped:", error)
    else:
        outputs += evaluate("LanguageTool", rules, rows)
        rules.close()
    (ROOT / "results").mkdir(exist_ok=True)
    # utf-8-sig lets Excel open the file correctly
    with open(ROOT / "results" / "results.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=outputs[0].keys())
        writer.writeheader()
        writer.writerows(outputs)
    print("\nSaved: results/results.csv")
```

**Check:**

```powershell
python -m pytest -q
python evaluate.py
```

**Done when:** all tests pass, both systems print their numbers, and `results/results.csv` exists. Never edit the test sentences to improve the numbers.

---

## Step 8. Offline check and README

**Goal:** be sure the project runs in the presentation room with no internet.

**File: `README.md`**

````markdown
# Grammar Checker

A local web page that corrects English text and shows every change.

- Main model: [vennify/t5-base-grammar-correction](https://huggingface.co/vennify/t5-base-grammar-correction), a T5 model fine-tuned on JFLEG (license CC BY-NC-SA 4.0, non-commercial).
- Baseline: [LanguageTool](https://languagetool.org), a rule-based checker.

## Run (Windows PowerShell, Python 3.12, Java 17 or newer)

```
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python download_model.py
python app.py
```

Then open http://127.0.0.1:7860

## Test

```
python -m pytest -q
python evaluate.py
```
````

**Check:**

```powershell
# turn Wi-Fi off, then:
python app.py
python evaluate.py
```

**Done when:** both work with no internet, including LanguageTool.
