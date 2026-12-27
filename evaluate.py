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
