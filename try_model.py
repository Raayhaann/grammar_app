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
