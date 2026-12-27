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
