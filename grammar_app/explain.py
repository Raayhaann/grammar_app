"""Look inside T5: collect the real numbers behind one correction, for the diagram."""
import torch

from grammar_app.corrector import PREFIX, GrammarCorrector
from grammar_app.diff_utils import highlight
from grammar_app.text_utils import split_sentences

MAX_TOKENS = 40       # a longer sentence would make the diagram unreadable
EMBEDDING_CELLS = 32  # how many of the vector's numbers are drawn
TOP_K = 5             # candidates shown for every decoder step


def first_sentence(text: str) -> str:
    return next((s for s, _ in split_sentences(text) if s), "")


def explain(corrector: GrammarCorrector, sentence: str) -> dict:
    tokenizer, model = corrector.tokenizer, corrector.model
    inputs = tokenizer(PREFIX + sentence, return_tensors="pt")
    n_tokens = inputs.input_ids.shape[1]
    if n_tokens > MAX_TOKENS:
        raise ValueError(f"The sentence has {n_tokens} tokens. The diagram limit is {MAX_TOKENS}.")
    if tokenizer.unk_token_id in inputs.input_ids[0]:
        raise ValueError("The sentence has symbols the model does not know. Use English text.")

    with torch.no_grad():
        # 1) Write the corrected sentence, with the same settings as corrector.py
        output_ids = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            num_beams=5,
            do_sample=False,
            max_new_tokens=n_tokens + 32,
        )
        # 2) Run the model once more on that result, and this time keep the internal numbers.
        #    The decoder reads tokens 0..t and predicts token t+1.
        decoder_input, predicted = output_ids[:, :-1], output_ids[0, 1:]
        result = model(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            decoder_input_ids=decoder_input,
            output_attentions=True,
        )
        vectors = model.get_input_embeddings()(inputs.input_ids)[0, :, :EMBEDDING_CELLS]

    def tokens(ids) -> list[dict]:
        ids = [int(i) for i in ids]
        return [{"id": i, "text": t} for i, t in zip(ids, tokenizer.convert_ids_to_tokens(ids))]

    def attention(layers) -> list:
        # [layer][head][reading token][token it looks at], as whole numbers out of 1000
        return [(layer[0] * 1000).round().int().tolist() for layer in layers]

    probabilities = result.logits[0].softmax(dim=-1)
    steps = []
    for step_probs, chosen_id in zip(probabilities, predicted):
        top = step_probs.topk(TOP_K)
        steps.append({
            "chosen": tokens([chosen_id])[0] | {"p": float(step_probs[chosen_id])},
            "top": [t | {"p": float(p)} for t, p in zip(tokens(top.indices), top.values)],
        })

    corrected = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    sentence_ids = tokenizer(sentence).input_ids
    changed_steps = [
        i for i, new in enumerate(predicted.tolist())
        if i >= len(sentence_ids) or new != sentence_ids[i]
    ]
    config = model.config
    return {
        "prefix": PREFIX,
        "sentence": sentence,
        "sentence_length": len(sentence_ids),
        "corrected": corrected,
        "diff": highlight(sentence, corrected),
        "model": {
            "encoder_layers": config.num_layers,
            "decoder_layers": config.num_decoder_layers,
            "heads": config.num_heads,
            "vector": config.d_model,
            "vocabulary": config.vocab_size,
            "parameters": sum(p.numel() for p in model.parameters()),
        },
        "input": tokens(inputs.input_ids[0]),
        "decoder_input": tokens(decoder_input[0]),
        "vectors": [[round(float(x), 3) for x in row] for row in vectors],
        "encoder_attention": attention(result.encoder_attentions),
        "cross_attention": attention(result.cross_attentions),
        "decoder_attention": attention(result.decoder_attentions),
        "steps": steps,
        "first_change": changed_steps[0] if changed_steps else None,
    }
