"""The second page of the app: an interactive diagram of what T5 does with a sentence."""
import html
import json
from pathlib import Path

import gradio as gr

from grammar_app.explain import explain, first_sentence

TEMPLATE = Path(__file__).with_name("t5_diagram.html")
EXAMPLES = [
    "She go to school yesterday.",
    "He don't like coffee.",
    "There are many childs in the park.",
    "The library opens at nine in the morning.",
]


def render(data: dict) -> str:
    """Put the numbers inside the HTML template, then the template inside an iframe."""
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    page = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload)
    return (
        f'<iframe srcdoc="{html.escape(page, quote=True)}" title="How T5 works" '
        'style="display:block;width:100%;height:700px;border:0;border-radius:8px;background:#1d3a33">'
        "</iframe>"
    )


def build_diagram_page(corrector) -> None:
    def show(text: str) -> str:
        sentence = first_sentence(text)
        if not any(ch.isalpha() for ch in sentence):
            raise gr.Error("Please write an English sentence first.")
        try:
            return render(explain(corrector, sentence))
        except ValueError as error:
            raise gr.Error(str(error))

    with gr.Row(equal_height=True):
        text_box = gr.Textbox(
            value=EXAMPLES[0], placeholder="Write one English sentence", max_lines=1,
            show_label=False, container=False, scale=5,
        )
        button = gr.Button("Follow this sentence", variant="primary", scale=1, min_width=190)
    diagram = gr.HTML(padding=False)
    gr.Examples(
        EXAMPLES, inputs=text_box, outputs=diagram, fn=show,
        run_on_click=True, cache_examples=False, label="Try another sentence",
    )
    button.click(show, inputs=text_box, outputs=diagram)
    text_box.submit(show, inputs=text_box, outputs=diagram)
