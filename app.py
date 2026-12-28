"""The web page. Run: python app.py, then open http://127.0.0.1:7860"""
import os

# Must be set before importing the libraries: no online calls during the presentation.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr

from grammar_app.baseline import RuleBasedCorrector
from grammar_app.corrector import GrammarCorrector
from grammar_app.diagram_page import build_diagram_page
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
theme = gr.themes.Default(
    font=["Segoe UI", "Arial", "sans-serif"], font_mono=["Consolas", "monospace"],
    primary_hue="emerald",
).set(
    button_primary_background_fill="#f7d56b", button_primary_background_fill_dark="#f7d56b",
    button_primary_background_fill_hover="#ffe28a", button_primary_background_fill_hover_dark="#ffe28a",
    button_primary_text_color="#16302a", button_primary_text_color_dark="#16302a",
)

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

with page.route("How T5 works", "/t5"):
    build_diagram_page(model)

if __name__ == "__main__":
    page.launch(server_name="127.0.0.1", server_port=7860, share=False)
