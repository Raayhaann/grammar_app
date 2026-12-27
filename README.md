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
