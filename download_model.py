"""Run once, with internet: saves the model inside the project so it works offline later."""
from huggingface_hub import snapshot_download

from grammar_app.corrector import MODEL_DIR

if __name__ == "__main__":
    snapshot_download("vennify/t5-base-grammar-correction", local_dir=MODEL_DIR)
    print("Model saved in:", MODEL_DIR)
