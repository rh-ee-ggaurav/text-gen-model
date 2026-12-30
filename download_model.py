#!/usr/bin/env python3
#
# Downloads the DistilGPT2 model from HuggingFace Hub and saves it locally.
# Run this BEFORE building the container image — the model files (~330MB)
# get baked into the container.
#
# AutoModelForCausalLM  = generative model (produces text, token by token)
# AutoModelForSequenceClassification = predictive model (assigns labels/scores)
# We use CausalLM because this is a text generation (generative AI) application.
#
# Usage:
#   pip install transformers torch
#   python download_model.py
#

from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "distilgpt2"       # 82M parameter model, runs on CPU
SAVE_PATH = "./models/distilgpt2"


def main():
    print(f"Downloading {MODEL_NAME} from HuggingFace...")

    # Download tokenizer (converts text <-> tokens) and model weights
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    # Save locally — these files go into the container image
    tokenizer.save_pretrained(SAVE_PATH)
    model.save_pretrained(SAVE_PATH)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model and tokenizer saved to {SAVE_PATH}")
    print(f"Model size: {param_count / 1e6:.1f}M parameters")


if __name__ == "__main__":
    main()
