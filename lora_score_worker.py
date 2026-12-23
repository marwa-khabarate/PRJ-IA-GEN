"""Inférence LoRA dans l'environnement d'entraînement séparé."""

import json
import sys

from annotation_review import EVALUATION
from train_lora import MODEL, REVISION


def score(pairs):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    directory = EVALUATION / "lora"
    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    if report["model"] != MODEL or report["revision"] != REVISION or report.get("smoke_test"):
        raise ValueError("Adaptateur LoRA incompatible.")
    torch.set_num_threads(2)
    base = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION,
                                                              use_safetensors=True, local_files_only=True)
    model = PeftModel.from_pretrained(base, directory).eval()
    tokenizer = AutoTokenizer.from_pretrained(directory)
    scores = []
    with torch.inference_mode():
        for start in range(0, len(pairs), 4):
            batch = pairs[start:start + 4]
            encoded = tokenizer([q for q, _ in batch], [p for _, p in batch], padding=True,
                                truncation=True, max_length=192, return_tensors="pt")
            scores.extend(model(**encoded).logits.flatten().tolist())
    return scores


if __name__ == "__main__":
    print(json.dumps(score(json.load(sys.stdin))))
