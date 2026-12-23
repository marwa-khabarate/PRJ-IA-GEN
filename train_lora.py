"""Entraîne un adaptateur LoRA du reranker multilingue à partir des paires relues."""

import argparse
from collections import defaultdict
import json
from math import log2
import os
from pathlib import Path
import random

from annotation_review import EVALUATION, export_pairs

MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REVISION = "1427fd652930e4ba29e8149678df786c240d8825"


def load_dataset(allow_synthetic):
    rows = export_pairs()
    splits = defaultdict(list)
    document_splits = {}
    for row in rows:
        document = (row["family"], row["document_id"])
        previous = document_splits.setdefault(document, row["split"])
        if previous != row["split"]:
            raise ValueError("Fuite documentaire entre lots.")
        if allow_synthetic or row["human_validated"]:
            splits[row["split"]].append(row)
    return splits


def ranking_metrics(rows, scores):
    groups = defaultdict(list)
    for row, score in zip(rows, scores, strict=True):
        groups[row["family"], row["question"]].append((row["grade"], score))
    metrics = []
    for values in groups.values():
        grades = [grade for grade, score in sorted(values, key=lambda item: -item[1])]
        ideal = sorted(grades, reverse=True)
        dcg = sum((2 ** grade - 1) / log2(i + 2) for i, grade in enumerate(grades[:5]))
        best = sum((2 ** grade - 1) / log2(i + 2) for i, grade in enumerate(ideal[:5]))
        relevant = sum(grade >= 2 for grade in grades)
        if relevant:
            metrics.append({"nDCG@5": dcg / best, "Recall@5": sum(g >= 2 for g in grades[:5]) / relevant,
                            "MRR@10": next((1 / i for i, g in enumerate(grades[:10], 1) if g >= 2), 0)})
    if not metrics:
        raise ValueError("Aucune question avec passage pertinent pour l'évaluation.")
    return {key: sum(item[key] for item in metrics) / len(metrics) for key in metrics[0]}


def train(args, splits):
    os.environ.setdefault("HF_HOME", str(EVALUATION.parent.parent / "lora-hf"))
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, use_safetensors=True).to(device)

    def encode(rows):
        return tokenizer([r["question"] for r in rows], [r["passage"] for r in rows],
                         padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)

    def evaluate(model):
        model.eval()
        summary = {}
        with torch.inference_mode():
            for split in ("validation", "test"):
                rows = splits[split]
                scores = []
                for start in range(0, len(rows), args.batch_size):
                    scores.extend(model(**encode(rows[start:start + args.batch_size])).logits.flatten().cpu().tolist())
                summary[split] = ranking_metrics(rows, scores)
        return summary

    before = evaluate(model)
    model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16,
                                            lora_dropout=0.05, target_modules=["query", "value"]))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
    loss_function = torch.nn.BCEWithLogitsLoss()
    training = list(splits["train"])
    losses = []
    for epoch in range(args.epochs):
        random.shuffle(training)
        model.train()
        for start in range(0, len(training), args.batch_size):
            batch = training[start:start + args.batch_size]
            logits = model(**encode(batch)).logits.flatten()
            labels = torch.tensor([row["grade"] / 3 for row in batch], device=device, dtype=torch.float32)
            loss = loss_function(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
            if len(losses) % 50 == 0:
                print(f"Lots entraînés : {len(losses)} · perte {losses[-1]:.4f}", flush=True)
        print(f"Époque {epoch + 1}/{args.epochs} terminée", flush=True)
    after = evaluate(model)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    report = {"model": MODEL, "revision": REVISION, "device": str(device),
              "smoke_test": args.smoke,
              "human_verified_only": not args.allow_synthetic,
              "counts": {split: len(rows) for split, rows in splits.items()},
              "loss": losses, "pretrained": before, "lora": after}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"pretrained": before, "lora": after}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--allow-synthetic", action="store_true", help="Autorise un pilote avec des notes automatiques.")
    parser.add_argument("--smoke", action="store_true", help="Vérifie le pipeline sur quelques questions synthétiques.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    splits = load_dataset(args.allow_synthetic)
    print(json.dumps({split: len(splits[split]) for split in ("train", "validation", "test")}))
    if args.prepare_only:
        return
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Les époques et la taille des lots doivent être positives.")
    if args.smoke:
        if not args.allow_synthetic:
            parser.error("Le test exploratoire requiert --allow-synthetic.")
        for split, rows in splits.items():
            selected = list(dict.fromkeys((row["family"], row["question"]) for row in rows))[:2]
            splits[split] = [row for row in rows if (row["family"], row["question"]) in selected]
    elif not 800 <= len(splits["train"]) <= 1500 or not splits["validation"] or not splits["test"]:
        parser.error("Préparez 800 à 1500 paires d'entraînement et les lots validation/test.")
    args.output = args.output or EVALUATION / ("lora-smoke" if args.smoke else "lora")
    train(args, splits)


if __name__ == "__main__":
    main()
