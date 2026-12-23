"""Cross-encoder multilingue sur CPU et tête de reclassement entraînable."""

from functools import cached_property, lru_cache
import json
import os

import numpy as np
from tokenizers import Tokenizer

from encoders import cpu_session, prepare_model
from retrieval import MODELS, ROOT, words

MODEL = "SugoLabs/mmarco-mMiniLMv2-L12-H384-v1"
REVISION = "6772eee1ea62dc82e1fcaaf3ed90c269fdcb1fcf"
FILES = ("tokenizer.json", "onnx/model_quantized.onnx")
MODEL_DIR = MODELS / "maintenance-reranker"
BENCHMARK_DIR = ROOT / "artifacts" / "maintenance" / "evaluation"
WEIGHTS = BENCHMARK_DIR / "reranker.json"
FEATURES = ("score_mmarco", "rang_initial", "couverture_mots_question", "couverture_intitule")


class CrossEncoder:
    def prepare(self):
        prepare_model(MODEL_DIR, MODEL, REVISION, FILES)

    @cached_property
    def model(self):
        return cpu_session(MODEL_DIR / FILES[1])

    @cached_property
    def tokenizer(self):
        tokenizer = Tokenizer.from_file(str(MODEL_DIR / FILES[0]))
        pad = tokenizer.token_to_id("<pad>")
        tokenizer.enable_padding(pad_id=pad, pad_token="<pad>")
        tokenizer.enable_truncation(max_length=256)
        return tokenizer

    def score(self, pairs):
        scores = []
        for start in range(0, len(pairs), 24):
            tokens = self.tokenizer.encode_batch(pairs[start:start + 24])
            feed = {
                "input_ids": np.asarray([value.ids for value in tokens], dtype=np.int64),
                "attention_mask": np.asarray([value.attention_mask for value in tokens], dtype=np.int64),
                "token_type_ids": np.asarray([value.type_ids for value in tokens], dtype=np.int64),
            }
            model_inputs = {item.name: feed[item.name] for item in self.model.get_inputs()}
            result = self.model.run(["logits"], model_inputs)[0]
            scores.extend(result.reshape(-1))
        return np.asarray(scores, dtype=float) / 6


def pairs_for(question, candidates):
    return [(question, item["text"]) for item in candidates]


def features(question, candidates, scores):
    query = words(question)
    rows = []
    for position, (record, score) in enumerate(zip(candidates, scores, strict=True), 1):
        paragraphs = record["text"].split("\n\n")
        title = words(paragraphs[1] if len(paragraphs) > 1 else record.get("caption", paragraphs[0]))
        rows.append((score, 1 / position, len(query & words(record["text"])) / max(len(query), 1),
                     len(query & title) / max(len(title), 1)))
    return np.asarray(rows, dtype=float).reshape(-1, len(FEATURES))


def fit_head(differences, steps=300, learning_rate=0.08, l2=0.03):
    """Apprend une correction du score préentraîné par perte logistique pairwise."""
    weights = np.zeros(len(FEATURES))
    for _ in range(steps):
        margins = differences[:, 0] + differences @ weights
        odds = 1 / (1 + np.exp(np.clip(margins, -40, 40)))
        gradient = -(differences.T @ odds) / len(differences) + l2 * weights
        weights -= learning_rate * gradient
    return weights


def rank(matrix, weights=None):
    scores = matrix[:, 0]
    if weights is not None:
        scores = scores + matrix @ weights
    return np.argsort(-scores, kind="stable")


@lru_cache(maxsize=1)
def production_encoder():
    return CrossEncoder()


@lru_cache(maxsize=1)
def load_weights():
    artifact = json.loads(WEIGHTS.read_text(encoding="utf-8"))
    if artifact["revision"] != REVISION or tuple(artifact["features"]) != FEATURES:
        raise ValueError("La tête du reranker est incompatible. Relancez evaluate_maintenance.py.")
    weights = np.asarray(artifact["weights"], dtype=float)
    if weights.shape != (len(FEATURES),) or not np.isfinite(weights).all():
        raise ValueError("La tête du reranker est invalide. Relancez evaluate_maintenance.py.")
    return weights


def lora_rank(question, candidates):
    import subprocess

    environment = ROOT / "artifacts" / "lora-venv"
    default_python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = os.environ.get("MAINTIDOC_LORA_PYTHON", str(default_python))
    env = {**os.environ, "HF_HOME": os.environ.get("HF_HOME", str(ROOT / "artifacts" / "lora-hf")),
           "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1"}
    completed = subprocess.run([python, str(ROOT / "lora_score_worker.py")],
                               input=json.dumps(pairs_for(question, candidates), ensure_ascii=False),
                               encoding="utf-8", capture_output=True, check=True, timeout=40, env=env,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    scores = np.asarray(json.loads(completed.stdout), dtype=float)
    if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
        raise ValueError("Scores LoRA invalides.")
    return [candidates[i] for i in np.argsort(-scores, kind="stable")]


def rescore_authorized(question, candidates):
    mode = os.environ.get("MAINTIDOC_RERANKER", "baseline")
    if mode not in ("baseline", "pretrained", "adapted", "lora"):
        raise ValueError("Mode de reranker inconnu.")
    if mode == "baseline" or len(candidates) < 2:
        return candidates
    if mode == "lora":
        return lora_rank(question, candidates)
    encoder = production_encoder()
    matrix = features(question, candidates, encoder.score(pairs_for(question, candidates)))
    weights = load_weights() if mode == "adapted" else None
    return [candidates[i] for i in rank(matrix, weights)]
