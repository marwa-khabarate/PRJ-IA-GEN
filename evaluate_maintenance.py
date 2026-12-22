"""Construit le jeu annoté, entraîne la tête et compare les trois classements."""

import argparse
from collections import defaultdict
import json
from math import log2
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from maintenance_benchmark import annotations
from maintenance_demo import CLIP_LABELS, DEMO, EQUIPMENT
from maintenance_retrieval import candidates_for
from reranker import (BENCHMARK_DIR, FEATURES, MODEL, REVISION, WEIGHTS, CrossEncoder, features,
                      fit_head, pairs_for, rank)
from retrieval import CorpusIndex


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def prepare_benchmark():
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    cases, indexes = [], {}
    for family, details in EQUIPMENT.items():
        directory = DEMO / family
        original = directory / "elements.jsonl"
        records = [json.loads(line) for line in original.read_text(encoding="utf-8").splitlines()]
        by_split = defaultdict(dict)
        for case in annotations(family, details[0]):
            matching = [row for row in records if row["document_id"] == case["document_id"]]
            relevance = [row["element_id"] for row in matching if row["type"] == "text"]
            if not relevance:
                raise ValueError(f"Passage annoté introuvable dans {case['document_id']}")
            cases.append({**case, "relevant_elements": relevance})
            for row in matching:
                by_split[case["split"]][row["element_id"]] = row
        documents = [{r["document_id"] for r in part.values()} for part in by_split.values()]
        if len(set.union(*documents)) != sum(map(len, documents)):
            raise ValueError("Un document est partagé entre plusieurs lots.")
        for split, partition in by_split.items():
            manifest = directory / f"evaluation-{split}.jsonl"
            write_jsonl(manifest, partition.values())
            index = CorpusIndex(manifest, clip_labels=CLIP_LABELS)
            if not index.manifest_path.is_file():
                index.build()
            indexes[family, split] = index.open()
    write_jsonl(BENCHMARK_DIR / "questions.jsonl", cases)
    return cases, indexes


def prepare_candidates(cases, indexes):
    samples = []
    for case in cases:
        index = indexes[case["family"], case["split"]]
        items = candidates_for(index, case["question"])
        samples.append((case, items))
    return samples


def score_candidates(samples, encoder):
    pairs = list(dict.fromkeys(pair for case, items in samples for pair in pairs_for(case["question"], items)))
    print(f"Inférence du cross-encoder sur {len(pairs)} paires distinctes.", flush=True)
    scores_by_pair = {}
    for start in range(0, len(pairs), 144):
        part = pairs[start:start + 144]
        scores_by_pair.update(zip(part, encoder.score(part), strict=True))
        print(f"Paires calculées · {start + len(part)}/{len(pairs)}", flush=True)
    return [features(case["question"], items, [scores_by_pair[pair] for pair in pairs_for(case["question"], items)])
            for case, items in samples]


def train(samples, matrices):
    differences, triplets = [], []
    for (case, items), matrix in zip(samples, matrices, strict=True):
        if case["split"] != "train":
            continue
        positives = [i for i, item in enumerate(items) if item["element_id"] in case["relevant_elements"]]
        for pos in positives:
            for neg, item in enumerate(items):
                if item["element_id"] in case["relevant_elements"]:
                    continue
                differences.append(matrix[pos] - matrix[neg])
                triplets.append({"question": case["question"], "family": case["family"],
                                 "positive": items[pos]["element_id"], "negative": item["element_id"],
                                 "positive_document": items[pos]["document_id"], "negative_document": item["document_id"],
                                 "synthetic": True})
    if len(triplets) < 800:
        raise ValueError(f"Seulement {len(triplets)} triplets disponibles.")
    write_jsonl(BENCHMARK_DIR / "triplets-train.jsonl", triplets)
    return fit_head(np.asarray(differences)), len(triplets)


def metrics(ranking, relevant):
    hits = set(ranking[:5]) & relevant
    dcg = sum(1 / log2(rank_number + 2) for rank_number, item in enumerate(ranking[:5]) if item in relevant)
    ideal = sum(1 / log2(rank_number + 2) for rank_number in range(min(5, len(relevant))))
    reciprocal = next((1 / position for position, item in enumerate(ranking[:10], 1) if item in relevant), 0)
    return {"Recall@5": len(hits) / len(relevant), "nDCG@5": dcg / ideal, "MRR@10": reciprocal}


def evaluate(samples, matrices, weights):
    runs, buckets = [], defaultdict(list)
    for (case, items), matrix in zip(samples, matrices, strict=True):
        if case["split"] == "train":
            continue
        required = set(case["relevant_elements"])
        for name, order in (("baseline", range(len(items))), ("pretrained", rank(matrix)),
                            ("adapted", rank(matrix, weights))):
            ranked = [items[i]["element_id"] for i in order]
            values = metrics(ranked, required)
            runs.append({**case, "mode": name, "ranking": ranked, "metrics": values})
            buckets[case["split"], name].append(values)
    return runs, {split: {mode: {metric: float(np.mean([row[metric] for row in values]))
                                for metric in values[0]}
                         for (subset, mode), values in buckets.items() if subset == split}
                  for split in ("validation", "test")}


def save_report(summary, examples, cases):
    counts = {part: sum(case["split"] == part for case in cases) for part in ("train", "validation", "test")}
    lines = [
        "# Évaluation du reranker MaintiDoc", "",
        f"Le pilote utilise {counts['test']} questions de test et {counts['validation']} questions de validation annotées. "
        f"L’entraînement utilise {examples} triplets synthétiques issus de {counts['train']} questions, "
        "avec des passages négatifs du même équipement.", "",
        "Les documents d’apprentissage, de validation et de test sont disjoints. Les trois modes partent "
        "du même ensemble de candidats autorisés pour une question. Les métriques mesurent le passage textuel annoté.", "",
        f"Le cross-encoder multilingue `{MODEL}` reste gelé. L’adaptation apprend une tête de classement "
        "sur son score, le rang initial et le recouvrement lexical. Le corpus et le jeu de test sont synthétiques.", "",
        "| Lot | Mode | Recall@5 | nDCG@5 | MRR@10 |", "| --- | --- | ---: | ---: | ---: |",
    ]
    for split, modes in summary.items():
        for mode, results in modes.items():
            lines.append(f"| {split} | {mode} | {results['Recall@5']:.3f} | {results['nDCG@5']:.3f} | {results['MRR@10']:.3f} |")
    test = summary["test"]
    best = max(test, key=lambda mode: test[mode]["nDCG@5"])
    gain = test["adapted"]["nDCG@5"] - test["pretrained"]["nDCG@5"]
    lines.extend(["", f"Sur le test, le nDCG@5 le plus élevé est obtenu par `{best}`. "
                  f"L’écart de l’adaptation par rapport au modèle préentraîné est de {gain:+.3f} point de nDCG@5.",
                  "L’application conserve la recherche initiale par défaut."])
    (BENCHMARK_DIR / "rapport.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (BENCHMARK_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", help="Construit uniquement les lots annotés.")
    args = parser.parse_args()
    cases, indexes = prepare_benchmark()
    if args.prepare_only:
        return
    encoder = CrossEncoder()
    encoder.prepare()
    samples = prepare_candidates(cases, indexes)
    matrices = score_candidates(samples, encoder)
    weights, examples = train(samples, matrices)
    runs, summary = evaluate(samples, matrices, weights)
    write_jsonl(BENCHMARK_DIR / "classements.jsonl", runs)
    save_report(summary, examples, cases)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=BENCHMARK_DIR, delete=False) as stream:
        json.dump({"revision": REVISION, "features": FEATURES, "weights": weights.tolist()}, stream, indent=2)
    Path(stream.name).replace(WEIGHTS)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
