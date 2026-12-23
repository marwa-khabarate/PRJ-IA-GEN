"""Relecture des paires question-passage et suivi des résultats expérimentaux."""

from hashlib import sha256
import json
import sqlite3
from contextlib import closing
from pathlib import Path

DEMO = Path(__file__).resolve().parent / "artifacts" / "maintenance"
EVALUATION = DEMO / "evaluation"


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pairs():
    cases = lines(EVALUATION / "questions.jsonl")
    cases_by_question = {(row["family"], row["question"]): row for row in cases}
    elements = {}
    for manifest in DEMO.glob("*/elements.jsonl"):
        elements.update({row["element_id"]: row for row in lines(manifest)})
    candidates = {}
    for triplet in lines(EVALUATION / "triplets-train.jsonl"):
        case = cases_by_question[triplet["family"], triplet["question"]]
        for element in (triplet["positive"], triplet["negative"]):
            candidates[case["family"], case["question"], element] = case
    for ranking in lines(EVALUATION / "classements.jsonl"):
        if ranking["mode"] != "baseline":
            continue
        case = cases_by_question[ranking["family"], ranking["question"]]
        for element in {*ranking["ranking"], *case["relevant_elements"]}:
            candidates[case["family"], case["question"], element] = case
    document_splits = {(row["family"], row["document_id"]): row["split"] for row in cases}
    output = []
    for (family, question, element_id), case in sorted(candidates.items()):
        source = elements[element_id]
        if document_splits[family, source["document_id"]] != case["split"]:
            raise ValueError("Une paire traverse les lots documentaires.")
        pair_id = sha256(f"{family}\n{question}\n{element_id}".encode()).hexdigest()
        output.append({"pair_id": pair_id, "family": family, "split": case["split"], "question": question,
                       "document_id": source["document_id"], "element_id": element_id, "passage": source["text"],
                       "automatic_grade": 3 if element_id in case["relevant_elements"] else 0,
                       "provenance": "corpus fictif"})
    return output


def connect_reviews():
    EVALUATION.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(EVALUATION / "annotations.sqlite3", timeout=10)
    connection.execute("""CREATE TABLE IF NOT EXISTS reviews (
        pair_id TEXT PRIMARY KEY, grade INTEGER NOT NULL CHECK (grade BETWEEN 0 AND 3),
        reviewed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""")
    return connection


def reviewed_grades():
    with closing(connect_reviews()) as connection:
        return dict(connection.execute("SELECT pair_id, grade FROM reviews").fetchall())


def save_review(pair_id, grade):
    if type(grade) is not int or not 0 <= grade <= 3:
        raise ValueError("La pertinence doit être comprise entre 0 et 3.")
    if not any(row["pair_id"] == pair_id for row in pairs()):
        raise ValueError("Paire introuvable.")
    with closing(connect_reviews()) as connection, connection:
        connection.execute("""INSERT INTO reviews (pair_id, grade) VALUES (?, ?)
            ON CONFLICT(pair_id) DO UPDATE SET grade = excluded.grade, reviewed_at = CURRENT_TIMESTAMP""",
                           (pair_id, grade))


def export_pairs():
    grades = reviewed_grades()
    return [{**row, "grade": grades.get(row["pair_id"], row["automatic_grade"]),
             "human_validated": row["pair_id"] in grades} for row in pairs()]


if __name__ == "__main__":
    output = export_pairs()
    path = EVALUATION / "paires-annotees.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output), encoding="utf-8")
    print(f"{len(output)} paires, {sum(row['human_validated'] for row in output)} validées manuellement.")
