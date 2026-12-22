"""Mesure la latence des demandes simples du parcours Maintenance via l’API."""

import argparse
from base64 import b64encode
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import httpx

from maintenance_demo import ACCOUNTS, DEMO, EQUIPMENT


TEXT_QUESTIONS = (
    "{model} E17",
    "Que signifie le code E17 sur {model} ?",
    "L’écran de {model} affiche E17. Quelle est la cause ?",
    "Le voyant E17 est affiché sur {model}. Que dit le manuel ?",
    "Quelle procédure le document prévoit-il pour E17 sur {model} ?",
    "J’observe le code E17 sur {model}. Que dois-je signaler ?",
)
PHOTO_QUESTIONS = (
    "",
    "Que signifie ce code ?",
    "Quel équipement est sur cette photo et que dit le manuel ?",
    "Quelle procédure correspond à l’alarme affichée ?",
)


def benchmark(api_url):
    accounts = json.loads(ACCOUNTS.read_text(encoding="utf-8"))
    rows = []
    with httpx.Client(base_url=api_url.rstrip("/") + "/", timeout=195) as client:
        client.get("healthz").raise_for_status()
        for family, (model, _, cause, _) in EQUIPMENT.items():
            photo = b64encode((DEMO / family / f"capture-{model}.png").read_bytes()).decode()
            for modality, questions in (("text", TEXT_QUESTIONS), ("photo", PHOTO_QUESTIONS)):
                for question in questions:
                    start = perf_counter()
                    response = client.post(
                        "maintenance/ask",
                        headers={"Authorization": f"Bearer {accounts[family]}"},
                        json={"question": question.format(model=model),
                              "photo_base64": photo if modality == "photo" else None},
                    )
                    elapsed = round(perf_counter() - start, 3)
                    passed = False
                    if response.is_success:
                        result = response.json()
                        passed = (
                            result.get("status") == "answered"
                            and result.get("equipment_id") == model
                            and cause in result.get("answer", "").lower()
                            and {item["document_id"] for item in result.get("citations", [])} == {f"{model}-01"}
                        )
                    row = {"model": model, "modality": modality, "question": question.format(model=model),
                           "http_status": response.status_code, "passed": passed, "seconds": elapsed}
                    rows.append(row)
                    print(f"{model} · {modality} · {'OK' if passed else 'ÉCHEC'} · {elapsed:.2f} s", flush=True)
    summary = {}
    for modality in ("all", "text", "photo"):
        subset = [row for row in rows if modality == "all" or row["modality"] == modality]
        durations = [row["seconds"] for row in subset]
        summary[modality] = {
            "cases": len(subset), "passed": sum(row["passed"] for row in subset),
            "median_seconds": round(median(durations), 3),
            "p95_seconds": round(quantiles(durations, n=20, method="inclusive")[-1], 3),
            "over_60_seconds": sum(duration > 60 for duration in durations),
        }
    return {"corpus": "fictif – deux équipements, alarme E17", "summary": summary, "results": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8768/")
    parser.add_argument("--report", type=Path, default=DEMO / "evaluation" / "latence-e17.json")
    args = parser.parse_args()
    report = benchmark(args.api)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2), flush=True)
    if report["summary"]["all"]["passed"] != report["summary"]["all"]["cases"]:
        raise SystemExit(1)
