"""Recette de la démonstration par l’API et Streamlit, avec durées par scénario."""

import argparse
from base64 import b64encode
import json
from pathlib import Path
from time import perf_counter

import httpx

from maintenance_demo import ACCOUNTS, DEMO


def verify(api_url, web_url, photo, exercise_ticket):
    accounts = json.loads(ACCOUNTS.read_text(encoding="utf-8"))
    rows = []

    def measure(name, check):
        start = perf_counter()
        check()
        duration = round(perf_counter() - start, 2)
        rows.append({"scenario": name, "status": "ok", "seconds": duration})
        print(f"{name} · OK · {duration:.2f} s", flush=True)

    with httpx.Client(base_url=api_url.rstrip("/") + "/", timeout=195) as client:
        def send(method, path, group, **options):
            return client.request(method, path, headers={"Authorization": f"Bearer {accounts[group]}"},
                                  **options)

        def question(text, group, image=None):
            payload = {"question": text, "photo_base64": b64encode(image).decode() if image else None}
            response = send("POST", "maintenance/ask", group, json=payload)
            response.raise_for_status()
            return response.json()

        def activity(group, equipment):
            response = send("GET", f"maintenance/equipment/{equipment}/activity", group)
            response.raise_for_status()
            return response.json()

        def checked_sources(result, document, term):
            assert term in result["answer"].lower(), result["answer"]
            assert {row["document_id"] for row in result["sources"]} == {document}
            assert result["status"] == "answered"
            assert {row["element_id"] for row in result["citations"]} == {row["element_id"] for row in result["sources"]}
            assert "Construction et contrôle des références" in result["trajectory"]

        def health():
            client.get("healthz").raise_for_status()
            if web_url:
                httpx.get(web_url.rstrip("/") + "/_stcore/health", timeout=5).raise_for_status()

        def forbidden():
            response = send("GET", "maintenance/equipment/C200/activity", "pompes")
            assert response.status_code == 403

        def ticket_flow():
            before = activity("pompes", "P100")["tickets"]
            proposed = question("P100 affiche E17. Prépare un ticket.", "pompes")["ticket_action"]
            assert proposed["status"] == "pending"
            draft = proposed["draft"]
            assert activity("pompes", "P100")["tickets"] == before
            approval = send("POST", "maintenance/tickets/approve", "pompes", json=draft)
            approval.raise_for_status()
            created = approval.json()
            assert created["status"] == "created"
            replay = send("POST", "maintenance/tickets/approve", "pompes", json=draft).json()
            assert replay["ticket"]["ticket_id"] == created["ticket"]["ticket_id"]
            assert len(activity("pompes", "P100")["tickets"]) == len(before) + 1

        measure("API et interface disponibles", health)
        measure("E17 · pompe P100", lambda: checked_sources(question("P100 E17", "pompes"), "P100-01", "niveau"))
        measure("E17 · compresseur C200", lambda: checked_sources(question("C200 E17", "compresseurs"), "C200-01", "filtre"))
        measure("Accès croisé rejeté", forbidden)

        def history():
            assert len(activity("pompes", "P100")["history"]) == 2

        def ambiguous():
            result = question("E17", "supervision")
            assert not result["sources"] and "Précisez" in result["answer"]
            assert result["status"] == "needs_clarification"

        measure("Historique autorisé", history)
        measure("Modèle ambigu · clarification", ambiguous)
        if photo:
            capture = (DEMO / "pompes" / "capture-P100.png").read_bytes()
            measure("Photo P100", lambda: checked_sources(question("Que signifie ce code ?", "pompes", capture),
                                                         "P100-01", "niveau"))
        if exercise_ticket:
            measure("Brouillon, approbation et idempotence", ticket_flow)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8768/")
    parser.add_argument("--web", default="http://127.0.0.1:8502/")
    parser.add_argument("--photo", action="store_true")
    parser.add_argument("--exercise-ticket", action="store_true", help="Crée un ticket fictif dans le registre testé.")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    results = verify(args.api, args.web, args.photo, args.exercise_ticket)
    if args.report:
        args.report.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
