"""Génère et indexe les documents fictifs des deux familles de maintenance."""

import json
from pathlib import Path
import secrets
from tempfile import NamedTemporaryFile

from PIL import Image, ImageDraw, ImageFont
import pymupdf

from ingest import ingest
from retrieval import ROOT, CorpusIndex

DEMO = ROOT / "artifacts" / "maintenance"
ACCOUNTS = DEMO / "comptes-demo.json"
EQUIPMENT = {
    "pompes": ("P100", "Pompe", "niveau du réservoir trop bas", "Consulter le niveau indiqué et signaler cette alarme au responsable."),
    "compresseurs": ("C200", "Compresseur", "échéance de contrôle du filtre", "Consulter le registre du filtre et demander un contrôle planifié."),
}
CLIP_LABELS = {
    "a digital machine display showing a warning code": "écran d’équipement avec code d’alarme",
    "a table with rows and columns": "tableau de données",
}
TOPICS = (
    ("Identification", "Relever le modèle et le numéro de série sur la plaque signalétique."),
    ("Inventaire", "Consulter le registre des équipements affectés à l’atelier."),
    ("Ronde", "Noter l'état du panneau et l'heure des observations dans le journal de ronde."),
    ("Historique", "Consigner le motif, la date et le résultat de chaque intervention."),
    ("Photographie", "Photographier le panneau et la plaque signalétique séparément si nécessaire."),
    ("Escalade", "Transmettre le code et la photo lisible au responsable de maintenance."),
    ("Vérification documentaire", "Vérifier la version de la procédure avant de l’utiliser."),
    ("Pièces", "Vérifier la référence de la pièce dans le registre avant toute demande."),
    ("Inspection", "Signaler les traces inhabituelles visibles sur l'extérieur du matériel."),
    ("Journal des alarmes", "Noter le code affiché et l'heure de son apparition."),
    ("Communication", "Renseigner l’équipement concerné dans le compte rendu."),
    ("Maintenance préventive", "Consulter le calendrier de contrôles de l'atelier."),
    ("Réception", "Comparer la plaque signalétique à la fiche de réception."),
    ("Archivage", "Associer le compte rendu au numéro de série et à la version du manuel."),
)


def equipment_index(family: str) -> CorpusIndex:
    return CorpusIndex(DEMO / family / "elements.jsonl", clip_labels=CLIP_LABELS)


def panel(model: str, target: Path):
    image = Image.new("RGB", (650, 260), "#19323a")
    draw = ImageDraw.Draw(image)
    draw.text((40, 30), model, font=ImageFont.load_default(size=42), fill="white")
    draw.text((40, 103), "E17", font=ImageFont.load_default(size=100), fill="#ffe492")
    image.save(target)


def write_pdf(path: Path, model: str, kind: str, heading: str, content: str, capture=None):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((55, 60), f"{kind} {model} | Document fictif | Version 1.0", fontsize=16)
        page.insert_text((55, 100), heading, fontsize=14)
        remaining = page.insert_textbox(pymupdf.Rect(55, 130, 545, 225), content, fontsize=12)
        if remaining < 0:
            raise ValueError(f"Le contenu dépasse la zone du PDF {path.name}")
        if capture:
            page.insert_image(pymupdf.Rect(55, 245, 540, 450), filename=capture)
            page.insert_text((55, 468), f"Figure 1: écran {model}, code E17.", fontsize=12)
        doc.save(path, no_new_id=True)


def prepare_corpus():
    DEMO.mkdir(parents=True, exist_ok=True)
    try:
        with ACCOUNTS.open("x", encoding="utf-8") as stream:
            json.dump({name: secrets.token_urlsafe(32) for name in (*EQUIPMENT, "supervision")}, stream, indent=2)
    except FileExistsError:
        pass
    for family, (model, kind, cause, instruction) in EQUIPMENT.items():
        directory = DEMO / family
        directory.mkdir(exist_ok=True)
        capture = directory / f"capture-{model}.png"
        panel(model, capture)
        topics = [(f"Code E17 · {cause}", instruction), *TOPICS]
        with NamedTemporaryFile(mode="w", dir=directory, encoding="utf-8", delete=False) as manifest:
            try:
                for i, (title, body) in enumerate(topics, 1):
                    document_id = f"{model}-{i:02}"
                    pdf = directory / f"{document_id}.pdf"
                    write_pdf(pdf, model, kind, title, body, capture if i == 1 else None)
                    partial = directory / "document-temp.jsonl"
                    ingest(pdf, partial)
                    for row in partial.read_text(encoding="utf-8").splitlines():
                        record = json.loads(row)
                        record.update(document_id=document_id, version="1.0", family=family,
                                      equipment=model, groups=[family, "supervision"])
                        manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
                    partial.unlink()
            except Exception:
                manifest.close()
                Path(manifest.name).unlink(missing_ok=True)
                raise
        Path(manifest.name).replace(directory / "elements.jsonl")
        result = equipment_index(family).build()
        print(f"{family} : {len(topics)} PDF, {result['text_vectors']} vecteurs textuels, "
              f"{result['image_vectors']} figure.", flush=True)
    panel("MODELE MASQUE", DEMO / "capture-ambigue.png")


if __name__ == "__main__":
    prepare_corpus()
