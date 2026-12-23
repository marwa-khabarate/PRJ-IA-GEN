"""Prépare les index locaux de la démonstration sans remettre les tickets à zéro."""

import argparse
from hashlib import sha256
from pathlib import Path

from ingest import enrich_pdf_metadata, ingest
from maintenance_demo import ACCOUNTS, DEMO, EQUIPMENT, equipment_index, prepare_corpus
from retrieval import CorpusIndex, MANIFEST
from sav_demo import MANUAL, SAV_MANIFEST, prepare_demo, sav_index


def ready(index_factory):
    try:
        return index_factory().manifest_path.is_file()
    except FileNotFoundError:
        return False


def prepare(pdf):
    if not ACCOUNTS.is_file() or not all((DEMO / family / "elements.jsonl").is_file() for family in EQUIPMENT):
        prepare_corpus()
    else:
        for family in EQUIPMENT:
            directory = DEMO / family
            enrich_pdf_metadata(directory / "elements.jsonl", directory.glob("*.pdf"))
            index = equipment_index(family)
            if not index.manifest_path.is_file():
                index.build()
    if not SAV_MANIFEST.is_file():
        prepare_demo()
    else:
        enrich_pdf_metadata(SAV_MANIFEST, [MANUAL])
        if not ready(sav_index):
            sav_index().build()
    if pdf and pdf.is_file():
        fingerprint = sha256(pdf.read_bytes()).hexdigest()[:16]
        current = CorpusIndex() if MANIFEST.is_file() else None
        if not current or any(row["document_id"] != fingerprint for row in current.records.values()):
            ingest(pdf, MANIFEST)
        else:
            enrich_pdf_metadata(MANIFEST, [pdf])
    if MANIFEST.is_file() and not ready(CorpusIndex):
        CorpusIndex().build()
    print("Index de démonstration disponibles." if MANIFEST.is_file()
          else "Index SAV et Maintenance disponibles. Ajouter le PDF source pour activer la Partie I.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path)
    prepare(parser.parse_args().pdf)
