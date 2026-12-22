"""Prépare les index locaux de la démonstration sans remettre les tickets à zéro."""

import argparse
from hashlib import sha256
from pathlib import Path

from ingest import ingest
from maintenance_demo import ACCOUNTS, EQUIPMENT, equipment_index, prepare_corpus
from retrieval import CorpusIndex, MANIFEST
from sav_demo import prepare_demo, sav_index


def ready(index_factory):
    try:
        return index_factory().manifest_path.is_file()
    except FileNotFoundError:
        return False


def prepare(pdf):
    if not ACCOUNTS.is_file() or not all(ready(lambda: equipment_index(family)) for family in EQUIPMENT):
        prepare_corpus()
    if not ready(sav_index):
        prepare_demo()
    if pdf and pdf.is_file():
        fingerprint = sha256(pdf.read_bytes()).hexdigest()[:16]
        current = CorpusIndex() if MANIFEST.is_file() else None
        if not current or any(row["document_id"] != fingerprint for row in current.records.values()):
            ingest(pdf, MANIFEST)
    if MANIFEST.is_file() and not ready(CorpusIndex):
        CorpusIndex().build()
    print("Index de démonstration disponibles." if MANIFEST.is_file()
          else "Index SAV et Maintenance disponibles. Ajouter le PDF source pour activer la Partie I.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path)
    prepare(parser.parse_args().pdf)
