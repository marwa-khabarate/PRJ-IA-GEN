"""Import pédagogique de PDF et catalogue de maintenance basé sur les sources autorisées."""

from hashlib import sha256
import json
from threading import Lock

import pymupdf

from ingest import ingest
from maintenance_demo import DEMO, EQUIPMENT
from retrieval import ROOT, CorpusIndex

MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_PAGES = 100
UPLOADS = ROOT / "artifacts" / "uploads"
IMPORT_LOCK = Lock()


def import_pdf(data: bytes):
    if not data or len(data) > MAX_PDF_BYTES:
        raise ValueError("Le PDF doit faire entre 1 octet et 20 Mo.")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if not pdf.is_pdf or pdf.needs_pass or not 1 <= len(pdf) <= MAX_PAGES:
                raise ValueError("Utilisez un PDF non chiffré de 100 pages maximum.")
    except (pymupdf.FileDataError, RuntimeError) as error:
        raise ValueError("PDF invalide ou illisible.") from error
    digest = sha256(data).hexdigest()
    directory = UPLOADS / digest
    source = directory / "document.pdf"
    manifest = directory / "elements.jsonl"
    with IMPORT_LOCK:
        directory.mkdir(parents=True, exist_ok=True)
        if not source.is_file() or sha256(source.read_bytes()).hexdigest() != digest:
            source.write_bytes(data)
        if not manifest.is_file():
            ingest(source, manifest)
        index = CorpusIndex(manifest)
        if not index.manifest_path.is_file():
            index.build()
    return manifest


def permitted_families(identity):
    return tuple(EQUIPMENT) if identity == "supervision" else (identity,)


def maintenance_documents(identity):
    documents = {}
    for family in permitted_families(identity):
        manifest = DEMO / family / "elements.jsonl"
        for line in manifest.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if identity not in row.get("groups", []):
                continue
            document_id = row["document_id"]
            if document_id in documents:
                continue
            directory = (DEMO / family).resolve()
            path = (directory / f"{document_id}.pdf").resolve()
            if not path.is_relative_to(directory) or not path.is_file():
                continue
            digest = sha256(path.read_bytes()).hexdigest()
            expected = row.get("sha256")
            legacy_fingerprint = row["element_id"].split("-p", 1)[0]
            if (expected and expected != digest) or (not expected and legacy_fingerprint != digest[:16]):
                continue
            documents[document_id] = {
                "document_id": document_id, "equipment": row["equipment"], "family": family,
                "version": row["version"], "source": row["source"], "sha256": digest,
                "provenance": "Corpus fictif MaintiDoc",
            }
    return sorted(documents.values(), key=lambda row: row["document_id"])


def authorized_pdf(identity, document_id):
    row = next((row for row in maintenance_documents(identity) if row["document_id"] == document_id), None)
    if row is None:
        raise ValueError("Document indisponible.")
    directory = (DEMO / row["family"]).resolve()
    path = (directory / f"{document_id}.pdf").resolve()
    if not path.is_relative_to(directory) or path.stat().st_size > MAX_PDF_BYTES:
        raise ValueError("Document indisponible.")
    data = path.read_bytes()
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("Document modifié depuis la consultation du catalogue.")
    return data
