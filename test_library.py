"""Vérifie les imports, les empreintes et la relecture des paires d'entraînement."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pymupdf

from annotation_review import export_pairs, save_review
from document_library import import_pdf
from ingest import ingest
from maintenance_demo import DEMO


class LibraryTests(unittest.TestCase):
    def test_import_pdf_and_provenance(self):
        with TemporaryDirectory() as directory, pymupdf.open() as pdf:
            pdf.new_page().insert_text((40, 60), "Maintenance test : controle du filtre.")
            data = pdf.tobytes()
            source = Path(directory) / "test.pdf"
            source.write_bytes(data)
            subprocess.run([sys.executable, "-c",
                            "from pathlib import Path; import sys, document_library as library; "
                            "from retrieval import CorpusIndex; "
                            "library.UPLOADS = Path(sys.argv[1]); "
                            "data = Path(sys.argv[2]).read_bytes(); "
                            "manifest = library.import_pdf(data); "
                            "assert library.import_pdf(data) == manifest; "
                            "assert CorpusIndex(manifest).open().search('controle du filtre')",
                            directory, str(source)], check=True, timeout=90)
            manifest = Path(directory) / sha256(data).hexdigest() / "elements.jsonl"
            row = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(row["sha256"], sha256(data).hexdigest())

    def test_invalid_pdf(self):
        with self.assertRaises(ValueError):
            import_pdf(b"un fichier texte")

    def test_scanned_page_uses_ocr(self):
        with TemporaryDirectory() as directory, pymupdf.open() as pdf:
            source = Path(directory) / "scan.pdf"
            page = pdf.new_page()
            page.insert_image(pymupdf.Rect(20, 30, 570, 250),
                              filename=DEMO / "pompes" / "capture-P100.png")
            pdf.save(source)
            manifest = source.with_suffix(".jsonl")
            with patch("ingest.local_ocr", return_value="P100 E17") as ocr:
                ingest(source, manifest)
            ocr.assert_called_once()
            rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
            self.assertTrue(any(row.get("ocr") and "P100" in row["text"] for row in rows))

    def test_review_keeps_human_validation_distinct(self):
        row = {"pair_id": "example", "automatic_grade": 0}
        with TemporaryDirectory() as directory, patch("annotation_review.EVALUATION", Path(directory)), patch(
            "annotation_review.pairs", return_value=[row]
        ):
            self.assertFalse(export_pairs()[0]["human_validated"])
            save_review("example", 2)
            self.assertEqual(export_pairs()[0]["grade"], 2)
            self.assertTrue(export_pairs()[0]["human_validated"])


if __name__ == "__main__":
    unittest.main()
