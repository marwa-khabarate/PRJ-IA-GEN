"""Enrichit les figures du manifeste avec des descriptions du modèle vision-langage."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from maintenance_safety import identify, safe_observation, suspicious
from ocr import local_ocr
from prompt_config import load_prompt, prompt_revisions
from retrieval import CorpusIndex, MANIFEST
from sav import observe_image, prepare_image


def indexed_description(image, description):
    """Privilégie les identifiants confirmés par OCR sur les écrans de maintenance."""
    observation = safe_observation(local_ocr(image))
    if identify(observation):
        return "Texte lisible sur la figure : " + ", ".join(observation.splitlines()) + ".", "ocr"
    return description, "vlm_unverified"


def describe(manifest, limit):
    corpus = CorpusIndex(manifest)
    records = list(corpus.records.values())
    done = 0
    for record in records:
        if record["type"] != "figure" or record.get("visual_description"):
            continue
        image = prepare_image(corpus.asset(record).read_bytes())
        description = observe_image(image, load_prompt("figure_description_v1.txt")).strip()
        if description and not suspicious(description):
            record["visual_description_raw"] = description
            record["visual_description"], record["description_basis"] = indexed_description(image, description)
            record["description_prompt"] = prompt_revisions()["figure_description_v1.txt"]
            done += 1
        if limit and done >= limit:
            break
    if done:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=manifest.parent, delete=False) as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        Path(stream.name).replace(manifest)
        CorpusIndex(manifest).build()
    return done


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("La limite doit être positive.")
    print(f"{describe(args.manifest.resolve(), args.limit)} figures enrichies.")
