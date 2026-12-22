"""Prépare le manuel fictif et son index pour la démonstration SAV."""

from io import BytesIO
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont
import pymupdf

from ingest import ingest
from retrieval import ROOT, CorpusIndex

DEMO = ROOT / "artifacts" / "sav"
SAV_MANIFEST = DEMO / "elements.jsonl"
MANUAL = DEMO / "Manuel SAV Alpha (fictif).pdf"
DISPLAY_LABELS = {
    "a digital machine control panel displaying an error code": "écran de commande avec code d’erreur",
    "a schematic with symbols and connections": "schéma technique",
    "a table with rows and columns": "tableau de valeurs",
}

CASES = (
    ("E17", "Capot mal fermé",
     "Arrêter le cycle. Fermer complètement le capot, puis relancer une fois. "
     "Si E17 revient, contacter le service après-vente."),
    ("E42", "Bac plein",
     "Arrêter le cycle. Vider le bac amovible, le remettre en place, puis relancer une fois. "
     "Si E42 revient, contacter le service après-vente."),
)


def sav_index():
    return CorpusIndex(SAV_MANIFEST, clip_labels=DISPLAY_LABELS)


def prepare_demo():
    DEMO.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as pdf:
        for number, (code, fault, procedure) in enumerate(CASES, 1):
            image = Image.new("RGB", (740, 320), "#162c34")
            draw = ImageDraw.Draw(image)
            draw.text((35, 28), "ALPHA  |  PANNEAU DE DEMO", font=ImageFont.load_default(size=35), fill="white")
            draw.rounded_rectangle((35, 100, 705, 285), 18, fill="#294551")
            draw.text((65, 112), code, font=ImageFont.load_default(size=93), fill="#ffde82")
            draw.text((65, 224), fault, font=ImageFont.load_default(size=32), fill="white")
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            (DEMO / f"capture-{code}.png").write_bytes(buffer.getvalue())

            page = pdf.new_page()
            page.insert_text((60, 70), "Alpha · Manuel SAV de démonstration", fontsize=19)
            page.insert_text((60, 106), f"Code {code} · {fault}", fontsize=14)
            for line_number, line in enumerate(wrap(procedure, width=72)):
                page.insert_text((60, 134 + 17 * line_number), line, fontsize=12)
            page.insert_text((60, 210), "Appareil et procédure fictifs.", fontsize=11)
            page.insert_image(pymupdf.Rect(60, 235, 525, 436), stream=buffer.getvalue())
            page.insert_text((60, 456), f"Figure {number}: écran Alpha, code {code} ({fault}).", fontsize=12)
        pdf.save(MANUAL)
    ingest(MANUAL, SAV_MANIFEST)
    return sav_index().build()


if __name__ == "__main__":
    print(prepare_demo())
