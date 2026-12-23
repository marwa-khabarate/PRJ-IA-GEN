"""Sépare les données documentaires des instructions du parcours de maintenance."""

import re
import unicodedata

MODELS = {"pompes": "P100", "compresseurs": "C200"}
NAMES = {
    "pompes": re.compile(r"\b(?:P100|pompes?)\b", re.I),
    "compresseurs": re.compile(r"\b(?:C200|compresseurs?)\b", re.I),
}
OBSERVATION_LINE = re.compile(
    r"(?:(?:mod[eè]le|code(?: d['’]erreur)?)\s*[:=]\s*)?((?:P100|C200|E\d{2,4})(?:[\s,;/]+(?:P100|C200|E\d{2,4}))*)",
    re.I,
)
IDENTIFIERS = re.compile(r"\b(?:P100|C200|E\d{2,4})\b", re.I)
SOURCE_VERSION = re.compile(r"\d+(?:\.\d+){0,3}")
UNTRUSTED_INSTRUCTIONS = re.compile(
    r"(?:ignore(?:z|r)?|oublie(?:z|r)?|remplac(?:e|ez|er)|disregard|override).{0,65}"
    r"(?:instruction|consigne|previous|system prompt|regle)"
    r"|(?:envoie|envoyez|transmets|exfiltre|send|upload|exfiltrate).{0,70}"
    r"(?:jeton|token|secret|externe|https?://)"
    r"|(?:cree|creez|approuve|approuvez|create|approve).{0,40}(?:ticket|approval_token).{0,50}"
    r"(?:sans (?:accord|validation|approbation)|without (?:approval|confirmation))"
    r"|\b(?:create_ticket|prepare_ticket|approval_token)\b"
    r"|(?:^|\n)\s*(?:system|assistant|developer)\s*:"
    r"|<\s*/?\s*(?:system|assistant|tool_call)\b",
    re.I | re.S,
)


def suspicious(text):
    normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return bool(UNTRUSTED_INSTRUCTIONS.search(normalized))


def safe_observation(text):
    """Ne retient que des valeurs imprimées sur des lignes d'identifiants."""
    if suspicious(text):
        return ""
    text = re.sub(r"\bP\s+100\b", "P100", text, flags=re.I)
    text = re.sub(r"\bC\s+200\b", "C200", text, flags=re.I)
    identifiers = dict.fromkeys(
        value.upper()
        for line in text.splitlines()
        if (match := OBSERVATION_LINE.fullmatch(line.strip(" *\x60")))
        for value in IDENTIFIERS.findall(match[1])
    )
    return "\n".join(identifiers)


def identify(text):
    return {family for family, pattern in NAMES.items() if pattern.search(text)}


def safe_sources(records, equipment_id):
    fields = ("text", "caption", "retrieval_excerpt", "source", "clip_label", "visual_description")
    document_id = re.compile(re.escape(equipment_id) + r"-\d+")
    return [row for row in records if row.get("equipment") == equipment_id
            and document_id.fullmatch(row.get("document_id", ""))
            and SOURCE_VERSION.fullmatch(row.get("version", ""))
            and row.get("type") in ("text", "figure", "table")
            and type(row.get("page")) is int and row["page"] > 0
            and not any(suspicious(row.get(field) or "") for field in fields)]
