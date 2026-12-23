"""Sélection des candidats à l’intérieur d’un index déjà autorisé."""

import re

ERROR = re.compile(r"\bE\d{2,4}\b", re.I)
ACTION = re.compile(r"^\s*(?:que|quoi|comment|où)\s+([a-zéèêàîôûç]+(?:er|ir|re))\b", re.I)


def action_passage(query, record):
    """Repère une consigne qui commence par l'infinitif de la question."""
    match = ACTION.match(query)
    if not match or ERROR.search(query) or record.get("type") != "text":
        return None
    verb = match[1].casefold()
    terms = set(re.findall(r"\b[^\W\d_]{5,}\b", query.casefold())) - {
        verb, "comment", "quand", "quelle", "après", "chaque", "faire"
    }
    for line in record["text"].splitlines():
        sentence = line.strip().casefold()
        if sentence.startswith(verb + " ") and terms.intersection(re.findall(r"\w+", sentence)):
            return line.strip()
    return None


def candidates_for(index, query, limit=12):
    codes = {code.upper() for code in ERROR.findall(query)}
    candidates = index.search(query, limit=limit)
    if not codes:
        if ACTION.match(query):
            exact = [row for row in index.records.values() if action_passage(query, row)]
            ids = {row["element_id"] for row in exact}
            return (exact + [row for row in candidates if row["element_id"] not in ids])[:limit]
        return candidates
    # Préserver la correspondance exacte des codes et la page de procédure.
    candidates.extend(index.records.values())
    matches = {}
    for record in candidates:
        if codes & {code.upper() for code in ERROR.findall(record["text"])}:
            matches.setdefault(record["element_id"], record)
    return sorted(matches.values(), key=lambda record: record["type"] != "text")[:min(limit, 4)]
