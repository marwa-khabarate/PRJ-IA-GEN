"""Sélection des candidats à l’intérieur d’un index déjà autorisé."""

import re

ERROR = re.compile(r"\bE\d{2,4}\b", re.I)


def candidates_for(index, query, limit=12):
    codes = {code.upper() for code in ERROR.findall(query)}
    candidates = index.search(query, limit=limit)
    if not codes:
        return candidates
    # Préserver la correspondance exacte des codes et la page de procédure.
    candidates.extend(index.records.values())
    matches = {}
    for record in candidates:
        if codes & {code.upper() for code in ERROR.findall(record["text"])}:
            matches.setdefault(record["element_id"], record)
    return sorted(matches.values(), key=lambda record: record["type"] != "text")[:min(limit, 4)]
