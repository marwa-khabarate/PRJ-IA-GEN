"""Validation des comptes locaux de démonstration."""

from hmac import compare_digest
import json

from maintenance_demo import ACCOUNTS


def authenticated_account(authorization):
    if not authorization or not authorization.startswith("Bearer "):
        raise ValueError("Accès refusé.")
    token = authorization[7:]
    if len(token) != 43 or not token.isascii():
        raise ValueError("Accès refusé.")
    for identity, expected in json.loads(ACCOUNTS.read_text(encoding="utf-8")).items():
        if compare_digest(token, expected):
            return identity
    raise ValueError("Accès refusé.")
