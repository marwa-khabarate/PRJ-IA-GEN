"""Charge les instructions versionnées avec le code source."""

from hashlib import sha256
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent / "prompts"


def load_prompt(filename):
    return (PROMPTS / filename).read_text(encoding="utf-8").strip()


def prompt_revisions():
    return {path.name: sha256(path.read_bytes()).hexdigest()[:16] for path in sorted(PROMPTS.glob("*.txt"))}
