"""Registre de démonstration et cycle de vie des tickets, stockés dans SQLite."""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
from secrets import token_urlsafe
import sqlite3

from pydantic import BaseModel, Field

from maintenance_demo import DEMO

HISTORY = {
    "P100": [
        {"date": "2026-11-12", "intervention": "Relevé du code E17 et contrôle visuel du niveau."},
        {"date": "2026-11-19", "intervention": "Contrôle de l’indicateur de niveau par l’équipe pompes."},
    ],
    "C200": [
        {"date": "2026-11-18", "intervention": "Contrôle du registre du filtre après le signal E17."},
    ],
}


class TicketContent(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=2000)


class TicketDraft(TicketContent):
    draft_id: str
    equipment_id: str


class Ticket(TicketContent):
    ticket_id: str
    equipment_id: str
    created_at: str


class TicketConflict(ValueError):
    """Le brouillon ne peut pas suivre la transition demandée."""


@contextmanager
def database():
    path = Path(os.environ.get("MAINTIDOC_TICKETS_DB", DEMO / "tickets.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("""
            CREATE TABLE IF NOT EXISTS drafts (
                draft_id TEXT PRIMARY KEY, equipment_id TEXT NOT NULL, owner TEXT NOT NULL,
                title TEXT NOT NULL, description TEXT NOT NULL,
                state TEXT NOT NULL CHECK (state IN ('pending', 'cancelled', 'created')),
                ticket_id TEXT UNIQUE, created_at TEXT
            )
        """)
        with connection:
            yield connection


def list_open(equipment_id):
    with database() as connection:
        rows = connection.execute(
            """SELECT ticket_id, equipment_id, title, description, created_at FROM drafts
               WHERE equipment_id = ? AND state = 'created' ORDER BY created_at DESC, ticket_id""",
            (equipment_id,),
        ).fetchall()
    return [Ticket.model_validate(dict(row)) for row in rows]


def prepare(equipment_id, owner, content):
    if not content.title.strip() or not content.description.strip():
        raise TicketConflict("Le titre et la description sont obligatoires.")
    draft = TicketDraft(draft_id=token_urlsafe(24), equipment_id=equipment_id, **content.model_dump())
    with database() as connection:
        connection.execute(
            "INSERT INTO drafts (draft_id, equipment_id, owner, title, description, state) VALUES (?, ?, ?, ?, ?, 'pending')",
            (draft.draft_id, equipment_id, owner, content.title, content.description),
        )
    return draft


def own_draft(connection, draft_id, equipment_id, owner):
    row = connection.execute(
        "SELECT * FROM drafts WHERE draft_id = ? AND equipment_id = ? AND owner = ?",
        (draft_id, equipment_id, owner),
    ).fetchone()
    if row is None:
        raise TicketConflict("Brouillon indisponible.")
    return row


def create(equipment_id, owner, draft_id, content):
    with database() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = own_draft(connection, draft_id, equipment_id, owner)
        if (row["title"], row["description"]) != (content.title, content.description):
            raise TicketConflict("Contenu modifié. Préparez un nouveau brouillon.")
        if row["state"] == "cancelled":
            raise TicketConflict("Le brouillon a été annulé.")
        if row["state"] == "created":
            ticket_id, created_at = row["ticket_id"], row["created_at"]
        else:
            ticket_id = f"MT-{draft_id[:10]}"
            created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            connection.execute("UPDATE drafts SET state = 'created', ticket_id = ?, created_at = ? WHERE draft_id = ?",
                               (ticket_id, created_at, draft_id))
    return Ticket(ticket_id=ticket_id, equipment_id=equipment_id, created_at=created_at, **content.model_dump())


def cancel(equipment_id, owner, draft_id):
    with database() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = own_draft(connection, draft_id, equipment_id, owner)
        if row["state"] == "created":
            raise TicketConflict("Le ticket a déjà été créé.")
        connection.execute("UPDATE drafts SET state = 'cancelled' WHERE draft_id = ?", (draft_id,))
