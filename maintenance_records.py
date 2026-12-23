"""Registre de démonstration et cycle de vie des tickets, stockés dans SQLite."""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
from secrets import token_urlsafe
import sqlite3

from pydantic import BaseModel, Field

from maintenance_demo import DEMO, EQUIPMENT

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


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
            connection.execute("""CREATE TABLE IF NOT EXISTS equipment (
                equipment_id TEXT PRIMARY KEY, family TEXT NOT NULL, label TEXT NOT NULL
            )""")
            connection.execute("""CREATE TABLE IF NOT EXISTS technicians (
                technician_id TEXT PRIMARY KEY, family TEXT NOT NULL, label TEXT NOT NULL
            )""")
            connection.execute("""CREATE TABLE IF NOT EXISTS interventions (
                equipment_id TEXT NOT NULL, date TEXT NOT NULL, intervention TEXT NOT NULL,
                technician_id TEXT NOT NULL, PRIMARY KEY (equipment_id, date, intervention)
            )""")
            connection.execute("""CREATE TABLE IF NOT EXISTS audit_events (
                id INTEGER PRIMARY KEY, occurred_at TEXT NOT NULL, actor TEXT NOT NULL,
                action TEXT NOT NULL, equipment_id TEXT, outcome TEXT NOT NULL, ticket_id TEXT
            )""")
            for family, (model, label, *_rest) in EQUIPMENT.items():
                technician = f"demo-{family}"
                connection.execute("INSERT OR IGNORE INTO equipment VALUES (?, ?, ?)", (model, family, label))
                connection.execute("INSERT OR IGNORE INTO technicians VALUES (?, ?, ?)",
                                   (technician, family, f"Équipe fictive {family}"))
                connection.executemany("INSERT OR IGNORE INTO interventions VALUES (?, ?, ?, ?)",
                                       [(model, item["date"], item["intervention"], technician)
                                        for item in HISTORY[model]])
        with connection:
            yield connection


def write_audit(connection, actor, action, equipment_id, outcome, ticket_id=None):
    connection.execute("""INSERT INTO audit_events (occurred_at, actor, action, equipment_id, outcome, ticket_id)
                          VALUES (?, ?, ?, ?, ?, ?)""",
                       (timestamp(), actor, action, equipment_id, outcome, ticket_id))


def record_event(actor, action, equipment_id, outcome):
    with database() as connection:
        write_audit(connection, actor, action, equipment_id, outcome)


def history_for(equipment_id):
    with database() as connection:
        rows = connection.execute("""SELECT i.date, i.intervention, i.technician_id, t.label AS technician
                                     FROM interventions i JOIN technicians t ON t.technician_id = i.technician_id
                                     WHERE i.equipment_id = ? ORDER BY i.date""", (equipment_id,)).fetchall()
    return [dict(row) for row in rows]


def audit_for(identity):
    with database() as connection:
        if identity == "supervision":
            rows = connection.execute("SELECT * FROM audit_events ORDER BY id DESC LIMIT 100").fetchall()
        else:
            rows = connection.execute("""SELECT * FROM audit_events WHERE actor = ?
                                         ORDER BY id DESC LIMIT 100""", (identity,)).fetchall()
    return [dict(row) for row in rows]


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
        write_audit(connection, owner, "prepare_ticket", equipment_id, "pending")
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
            write_audit(connection, owner, "create_ticket", equipment_id, "replayed", ticket_id)
        else:
            ticket_id = f"MT-{draft_id[:10]}"
            created_at = timestamp()
            connection.execute("UPDATE drafts SET state = 'created', ticket_id = ?, created_at = ? WHERE draft_id = ?",
                               (ticket_id, created_at, draft_id))
            write_audit(connection, owner, "create_ticket", equipment_id, "created", ticket_id)
    return Ticket(ticket_id=ticket_id, equipment_id=equipment_id, created_at=created_at, **content.model_dump())


def cancel(equipment_id, owner, draft_id):
    with database() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = own_draft(connection, draft_id, equipment_id, owner)
        if row["state"] == "created":
            raise TicketConflict("Le ticket a déjà été créé.")
        connection.execute("UPDATE drafts SET state = 'cancelled' WHERE draft_id = ?", (draft_id,))
        write_audit(connection, owner, "cancel_ticket", equipment_id, "cancelled")
