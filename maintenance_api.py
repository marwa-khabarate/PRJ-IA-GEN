"""API du parcours Maintenance pour les clients de démonstration."""

from base64 import b64decode
from binascii import Error as Base64Error
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from maintenance import (MaintenanceResponse, MaintenanceTimeout, PhotoUnavailable, approve_ticket, ask_maintenance,
                         cancel_ticket, maintenance_records, request)
from maintenance_auth import authenticated_account
from maintenance_records import TicketDraft

app = FastAPI(title="MaintiDoc Maintenance", version="1.0")
Authorization = Annotated[str | None, Header()]


class Question(BaseModel):
    question: str = Field(default="", max_length=2000)
    photo_base64: str | None = Field(default=None, max_length=11_184_812)


def credential(header):
    if not header or not header.startswith("Bearer "):
        raise HTTPException(401, "Jeton requis.")
    authenticated_account(header)
    return header[7:]


@app.exception_handler(ValueError)
async def value_error(_request: Request, error: ValueError):
    return JSONResponse({"detail": str(error)}, status_code=403 if str(error) == "Accès refusé." else 400)


@app.get("/healthz")
def health():
    return {"status": "ok"}


@app.post("/maintenance/ask", response_model=MaintenanceResponse, response_model_exclude_unset=True)
def ask(payload: Question, authorization: Authorization = None):
    token = credential(authorization)
    photo = None
    if payload.photo_base64:
        try:
            photo = b64decode(payload.photo_base64, validate=True)
        except (Base64Error, ValueError) as error:
            raise HTTPException(400, "Image encodée invalide.") from error
    try:
        return ask_maintenance(payload.question, token, photo)
    except PhotoUnavailable as error:
        raise HTTPException(503, str(error)) from error
    except MaintenanceTimeout as error:
        raise HTTPException(504, str(error)) from error


@app.get("/maintenance/equipment/{equipment_id}/activity")
def activity(equipment_id: str, authorization: Authorization = None):
    return maintenance_records(equipment_id.upper(), credential(authorization))


@app.get("/maintenance/documents")
def documents(authorization: Authorization = None):
    return request("lister_documents", {}, credential(authorization))


@app.get("/maintenance/documents/{document_id}")
def original_document(document_id: str, authorization: Authorization = None):
    try:
        result = request("ouvrir_document", {"document_id": document_id}, credential(authorization))
    except ValueError as error:
        if str(error) == "Document indisponible.":
            raise HTTPException(404, str(error)) from error
        raise
    return Response(content=b64decode(result["pdf_base64"]), media_type="application/pdf")


@app.get("/maintenance/audit")
def audit(authorization: Authorization = None):
    return request("consulter_audit", {}, credential(authorization))


@app.post("/maintenance/tickets/approve")
def approve(draft: TicketDraft, authorization: Authorization = None):
    return approve_ticket(draft.model_dump(), credential(authorization))


@app.post("/maintenance/tickets/cancel")
def cancel(draft: TicketDraft, authorization: Authorization = None):
    return cancel_ticket(draft.model_dump(), credential(authorization))
