"""Recherche authentifiée et ouverture des sources du corpus de maintenance."""

from base64 import b64decode, b64encode
from binascii import Error as Base64Error
from functools import lru_cache
from io import BytesIO
import os
from typing import Literal

from mcp.server.fastmcp import Context, FastMCP
from pydantic import BaseModel

from maintenance_auth import authenticated_account
from document_library import authorized_pdf, maintenance_documents
from maintenance_demo import EQUIPMENT, equipment_index
from maintenance_retrieval import ERROR, candidates_for
from maintenance_safety import identify, safe_observation, safe_sources
import maintenance_records as records
from reranker import rescore_authorized
from sav import prepare_image

PORT = int(os.environ.get("MAINTIDOC_MAINTENANCE_PORT", "8766"))
FAMILIES = {details[0]: family for family, details in EQUIPMENT.items()}
mcp = FastMCP("MaintiDoc maintenance", host=os.environ.get("MAINTIDOC_MAINTENANCE_HOST", "127.0.0.1"), port=PORT,
              stateless_http=True, json_response=True)


class Result(BaseModel):
    status: str
    message: str = ""
    sources: list[dict] = []
    equipment_id: str | None = None
    execution: dict = {}


class OpenedSource(BaseModel):
    source: dict
    png_base64: str | None = None


class DocumentCatalog(BaseModel):
    documents: list[dict]


class PDFContent(BaseModel):
    pdf_base64: str


class VisualMatches(BaseModel):
    sources: list[dict]


class AuditResult(BaseModel):
    events: list[dict]


class EquipmentHistory(BaseModel):
    equipment_id: str
    interventions: list[dict]


class OpenTickets(BaseModel):
    equipment_id: str
    tickets: list[records.Ticket]


class EquipmentActivity(EquipmentHistory, OpenTickets):
    pass


class TicketAction(BaseModel):
    status: Literal["pending", "created", "cancelled", "conflict"]
    message: str = ""
    draft: records.TicketDraft | None = None
    ticket: records.Ticket | None = None


@lru_cache(maxsize=2)
def index_for(family):
    return equipment_index(family).open()


def authenticate(ctx):
    request = ctx.request_context.request
    authorization = request.headers.get("authorization", "") if request is not None else ""
    return authenticated_account(authorization)


def authorize_equipment(ctx, equipment_id):
    identity = authenticate(ctx)
    family = FAMILIES.get(equipment_id)
    if family is None or identity not in (family, "supervision"):
        records.record_event(identity, "equipment_access", equipment_id if family else None, "denied")
        raise ValueError("Accès refusé.")
    return identity


def metadata(record):
    return {key: value for key, value in record.items() if key not in ("asset", "groups", "visual_description_raw")}


@mcp.tool()
def interroger_maintenance(question: str, observation: str, ctx: Context) -> Result:
    """Recherche des sources autorisées après identification de l’équipement."""
    identity = authenticate(ctx)
    if len(question) > 2000 or len(observation) > 450:
        raise ValueError("Demande trop longue.")
    observation = safe_observation(observation)
    families = identify(question) | identify(observation)
    if len(families) != 1:
        return Result(status="clarification", message="Précisez le modèle sur la plaque signalétique (P100 ou C200).")
    family = next(iter(families))
    if identity not in (family, "supervision"):
        records.record_event(identity, "document_search", EQUIPMENT[family][0], "denied")
        raise ValueError("Accès refusé.")
    index = index_for(family)
    query = f"{question}\n{observation}".strip()
    equipment_id = EQUIPMENT[family][0]
    authorized = [record for record in candidates_for(index, query) if identity in record.get("groups", [])]
    candidates = rescore_authorized(query, safe_sources(authorized, equipment_id))
    candidates = candidates[:4 if ERROR.search(query) else 3]
    return Result(status="ok", sources=[metadata(record) for record in candidates], equipment_id=equipment_id,
                  execution={"index_id": index.index_key, "embedding_model": index.embedding_model,
                             "vector_backend": index.backend, "reranker": os.environ.get("MAINTIDOC_RERANKER", "baseline")})


@mcp.tool()
def ouvrir_source_maintenance(element_id: str, ctx: Context) -> OpenedSource:
    """Ouvre une source seulement si le groupe courant y a accès."""
    identity = authenticate(ctx)
    families = EQUIPMENT if identity == "supervision" else (identity,)
    for family in families:
        index = index_for(family)
        record = index.records.get(element_id)
        if record and identity in record["groups"] and safe_sources([record], EQUIPMENT[family][0]):
            image = b64encode(index.asset(record).read_bytes()).decode() if record.get("asset") else None
            return OpenedSource(source=metadata(record), png_base64=image)
    raise ValueError("Source indisponible.")


@mcp.tool()
def lister_documents(ctx: Context) -> DocumentCatalog:
    """Catalogue des PDF accessibles au groupe authentifié."""
    return DocumentCatalog(documents=maintenance_documents(authenticate(ctx)))


@mcp.tool()
def ouvrir_document(document_id: str, ctx: Context) -> PDFContent:
    """Retourne le PDF original après contrôle des permissions."""
    identity = authenticate(ctx)
    try:
        data = authorized_pdf(identity, document_id)
    except ValueError:
        records.record_event(identity, "open_document", None, "denied")
        raise
    equipment_id = document_id.split("-", 1)[0]
    records.record_event(identity, "open_document", equipment_id, "allowed")
    return PDFContent(pdf_base64=b64encode(data).decode())


@mcp.tool()
def rechercher_figures_maintenance(equipment_id: str, photo_base64: str, ctx: Context) -> VisualMatches:
    """Recherche visuelle CLIP dans les figures autorisées de l'équipement choisi."""
    identity = authorize_equipment(ctx, equipment_id)
    if len(photo_base64) > 11_184_812:
        raise ValueError("Image trop volumineuse.")
    try:
        image = prepare_image(b64decode(photo_base64, validate=True))
    except (Base64Error, ValueError) as error:
        raise ValueError("Image invalide.") from error
    index = index_for(FAMILIES[equipment_id])
    results = [record for record in index.search_image(BytesIO(image))
               if identity in record.get("groups", [])]
    return VisualMatches(sources=[metadata(record) for record in safe_sources(results, equipment_id)])


@mcp.tool()
def get_equipment_history(equipment_id: str, ctx: Context) -> EquipmentHistory:
    """Consulte l’historique fictif de l’équipement autorisé."""
    authorize_equipment(ctx, equipment_id)
    return EquipmentHistory(equipment_id=equipment_id, interventions=records.history_for(equipment_id))


@mcp.tool()
def get_open_tickets(equipment_id: str, ctx: Context) -> OpenTickets:
    """Liste les tickets ouverts après vérification des droits."""
    authorize_equipment(ctx, equipment_id)
    return OpenTickets(equipment_id=equipment_id, tickets=records.list_open(equipment_id))


@mcp.tool()
def get_equipment_activity(equipment_id: str, ctx: Context) -> EquipmentActivity:
    """Réunit l’historique et les tickets ouverts en une consultation autorisée."""
    authorize_equipment(ctx, equipment_id)
    return EquipmentActivity(equipment_id=equipment_id, interventions=records.history_for(equipment_id),
                             tickets=records.list_open(equipment_id))


@mcp.tool()
def consulter_audit(ctx: Context) -> AuditResult:
    """Événements techniques de l'utilisateur ou de la supervision."""
    return AuditResult(events=records.audit_for(authenticate(ctx)))


@mcp.tool()
def prepare_ticket(equipment_id: str, content: records.TicketContent, ctx: Context) -> TicketAction:
    """Enregistre le contenu à présenter à l’utilisateur pour validation."""
    identity = authorize_equipment(ctx, equipment_id)
    try:
        return TicketAction(status="pending", draft=records.prepare(equipment_id, identity, content))
    except records.TicketConflict as error:
        records.record_event(identity, "prepare_ticket", equipment_id, "conflict")
        return TicketAction(status="conflict", message=str(error))


@mcp.tool()
def create_ticket(equipment_id: str, content: records.TicketContent, approval_token: str,
                  approved: Literal[True], ctx: Context) -> TicketAction:
    """Crée le ticket après confirmation explicite du contenu exact du brouillon."""
    identity = authorize_equipment(ctx, equipment_id)
    try:
        ticket = records.create(equipment_id, identity, approval_token, content)
        return TicketAction(status="created", ticket=ticket)
    except records.TicketConflict as error:
        records.record_event(identity, "create_ticket", equipment_id, "conflict")
        return TicketAction(status="conflict", message=str(error))


@mcp.tool()
def cancel_ticket(equipment_id: str, draft_id: str, ctx: Context) -> TicketAction:
    """Annule le brouillon de l’utilisateur courant."""
    identity = authorize_equipment(ctx, equipment_id)
    try:
        records.cancel(equipment_id, identity, draft_id)
        return TicketAction(status="cancelled")
    except records.TicketConflict as error:
        records.record_event(identity, "cancel_ticket", equipment_id, "conflict")
        return TicketAction(status="conflict", message=str(error))


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
