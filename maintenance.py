"""Interface client du corpus de maintenance protégé."""

import asyncio
from contextvars import ContextVar
import os
import re
from functools import lru_cache
from time import monotonic
from typing import Literal, TypedDict

from httpx import RequestError, TimeoutException
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from ollama import ResponseError
from pydantic import BaseModel


from prompt_config import load_prompt, prompt_revisions
from ocr import larger_ocr_image, local_ocr
from maintenance_safety import MODELS, identify, safe_observation, safe_sources, suspicious
from maintenance_retrieval import action_passage
from rag import NO_EVIDENCE, generate
from sav import call_mcp, documented_procedures, observe_image, prepare_image

HISTORY_REQUEST = re.compile(r"\b(?:historique|interventions?|pannes? précédentes?)\b", re.I)
TICKETS_REQUEST = re.compile(r"\btickets?\b", re.I)
DRAFT_REQUEST = re.compile(
    r"(?:^|[.!?]\s+)(?:merci de\s+)?(?:pr[ée]par\w*|propos\w*|cr[ée]\w*|ouvr\w*|ouvrir)(?:-moi)?\s+"
    r"(?:(?:moi|un|le|ce|nouveau|brouillon|de)\s+)*ticket\b", re.I
)

DEADLINE = ContextVar("maintenance_deadline", default=None)


class MaintenanceTimeout(RuntimeError):
    """Budget de temps du parcours dépassé."""


def remaining(default=180):
    deadline = DEADLINE.get()
    if deadline is None:
        return default
    available = deadline - monotonic()
    if available <= 0:
        raise MaintenanceTimeout("La demande dépasse le délai de 60 secondes. Reformulez ou réessayez.")
    return min(default, available)


def request(name, arguments, token):
    url = os.environ.get("MAINTIDOC_MAINTENANCE_URL", "http://127.0.0.1:8766/mcp")
    timeout = remaining(90)
    try:
        return asyncio.run(asyncio.wait_for(call_mcp(url, name, arguments, token), timeout=timeout))
    except TimeoutError as error:
        raise MaintenanceTimeout("Le serveur MCP n’a pas répondu dans le délai imparti.") from error


def maintenance_records(equipment_id, token, *, history=True, tickets=True):
    arguments = {"equipment_id": equipment_id}
    data = {}
    if history and tickets:
        activity = request("get_equipment_activity", arguments, token)
        return {"history": activity["interventions"], "tickets": activity["tickets"]}
    if history:
        data["history"] = request("get_equipment_history", arguments, token)["interventions"]
    if tickets:
        data["tickets"] = request("get_open_tickets", arguments, token)["tickets"]
    return data


def draft_content(response, question):
    references = dict.fromkeys(f"{item['document_id']}, p. {item['page']}" for item in response["sources"])
    description = f"Demande : {question[:650] or 'Analyse de la photo fournie'}\n\n"
    description += response["answer"][:1000]
    if references:
        description += "\n\nSources : " + ", ".join(references)
    return {"title": f"Intervention {response['equipment_id']}", "description": description[:2000]}


def prepare_ticket(equipment_id, content, token):
    return request("prepare_ticket", {"equipment_id": equipment_id, "content": content}, token)


def approve_ticket(draft, token):
    return request("create_ticket", {
        "equipment_id": draft["equipment_id"], "approval_token": draft["draft_id"], "approved": True,
        "content": {"title": draft["title"], "description": draft["description"]},
    }, token)


def cancel_ticket(draft, token):
    return request("cancel_ticket", {"equipment_id": draft["equipment_id"], "draft_id": draft["draft_id"]}, token)


class PhotoUnavailable(RuntimeError):
    """Le moteur de reconnaissance n’a pas répondu."""


def read_maintenance_photo(photo):
    image = prepare_image(photo)
    with_ocr = local_ocr(image, timeout_seconds=remaining(30))
    if suspicious(with_ocr):
        return ""
    if literals := safe_observation(with_ocr):
        if not identify(literals):
            larger = larger_ocr_image(image)
            if larger != image:
                second = local_ocr(larger, timeout_seconds=remaining(30))
                if suspicious(second):
                    return ""
                refined = safe_observation(second)
                if identify(refined) and set(literals.splitlines()) <= set(refined.splitlines()):
                    return refined
        return literals
    try:
        observation = observe_image(image, load_prompt("visual_analysis_v1.txt"), timeout=remaining())
    except (RequestError, ConnectionError, ResponseError) as error:
        raise PhotoUnavailable(
            "L’analyse de la photo est temporairement indisponible. Saisissez le modèle et le code en texte."
        ) from error
    return safe_observation(observation)


class Citation(BaseModel):
    document_id: str
    version: str
    page: int
    element_id: str
    type: Literal["text", "figure", "table"]


class MaintenanceResponse(BaseModel):
    status: Literal["answered", "needs_clarification", "insufficient", "awaiting_approval"]
    answer: str
    sources: list[dict]
    citations: list[Citation]
    observation: str
    trajectory: list[str]
    uncertainties: list[str]
    clarification_question: str | None = None
    equipment_id: str | None = None
    question: str | None = None
    history: list[dict] | None = None
    tickets: list[dict] | None = None
    ticket_action: dict | None = None
    execution: dict


class MaintenanceState(TypedDict, total=False):
    question: str
    token: str
    photo: bytes | None
    observation: str
    result: dict
    response: dict
    trajectory: list[str]


def trace(state, step, **updates):
    return {**updates, "trajectory": [*state["trajectory"], step]}


def analyze(state):
    observation = read_maintenance_photo(state["photo"]) if state.get("photo") else ""
    return trace(state, "Analyse de la demande et de la photo", observation=observation)


def search(state):
    question, token, observation = state["question"], state["token"], state["observation"]
    result = request("interroger_maintenance", {"question": question, "observation": observation}, token)
    return trace(state, "Recherche documentaire autorisée via MCP", result=result)


def clarify(state):
    message = state["result"]["message"]
    return trace(state, "Demande de clarification", response={
        "status": "needs_clarification", "answer": message, "sources": [],
        "observation": state["observation"], "uncertainties": [message],
        "clarification_question": message,
    })


def answer_question(state):
    question, observation, result = state["question"], state["observation"], state["result"]
    equipment_id = result["equipment_id"]
    families = identify(question) | identify(observation)
    if len(families) != 1 or equipment_id != MODELS[next(iter(families))]:
        raise RuntimeError("Équipement inattendu dans le résultat MCP.")
    evidence = safe_sources(result["sources"], equipment_id)
    codes = re.findall(r"\bE\d{2,4}\b", question.upper()) or re.findall(r"\bE\d{2,4}\b", observation.upper())
    direct = documented_procedures(evidence, list(dict.fromkeys(codes)))
    if direct is None and not codes and not observation and question.count("?") <= 1:
        matches = [(line, [row]) for row in evidence if (line := action_passage(question, row))]
        if len(matches) == 1:
            direct = matches[0]
    if direct is None and evidence:
        model = ChatOllama(model=os.environ.get("MAINTIDOC_CHAT_MODEL", "qwen2.5:1.5b"),
                           base_url=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
                           temperature=0, num_ctx=4096, num_predict=240, client_kwargs={"timeout": remaining()})
        try:
            direct = generate(model, question or observation, evidence,
                              instructions=load_prompt("maintenance_answer_v1.txt"))
        except TimeoutException as error:
            raise MaintenanceTimeout("Le modèle n’a pas répondu dans le délai imparti.") from error
    answer, sources = direct if direct else (NO_EVIDENCE, [])
    if suspicious(answer):
        answer, sources = NO_EVIDENCE, []
    if sources:
        figure_pages = {(item["document_id"], item["page"]) for item in sources}
        for item in evidence:
            if item["type"] == "figure" and (item["document_id"], item["page"]) in figure_pages:
                if not any(source["element_id"] == item["element_id"] for source in sources):
                    sources.append(item)
    response = {"status": "answered" if sources else "insufficient",
                "answer": answer, "sources": sources, "observation": observation,
                "equipment_id": equipment_id, "question": question,
                "uncertainties": [] if sources else [NO_EVIDENCE]}
    return trace(state, "Construction et contrôle des références", response=response)


def consult_activity(state):
    response = state["response"]
    activity = maintenance_records(response["equipment_id"], state["token"],
                                   history=bool(HISTORY_REQUEST.search(state["question"])),
                                   tickets=bool(TICKETS_REQUEST.search(state["question"])))
    return trace(state, "Consultation de l’historique et des tickets via MCP",
                 response={**response, **activity})


def draft_ticket(state):
    response = state["response"]
    action = prepare_ticket(response["equipment_id"], draft_content(response, state["question"]), state["token"])
    if action["status"] == "pending":
        return trace(state, "Brouillon en attente d’approbation humaine",
                     response={**response, "status": "awaiting_approval", "ticket_action": action})
    return trace(state, "Brouillon non disponible", response={**response, "ticket_action": action})


def after_answer(state):
    question = state["question"]
    if HISTORY_REQUEST.search(question) or TICKETS_REQUEST.search(question):
        return "activity"
    return "draft" if DRAFT_REQUEST.search(question) else END


@lru_cache(maxsize=1)
def maintenance_workflow():
    graph = StateGraph(MaintenanceState)
    graph.add_node("analyze", analyze)
    graph.add_node("search", search)
    graph.add_node("clarify", clarify)
    graph.add_node("answer", answer_question)
    graph.add_node("activity", consult_activity)
    graph.add_node("draft", draft_ticket)
    graph.add_edge(START, "analyze")
    graph.add_edge("analyze", "search")
    graph.add_conditional_edges("search", lambda state: state["result"]["status"] == "clarification",
                                {True: "clarify", False: "answer"})
    graph.add_edge("clarify", END)
    graph.add_conditional_edges("answer", after_answer, ["activity", "draft", END])
    graph.add_conditional_edges("activity", lambda state: bool(DRAFT_REQUEST.search(state["question"])),
                                {True: "draft", False: END})
    graph.add_edge("draft", END)
    return graph.compile()


def ask_maintenance(question: str, token: str, photo: bytes | None = None):
    question, token = question.strip(), token.strip()
    if not token:
        raise ValueError("Saisissez un jeton de démonstration.")
    if len(question) > 2000 or not (question or photo):
        raise ValueError("Saisissez une question de 2 000 caractères maximum ou ajoutez une photo.")
    deadline = DEADLINE.set(monotonic() + 60)
    try:
        state = maintenance_workflow().invoke(
            {"question": question, "token": token, "photo": photo, "trajectory": []},
            config={"recursion_limit": 10},
        )
        remaining()
    finally:
        DEADLINE.reset(deadline)
    response = state["response"]
    return MaintenanceResponse(
        **response, citations=[Citation.model_validate(source) for source in response["sources"]],
        trajectory=state["trajectory"],
        execution={**state["result"].get("execution", {}),
                   "chat_model": os.environ.get("MAINTIDOC_CHAT_MODEL", "qwen2.5:1.5b"),
                   "vision_model": os.environ.get("MAINTIDOC_VISION_MODEL", "qwen3-vl:2b-instruct"),
                   "prompts": prompt_revisions()},
    ).model_dump(exclude_unset=True)
