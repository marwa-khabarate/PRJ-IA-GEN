"""Interface Streamlit des parcours documentaires, SAV et maintenance."""

from base64 import b64decode

import pandas as pd
import streamlit as st

from rag import ask
from retrieval import CorpusIndex, MANIFEST, source_title


st.set_page_config(page_title="MaintiDoc · RAG multimodal", page_icon="📄", layout="centered")


@st.cache_resource(show_spinner=False)
def load_index():
    return CorpusIndex().open()


def show_source(index, record):
    heading = source_title(record)
    if "id" in record:
        heading = f"[{record['id']}] {heading}"
    with st.expander(heading, expanded=record["type"] != "text"):
        st.caption(record["source"])
        if record.get("caption"):
            st.write(record["caption"])
        if "asset" in record:
            st.image(str(index.asset(record)), width="stretch")
        if record["type"] == "text":
            st.text(record["text"])
        elif record["type"] == "figure" and record.get("clip_label"):
            st.caption(f"Étiquette CLIP · {record['clip_label']}")
        elif record["type"] == "table":
            header, *rows = record["rows"]
            columns = [f"{name or 'Colonne'} ({i + 1})" for i, name in enumerate(header)]
            st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True, width="stretch")


st.title("MaintiDoc")
parcours = st.sidebar.radio("Parcours", ("PDF · Partie I", "SAV · Activité MCP", "Maintenance · Corpus V2"),
                            index=0 if MANIFEST.is_file() else 2)

if parcours == "Maintenance · Corpus V2":
    from maintenance import (PhotoUnavailable, approve_ticket, ask_maintenance, cancel_ticket, draft_content,
                             maintenance_records, prepare_ticket, request)
    from maintenance_auth import authenticated_account
    from maintenance_demo import DEMO

    st.caption("Documentation de maintenance fictive · Pompes et compresseurs")
    token = st.text_input("Jeton de démonstration", type="password", max_chars=100,
                          on_change=lambda: st.session_state.pop("maintenance_result", None))
    sample = DEMO / "capture-ambigue.png"
    if sample.is_file():
        st.download_button("Télécharger la capture sans modèle", sample.read_bytes(), sample.name, "image/png")
    with st.form("maintenance"):
        question = st.text_area("Question de maintenance", max_chars=2000,
                                placeholder="Que signifie le code E17 sur la pompe P100 ?")
        photo = st.file_uploader("Photo de l’équipement (facultative)", type=["png", "jpg", "jpeg", "webp"])
        submitted = st.form_submit_button("Rechercher", type="primary")
    if submitted:
        st.session_state.pop("maintenance_result", None)
        try:
            if photo and token.strip():
                authenticated_account(f"Bearer {token.strip()}")
            with st.spinner("Identification et recherche dans les documents autorisés…"):
                st.session_state.maintenance_result = ask_maintenance(question, token, photo.getvalue() if photo else None)
        except (ValueError, PhotoUnavailable) as error:
            st.warning(str(error))
        except Exception:
            st.error("La recherche a échoué. Vérifiez le serveur MCP Maintenance et Ollama.")
    if response := st.session_state.get("maintenance_result"):
        st.subheader("Réponse")
        st.text(response["answer"])
        if trajectory := response.get("trajectory"):
            with st.expander("Étapes du workflow LangGraph"):
                for step in trajectory:
                    st.text(step)
        if sources := response["sources"]:
            st.subheader("Sources")
            for source in sources:
                selector = f"{source['document_id']} · version {source['version']} · {source_title(source)}"
                if st.button(selector, key=f"maintenance-{source['element_id']}"):
                    try:
                        opened = request("ouvrir_source_maintenance", {"element_id": source["element_id"]}, token.strip())
                        st.text(opened["source"]["text"])
                        if image := opened.get("png_base64"):
                            st.image(b64decode(image), width="stretch")
                    except ValueError as error:
                        st.warning(str(error))
                    except Exception:
                        st.error("Impossible d’ouvrir la source via MCP.")
        if equipment_id := response.get("equipment_id"):
            st.subheader(f"Suivi de {equipment_id}")
            if st.button("Consulter l’historique et les tickets ouverts"):
                try:
                    response.update(maintenance_records(equipment_id, token.strip()))
                except (ValueError, RuntimeError) as error:
                    st.warning(str(error))
                except Exception:
                    st.error("Impossible de consulter le registre via MCP.")
            if "history" in response:
                st.markdown("**Interventions passées**")
                for item in response["history"]:
                    st.text(f"{item['date']} · {item['intervention']}")
                if not response["history"]:
                    st.write("Aucune intervention enregistrée.")
            if "tickets" in response:
                st.markdown("**Tickets ouverts**")
                for ticket in response["tickets"]:
                    st.text(f"{ticket['ticket_id']} · {ticket['title']}")
                if not response["tickets"]:
                    st.write("Aucun ticket ouvert.")

            action = response.get("ticket_action") or {}
            status = action.get("status")
            if status == "created":
                st.success(f"Ticket créé · {action['ticket']['ticket_id']}")
            elif status == "cancelled":
                st.info("Brouillon annulé.")
            elif status == "conflict":
                st.warning(action["message"])

            try:
                if status == "pending":
                    draft = action["draft"]
                    st.markdown("**Brouillon à approuver**")
                    st.caption(f"Équipement · {draft['equipment_id']}")
                    st.text(draft["title"])
                    st.text(draft["description"])
                    approve, cancel = st.columns(2)
                    decision = None
                    if approve.button("Approuver et créer le ticket", type="primary"):
                        decision = approve_ticket(draft, token.strip())
                    elif cancel.button("Annuler le brouillon"):
                        decision = cancel_ticket(draft, token.strip())
                    if decision:
                        if decision["status"] == "conflict":
                            st.warning(decision["message"])
                        else:
                            response["ticket_action"] = decision
                            if decision["status"] == "created":
                                response.pop("tickets", None)
                            st.rerun()
                elif status != "created" and st.button("Préparer un ticket"):
                    content = draft_content(response, response.get("question", ""))
                    response["ticket_action"] = prepare_ticket(equipment_id, content, token.strip())
                    st.rerun()
            except ValueError as error:
                st.warning(str(error))
            except Exception:
                st.error("Impossible de traiter le ticket via MCP. Vous pouvez réessayer.")
    st.stop()

if parcours == "SAV · Activité MCP":
    from sav import ask_sav
    from sav_demo import DEMO, sav_index

    st.caption("Dépannage et garantie · Démonstration sur matériel fictif")
    example = DEMO / "capture-E17.png"
    if example.is_file():
        st.download_button("Télécharger la capture de test E17", data=example.read_bytes(),
                           file_name=example.name, mime="image/png")
    with st.form("sav", border=True):
        question = st.text_area("Votre demande SAV", max_chars=2000,
                                placeholder="Que faire devant le code E17 ? Mon appareil est-il sous garantie ?")
        serial = st.text_input("Numéro de série (facultatif)", placeholder="ALPHA-1024", max_chars=32)
        photo = st.file_uploader("Photo ou capture d’écran (facultative)",
                                 type=["png", "jpg", "jpeg", "webp"])
        submitted = st.form_submit_button("Traiter la demande", type="primary")
    if submitted:
        st.session_state.pop("sav_result", None)
        try:
            with st.spinner("Analyse de la demande et consultation des outils…"):
                st.session_state.sav_result = ask_sav(question, serial, photo.getvalue() if photo else None)
        except ValueError as error:
            st.warning(str(error))
        except Exception as error:
            st.error(f"Le parcours SAV a échoué. Vérifiez Ollama et le serveur MCP. {error}")
    if response := st.session_state.get("sav_result"):
        st.subheader("Réponse")
        st.write(response["answer"])
        st.caption(" → ".join(response["trajectory"]))
        if observation := response.get("observation"):
            with st.expander("Observation de la photo"):
                st.text(observation)
        if warranty := response.get("warranty", {}).get("source"):
            st.caption(warranty)
        if sources := response.get("sources"):
            st.subheader("Sources du manuel")
            index_sav = sav_index()
            for source in sources:
                show_source(index_sav, source)
    st.stop()

st.caption("Recherche documentaire · Partie I")

try:
    corpus = load_index()
except (FileNotFoundError, ValueError) as error:
    st.error(f"Le corpus local est indisponible. {error}")
    st.code("python rag.py index", language="powershell")
    st.stop()

st.markdown(f"**Document** · {corpus.document_name}")
with st.form("question", border=True):
    question = st.text_area("Votre question", max_chars=2000,
                            placeholder="Quel score BLEU le Transformer (big) obtient-il en anglais-allemand, d’après le tableau 2 ?")
    mode = st.radio("Mode de recherche", ("Agent LangChain", "RAG direct"), horizontal=True)
    submitted = st.form_submit_button("Interroger le PDF", type="primary")

if submitted:
    st.session_state.pop("response", None)
    if not question.strip():
        st.warning("Saisissez une question sur le document.")
    else:
        try:
            with st.spinner("Recherche des sources et rédaction de la réponse…"):
                st.session_state.response = ask(corpus, question, agentic=mode == "Agent LangChain")
        except Exception as error:
            st.error(f"La requête a échoué. Vérifiez le service Ollama et les modèles installés. {error}")

if response := st.session_state.get("response"):
    st.subheader("Réponse")
    st.write(response["answer"])
    st.caption(f"{response['route']} · {response['model']}")
    sources = response["sources"] or response["retrieved"]
    if sources:
        st.subheader("Sources citées" if response["sources"] else "Éléments retrouvés")
        for source in sources:
            show_source(corpus, source)
