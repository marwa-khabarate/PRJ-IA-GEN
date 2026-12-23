"""Interface Streamlit des parcours documentaires, SAV et maintenance."""

from base64 import b64decode, b64encode
from io import BytesIO

import pandas as pd
import streamlit as st

from rag import ask
from retrieval import CorpusIndex, MANIFEST, source_title


st.set_page_config(page_title="MaintiDoc · Maintenance industrielle", layout="wide")


@st.cache_resource(show_spinner=False)
def load_index(manifest=MANIFEST):
    return CorpusIndex(manifest).open()


def show_source(index, record):
    heading = source_title(record)
    if "id" in record:
        heading = f"[{record['id']}] {heading}"
    with st.expander(heading, expanded=record["type"] != "text"):
        st.caption(record["source"])
        if record.get("caption"):
            st.text(record["caption"])
        if "asset" in record:
            st.image(str(index.asset(record)), width="stretch")
        if record["type"] == "text":
            st.text(record["text"])
        elif record["type"] == "figure" and record.get("clip_label"):
            st.caption(f"Étiquette CLIP · {record['clip_label']}")
            if description := record.get("visual_description"):
                st.text(f"Description automatique · {description}")
        elif record["type"] == "table":
            header, *rows = record["rows"]
            columns = [f"{name or 'Colonne'} ({i + 1})" for i, name in enumerate(header)]
            st.dataframe(pd.DataFrame(rows, columns=columns), hide_index=True, width="stretch")


st.sidebar.title("MaintiDoc")
st.sidebar.caption("Maintenance industrielle")
st.title("MaintiDoc")
parcours = st.sidebar.radio("Navigation", ("PDF · Partie I", "SAV · Activité MCP", "Maintenance · Corpus V2",
                            "Bibliothèque technique", "Évaluation et annotations"),
                            index=2)

if parcours == "Bibliothèque technique":
    from maintenance import request

    st.header("Bibliothèque technique")
    token = st.text_input("Jeton de démonstration", type="password", key="library-token", max_chars=100)
    if not token.strip():
        st.info("Identifiez-vous pour consulter les manuels de votre groupe.")
        st.stop()
    try:
        documents = request("lister_documents", {}, token.strip())["documents"]
    except ValueError as error:
        st.warning(str(error))
        st.stop()
    except Exception:
        st.error("Le serveur MCP Maintenance est indisponible.")
        st.stop()
    filter_column, search_column = st.columns([1, 2])
    equipment = filter_column.selectbox("Équipement", ["Tous", *sorted({row["equipment"] for row in documents})])
    query = search_column.text_input("Rechercher un identifiant ou un nom de PDF")
    filtered = [row for row in documents if (equipment == "Tous" or row["equipment"] == equipment)
                and query.casefold() in f"{row['document_id']} {row['source']}".casefold()]
    st.caption(f"{len(filtered)} document(s) accessible(s)")
    if filtered:
        table = pd.DataFrame(filtered)[["document_id", "equipment", "version", "source", "provenance"]]
        st.dataframe(table.rename(columns={"document_id": "Document", "equipment": "Équipement",
                                           "version": "Version", "source": "Fichier", "provenance": "Provenance"}),
                     hide_index=True, width="stretch")
        document = st.selectbox("Document à consulter", [row["document_id"] for row in filtered])
        selected = next(row for row in filtered if row["document_id"] == document)
        with st.expander("Intégrité du document"):
            st.text(f"SHA-256 : {selected['sha256']}")
        if st.button("Ouvrir le PDF original"):
            try:
                result = request("ouvrir_document", {"document_id": document}, token.strip())
                st.download_button("Télécharger le PDF", b64decode(result["pdf_base64"]),
                                   f"{document}.pdf", "application/pdf", on_click="ignore")
            except ValueError as error:
                st.warning(str(error))
            except Exception:
                st.error("Le PDF est indisponible.")
    else:
        st.info("Aucun document ne correspond aux filtres.")
    st.subheader("Rechercher des figures similaires")
    if documents:
        model = st.selectbox("Équipement de la recherche visuelle", sorted({r["equipment"] for r in documents}))
        photo = st.file_uploader("Image de référence", type=["png", "jpg", "jpeg", "webp"], key="library-photo")
        if st.button("Comparer les images", disabled=photo is None):
            try:
                if photo.size > 8 * 1024 * 1024:
                    raise ValueError("Ajoutez une image de 8 Mo maximum.")
                found = request("rechercher_figures_maintenance", {"equipment_id": model,
                                "photo_base64": b64encode(photo.getvalue()).decode()}, token.strip())["sources"]
                if not found:
                    st.info("Aucune figure correspondante dans cet équipement.")
                for item in found:
                    opened = request("ouvrir_source_maintenance", {"element_id": item["element_id"]}, token.strip())
                    st.text(f"{item['document_id']} · page {item['page']}")
                    if image := opened.get("png_base64"):
                        st.image(b64decode(image), width=400)
            except (ValueError, RuntimeError) as error:
                st.warning(str(error))
            except Exception:
                st.error("La recherche visuelle a échoué.")
    if st.button("Consulter le journal d’audit"):
        try:
            events = request("consulter_audit", {}, token.strip())["events"]
            st.dataframe(events, hide_index=True, width="stretch")
        except ValueError as error:
            st.warning(str(error))
        except Exception:
            st.error("Le journal d’audit est indisponible.")
    st.stop()

if parcours == "Évaluation et annotations":
    from evaluation_ui import show_evaluation
    show_evaluation()
    st.stop()

if parcours == "Maintenance · Corpus V2":
    from maintenance import (MaintenanceTimeout, PhotoUnavailable, approve_ticket, ask_maintenance, cancel_ticket, draft_content,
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
        except (ValueError, PhotoUnavailable, MaintenanceTimeout) as error:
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
                    if technician := item.get("technician"):
                        st.caption(technician)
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
    from sav_demo import DEMO, MANUAL, sav_index

    st.caption("Dépannage et garantie · Démonstration sur matériel fictif")
    if MANUAL.is_file():
        st.download_button("Télécharger le manuel SAV", MANUAL.read_bytes(), MANUAL.name, "application/pdf")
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
        st.text(response["answer"])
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

from document_library import import_pdf

with st.expander("Importer un PDF pédagogique"):
    uploaded = st.file_uploader("PDF (20 Mo, 100 pages maximum)", type=["pdf"], key="public-pdf")
    if st.button("Indexer le PDF", disabled=uploaded is None):
        try:
            with st.spinner("Extraction et indexation des éléments…"):
                st.session_state["pdf_manifest"] = import_pdf(uploaded.getvalue())
                st.session_state["pdf_name"] = uploaded.name
                st.session_state.pop("response", None)
            st.success("Document prêt.")
        except Exception as error:
            st.error(str(error))
    if st.session_state.get("pdf_manifest") and st.button("Revenir au PDF pédagogique initial"):
        st.session_state.pop("pdf_manifest", None)
        st.session_state.pop("pdf_name", None)
        st.session_state.pop("response", None)
        st.rerun()
    if st.session_state.get("pdf_manifest") and st.button("Décrire les figures avec Qwen Vision"):
        from describe_figures import describe
        try:
            with st.spinner("Analyse visuelle et réindexation…"):
                count = describe(st.session_state["pdf_manifest"], limit=1)
                load_index.clear()
                st.session_state.pop("response", None)
            st.success(f"{count} figure enrichie. Répétez pour les autres figures.")
        except Exception:
            st.warning("La description visuelle est indisponible pour le moment.")

try:
    corpus = load_index(st.session_state.get("pdf_manifest", MANIFEST))
except (FileNotFoundError, ValueError) as error:
    st.error(f"Le corpus local est indisponible. {error}")
    st.code("python rag.py index", language="powershell")
    st.stop()

st.text(f"Document · {st.session_state.get('pdf_name', corpus.document_name)}")
if "pdf_manifest" in st.session_state:
    st.download_button("Télécharger le PDF source", (corpus.manifest.parent / "document.pdf").read_bytes(),
                       st.session_state["pdf_name"], "application/pdf", on_click="ignore")
else:
    from hashlib import sha256
    source_pdf = MANIFEST.parent.parent / "inputs" / "attention.pdf"
    if source_pdf.is_file():
        source_bytes = source_pdf.read_bytes()
        fingerprint = sha256(source_bytes).hexdigest()[:16]
        if all(row["document_id"] == fingerprint for row in corpus.records.values()):
            st.download_button("Télécharger le PDF source", source_bytes, source_pdf.name, "application/pdf",
                               on_click="ignore")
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
    st.text(response["answer"])
    st.caption(f"{response['route']} · {response['model']}")
    sources = response["sources"] or response["retrieved"]
    if sources:
        st.subheader("Sources citées" if response["sources"] else "Éléments retrouvés")
        for source in sources:
            show_source(corpus, source)

with st.expander("Recherche par image"):
    image = st.file_uploader("Figure à rechercher", type=["png", "jpg", "jpeg", "webp"], key="pdf-image")
    if st.button("Retrouver des figures similaires", disabled=image is None):
        from sav import prepare_image
        try:
            matches = corpus.search_image(BytesIO(prepare_image(image.getvalue())))
            if not matches:
                st.info("Aucune figure indexée dans le document.")
            for match in matches:
                st.caption(f"Page {match['page']}")
                st.image(str(corpus.asset(match)), width=450)
        except Exception as error:
            st.warning(str(error))
