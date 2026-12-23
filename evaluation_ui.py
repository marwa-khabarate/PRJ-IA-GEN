"""Interface Streamlit de revue d'annotations et résultats mesurés."""

import json
import pandas as pd
import streamlit as st

from annotation_review import EVALUATION, export_pairs, save_review
from maintenance_auth import authenticated_account


def show_evaluation():
    st.header("Évaluation et annotations")
    metrics_path = EVALUATION / "metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))["test"]
        st.subheader("Comparaison du reranker sur le jeu de test")
        table = pd.DataFrame(metrics).T
        st.dataframe(table, width="stretch")
        st.bar_chart(table, y=["nDCG@5", "MRR@10"], stack=False)
        st.caption("Résultats sur le corpus fictif. Adaptation de la tête de classement.")
    lora_path = EVALUATION / "lora" / "metrics.json"
    if lora_path.is_file():
        lora = json.loads(lora_path.read_text(encoding="utf-8"))
        st.subheader("Adaptation LoRA · Test")
        compared = pd.DataFrame({"Préentraîné": lora["pretrained"]["test"], "LoRA": lora["lora"]["test"]}).T
        st.dataframe(compared, width="stretch")
        st.bar_chart(compared, y=["nDCG@5", "MRR@10"], stack=False)
        st.caption(f"Paires d’entraînement : {lora['counts']['train']} · notes humaines uniquement : "
                   f"{'oui' if lora['human_verified_only'] else 'non'}")
    latency_path = EVALUATION / "latence-e17.json"
    if latency_path.is_file():
        latency = json.loads(latency_path.read_text(encoding="utf-8"))["summary"]
        st.subheader("Latence mesurée")
        st.dataframe(pd.DataFrame(latency).T, width="stretch")
    v2_path = EVALUATION / "recette-v2.json"
    if v2_path.is_file():
        summary = json.loads(v2_path.read_text(encoding="utf-8"))["summary"]
        st.subheader("Recette V2 · 150 scénarios")
        table = pd.DataFrame(summary).T
        st.metric("Cas réussis", f"{int(table['passed'].sum())}/{int(table['cases'].sum())}")
        st.dataframe(table, width="stretch")
        st.bar_chart(table[["passed", "cases"]], stack=False)
    st.subheader("Relecture des annotations")
    token = st.text_input("Jeton supervision", type="password", key="evaluation-token", max_chars=100)
    if not token.strip():
        st.info("La relecture est réservée à la supervision.")
        return
    try:
        if authenticated_account(f"Bearer {token.strip()}") != "supervision":
            raise ValueError("Accès refusé.")
        rows = export_pairs()
    except (ValueError, FileNotFoundError) as error:
        st.warning(str(error))
        return
    reviewed = sum(row["human_validated"] for row in rows)
    a, b = st.columns(2)
    a.metric("Paires", len(rows))
    b.metric("Validées manuellement", reviewed)
    split = st.selectbox("Lot", ["train", "validation", "test"])
    pending_only = st.checkbox("Annotations en attente", value=True)
    candidates = [row for row in rows if row["split"] == split and (not pending_only or not row["human_validated"])]
    if candidates:
        position = st.number_input("Paire à relire", min_value=1, max_value=len(candidates), step=1, value=1)
        row = candidates[position - 1]
        st.text(row["question"])
        st.caption(f"{row['document_id']} · {row['element_id']}")
        st.text(row["passage"])
        st.caption(f"Note automatique · {row['automatic_grade']}/3")
        grade = st.radio("Pertinence", [0, 1, 2, 3], index=row["grade"], horizontal=True,
                         format_func=lambda n: ["0 — Sans rapport", "1 — Faible", "2 — Pertinent", "3 — Direct"][n],
                         key=f"grade-{row['pair_id']}")
        if st.button("Confirmer la relecture"):
            save_review(row["pair_id"], grade)
            st.rerun()
    else:
        st.info("Aucune paire dans ce filtre.")
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    st.download_button("Exporter les annotations JSONL", data, "paires-annotees.jsonl", "application/jsonl")
