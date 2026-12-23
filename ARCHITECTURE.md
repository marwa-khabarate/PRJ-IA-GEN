# Architecture et avancement de MaintiDoc

Le projet répond au sujet MaintiDoc de Mohamed Youssfi et à la feuille de route V2. Le prototype exploite 30 documents fictifs sur les pompes et compresseurs, ainsi que l’article pédagogique Attention Is All You Need. Les manuels industriels réels devront être fournis avec leur autorisation d’utilisation.

## Architecture globale

```mermaid
flowchart TD
    U[Technicien] --> W[Streamlit]
    U --> T[Telegram]
    T --> A[FastAPI]
    W --> G[LangGraph et LangChain]
    A --> G
    G --> V[OCR et Qwen Vision]
    G --> M[MCP Streamable HTTP]
    M --> R[Recherche multimodale autorisée]
    R --> DB[(ChromaDB / PostgreSQL PGVector)]
    R --> RR[Reranker]
    M --> S[(SQLite maintenance et audit)]
    P[PDF] --> I[PyMuPDF et LlamaIndex]
    I --> E[Embeddings texte et CLIP]
    E --> DB
    G --> L[Qwen sur Ollama]
    G --> H[Approbation humaine]
    H --> M
```

## Séquence de maintenance

```mermaid
sequenceDiagram
    actor T as Technicien
    participant UI as Streamlit / API
    participant G as LangGraph
    participant M as Serveur MCP
    participant D as Documents et registre
    T->>UI: Question et photo
    UI->>UI: Vérification du jeton
    UI->>G: Demande
    G->>G: OCR ou vision
    G->>M: Recherche autorisée
    M->>D: Récupération et reranking
    D-->>M: Passages et figures
    M-->>G: Sources
    alt Équipement ambigu
        G-->>UI: Clarification
    else Équipement identifié
        G->>G: Réponse et citations
        opt Historique ou tickets demandés
            G->>M: Consultation
            M-->>G: Historique et tickets ouverts
        end
        opt Brouillon demandé
            G->>M: Préparation du contenu
            M-->>UI: Brouillon exact
            T->>UI: Approbation explicite
            UI->>M: Création avec preuve d’approbation
            M->>D: Transaction idempotente
            M-->>UI: Numéro du ticket
        end
    end
```

## Choix techniques et matériel

L'ordinateur de développement utilise un Intel Core i5-8250U, environ 8 Go de RAM et un GPU Intel UHD 620. Les modèles MiniLM et CLIP quantifiés avec ONNX, le petit Qwen local et l'OCR limitent la consommation. Le profil Windows par défaut utilise ChromaDB et SQLite. Un profil PGVector a été testé sur les deux index de maintenance. BGE-M3 est disponible dans Ollama et le script LoRA utilise un environnement d’entraînement séparé.

| Exigence | Avancement |
| --- | --- |
| Corpus, extraction, indexation et RAG multimodal | Démonstration fonctionnelle sur 30 documents synthétiques |
| VLM et photographie | Qwen Vision testé sur deux figures fictives. Une interprétation erronée sur C200 a motivé la priorité donnée aux codes lus par OCR dans l’index. |
| Reranking et évaluation | Comparaison initiale, préentraînée et adaptée par tête de classement, 900 triplets synthétiques |
| LangGraph, MCP et validation humaine | Tests de sécurité et d'idempotence réussis |
| Streamlit et API | Fonctionnels sur Windows |
| Bibliothèque, import PDF, recherche image-image, annotation, audit | Implémentés, tests locaux |
| PGVector | Index des deux familles et requêtes texte/image testés sur PostgreSQL |
| BGE-M3 | Modèle téléchargé, index Chroma des deux familles et recherche E17 vérifiés (1 024 dimensions) |
| LoRA | Entraînement CPU d’une époque réalisé sur 1 080 paires automatiques, comparaison avant/après mesurée. Relecture humaine à poursuivre |
| Prompts, versions et CI | Prompts versionnés, métadonnées de réponse, workflow CI ajouté |
| Telegram réel et Docker | Validation restante |
| Évaluation complète | 146/150 scénarios synthétiques réussis. Après correction, les quatre cas en échec sont passés lors d’un contrôle ciblé via l’API. Une nouvelle campagne complète reste à effectuer. |
