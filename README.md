# MaintiDoc

MaintiDoc réunit trois démonstrations dans Streamlit. Le parcours PDF illustre le RAG multimodal. Le parcours SAV montre le routage entre dépannage et garantie avec LangGraph et MCP. Le parcours Maintenance recherche dans des manuels fictifs, retrouve l’historique de l’équipement et prépare des tickets soumis à approbation.

[Démarrer MaintiDoc et préparer la soutenance](#livraison-et-soutenance)

## Partie I · RAG multimodal

Ce prototype interroge un PDF contenant du texte, des figures et des tableaux. Il fournit une réponse avec des références et permet d’ouvrir les éléments utilisés. Le document de démonstration est *Attention Is All You Need*.

| Tâche du tableau | Réalisation |
| --- | --- |
| 1. Choix du PDF | Article de 11 pages avec deux figures et trois tableaux numérotés. |
| 2. Extraction et indexation | PyMuPDF lit le document. LlamaIndex découpe le texte. CLIP associe les figures à des étiquettes visuelles et produit leurs vecteurs. MiniLM multilingue vectorise le texte, les légendes enrichies et les tableaux. ChromaDB conserve les deux index. |
| 3. Recherche et génération | Recherche par similarité dans ChromaDB et réponse en français avec Qwen 2.5 1.5B via Ollama. Chaque citation renvoie à un élément réellement retrouvé. |
| 4. Interface Streamlit | Formulaire, mode de recherche, réponse et volet de sources affichant le texte, les images ou les tableaux. |
| 5. Agent LangChain | Qwen choisit une modalité ou demande une clarification. LangGraph exécute l’outil LangChain `rechercher_pdf` et le résultat affiche ce chemin. |

## Exécuter sous Windows

Dans PowerShell, depuis le dossier `maintidoc`, avec Python 3.12, `uv` et Ollama installés, et le service Ollama démarré :

```powershell
uv venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
ollama pull qwen2.5:1.5b

.\.venv\Scripts\python.exe ingest.py "$env:USERPROFILE/Downloads/attention is all you need.pdf"
.\.venv\Scripts\python.exe rag.py index
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Ouvrir `http://127.0.0.1:8502`. Les poids MiniLM multilingue et CLIP quantifiés sont téléchargés au premier indexage et exécutés localement sur CPU. Le manifeste `artifacts/elements.jsonl` contient les références. Les images extraites sont dans `artifacts/images/` et ChromaDB dans `artifacts/chroma/`. Après avoir changé de document ou de modèle d’embeddings, reconstruire l’index et relancer Streamlit.

Pour utiliser un autre modèle Ollama installé, définir `MAINTIDOC_CHAT_MODEL` avant de lancer l’application. Pour changer de modèle d’embeddings, définir `MAINTIDOC_EMBED_MODEL` et reconstruire l’index.

## Démontrer les trois modalités

| Question | Élément à retrouver |
| --- | --- |
| Quelle tâche expérimentale les auteurs présentent-ils dans le résumé ? | Le résumé de la page 1 mentionne la traduction automatique. |
| Que montre la figure 2 ? | Page 4. L’attention par produit scalaire mis à l’échelle et l’attention multi-tête. |
| Quel score BLEU le Transformer (big) obtient-il en anglais-allemand d’après le tableau 2 ? | Page 8. La colonne `BLEU EN-DE` contient **28,4**. |
| Quel prix ce PDF donne-t-il pour un billet de train entre Rabat et Fès ? | Le document ne fournit pas cette information. |

Le mode **RAG direct** teste la recherche et la génération. Le mode **Agent LangChain** affiche le choix de l’outil. La même vérification peut être exécutée en ligne de commande.

```powershell
.\.venv\Scripts\python.exe rag.py search 'Que montre la figure 2 ?' --modality figure
.\.venv\Scripts\python.exe rag.py ask 'Quel score BLEU le Transformer (big) obtient-il en anglais-allemand d’après le tableau 2 ?' --agent
```

## Limites du prototype

- Les trois tableaux de l’article utilisent des repères de mise en page vérifiés, sélectionnés d’après l’empreinte du PDF. Sur d’autres PDF textuels, le lecteur utilise la détection automatique des tableaux et les images intégrées. Les PDF scannés et les figures entièrement vectorielles demandent un traitement supplémentaire.
- CLIP sélectionne une étiquette parmi des descriptions candidates et indexe chaque figure. La légende originale reste la source pour les détails. Les captures servent à contrôler les formules, indices et cellules fusionnées.
- Les références sont validées contre les résultats récupérés. Pour vérifier une affirmation, ouvrir l’extrait cité dans l’interface. Sur CPU, Ollama peut prendre plus d’une minute sur une question à plusieurs sources.

## Activité SAV avec MCP

L’orchestrateur LangGraph reçoit une question et, si fournie, une photo analysée par Qwen3-VL. Il choisit le dépanneur, le vérificateur de garantie ou les deux. Le dépanneur interroge un serveur MCP **Streamable HTTP** en passant par un outil LangChain. Le serveur recherche dans l’index ChromaDB du manuel Alpha. Le vérificateur consulte un registre local fictif via un autre outil LangChain. Les dates de garantie sont traitées par le code.

Pour un code exact du manuel, le dépanneur cite la procédure rédigée dans le PDF mot pour mot. Qwen traite les autres demandes documentaires.

Depuis le dossier du projet, avec les dépendances de `requirements.txt` installées :

```powershell
ollama pull qwen3-vl:2b-instruct
.\.venv\Scripts\python.exe sav_demo.py
.\.venv\Scripts\python.exe sav_mcp.py
```

Laisser ce terminal ouvert. Dans un autre terminal, lancer `.\.venv\Scripts\python.exe -m streamlit run app.py`, puis choisir **SAV · Activité MCP** dans la barre latérale. Le serveur MCP est accessible localement sur `http://127.0.0.1:8765/mcp`. Pour utiliser un autre port, régler `MAINTIDOC_MCP_PORT` côté serveur et `MAINTIDOC_MCP_URL` côté application.

- **Dépannage et garantie** — « Que faire devant le code E17 et mon appareil est-il sous garantie ? », avec `ALPHA-1024`. Attendu : consulter la page 1 et afficher l’échéance du registre fictif.
- **Capture** — télécharger et joindre la capture E17, puis demander « Que faire face à ce code ? ». Attendu : lire E17 sur l’image et rechercher la procédure du manuel.
- **Garantie inconnue** — demander la garantie du numéro `ALPHA-9999`. Attendu : garantie indéterminée.

## Corpus de maintenance V2

Le générateur prépare 30 PDF synthétiques, 15 pour la pompe **P100** et 15 pour le compresseur **C200**. Les deux manuels d’alarme décrivent un code **E17** différent. Les métadonnées associent chaque élément à son document, sa version, sa page, son équipement et ses groupes d’accès.

```powershell
.\.venv\Scripts\python.exe maintenance_demo.py
.\.venv\Scripts\python.exe maintenance_mcp.py
```

Dans un autre terminal, lancer Streamlit avec `.\.venv\Scripts\python.exe -m streamlit run app.py`, puis choisir **Maintenance · Corpus V2**. Le serveur de ce parcours écoute sur le port local 8766. Il valide le jeton reçu dans l’en-tête HTTP avant toute recherche et à chaque ouverture d’une source. Les deux familles sont indexées séparément dans ChromaDB.

Les jetons fictifs sont générés au premier lancement. Pour consulter le jeton du groupe pompes en local :

```powershell
(Get-Content artifacts/maintenance/comptes-demo.json -Raw | ConvertFrom-Json).pompes
```

Coller le jeton dans le champ de l’interface. Le groupe `compresseurs` fonctionne de la même façon, et `supervision` a accès aux deux familles. Le fichier de jetons est généré sous `artifacts/`, ignoré par Git, et sert aux essais locaux.

- Avec un jeton pompes, demander « Que signifie E17 sur P100 ? » et ouvrir la figure de la source P100.
- Avec le même jeton, demander « Que signifie E17 sur C200 ? » pour vérifier le refus d’accès.
- Joindre la capture sans modèle disponible dans l’interface et demander « Que signifie ce code ? » pour vérifier la demande de clarification.

### Historique et tickets

Dans le parcours **Maintenance · Corpus V2**, demander « P100 affiche encore E17. Quelles interventions ont déjà été faites ? ». Le serveur MCP consulte l’historique de P100 et l’interface l’affiche sous la réponse documentaire. Le bouton **Consulter l’historique et les tickets ouverts** donne accès aux deux listes.

Pour tester la création, demander « P100 affiche encore E17. Prépare un ticket. » ou utiliser **Préparer un ticket** après une recherche. L’interface affiche le titre, la description et les références du brouillon. **Approuver et créer le ticket** valide ce contenu exact. **Annuler le brouillon** le rend inutilisable. Une relance d’une approbation valide renvoie le même identifiant de ticket.

Les interventions sont fictives et les brouillons et tickets sont conservés localement dans `artifacts/maintenance/tickets.sqlite3`. Le serveur MCP contrôle les droits sur chaque appel. Le brouillon est lié au compte de démonstration et à l’équipement. La variable `MAINTIDOC_TICKETS_DB` permet d’utiliser un registre distinct pour les essais.

Le parcours Maintenance utilise un graphe LangGraph à transitions conditionnelles. La réponse passe par l’analyse, la recherche documentaire autorisée et le contrôle des références. Une demande de clarification termine le graphe avant la génération ou les actions. L’historique et le brouillon sont des étapes facultatives. Le graphe termine après la préparation du brouillon, puis l’utilisateur peut approuver son contenu exact via MCP, même après un redémarrage de l’interface.

Dans Streamlit, ouvrir **Étapes du workflow LangGraph** sous la réponse. L’API valide également sa réponse avec Pydantic et documente les champs `status`, `citations`, `uncertainties` et `trajectory` dans OpenAPI. Les champs de réponse et les sources utilisés par les clients existants sont conservés.

### Évaluation et adaptation du reranker

Après avoir généré le corpus avec `maintenance_demo.py`, lancer l’évaluation :

```powershell
.\.venv\Scripts\python.exe evaluate_maintenance.py
```

Le script télécharge la version épinglée d’un cross-encoder mMARCO multilingue au format ONNX, puis compare la recherche initiale, le score préentraîné et une tête de reclassement entraînée sur des triplets synthétiques. L’encodeur reste gelé. Les lots sont séparés par document et par thème. Le rapport, les questions annotées, les triplets et les résultats par question sont écrits dans `artifacts/maintenance/evaluation/`.

Pour expérimenter dans l’application, définir `MAINTIDOC_RERANKER` dans le terminal du serveur `maintenance_mcp.py`. Les valeurs disponibles sont `baseline` (recherche initiale, par défaut), `pretrained` et `adapted`. Les deux derniers modes utilisent les poids téléchargés par le script d’évaluation. Le mode adapté charge aussi la tête entraînée. Le reclassement porte sur les candidats déjà filtrés par les droits d’accès.

Le jeu synthétique mesure le classement des passages. Il devra être complété par des requêtes et annotations de techniciens pour estimer la qualité en usage réel et évaluer les réponses finales.

### Régressions de sécurité

Dans le parcours Maintenance, les résultats de reconnaissance d’image sont réduits aux identifiants d’équipement et aux codes lisibles. Le serveur et le client écartent les sources dont certains champs contiennent des consignes d’injection reconnaissables. L’interface affiche les réponses, interventions et titres de tickets en texte brut. La décision de préparer un brouillon vient de la demande explicite de l’utilisateur ou du bouton. L’approbation continue de passer par une action séparée.

Après `maintenance_demo.py`, exécuter :

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_maintenance_security
```

La suite utilise des PDF et sorties OCR/MCP de test, puis démarre un serveur MCP local sur un port temporaire avec un registre indépendant. Elle vérifie les accès croisés, l’annulation, l’approbation du contenu exact et la répétition d’une confirmation. Le parcours combiné regroupe l’historique et les tickets dans une seule consultation pour respecter un maximum de trois appels d’outils MCP par demande dans le formulaire. Les actions sur un brouillon sont des demandes utilisateur distinctes.

Ces scénarios documentent les cas couverts par les essais. La latence de 60 secondes proposée dans la V2 reste à mesurer sur le matériel cible, en particulier pour l’analyse de photos.

## Livraison et soutenance

### Démarrer sur Windows

Avec Python 3.12, `uv` et Ollama installés, lancer dans le dossier du dépôt :

```powershell
.\start-maintidoc.ps1
```

Le script prépare les index et démarre Streamlit, les deux serveurs MCP et l’API. Ouvrir `http://127.0.0.1:8502`. L’API est accessible sur `http://127.0.0.1:8768/docs`. Les journaux de démarrage se trouvent dans `artifacts/runlogs/`. Si le PDF de la Partie I est ailleurs, préciser son chemin avec `-Pdf`.

### Démarrer avec Docker Compose

Depuis le dossier du dépôt, Docker Desktop ou un moteur Docker Linux doit être démarré. Placer éventuellement le PDF fourni à `inputs/attention.pdf` pour activer le parcours Partie I. Le parcours Maintenance et le parcours SAV utilisent leurs corpus synthétiques générés au premier lancement.

```powershell
docker build -t maintidoc-app:local .
docker compose up -d --no-build
docker compose ps -a
docker compose logs prepare
```

L’initialisation télécharge les modèles utilisés par Ollama et les encodeurs si nécessaire. Streamlit et l’API sont publiés sur les mêmes ports que le lancement Windows. Les serveurs MCP et Ollama restent sur le réseau Compose. Les index, jetons et tickets restent dans le volume `artifacts`, et les modèles Ollama dans le volume `ollama`. Pour utiliser d’autres ports hôtes, définir `MAINTIDOC_WEB_PORT` et `MAINTIDOC_API_PORT` avant le démarrage.

Pour afficher localement le jeton fictif du groupe pompes depuis la pile Docker :

```powershell
docker compose exec api python -c "import json; from maintenance_demo import ACCOUNTS; print(json.loads(ACCOUNTS.read_text(encoding='utf-8'))['pompes'])"
```

Le parcours Maintenance essaie d’abord de lire les identifiants et codes avec Tesseract. Sous Windows, il utilise la reconnaissance de caractères de Windows si Tesseract est absent. Qwen3-VL prend le relais si l’OCR ne fournit aucun identifiant exploitable.

Si Ollama est déjà installé sur l’ordinateur, Docker Compose peut réutiliser ce service et ses modèles :

```powershell
docker build -t maintidoc-app:local .
docker compose -f compose.yaml -f compose.host-ollama.yaml up -d --no-build web api
```

### API et client Telegram

L’API réutilise le parcours Maintenance. Elle expose la recherche texte/photo, le suivi d’un équipement et les actions sur les brouillons. Elle valide le jeton de démonstration avant d’analyser une photo. MCP contrôle ensuite l’accès à l’équipement et vérifie l’approbation du contenu exact avant toute création.

Telegram est un profil facultatif pour un chat privé. Dans le terminal, définir `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` et, si nécessaire, `TELEGRAM_GROUP` (`pompes` par défaut). Lancer ensuite `docker compose --profile telegram up -d telegram`. Avec l’installation Windows, lancer `.\.venv\Scripts\python.exe telegram_bot.py` après l’API. Le client accepte le texte et les photos, affiche les références et présente des boutons **Approuver** et **Annuler** pour le brouillon.

### Scénario à présenter

1. Ouvrir **Maintenance · Corpus V2** avec le jeton pompes. Poser « P100 affiche E17. Quelles interventions ont déjà été faites ? » et ouvrir la source citée.
2. Joindre la capture sans modèle et demander « Que signifie ce code ? ». L’application demande le modèle.
3. Demander « P100 affiche E17. Prépare un ticket. ». Montrer le brouillon, puis approuver le contenu ou l’annuler.
4. Demander « Que signifie E17 sur C200 ? » avec le même jeton. L’accès est refusé.
5. Présenter le tableau des trois modes de recherche. Sur le corpus fictif, l’adaptation améliore le modèle préentraîné. La recherche initiale reste la meilleure sur le jeu de test et demeure le réglage par défaut.

### Recette et mesures

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_maintenance_security test_delivery
.\.venv\Scripts\python.exe verify_delivery.py --report artifacts/maintenance/recette-windows.json
.\.venv\Scripts\python.exe benchmark_delivery.py
docker compose exec api python verify_delivery.py --web http://web:8502 --photo --report artifacts/maintenance/recette-docker.json
```

La recette API est en lecture seule par défaut. L’option `--exercise-ticket` crée un ticket fictif et permet de vérifier l’idempotence dans une pile d’essai. Les tests Telegram simulent les échanges avec l’API du bot. Les mesures sur des photos synthétiques ne se généralisent pas aux photos réelles ou aux requêtes qui demandent une génération par le modèle.

Le benchmark mesure vingt demandes simples sur les deux équipements (douze questions textuelles et huit avec capture), avec contrôle de la cause attendue et de la référence au manuel. Le rapport `artifacts/maintenance/evaluation/latence-e17.json` rassemble les résultats individuels, la médiane, le p95 et les dépassements de 60 secondes. Ce jeu cible l’alarme E17 du corpus fictif.

Résultats observés sous Windows, après la recette de démarrage.

| Modalité | Cas réussis | Médiane | p95 |
| --- | ---: | ---: | ---: |
| Texte | 12/12 | 0,820 s | 0,913 s |
| Photo | 8/8 | 1,821 s | 1,949 s |
| Ensemble | 20/20 | 0,901 s | 1,902 s |

Ces mesures correspondent aux captures et procédures synthétiques E17 avec l’index déjà chargé. Le seuil de 30 secondes du cahier des charges est atteint sur cet échantillon. Le jeu complet d’environ 150 scénarios, les questions nécessitant une génération par le modèle et la validation terrain restent à évaluer.

Pour conserver les trois essais du reranker dans un registre MLflow local, utiliser un environnement distinct :

```powershell
uv venv --python 3.12 artifacts/tracking-venv
uv pip install --python artifacts/tracking-venv/Scripts/python.exe mlflow-skinny==3.18.1 "sqlalchemy>=2,<3" "alembic>=1.14,<2"
.\artifacts\tracking-venv\Scripts\python.exe export_tracking.py
```

Le registre `artifacts/maintenance/evaluation/mlflow.sqlite3` contient les paramètres et métriques de chaque mode. Les fichiers associés sont dans `mlflow-artifacts`. Le rapport présente un pilote sur données fictives. Les essais avec des techniciens, la cible complète du jeu d’évaluation V2 et la mesure de latence au percentile 95 restent nécessaires pour qualifier un usage réel.
