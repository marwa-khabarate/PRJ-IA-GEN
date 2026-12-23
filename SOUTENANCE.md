# Préparation de la soutenance

## Démonstration

1. Ouvrir MaintiDoc et choisir **PDF · Partie I**. Importer un PDF autorisé, interroger un passage ou une figure et ouvrir la source.
2. Choisir **Maintenance · Corpus V2**, renseigner le jeton du groupe pompes et envoyer la capture P100.
3. Demander « Que signifie ce code ? Consulte l’historique et prépare un ticket. » Afficher la trajectoire LangGraph et les citations. Vérifier le brouillon, puis approuver.
4. Interroger le compresseur C200 avec le même jeton. Montrer le refus d’accès.
5. Dans **Bibliothèque technique**, filtrer les PDF et ouvrir un original. Tester une figure avec CLIP et consulter le journal d’audit.
6. Dans **Évaluation et annotations**, présenter les résultats du reranker, les latences et la relecture des paires. Expliquer le caractère fictif du corpus et les validations restantes.

## Questions et réponses

**Qu’est-ce que PyTorch ?** Une bibliothèque de calcul tensoriel différentiable utilisée pour entraîner des réseaux de neurones. Dans le script LoRA, la rétropropagation calcule les gradients de la perte et AdamW ajuste les paramètres entraînables.

**Qu’est-ce qu’un Transformer ?** Une architecture qui traite les séquences grâce à l’attention, aux transformations feed-forward, aux normalisations et connexions résiduelles. L’attention calcule des pondérations à partir de requêtes, clés et valeurs.

**Quelle est la différence entre BERT et GPT ?** BERT est un encodeur bidirectionnel adapté à la représentation de textes. GPT est un décodeur autorégressif qui prédit le prochain token. Les embeddings, rerankers et modèles de génération exploitent ces propriétés selon leur rôle.

**Qu’est-ce qu’un embedding ?** Une représentation numérique vectorielle. Une distance cosinus permet de comparer les vecteurs d’une question et des passages indexés. MiniLM produit les embeddings textuels actuels, et BGE-M3 est un encodeur multilingue disponible dans un profil alternatif.

**Comment fonctionne CLIP ?** Un encodeur de texte et un encodeur d’image projettent les entrées dans le même espace vectoriel. La recherche texte-image compare un vecteur textuel aux vecteurs des figures. La recherche image-image compare un vecteur de photo aux figures indexées.

**Qu’est-ce qu’un VLM ?** Un modèle vision-langage accepte du texte et une image et génère une réponse textuelle. MaintiDoc utilise Qwen Vision pour les descriptions et en recours lorsque l’OCR ne fournit aucun identifiant exploitable.

**Quelle est la différence entre RAG direct et RAG agentique ?** Le RAG direct effectue la récupération puis la génération. Un workflow agentique peut adapter la trajectoire selon la demande, consulter un outil, demander une clarification et soumettre une action à approbation.

**Pourquoi un reranker ?** Il reclassifie un ensemble de passages récupérés. Un cross-encoder lit ensemble la question et le passage et évalue leur pertinence. Les résultats du pilote MaintiDoc donnent un point de comparaison mesuré.

**Qu’est-ce que le fine-tuning LoRA ?** On gèle les poids du modèle de base et on apprend deux petites matrices de faible rang, dont le produit ajuste certaines projections. PEFT a permis d’entraîner un adaptateur du reranker avec une époque sur CPU. Les résultats mesurés sur les paires synthétiques montrent un nDCG@5 passé de 0,831 à 0,873. La validation humaine des annotations métier reste à compléter.

**Quelle est la différence entre LangChain et LangGraph ?** LangChain fournit les composants d’appel de modèles, de prompting et d’outils. LangGraph organise ces composants en un graphe d’état avec branchements et étapes d’exécution.

**Qu’est-ce que MCP ?** Le Model Context Protocol standardise la communication entre applications d’IA et serveurs d’outils. MaintiDoc utilise Streamable HTTP et expose notamment la consultation d’historique et la création de tickets.

**Comment empêcher un ticket non approuvé ?** Le serveur enregistre le brouillon avec son propriétaire et son contenu, puis exige une approbation explicite portant sur ce contenu. Une transaction SQLite associe une seule création à un brouillon. Les événements sont journalisés.

**Comment mesurer la recherche ?** Recall@5 mesure la part des éléments pertinents retrouvés dans les cinq premiers résultats. nDCG@5 privilégie les résultats pertinents placés en haut. MRR@10 mesure l’inverse du rang du premier résultat pertinent.

**Quelles sont les limites du projet ?** Le corpus actuel est fictif, les conclusions valent pour les scénarios mesurés et l’assistant est une aide documentaire. Les réponses doivent être contrôlées par un technicien habilité. Le déploiement complet et le test Telegram réel nécessitent un environnement adapté et des identifiants autorisés.
