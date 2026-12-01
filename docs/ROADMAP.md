# Roadmap d'implémentation

> **Mode d'emploi** : Avancer **étape par étape**. Chaque étape décrit l'objectif technique, les tâches à réaliser, les fichiers concernés et le critère de validation (« Definition of Done »). Ne passer à l'étape suivante que lorsque l'étape en cours est validée.

## Suivi global

* [x] Étape 0 – Initialisation du projet
* [x] Étape 1 – Préparation et exploration des données
* [x] Étape 2 – Détection des visages
* [x] Étape 3 – Alignement des visages
* [x] Étape 4 – Extraction des embeddings
* [x] Étape 5 – Indexation de la galerie (+ cache)
* [x] Étape 6 – Comparaison et recherche
* [x] Étape 7 – Identification exhaustive (doublons d'identité)
* [x] Étape 8 – Pipeline bout en bout et CLI
* [x] Étape 9 – Visualisation et export des résultats
* [x] Étape 10 – Évaluation et calibration du seuil
* [x] Étape 11 – Tests et robustesse
* [x] Étape 12 – Interface Streamlit (bonus)
* [x] Étape 13 – Rapport final et livrables

---

## Étape 0 – Initialisation du projet

**Objectif** : Mettre en place une structure de projet propre et un environnement de développement fonctionnel.

**Tâches**

1. Créer l'arborescence des dossiers et fichiers vides (avec docstrings) telle que décrite dans `docs/ARCHITECTURE.md`.
2. Créer l'environnement virtuel (`venv`) et installer les dépendances listées dans `requirements.txt`.
3. Configurer le fichier `.gitignore` pour exclure `.venv/`, `data/cache/`, `outputs/`, `__pycache__/` et `*.onnx`.
4. Initialiser le dépôt Git et effectuer le premier commit.
5. Créer le fichier de paramètres `configs/config.yaml` ainsi que `src/config.py` pour charger la configuration YAML dans des dataclasses typées.

**Fichiers** : `requirements.txt`, `.gitignore`, `pyproject.toml`, `configs/config.yaml`, `src/config.py`, tous les `__init__.py`.

**Critère de validation** : `python -c "from src.config import load_config; print(load_config())"` affiche correctement la configuration chargée.

---

## Étape 1 – Préparation et exploration des données

**Objectif** : Constituer le jeu de données, explorer la galerie et créer la vérité terrain.

**Tâches**

1. Placer environ 30 images dans `data/gallery/` et l'image requête dans `data/query/`.
2. Implémenter `src/io_utils.py` avec les fonctions :
* `list_images(folder)` : liste les images (`jpg`, `jpeg`, `png`, `bmp`, `webp`) par ordre alphabétique.
* `read_image(path)` : lit l'image en BGR en corrigeant l'orientation EXIF et lève une erreur explicite si le fichier est illisible.
* `save_image` : sauvegarde une image sur le disque.


3. Créer le notebook `01_exploration_data.ipynb` pour afficher la galerie en mosaïque, analyser les résolutions et estimer le nombre de visages.
4. Créer manuellement le fichier d'annotations `data/labels.csv` au format `filename,person_id` (une ligne par image ; utiliser `;` ou plusieurs lignes si plusieurs personnes apparaissent sur une même photo).

**Fichiers** : `src/io_utils.py`, `notebooks/01_exploration_data.ipynb`, `data/labels.csv`.

**Critère de validation** : La mosaïque de la galerie s'affiche dans le notebook et `labels.csv` couvre l'ensemble des images.

---

## Étape 2 – Détection des visages

**Objectif** : Localiser l'ensemble des visages présents sur une image et extraire leurs points clés.

**Tâches**

1. Définir les structures de données `FaceRecord` et `MatchResult` dans `src/types.py`.
2. Implémenter la classe `FaceDetector` dans `src/detection.py` en utilisant InsightFace (`FaceAnalysis`, pack `buffalo_l`, `det_size=(640, 640)`).
3. Filtrer les détections selon les paramètres `min_det_score` et `min_face_size` définis dans la configuration, et les trier par aire décroissante.
4. Implémenter `select_main_face(faces)` pour identifier le visage principal (critère : aire × score de confiance).
5. Utiliser le notebook `02_detection_alignement.ipynb` pour visualiser les boîtes englobantes et les 5 landmarks faciaux sur un échantillon d'images.

**Fichiers** : `src/types.py`, `src/detection.py`, `notebooks/02_detection_alignement.ipynb`.

**Critère de validation** : Taux de détection correct supérieur ou égal à 90 % sur les images de la galerie (vérifié visuellement).

---

## Étape 3 – Alignement des visages

**Objectif** : Normaliser la pose, l'échelle et la rotation de chaque visage détecté sous forme de recadrage standardisé (`112×112`).

**Tâches**

1. Ajouter la méthode `FaceDetector.align(img, landmarks)` utilisant `insightface.utils.face_align.norm_crop(img, landmark=kps, image_size=112)` pour produire un crop de dimension `(112, 112, 3)`.
2. Comparer visuellement les visages avant et après alignement dans le notebook `02_detection_alignement.ipynb`.
3. *(Option pédagogique)* Réimplémenter l'alignement via `cv2.estimateAffinePartial2D` afin d'illustrer la transformation de similarité.

**Fichiers** : `src/detection.py`, `notebooks/02_detection_alignement.ipynb`.

**Critère de validation** : Une grille de visages alignés (yeux à l'horizontale, échelle uniforme) est générée dans le notebook et les dimensions `(112, 112, 3)` sont validées.

---

## Étape 4 – Extraction des embeddings

**Objectif** : Projeter chaque visage aligné dans un espace vectoriel de 512 dimensions normalisé.

**Tâches**

1. Définir l'interface abstraite `FaceEmbedder(ABC)` avec la méthode `embed(aligned) -> np.ndarray` dans `src/embedding.py`.
2. Implémenter `InsightFaceEmbedder` (modèle ArcFace via `face.normed_embedding` ou inférence directe sur le crop aligné) produisant des vecteurs `float32` normalisés L2.
3. Vérifier que la dimension de sortie est `(512,)` et que la norme L2 est égale à 1.
4. *(Bonus)* Implémenter `FacenetEmbedder` avec `facenet-pytorch` afin de permettre une comparaison entre modèles.

**Fichiers** : `src/embedding.py`.

**Critère de validation** : La similarité cosinus entre deux photos d'une même personne est nettement supérieure à celle entre deux personnes différentes (vérifié sur 3 à 4 paires).

---

## Étape 5 – Indexation de la galerie (+ cache)

**Objectif** : Extraire et stocker les embeddings de toute la galerie en une seule passe avec mise en cache.

**Tâches**

1. Implémenter `build_gallery_index(folder, detector, embedder) -> list[FaceRecord]` dans `src/gallery.py` pour indexer tous les visages de chaque image.
2. Ajouter les fonctions `save_cache` et `load_cache` pour sauvegarder les embeddings dans `data/cache/embeddings.npz` avec leurs métadonnées (chemins, boîtes englobantes) et un hash du contenu du dossier pour invalider automatiquement le cache si les fichiers changent.
3. Journaliser (logger) les images ne contenant aucun visage détecté.
4. Intégrer une barre de progression avec `tqdm`.

**Fichiers** : `src/gallery.py`.

**Critère de validation** : La seconde exécution de l'indexation est quasi instantanée grâce au rechargement automatique du cache valide.

---

## Étape 6 – Comparaison et recherche

**Objectif** : Calculer la similarité entre le visage requête et l'ensemble des visages indexés dans la galerie.

**Tâches**

1. Implémenter dans `src/matching.py` le calcul vectorisé `cosine_similarity_matrix` (produit matriciel NumPy) ainsi que `match_images(query_emb, records, threshold)`.
2. Agréger les scores **par image** : attribuer à chaque image de la galerie le score maximal obtenu parmi ses différents visages.
3. Filtrer les résultats selon le seuil défini, trier par score décroissant et retourner une liste de `MatchResult`.
4. Afficher le top-10 des correspondances avec leurs scores dans un notebook.

**Fichiers** : `src/matching.py`.

**Critère de validation** : Les tests unitaires sur des embeddings synthétiques passent et le top-10 affiché est visuellement cohérent.

---

## Étape 7 – Identification exhaustive (doublons d'identité)

**Objectif** : Retrouver **toutes** les occurrences d'une personne dans la galerie, y compris les photos difficiles (profil, lunettes, changement d'éclairage).

**Tâches**

1. Implémenter **l'expansion de requête (`expand_query`)** dans `src/identity.py` : sélectionner les `k` meilleures correspondances très fiables (`score > seuil + marge`), moyenner leurs embeddings avec celui de la requête, renormaliser le vecteur résultant et relancer la recherche.
2. Implémenter **le clustering de la galerie (`cluster_gallery`)** via `AgglomerativeClustering(metric="cosine", linkage="average", distance_threshold=0.6, n_clusters=None)` pour récupérer toutes les images appartenant au même cluster que la requête.
3. Créer `resolve_identity(...)` pour combiner et activer indépendamment ces stratégies selon les paramètres de `config.yaml`.
4. Comparer les performances des 3 approches (seuil simple, + expansion, + clustering) sur le jeu de données étiqueté.

**Fichiers** : `src/identity.py`.

**Critère de validation** : Le rappel augmente (ou reste stable) avec l'expansion de requête sans dégrader significativement la précision.

---

## Étape 8 – Pipeline bout en bout et CLI

**Objectif** : Exécuter l'ensemble du processus de recherche via une commande unique en terminal.

**Tâches**

1. Implémenter la fonction orchestratrice `run(query_path, gallery_dir, output_dir, cfg)` dans `src/pipeline.py`.
2. Créer l'interface en ligne de commande dans `src/main.py` avec `argparse` supportant les options : `--query`, `--gallery`, `--output`, `--threshold`, `--face-index`, `--backend` et `--no-cache`.
3. Gérer proprement les cas limites (aucun visage dans la requête, plusieurs visages dans la requête, galerie vide, aucune correspondance trouvée) avec des logs clairs via `loguru` et un code de sortie non nul en cas d'erreur critique.

**Fichiers** : `src/pipeline.py`, `src/main.py`.

**Critère de validation** : L'exécution de `python -m src.main --query data/query/person.jpg --gallery data/gallery --output outputs/` génère bien le dossier `outputs/matches/` et le fichier `report.json`.

---

## Étape 9 – Visualisation et export des résultats

**Objectif** : Générer des supports visuels clairs et exporter les résultats de la recherche.

**Tâches**

1. Implémenter dans `src/visualization.py` (via Matplotlib/OpenCV) :
* `draw_faces(img, records)` : dessine les boîtes englobantes et les scores sur l'image.
* `make_result_grid(query, matches)` : génère une grille comparative affichant la requête et les résultats triés avec leurs scores.
* `plot_similarity_heatmap(records)` : trace la matrice de similarité galerie × galerie.


2. Intégrer l'export complet dans le pipeline : copie des images correspondantes dans `outputs/matches/`, sauvegarde des versions annotées dans `outputs/annotated/`, export de la grille `result_grid.png` et du rapport structuré `report.json`.

**Fichiers** : `src/visualization.py`, `src/pipeline.py`.

**Critère de validation** : La grille des résultats est lisible et tous les fichiers attendus sont générés dans `outputs/`.

---

## Étape 10 – Évaluation et calibration du seuil

**Objectif** : Mesurer objectivement les performances du système et déterminer le seuil de décision optimal.

**Tâches**

1. Implémenter `src/evaluation.py` pour lire `labels.csv` et calculer la précision, le rappel et le score F1 pour une requête donnée.
2. Évaluer le système sur **plusieurs requêtes** (une par identité présente dans la galerie) afin d'obtenir des métriques moyennes fiables.
3. Implémenter `sweep_threshold` pour tracer l'évolution des courbes Précision / Rappel / F1 sur une plage de seuils de `0.2` à `0.7`.
4. Calculer la courbe ROC et le taux d'erreur égal (EER) sur toutes les paires d'images (même personne vs personnes différentes).
5. Créer le notebook `03_analyse_seuils.ipynb` pour visualiser ces courbes et analyser qualitativement les erreurs (faux positifs et faux négatifs).

**Fichiers** : `src/evaluation.py`, `notebooks/03_analyse_seuils.ipynb`, `configs/config.yaml`.

**Critère de validation** : Le seuil optimal est identifié, renseigné dans `config.yaml`, et un tableau comparatif des variantes est produit.

---

## Étape 11 – Tests et robustesse

**Objectif** : Garantir la fiabilité du code et la bonne gestion des erreurs.

**Tâches**

1. Rédiger une suite de tests unitaires et d'intégration avec `pytest` couvrant : la détection (dimensions), l'extraction d'embeddings (norme L2), le matching (tri et seuillage) et le pipeline complet sur un jeu réduit (`tests/fixtures/`).
2. Tester explicitement les cas limites : image sans visage, fichier image corrompu, dossier galerie vide et image requête contenant plusieurs visages.
3. Vérifier le formatage, la qualité du code et le typage des signatures publiques avec `ruff check` et `black`.

**Fichiers** : `tests/`, `tests/fixtures/`.

**Critère de validation** : La commande `pytest -q` s'exécute sans aucune erreur.

---

## Étape 12 – Interface Streamlit (bonus)

**Objectif** : Proposer une interface web interactive pour tester le moteur de recherche faciale.

**Tâches**

1. Développer `app/streamlit_app.py` connecté à `pipeline.run`, intégrant :
* Le téléversement d'une image requête.
* La sélection du dossier galerie et un curseur pour ajuster dynamiquement le seuil de similarité.
* Un bouton « Rechercher ».


2. Afficher l'image requête, la grille des résultats avec leurs scores de confiance, ainsi qu'un bouton permettant de télécharger l'ensemble des correspondances sous forme d'archive ZIP.

**Fichiers** : `app/streamlit_app.py`.

**Critère de validation** : L'application démarre avec `streamlit run app/streamlit_app.py` et permet d'effectuer une recherche complète depuis le navigateur.

---

## Étape 13 – Rapport final et livrables

**Objectif** : Documenter l'architecture, la méthodologie et les résultats expérimentaux du projet.

**Plan du rapport (`reports/rapport.md`)**

1. Contexte et objectifs
2. Architecture du pipeline (schéma)
3. Choix des modèles et justification (détection, alignement, embedding)
4. Mesure de similarité, seuil et gestion des doublons d'identité
5. Résultats : tableaux P/R/F1, courbe ROC, exemples de succès et d'échecs
6. Comparaison des backends et variantes (InsightFace vs FaceNet, avec/sans expansion de requête)
7. Limites (pose, éclairage, occlusions, biais démographiques) et perspectives d'amélioration
8. Considérations éthiques (vie privée, cadre d'usage des données biométriques)

**Livrables finaux**

* Code source propre, testé et documenté
* Fichier `README.md` à jour (installation et utilisation)
* Notebooks d'exploration et d'analyse des seuils
* Rapport technique complet et démonstration fonctionnelle (CLI ou Streamlit)