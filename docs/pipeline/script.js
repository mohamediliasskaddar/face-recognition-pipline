/**
 * TrombiAI - Pipeline Visualization Script
 * Vanilla JavaScript - Zero dependencies - Offline & file:// compatible
 */

"use strict";

// Source de vérité dupliquée pour compatibilité stricte file:// (pas d'erreur CORS)
const STAGES_DATA = {
  modes: {
    cluster: {
      id: "cluster",
      title: "Mode Tri (Clustering par Identité)",
      description: "Organisation automatique d'un dossier de photos non triées en dossiers par personne (person_01, person_02, ..., unknown).",
      flow_summary: "Dossier d'images ➔ S01 Ingestion ➔ S02 Détection ➔ S03 Qualité ➔ S04 Alignement ➔ S05 Embedding ➔ S06 Similarité ➔ S07 Clustering ➔ S08 Rattachement ➔ S09 Recadrage ➔ S10 Organisation ➔ Dossiers triés",
      stages: [
        {
          id: "S01",
          name: "Ingestion",
          module: "src/io_utils.py",
          role: "Lire et valider les images du dossier d'entrée ; ignorer les fichiers corrompus.",
          input: "Dossier d'images (jpg, png, bmp, webp)",
          output: "Liste d'images BGR valides (EXIF corrigé) + liste des fichiers ignorés",
          dataTypeInput: "folder",
          dataTypeOutput: "image",
          transitMsg: "Chargement & validation des fichiers du dossier",
          description: "Scanne récursivement le répertoire d'entrée, filtre selon les extensions supportées, charge les images via OpenCV/PIL en appliquant la correction d'orientation EXIF, et isole immédiatement tout fichier non lisible sans interrompre le traitement global.",
          parameters: [
            { name: "valid_extensions", default: "[.jpg, .jpeg, .png, .bmp, .webp]", description: "Formats d'images acceptés" },
            { name: "max_images", default: "None (illimité)", description: "Plafond optionnel du nombre d'images traitées (utile en trace/démo)" }
          ],
          edge_cases: [
            "Fichiers corrompus ou tronqués (ImageReadError)",
            "Orientation EXIF inverse (rotation automatique par exif_transpose)",
            "Images en niveaux de gris ou RGBA (conversion normalisée vers BGR 3 canaux)"
          ],
          asset: null
        },
        {
          id: "S02",
          name: "Détection",
          module: "src/detection.py",
          role: "Localiser tous les visages d'une image avec le modèle SCRFD et extraire les 5 points clés faciaux.",
          input: "Image BGR",
          output: "Liste de visages : boîte (x1,y1,x2,y2), 5 points de repère, score de confiance",
          dataTypeInput: "image",
          dataTypeOutput: "face",
          transitMsg: "Détection des visages & extraction des 5 points clés",
          description: "Applique le détecteur SCRFD (Sample and Computation Redistribution for Efficient Face Detection) issu d'InsightFace. Pour chaque visage détecté, le modèle fournit la boîte englobante ainsi que les coordonnées des yeux, du nez et des commissures des lèvres.",
          parameters: [
            { name: "det_size", default: "(640, 640)", description: "Taille de redimensionnement pour l'inférence de détection" },
            { name: "min_det_score", default: "0.50", description: "Score minimal de confiance de détection pour retenir un visage" }
          ],
          edge_cases: [
            "Aucun visage sur la photo (l'image est ignorée sans erreur)",
            "Photo de groupe avec plus de 10 visages (tous localisés individuellement)",
            "Visages de profil ou partiellement coupés par le bord de l'image"
          ],
          asset: "assets/detection_example.jpg"
        },
        {
          id: "S03",
          name: "Qualité",
          module: "src/quality.py",
          role: "Écarter les visages flous, trop petits ou occultés avant le clustering principal.",
          input: "Visages détectés + image source",
          output: "Visages 'fiables' / 'douteux' avec score (confiance, taille, netteté)",
          dataTypeInput: "face",
          dataTypeOutput: "face",
          transitMsg: "Filtrage qualité (netteté Laplacienne, taille minimale)",
          description: "Calcule la netteté par variance du Laplacien, mesure les dimensions en pixels et pondère un score composite de qualité. Les visages qui ne satisfont pas aux exigences sont étiquetés 'douteux' et mis de côté pour ne pas biaiser la création des clusters.",
          parameters: [
            { name: "min_face_size", default: "40 px", description: "Taille minimale (max(largeur, hauteur)) du visage" },
            { name: "min_sharpness", default: "50.0", description: "Seuil minimal de variance Laplacienne pour la netteté" },
            { name: "quality_threshold", default: "0.35", description: "Score composite combinant confiance, taille et netteté" }
          ],
          edge_cases: [
            "Visage d'arrière-plan très flou (écarté vers les douteux)",
            "Micro-visages sous le seuil de résolution",
            "Éclairage très sombre ou contre-jour violent"
          ],
          asset: null
        },
        {
          id: "S04",
          name: "Alignement",
          module: "src/detection.py (align)",
          role: "Normaliser la pose par transformation affine pour obtenir un visage centré en 112×112.",
          input: "Image + 5 points de repère faciaux",
          output: "Visage normalisé 112×112 (yeux horizontaux, échelle constante)",
          dataTypeInput: "face",
          dataTypeOutput: "face",
          transitMsg: "Recalage affine 2D & redimensionnement standardisé 112×112",
          description: "Estime une matrice de transformation de similarité affine (translation, rotation, mise à l'échelle) recalant les 5 points clés sur un gabarit canonique 2D standard (yeux alignés à l'horizontale, nez et bouche proportionnés).",
          parameters: [
            { name: "target_size", default: "(112, 112)", description: "Résolution requise par le réseau de neurones ArcFace" }
          ],
          edge_cases: [
            "Visage penché à 45° ou plus (redressé automatiquement à l'horizontale)",
            "Déformation d'échelle compensée",
            "Points clés ambigus sur profil prononcé"
          ],
          asset: "assets/alignment_example.png"
        },
        {
          id: "S05",
          name: "Embedding",
          module: "src/embedding.py",
          role: "Projeter chaque visage dans un espace vectoriel 512-d où les visages de la même personne sont proches.",
          input: "Visage aligné 112×112",
          output: "Vecteur 512-d, float32, norme L2 = 1 (options flip et CLAHE)",
          dataTypeInput: "face",
          dataTypeOutput: "vector",
          transitMsg: "Extraction biométrique ArcFace ➔ Vecteur 512-d normalisé",
          description: "Extrait la signature biométrique via le réseau profond ArcFace (ResNet-50 / w600k). Si configuré, applique un rehaussement de contraste local (CLAHE) et effectue une inférence miroir (horizontal flip) moyennée pour maximiser la robustesse de l'identité.",
          parameters: [
            { name: "use_flip", default: "true", description: "Moyenne l'embedding original et celui de l'image miroir (+0.02 ARI)" },
            { name: "use_clahe", default: "true", description: "Égalisation d'histogramme adaptative pour uniformiser l'éclairage" }
          ],
          edge_cases: [
            "Variations drastiques d'exposition ou ombres portées",
            "Changement de coupe de cheveux ou port de lunettes",
            "Expression faciale marquée (sourire, grimace)"
          ],
          asset: null
        },
        {
          "id": "S06",
          name: "Similarité",
          module: "src/matching.py",
          role: "Calculer la matrice de similarité cosinus entre toutes les paires de visages fiables.",
          input: "Matrice N×512 d'embeddings",
          output: "Matrice N×N de similarités cosinus (valeurs entre -1.0 et 1.0)",
          dataTypeInput: "vector",
          dataTypeOutput: "vector",
          transitMsg: "Produit scalaire matriciel X · X^T ➔ Matrice de similarité N×N",
          description: "Puisque tous les vecteurs sont normalisés (norme L2 = 1), la similarité cosinus s'obtient par un simple produit matriciel X · X^T. La distance cosinus est ensuite définie par 1 - similarité.",
          parameters: [
            { name: "metric", default: "cosine", description: "Métrique angulaire invariante à la magnitude" }
          ],
          edge_cases: [
            "Un seul visage dans tout le dossier (matrice 1x1, clustering immédiat)",
            "Cas de sosies ou de jumeaux (similarité élevée)"
          ],
          asset: "assets/similarity_example.png"
        },
        {
          id: "S07",
          name: "Clustering",
          module: "src/clustering.py",
          role: "Regrouper les visages d'une même personne sans connaître le nombre d'identités à l'avance.",
          input: "Embeddings des visages fiables + distance_threshold",
          output: "Label de cluster attribué à chaque visage",
          dataTypeInput: "vector",
          dataTypeOutput: "group",
          transitMsg: "Clustering hiérarchique agglomératif cosinus ➔ Groupes d'identités",
          description: "Applique un clustering hiérarchique agglomératif (AgglomerativeClustering) avec liaison moyenne (average linkage) et métrique cosinus. Les visages se regroupent itérativement jusqu'à atteindre le seuil de coupure de distance.",
          parameters: [
            { name: "distance_threshold", default: "0.60", description: "Seuil de coupure dendrogramme (plus bas = plus de sous-groupes, plus haut = fusions)" },
            { name: "linkage", default: "average", description: "Critère de liaison calculant la distance moyenne inter-groupes" }
          ],
          edge_cases: [
            "Personne n'apparaissant qu'une seule fois (forme un cluster unitaire ou unknown)",
            "Gros écarts d'apparence pour une même personne (ex: maquillage lourd)"
          ],
          asset: "assets/clustering_example.png"
        },
        {
          id: "S08",
          name: "Rattachement / Fusion",
          module: "src/clustering.py",
          role: "Récupérer les visages douteux auprès des clusters proches et fusionner les clusters fragmentés.",
          input: "Visages douteux + centroïdes des clusters existants",
          output: "Labels finaux (-1 = unknown) ; clusters trop proches unifiés",
          dataTypeInput: "group",
          dataTypeOutput: "group",
          transitMsg: "Rattachement aux centroïdes & fusion des sous-clusters proches",
          description: "Calcule le centroïde moyen de chaque identité. Les visages jugés 'douteux' à l'étape S03 sont comparés à chaque centroïde : s'ils sont suffisamment proches (attach_threshold), ils sont récupérés ; sinon, ils sont classés en 'unknown'. Puis, les clusters dont les centroïdes sont quasi-identiques sont fusionnés.",
          parameters: [
            { name: "attach_threshold", default: "0.55", description: "Seuil de similarité cosinus minimale pour rattacher un visage douteux" },
            { name: "merge_threshold", default: "0.75", description: "Similarité entre centroïdes déclenchant la fusion de deux groupes" }
          ],
          edge_cases: [
            "Visage flou n'appartenant à aucune personne identifiée (reste -1 unknown)",
            "Fragmentation d'une personne en 2 groupes suite à un changement d'angle (fusion réussie)"
          ],
          asset: null
        },
        {
          id: "S09",
          name: "Recadrage",
          module: "src/cropping.py",
          role: "Découper chaque visage dans l'image d'origine avec une marge esthétique et un ratio carré.",
          input: "Image source + boîte englobante originale",
          output: "Vignette du visage prête à être rangée (JPG haute qualité)",
          dataTypeInput: "image",
          dataTypeOutput: "image",
          transitMsg: "Découpage carré centré avec marge de confort 25%",
          description: "Agrandit la boîte détectée selon une marge paramétrable (ex: +25%) pour inclure le front, les cheveux et le menton, puis s'assure d'un cadrage carré centré avec gestion sécurisée des bords de l'image.",
          parameters: [
            { name: "crop_margin", default: "0.25 (25%)", description: "Marge de confort ajoutée autour de la boîte détectée" }
          ],
          edge_cases: [
            "Visage situé sur le bord extrême de la photo (clampage des coordonnées)",
            "Visage rectangulaire étiré (cadrage carré centré sans déformation)"
          ],
          asset: "assets/crop_example.jpg"
        },
        {
          id: "S10",
          name: "Organisation",
          module: "src/organizer.py",
          role: "Ranger physiquement les images dans l'arborescence finale person_XX/ triée par taille décroissante.",
          input: "Crops + labels finaux des personnes",
          output: "Dossiers person_01/, person_02/, ..., unknown/ + report.json + planches contact",
          dataTypeInput: "image",
          dataTypeOutput: "folder",
          transitMsg: "Génération des dossiers classés & rapports de synthèse",
          description: "Trie les clusters par nombre décroissant de visages (la personne la plus fréquente devient person_01), copie les vignettes dans les sous-dossiers dédiés, génère des planches contact récapitulatives et écrit le rapport JSON d'exécution.",
          parameters: [
            { name: "output_dir", default: "outputs/...", description: "Répertoire racine de destination" },
            { name: "save_crops", default: "true", description: "Enregistre les vignettes individuelles des visages" }
          ],
          edge_cases: [
            "Dossier de sortie déjà existant (écrasement ou incrémentation propre)",
            "Cluster ne contenant que des visages rejetés (regroupement sous unknown/)"
          ],
          asset: null
        }
      ]
    },
    search: {
      id: "search",
      title: "Mode Recherche (Requête 1-vers-N)",
      description: "Recherche toutes les apparitions d'une personne cible (photo requête) au sein d'une galerie d'images pré-indexée.",
      flow_summary: "Photo requête ➔ S01 Ingestion ➔ S02 Détection ➔ S04 Alignement ➔ S05 Embedding ➔ M0 Index Galerie ➔ M1 Matching Cosinus ➔ M2 Identité & Expansion ➔ Résultats classés",
      stages: [
        {
          id: "S01",
          name: "Ingestion Requête",
          module: "src/io_utils.py",
          role: "Charger et valider la photo de requête soumise par l'utilisateur.",
          input: "Fichier image de requête",
          output: "Image BGR valide",
          dataTypeInput: "image",
          dataTypeOutput: "image",
          transitMsg: "Validation et chargement de l'image requête",
          description: "Vérifie la validité du format, l'intégrité du fichier et applique la correction d'orientation EXIF.",
          parameters: [],
          edge_cases: ["Image requête corrompue", "Orientation inversée"],
          asset: null
        },
        {
          id: "S02",
          name: "Détection Requête",
          module: "src/detection.py",
          role: "Isoler le visage principal dans l'image de requête.",
          input: "Image BGR",
          output: "Boîte englobante et 5 points de repère du visage principal",
          dataTypeInput: "image",
          dataTypeOutput: "face",
          transitMsg: "Détection et sélection du visage principal de la requête",
          description: "Localise les visages présents et sélectionne le visage dominant (le plus grand et le plus central) servant de référence pour la recherche.",
          parameters: [
            { name: "min_det_score", default: "0.50", description: "Confiance minimale" }
          ],
          edge_cases: ["Photo de requête sans visage", "Photo avec plusieurs visages (sélection automatique du visage principal)"],
          asset: null
        },
        {
          id: "S04",
          name: "Alignement Requête",
          module: "src/detection.py (align)",
          role: "Recadrer et normaliser la pose du visage requête en 112×112.",
          input: "Visage requête + 5 points clés",
          output: "Vignette alignée 112×112",
          dataTypeInput: "face",
          dataTypeOutput: "face",
          transitMsg: "Recalage affine canonique 112×112 du visage requête",
          description: "Transformation affine 2D calée sur les 5 points faciaux de référence.",
          parameters: [],
          edge_cases: ["Visage incliné redressé"],
          asset: null
        },
        {
          id: "S05",
          name: "Embedding Requête",
          module: "src/embedding.py",
          role: "Calculer l'empreinte biométrique 512-d du visage recherché.",
          input: "Vignette alignée 112×112",
          output: "Vecteur requête 512-d L2-normalisé",
          dataTypeInput: "face",
          dataTypeOutput: "vector",
          transitMsg: "Extraction biométrique du vecteur 512-d requête",
          description: "Extraction de la signature faciale via ArcFace avec moyenne miroir (flip).",
          parameters: [],
          edge_cases: ["Signature compacte invariante à la luminosité"],
          asset: null
        },
        {
          id: "M0",
          name: "Indexation Galerie",
          module: "src/gallery.py",
          role: "Calculer ou recharger le cache d'embeddings de l'ensemble de la galerie d'images.",
          input: "Dossier galerie ou cache .npz",
          output: "Index des embeddings de chaque visage avec métadonnées associées",
          dataTypeInput: "folder",
          dataTypeOutput: "vector",
          transitMsg: "Chargement de la base d'embeddings de la galerie",
          description: "Pour éviter de recalculer les caractéristiques des milliers d'images à chaque requête, les représentations sont sauvegardées sous forme compressée NPZ. Si le dossier change, le cache est invalidé sélectivement.",
          parameters: [
            { name: "cache_dir", default: "data/cache/", description: "Répertoire des caches pré-calculés" }
          ],
          edge_cases: ["Images ajoutées ou retirées de la galerie (mise à jour incrémentale du cache)"],
          asset: null
        },
        {
          id: "M1",
          name: "Matching Cosinus",
          module: "src/matching.py",
          role: "Comparer le vecteur requête à tous les visages de la galerie et filtrer par seuil.",
          input: "Vecteur requête + index galerie + match_threshold",
          output: "Liste MatchResult classée par score décroissant",
          dataTypeInput: "vector",
          dataTypeOutput: "group",
          transitMsg: "Calcul de similarité cosinus requête vs galerie",
          description: "Effectue le produit scalaire entre la requête et chaque embedding de la galerie. Le score d'une image contenant plusieurs personnes correspond au maximum parmi ses visages détectés.",
          parameters: [
            { name: "match_threshold", default: "0.50", description: "Score cosinus minimal pour considérer une correspondance positive" }
          ],
          edge_cases: ["Galerie sans correspondance (résultat vide propre)", "Multiples visages sur la même photo de galerie"],
          asset: null
        },
        {
          id: "M2",
          name: "Identité & Query Expansion",
          module: "src/identity.py",
          role: "Élargir la recherche en moyennant les meilleurs matches pour retrouver les occurrences difficiles.",
          input: "Résultats M1 + embeddings galerie",
          output: "Liste étendue et réordonnée des images de la même personne",
          dataTypeInput: "group",
          dataTypeOutput: "group",
          transitMsg: "Query expansion ➔ Découverte des occurrences difficiles",
          description: "Implémente la technique de 'Query Expansion' (moyenne pondérée du vecteur requête avec les K meilleurs résultats à forte confiance), permettant de repêcher les photos de la même personne prises sous des angles plus difficiles.",
          parameters: [
            { name: "expansion_top_k", default: "3", description: "Nombre de correspondances certaines intégrées dans le pseudo-centroïde" }
          ],
          edge_cases: ["Faux positif entraînant une dérive de l'expansion (protégé par un seuil strict)"],
          asset: null
        }
      ]
    }
  },
  data_types: {
    folder: { label: "Dossier", icon: "📁", badgeClass: "folder" },
    image: { label: "Image", icon: "🖼️", badgeClass: "image" },
    face: { label: "Visage", icon: "👤", badgeClass: "face" },
    vector: { label: "Vecteur 512-d", icon: "🔢", badgeClass: "vector" },
    group: { label: "Groupe", icon: "👥", badgeClass: "group" }
  }
};

// État global de l'application
const state = {
  currentMode: "cluster",
  activeStageIndex: null,
  isPlaying: false,
  timerId: null,
  playbackSpeed: 1.0,
  baseIntervalMs: 1800
};

// Initialisation au chargement du DOM
document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  setupTabs();
  setupControls();
  setupDrawer();
  setupStoryLinks();
  renderPipeline(state.currentMode);
});

/* ==========================================================================
   Thème Sombre / Clair
   ========================================================================== */

function initTheme() {
  const saved = localStorage.getItem("trombiai_theme");
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  if (saved === "dark" || (!saved && prefersDark)) {
    document.body.classList.add("dark-mode");
    updateThemeButton(true);
  } else {
    document.body.classList.remove("dark-mode");
    updateThemeButton(false);
  }

  const themeBtn = document.getElementById("theme-toggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const isDark = document.body.classList.toggle("dark-mode");
      localStorage.setItem("trombiai_theme", isDark ? "dark" : "light");
      updateThemeButton(isDark);
    });
  }
}

function updateThemeButton(isDark) {
  const btn = document.getElementById("theme-toggle");
  if (!btn) return;
  btn.innerHTML = isDark
    ? `<span>☀️ Mode Clair</span>`
    : `<span>🌙 Mode Sombre</span>`;
}

/* ==========================================================================
   Gestion des Onglets
   ========================================================================== */

function setupTabs() {
  const tabButtons = document.querySelectorAll(".tab-btn");
  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.mode;
      if (mode === state.currentMode) return;

      tabButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");

      pauseAnimation();
      resetAnimation();
      state.currentMode = mode;
      renderPipeline(mode);
    });
  });
}

/* ==========================================================================
   Rendu des Cartes du Pipeline
   ========================================================================== */

function renderPipeline(mode) {
  const modeData = STAGES_DATA.modes[mode];
  if (!modeData) return;

  // Mise à jour du résumé
  const summaryEl = document.getElementById("flow-summary");
  if (summaryEl) {
    summaryEl.innerHTML = `<strong>Flux :</strong> ${escapeHtml(modeData.flow_summary)}`;
  }

  const grid = document.getElementById("pipeline-grid");
  if (!grid) return;
  grid.innerHTML = "";

  modeData.stages.forEach((stage, index) => {
    const card = document.createElement("div");
    card.className = "stage-card";
    card.id = `card-${stage.id}`;
    card.setAttribute("role", "button");
    card.setAttribute("tabindex", "0");
    card.setAttribute("aria-label", `Étape ${stage.id} ${stage.name}`);

    const inType = STAGES_DATA.data_types[stage.dataTypeInput] || { icon: "📦", label: stage.dataTypeInput };
    const outType = STAGES_DATA.data_types[stage.dataTypeOutput] || { icon: "📦", label: stage.dataTypeOutput };

    card.innerHTML = `
      <div class="card-header">
        <span class="stage-id-badge">${stage.id}</span>
        <span class="module-tag">${escapeHtml(stage.module)}</span>
      </div>
      <h4 class="card-title">${escapeHtml(stage.name)}</h4>
      <div class="io-badges-row">
        <div class="io-pill in">
          <span class="io-label">Entrée</span>
          <span class="io-value">${inType.icon} ${escapeHtml(stage.input)}</span>
        </div>
        <div class="io-pill out">
          <span class="io-label">Sortie</span>
          <span class="io-value">${outType.icon} ${escapeHtml(stage.output)}</span>
        </div>
      </div>
      <p class="card-role">${escapeHtml(stage.role)}</p>
      <div class="card-footer">
        <span>Détails & Paramètres</span>
        <span class="hint-arrow">➔</span>
      </div>
    `;

    // Clic & Accessibilité Clavier
    card.addEventListener("click", () => openDrawer(stage));
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openDrawer(stage);
      }
    });

    grid.appendChild(card);
  });

  updateStatusPill("Prêt", "Cliquez sur une étape ou lancez l'animation séquentielle.", false);
}

/* ==========================================================================
   Contrôle de l'Animation du Flux
   ========================================================================== */

function setupControls() {
  const btnPlay = document.getElementById("btn-play");
  const btnPrev = document.getElementById("btn-prev");
  const btnNext = document.getElementById("btn-next");
  const btnReset = document.getElementById("btn-reset");
  const speedSelect = document.getElementById("speed-select");

  if (btnPlay) {
    btnPlay.addEventListener("click", () => {
      if (state.isPlaying) {
        pauseAnimation();
      } else {
        startAnimation();
      }
    });
  }

  if (btnPrev) {
    btnPrev.addEventListener("click", () => {
      pauseAnimation();
      stepBackward();
    });
  }

  if (btnNext) {
    btnNext.addEventListener("click", () => {
      pauseAnimation();
      stepForward();
    });
  }

  if (btnReset) {
    btnReset.addEventListener("click", () => {
      pauseAnimation();
      resetAnimation();
    });
  }

  if (speedSelect) {
    speedSelect.addEventListener("change", (e) => {
      state.playbackSpeed = parseFloat(e.target.value) || 1.0;
      if (state.isPlaying) {
        pauseAnimation();
        startAnimation();
      }
    });
  }
}

function startAnimation() {
  const stages = STAGES_DATA.modes[state.currentMode].stages;
  if (!stages.length) return;

  state.isPlaying = true;
  updatePlayButton(true);

  if (state.activeStageIndex === null || state.activeStageIndex >= stages.length - 1) {
    state.activeStageIndex = 0;
  }

  highlightStage(state.activeStageIndex);

  scheduleNextStep();
}

function scheduleNextStep() {
  clearTimeout(state.timerId);
  if (!state.isPlaying) return;

  const interval = state.baseIntervalMs / state.playbackSpeed;
  state.timerId = setTimeout(() => {
    const stages = STAGES_DATA.modes[state.currentMode].stages;
    if (state.activeStageIndex < stages.length - 1) {
      state.activeStageIndex++;
      highlightStage(state.activeStageIndex);
      scheduleNextStep();
    } else {
      // Fin de parcours
      pauseAnimation();
      updateStatusPill("Terminé", "Flux exécuté de bout en bout avec succès.", false);
    }
  }, interval);
}

function pauseAnimation() {
  state.isPlaying = false;
  clearTimeout(state.timerId);
  updatePlayButton(false);
  const stages = STAGES_DATA.modes[state.currentMode].stages;
  if (state.activeStageIndex !== null && stages[state.activeStageIndex]) {
    const s = stages[state.activeStageIndex];
    updateStatusPill(s.id, `En pause sur ${s.name}`, false);
  }
}

function resetAnimation() {
  state.isPlaying = false;
  clearTimeout(state.timerId);
  state.activeStageIndex = null;
  updatePlayButton(false);

  const cards = document.querySelectorAll(".stage-card");
  cards.forEach((card) => {
    card.classList.remove("active-stage", "passed-stage");
  });

  updateStatusPill("Prêt", "Sélectionnez une étape ou lancez l'animation.", false);
}

function stepForward() {
  const stages = STAGES_DATA.modes[state.currentMode].stages;
  if (state.activeStageIndex === null || state.activeStageIndex >= stages.length - 1) {
    state.activeStageIndex = 0;
  } else {
    state.activeStageIndex++;
  }
  highlightStage(state.activeStageIndex);
}

function stepBackward() {
  const stages = STAGES_DATA.modes[state.currentMode].stages;
  if (state.activeStageIndex === null || state.activeStageIndex <= 0) {
    state.activeStageIndex = stages.length - 1;
  } else {
    state.activeStageIndex--;
  }
  highlightStage(state.activeStageIndex);
}

function highlightStage(index) {
  const stages = STAGES_DATA.modes[state.currentMode].stages;
  const stage = stages[index];
  if (!stage) return;

  const cards = document.querySelectorAll(".stage-card");
  cards.forEach((card, idx) => {
    card.classList.remove("active-stage");
    if (idx < index) {
      card.classList.add("passed-stage");
    } else {
      card.classList.remove("passed-stage");
    }
  });

  const activeCard = document.getElementById(`card-${stage.id}`);
  if (activeCard) {
    activeCard.classList.add("active-stage");
    activeCard.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "nearest" });
  }

  const transitText = stage.transitMsg || `${stage.name} en cours`;
  updateStatusPill(stage.id, `${stage.name} : ${transitText}`, true);
}

function updatePlayButton(isPlaying) {
  const btn = document.getElementById("btn-play");
  if (!btn) return;
  btn.innerHTML = isPlaying
    ? `<span>⏸ Mettre en pause</span>`
    : `<span>▶ Lancer l'animation</span>`;
}

function updateStatusPill(badge, message, isRunning) {
  const badgeEl = document.getElementById("status-badge");
  const msgEl = document.getElementById("status-message");
  const dotEl = document.getElementById("status-pulse-dot");

  if (badgeEl) badgeEl.textContent = badge;
  if (msgEl) msgEl.textContent = message;
  if (dotEl) {
    if (isRunning) {
      dotEl.classList.add("running");
    } else {
      dotEl.classList.remove("running");
    }
  }
}

/* ==========================================================================
   Panneau de Détails (Drawer)
   ========================================================================== */

function setupDrawer() {
  const backdrop = document.getElementById("drawer-backdrop");
  const closeBtn = document.getElementById("drawer-close");

  if (closeBtn) {
    closeBtn.addEventListener("click", closeDrawer);
  }

  if (backdrop) {
    backdrop.addEventListener("click", (e) => {
      if (e.target === backdrop) {
        closeDrawer();
      }
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeDrawer();
    }
  });
}

function openDrawer(stage) {
  const backdrop = document.getElementById("drawer-backdrop");
  const title = document.getElementById("drawer-title");
  const subtitle = document.getElementById("drawer-subtitle");
  const body = document.getElementById("drawer-body");

  if (!backdrop || !title || !body) return;

  title.innerHTML = `<span class="stage-id-badge">${stage.id}</span> ${escapeHtml(stage.name)}`;
  subtitle.textContent = `Module : ${stage.module}`;

  // Paramètres table HTML
  let paramsHtml = "";
  if (stage.parameters && stage.parameters.length > 0) {
    paramsHtml = `
      <div class="section-box">
        <h5 class="section-title">⚙️ Paramètres Clés (configs/config.yaml)</h5>
        <table class="param-table">
          <thead>
            <tr>
              <th>Paramètre</th>
              <th>Défaut</th>
              <th>Effet</th>
            </tr>
          </thead>
          <tbody>
            ${stage.parameters.map((p) => `
              <tr>
                <td class="param-name">${escapeHtml(p.name)}</td>
                <td class="param-def">${escapeHtml(p.default)}</td>
                <td>${escapeHtml(p.description)}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    `;
  }

  // Cas limites list HTML
  let edgeCasesHtml = "";
  if (stage.edge_cases && stage.edge_cases.length > 0) {
    edgeCasesHtml = `
      <div class="section-box">
        <h5 class="section-title">🛡️ Robustesse & Cas Limites</h5>
        <ul class="edge-cases-list">
          ${stage.edge_cases.map((ec) => `<li>${escapeHtml(ec)}</li>`).join("")}
        </ul>
      </div>
    `;
  }

  // Asset visual preview
  let assetHtml = "";
  if (stage.asset) {
    assetHtml = `
      <div class="section-box">
        <h5 class="section-title">👁️ Exemple de Donnée Réelle (Trace V4)</h5>
        <div class="asset-preview-container">
          <img src="${escapeHtml(stage.asset)}" alt="Aperçu ${stage.id}" class="asset-preview-img" onerror="this.style.display='none'">
          <div class="asset-caption">Artefact généré par le pipeline (${escapeHtml(stage.asset)})</div>
        </div>
      </div>
    `;
  }

  body.innerHTML = `
    <div class="section-box">
      <h5 class="section-title">🎯 Rôle dans l'Architecture</h5>
      <p class="section-text">${escapeHtml(stage.role)}</p>
    </div>

    <div class="section-box">
      <h5 class="section-title">🔄 Entrées & Sorties</h5>
      <div class="io-badges-row">
        <div class="io-pill in">
          <span class="io-label">Entrée</span>
          <span class="io-value"><strong>${escapeHtml(stage.input)}</strong></span>
        </div>
        <div class="io-pill out">
          <span class="io-label">Sortie</span>
          <span class="io-value"><strong>${escapeHtml(stage.output)}</strong></span>
        </div>
      </div>
    </div>

    <div class="section-box">
      <h5 class="section-title">🧠 Fonctionnement Détaillé</h5>
      <p class="section-text">${escapeHtml(stage.description)}</p>
    </div>

    ${paramsHtml}
    ${edgeCasesHtml}
    ${assetHtml}
  `;

  backdrop.classList.add("open");
  backdrop.setAttribute("aria-hidden", "false");
}

function closeDrawer() {
  const backdrop = document.getElementById("drawer-backdrop");
  if (backdrop) {
    backdrop.classList.remove("open");
    backdrop.setAttribute("aria-hidden", "true");
  }
}

/* ==========================================================================
   Liens Interactifs du Récit Oral
   ========================================================================== */

function setupStoryLinks() {
  const links = document.querySelectorAll(".stage-ref");
  links.forEach((link) => {
    link.addEventListener("click", () => {
      const stageId = link.dataset.stage;
      const stages = STAGES_DATA.modes[state.currentMode].stages;
      const stageIndex = stages.findIndex((s) => s.id === stageId);
      if (stageIndex !== -1) {
        pauseAnimation();
        state.activeStageIndex = stageIndex;
        highlightStage(stageIndex);
        openDrawer(stages[stageIndex]);
      }
    });
  });
}

/* ==========================================================================
   Utilitaires
   ========================================================================== */

function escapeHtml(str) {
  if (typeof str !== "string") return "";
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}
