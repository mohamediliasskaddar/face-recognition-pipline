# TrombiAI — Automatic Face Sorting & Identity Clustering Platform

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Face Recognition](https://img.shields.io/badge/Face%20Recognition-InsightFace%20%7C%20ArcFace-E91E63)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-ONNX%20Runtime-005CED?logo=onnx&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-F7931E?logo=scikitlearn&logoColor=white)
![Data](https://img.shields.io/badge/Data-NumPy%20%7C%20Matplotlib-150458)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-Pytest-0A9EDC?logo=pytest&logoColor=white)
![Code Quality](https://img.shields.io/badge/Code%20Quality-Ruff%20%7C%20Black-000000)
![Privacy](https://img.shields.io/badge/Privacy-100%25%20Local%20Processing-2E7D32)

<p align="center">
  <img src="app/public/banner.png" alt="TrombiAI banner" width="100%">
</p>

---

## Overview

**TrombiAI** reads a folder of photos, **detects and crops every face**, then **groups them into one sub-folder per person** — automatically, without knowing in advance how many people are in the dataset.

**Problem solved** — Sorting thousands of event, class or archive photos by person is slow and error-prone when done by hand.

**Technical value**
- End-to-end computer vision pipeline: detection → alignment → embeddings → unsupervised clustering → export.
- Built on state-of-the-art pre-trained models (**SCRFD** + **ArcFace**) with a custom decision layer for robustness.
- Handles **pose, lighting, expression and occlusion** variations through quality filtering, mirror-averaged embeddings, CLAHE, centroid re-attachment and cluster merging.
- Objectively evaluated with clustering metrics (**Purity, ARI, NMI, B-cubed**).

**Business value** — Turns an unstructured photo dump into an organised, searchable gallery (photo libraries, school and event trombinoscopes, archive digitisation), entirely on the user's machine, with no cloud upload of biometric data.

---

## Visual Showcase

### Dashboard Preview

![TrombiAI dashboard](docs/dahsboard.png)

### Pipeline Architecture

```mermaid
flowchart LR
    A[Image folder] --> B[S01 Ingestion]
    B --> C[S02 Face detection<br/>SCRFD]
    C --> D[S03 Quality filter]
    D --> E[S04 Alignment<br/>112x112]
    E --> F[S05 Embeddings<br/>ArcFace 512-d]
    F --> G[S06 Cosine similarity]
    G --> H[S07 Agglomerative clustering]
    H --> I[S08 Attach and merge]
    I --> J[S09 Face cropping]
    J --> K[S10 Organisation]
    K --> L[(person_XX/ + unknown/ + report.json)]
```

### Output Example

```text
output/
├── person_01/    img_03_face0.jpg   img_07_face1.jpg   ...
├── person_02/    ...
├── person_03/    ...
├── unknown/      low-quality or unassigned faces
├── contact_sheets/   one contact sheet per person
└── report.json   full traceability: source image → face → folder
```

---

## Key Features

- **Unsupervised identity clustering** — the number of people is discovered, not provided
- **Multi-face aware** — the unit of work is the *face*, so a group photo feeds several folders
- **Robustness to real-world variations** — pose, lighting, expression and occlusion
- **Quality gating** — blur, size and detector-confidence filters keep noisy faces out of clusters
- **Second-chance attachment** — low-quality faces are re-attached to the nearest identity or sent to `unknown/`
- **Cluster merging** — fixes one person being split in two (e.g. frontal vs. profile)
- **Embedding cache** — repeated runs on the same folder are near-instant
- **Two modes** — *Sort* (clustering) and *Search* (find every photo of a person from a query image)
- **Interactive Streamlit dashboard** — upload, tune, run, review and download, with one-click full reset
- **CLI for automation** — scriptable runs and evaluation sweeps
- **Measurable quality** — Purity, ARI, NMI, B-cubed against a ground-truth file
- **Configuration-driven** — every threshold lives in `configs/config.yaml`
- **Privacy by design** — 100% local, CPU-only, anonymous folders (`person_01`, `person_02`, …)
- **Tested codebase** — unit and integration tests, linted and formatted

---

## Tech Stack

| Category | Technologies |
|---|---|
| **Language** | Python 3.10+ |
| **Face detection & recognition** | InsightFace `buffalo_l` — SCRFD (detection), ArcFace ResNet-100 (512-d embeddings) |
| **Inference** | ONNX Runtime (CPU) |
| **Computer vision** | OpenCV, Pillow |
| **Machine learning** | scikit-learn (agglomerative clustering, DBSCAN, metrics), NumPy |
| **Visualisation** | Matplotlib, Seaborn |
| **Web interface** | Streamlit |
| **Configuration & logging** | PyYAML, Loguru, tqdm |
| **Quality & testing** | Pytest, Ruff, Black |
| **Analysis** | Jupyter Notebook (threshold analysis) |

### Pipeline at a Glance

| ID | Stage | Module | Input → Output |
|---|---|---|---|
| S01 | Ingestion | `io_utils.py` | Folder → valid BGR images (EXIF-corrected) |
| S02 | Detection | `detection.py` | Image → boxes, 5 landmarks, confidence |
| S03 | Quality | `quality.py` | Faces → reliable / doubtful |
| S04 | Alignment | `detection.py` | Landmarks → normalised 112×112 face |
| S05 | Embedding | `embedding.py` | Aligned face → L2-normalised 512-d vector |
| S06 | Similarity | `matching.py` | Embeddings → N×N cosine matrix |
| S07 | Clustering | `clustering.py` | Reliable embeddings → cluster labels |
| S08 | Attach & merge | `clustering.py` | Doubtful faces + centroids → final labels |
| S09 | Cropping | `cropping.py` | Image + box → face crop with margin |
| S10 | Organisation | `organizer.py` | Crops + labels → `person_XX/`, `report.json` |

### Robustness Strategy

| Variation | Mechanism |
|---|---|
| Pose | 5-point alignment, mirror (*flip*) averaged embedding, centroid merging |
| Lighting | CLAHE on the L channel, ArcFace trained on diverse data |
| Expression | ArcFace angular-margin embeddings, *average* linkage |
| Occlusion | Quality filter, nearest-centroid attachment, `unknown/` fallback |
| Blur / tiny faces | `min_det_score`, `min_face_size`, `min_sharpness` thresholds |

---

## Project Structure

```bash
face-recognition-pipeline/
├── app/                        # Streamlit web application
│   ├── public/                 # banner and visuals
│   ├── streamlit_app.py        # entry point (header, layout)
│   ├── styles.css              # custom theme
│   └── ui/
│       ├── components.py       # UI sections (sidebar, upload, results, export)
│       ├── services.py         # bridge to src/ (no Streamlit dependency)
│       └── state.py            # session state and full reset
├── configs/
│   └── config.yaml             # models, thresholds, paths
├── data/                       # test datasets + labels.csv (ground truth)
├── docs/                       # architecture, tech stack, roadmap, guides
├── notebooks/
│   └── 03_analyse_seuils.ipynb # threshold calibration analysis
├── reports/                    # project report (LaTeX)
├── src/
│   ├── clustering.py           # clustering, centroids, attach, merge
│   ├── config.py               # typed configuration loader
│   ├── cropping.py             # face cropping with margin
│   ├── detection.py            # detection + alignment
│   ├── embedding.py            # ArcFace embeddings (flip / CLAHE)
│   ├── evaluation.py           # Purity, ARI, NMI, B-cubed, threshold sweep
│   ├── gallery.py              # indexing + embedding cache
│   ├── identity.py             # search mode: query expansion
│   ├── io_utils.py             # image I/O, EXIF handling
│   ├── main.py                 # command-line interface
│   ├── matching.py             # cosine similarity, matching
│   ├── organizer.py            # person_XX/ folders + report.json
│   ├── pipeline.py             # run_cluster() / run_search()
│   ├── quality.py              # blur, size, confidence scoring
│   ├── types.py                # FaceRecord, MatchResult
│   └── visualization.py        # annotations, heatmaps, contact sheets
├── tests/                      # unit + integration tests, fixtures, utils
├── assets/                     # README images
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Installation & Testing

### Prerequisites

- Python **3.10 – 3.12**
- No GPU required (CPU inference)
- On Windows, `insightface` may require the *Microsoft C++ Build Tools*

### Setup

```bash
git clone https://github.com/mohamediliasskaddar/face-recognition-pipeline.git
cd face-recognition-pipeline

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

> The InsightFace model weights (`buffalo_l`) are downloaded automatically on first run.

### Run the Application

**Web dashboard (recommended)**

```bash
streamlit run app/streamlit_app.py
```

**Command line — Sort mode (clustering)**

```bash
python -m src.main --mode cluster --input data/gallery --output output/ --overwrite
```

**Command line — Search mode (find a person in a gallery)**

```bash
python -m src.main --mode search --query data/query/person.jpg \
                   --gallery data/gallery --output output/
```

**Evaluate clustering quality** (requires `data/labels.csv`)

```bash
python -m src.evaluation --input data/gallery --labels data/labels.csv --sweep
```

### Main CLI Options

| Option | Description |
|---|---|
| `--mode` | `cluster` (sort) or `search` |
| `--input` / `--gallery` | Image folder to process |
| `--query` | Query image (search mode) |
| `--output` | Output folder |
| `--threshold` | Distance threshold for clustering |
| `--min-face-size` | Minimum face size to be considered reliable |
| `--margin` | Crop margin around each face |
| `--copy-originals` | Also copy full source images into each person folder |
| `--overwrite` | Clear the output folder before export |
| `--backend` | `insightface` (default) or `facenet` |

### Configuration

All behaviour is controlled from `configs/config.yaml`:

```yaml
quality:
  min_det_score: 0.6
  min_face_size: 50
  min_sharpness: 40.0

embedding:
  use_flip: true
  use_clahe: false

clustering:
  method: agglomerative        # agglomerative | dbscan
  distance_threshold: 0.60     # lower = more people, higher = more merging
  attach_threshold: 0.35
  merge_threshold: 0.55

output:
  crop_margin: 0.25
  copy_originals: false
  overwrite: true
```

---

## Running Tests

```bash
pytest -q
```

Code quality checks:

```bash
ruff check .
black --check .
```

The test suite covers: configuration, image I/O, detection, quality scoring, embeddings, indexing and cache, matching, clustering (synthetic groups), cropping, folder organisation, evaluation metrics, visualisation, the Streamlit app, and end-to-end runs on real images. Edge cases verified: empty folder, image without face, multi-face images, single face overall, corrupted files.

---

## Evaluation

Clustering quality is measured against a hand-annotated ground truth (`data/labels.csv`):

| Metric | What it tells you |
|---|---|
| **Purity** | Does each folder contain a single person? |
| **ARI** | Overall agreement with ground truth, corrected for chance (1 = perfect) |
| **NMI** | Information shared between clusters and truth |
| **B-cubed P / R / F1** | Precision = no mixed people; recall = no person split across folders |

The `distance_threshold` is calibrated by sweeping it from 0.40 to 0.80 (see `notebooks/03_analyse_seuils.ipynb`).

---

## Deployment

TrombiAI is designed as a **local-first** application:

- Runs entirely on **CPU** — no GPU or external service required
- All processing stays on the user's machine; **no image is uploaded anywhere**
- Folders are anonymous (`person_01`, `person_02`, …) — no identity is stored or named
- Any host able to run Python 3.10+ and Streamlit can serve the dashboard (`streamlit run app/streamlit_app.py`)

---

## Documentation

| File | Content |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Architecture, module contracts, edge cases |
| [`docs/pipeline/index.html`](docs/pipeline/index.html) | simulation, pipeline steps, I/O each step |
| [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md) | Project guide |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Step-by-step implementation roadmap |

---

## Limitations & Ethics

- Heavy occlusion (masks, sunglasses) and extreme profile poses may end up in `unknown/`
- Identical twins or strong look-alikes can be merged
- Agglomerative clustering has quadratic memory cost: suited to thousands of faces, not millions
- InsightFace pre-trained weights are intended for **non-commercial** use
- Face recognition processes **biometric data**: real-world use requires consent, compliance with applicable data-protection law, and attention to demographic bias in pre-trained models

---

## Future Improvements

- Approximate nearest-neighbour indexing (FAISS) and incremental clustering for large collections
- Explicit occlusion detection (mask / glasses) to guide attachment decisions
- Manual correction UI: move a face, merge or split groups
- User-defined folder names and photo-library export
- Broader embedding-model comparison (FaceNet and other backbones)
- Docker image and CI pipeline (GitHub Actions) for reproducible deployment
- Step-by-step pipeline trace and interactive pipeline visualisation

---

## Licence & contact

Ce projet est sous licence **MIT** — contacter [Mohamed Iliass KADDAR](mailto:moahmediliassk@gmail.com) ou Mehdi LAGHRISSI 

---

<div align="center">
  <strong>Réalisé dans le cadre d'un projet académique — Vision artificielle (LSI S5)</strong><br>
  Computer Vision · Face Recognition · ArcFace · Clustering · Streamlit
</div>