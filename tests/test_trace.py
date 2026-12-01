"""Tests pour le module de trace du pipeline (src/trace.py) et le mode trace."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar, cast

import cv2
import numpy as np
import pytest

import src.main as main_module
import src.pipeline as pipeline_module
from src.config import AppConfig, load_config
from src.detection import DetectedFace
from src.pipeline import run_cluster
from src.trace import Tracer


class FakeEmbedder:
    """Faux embedder pour éviter de charger le modèle réel."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.analysis = object()

    def embed_detected_face(
        self,
        face: DetectedFace,
        aligned_face: np.ndarray,
    ) -> np.ndarray:
        assert aligned_face.shape == (112, 112, 3)
        return face.normed_embedding


class FakeDetector:
    """Faux détecteur renvoyant des visages configurés."""

    faces: ClassVar[list[DetectedFace]] = []

    def __init__(self, config: AppConfig, *, analysis: object) -> None:
        assert analysis is not None
        self.config = config

    def detect(self, image: np.ndarray) -> list[DetectedFace]:
        return self.faces

    def align(self, image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        return np.zeros((112, 112, 3), dtype=np.uint8)


def make_synthetic_face(
    embedding: list[float],
    *,
    bbox: tuple[float, float, float, float] = (10.0, 10.0, 50.0, 50.0),
    det_score: float = 0.95,
) -> DetectedFace:
    """Crée un DetectedFace factice pour les tests."""
    vec = np.asarray(embedding, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    kps = np.asarray(
        [
            [15.0, 20.0],
            [35.0, 20.0],
            [25.0, 30.0],
            [18.0, 40.0],
            [32.0, 40.0],
        ],
        dtype=np.float32,
    )
    return cast(
        DetectedFace,
        SimpleNamespace(
            bbox=np.asarray(bbox, dtype=np.float32),
            kps=kps,
            det_score=det_score,
            normed_embedding=vec,
        ),
    )


@pytest.fixture
def trace_setup(tmp_path: Path) -> tuple[Path, Path, AppConfig]:
    """Prépare un dossier de galerie et un dossier de sortie pour les tests."""
    gallery = tmp_path / "gallery"
    gallery.mkdir()
    output = tmp_path / "trace_out"

    # Crée deux images de test valides
    img1 = np.full((100, 100, 3), 120, dtype=np.uint8)
    img2 = np.full((120, 120, 3), 180, dtype=np.uint8)
    assert cv2.imwrite(str(gallery / "img1.jpg"), img1)
    assert cv2.imwrite(str(gallery / "img2.jpg"), img2)

    config = load_config()
    return gallery, output, config


def test_tracer_lifecycle_and_file_generation(tmp_path: Path) -> None:
    """Tracer mesure la durée, enregistre les artefacts et génère trace.json + trace_report.md."""
    output_dir = tmp_path / "tracer_test"
    tracer = Tracer(output_dir)

    with tracer.step("S01 Ingestion", "1 image", "1 valide") as step:
        tracer.save_json("S01", "ingestion.json", {"status": "ok"})
        step.set_outputs("1 image valide confirmée")

    with tracer.step("S02 Détection", "1 image", "1 visage"):
        dummy_img = np.zeros((30, 30, 3), dtype=np.uint8)
        tracer.save_image("S02", "annotated_img.jpg", dummy_img)
        tracer.save_array("S02", "data.npy", np.arange(10))

    tracer.report()

    assert len(tracer.steps) == 2
    assert tracer.steps[0].step_id == "S01"
    assert tracer.steps[0].outputs_desc == "1 image valide confirmée"
    assert tracer.steps[0].duration_seconds >= 0.0

    # Vérification des fichiers
    assert (output_dir / "S01_ingestion" / "ingestion.json").is_file()
    assert (output_dir / "S02_detection" / "annotated_img.jpg").is_file()
    assert (output_dir / "S02_detection" / "data.npy").is_file()
    assert (output_dir / "trace.json").is_file()
    assert (output_dir / "trace_report.md").is_file()

    # Vérification du contenu JSON
    trace_json = json.loads((output_dir / "trace.json").read_text(encoding="utf-8"))
    assert trace_json["total_duration_seconds"] >= 0.0
    assert len(trace_json["steps"]) == 2

    # Vérification du tableau console
    table = tracer.format_console_table()
    assert "S01 Ingestion" in table
    assert "S02 Détection" in table


def test_run_cluster_with_tracer_produces_all_steps(
    trace_setup: tuple[Path, Path, AppConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_cluster avec tracer produit les 10 dossiers S01..S10 et trace.json + report."""
    gallery, output, config = trace_setup

    emb1 = [1.0] + [0.0] * 511
    emb2 = [0.99] + [0.01] + [0.0] * 510  # proche de emb1 -> même personne

    FakeDetector.faces = [
        make_synthetic_face(emb1),
        make_synthetic_face(emb2),
    ]

    monkeypatch.setattr(pipeline_module, "FaceDetector", FakeDetector)
    monkeypatch.setattr(pipeline_module, "InsightFaceEmbedder", FakeEmbedder)

    tracer = Tracer(output)
    labels = run_cluster(gallery, output, config, tracer=tracer)
    tracer.report()

    assert len(labels) == 4  # 2 visages par image * 2 images
    assert len(tracer.steps) == 10

    # Vérification que chaque étape a produit son dossier
    expected_folders = [
        "S01_ingestion",
        "S02_detection",
        "S03_qualite",
        "S04_alignement",
        "S05_embedding",
        "S06_similarite",
        "S07_clustering",
        "S08_rattachement",
        "S09_recadrage",
        "S10_organisation",
    ]
    for folder in expected_folders:
        folder_path = output / folder
        assert folder_path.is_dir(), f"Dossier manquant : {folder}"

    # Vérification de fichiers clés dans chaque étape
    assert (output / "S01_ingestion" / "ingestion.json").is_file()
    assert (output / "S02_detection" / "detections.json").is_file()
    assert (output / "S03_qualite" / "quality.json").is_file()
    assert (output / "S04_alignement" / "alignment.json").is_file()
    assert (output / "S05_embedding" / "embeddings.npy").is_file()
    assert (output / "S05_embedding" / "embeddings_summary.json").is_file()
    assert (output / "S06_similarite" / "similarity_matrix.npy").is_file()
    assert (output / "S06_similarite" / "similarity_heatmap.png").is_file()
    assert (output / "S07_clustering" / "labels.json").is_file()
    assert (output / "S08_rattachement" / "rattachement.json").is_file()
    assert (output / "S09_recadrage" / "crops_summary.json").is_file()
    assert (output / "S10_organisation" / "report.json").is_file()

    # Rapports globaux
    assert (output / "trace.json").is_file()
    assert (output / "trace_report.md").is_file()


def test_run_cluster_tracer_on_single_image(
    trace_setup: tuple[Path, Path, AppConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_cluster fonctionne avec un fichier image unique en entrée."""
    gallery, output, config = trace_setup
    single_image = gallery / "img1.jpg"

    emb = [1.0] + [0.0] * 511
    FakeDetector.faces = [make_synthetic_face(emb)]

    monkeypatch.setattr(pipeline_module, "FaceDetector", FakeDetector)
    monkeypatch.setattr(pipeline_module, "InsightFaceEmbedder", FakeEmbedder)

    tracer = Tracer(output)
    labels = run_cluster(single_image, output, config, tracer=tracer)
    tracer.report()

    assert len(labels) == 1
    assert (output / "S01_ingestion" / "ingestion.json").is_file()
    assert (output / "trace.json").is_file()


def test_cli_mode_trace(
    trace_setup: tuple[Path, Path, AppConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L'option CLI --mode trace exécute le pipeline et écrit le rapport."""
    gallery, output, _ = trace_setup

    emb = [1.0] + [0.0] * 511
    FakeDetector.faces = [make_synthetic_face(emb)]

    monkeypatch.setattr(pipeline_module, "FaceDetector", FakeDetector)
    monkeypatch.setattr(pipeline_module, "InsightFaceEmbedder", FakeEmbedder)

    exit_code = main_module.main(
        [
            "--mode",
            "trace",
            "--input",
            str(gallery),
            "--output",
            str(output),
            "--max-images",
            "1",
        ]
    )

    assert exit_code == 0
    assert (output / "trace.json").is_file()
    assert (output / "trace_report.md").is_file()
    assert (output / "S01_ingestion").is_dir()
    assert (output / "S10_organisation" / "report.json").is_file()
