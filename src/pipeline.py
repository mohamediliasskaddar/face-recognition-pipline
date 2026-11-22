"""Orchestration du pipeline de reconnaissance faciale."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from numpy.typing import NDArray

matplotlib.use("Agg")

from src.clustering import (
    attach_low_quality,
    cluster_face_records,
    cluster_faces,
    compute_centroids,
    merge_close_clusters,
)
from src.config import AppConfig
from src.cropping import crop_face
from src.detection import FaceDetector, select_main_face
from src.embedding import InsightFaceEmbedder
from src.gallery import build_gallery_index
from src.identity import resolve_identity
from src.io_utils import ImageReadError, list_images, read_image, save_image
from src.matching import cosine_similarity_matrix
from src.organizer import organize
from src.trace import Tracer
from src.types import FaceRecord, MatchResult
from src.visualization import (
    draw_faces,
    make_contact_sheets,
    make_result_grid,
    plot_similarity_heatmap,
)


class PipelineError(RuntimeError):
    """Erreur métier empêchant une recherche de galerie de s'exécuter."""


def _select_query_face_index(face_index: int | None, face_count: int) -> int | None:
    """Valide l'index choisi; ``None`` conserve la sélection automatique."""
    if face_index is None:
        return None
    if face_index < 0 or face_index >= face_count:
        raise PipelineError(
            f"L'index de visage {face_index} est invalide : "
            f"la requête contient {face_count} visage(s), index attendus "
            f"entre 0 et {face_count - 1}."
        )
    return face_index


def _write_report(
    report_path: Path,
    query_path: Path,
    threshold: float,
    gallery_image_count: int,
    matches: list[MatchResult],
) -> None:
    """Écrit le rapport JSON de la recherche."""
    report = {
        "query": str(query_path),
        "threshold": threshold,
        "n_gallery_images": gallery_image_count,
        "n_matches": len(matches),
        "matches": [
            {
                "image": match.image_path,
                "score": match.best_score,
                "matched_face_index": match.matched_face_index,
            }
            for match in matches
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _copy_matches(matches: list[MatchResult], matches_dir: Path) -> None:
    """Copie les images retenues dans le dossier de sortie."""
    matches_dir.mkdir(parents=True, exist_ok=True)
    for match in matches:
        source = Path(match.image_path)
        if not source.is_file():
            raise PipelineError(f"L'image correspondante n'existe plus : '{source}'.")
        shutil.copy2(source, matches_dir / source.name)


def _query_face_record(
    query_path: Path,
    face: object,
    aligned_face: NDArray[np.uint8],
    embedding: NDArray[np.float32],
) -> FaceRecord:
    """Construit l'enregistrement visuel du visage sélectionné dans la requête."""
    bbox = tuple(round(float(coordinate)) for coordinate in face.bbox)
    if len(bbox) != 4:
        raise ValueError("La boîte du visage de requête doit contenir 4 coordonnées.")
    return FaceRecord(
        image_path=str(query_path),
        bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
        landmarks=np.asarray(face.kps, dtype=np.float32),
        det_score=float(face.det_score),
        aligned=aligned_face,
        embedding=embedding,
    )


def run(
    query_path: str | Path,
    gallery_dir: str | Path,
    output_dir: str | Path,
    cfg: AppConfig,
    *,
    face_index: int | None = None,
    use_cache: bool = True,
) -> list[MatchResult]:
    """Exécute une recherche faciale et exporte les images et le rapport.

    Args:
        query_path: Image de requête.
        gallery_dir: Dossier contenant les images de référence.
        output_dir: Dossier où créer `matches/` et `report.json`.
        cfg: Configuration de détection, modèle et stratégies de recherche.
        face_index: Index de visage de la requête; par défaut, le visage principal.
        use_cache: Si `False`, reconstruit l'index sans cache.

    Returns:
        Les images correspondantes triées par score décroissant. Une liste vide
        signifie qu'aucune image n'a dépassé les stratégies configurées.

    Raises:
        PipelineError: Si aucun visage n'est détecté, l'index est vide ou l'index
            de visage demandé est invalide.
        OSError, ValueError, RuntimeError: Si la lecture, les modèles ou le cache
            signalent une erreur.
    """
    if cfg.model.backend != "insightface":
        raise PipelineError(
            f"Le backend '{cfg.model.backend}' n'est pas implémenté; "
            "le backend disponible est 'insightface'."
        )
    if not -1.0 <= cfg.matching.threshold <= 1.0:
        raise ValueError("Le seuil cosinus doit être compris entre -1 et 1.")

    query = Path(query_path)
    gallery = Path(gallery_dir)
    output = Path(output_dir)
    logger.info("Chargement de l'image requête '{}'.", query)
    query_image = read_image(query)

    embedder = InsightFaceEmbedder(cfg)
    detector = FaceDetector(cfg, analysis=embedder.analysis)
    query_faces = detector.detect(query_image)
    if not query_faces:
        raise PipelineError(f"Aucun visage détecté dans l'image requête '{query}'.")

    selected_index = _select_query_face_index(face_index, len(query_faces))
    query_face = (
        query_faces[selected_index] if selected_index is not None else select_main_face(query_faces)
    )
    if len(query_faces) > 1:
        logger.info(
            "{} visage(s) détecté(s) dans la requête; visage choisi : {}.",
            len(query_faces),
            selected_index if selected_index is not None else "principal",
        )
    aligned_face = detector.align(query_image, query_face.kps)
    query_embedding: NDArray[np.float32] = embedder.embed_detected_face(
        query_face,
        aligned_face,
    )
    query_record = _query_face_record(query, query_face, aligned_face, query_embedding)

    gallery_images = list_images(gallery)
    if not gallery_images:
        raise PipelineError(f"Aucune image trouvée dans la galerie '{gallery}'.")
    records = build_gallery_index(
        gallery,
        detector,
        embedder,
        use_cache=use_cache,
    )
    if not records:
        raise PipelineError(f"Aucun visage exploitable n'a été indexé dans la galerie '{gallery}'.")

    matches = resolve_identity(query_embedding, records, cfg)
    output_matches_dir = output / "matches"
    _copy_matches(matches, output_matches_dir)
    annotated_dir = output / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    query_annotated = draw_faces(query_image, [query_record])
    save_image(annotated_dir / f"query_{query.stem}.png", query_annotated)
    records_by_image: dict[str, list[FaceRecord]] = {}
    for record in records:
        records_by_image.setdefault(record.image_path, []).append(record)
    for match in matches:
        source = Path(match.image_path)
        annotated = draw_faces(read_image(source), records_by_image[match.image_path])
        save_image(annotated_dir / source.name, annotated)

    _write_report(
        output / "report.json",
        query,
        cfg.matching.threshold,
        len({record.image_path for record in records}),
        matches,
    )
    make_result_grid(
        query_annotated,
        matches,
        records,
        output / "result_grid.png",
    )
    plot_similarity_heatmap(records, output / "similarity_heatmap.png")
    if matches:
        logger.info(
            "{} image(s) correspondante(s) exportée(s) dans '{}'.",
            len(matches),
            output_matches_dir,
        )
    else:
        logger.info(
            "Aucune correspondance au seuil {}. Rapport écrit dans '{}'.",
            cfg.matching.threshold,
            output / "report.json",
        )
    return matches


def run_cluster(
    input_dir: str | Path,
    output_dir: str | Path,
    cfg: AppConfig,
    *,
    use_cache: bool = True,
    tracer: Tracer | None = None,
    max_images: int | None = None,
) -> NDArray[np.int32]:
    """Détecte, clusterise et exporte tous les visages d'un dossier.

    Args:
        input_dir: Dossier ou fichier image contenant les visages à organiser.
        output_dir: Dossier racine de l'arborescence générée.
        cfg: Configuration de détection, qualité, clustering et export.
        use_cache: Si `False`, reconstruit l'index sans cache.
        tracer: Instance optionnelle de Tracer pour enregistrer les étapes S01..S10.
        max_images: Nombre maximal d'images à traiter si spécifié.

    Returns:
        Un label par visage indexé, dans le même ordre que les enregistrements.
        Le label `-1` désigne un visage inconnu.

    Raises:
        PipelineError: Si le backend n'est pas disponible ou si le dossier ne
            contient aucune image.
        OSError, ValueError, RuntimeError: Si l'indexation ou l'export échoue.
    """
    if cfg.model.backend != "insightface":
        raise PipelineError(
            f"Le backend '{cfg.model.backend}' n'est pas implémenté; "
            "le backend disponible est 'insightface'."
        )

    input_path = Path(input_dir)
    if input_path.is_file():
        image_paths = [input_path]
    else:
        image_paths = list_images(input_path, recursive=True)
    if max_images is not None and max_images > 0:
        image_paths = image_paths[:max_images]
    if not image_paths:
        raise PipelineError(f"Aucune image trouvée dans '{input_path}'.")

    if tracer is None:
        embedder = InsightFaceEmbedder(cfg)
        detector = FaceDetector(cfg, analysis=embedder.analysis)
        records = build_gallery_index(
            input_path,
            detector,
            embedder,
            use_cache=use_cache,
            recursive=True,
        )
        labels = cluster_face_records(records, cfg)
        report_path = organize(
            records,
            labels,
            output_dir,
            cfg.output.copy_originals,
            margin=cfg.output.crop_margin,
            overwrite=cfg.output.overwrite,
        )
        make_contact_sheets(report_path, report_path.parent / "contact_sheets")

        person_count = len({int(label) for label in labels if label >= 0})
        unknown_count = int(np.count_nonzero(labels == -1))
        logger.success(
            "Clustering terminé : {} personne(s), {} visage(s) inconnu(s). Rapport : '{}'.",
            person_count,
            unknown_count,
            report_path,
        )
        return labels

    # ================= Mode tracé (S01 .. S10) =================
    # S01 Ingestion
    input_desc = (
        f"dossier ({len(image_paths)} fichiers)"
        if len(image_paths) > 1
        else f"1 image ({image_paths[0].name})"
    )
    with tracer.step("S01 Ingestion", input_desc) as step_s01:
        valid_images: list[tuple[Path, NDArray[np.uint8]]] = []
        ignored_files: list[dict[str, str]] = []
        for img_path in image_paths:
            try:
                img = read_image(img_path)
                valid_images.append((img_path, img))
            except ImageReadError as err:
                ignored_files.append({"path": str(img_path), "error": str(err)})

        step_s01.set_outputs(f"{len(valid_images)} images valides")
        tracer.save_json(
            "S01",
            "ingestion.json",
            {
                "total_files": len(image_paths),
                "valid_count": len(valid_images),
                "ignored_count": len(ignored_files),
                "valid_images": [
                    {
                        "path": str(p),
                        "width": int(img.shape[1]),
                        "height": int(img.shape[0]),
                    }
                    for p, img in valid_images
                ],
                "ignored_files": ignored_files,
            },
        )

    # S02 Détection
    embedder = InsightFaceEmbedder(cfg)
    detector = FaceDetector(cfg, analysis=embedder.analysis)

    with tracer.step(
        "S02 Détection",
        f"{len(valid_images)} images",
    ) as step_s02:
        detections_by_image: list[dict[str, Any]] = []
        all_detected_faces: list[tuple[Path, NDArray[np.uint8], Any]] = []
        for img_path, img in valid_images:
            detected_faces = detector.detect(img)
            img_dets: list[dict[str, Any]] = []
            for face in detected_faces:
                all_detected_faces.append((img_path, img, face))
                bbox = [round(float(c), 1) for c in face.bbox]
                kps = (
                    [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in face.kps]
                    if hasattr(face, "kps") and face.kps is not None
                    else []
                )
                img_dets.append(
                    {
                        "bbox": bbox,
                        "det_score": round(float(face.det_score), 4),
                        "landmarks": kps,
                    }
                )

            detections_by_image.append(
                {
                    "image": str(img_path),
                    "face_count": len(detected_faces),
                    "faces": img_dets,
                }
            )

            annotated = img.copy()
            for face in detected_faces:
                x1, y1, x2, y2 = [round(float(c)) for c in face.bbox]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
                cv2.putText(
                    annotated,
                    f"{face.det_score:.2f}",
                    (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 220, 0),
                    1,
                    cv2.LINE_AA,
                )
                if hasattr(face, "kps") and face.kps is not None:
                    for kp in face.kps:
                        cv2.circle(
                            annotated,
                            (round(float(kp[0])), round(float(kp[1]))),
                            3,
                            (0, 0, 255),
                            -1,
                        )
            tracer.save_image("S02", f"annotated_{img_path.name}", annotated)

        step_s02.set_outputs(f"{len(all_detected_faces)} visages")
        tracer.save_json(
            "S02",
            "detections.json",
            {
                "total_faces": len(all_detected_faces),
                "images": detections_by_image,
            },
        )

    # S03 Qualité
    with tracer.step(
        "S03 Qualité",
        f"{len(all_detected_faces)} visages",
    ) as step_s03:
        quality_details: list[dict[str, Any]] = []
        reliable_mask_list: list[bool] = []
        aligned_faces: list[NDArray[np.uint8]] = []

        for idx, (img_path, img, face) in enumerate(all_detected_faces):
            landmarks = np.asarray(face.kps, dtype=np.float32)
            aligned = detector.align(img, landmarks)
            aligned_faces.append(aligned)

            bbox = tuple(round(float(c)) for c in face.bbox)
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            face_size = min(w, h)
            det_score = float(face.det_score)
            gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

            q_score = min(
                det_score / cfg.quality.min_det_score,
                face_size / cfg.quality.min_face_size,
                sharpness / cfg.quality.min_sharpness,
            )
            is_rel = q_score >= 1.0
            reliable_mask_list.append(is_rel)

            quality_details.append(
                {
                    "face_index": idx,
                    "source_image": str(img_path),
                    "bbox": list(bbox),
                    "face_size": face_size,
                    "det_score": round(det_score, 4),
                    "sharpness": round(sharpness, 2),
                    "quality_score": round(q_score, 4),
                    "is_reliable": is_rel,
                }
            )

        n_reliable = sum(reliable_mask_list)
        n_doubtful = len(reliable_mask_list) - n_reliable
        step_s03.set_outputs(f"{n_reliable} fiables / {n_doubtful} douteux")
        tracer.save_json(
            "S03",
            "quality.json",
            {
                "n_total": len(all_detected_faces),
                "n_reliable": n_reliable,
                "n_doubtful": n_doubtful,
                "thresholds": {
                    "min_face_size": cfg.quality.min_face_size,
                    "min_det_score": cfg.quality.min_det_score,
                    "min_sharpness": cfg.quality.min_sharpness,
                },
                "faces": quality_details,
            },
        )

    # S04 Alignement
    with tracer.step(
        "S04 Alignement",
        f"{len(all_detected_faces)} visages (bbox+points)",
        f"{len(aligned_faces)} crops 112x112",
    ):
        for idx, ((img_path, img, face), aligned) in enumerate(
            zip(all_detected_faces, aligned_faces, strict=False)
        ):
            bbox = tuple(round(float(c)) for c in face.bbox)
            try:
                raw_crop = crop_face(img, bbox, margin=0.0)
                raw_resized = cv2.resize(raw_crop, (112, 112))
            except (ValueError, cv2.error, OSError):
                raw_resized = np.zeros((112, 112, 3), dtype=np.uint8)
            comparison = np.hstack([raw_resized, aligned])
            tracer.save_image("S04", f"face_{idx:03d}_compare.png", comparison)
            tracer.save_image("S04", f"face_{idx:03d}_aligned.png", aligned)

        tracer.save_json(
            "S04",
            "alignment.json",
            {
                "count": len(aligned_faces),
                "target_resolution": [112, 112, 3],
            },
        )

    # S05 Embedding
    with tracer.step(
        "S05 Embedding",
        f"{len(aligned_faces)} crops",
    ) as step_s05:
        embeddings_list: list[NDArray[np.float32]] = []
        records: list[FaceRecord] = []
        for idx, ((img_path, img, face), aligned) in enumerate(
            zip(all_detected_faces, aligned_faces, strict=False)
        ):
            emb = np.asarray(
                embedder.embed_detected_face(face, aligned),
                dtype=np.float32,
            )
            embeddings_list.append(emb)
            bbox = tuple(round(float(c)) for c in face.bbox)
            landmarks = np.asarray(face.kps, dtype=np.float32)
            records.append(
                FaceRecord(
                    image_path=str(img_path),
                    bbox=bbox,
                    landmarks=landmarks,
                    det_score=float(face.det_score),
                    aligned=aligned,
                    embedding=emb,
                )
            )

        if embeddings_list:
            embeddings_matrix = np.stack(embeddings_list)
            dim = embeddings_matrix.shape[1]
        else:
            embeddings_matrix = np.empty((0, 512), dtype=np.float32)
            dim = 512

        step_s05.set_outputs(f"{len(embeddings_list)} vecteurs {dim}-d")
        tracer.save_array("S05", "embeddings.npy", embeddings_matrix)
        tracer.save_json(
            "S05",
            "embeddings_summary.json",
            {
                "count": len(embeddings_list),
                "dimension": dim,
                "norms": [round(float(np.linalg.norm(v)), 4) for v in embeddings_list[:10]],
                "first_8_values_sample": [
                    round(float(v), 5) for v in (embeddings_list[0][:8] if embeddings_list else [])
                ],
            },
        )

    # S06 Similarité
    with tracer.step(
        "S06 Similarité",
        f"{len(records)} vecteurs",
    ) as step_s06:
        if len(records) > 0:
            sim_matrix = cosine_similarity_matrix(embeddings_matrix, embeddings_matrix)
            step_s06.set_outputs(f"matrice {sim_matrix.shape[0]}x{sim_matrix.shape[1]}")
        else:
            sim_matrix = np.empty((0, 0), dtype=np.float32)
            step_s06.set_outputs("matrice 0x0")

        tracer.save_array("S06", "similarity_matrix.npy", sim_matrix)
        plot_similarity_heatmap(
            records,
            tracer.get_step_dir("S06") / "similarity_heatmap.png",
        )
        tracer.save_json(
            "S06",
            "similarity_summary.json",
            {
                "shape": list(sim_matrix.shape),
                "min_similarity": (round(float(sim_matrix.min()), 4) if sim_matrix.size else 0.0),
                "max_similarity": (round(float(sim_matrix.max()), 4) if sim_matrix.size else 0.0),
                "mean_similarity": (round(float(sim_matrix.mean()), 4) if sim_matrix.size else 0.0),
            },
        )

    # S07 Clustering
    with tracer.step(
        "S07 Clustering",
        f"{n_reliable} vecteurs",
    ) as step_s07:
        reliable_mask = np.asarray(reliable_mask_list, dtype=np.bool_)
        reliable_indices = np.flatnonzero(reliable_mask)
        doubtful_indices = np.flatnonzero(~reliable_mask)

        if reliable_indices.size > 0:
            reliable_embs = embeddings_matrix[reliable_indices]
            cluster_labels = cluster_faces(
                reliable_embs,
                cfg.clustering.distance_threshold,
            )
            centroids = compute_centroids(reliable_embs, cluster_labels)
            centroids, merged_cluster_labels = merge_close_clusters(
                centroids,
                cluster_labels,
                cfg.clustering.merge_threshold,
            )
            n_clusters = len(centroids)
        else:
            reliable_embs = np.empty((0, 512), dtype=np.float32)
            merged_cluster_labels = np.empty(0, dtype=np.int32)
            centroids = {}
            n_clusters = 0

        step_s07.set_outputs(f"{n_clusters} clusters")
        tracer.save_json(
            "S07",
            "labels.json",
            {
                "n_clusters": n_clusters,
                "reliable_count": int(reliable_indices.size),
                "labels": [int(label) for label in merged_cluster_labels],
            },
        )

        if reliable_embs.shape[0] >= 2 and n_clusters > 0:
            from sklearn.decomposition import PCA

            pca = PCA(n_components=2)
            coords = pca.fit_transform(reliable_embs)
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.scatter(
                coords[:, 0],
                coords[:, 1],
                c=merged_cluster_labels,
                cmap="tab10",
                s=60,
                alpha=0.8,
            )
            ax.set_title(f"Projection 2D PCA - {n_clusters} clusters")
            ax.set_xlabel("Composante 1")
            ax.set_ylabel("Composante 2")
            fig.tight_layout()
            tracer.save_figure("S07", "clustering_projection.png", fig)
            plt.close(fig)

    # S08 Rattachement
    with tracer.step(
        "S08 Rattachement",
        f"{n_doubtful} douteux + {len(centroids)} centroïdes",
    ) as step_s08:
        final_labels = np.full(len(records), -1, dtype=np.int32)
        if reliable_indices.size > 0:
            final_labels[reliable_indices] = merged_cluster_labels

        attached_count = 0
        unknown_count = int(np.count_nonzero(final_labels == -1))
        if doubtful_indices.size > 0 and centroids:
            low_embs = embeddings_matrix[doubtful_indices]
            attached_labels = attach_low_quality(
                low_embs,
                centroids,
                cfg.clustering.attach_threshold,
            )
            final_labels[doubtful_indices] = attached_labels
            attached_count = int(np.count_nonzero(attached_labels >= 0))
            unknown_count = int(np.count_nonzero(final_labels == -1))

        step_s08.set_outputs(f"{attached_count} rattachés, {unknown_count} unknown")
        tracer.save_json(
            "S08",
            "rattachement.json",
            {
                "n_doubtful": int(doubtful_indices.size),
                "n_attached": attached_count,
                "n_unknown": unknown_count,
                "attach_threshold": cfg.clustering.attach_threshold,
                "final_labels": [int(l) for l in final_labels],
            },
        )

    # S09 Recadrage
    with tracer.step(
        "S09 Recadrage",
        f"{len(records)} visages",
        f"{len(records)} crops finaux",
    ):
        crops_info: list[dict[str, Any]] = []
        for idx, (img_path, img, face) in enumerate(all_detected_faces):
            bbox = tuple(round(float(c)) for c in face.bbox)
            crop = crop_face(img, bbox, margin=cfg.output.crop_margin)
            crop_name = f"crop_face_{idx:03d}.jpg"
            tracer.save_image("S09", crop_name, crop)
            crops_info.append(
                {
                    "index": idx,
                    "filename": crop_name,
                    "bbox": list(bbox),
                    "shape": list(crop.shape),
                }
            )

        tracer.save_json(
            "S09",
            "crops_summary.json",
            {
                "crop_margin": cfg.output.crop_margin,
                "total_crops": len(crops_info),
                "crops": crops_info,
            },
        )

    # S10 Organisation
    with tracer.step(
        "S10 Organisation",
        f"{len(records)} visages + labels",
    ) as step_s10:
        step_s10_dir = tracer.get_step_dir("S10")
        report_path = organize(
            records,
            final_labels,
            step_s10_dir,
            copy_originals=cfg.output.copy_originals,
            margin=cfg.output.crop_margin,
            overwrite=True,
        )
        make_contact_sheets(report_path, step_s10_dir / "contact_sheets")
        person_count = len({int(label) for label in final_labels if label >= 0})
        step_s10.set_outputs(f"{person_count} dossiers + unknown/")

        target_output = Path(output_dir)
        if target_output.resolve() != step_s10_dir.resolve():
            target_output.mkdir(parents=True, exist_ok=True)
            shutil.copy2(report_path, target_output / "report.json")

    person_count = len({int(label) for label in final_labels if label >= 0})
    unknown_count = int(np.count_nonzero(final_labels == -1))
    logger.success(
        "Clustering (tracé) terminé : {} personne(s), {} visage(s) inconnu(s).",
        person_count,
        unknown_count,
    )
    return final_labels
