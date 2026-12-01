"""Vues et composants Streamlit de l'interface."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from ui import services, state


def render_uploader(label: str, **kwargs: object) -> object:
    """Affiche un importeur de fichiers Streamlit."""
    return st.file_uploader(label, **kwargs)


def _render_cluster_dashboard(config: services.AppConfig) -> None:
    """Affiche le formulaire d'import de dossier et les résultats de clustering."""
    st.header("Tri des visages par personne")
    st.write(
        "Importez un dossier d’images. Les visages détectés seront regroupés "
        "et les crops resteront disponibles dans cette session."
    )
    with st.sidebar:
        st.subheader("Paramètres du clustering")
        distance_threshold = st.slider(
            "Distance cosinus",
            min_value=0.0,
            max_value=2.0,
            value=float(config.clustering.distance_threshold),
            step=0.01,
            help="Une distance plus faible sépare davantage les groupes.",
        )
        min_face_size = st.slider(
            "Taille minimale du visage (pixels)",
            min_value=10,
            max_value=200,
            value=int(config.quality.min_face_size),
            step=5,
        )
        margin = st.slider(
            "Marge autour des crops",
            min_value=0.0,
            max_value=0.8,
            value=float(config.output.crop_margin),
            step=0.05,
        )

    uploaded_files = render_uploader(
        "Dossier de référence à classer",
        type=services.SUPPORTED_UPLOAD_TYPES,
        accept_multiple_files="directory",
        key=f"uploader_{state.get_uploader_key()}",
        help=(
            "Choisissez un dossier contenant des images JPG, PNG, BMP ou WebP. "
            "Les sous-dossiers sont conservés."
        ),
    )
    st.caption("Limites de traitement : 20 Mio par image et 250 Mio pour le dossier.")
    if uploaded_files:
        st.caption(f"{len(uploaded_files)} fichier(s) sélectionné(s).")

    col_submit, col_reset = st.columns([3, 1])
    with col_submit:
        submitted = st.button("Détecter et regrouper les visages", type="primary", width="stretch")
    with col_reset:
        st.button("Réinitialiser", on_click=state.reset_all, type="secondary", width="stretch")

    if submitted:
        state.pop(state.CLUSTER_RESULT_STATE_KEY)
        state.pop(state.CLUSTER_ERROR_STATE_KEY)
        if not uploaded_files:
            st.error("Importez un dossier contenant au moins une image.")
        else:
            images = [
                (uploaded_file.name, uploaded_file.getvalue()) for uploaded_file in uploaded_files
            ]
            try:
                workdir = state.new_run_dir("cluster")
                with st.spinner(
                    f"Analyse de {len(images)} image(s)… "
                    "La première exécution peut charger les modèles."
                ):
                    report, contact_sheets, archive = services.run_cluster_uploads(
                        images,
                        config,
                        distance_threshold,
                        min_face_size,
                        margin,
                        workdir,
                    )
                state.set_value(
                    state.CLUSTER_RESULT_STATE_KEY,
                    {
                        "report": report,
                        "contact_sheets": contact_sheets,
                        "archive": archive,
                    },
                )
            except (OSError, ValueError, RuntimeError, ImportError) as error:
                state.set_value(state.CLUSTER_ERROR_STATE_KEY, str(error))

    error_message = state.get(state.CLUSTER_ERROR_STATE_KEY)
    if error_message:
        st.error(f"Le clustering a échoué : {error_message}")


def _render_search_dashboard(config: services.AppConfig) -> None:
    """Affiche le flux historique de recherche par image requête."""
    st.header("Recherche faciale dans une galerie locale")
    st.write(
        "Importez une image requête, choisissez votre dossier de galerie et lancez "
        "une recherche. Les fichiers restent sur cette machine."
    )
    with st.sidebar:
        st.subheader("Paramètres de recherche")
        gallery_value = st.text_input(
            "Dossier de la galerie",
            value=str(services.PROJECT_ROOT / "data" / "gallery"),
            help="Chemin local du dossier contenant les images à rechercher.",
        )
        reference_files = render_uploader(
            "Dossier de référence",
            type=services.SUPPORTED_UPLOAD_TYPES,
            accept_multiple_files="directory",
            key=f"gallery_uploader_{state.get_uploader_key()}",
            help=(
                "Importez directement une galerie locale. "
                "Lorsqu'il est sélectionné, il remplace le chemin ci-dessus."
            ),
        )
        threshold = st.slider(
            "Seuil de similarité cosinus",
            min_value=0.0,
            max_value=1.0,
            value=float(config.matching.threshold),
            step=0.01,
            help="Un seuil plus élevé réduit les faux positifs, mais peut manquer des images.",
        )
        use_cache = st.checkbox(
            "Réutiliser le cache des embeddings",
            value=True,
            help="Désactivez cette option pour recalculer les embeddings de la galerie.",
        )

    with st.form("face_search_form"):
        uploaded_file = render_uploader(
            "Image requête",
            type=services.SUPPORTED_UPLOAD_TYPES,
            key=f"query_uploader_{state.get_uploader_key()}",
            help="Formats acceptés : JPG, PNG, BMP et WebP.",
        )
        submitted = st.form_submit_button(
            "Rechercher dans la galerie",
            type="primary",
            width="stretch",
        )

    if uploaded_file is not None:
        uploaded_bytes = uploaded_file.getvalue()
        if services.is_valid_image(uploaded_bytes):
            st.image(uploaded_bytes, caption="Image requête", width=280)
        elif submitted:
            st.error("Le fichier importé n’est pas une image lisible.")

    if submitted:
        state.pop(state.RESULT_STATE_KEY)
        state.pop(state.ERROR_STATE_KEY)
        if uploaded_file is None:
            st.error("Importez une image avant de lancer la recherche.")
        elif not services.is_valid_image(uploaded_file.getvalue()):
            st.error("Le fichier importé n’est pas une image lisible.")
        else:
            try:
                workdir = state.new_run_dir("search")
                if reference_files:
                    gallery_dir = workdir / "gallery"
                    reference_images = [
                        (reference_file.name, reference_file.getvalue())
                        for reference_file in reference_files
                    ]
                    services.write_uploaded_gallery(reference_images, gallery_dir)
                    gallery_images = services.list_images(gallery_dir, recursive=True)
                    if not gallery_images:
                        st.error(
                            f"Le dossier importé ne contient aucune image prise en charge "
                            f"({len(reference_images)} fichier(s) reçu(s), "
                            f"formats acceptés : jpg, jpeg, png, bmp, webp). "
                            f"Chemin lu : {gallery_dir}"
                        )
                    else:
                        with st.spinner(
                            f"Recherche dans {len(gallery_images)} image(s)… "
                            "La première exécution peut charger les modèles."
                        ):
                            matches, grid_bytes, archive_bytes = services.run_search(
                                uploaded_file.getvalue(),
                                uploaded_file.name,
                                gallery_dir,
                                config,
                                threshold,
                                use_cache,
                                workdir,
                            )
                        state.set_value(
                            state.RESULT_STATE_KEY,
                            {
                                "matches": matches,
                                "grid": grid_bytes,
                                "archive": archive_bytes,
                                "threshold": threshold,
                            },
                        )
                else:
                    gallery_dir = Path(gallery_value).expanduser().resolve()
                    if not gallery_dir.is_dir():
                        st.error(f"Le dossier de galerie n’existe pas : {gallery_dir}")
                    else:
                        gallery_images = services.list_images(gallery_dir)
                        if not gallery_images:
                            st.error(
                                "Le dossier sélectionné ne contient aucune image prise en charge."
                            )
                        else:
                            with st.spinner(
                                f"Recherche dans {len(gallery_images)} image(s)… "
                                "La première exécution peut charger les modèles."
                            ):
                                matches, grid_bytes, archive_bytes = services.run_search(
                                    uploaded_file.getvalue(),
                                    uploaded_file.name,
                                    gallery_dir,
                                    config,
                                    threshold,
                                    use_cache,
                                    workdir,
                                )
                            state.set_value(
                                state.RESULT_STATE_KEY,
                                {
                                    "matches": matches,
                                    "grid": grid_bytes,
                                    "archive": archive_bytes,
                                    "threshold": threshold,
                                },
                            )
            except (OSError, ValueError, RuntimeError, ImportError) as error:
                state.set_value(state.ERROR_STATE_KEY, str(error))

    error_message = state.get(state.ERROR_STATE_KEY)
    if error_message:
        st.error(f"La recherche a échoué : {error_message}")


def render_sidebar() -> str:
    """Affiche les réglages partagés et retourne le mode sélectionné."""
    with st.sidebar:
        mode = st.radio(
            "Mode de traitement",
            ("Tri par personne", "Recherche historique"),
            key="face_pipeline_mode",
        )
        st.divider()
        st.subheader("Données de référence")
        uploaded_labels = render_uploader(
            "Fichier de labels",
            type=["csv"],
            key=f"labels_uploader_{state.get_uploader_key()}",
            help="CSV filename,face_index,person_id (historique : filename,person_id).",
        )
        if uploaded_labels is not None:
            try:
                with TemporaryDirectory(prefix="face-labels-streamlit-") as temporary_dir:
                    _, labels_source = services.resolve_labels_csv(uploaded_labels, temporary_dir)
                st.caption(labels_source)
            except (OSError, ValueError) as error:
                st.error(f"Labels invalides : {error}")
        elif services.DEFAULT_LABELS_PATH.is_file():
            st.caption(
                f"Labels par défaut : "
                f"{services.DEFAULT_LABELS_PATH.relative_to(services.PROJECT_ROOT).as_posix()}"
            )
        else:
            st.caption("Aucun labels.csv par défaut trouvé.")

        st.divider()
        st.button(
            "Réinitialiser l’interface",
            on_click=state.reset_all,
            type="secondary",
            width="stretch",
        )
    return mode


def render_actions(mode: str, config: services.AppConfig) -> None:
    """Affiche les contrôles du mode actif et lance son traitement."""
    if mode == "Tri par personne":
        _render_cluster_dashboard(config)
    else:
        _render_search_dashboard(config)


def render_about(mode: str) -> None:
    """Affiche les informations de traitement propres au mode sélectionné."""
    with st.expander("À propos du traitement et des données"):
        if mode == "Tri par personne":
            st.markdown(
                "- Le clustering fonctionne sur chaque visage, pas sur l’image entière.\n"
                "- Les crops, les planches de contact et le rapport peuvent être téléchargés en ZIP.\n"
                "- Les fichiers importés sont traités localement et le cache est désactivé pour "
                "ces imports temporaires."
            )
        else:
            st.markdown(
                "- Le pipeline détecte et compare les visages avec InsightFace/ArcFace.\n"
                "- L’index de la galerie peut être conservé dans `data/cache/` si le cache est activé.\n"
                "- Les résultats téléchargés incluent les images correspondantes, les annotations, "
                "la grille de résultats et le rapport JSON."
            )


def render_stats(mode: str) -> None:
    """Affiche les métriques de synthèse associées aux résultats."""
    if mode == "Tri par personne":
        result = state.get(state.CLUSTER_RESULT_STATE_KEY)
        if not isinstance(result, dict) or "report" not in result:
            return
        report = result["report"]
        folders = report.get("folders", {})
        regular_clusters = [k for k in folders if k != "unknown"]
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Personnes détectées", len(regular_clusters))
        col2.metric("Total visages", report.get("n_faces", 0))
        col3.metric("Visages classés", report.get("n_assigned", 0))
        col4.metric("Non assignés", report.get("n_unknown", 0))
    else:
        result = state.get(state.RESULT_STATE_KEY)
        if not isinstance(result, dict) or "matches" not in result:
            return
        matches = result["matches"]
        col1, col2 = st.columns(2)
        col1.metric("Images correspondantes", len(matches))
        if matches:
            best_score = max(match["score"] for match in matches)
            col2.metric("Meilleur score cosinus", f"{best_score:.3f}")
        else:
            col2.metric("Meilleur score cosinus", "–")


def render_results(mode: str) -> None:
    """Affiche les résultats détaillés (planches ou correspondances)."""
    if mode == "Tri par personne":
        result = state.get(state.CLUSTER_RESULT_STATE_KEY)
        if not isinstance(result, dict):
            return
        contact_sheets = result.get("contact_sheets", {})
        if contact_sheets:
            st.subheader("Aperçu des personnes")
            for person_name, sheet_bytes in contact_sheets.items():
                st.image(sheet_bytes, caption=person_name, width="stretch")
    else:
        result = state.get(state.RESULT_STATE_KEY)
        if not isinstance(result, dict):
            return
        grid_bytes = result.get("grid")
        if grid_bytes:
            st.subheader("Grille des correspondances")
            st.image(grid_bytes, width="stretch")


def render_downloads(mode: str) -> None:
    """Affiche le bouton de téléchargement de l'archive de session."""
    if mode == "Tri par personne":
        result = state.get(state.CLUSTER_RESULT_STATE_KEY)
        if not isinstance(result, dict) or "archive" not in result:
            return
        st.download_button(
            label="Télécharger les résultats du tri (ZIP)",
            data=result["archive"],
            file_name="resultats_trombiai_tri.zip",
            mime="application/zip",
            type="primary",
            width="stretch",
        )
    else:
        result = state.get(state.RESULT_STATE_KEY)
        if not isinstance(result, dict) or "archive" not in result:
            return
        st.download_button(
            label="Télécharger les résultats de recherche (ZIP)",
            data=result["archive"],
            file_name="resultats_trombiai_recherche.zip",
            mime="application/zip",
            type="primary",
            width="stretch",
        )
