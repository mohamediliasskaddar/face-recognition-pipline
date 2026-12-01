"""Module de traçage pas à pas du pipeline de reconnaissance faciale."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

STEP_CATALOG: dict[str, dict[str, str]] = {
    "S01": {
        "id": "S01",
        "name": "S01 Ingestion",
        "folder": "S01_ingestion",
        "module": "io_utils.py",
        "role": "Lire et valider les images ; ignorer les fichiers corrompus",
    },
    "S02": {
        "id": "S02",
        "name": "S02 Détection",
        "folder": "S02_detection",
        "module": "detection.py",
        "role": "Localiser tous les visages d'une image (SCRFD)",
    },
    "S03": {
        "id": "S03",
        "name": "S03 Qualité",
        "folder": "S03_qualite",
        "module": "quality.py",
        "role": "Écarter les visages flous, petits ou occultés avant le clustering",
    },
    "S04": {
        "id": "S04",
        "name": "S04 Alignement",
        "folder": "S04_alignement",
        "module": "detection.py",
        "role": "Neutraliser rotation et échelle pour comparer des visages équivalents",
    },
    "S05": {
        "id": "S05",
        "name": "S05 Embedding",
        "folder": "S05_embedding",
        "module": "embedding.py",
        "role": "Représenter l'identité du visage dans un espace où « même personne = proche »",
    },
    "S06": {
        "id": "S06",
        "name": "S06 Similarité",
        "folder": "S06_similarite",
        "module": "matching.py",
        "role": "Mesurer la ressemblance entre tous les visages",
    },
    "S07": {
        "id": "S07",
        "name": "S07 Clustering",
        "folder": "S07_clustering",
        "module": "clustering.py",
        "role": "Regrouper les visages d'une même personne (agglomératif, distance cosinus)",
    },
    "S08": {
        "id": "S08",
        "name": "S08 Rattachement",
        "folder": "S08_rattachement",
        "module": "clustering.py",
        "role": "Récupérer les visages difficiles et corriger une personne coupée en deux",
    },
    "S09": {
        "id": "S09",
        "name": "S09 Recadrage",
        "folder": "S09_recadrage",
        "module": "cropping.py",
        "role": "Produire l'image de visage à ranger",
    },
    "S10": {
        "id": "S10",
        "name": "S10 Organisation",
        "folder": "S10_organisation",
        "module": "organizer.py",
        "role": "Ranger les visages par personne (numérotation par taille décroissante)",
    },
}


class StepRecord:
    """Enregistrement d'une étape de traçage du pipeline."""

    def __init__(
        self,
        step_id: str,
        name: str,
        module: str,
        inputs_desc: str = "",
        outputs_desc: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        self.step_id = step_id
        self.name = name
        self.module = module
        self.inputs_desc = inputs_desc
        self.outputs_desc = outputs_desc
        self.duration_seconds: float = 0.0
        self.details: dict[str, Any] = details or {}
        self.artifacts: list[str] = []

    def set_inputs(self, desc: str) -> None:
        """Met à jour la description des entrées de l'étape."""
        self.inputs_desc = desc

    def set_outputs(self, desc: str) -> None:
        """Met à jour la description des sorties de l'étape."""
        self.outputs_desc = desc

    def to_dict(self) -> dict[str, Any]:
        """Convertit l'enregistrement en dictionnaire sérialisable."""
        return {
            "id": self.step_id,
            "name": self.name,
            "module": self.module,
            "inputs_desc": self.inputs_desc,
            "outputs_desc": self.outputs_desc,
            "duration_seconds": round(self.duration_seconds, 4),
            "artifacts": sorted(self.artifacts),
            "details": self.details,
        }


class Tracer:
    """Gestionnaire de trace pas à pas pour le pipeline de reconnaissance faciale."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.steps: list[StepRecord] = []
        self._current_step: StepRecord | None = None

    def get_step_dir(self, step_identifier: str) -> Path:
        """Retourne le dossier physique associé à une étape (ex. S01 -> S01_ingestion)."""
        prefix = step_identifier.split()[0].split("_")[0].upper()
        folder_name = STEP_CATALOG.get(prefix, {}).get("folder", step_identifier)
        step_dir = self.output_dir / folder_name
        step_dir.mkdir(parents=True, exist_ok=True)
        return step_dir

    @contextmanager
    def step(
        self,
        name: str,
        inputs_desc: str = "",
        outputs_desc: str = "",
    ) -> Iterator[StepRecord]:
        """Context manager qui mesure la durée d'une étape et enregistre ce qui entre/sort."""
        prefix = name.split()[0].split("_")[0].upper()
        catalog_info = STEP_CATALOG.get(prefix, {})
        step_id = catalog_info.get("id", prefix)
        full_name = catalog_info.get("name", name)
        module = catalog_info.get("module", "")

        record = StepRecord(
            step_id=step_id,
            name=full_name,
            module=module,
            inputs_desc=inputs_desc,
            outputs_desc=outputs_desc,
        )
        self._current_step = record
        start_time = time.perf_counter()
        try:
            yield record
        finally:
            record.duration_seconds = time.perf_counter() - start_time
            self.steps.append(record)
            self._current_step = None

    def save_image(self, step: str, name: str, img: NDArray[np.uint8]) -> Path:
        """Enregistre une image BGR dans le dossier de l'étape."""
        step_dir = self.get_step_dir(step)
        target_path = step_dir / name
        target_path.parent.mkdir(parents=True, exist_ok=True)
        success = cv2.imwrite(str(target_path), img)
        if not success:
            raise OSError(f"Impossible d'enregistrer l'image : '{target_path}'.")
        relative_artifact = target_path.relative_to(self.output_dir).as_posix()
        if self._current_step is not None and relative_artifact not in self._current_step.artifacts:
            self._current_step.artifacts.append(relative_artifact)
        return target_path

    def save_figure(self, step: str, name: str, fig: Any) -> Path:
        """Enregistre une figure matplotlib dans le dossier de l'étape."""
        step_dir = self.get_step_dir(step)
        target_path = step_dir / name
        target_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target_path, dpi=150, bbox_inches="tight")
        relative_artifact = target_path.relative_to(self.output_dir).as_posix()
        if self._current_step is not None and relative_artifact not in self._current_step.artifacts:
            self._current_step.artifacts.append(relative_artifact)
        return target_path

    def save_array(self, step: str, name: str, arr: NDArray[Any]) -> Path:
        """Enregistre un tableau numpy (.npy) dans le dossier de l'étape."""
        step_dir = self.get_step_dir(step)
        target_path = step_dir / name
        target_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(target_path, arr)
        relative_artifact = target_path.relative_to(self.output_dir).as_posix()
        if self._current_step is not None and relative_artifact not in self._current_step.artifacts:
            self._current_step.artifacts.append(relative_artifact)
        return target_path

    def save_json(self, step: str, name: str, obj: Any) -> Path:
        """Enregistre un objet Python en fichier JSON dans le dossier de l'étape."""
        step_dir = self.get_step_dir(step)
        target_path = step_dir / name
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(
            json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        relative_artifact = target_path.relative_to(self.output_dir).as_posix()
        if self._current_step is not None and relative_artifact not in self._current_step.artifacts:
            self._current_step.artifacts.append(relative_artifact)
        return target_path

    def format_console_table(self) -> str:
        """Formate le tableau console de synthèse pour affichage."""
        header = f"{'Étape':<19} {'Entrée':<27} {'Sortie':<31} {'Durée':>7}"
        lines = [header]
        for step in self.steps:
            duration_text = f"{step.duration_seconds:.1f} s"
            lines.append(
                f"{step.name:<19} {step.inputs_desc:<27} {step.outputs_desc:<31} {duration_text:>7}"
            )
        return "\n".join(lines)

    def _generate_markdown_report(self, total_duration: float) -> str:
        """Génère le contenu Markdown du rapport de trace."""
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        lines = [
            "# Rapport de trace du pipeline TrombiAI",
            "",
            f"- **Date** : {timestamp}",
            f"- **Dossier de sortie** : `{self.output_dir}`",
            f"- **Durée totale** : {total_duration:.2f} s",
            "",
            "## Synthèse des étapes",
            "",
            "| Étape | Module | Entrée | Sortie | Durée |",
            "|---|---|---|---|---|",
        ]
        for step in self.steps:
            lines.append(
                f"| {step.name} | `{step.module}` | {step.inputs_desc} | {step.outputs_desc} | {step.duration_seconds:.1f} s |"
            )

        lines.extend(["", "## Détails par étape", ""])
        for step in self.steps:
            catalog_info = STEP_CATALOG.get(step.step_id, {})
            role = catalog_info.get("role", "Traitement")
            lines.append(f"### {step.name}")
            lines.append(f"- **Rôle** : {role}")
            lines.append(f"- **Module** : `src/{step.module}`")
            lines.append(f"- **Entrée** : {step.inputs_desc}")
            lines.append(f"- **Sortie** : {step.outputs_desc}")
            lines.append(f"- **Durée** : {step.duration_seconds:.3f} s")
            if step.artifacts:
                lines.append("- **Artefacts générés** :")
                for artifact in sorted(step.artifacts):
                    lines.append(f"  - `{artifact}`")
            lines.append("")

        return "\n".join(lines)

    def report(self) -> dict[str, Any]:
        """Affiche le tableau console et écrit trace_report.md + trace.json."""
        table_output = self.format_console_table()
        print(table_output)

        total_duration = sum(step.duration_seconds for step in self.steps)
        trace_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "total_duration_seconds": round(total_duration, 4),
            "output_dir": str(self.output_dir),
            "steps": [step.to_dict() for step in self.steps],
        }

        trace_json_path = self.output_dir / "trace.json"
        trace_json_path.write_text(
            json.dumps(trace_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        report_md = self._generate_markdown_report(total_duration)
        report_md_path = self.output_dir / "trace_report.md"
        report_md_path.write_text(report_md, encoding="utf-8")

        return trace_data
