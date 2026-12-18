"""Locate model weights and verify their integrity before they are loaded."""

import hashlib
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from app.core.exceptions import ConfigurationError, ModelUnavailableError


class ModelEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    file: str
    version: str
    url: str
    sha256: str
    license: str


def load_manifest(models_dir: Path, section: str = "models") -> dict[str, ModelEntry]:
    try:
        raw = yaml.safe_load((models_dir / "manifest.yaml").read_text(encoding="utf-8"))
        return {name: ModelEntry.model_validate(entry) for name, entry in raw[section].items()}
    except (OSError, yaml.YAMLError, ValidationError, KeyError, TypeError) as exc:
        raise ConfigurationError(f"Invalid model manifest: {exc}") from exc


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_model(models_dir: Path, name: str, section: str = "models") -> tuple[Path, ModelEntry]:
    entry = load_manifest(models_dir, section).get(name)
    if entry is None:
        raise ModelUnavailableError(f"Model '{name}' is not declared in the manifest")
    path = models_dir / entry.file
    if not path.is_file():
        raise ModelUnavailableError(
            f"Weights of '{name}' are missing; run scripts/download_models.py"
        )
    if sha256_file(path) != entry.sha256:
        raise ModelUnavailableError(f"Weights of '{name}' do not match the manifest SHA-256")
    return path, entry
