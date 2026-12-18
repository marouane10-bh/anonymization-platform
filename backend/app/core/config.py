"""Runtime settings (environment variables) and anonymization policy (versioned YAML)."""

import hashlib
from enum import StrEnum
from pathlib import Path
from typing import Self

import regex
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.exceptions import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Category(StrEnum):
    FACE = "face"
    LICENSE_PLATE = "license_plate"
    SENSITIVE_TEXT = "sensitive_text"


class Method(StrEnum):
    GAUSSIAN_BLUR = "gaussian_blur"
    PIXELATION = "pixelation"
    BLACK_BOX = "black_box"


class LowConfidenceAction(StrEnum):
    FLAG = "flag"
    ANONYMIZE = "anonymize"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ANON_", env_file=".env", extra="ignore")

    policy_path: Path = PROJECT_ROOT / "config" / "policies" / "default.yaml"
    models_dir: Path = PROJECT_ROOT / "models"
    max_file_bytes: int = Field(25 * 1024 * 1024, gt=0)
    max_image_pixels: int = Field(50_000_000, gt=0)
    max_video_bytes: int = Field(500 * 1024 * 1024, gt=0)
    max_video_seconds: float = Field(300, gt=0)
    max_video_side: int = Field(1920, gt=0)
    spacy_models: tuple[str, ...] = ("fr_core_news_md", "en_core_web_md")
    face_enlargement: float = Field(
        1.0, ge=1, le=2, description="2 finds more faces under 20 pixels, 7 times slower"
    )
    onnx_threads: int = Field(0, ge=0, description="0 lets ONNX Runtime decide")
    log_level: str = "INFO"

    data_dir: Path = PROJECT_ROOT / "data"
    database_url: str | None = Field(None, description="Default: SQLite in data_dir")
    storage_key: SecretStr | None = Field(None, description="32 bytes, URL-safe base64")
    frontend_dir: Path = PROJECT_ROOT / "frontend" / "dist"

    store_originals: bool = Field(False, description="Keep the encrypted original after the job")
    original_retention_hours: float = Field(24, gt=0)
    output_retention_hours: float = Field(168, gt=0)
    report_retention_days: float = Field(365, gt=0)

    session_hours: float = Field(8, gt=0)
    cookie_secure: bool = Field(False, description="Must be true behind HTTPS")
    requests_per_minute: int = Field(300, gt=0)
    uploads_per_minute: int = Field(30, gt=0)
    logins_per_minute: int = Field(5, gt=0)
    max_pending_jobs_per_user: int = Field(20, gt=0)
    allow_self_review: bool = Field(True, description="False enforces a second person")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CategoryPolicy(_Strict):
    required: bool = False
    method: Method
    auto_threshold: float = Field(ge=0, le=1)
    review_threshold: float = Field(ge=0, le=1)
    detection_floor: float = Field(gt=0, le=1)
    low_confidence_action: LowConfidenceAction = LowConfidenceAction.FLAG
    margin: float = Field(0.2, ge=0, le=1)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.detection_floor <= self.review_threshold <= self.auto_threshold:
            raise ValueError("expected detection_floor <= review_threshold <= auto_threshold")
        return self


class AnonymizationSettings(_Strict):
    # The bounds forbid settings too weak to hide a face.
    blur_strength: float = Field(0.3, ge=0.15, le=2)
    pixelation_blocks: int = Field(8, ge=2, le=10)


class TextPattern(_Strict):
    """A regular expression. When it has a `value` group, only that group is sensitive."""

    regex: str = Field(max_length=500)
    confidence: float = Field(0.95, gt=0, le=1)
    ignore_case: bool = False

    @field_validator("regex")
    @classmethod
    def _compiles(cls, value: str) -> str:
        try:
            regex.compile(value)
        except regex.error as exc:
            raise ValueError(f"invalid regular expression: {exc}") from exc
        return value


class TextSettings(_Strict):
    # spaCy gives no score: this fixed value places its findings in a confidence band.
    ner_confidence: float = Field(0.6, gt=0, le=1)
    ner_labels: tuple[str, ...] = ("PER", "PERSON")
    min_ocr_score: float = Field(0.5, ge=0, le=1)
    patterns: dict[str, TextPattern] = {}


class VideoSettings(_Strict):
    categories: tuple[Category, ...] = (Category.FACE, Category.LICENSE_PLATE)
    detect_every: int = Field(5, ge=1, le=30, description="Frames between two detections")
    track_buffer: int = Field(6, ge=1, description="Detections a track may miss before it ends")
    hold: int = Field(2, ge=1, description="Detection intervals covered before and after a track")
    motion_margin: float = Field(0.15, ge=0, le=1, description="Extra margin between detections")
    scene_cut: float = Field(30, gt=0, description="Mean gray-level change that marks a cut")


class ValidationSettings(_Strict):
    primary_threshold: float = Field(0.3, gt=0, le=1)
    independent_threshold: float = Field(0.5, gt=0, le=1)
    require_independent_for: tuple[Category, ...] = (Category.FACE,)
    video_primary_every: int = Field(15, ge=1)
    video_independent_every: int = Field(1, ge=1)
    min_change_ratio: float = Field(0.25, ge=0, le=1)


class Policy(_Strict):
    version: str
    categories: dict[Category, CategoryPolicy]
    anonymization: AnonymizationSettings = AnonymizationSettings()
    text: TextSettings = TextSettings()
    video: VideoSettings = VideoSettings()
    validation: ValidationSettings = ValidationSettings()

    @property
    def digest(self) -> str:
        """Identify the effective values, including per-request overrides."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()

    def with_method(self, category: Category, method: Method) -> "Policy":
        changed = self.categories[category].model_copy(update={"method": method})
        return self.model_copy(update={"categories": {**self.categories, category: changed}})


def load_policy(path: Path) -> Policy:
    try:
        return Policy.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise ConfigurationError(f"Invalid policy file: {exc}") from exc
