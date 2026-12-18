"""Application errors. Messages are safe to show: they never contain file names or content."""


class AnonymizationError(Exception):
    """Base class for expected errors."""


class InvalidMediaError(AnonymizationError):
    """The input is not an acceptable image or video."""


class MediaTooLargeError(InvalidMediaError):
    """The input exceeds the configured limits."""


class ModelUnavailableError(AnonymizationError):
    """Model weights are missing, corrupted or cannot be loaded."""


class RequiredDetectorUnavailableError(AnonymizationError):
    """A category that the policy requires cannot be detected, so nothing is produced."""


class VideoProcessingError(AnonymizationError):
    """FFmpeg failed, or the rebuilt video is not the expected one."""


class ConfigurationError(AnonymizationError):
    """The policy or the model manifest is invalid."""
