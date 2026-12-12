"""Typed exceptions. Every error carries an actionable diagnostic so the pipeline
never fails with a bare traceback the operator cannot act on."""
from __future__ import annotations


class MangroveError(Exception):
    """Base class. `hint` is printed prominently to guide the operator."""

    def __init__(self, message: str, hint: str | None = None):
        self.message = message
        self.hint = hint
        super().__init__(message if not hint else f"{message}\n  HINT: {hint}")


class ConfigError(MangroveError):
    """Malformed / missing configuration."""


class AuthError(MangroveError):
    """Earth Engine / Google auth not usable. Hint tells the operator how to authenticate."""


class DriveError(MangroveError):
    """rclone / Google Drive operation failed."""


class DownloadError(MangroveError):
    """A data source could not be fetched after retries."""


class GEETaskError(MangroveError):
    """An Earth Engine export task failed or timed out."""


class DiskSpaceError(MangroveError):
    """Refusing to write because free disk is below the safety margin."""


class ValidationError(MangroveError):
    """An artifact failed an integrity / sanity check."""


class DependencyError(MangroveError):
    """A required optional dependency is missing. Hint gives the install command."""
