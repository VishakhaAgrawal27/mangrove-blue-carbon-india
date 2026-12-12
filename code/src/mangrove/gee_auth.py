"""Earth Engine initialization with actionable auth diagnostics.

GEE OAuth must be performed ONCE by the account owner (browser/no-browser flow); a third
party cannot do it. This module detects the three failure modes and tells the operator
exactly what to run, rather than dying with a generic EEException.

Supported auth, in priority order:
  1. Service-account key  (env GEE_SERVICE_ACCOUNT + GEE_SERVICE_ACCOUNT_KEY) -- headless, best for sbatch
  2. Persisted user creds  (~/.config/earthengine/credentials from `earthengine authenticate`)
"""
from __future__ import annotations

import os
from pathlib import Path

from .errors import AuthError, DependencyError
from .logging_utils import get_logger

log = get_logger("gee")

_INITIALIZED = False


def _import_ee():
    try:
        import ee  # noqa
        return ee
    except ImportError as e:
        raise DependencyError("earthengine-api not installed",
                              hint="pip install earthengine-api") from e


def credentials_present() -> bool:
    if os.environ.get("GEE_SERVICE_ACCOUNT_KEY"):
        return True
    return (Path.home() / ".config" / "earthengine" / "credentials").exists()


def init_ee(project: str, force: bool = False):
    """Initialize Earth Engine for `project`. Returns the ee module.

    Idempotent: subsequent calls are no-ops unless force=True.
    """
    global _INITIALIZED
    ee = _import_ee()
    if _INITIALIZED and not force:
        return ee

    sa = os.environ.get("GEE_SERVICE_ACCOUNT")
    sa_key = os.environ.get("GEE_SERVICE_ACCOUNT_KEY")
    try:
        if sa and sa_key:
            log.info("Initializing Earth Engine via service account %s", sa)
            creds = ee.ServiceAccountCredentials(sa, sa_key)
            ee.Initialize(creds, project=project, opt_url="https://earthengine-highvolume.googleapis.com")
        else:
            if not credentials_present():
                raise AuthError(
                    "No Earth Engine credentials found.",
                    hint=("Run ONCE on this node (account owner only):\n"
                          "    earthengine authenticate --quiet   # no-browser flow, paste the URL\n"
                          f"  then re-run. The project is '{project}'.\n"
                          "  For headless sbatch jobs prefer a service account:\n"
                          "    export GEE_SERVICE_ACCOUNT=...  GEE_SERVICE_ACCOUNT_KEY=/path/key.json"),
                )
            log.info("Initializing Earth Engine via user credentials, project=%s", project)
            ee.Initialize(project=project,
                          opt_url="https://earthengine-highvolume.googleapis.com")
        # Smoke test: a trivial server call confirms auth + project access.
        _ = ee.Number(1).getInfo()
    except AuthError:
        raise
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        hint = ("Check: (1) project id correct and Earth Engine API enabled at "
                "https://console.cloud.google.com/apis ; (2) the account is registered for "
                "Earth Engine; (3) network egress to googleapis.com is allowed on this node.")
        if "not registered" in msg.lower() or "permission" in msg.lower():
            hint = (f"The account may not have access to GEE project '{project}'. "
                    "Verify registration at https://code.earthengine.google.com and that "
                    "the project has the Earth Engine API enabled.")
        raise AuthError(f"Earth Engine initialization failed: {msg}", hint=hint) from e

    _INITIALIZED = True
    log.info("Earth Engine ready (project=%s)", project)
    return ee
