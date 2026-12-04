"""Constants of the model images and the uv cache of their Apptainer builds."""

import os
from pathlib import Path


def uv_build_cache_dir():
    """Return the host uv cache used for image builds."""
    configured = os.environ.get("UV_CACHE_DIR")
    if configured:
        return Path(configured).expanduser().resolve()

    cache_home = os.environ.get("XDG_CACHE_HOME")
    cache_root = Path(cache_home).expanduser() if cache_home else Path.home() / ".cache"
    return (cache_root / "vhmodels" / "apptainer" / "uv").resolve()


# Platform, Python and Ray of every model image.
# Ray workers must match the driver exactly, so these must match the
# repository's .python-version and the ray extra in pyproject.toml.
IMAGE_PLATFORM = "linux-x86_64"
MODEL_PYTHON = "3.11.15"
RAY_VERSION = "2.59.0"

# Packages of a model's image, and optionally the excludes, in its folder.
REQUIREMENTS_FILE = "requirements.txt"
EXCLUDE_FILE = "requirements-exclude.txt"
