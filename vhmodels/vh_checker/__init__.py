"""Model interface, CLI and the Apptainer runtime."""

from .base import BaseModel
from .factory import load_model

__all__ = ["BaseModel", "load_model"]
