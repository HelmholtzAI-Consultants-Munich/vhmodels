"""Where a model's Ray actor runs: its Apptainer image, or its image's nodes on Kubernetes."""

import os
import shlex
from pathlib import Path


def image_dir_path(project):
    """Return the model's image in ``$VHMODELS_IMAGE_DIR``, or None if that is unset."""
    root = os.environ.get("VHMODELS_IMAGE_DIR")
    if not root:
        return None
    return Path(root).expanduser().resolve() / f"vhmodels-{project}.sif"


def image_nodes():
    """Whether each model runs on Ray nodes started from its OCI image (Kubernetes)."""
    return os.environ.get("VHMODELS_IMAGE_NODES") == "1"


def image_node_selector(project):
    """Return the label_selector of the nodes that run the model's image."""
    return {"vhmodels/project": project}


def image_runtime_env(image_path, gpu=False):
    """Return the Ray runtime_env that runs an actor in the model's Apptainer image."""
    command = ["apptainer", "exec", *(["--nv"] if gpu else [])]
    command += [str(image_path), "/opt/venv/bin/python"]
    return {"py_executable": shlex.join(command)}
