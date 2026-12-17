"""Host-side ``load_model()`` and the ``ModelProxy`` for Apptainer."""

import json
import os
from pathlib import Path

from vhmodels.vh_checker.backends import ApptainerBackend
from vhmodels.vh_checker.process_manager import ApptainerProcessManager
from vhmodels.vh_checker.protocol import RESULT_MARKER
from vhmodels.utils.subprocess_utils import run_subprocess as _run_subprocess

DEFAULT_TIMEOUT = 600

# Created lazily: the Registry needs Pydantic, which model workers may lack.
_registry = None


def _get_registry():
    global _registry
    if _registry is None:
        from vhmodels.models.registry import Registry

        _registry = Registry()
    return _registry


def _resolve_resources(project, model):
    """Resolve a variant's manifest and sources on the host (may download files)."""
    return _get_registry().resolve_resources(project, model)


def find_image(project, image_path=None):
    """Return ``image_path``, else ``$VHMODELS_IMAGE_DIR/vhmodels-<project>.sif``, else ``./vhmodels-<project>.sif``."""
    if image_path is None:
        image_dir = os.environ.get("VHMODELS_IMAGE_DIR")
        image_path = Path(image_dir or ".") / f"vhmodels-{project}.sif"
    return Path(image_path).expanduser().resolve()


def resolve_ray_model(project, model=None, image_path=None):
    """Return a Ray model's variant, resources and image (None on image nodes)."""
    from vhmodels.vh_ray import envs

    if envs.image_nodes():
        # The model's image nodes share no filesystem with the driver, so the
        # actor resolves the sources there (resources=None).
        if image_path is not None:
            raise ValueError("image_path cannot be used on a cluster of image nodes.")
        return _get_registry().resolve(project, model).variant, None, None

    image_path = find_image(project, image_path)
    if not image_path.is_file():
        raise RuntimeError(f"Apptainer image '{image_path}' does not exist.")
    variant, resources = _resolve_resources(project, model)
    return variant, resources, image_path


def _fspath(value):
    return os.fspath(value) if isinstance(value, os.PathLike) else value


def check_input(model_input, input):
    """Return ``input`` with paths as ``str``, checked against the manifest's ``implementation.input``, if any."""
    if isinstance(input, list):
        input = [_fspath(item) for item in input]
    elif isinstance(input, dict):
        input = {key: _fspath(value) for key, value in input.items()}
    else:
        input = _fspath(input)
    if model_input is not None:
        model_input.check(input)
    return input


def _extract_frame(stdout, stderr):
    """Extract and decode one RESULT_MARKER-framed JSON value."""

    def _fail(reason):
        raise ValueError(
            f"{reason}\n"
            f"--- subprocess stdout ---\n{stdout}\n"
            f"--- subprocess stderr ---\n{stderr}"
        )

    open_idx = stdout.find(RESULT_MARKER)
    if open_idx == -1:
        _fail("No result marker found in subprocess output (no opening marker).")

    start = open_idx + len(RESULT_MARKER)
    # Last marker, as model data may contain the marker string.
    close_idx = stdout.rfind(RESULT_MARKER)
    if close_idx < start:
        _fail("Result truncated: opening marker present but closing marker missing.")

    chunk = stdout[start:close_idx]
    try:
        parsed = json.loads(chunk)
    except json.JSONDecodeError as e:
        _fail(f"Result frame is not valid JSON ({e}).")

    return parsed


def _unwrap_model_result(parsed, stdout="", stderr=""):
    """Return the value under the model's established ``output`` envelope."""
    if not isinstance(parsed, dict) or "output" not in parsed:
        raise ValueError(
            f"Model result missing 'output' key: {parsed!r}\n"
            f"--- subprocess stdout ---\n{stdout}\n"
            f"--- subprocess stderr ---\n{stderr}"
        )
    return parsed["output"]


class ModelProxy:
    def __init__(
        self,
        project,
        image_path,
        model=None,
        timeout=DEFAULT_TIMEOUT,
        load_kwargs=None,
        model_input=None,
    ):
        self.project = project
        self.model = model
        self.model_input = model_input
        self.image_path = image_path
        self.timeout = timeout
        self.load_kwargs = load_kwargs or {}
        self.backend = ApptainerBackend(image_path)
        self._process_manager = ApptainerProcessManager(
            backend=self.backend,
            project=project,
            model=model,
            load_kwargs=self.load_kwargs,
            timeout=timeout,
            run_subprocess=lambda *args, **kwargs: _run_subprocess(*args, **kwargs),
            extract_frame=lambda *args, **kwargs: _extract_frame(*args, **kwargs),
            resolve_resources=lambda: _resolve_resources(project, model),
        )

    def _ensure_backend_available(self):
        if self._process_manager.is_started:
            return
        if not self.backend.is_available():
            raise RuntimeError(
                f"The Apptainer image '{self.image_path}' does not exist. "
                f"Please run 'vh-checker create-apptainer-image {self.project}' first."
            )
        if not self.backend.is_runtime_available():
            if self.backend.use_lima:
                raise RuntimeError(
                    "Lima is not available. On macOS, install it with "
                    "'brew install lima' and ensure 'limactl' is in PATH."
                )
            raise RuntimeError(
                "The Apptainer executable is not available. Install Apptainer "
                "and ensure 'apptainer' is in PATH."
            )

    def embed(self, input, **kwargs):
        input = check_input(self.model_input, input)
        self._ensure_backend_available()
        raw_result = self._process_manager.embed(
            input=input,
            kwargs=kwargs,
            cwd=Path.cwd(),
        )
        return _unwrap_model_result(raw_result)

    def predict(self, input, embedding=None, **kwargs):
        input = check_input(self.model_input, input)
        self._ensure_backend_available()
        raw_result = self._process_manager.predict(
            input=input,
            embedding=embedding,
            kwargs=kwargs,
            cwd=Path.cwd(),
        )
        return _unwrap_model_result(raw_result)

    def close(self):
        """Release this proxy's persistent worker."""
        self._process_manager.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def load_model(
    project,
    model=None,
    runtime=None,
    image_path=None,
    ray_options=None,
    timeout=DEFAULT_TIMEOUT,
    **load_kwargs,
):
    runtime = runtime or os.environ.get("VHMODELS_RUNTIME", "apptainer")
    if "device" not in load_kwargs and os.environ.get("VHMODELS_DEVICE"):
        load_kwargs["device"] = os.environ["VHMODELS_DEVICE"]
    registry = _get_registry()
    if not registry.has_model(project):
        raise ValueError(f"Model '{project}' not found.")
    model_input = registry.get_model(project).implementation.input

    if runtime == "ray":
        # Ray is an optional extra, so it is only imported for this runtime.
        from vhmodels.vh_ray.client import RayModelProxy

        variant, resources, image_path = resolve_ray_model(project, model, image_path)
        return RayModelProxy(
            project=project,
            model=variant,
            resources=resources,
            load_kwargs=load_kwargs,
            ray_options=ray_options,
            timeout=timeout,
            image_path=image_path,
            model_input=model_input,
        )
    if runtime != "apptainer":
        raise ValueError(f"Unknown runtime '{runtime}'; use 'apptainer' or 'ray'.")
    if ray_options is not None:
        raise ValueError("ray_options can only be used with runtime='ray'.")

    return ModelProxy(
        project=project,
        image_path=str(find_image(project, image_path)),
        model=model,
        timeout=timeout,
        load_kwargs=load_kwargs,
        model_input=model_input,
    )
