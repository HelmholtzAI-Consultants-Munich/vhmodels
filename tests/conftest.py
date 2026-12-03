import os

import pytest

import vhmodels


@pytest.fixture(scope="session")
def load_model_or_skip():
    runtime = os.environ.get("VHMODELS_RUNTIME", "apptainer")
    device = os.environ.get("VHMODELS_DEVICE", "auto")

    def load(project, model=None):
        try:
            proxy = vhmodels.load_model(
                project=project, model=model, runtime=runtime, device=device
            )
        except RuntimeError as error:
            pytest.skip(str(error))
        backend = getattr(proxy, "backend", None)
        if backend and not (backend.is_runtime_available() and backend.is_available()):
            pytest.skip(f"No {runtime} environment for '{project}'.")
        return proxy

    return load
