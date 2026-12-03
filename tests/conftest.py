import pytest

import vhmodels


@pytest.fixture(autouse=True)
def unit_tests_ignore_vhmodels_env(request, monkeypatch):
    if request.node.get_closest_marker("integration") is None:
        for name in ("VHMODELS_RUNTIME", "VHMODELS_DEVICE", "VHMODELS_IMAGE_DIR"):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def load_model_or_skip():
    def load(project, model=None):
        try:
            proxy = vhmodels.load_model(project=project, model=model)
        except RuntimeError as error:
            pytest.skip(str(error))
        backend = getattr(proxy, "backend", None)
        if backend and not (backend.is_runtime_available() and backend.is_available()):
            pytest.skip(f"No Apptainer image for '{project}' at {backend.image_path}.")
        return proxy

    return load
