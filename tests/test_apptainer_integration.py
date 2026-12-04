"""Opt-in end-to-end test of the Apptainer worker in a tiny, dependency-free image.

Run with VHMODELS_RUN_APPTAINER_INTEGRATION=1; needs Apptainer, or Lima on macOS."""

import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from vhmodels.models.registry import Registry
from vhmodels.utils import lima_utils
from vhmodels.vh_checker import factory

_FIXTURE = Path(__file__).parent / "fixtures" / "persistent_worker"
_IS_MACOS = platform.system() == "Darwin"
# Caller settings that would change what the image sees.
_APPTAINER_ENV = (
    "APPTAINER_BIND",
    "APPTAINER_BINDPATH",
    "APPTAINER_NV",
    "APPTAINERENV_PYTHONPATH",
    "PYTHONPATH",
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("VHMODELS_RUN_APPTAINER_INTEGRATION") != "1",
        reason="set VHMODELS_RUN_APPTAINER_INTEGRATION=1 to build and run a tiny image",
    ),
]


@pytest.fixture(scope="session")
def tiny_image():
    """Build an image of the fixture model, with vhmodels but no other packages."""
    if _IS_MACOS:
        if shutil.which("limactl") is None:
            pytest.skip("Lima is not installed.")
        lima_utils.ensure_lima_instance()
    elif shutil.which("apptainer") is None:
        pytest.skip("Apptainer is not installed.")

    # On macOS, Lima sees only the home directory.
    with tempfile.TemporaryDirectory(dir=Path.home() if _IS_MACOS else None) as root:
        context, image = Path(root) / "build", Path(root) / "persistent-fake.sif"
        shutil.copytree(
            _FIXTURE.parents[2] / "vhmodels",
            context / "vhmodels",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        shutil.copytree(_FIXTURE, context / "vhmodels" / "models" / "PersistentFake")
        shutil.copy2(_FIXTURE / "apptainer.def", context / "Apptainer.def")
        build = ["apptainer", "build", str(image), "Apptainer.def"]
        if _IS_MACOS:
            build = lima_utils.lima_shell_command(
                [
                    "env",
                    "APPTAINER_TMPDIR=/var/tmp",
                    *build[:2],
                    "--arch",
                    "amd64",
                    *build[2:],
                ],
                context,
            )
        env = {
            key: value for key, value in os.environ.items() if key not in _APPTAINER_ENV
        }
        subprocess.run(build, check=True, cwd=context, env=env)
        yield image


def test_worker_is_reused_restarted_and_cleaned_up(tiny_image, monkeypatch):
    for key in _APPTAINER_ENV:
        monkeypatch.delenv(key, raising=False)
    # A host directory visible in the instance, also where home is not bound.
    shared = tempfile.TemporaryDirectory(dir=Path.home())
    monkeypatch.setenv("APPTAINER_BINDPATH", shared.name)
    monkeypatch.chdir(shared.name)
    monkeypatch.setattr(factory, "_registry", Registry(models_dir=_FIXTURE.parent))

    model = factory.load_model(
        "persistent-fake", model="tiny-variant", image_path=tiny_image, sentinel="kwarg"
    )
    manager, backend = model._process_manager, model.backend
    manager.timeout = 60.0
    names = [manager.instance_name]

    def instance(action, name):
        command = backend._wrap_command(["apptainer", "instance", action, name])
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            env=backend.subprocess_env(),
            timeout=30,
        )

    def listed(name):
        result = instance("list", name)
        assert result.returncode == 0, result.stderr
        return any(line.split()[:1] == [name] for line in result.stdout.splitlines())

    try:
        with model:
            first = model.embed(
                {"records": [1, None, {"unicode": "München"}]}, batch_size=2
            )
            second = model.embed(["second"])
            assert (first["load_id"], first["pid"]) == (
                second["load_id"],
                second["pid"],
            )
            assert [first["embed_count"], second["embed_count"]] == [1, 2]
            assert first["model"] == "tiny-variant"
            assert first["load_kwargs"] == {"sentinel": "kwarg"}
            assert first["kwargs"] == {"batch_size": 2}
            assert listed(names[0])

            # A worker stopped from outside is replaced on the next request.
            assert instance("stop", names[0]).returncode == 0
            with pytest.raises(RuntimeError, match="Model subprocess failed"):
                model.embed({"after": "external stop"})
            names.append(manager.instance_name)
            assert names[1] != names[0] and not listed(names[0])
            restarted = model.embed({"after": "restart"})
            assert restarted["load_id"] != first["load_id"]
            assert restarted["embed_count"] == 1

        assert not listed(names[1])
    finally:
        # Never leak instances, even after a failed assertion.
        for name in names:
            instance("stop", name)
        shared.cleanup()
