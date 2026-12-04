"""Tests for the vh-checker CLI: image builds, image specs and `run`."""

import json
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from vhmodels.utils import lima_utils
from vhmodels.utils.uv_utils import MODEL_PYTHON, RAY_VERSION
from vhmodels.vh_checker import cli, factory


@pytest.fixture(autouse=True)
def isolated_uv_cache(monkeypatch, tmp_path):
    cache_path = tmp_path / "uv-cache"
    monkeypatch.setenv("UV_CACHE_DIR", str(cache_path))
    return cache_path.resolve()


def _invoke(*args):
    return CliRunner().invoke(cli.main, [str(arg) for arg in args])


def _capture_build(monkeypatch, host):
    """Fake the host platform and capture the build command and definition."""
    captured = {}

    def run(command, **kwargs):
        captured.update(command=command, cwd=kwargs["cwd"])
        captured["definition"] = Path(command[-1]).read_text(encoding="utf-8")
        captured["staged"] = (kwargs["cwd"] / "vhmodels" / "models").is_dir()
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(cli, "_determine_current_platform", lambda: host)
    monkeypatch.setattr(cli, "_check_apptainer_installed", lambda: True)
    monkeypatch.setattr(cli.subprocess, "run", run)
    return captured


def _missing_apptainer(*args, **kwargs):
    raise FileNotFoundError


def _failed_build(command, **kwargs):
    raise subprocess.CalledProcessError(1, command)


def _missing_lima():
    raise RuntimeError("Lima is not installed; install it with 'brew install lima'.")


@pytest.mark.parametrize(
    ("host", "existing_output", "patches", "message"),
    [
        ("linux-x86_64", False, {"subprocess.run": _missing_apptainer}, "Apptainer is not installed"),
        ("windows-amd64", False, {}, "or on macOS with Lima"),
        ("linux-aarch64", False, {}, "Apptainer images are linux-x86_64"),
        ("linux-x86_64", True, {"_check_apptainer_installed": lambda: True}, "already exists"),
        ("linux-x86_64", False, {"_check_apptainer_installed": lambda: True,
                                 "subprocess.run": _failed_build}, "Failed to build Apptainer image"),
        ("macos-arm64", False, {"ensure_lima_instance": _missing_lima}, "brew install lima"),
        # The output directory is shared with Lima, the uv build cache is not.
        ("macos-arm64", False,
         {"is_lima_shared_path": lambda path, shared=iter([True, False]): next(shared)},
         "uv build cache must be under your home directory"),
    ],
)  # fmt: skip
def test_create_apptainer_image_reports_errors(
    monkeypatch, tmp_path, host, existing_output, patches, message
):
    output_path = tmp_path / "dinobloom.sif"
    if existing_output:
        output_path.touch()
    monkeypatch.setattr(cli, "_determine_current_platform", lambda: host)
    monkeypatch.setattr(lima_utils, "is_lima_shared_path", lambda path: True)
    # Unless a case expects it, neither a build nor a Lima VM may start.
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: pytest.fail("build"))
    monkeypatch.setattr(lima_utils, "ensure_lima_instance", lambda: pytest.fail("Lima"))
    for name, replacement in patches.items():
        if name == "subprocess.run":
            monkeypatch.setattr(cli.subprocess, "run", replacement)
        else:
            target = lima_utils if hasattr(lima_utils, name) else cli
            monkeypatch.setattr(target, name, replacement)

    result = _invoke("create-apptainer-image", "dinobloom", "--output", output_path)

    assert result.exit_code == 1
    assert message in result.output


@pytest.mark.parametrize(
    ("project", "model_dir", "torch_backend", "excludes"),
    [("hyformer", "Hyformer", "cu118", True), ("prottrans", "ProtTrans", None, False)],
)
def test_create_apptainer_image_renders_the_models_definition(
    monkeypatch,
    tmp_path,
    isolated_uv_cache,
    project,
    model_dir,
    torch_backend,
    excludes,
):
    captured = _capture_build(monkeypatch, "linux-x86_64")
    output_path = tmp_path / f"{project}.sif"

    result = _invoke("create-apptainer-image", project, "--output", output_path)

    assert result.exit_code == 0, result.output
    assert captured["command"][:-1] == [
        "apptainer", "build", "--bind", f"{isolated_uv_cache}:/opt/uv-cache",
        str(output_path.resolve()),
    ]  # fmt: skip
    assert captured["staged"]
    definition = captured["definition"]
    for placeholder in (
        "{project}",
        "{model_dir}",
        "{requirements_file}",
        "{torch_backend_arg}",
    ):
        assert placeholder not in definition
    assert f'"cpython-{MODEL_PYTHON}-linux-x86_64-gnu"' in definition
    assert (
        f'models/{model_dir}/requirements.txt "ray[serve]=={RAY_VERSION}" python-multipart'
        in definition
    )
    assert (f"--torch-backend {torch_backend}" in definition) == bool(torch_backend)
    assert (
        f"--excludes /opt/vhmodels-src/vhmodels/models/{model_dir}/requirements-exclude.txt"
        in definition
    ) == excludes


def test_create_apptainer_image_builds_amd64_in_lima_on_macos(monkeypatch, tmp_path):
    captured = _capture_build(monkeypatch, "macos-arm64")
    monkeypatch.setattr(lima_utils, "is_lima_shared_path", lambda path: True)
    monkeypatch.setattr(lima_utils, "ensure_lima_instance", lambda: None)
    output_path = tmp_path / "hyformer.sif"

    result = _invoke("create-apptainer-image", "hyformer", "--output", output_path)

    assert result.exit_code == 0, result.output
    command = captured["command"]
    assert command[0] == "limactl"
    assert "APPTAINER_TMPDIR=/var/tmp" in command
    assert command[command.index("--arch") + 1] == "amd64"
    # Lima's /tmp is a small RAM disk: the build context sits beside the output.
    assert captured["cwd"].parent == output_path.parent


def test_run_forwards_options_and_reports_model_errors(monkeypatch, tmp_path):
    captured = {}

    class FakeModel:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            captured["closed"] = True

        def embed(self, data):
            if data == "fail":
                raise RuntimeError("The Apptainer image does not exist.")
            captured["data"] = data
            return [1, 2, 3]

    def load_model(project, runtime, image_path):
        captured.update(project=project, runtime=runtime, image_path=image_path)
        return FakeModel()

    monkeypatch.setattr(factory, "load_model", load_model)

    result = _invoke(
        "run", "dinobloom", '{"path": "a.bmp"}', "--image-path", tmp_path / "x.sif"
    )
    assert result.exit_code == 0
    assert json.loads(result.output) == [1, 2, 3]
    assert captured == {
        "project": "dinobloom",
        "runtime": "apptainer",
        "image_path": tmp_path / "x.sif",
        "data": {"path": "a.bmp"},
        "closed": True,
    }

    result = _invoke("run", "dinobloom", '"fail"')
    assert result.exit_code == 1
    assert "Error: The Apptainer image does not exist." in result.output


def test_image_spec_lists_build_args_and_rejects_unknown_models():
    result = _invoke("image-spec", "hyformer", "prottrans")

    assert result.exit_code == 0
    hyformer, prottrans = json.loads(result.output)
    assert (hyformer["image"], hyformer["tag"]) == (
        "vhmodels-hyformer",
        f"1.0.0-ray{RAY_VERSION}",
    )
    assert hyformer["build_args"] == {
        "MODEL_DIR": "Hyformer",
        "REQUIREMENTS_FILE": "requirements.txt",
        "EXCLUDE_FILE": "requirements-exclude.txt",
        "TORCH_BACKEND": "cu118",
        "PYTHON_VERSION": MODEL_PYTHON,
        "RAY_VERSION": RAY_VERSION,
    }
    assert (
        prottrans["build_args"]["EXCLUDE_FILE"],
        prottrans["build_args"]["TORCH_BACKEND"],
    ) == ("", "")

    result = _invoke("image-spec", "does-not-exist")
    assert result.exit_code == 1
    assert "not registered" in result.output


def test_image_spec_lists_every_model_by_default_and_the_head():
    # CI builds what `image-spec` without arguments lists.
    result = _invoke("image-spec")
    assert result.exit_code == 0
    assert {spec["id"] for spec in json.loads(result.output)} == set(
        cli.REGISTRY.list_models()
    )

    [head] = json.loads(_invoke("image-spec", "--head").output)
    assert head == {
        "id": "head",
        "model_dir": "",
        "image": "vhmodels-head",
        "tag": f"ray{RAY_VERSION}",
        "build_args": {"PYTHON_VERSION": MODEL_PYTHON, "RAY_VERSION": RAY_VERSION},
    }
