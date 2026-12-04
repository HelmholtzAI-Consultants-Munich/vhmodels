"""Unit tests for the Apptainer backend and its Lima wrapping on macOS."""

import pytest

from vhmodels.utils import lima_utils
from vhmodels.vh_checker import backends
from vhmodels.vh_checker.backends import ApptainerBackend


def test_subprocess_env_drops_host_pythonpath_and_binds_home_under_lima(
    monkeypatch, tmp_path
):
    # A host PYTHONPATH would shadow the image's own packages.
    monkeypatch.setenv("PYTHONPATH", "/host/path")
    monkeypatch.setenv("APPTAINERENV_PYTHONPATH", "/host/path")
    monkeypatch.setenv("APPTAINER_BINDPATH", "/data")
    monkeypatch.setattr(backends.Path, "home", lambda: tmp_path)

    env = ApptainerBackend("model.sif", use_lima=False).subprocess_env()
    lima_env = ApptainerBackend("model.sif", use_lima=True).subprocess_env()

    assert "PYTHONPATH" not in env and "APPTAINERENV_PYTHONPATH" not in env
    assert env["APPTAINER_BINDPATH"] == "/data"
    assert lima_env["APPTAINER_BINDPATH"] == f"/data,{tmp_path.resolve()}"


def test_lima_rejects_a_request_cwd_outside_the_shared_home(monkeypatch):
    monkeypatch.setattr(lima_utils, "ensure_lima_instance", lambda: None)
    monkeypatch.setattr(lima_utils, "is_lima_shared_path", lambda path: True)
    backend = ApptainerBackend("model.sif", use_lima=True)
    backend.prepare()
    monkeypatch.setattr(lima_utils, "is_lima_shared_path", lambda path: False)

    with pytest.raises(RuntimeError, match="relative input paths"):
        backend.validate_request_cwd("/unshared/workdir")


def test_instance_commands_run_inside_the_lima_vm(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    backend = ApptainerBackend("/images/model.sif", use_lima=True)

    for command in (
        backend.build_instance_start_command("worker-1", "/tmp/worker.sock"),
        backend.build_instance_request_command("worker-1", "/tmp/worker.sock", 30),
        backend.build_instance_stop_command("worker-1"),
        backend.build_instance_list_command("worker-1"),
    ):
        assert command[:7] == [
            "limactl",
            "shell",
            "--tty=false",
            "--preserve-env",
            "--workdir",
            str(backends.Path.home().resolve()),
            lima_utils.LIMA_INSTANCE,
        ]


def _fake_limactl(monkeypatch, status):
    """Record limactl calls; ``limactl list`` reports the VM in ``status``, or none."""
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        stdout = ""
        if command[:2] == ["limactl", "list"] and status:
            stdout = f'{{"name":"{lima_utils.LIMA_INSTANCE}","status":"{status}"}}\n'
        elif command[0] == "sysctl":
            stdout = "1\n"  # running under Rosetta
        return lima_utils.subprocess.CompletedProcess(command, 0, stdout=stdout)

    monkeypatch.setattr(lima_utils.shutil, "which", lambda executable: "/bin/limactl")
    monkeypatch.setattr(lima_utils.subprocess, "run", run)
    return commands


@pytest.mark.parametrize(("status", "starts"), [("Running", 0), ("Stopped", 1)])
def test_ensure_lima_reuses_an_existing_vm(monkeypatch, status, starts):
    commands = _fake_limactl(monkeypatch, status)
    lima_utils.ensure_lima_instance()
    assert sum(command[1] == "start" for command in commands) == starts


def test_ensure_lima_creates_an_arm64_vm_even_from_rosetta_python(monkeypatch):
    commands = _fake_limactl(monkeypatch, None)
    # An x86_64 Python running under Rosetta on Apple Silicon.
    monkeypatch.setattr(lima_utils.platform, "machine", lambda: "x86_64")

    lima_utils.ensure_lima_instance()

    [start] = [command for command in commands if command[1] == "start"]
    assert "--arch=aarch64" in start and "--rosetta" in start
