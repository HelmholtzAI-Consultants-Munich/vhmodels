"""Unit tests for the Apptainer host side: framing, subprocesses, ModelProxy, load_model."""

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

from vhmodels.utils import lima_utils, subprocess_utils
from vhmodels.vh_checker import backends, factory
from vhmodels.vh_checker.factory import (
    _extract_frame,
    _run_subprocess,
    _unwrap_model_result,
    load_model,
)
from vhmodels.vh_checker.protocol import (
    EMBED_MESSAGE_TYPE,
    LOAD_MESSAGE_TYPE,
    MESSAGE_TYPE_KEY,
    PREDICT_MESSAGE_TYPE,
    RESULT_MARKER,
)

_RESOURCES = {"weights": {"type": "local", "path": "/host/weights.bin"}}


@pytest.fixture(autouse=True)
def no_source_downloads(monkeypatch):
    monkeypatch.setattr(
        factory, "_resolve_resources", lambda project, model: (model, _RESOURCES)
    )


def _frame(obj):
    return f"{RESULT_MARKER}{json.dumps(obj)}{RESULT_MARKER}\n"


# --- result framing ------------------------------------------------------------


def test_extract_frame_among_noise():
    # Progress bars and warnings around the frame; the marker inside the data.
    value = f"before {RESULT_MARKER} after"
    stdout = (
        "Downloading model: 100%|####| 1.2G/1.2G\n"
        "Some warning with a stray { brace }\n"
        + _frame({"output": value})
        + "trailing log line\n"
    )
    assert _extract_frame(stdout, "") == {"output": value}


@pytest.mark.parametrize(
    ("stdout", "message"),
    [
        ("just some noise, no markers here", "no opening marker"),
        (RESULT_MARKER + '{"output": [1, 2', "truncated"),
        (f"{RESULT_MARKER}not json{RESULT_MARKER}", "not valid JSON"),
    ],
)
def test_extract_frame_failures_explain_and_include_stderr(stdout, message):
    with pytest.raises(ValueError, match=message) as error:
        _extract_frame(stdout, "boom on stderr")
    assert "boom on stderr" in str(error.value)


def test_unwrap_model_result():
    assert _unwrap_model_result({"output": {"prediction": 42}}) == {"prediction": 42}
    with pytest.raises(ValueError, match="missing 'output' key"):
        _unwrap_model_result({"something_else": 1})


# --- subprocesses ------------------------------------------------------------------


def test_run_subprocess_returns_stdout_and_raises_on_failure():
    stdout, _ = _run_subprocess(
        ["cat"], payload="hello", subprocess_env=None, timeout=10
    )
    assert stdout == "hello"
    with pytest.raises(RuntimeError, match="exit 1"):
        _run_subprocess(
            ["sh", "-c", "exit 1"], payload="", subprocess_env=None, timeout=10
        )


def test_timeout_kills_the_child_process_group(monkeypatch):
    popen_kwargs, signals = {}, []

    class FakeProc:
        pid = 4242
        returncode = None

        def communicate(self, input=None, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("worker", timeout)
            return "", ""

        def wait(self, timeout=None):
            return 0

    def popen(*args, **kwargs):
        popen_kwargs.update(kwargs)
        return FakeProc()

    def killpg(pgid, sig):
        signals.append((pgid, sig))

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(subprocess_utils.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(subprocess_utils.os, "killpg", killpg)

    with pytest.raises(RuntimeError, match="exceeded 1s"):
        _run_subprocess(["worker"], payload="", subprocess_env=None, timeout=1)

    # Without its own session, killpg would signal the caller's group too.
    assert popen_kwargs["start_new_session"] is True
    assert signals[0] == (FakeProc.pid, signal.SIGTERM)


def _alive(pid):
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


def test_terminate_group_kills_descendants_that_ignore_sigterm(tmp_path):
    child_pid_file = tmp_path / "child.pid"
    process = subprocess.Popen(
        [
            "sh",
            "-c",
            '(trap "" TERM; exec sleep 60) & echo $! > "$1"; exec sleep 60',
            "sh",
            str(child_pid_file),
        ],
        start_new_session=True,
    )
    for _ in range(50):
        if child_pid_file.exists() and child_pid_file.read_text().strip():
            break
        time.sleep(0.1)
    child_pid = int(child_pid_file.read_text())

    subprocess_utils.terminate_process_group(process)

    for _ in range(50):
        if not _alive(child_pid):
            return
        time.sleep(0.1)
    os.kill(child_pid, signal.SIGKILL)
    pytest.fail("A child that ignores SIGTERM outlived its process group.")


# --- ModelProxy and load_model -----------------------------------------------------


def _fake_worker(calls):
    """Answer instance commands like Apptainer and a worker would."""

    def run(command, payload, subprocess_env, timeout):
        calls.append((command, payload, subprocess_env))
        if "request" not in command:
            return "", ""
        message = json.loads(payload)
        result = {
            LOAD_MESSAGE_TYPE: None,
            EMBED_MESSAGE_TYPE: {"output": [message.get("input")]},
            PREDICT_MESSAGE_TYPE: {"output": {"embedding": message.get("embedding")}},
        }[message[MESSAGE_TYPE_KEY]]
        return _frame({"ok": True, "result": result}), ""

    return run


def test_model_proxy_runs_every_request_in_one_worker(monkeypatch, tmp_path):
    calls = []
    image = tmp_path / "vhmodels-mole.sif"
    image.touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", "/host/path")
    monkeypatch.setattr(lima_utils, "uses_lima", lambda: False)
    monkeypatch.setattr(
        backends.ApptainerBackend, "is_runtime_available", lambda self: True
    )
    monkeypatch.setattr(factory, "_run_subprocess", _fake_worker(calls))

    with load_model("mole", device="cpu") as model:
        embedding = model.embed("a.tsv")
        prediction = model.predict("b.tsv", embedding, threshold=0.5)

    assert embedding == ["a.tsv"]
    assert prediction == {"embedding": ["a.tsv"]}
    commands = [command for command, _, _ in calls]
    assert commands[0][:4] == ["apptainer", "instance", "start", str(image.resolve())]
    assert sum(command[2] == "start" for command in commands) == 1
    assert commands[-1][:3] == ["apptainer", "instance", "stop"]
    cwd = str(Path.cwd())
    assert [
        json.loads(payload) for command, payload, _ in calls if "request" in command
    ] == [
        {
            MESSAGE_TYPE_KEY: LOAD_MESSAGE_TYPE,
            "project": "mole",
            "model": None,
            "resources": _RESOURCES,
            "load_kwargs": {"device": "cpu"},
        },
        {
            MESSAGE_TYPE_KEY: EMBED_MESSAGE_TYPE,
            "input": "a.tsv",
            "kwargs": {},
            "cwd": cwd,
        },
        {
            MESSAGE_TYPE_KEY: PREDICT_MESSAGE_TYPE,
            "input": "b.tsv",
            "embedding": ["a.tsv"],
            "kwargs": {"threshold": 0.5},
            "cwd": cwd,
        },
    ]
    assert all("PYTHONPATH" not in env for _, _, env in calls)


def test_missing_image_or_apptainer_says_what_to_do(monkeypatch, tmp_path):
    monkeypatch.setattr(lima_utils, "uses_lima", lambda: False)
    image = tmp_path / "mole.sif"
    model = load_model("mole", image_path=image)

    with pytest.raises(RuntimeError, match="create-apptainer-image mole"):
        model.embed("a.tsv")
    image.touch()
    monkeypatch.setattr(backends.shutil, "which", lambda executable: None)
    with pytest.raises(RuntimeError, match="executable is not available"):
        model.embed("a.tsv")


def test_load_model_finds_the_image_and_reads_the_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    here = Path.cwd()
    assert load_model("mole").image_path == str(here / "vhmodels-mole.sif")
    assert load_model("mole", image_path="x.sif").image_path == str(here / "x.sif")

    monkeypatch.setenv("VHMODELS_IMAGE_DIR", str(tmp_path / "images"))
    monkeypatch.setenv("VHMODELS_DEVICE", "cuda:0")
    model = load_model("mole")
    assert model.image_path == str(here / "images" / "vhmodels-mole.sif")
    assert model.load_kwargs == {"device": "cuda:0"}
    assert load_model("mole", device="cpu").load_kwargs == {"device": "cpu"}


def test_load_model_rejects_unknown_runtimes_and_misplaced_options(monkeypatch):
    with pytest.raises(ValueError, match="Unknown runtime 'docker'"):
        load_model("mole", runtime="docker")
    with pytest.raises(ValueError, match="runtime='ray'"):
        load_model("mole", runtime="apptainer", ray_options={"num_gpus": 1})
    monkeypatch.setenv("VHMODELS_RUNTIME", "docker")
    with pytest.raises(ValueError, match="Unknown runtime 'docker'"):
        load_model("mole")
