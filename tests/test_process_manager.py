"""Tests for the persistent model worker and its host-side lifecycle manager."""

import json
import os
import re

import pytest

from vhmodels.vh_checker import worker
from vhmodels.vh_checker.process_manager import (
    ApptainerProcessManager,
    ModelWorkerError,
)
from vhmodels.vh_checker.protocol import (
    EMBED_MESSAGE_TYPE as EMBED,
    LOAD_MESSAGE_TYPE as LOAD,
    MESSAGE_TYPE_KEY as TYPE,
    PREDICT_MESSAGE_TYPE as PREDICT,
)


# --- the worker inside the image ------------------------------------------------


def test_worker_loads_once_and_survives_model_errors(monkeypatch, tmp_path):
    loads = []

    class Model:
        def load_model(self, model_name, resources, **kwargs):
            loads.append((model_name, resources, kwargs))

        def embed(self, input, **kwargs):
            if input == "bad":
                raise ValueError("input rejected")
            return {"output": [input, kwargs, os.getcwd()]}

        def predict(self, input, embedding, **kwargs):
            return {"output": [input, embedding]}

    monkeypatch.setattr(worker.BaseModel, "get_class", staticmethod(lambda p: Model))
    dispatcher = worker.ModelWorker()
    caller_cwd = os.getcwd()

    dispatcher.handle(
        {TYPE: LOAD, "project": "p", "model": "v", "resources": {"w": 1},
         "load_kwargs": {"device": "cpu"}}
    )  # fmt: skip
    embedded = dispatcher.handle(
        {TYPE: EMBED, "input": "x", "kwargs": {"batch_size": 2}, "cwd": str(tmp_path)}
    )
    with pytest.raises(ValueError, match="input rejected"):
        dispatcher.handle({TYPE: EMBED, "input": "bad"})
    predicted = dispatcher.handle({TYPE: PREDICT, "input": "y", "embedding": [0.5]})

    assert loads == [("v", {"w": 1}, {"device": "cpu"})]
    # Each request runs in its caller's directory, then the worker returns.
    assert embedded["output"][:2] == ["x", {"batch_size": 2}]
    assert os.path.realpath(embedded["output"][2]) == os.path.realpath(tmp_path)
    assert os.getcwd() == caller_cwd
    assert predicted == {"output": ["y", [0.5]]}
    with pytest.raises(RuntimeError, match="already has a loaded model"):
        dispatcher.handle({TYPE: LOAD, "project": "other"})


# --- the host-side manager --------------------------------------------------------


class FakeBackend:
    image_path = "/images/fake-model.sif"

    def __init__(self):
        self.prepare_calls = 0

    def prepare(self):
        self.prepare_calls += 1

    def subprocess_env(self):
        return {}

    def validate_request_cwd(self, cwd):
        pass

    def build_instance_start_command(self, name, socket_path):
        return ["start", name]

    def build_instance_request_command(self, name, socket_path, timeout):
        return ["request", name]

    def build_instance_stop_command(self, name):
        return ["stop", name]

    def build_instance_list_command(self, name):
        return ["list", name]


class FakeApptainer:
    """Answer the manager's commands like Apptainer and a worker would."""

    def __init__(self):
        self.operations = []  # "start", "load", "embed", "stop", "list" in order
        self.errors = {}  # operation -> errors to raise, one per call
        self.listed = True  # whether `instance list` still shows the worker

    def run(self, command, payload, environment, timeout):
        operation = command[0]
        if operation == "request":
            message = json.loads(payload)
            operation = message[TYPE]
        self.operations.append(operation)
        if self.errors.get(operation):
            raise self.errors[operation].pop(0)
        if operation == "list":
            return (command[1] if self.listed else ""), ""
        if operation == LOAD:
            return json.dumps({"ok": True, "result": None}), ""
        if operation == EMBED and message["input"] == "bad":
            return json.dumps({"ok": False, "error": "ValueError: bad input"}), ""
        if operation == EMBED:
            return json.dumps({"ok": True, "result": {"output": message["input"]}}), ""
        return "", ""


def _manager(project="generic-model", timeout=15, run=None):
    return ApptainerProcessManager(
        backend=FakeBackend(),
        project=project,
        model="variant",
        load_kwargs={},
        timeout=timeout,
        run_subprocess=run,
        extract_frame=lambda stdout, stderr: json.loads(stdout),
    )


@pytest.fixture
def managed():
    apptainer = FakeApptainer()
    manager = _manager(run=apptainer.run)
    yield manager, apptainer
    apptainer.errors.clear()
    manager.close()


def test_manager_starts_and_loads_once_for_many_requests(managed, tmp_path):
    manager, apptainer = managed

    assert manager.embed("a", cwd=tmp_path) == {"output": "a"}
    assert manager.embed("b") == {"output": "b"}

    assert apptainer.operations == ["start", LOAD, EMBED, EMBED]
    assert manager.backend.prepare_calls == 1


def test_model_error_keeps_the_worker_loaded(managed):
    manager, apptainer = managed

    with pytest.raises(ModelWorkerError, match="bad input"):
        manager.embed("bad")
    assert manager.embed("good") == {"output": "good"}

    assert apptainer.operations == ["start", LOAD, EMBED, EMBED]


def test_failures_stop_the_worker_and_the_next_request_restarts_it(managed):
    manager, apptainer = managed
    apptainer.errors = {
        "start": [RuntimeError("start failed")],
        EMBED: [RuntimeError("relay exited")],
    }

    with pytest.raises(RuntimeError, match="start failed"):
        manager.embed("a")
    name = manager.instance_name
    with pytest.raises(RuntimeError, match="relay exited"):
        manager.embed("b")
    assert not manager.is_started and manager.instance_name != name
    assert manager.embed("c") == {"output": "c"}

    assert apptainer.operations == [
        "start", "stop",
        "start", LOAD, EMBED, "stop",
        "start", LOAD, EMBED,
    ]  # fmt: skip


@pytest.mark.parametrize("listed", [False, True])
def test_a_failed_stop_blocks_restart_only_while_the_worker_exists(managed, listed):
    manager, apptainer = managed
    manager.embed("a")
    apptainer.errors = {
        EMBED: [RuntimeError("relay exited")],
        "stop": [RuntimeError("stop failed")],
    }
    apptainer.listed = listed

    with pytest.raises(RuntimeError, match="relay exited"):
        manager.embed("b")

    if listed:
        with pytest.raises(RuntimeError, match="could not be stopped"):
            manager.embed("c")
    else:
        # A worker that vanished (e.g. a node reboot) counts as stopped.
        assert manager.embed("c") == {"output": "c"}


def test_stale_image_error_explains_how_to_rebuild(managed):
    manager, apptainer = managed
    apptainer.errors = {
        LOAD: [RuntimeError("No module named vhmodels.vh_checker.worker")]
    }

    with pytest.raises(RuntimeError, match="built before persistent") as error:
        manager.embed("a")
    assert "vh-checker create-apptainer-image generic-model" in str(error.value)


def test_close_is_idempotent_and_final(managed):
    manager, apptainer = managed
    manager.embed("a")

    manager.close()
    manager.close()

    assert apptainer.operations.count("stop") == 1
    with pytest.raises(RuntimeError, match="manager is closed"):
        manager.embed("b")


@pytest.mark.parametrize("timeout", [0, float("nan")])
def test_manager_rejects_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="positive, finite"):
        _manager(timeout=timeout)


def test_instance_and_socket_names_are_safe_bounded_and_unique():
    project = "../../ Model name with spaces, punctuation! and 🧪" * 4
    first, second = _manager(project), _manager(project)

    assert first.instance_name != second.instance_name
    for manager in (first, second):
        assert re.fullmatch(r"[A-Za-z0-9_.-]+", manager.instance_name)
        assert manager.socket_path == f"/tmp/{manager.instance_name}.sock"
        # Linux limits a socket path to 108 bytes including the NUL.
        assert len(os.fsencode(manager.socket_path)) < 108
