"""Unit tests for the Ray runtime; only the Serve tests need Ray."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

from vhmodels.models.registry import REGISTRY
from vhmodels.vh_checker import factory
from vhmodels.vh_checker.base import BaseModel
from vhmodels.vh_ray import client, envs
from vhmodels.vh_ray.actor import ModelActor, hide_paths

_IMAGE = "/images/vhmodels-model.sif"
_IMAGE_NODES = envs.image_nodes


@pytest.fixture(autouse=True)
def no_image_nodes(monkeypatch):
    monkeypatch.setattr(envs, "image_nodes", lambda: False)


def _persistent_fake():
    path = Path(__file__).parent / "fixtures" / "persistent_worker" / "model.py"
    spec = importlib.util.spec_from_file_location("persistent_fake_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PersistentFake


# --- load_model and the actor's options --------------------------------------------


def test_load_model_resolves_on_the_host_and_runs_in_the_image(monkeypatch, tmp_path):
    created = []
    resources = {"weights": {"type": "local", "path": "/w"}}
    monkeypatch.setenv("VHMODELS_IMAGE_DIR", str(tmp_path))
    monkeypatch.setattr(
        client, "RayModelProxy", lambda **kwargs: created.append(kwargs)
    )
    monkeypatch.setattr(factory, "_resolve_resources", lambda p, m: (m, resources))

    with pytest.raises(RuntimeError, match="vhmodels-hyformer.sif' does not exist"):
        factory.load_model("hyformer", runtime="ray")
    (tmp_path / "vhmodels-hyformer.sif").touch()
    factory.load_model(
        "hyformer",
        model="hyformer_molecules_8M",
        runtime="ray",
        ray_options={"num_cpus": 2},
    )

    assert created == [
        {
            "project": "hyformer",
            "model": "hyformer_molecules_8M",
            "resources": resources,
            "load_kwargs": {},
            "ray_options": {"num_cpus": 2},
            "timeout": factory.DEFAULT_TIMEOUT,
            "image_path": (tmp_path / "vhmodels-hyformer.sif").resolve(),
            "model_input": REGISTRY.get_model("hyformer").implementation.input,
        }
    ]


def test_proxies_reject_input_of_the_wrong_shape_before_running():
    model_input = REGISTRY.get_model("hyformer").implementation.input
    proxy = factory.ModelProxy("hyformer", "unused.sif", model_input=model_input)

    # A bare SMILES string would otherwise be split into characters.
    with pytest.raises(ValueError, match="a non-empty list of strings"):
        proxy.embed("CCO")


@pytest.mark.parametrize(
    ("device", "gpu"), [("cuda:1", True), ("auto", False), ("cpu", False)]
)
def test_actor_runs_in_the_image_with_the_models_gpu_share_on_cuda(device, gpu):
    options = client._actor_options("mole", {"device": device}, None, _IMAGE)

    assert options["num_gpus"] == (
        REGISTRY.get_model("mole").ray.num_gpus if gpu else 0
    )
    nv = "--nv " if gpu else ""
    assert options["runtime_env"] == {
        "py_executable": f"apptainer exec {nv}{_IMAGE} /opt/venv/bin/python"
    }


def test_ray_options_override_actor_defaults():
    options = client._actor_options(
        "mole", {"device": "cuda"}, {"num_gpus": 2, "num_cpus": 4}, _IMAGE
    )
    assert (options["num_gpus"], options["num_cpus"]) == (2, 4)


# --- the actor ------------------------------------------------------------------------


def test_hide_paths_removes_driver_directories(monkeypatch, tmp_path):
    script_dir = tmp_path / "examples"
    script_dir.mkdir()
    (tmp_path / "link").symlink_to(script_dir)
    monkeypatch.setattr(
        sys, "path", [str(tmp_path / "link"), "/venv/lib", str(tmp_path)]
    )

    hide_paths([str(script_dir), str(tmp_path)])

    assert sys.path == ["/venv/lib"]


def test_model_actor_serves_the_model_like_a_worker(monkeypatch, tmp_path):
    # ModelActor is a plain class, so the fixture model runs in-process.
    monkeypatch.setattr(
        BaseModel, "get_class", staticmethod(lambda p: _persistent_fake())
    )
    driver_dir = tmp_path / "driver"
    driver_dir.mkdir()
    monkeypatch.setattr(sys, "path", [str(driver_dir), *sys.path])
    caller_cwd = os.getcwd()

    actor = ModelActor("fake", "tiny", {"w": 1}, {"device": "cpu"}, [str(driver_dir)])
    first = actor.embed(["a"], cwd=str(tmp_path), batch_size=2)["output"]
    second = actor.embed(["b"])["output"]

    assert str(driver_dir) not in sys.path
    assert (first["model"], first["resources"], first["load_kwargs"]) == (
        "tiny",
        {"w": 1},
        {"device": "cpu"},
    )
    assert first["kwargs"] == {"batch_size": 2}
    assert os.path.realpath(first["cwd"]) == os.path.realpath(tmp_path)
    assert second["cwd"] == os.getcwd() == caller_cwd
    assert first["load_id"] == second["load_id"]


# --- image nodes (Kubernetes) ---------------------------------------------------------


@pytest.mark.parametrize(("device", "gpu"), [("cuda:0", True), ("auto", False)])
def test_image_nodes_place_the_actor_by_label(device, gpu):
    options = client._actor_options("mole", {"device": device}, {"num_cpus": 2})

    # The node's own Python is the model environment: no runtime_env.
    assert options == {
        "label_selector": {"vhmodels/project": "mole"},
        "num_gpus": REGISTRY.get_model("mole").ray.num_gpus if gpu else 0,
        "num_cpus": 2,
    }


@pytest.mark.parametrize(
    ("labels", "detected"), [({"vhmodels/image-nodes": "true"}, True), ({}, False)]
)
def test_image_nodes_are_detected_by_the_head_label(monkeypatch, labels, detected):
    fake_ray = type(sys)("ray")
    fake_ray.is_initialized = lambda: True
    fake_ray.nodes = lambda: [
        {"Alive": True, "Labels": labels},
        {"Alive": True, "Labels": {}},
    ]
    monkeypatch.setitem(sys.modules, "ray", fake_ray)

    assert _IMAGE_NODES() is detected


def test_image_nodes_leave_the_sources_to_the_actor(monkeypatch):
    resources = {"weights": {"type": "local", "path": "/node/weights"}}
    monkeypatch.setattr(envs, "image_nodes", lambda: True)
    monkeypatch.setattr(
        BaseModel, "get_class", staticmethod(lambda p: _persistent_fake())
    )
    monkeypatch.setattr(factory, "_resolve_resources", pytest.fail)

    # The driver resolves nothing and passes no image ...
    assert factory.resolve_ray_model("mole") == ("default", None, None)
    with pytest.raises(ValueError, match="image_path"):
        factory.resolve_ray_model("mole", image_path="/i/m.sif")
    # ... and the actor resolves the sources on its node.
    monkeypatch.setattr(factory, "_resolve_resources", lambda p, m: (m, resources))
    assert (
        ModelActor("fake", "tiny", None).embed(["a"])["output"]["resources"]
        == resources
    )


# --- Ray Serve ----------------------------------------------------------------------


def test_serve_build_app_runs_the_replica_in_the_model_image(monkeypatch):
    pytest.importorskip("ray.serve")
    from vhmodels.vh_ray.serve import deployment

    bound = []

    class FakeDeployment:
        def options(self, **options):
            bound.append(options)
            return self

        def bind(self, *args):
            bound.append(args)
            return "app"

    monkeypatch.setattr(deployment, "ModelDeployment", FakeDeployment())
    monkeypatch.setattr(
        deployment, "resolve_ray_model", lambda p, m: (m, {"w": 1}, _IMAGE)
    )

    app = deployment.build_app(
        {
            "project": "hyformer",
            "model": "v",
            "device": "cuda:0",
            "ray_options": {"num_gpus": 0.5},
        }
    )

    assert app == "app"
    assert bound == [
        {"ray_actor_options": {"runtime_env": envs.image_runtime_env(_IMAGE, True), "num_gpus": 0.5}},
        ("hyformer", "v", {"w": 1}, {"device": "cuda:0"},
         REGISTRY.get_model("hyformer").implementation.input),
    ]  # fmt: skip


@pytest.mark.parametrize(
    "input", [["CCO", "MKTAYIAK"], "/data/molecules.tsv", {"data": "/data/cells.h5ad"}]
)
def test_serve_request_takes_every_input_modality_and_kwargs(input):
    pytest.importorskip("ray.serve")
    from pydantic import ValidationError

    from vhmodels.vh_ray.serve.deployment import ModelRequest, call_model

    request = ModelRequest(input=input, batch_size=2, embedding={"a": [0.5]})

    assert call_model(lambda **kwargs: kwargs, request) == {
        "input": input,
        "batch_size": 2,
        "embedding": {"a": [0.5]},
    }
    with pytest.raises(ValidationError):
        ModelRequest(input=5)


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ValueError("Invalid SMILES"), 400),
        (TypeError("unexpected keyword argument"), 400),
        (FileNotFoundError("missing.tsv"), 400),
        (NotImplementedError(), 501),
        (RuntimeError("CUDA out of memory"), None),  # stays a 500
    ],
)
def test_serve_returns_model_input_errors_as_http_errors(error, status):
    pytest.importorskip("ray.serve")
    from fastapi import HTTPException

    from vhmodels.vh_ray.serve.deployment import ModelRequest, call_model

    def method(**kwargs):
        raise error

    with pytest.raises(HTTPException if status else type(error)) as raised:
        call_model(method, ModelRequest(input=["CCO"]))
    if status:
        assert raised.value.status_code == status
        assert str(error) in raised.value.detail


def test_serve_rejects_input_the_model_does_not_take():
    pytest.importorskip("ray.serve")
    from fastapi import HTTPException

    from vhmodels.vh_ray.serve.deployment import ModelRequest, call_model

    model_input = REGISTRY.get_model("hyformer").implementation.input

    with pytest.raises(HTTPException) as raised:
        call_model(lambda **kwargs: kwargs, ModelRequest(input="CCO"), model_input)

    assert raised.value.status_code == 422
    assert "a non-empty list of strings" in raised.value.detail
