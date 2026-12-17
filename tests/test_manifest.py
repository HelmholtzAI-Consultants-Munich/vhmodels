"""Tests for the manifest schema, the real manifests, Registry and SourceResolver."""

import ast
import hashlib
import subprocess
import sys
import tempfile
import types
import urllib.request
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from vhmodels.models import discovery
from vhmodels.models.registry import REGISTRY
from vhmodels.models.schema import ModelInput, Ray, Source
from vhmodels.models.source_resolver import SourceResolver
from vhmodels.vh_checker.factory import check_input
from vhmodels.utils.uv_utils import (
    EXCLUDE_FILE,
    MODEL_PYTHON,
    RAY_VERSION,
    REQUIREMENTS_FILE,
)

_SOURCE = TypeAdapter(Source)
_ROOT = Path(__file__).resolve().parents[1]


# --- schema rules ------------------------------------------------------------


@pytest.mark.parametrize("num_gpus", [0, -0.5])
def test_ray_gpu_share_must_be_positive(num_gpus):
    with pytest.raises(ValidationError):
        Ray.model_validate({"num_gpus": num_gpus})


@pytest.mark.parametrize(
    ("spec", "valid", "invalid"),
    [
        ({"type": "sequences"}, ["CCO", "MKTAYIAK"], "CCO"),
        ({"type": "sequences"}, ["CCO"], []),
        ({"type": "file"}, "/data/molecules.tsv", ["/data/molecules.tsv"]),
        ({"type": "images"}, "/data/tiles", 5),
        ({"type": "images"}, ["/data/a.png"], []),
        ({"type": "images"}, ["/data/a.png", "/data/b.png"], {"a": "/data/a.png"}),
        (
            {"type": "named_files", "keys": ["technology_mean", "data"]},
            {"technology_mean": "/data/mean.npy", "data": "/data/cells.h5ad"},
            {"data": "/data/cells.h5ad"},
        ),
    ],
)
def test_model_input_accepts_its_shape_only(spec, valid, invalid):
    model_input = ModelInput.model_validate(spec)
    model_input.check(valid)
    with pytest.raises(ValueError, match="Expected input"):
        model_input.check(invalid)


@pytest.mark.parametrize(
    ("spec", "input", "expected"),
    [
        ({"type": "file"}, Path("/data/molecules.tsv"), "/data/molecules.tsv"),
        ({"type": "images"}, [Path("/data/a.png")], ["/data/a.png"]),
        (
            {"type": "named_files", "keys": ["data"]},
            {"data": Path("/data/cells.h5ad")},
            {"data": "/data/cells.h5ad"},
        ),
    ],
)
def test_check_input_accepts_paths_as_str(spec, input, expected):
    assert check_input(ModelInput.model_validate(spec), input) == expected


@pytest.mark.parametrize(
    "spec", [{"type": "named_files"}, {"type": "file", "keys": ["data"]}]
)
def test_model_input_keys_only_for_named_files(spec):
    with pytest.raises(ValidationError, match="input.keys"):
        ModelInput.model_validate(spec)


@pytest.mark.parametrize("revision", [{}, {"revision": ""}])
def test_git_source_requires_a_revision(revision):
    with pytest.raises(ValidationError):
        _SOURCE.validate_python(
            {"type": "git", "url": "https://x.test/r.git", **revision}
        )


# --- the repository's own models and pins --------------------------------------


@pytest.mark.parametrize("project", sorted(discovery.discover()))
def test_real_model_manifest_is_valid_and_complete(project):
    # The Registry skips an invalid manifest with a warning; here it fails.
    assert REGISTRY.has_model(project)
    manifest = REGISTRY.get_model(project)
    assert manifest.implementation.input is not None
    model_dir = Path(manifest.model_dir)
    assert (model_dir / REQUIREMENTS_FILE).is_file()
    # The image build reads only these two names; any other would be ignored.
    assert {path.name for path in model_dir.glob("*.txt")} <= {
        REQUIREMENTS_FILE,
        EXCLUDE_FILE,
    }
    variants = REGISTRY.list_variants(project)
    assert variants
    for variant in variants:
        assert REGISTRY.resolve(project, variant).card is not None, variant


def test_model_python_and_ray_match_the_repository():
    assert (_ROOT / ".python-version").read_text().strip() == MODEL_PYTHON
    pyproject = (_ROOT / "pyproject.toml").read_text()
    assert f'ray = ["ray[default,serve]=={RAY_VERSION}"]' in pyproject


@pytest.mark.parametrize(
    ("modules", "forbidden"),
    [
        # Imported by the worker inside images, which may lack Pydantic.
        (["vhmodels.models.discovery", "vhmodels.vh_checker.base",
          "vhmodels.vh_checker.worker"], {"pydantic"}),
        # Imported inside every image; Ray is an optional extra on the host.
        (["vhmodels", "vhmodels.vh_ray.actor", "vhmodels.vh_ray.envs"],
         {"pydantic", "ray"}),
    ],
)  # fmt: skip
def test_worker_side_modules_stay_dependency_free(modules, forbidden):
    code = (
        f"import sys; import {', '.join(modules)}; "
        f"loaded = {forbidden!r} & set(sys.modules); assert not loaded, loaded"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "model_file", sorted(discovery.models_dir().glob("*/model.py"))
)
def test_model_code_leaves_resolution_to_the_host(model_file):
    tree = ast.parse(model_file.read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    forbidden = {
        "pydantic",
        "vhmodels.models.registry",
        "vhmodels.models.source_resolver",
    }
    assert not imported & forbidden


# --- discovery and Registry, on made-up models ---------------------------------


def test_discovery_skips_unparsable_manifests(tmp_path):
    good = tmp_path / "Good"
    good.mkdir()
    (good / "model.json").write_text(
        '{"model": {"id": "good"}, "implementation": {"class_path": "Good.model.Good"}}'
    )
    (tmp_path / "Bad").mkdir()
    (tmp_path / "Bad" / "model.json").write_text("{not valid json")

    assert set(discovery.discover(tmp_path)) == {"good"}
    assert discovery.find_class_path("good", tmp_path) == "Good.model.Good"
    with pytest.raises(KeyError):
        discovery.find_class_path("bad", tmp_path)


def test_registry_selects_variants(make_registry):
    registry = make_registry(
        {"solo": {}, "multi": {"variants": {"a": {}, "b": {"description": "B"}}}}
    )

    assert registry.resolve("solo").variant == "default"
    with pytest.raises(ValueError, match="requires a variant"):
        registry.resolve("multi")
    with pytest.raises(ValueError, match="Unknown variant"):
        registry.resolve("multi", "c")
    with pytest.raises(ValueError, match="not registered"):
        registry.resolve("missing")
    # A variant without its own description falls back to the model's.
    assert registry.resolve("multi", "a").description == "multi"
    assert registry.resolve("multi", "b").description == "B"


def test_registry_substitutes_the_variant_and_lets_variants_override(make_registry):
    template = {
        "type": "huggingface",
        "repo_id": "org/{variant}",
        "files": {"w": "{variant}.bin"},
    }
    other = {"type": "huggingface", "repo_id": "org/other"}
    registry = make_registry(
        {
            "multi": {
                "card": {"repo_id": "org/{variant}"},
                "sources": {"weights": template, "tokenizer": template},
                "variants": {
                    "small": {},
                    "odd": {
                        "sources": {"tokenizer": other},
                        "card": {"repo_id": "org/odd-card"},
                    },
                },
            }
        }
    )

    small = registry.resolve("multi", "small")
    assert small.sources["weights"].repo_id == "org/small"
    assert small.sources["weights"].files == {"w": "small.bin"}
    assert small.card.repo_id == "org/small"
    odd = registry.resolve("multi", "odd")
    assert odd.sources["weights"].repo_id == "org/odd"
    assert odd.sources["tokenizer"].repo_id == "org/other"
    assert odd.card.repo_id == "org/odd-card"


# --- SourceResolver ----------------------------------------------------------------


def test_resolve_passes_sources_through_and_downloads_only_declared_files(monkeypatch):
    downloads = []
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = lambda repo_id, filename, revision: (
        downloads.append(filename) or f"/cache/{filename}"
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    sources = {
        name: _SOURCE.validate_python(source)
        for name, source in {
            "weights": {
                "type": "huggingface",
                "repo_id": "org/m",
                "files": {"ckpt": "m.bin"},
            },
            # transformers resolves a repo without files itself.
            "tokenizer": {"type": "huggingface", "repo_id": "org/t"},
            "code": {"type": "torch_hub", "repo": "org/hub", "entrypoint": "vit"},
            "package": {"type": "python_package", "name": "pkg"},
        }.items()
    }

    resources = SourceResolver().resolve(sources)

    assert downloads == ["m.bin"]
    assert resources["weights"]["files"] == {"ckpt": "/cache/m.bin"}
    assert resources["tokenizer"]["files"] == {}
    assert resources["code"]["entrypoint"] == "vit"
    assert resources["package"]["name"] == "pkg"


def test_resolve_local_source_relative_to_model_dir(tmp_path):
    (tmp_path / "weights.bin").write_bytes(b"data")
    present = _SOURCE.validate_python({"type": "local", "path": "weights.bin"})
    missing = _SOURCE.validate_python({"type": "local", "path": "missing.bin"})

    resolved = SourceResolver().resolve({"weights": present}, model_dir=tmp_path)

    assert resolved["weights"]["path"] == str(tmp_path / "weights.bin")
    with pytest.raises(FileNotFoundError):
        SourceResolver().resolve({"weights": missing}, model_dir=tmp_path)


def _sha256(content):
    return hashlib.sha256(content).hexdigest()


def _url(url="https://x.test/weights.bin", sha256=None):
    return _SOURCE.validate_python({"type": "url", "url": url, "sha256": sha256})


def _git(revision, url="https://x.test/repo.git"):
    return _SOURCE.validate_python({"type": "git", "url": url, "revision": revision})


def _published(tmp_path, kind):
    """Cache entries a resolve published: url/<key>/<file> or git/<clone>."""
    cache = tmp_path / "vhmodels-sources" / kind
    pattern = "*/*" if kind == "url" else "*"
    # Temporary downloads and clones start with a dot.
    return sorted(p for p in cache.glob(pattern) if not p.name.startswith("."))


def test_resolve_url_caches_only_verified_downloads(monkeypatch, tmp_path):
    served = []  # what each download writes; an exception fails it

    def download(url, path):
        content = served.pop(0)
        path.write_bytes(b"partial")
        if isinstance(content, Exception):
            raise content
        path.write_bytes(content)

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(urllib.request, "urlretrieve", download)
    resolve = SourceResolver()._resolve_url
    source = _url(sha256=_sha256(b"good"))

    # Neither an interrupted download nor a wrong checksum leaves a file.
    served += [OSError("interrupted"), b"bad"]
    with pytest.raises(OSError):
        resolve(source)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        resolve(source)
    assert _published(tmp_path, "url") == []

    # A verified file is reused; a damaged one is downloaded again.
    served += [b"good", b"good"]
    path = Path(resolve(source)["path"])
    assert resolve(source)["path"] == str(path) and len(served) == 1
    path.write_bytes(b"damaged")
    assert Path(resolve(source)["path"]).read_bytes() == b"good"
    assert _published(tmp_path, "url") == [path]
    assert served == []

    # The cache key includes the URL and the checksum.
    served += [b"v1", b"v2"]
    assert resolve(_url("https://x.test/v1/weights.bin"))["path"] != str(path)
    assert resolve(_url(sha256=_sha256(b"v2")))["path"] != str(path)


def test_resolve_git_clones_once_per_url_and_revision(monkeypatch, tmp_path):
    commands = []
    fail_checkouts = [True]

    def run(command, check):
        commands.append(command[1] if command[1] != "-C" else command[3])
        if command[1] == "clone":
            (Path(command[-1]) / ".git").mkdir()
        elif fail_checkouts and fail_checkouts.pop():
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(subprocess, "run", run)
    resolve = SourceResolver()._resolve_git

    # A failed checkout leaves no cached clone behind.
    with pytest.raises(subprocess.CalledProcessError):
        resolve(_git("v1"))
    assert _published(tmp_path, "git") == []

    first = resolve(_git("v1"))
    assert resolve(_git("v1")) == first
    paths = {
        first["path"],
        resolve(_git("v2"))["path"],
        resolve(_git("v1", "https://x.test/two/repo.git"))["path"],
    }
    assert len(paths) == 3
    assert commands == ["clone", "checkout"] * 4
