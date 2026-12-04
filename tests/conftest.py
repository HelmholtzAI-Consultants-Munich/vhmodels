import json

import pytest

from vhmodels.models.registry import Registry


@pytest.fixture(autouse=True)
def unit_tests_ignore_vhmodels_env(request, monkeypatch):
    if request.node.get_closest_marker("integration") is None:
        for name in ("VHMODELS_RUNTIME", "VHMODELS_DEVICE", "VHMODELS_IMAGE_DIR"):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture
def make_registry(tmp_path):
    """Write made-up model folders and return their Registry."""

    def make(models):
        for project, fields in models.items():
            fields = dict(fields)
            variants = fields.pop("variants", {"default": {}})
            folder = tmp_path / project
            (folder / "manifests").mkdir(parents=True)
            manifest = {
                "schema_version": "2.0",
                "model": {"id": project, "version": "1.0.0", "description": project},
                "implementation": {"class_path": f"{project}.model.Model"},
                **fields,
            }
            (folder / "model.json").write_text(json.dumps(manifest))
            for variant, variant_fields in variants.items():
                (folder / "manifests" / f"{variant}.json").write_text(
                    json.dumps({"variant": variant, **variant_fields})
                )
        return Registry(models_dir=tmp_path)

    return make
