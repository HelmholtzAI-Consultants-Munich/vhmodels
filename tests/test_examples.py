"""Every example runs against a stand-in model and reads inputs that exist."""

import runpy
from pathlib import Path

import pytest

import vhmodels

_EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").glob("*/run.py"))


class _StandInModel:
    """Check that input paths exist; answer with outputs shaped like a model's."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    @staticmethod
    def _count(input):
        """Return the number of inputs after checking that their paths exist."""
        if isinstance(input, dict):
            values = list(input.values())
        else:
            values = input if isinstance(input, list) else [input]
        for value in values:
            assert not Path(value).is_absolute() or Path(value).exists(), value
        return len(input) if isinstance(input, list) else 1

    def embed(self, input, **kwargs):
        return [[0.0]] * self._count(input)

    def predict(self, input, embedding=None, **kwargs):
        self._count(input)
        return {"molecule": 0.5}


@pytest.mark.parametrize("script", _EXAMPLES, ids=lambda path: path.parent.name)
def test_example_runs_on_its_own_data(monkeypatch, tmp_path, script):
    projects = []

    def load_model(project, **kwargs):
        projects.append(project)
        return _StandInModel()

    monkeypatch.setattr(vhmodels, "load_model", load_model)
    monkeypatch.chdir(tmp_path)

    runpy.run_path(str(script), run_name="__main__")

    # Each folder is named after the model it runs.
    assert set(projects) == {script.parent.name}
    assert any((tmp_path / "output").iterdir())
