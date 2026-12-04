"""Catalog tests on made-up models and stand-in model cards, so they run offline."""

import pytest

from vhmodels.models import catalog

COMPLETE = {
    "license": "mit",
    "modality": "proteins",
    "citation": "https://doi.org/10.0000/example",
    "developer": "Doe et al.",
    "gated": False,
}


@pytest.fixture
def registry(make_registry):
    own = {"type": "huggingface", "repo_id": "virtual-human-chc/{variant}"}
    return make_registry(
        {
            "own": {
                "card": {"repo_id": "virtual-human-chc/{variant}"},
                "sources": {"weights": own},
                "variants": {"own_a": {"params": "8M"}, "own_b": {}},
            },
            "external": {
                "card": {
                    "repo_id": "lab/external",
                    "overrides": {"modality": "histology", "developer": "Lab"},
                },
                # Both variants share the card.
                "variants": {"ext_a": {}, "ext_b": {}},
            },
        }
    )


def _fetch(cards):
    """A card reader returning ``cards[repo_id]``, else a complete card."""

    def fetch(repo_id):
        fetch.calls.append(repo_id)
        card = cards.get(repo_id, COMPLETE)
        if isinstance(card, Exception):
            raise card
        return dict(card)

    fetch.calls = []
    return fetch


def test_collect_reads_each_card_once_and_applies_overrides(registry):
    fetch = _fetch({})
    models, problems = catalog.collect(registry, fetch)

    assert problems == []
    assert sorted(fetch.calls) == [
        "lab/external",
        "virtual-human-chc/own_a",
        "virtual-human-chc/own_b",
    ]
    external = next(model for model in models if model.project == "external")
    assert external.values("modality") == ["histology"]
    assert external.values("license") == ["mit"]


def test_collect_reports_incomplete_and_unreadable_cards(registry):
    empty = {"gated": False}
    fetch = _fetch(
        {
            "virtual-human-chc/own_a": empty,
            "virtual-human-chc/own_b": OSError("404"),
            "lab/external": empty,
        }
    )

    _, problems = catalog.collect(registry, fetch)

    messages = {problem.message: problem.level for problem in problems}
    assert messages == {
        "virtual-human-chc/own_a: card metadata lacks "
        "license, vh_modality, vh_citation, vh_developer": "error",
        "virtual-human-chc/own_b: cannot read the card (404)": "error",
        # The overrides cover modality and developer.
        "lab/external: no license, citation; add them to card.overrides "
        "in external's model.json": "warning",
    }


def test_unused_repos_lists_org_repos_without_a_manifest(registry):
    repos = ["virtual-human-chc/own_a", "virtual-human-chc/forgotten"]
    problems = catalog.unused_repos(registry, repos)
    assert [problem.message for problem in problems] == [
        "virtual-human-chc/forgotten: on Hugging Face but in no manifest"
    ]


def test_render_lists_every_model_and_variant(registry):
    models, _ = catalog.collect(
        registry, _fetch({"lab/external": {**COMPLETE, "gated": True}})
    )
    text = catalog.render(models)
    for model in models:
        assert f"\n## {model.name}\n" in text
        for variant in model.variants:
            assert f"| `{variant.id}` |" in text
    assert "| `own_a` | 8M |" in text
    assert text.count("**Access:** gated") == 1
