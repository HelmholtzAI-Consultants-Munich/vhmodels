# Adding models

Thank you for adding your model to `vhmodels`! The steps:

1. [Upload the weights](#step-1-upload-the-weights)
2. [Write the model card](#step-2-write-the-model-card)
3. [Add the model folder](#step-3-add-the-model-folder)
4. [Add example data](#step-4-add-example-data)
5. [Add an example script](#step-5-add-an-example-script)
6. [Update the catalog](#step-6-update-the-catalog)

The [Reference](#reference) at the end describes the manifest fields in detail.

## Step 1: Upload the weights

Upload the weights to Hugging Face in a format that loads easily
([overview of formats](https://huggingface.co/blog/ngxson/common-ai-model-formats)).

## Step 2: Write the model card

The Hugging Face model card describes your model. Include:

- **Short description:** an overview of the model.
- **Model versions** (if any): the available variants.
- **Long description:** the model in depth.
- **Input:** a description, the format (shape and data type, or columns for tables) and an example input file.
- **Model:** the modality (e.g. chemical compounds or images), the scale (e.g. one image, or a compound and a bacterial strain), what the model does with the input, and the training data and publication, if any.
- **Output:** a description and the format (shape and data type, or columns for tables).
- **Installation:** the model's runtime requirements.
- **Example:** inference code.
- **References** and **Copyright**.

Start the card with this metadata header, which the catalog reads
([card keys](#model-card)):

```yaml
---
license: apache-2.0
vh_modality: proteins
vh_citation: https://doi.org/10.xxxx/xxxxx
vh_developer: Doe et al. (Example Lab, Helmholtz Munich)
---
```

## Step 3: Add the model folder

```text
vhmodels/models/YourModel/
├── model.json                              what all variants share
├── manifests/
│   └── default.json                        one file per variant
├── model.py                                loads and runs the model
├── environment.linux-x86_64.yml            Conda environment
├── requirements.linux-x86_64.txt           packages for the images and Ray venvs
└── requirements-exclude.linux-x86_64.txt   optional
```

Both JSON files are checked when the model loads; unknown fields are errors.

### model.json

```json
{
    "schema_version": "1.0",
    "model": {
        "id": "<your_model>",
        "version": "1.0.0",
        "description": "short description of <your_model>",
        "homepage": "link to Hugging Face repository"
    },
    "card": { "repo_id": "virtual-human-chc/<your_model>" },
    "implementation": {
        "class_path": "<Your_model>.model.<Your_model>",
        "input": { "type": "sequences" }
    },
    "supported_platforms": ["linux-x86_64"],
    "runtimes": {
        "conda": {
            "env_name": "vhmodels-<your_model>",
            "platforms": {
                "linux-x86_64": { "environment": "environment.linux-x86_64.yml" }
            }
        },
        "uv": {
            "requirements": "requirements.linux-x86_64.txt",
            "torch_backend": "cu126"
        },
        "apptainer": { "platform": "linux-x86_64" },
        "ray": { "num_gpus": 0.25 }
    },
    "sources": {
        "weights": {
            "type": "huggingface",
            "repo_id": "virtual-human-chc/<your_model>"
        }
    }
}
```

- **`implementation.input`** is what `embed` and `predict` take: `sequences`, `file`, `images`, or `named_files` with `keys` ([input types](../vhmodels/models/README.md#input-types)). Other shapes are rejected before your model runs; your model still checks the values (valid SMILES, image size, table columns).
- **`supported_platforms`** must include `linux-x86_64`. Add `macos-arm64`, with its entry under `runtimes.conda.platforms`, only if you also add `environment.macos-arm64.yml`.
- **`runtimes.uv`** is the dependency spec of the images and Ray venvs; `runtimes.apptainer` needs it. `torch_backend` (optional) selects the uv PyTorch backend. `exclude` (optional) names an excludes file.
- **`runtimes.ray.num_gpus`** (optional, default 1) is the model's share of a GPU under Ray, e.g. `0.25` lets four copies share one GPU. Ray uses it for scheduling only; it does not limit GPU memory.
- **`sources`** are the model's resources ([Sources](#sources)). vhmodels downloads them before the model loads.
- **`card`** names the model card for the catalog ([Model card](#model-card)).

### Variant manifests

One file per variant in `manifests/`. `variant` is the `model` argument of
`vhmodels.load_model(project=..., model=<variant>)`. A model with one variant
has `manifests/default.json`, and `model` can be left out.

```json
{
    "variant": "<variant_id>",
    "params": "86M"
}
```

`params` is the parameter count shown in the catalog. A variant adds
`description`, `sources` or `card` only where it differs from `model.json`
([Variants](#variants)).

### Dependencies

- **`environment.linux-x86_64.yml`**: the Conda environment. Use only conda-forge, since the official Anaconda channels are blocked on the HPC. pip packages are allowed, e.g. `torch` for a specific CUDA version. `environment.macos-arm64.yml` is optional.

  ```yaml
  name: vhmodels-<your_model>
  channels:
    - conda-forge
    - nodefaults
  dependencies:
    - # your dependencies, pip dependencies too
  ```

- **`requirements.linux-x86_64.txt`**: the same packages and versions in pip syntax, installable on Python 3.11. List only what the model needs, not `pydantic` or other `vhmodels` dependencies. Ubuntu packages go in both `vhmodels/envs/Apptainer` and `vhmodels/envs/Dockerfile`.
- **`requirements-exclude.linux-x86_64.txt`** (optional): only when a transitive dependency conflicts with a package the model needs, as with Hyformer's legacy `rdkit-pypi`. One requirement per line, with a comment explaining why. Reference it in `runtimes.uv.exclude`.

### model.py

`model.py` builds a working model from the resolved sources in `resources`
([What model.py receives](#what-modelpy-receives)). It never downloads sources
itself or imports the registry. See the existing models for examples.

```python
from vhmodels.vh_checker.base import BaseModel


class YourModel(BaseModel):
    PROJECT = "your_model"

    def __init__(self):
        self.model = None

    def load_model(self, model, resources, **kwargs):
        """Load the variant ``model``, e.g. from resources["weights"]["files"]["checkpoint"]."""

    def embed(self, input, **kwargs):
        """Return {"output": embeddings}, a list of lists, on the CPU."""
        return {"output": embeddings}

    def predict(self, input, **kwargs):
        pass

    def generate(self, input, **kwargs):
        pass
```

## Step 4: Add example data

If needed, add a small input file to `example_data/<YourModel>/`.

## Step 5: Add an example script

Add `examples/<your_model>.py`, following the existing scripts, so the model
runs locally and through the [Slurm jobs](../slurm/README.md). List it in the
README's examples table.

## Step 6: Update the catalog

```bash
vh-checker catalog
```

This rebuilds the [model catalog](../vhmodels/models/README.md) from the
manifests and the model cards. Commit the result, and run it again after
changing a manifest or a model card.

## Reference

### Sources

`sources` is a dict of named resources, each with a `type`:

| `type` | Fields | Resolves to |
| --- | --- | --- |
| `huggingface` | `repo_id`, `revision?`, `files?` | repo id and revision, plus one local path per `files` entry |
| `torch_hub` | `repo`, `revision?`, `entrypoint?` | passed through; `torch.hub.load` manages its own cache |
| `url` | `url`, `sha256?`, `filename?` | one local path, checked against `sha256` if given |
| `git` | `url`, `revision` | a local clone |
| `local` | `path` | a path relative to the model folder |
| `python_package` | `name`, `version?` | passed through; the package must be in the model environment |

- **Hugging Face.** Without `files` (ProtTrans), nothing is downloaded and `from_pretrained()` fetches the repo itself.
- **Pinning.** Use something that never changes: a commit in `revision` for `huggingface` and `git`, a `sha256` for `url`. To upgrade, edit the manifest. A branch name, or a `url` without `sha256`, stays at its first download.
- **Cache.** `git` and `url` sources are cached under `<system temp dir>/vhmodels-sources/`; on a cluster, set `TMPDIR` to shared storage.

### Variants

Strings in `sources` and `card` may contain `{variant}`, replaced by the
variant id, e.g. DinoBloom's `"entrypoint": "dinov2_vit{variant}14"` or
ProtTrans's `"repo_id": "virtual-human-chc/{variant}"`. A variant with other
resources overrides a source by name in its manifest, e.g. ProtTrans's
`manifests/prot_electra_bfd.json` replaces `tokenizer` and `weights`.

### Model card

`card.repo_id` names the Hugging Face model card. The catalog reads four keys
from the card's metadata header:

| Card key | Catalog column | Example |
| --- | --- | --- |
| `license` | License of the weights | `apache-2.0` |
| `vh_modality` | Modality | `proteins` |
| `vh_citation` | Citation, as a DOI or URL | `https://doi.org/10.1038/s41592-025-02814-z` |
| `vh_developer` | Developer | `Koch et al. (Marr Lab, Helmholtz Munich)` |

- **`vh_modality`** is one of `microscopy images`, `histology`, `molecules`, `peptides`, `proteins` or `spatial transcriptomics`. Add a value only for a new modality.
- **Missing keys** are errors for `virtual-human-chc` cards. External cards cannot be edited, so `card.overrides` (`license`, `modality`, `citation`, `developer`) fills their gaps and takes precedence over the card:

  ```json
  "card": {
    "repo_id": "bioptimus/H-optimus-0",
    "overrides": { "modality": "histology", "developer": "Bioptimus", "citation": "https://..." }
  }
  ```

### What model.py receives

`load_model(model, resources, **kwargs)` gets one dict per source name:

| Source type | Resolved dict |
| --- | --- |
| `huggingface` | `{"type", "repo_id", "revision", "files": {name: path}}`; `files` is empty when the source declares none |
| `torch_hub` | `{"type", "repo", "revision", "entrypoint"}` |
| `url` | `{"type", "path", "sha256"}` |
| `git` | `{"type", "path", "revision"}` |
| `local` | `{"type", "path"}` |
| `python_package` | `{"type", "name", "version"}` |
