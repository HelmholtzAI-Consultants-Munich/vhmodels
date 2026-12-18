# Virtual-Human-CHC

This repository contains the vhmodels package. Its goal is to unify access to multiple deep learning models developed at Helmholtz Munich.

Each model lives in its own folder with its code, metadata and dependencies,
and runs in its own Apptainer image. The [model catalog](vhmodels/models/README.md)
lists all models and their variants.

## Try it out

MolE, DinoBloom (variant `s`) and Nicheformer run as a demo service, reachable
from campus or VPN without installing anything:

```bash
curl -F input=@examples/mole/data/examples_molecules.tsv https://vhmodels.helmholtz-munich.de/models/mole/predict/files
```

Or in python:

```python
import requests

url = "https://vhmodels.helmholtz-munich.de/models/mole/predict/files"

with open("examples/mole/data/examples_molecules.tsv", "rb") as f:
    response = requests.post(url, files={"input": f}, timeout=1200)

response.raise_for_status()
predictions = response.json()["output"]
```

The [demo page](docs/demo.md) has the example files to download and the
commands for all three models.

> **Note:** The demo is an example of requesting inference from a Kubernetes
> service. For the full package, with Apptainer, Ray and Ray Serve on Slurm or
> Kubernetes, see the guide below.

## Installation

```bash
git clone https://github.com/HelmholtzAI-Consultants-Munich/vhmodels.git
cd vhmodels
pip install -e ".[cli]"
```

## Usage

```python
import vhmodels

with vhmodels.load_model(project="dinobloom", model="s") as model:
    first = model.embed(input="examples/dinobloom/data/001.bmp")
    second = model.embed(input="other.bmp")  # reuses the loaded model
```

- `project` is the model and `model` its variant, as listed in the [catalog](vhmodels/models/README.md) or by `vh-checker list`.
- The model loads on the first `embed()` and stays loaded until the `with` block ends or `model.close()` is called.
- From the shell: `vh-checker run <project> '<input as JSON>' [--runtime ...]`.

## Runtimes

`load_model(..., runtime=...)` chooses where the model runs:

| `runtime` | Install | Prepare a model | Runs on |
| --- | --- | --- | --- |
| `"apptainer"` (default) | Apptainer; on macOS `brew install lima` | `vh-checker create-apptainer-image <project>`, or [pull the image](slurm/README.md#images) | Linux, HPC; macOS on CPU |
| `"ray"` | [docs/ray.md](docs/ray.md) | [docs/ray.md](docs/ray.md) | Slurm, Kubernetes (experimental) |

- **Images**, for both runtimes: `image_path=`, else `$VHMODELS_IMAGE_DIR/vhmodels-<project>.sif`, else `vhmodels-<project>.sif` in the current directory.
- **Defaults from the environment:** `VHMODELS_RUNTIME` for `runtime` and `VHMODELS_DEVICE` for `device`, unless the call passes them.
- **Timeout.** Each request to the model, loading included, fails after 600 s; pass `timeout=` to `load_model` to change it.
- **Apptainer GPUs:** set `APPTAINER_NV=1` to use an NVIDIA GPU. Inputs outside Apptainer's default mounts need `APPTAINER_BINDPATH`, set before the first `embed()`.
- **GHCR.** Every model has an image on GHCR, `ghcr.io/helmholtzai-consultants-munich/vhmodels-<project>`, tagged `ray` (from the `ray` branch).
- **CPU images.** MolE, DinoBloom and Nicheformer also have CPU-only images, `vhmodels-<project>-cpu`, on the shared base `vhmodels-base-cpu` ([Dockerfile.cpu](vhmodels/envs/Dockerfile.cpu), [images-cpu.yaml](.github/workflows/images-cpu.yaml)).

## Examples

Each folder under [`examples/`](examples/) runs one model: `run.py` reads its
input from `data/` beside it. Prepare the model's runtime first. Every
`run.py` also works as `INFERENCE_SCRIPT` in the [Slurm jobs](slurm/README.md).

| Model | Example |
| --- | --- |
| DinoBloom | [`examples/dinobloom/`](examples/dinobloom/) |
| H-Optimus-0 | [`examples/hoptimus0/`](examples/hoptimus0/) |
| Hyformer | [`examples/hyformer/`](examples/hyformer/) |
| MolE | [`examples/mole/`](examples/mole/) |
| Nicheformer | [`examples/nicheformer/`](examples/nicheformer/) |
| ProtTrans | [`examples/prottrans/`](examples/prottrans/) |
| Two models on Ray | [`examples/ray/two_models.py`](examples/ray/two_models.py) |

- **H-Optimus-0** is gated: accept the conditions on its
  [model page](https://huggingface.co/bioptimus/H-optimus-0), then run
  `hf auth login` or set `HF_TOKEN`. Inputs are 224 x 224 H&E tiles at 0.5 µm
  per pixel (one tile, a list or a directory); whole slides are not tiled.
- **MolE** `predict()` embeds the input table itself. To reuse an embedding,
  pass `model.embed(input)` as `predict(input, embedding)`; names and order
  must match the table.

## Adding models

To add your own model, follow the [contribution guide](docs/model_contribution.md).

## Installing AI skills

Use your IDE's plugin or marketplace interface, or copy the contents of the
`skills` directory into the corresponding project directory (for example,
`.cursor/skills/` for Cursor).

For more details:

- [claude code](https://code.claude.com/docs/en/skills)
- [cursor](https://cursor.com/docs/skills)
- [codex](https://developers.openai.com/codex/skills)
