---
name: model-embed
description: Runs VH CHC model embeddings (DinoBloom, H-Optimus-0, Hyformer, ProtTrans, MolE, Nicheformer) via vhmodels load_model/embed in per-model Apptainer images. Use when embedding images, proteins, peptides, molecules, or spatial transcriptomics; creating a model image; or after model-search selected a project. Triggers on embed, load_model, create-apptainer-image, vh-checker, vhmodels runtime setup.
---

# VH model embed

`vhmodels` = thin host proxy + **per-model Apptainer image** (torch, RDKit,
CUDA). Images use Ubuntu 24.04 and a uv-managed environment at `/opt/venv`.
Not on PyPI — resolve the package first (same steps as **model-search**).

**Platforms:** Linux and macOS only. No Windows support.

## Agent rules

- **API only:** `vhmodels.load_model`, `vh-checker` — never import `vhmodels.models.*`.
- **Before embed:** use `apptainer --version` on Linux or `limactl --version` on macOS; then `vh-checker create-apptainer-image <project>`.
- **Host requirements:** Apptainer on Linux/HPC; Lima on macOS. Host uv is not required.
- v0.1: **`embed`** for all models; `predict` only for MolE; `generate` is a stub.
- First run: large downloads + GPU optional — warn user.
- **Docker not supported.**

## Workflow

```
package OK  →  apptainer or lima  →  create-apptainer-image  →  load_model  →  embed
```

1. **Package** — `vh-checker list` works? Stop. Else `pip install -e "<repo_root>.[cli]"`. Source: https://github.com/HelmholtzAI-Consultants-Munich/vhmodels/
2. **Runtime** — missing? Read [environment-setup.md](references/environment-setup.md): Apptainer on Linux/HPC, Lima on macOS.
3. **Model image** — `vh-checker create-apptainer-image <project>` writes `vhmodels-<project>.sif` (dependencies in `/opt/venv`).
4. **Embed** — examples below; `load_model` finds `vhmodels-<project>.sif` in `image_path=`, `$VHMODELS_IMAGE_DIR` or the current folder.

Unsure which project? Load **model-search** first.

## Embed

```python
import vhmodels

model = vhmodels.load_model(project="dinobloom", model="s")
model.embed(input="path/to/image.bmp")

model = vhmodels.load_model(project="hyformer", model="hyformer_molecules_50M")
model.embed(input=["CCO", "c1ccccc1"])  # list of SMILES, not a file path

model = vhmodels.load_model(project="prottrans", model="prot_t5_xl_uniref50")
model.embed(input=["MKVILLLLAVVAFGHALCRV", "PRTEINO"])

model = vhmodels.load_model(project="mole")
model.embed(input="examples/mole/data/examples_molecules.tsv")  # chem_name/smiles TSV
model.predict(input="examples/mole/data/examples_molecules.tsv")  # antimicrobial activity

model = vhmodels.load_model(project="hoptimus0")  # gated: needs HF login
model.embed(input="examples/hoptimus0/data/TUM-AACHEHDV.tif")  # 224x224 H&E tile(s)

model = vhmodels.load_model(project="nicheformer")
model.embed(input={
    "technology_mean": "examples/nicheformer/data/xenium_mean_script.npy",
    "data": "examples/nicheformer/data/preprocessed/Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE_outs_sample-1000.h5ad",
}, max_cells=4)  # omit max_cells to embed all cells

model = vhmodels.load_model(project="mole", image_path="/images/vhmodels-mole.sif")
```

Returns a list from subprocess JSON `output`. Example data: `examples/<project>/data/` in the repo.

## Input types

| Project | `embed(input=…)` |
|---------|------------------|
| `dinobloom` | Image path, image directory, or list of paths |
| `hoptimus0` | 224x224 H&E tile path, tile directory, or list of paths |
| `hyformer` | **List of SMILES strings** (molecule variants) or **peptide sequences** (peptide variants) |
| `prottrans` | **List of protein sequences** |
| `mole` | **Path to TSV with `chem_name` and `smiles` columns** |
| `nicheformer` | **Dict** with `technology_mean` (`.npy`) and `data` (`.h5ad`) paths |

## Troubleshooting

| Issue | Action |
|-------|--------|
| No Apptainer/Lima | Follow [environment-setup.md](references/environment-setup.md) |
| SIF missing | `vh-checker create-apptainer-image <project>`, or pass `image_path=` |
| Host import errors | Normal — the model runs in its image |

Optional: embeddings → KG pipeline → suggest **biotope** after user confirms.
