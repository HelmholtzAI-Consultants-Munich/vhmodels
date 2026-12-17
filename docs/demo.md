# Demo

MolE, DinoBloom and Nicheformer run at `https://vhmodels.helmholtz-munich.de/vhmodels`,
reachable from campus or VPN. Download a model's example files, then send them
with `curl`.

| Model | Result | Example files |
| --- | --- | --- |
| [MolE](../vhmodels/models/README.md#mole) | Antimicrobial activity of molecules | <a href="../examples/mole/data/examples_molecules.tsv" download>examples_molecules.tsv</a> |
| [DinoBloom](../vhmodels/models/README.md#dinobloom) (`s`) | Embeddings of blood cell images | <a href="../examples/dinobloom/data/001.bmp" download>001.bmp</a> |
| [Nicheformer](../vhmodels/models/README.md#nicheformer) | Embeddings of cells from spatial transcriptomics | <a href="../examples/nicheformer/data/xenium_mean_script.npy" download>xenium_mean_script.npy</a>, <a href="../examples/nicheformer/data/preprocessed/Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE_outs_sample-1000.h5ad" download>Xenium_..._sample-1000.h5ad</a> |

> **Note:** The demo is an example inference service. It does not support the
> entire vhmodels package and the Virtual Human model registry.

## Requests

Run each command in the folder with the downloaded files. The result is saved
as JSON, `{"output": ...}`.

**MolE**

```bash
curl -F input=@examples_molecules.tsv -o mole.json https://vhmodels.helmholtz-munich.de/vhmodels/mole/predict/files
```

**DinoBloom**

```bash
curl -F input=@001.bmp -o dinobloom.json https://vhmodels.helmholtz-munich.de/vhmodels/dinobloom/embed/files
```

**Nicheformer** (the first 16 cells)

```bash
curl -F technology_mean=@xenium_mean_script.npy -F data=@Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE_outs_sample-1000.h5ad -F 'kwargs={"max_cells": 16}' -o nicheformer.json https://vhmodels.helmholtz-munich.de/vhmodels/nicheformer/embed/files
```

## Your own data

| Model | Input | Most per request |
| --- | --- | --- |
| MolE | A TSV file with the columns `chem_name` and `smiles` | 500 molecules |
| DinoBloom | Images, one `-F input=@<image>` each | 128 images |
| Nicheformer | The technology mean (`.npy`) and an AnnData file (`.h5ad`) | 16 cells; `max_cells` embeds the first ones |

- **Uploads** up to 2 MB per request.
- **First request** to a model waits about a minute while the model starts; it stops again after about 6 minutes without requests.
- **Nicheformer** takes about 4.5 s per cell: 16 cells take over a minute, also after the first request.
