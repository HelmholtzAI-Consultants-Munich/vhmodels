# Demo

MolE, DinoBloom and Nicheformer run at `https://vhmodels.helmholtz-munich.de/models`,
reachable from campus or VPN. Download a model's example files, then send them
with `curl`.

| Model | Result | Example files |
| --- | --- | --- |
| [MolE](../models/models/README.md#mole) | Antimicrobial activity of molecules | <a href="../examples/mole/data/examples_molecules.tsv" download>examples_molecules.tsv</a> |
| [DinoBloom](../models/models/README.md#dinobloom) (`s`) | Embeddings of blood cell images | <a href="../examples/dinobloom/data/001.bmp" download>001.bmp</a> |
| [Nicheformer](../models/models/README.md#nicheformer) | Embeddings of cells from spatial transcriptomics | <a href="../examples/nicheformer/data/xenium_mean_script.npy" download>xenium_mean_script.npy</a>, <a href="../examples/nicheformer/data/preprocessed/Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE_outs_sample-1000.h5ad" download>Xenium_..._sample-1000.h5ad</a> |

> **Note:** The demo is an example inference service. It does not support the
> entire vhmodels package and the Virtual Human model registry.
> Because of start-up times, the first request can take up to 1 minute.

## Requests

### On the command line

Run each command in the folder with the downloaded files. The result is saved
as JSON, `{"output": ...}`.

**MolE**

```bash
curl -F input=@examples_molecules.tsv -o mole.json https://vhmodels.helmholtz-munich.de/models/mole/predict/files
```

**DinoBloom**

```bash
curl -F input=@001.bmp -o dinobloom.json https://vhmodels.helmholtz-munich.de/models/dinobloom/embed/files
```

**Nicheformer** (the first 16 cells)

```bash
curl -F technology_mean=@xenium_mean_script.npy -F data=@Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE_outs_sample-1000.h5ad -F 'kwargs={"max_cells": 16}' -o nicheformer.json https://vhmodels.helmholtz-munich.de/models/nicheformer/embed/files
```

### Using python

The results are directly parsed as python objects.

**MolE**

```python
import requests

url = "https://vhmodels.helmholtz-munich.de/models/mole/predict/files"

with open("examples/mole/data/examples_molecules.tsv", "rb") as f:
    response = requests.post(url, files={"input": f}, timeout=1200)

response.raise_for_status()
predictions = response.json()["output"]
```

**DinoBloom**

```python
import requests

url = "https://vhmodels.helmholtz-munich.de/models/dinobloom/embed/files"

with open("examples/dinobloom/data/001.bmp", "rb") as f:
    response = requests.post(url, files={"input": f}, timeout=1200)

response.raise_for_status()
embeddings = response.json()["output"]
```

**Nicheformer**

```python
import requests
import json


url = "https://vhmodels.helmholtz-munich.de/models/nicheformer/embed/files"

with (
    open(
        "examples/nicheformer/data/preprocessed/Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE_outs_sample-1000.h5ad",
        "rb",
    ) as f,
    open("examples/nicheformer/data/xenium_mean_script.npy", "rb") as tm,
):
    response = requests.post(
        url,
        files={"technology_mean": tm, "data": f},
        data={"kwargs": json.dumps({"max_cells": 16})},
        timeout=1200,
    )
response.raise_for_status()
embeddings = response.json()["output"]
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

## Help pages

You can find the Swagger UI and ReDoc documentation for every model under the following addresses:

- Swagger UI: `https://vhmodels.helmholtz-munich.de/models/<model>/docs`
- ReDoc: `https://vhmodels.helmholtz-munich.de/models/<model>/redoc`