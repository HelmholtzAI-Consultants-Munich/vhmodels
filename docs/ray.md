# Ray runtime

`runtime="ray"` runs each model as a [Ray](https://docs.ray.io) actor in the
model's Apptainer image or, on Kubernetes, its image's worker pods. Scripts
stay the same; only `runtime` changes.

Ray is a framework for running and scaling ML workloads on a cluster: it
schedules models across nodes and GPUs, and with [Ray Serve](#ray-serve) also
serves them as an inference service over HTTP.

| | `runtime="apptainer"` (default) | `runtime="ray"` |
| --- | --- | --- |
| Model runs | In an Apptainer instance on the machine running your script | As a Ray actor on a cluster: a Slurm job or Kubernetes |
| GPUs | The machine's, not scheduled | Assigned by Ray per model, so models run in parallel and small ones share a GPU |
| Model lifetime | Your script | Your script, or a long-lived HTTP app with [Ray Serve](#ray-serve) |
| Use it for | One script on a laptop, workstation or Slurm job | Several models or users on one cluster, and serving over HTTP |

## Setup

Install [uv](https://docs.astral.sh/uv/), then create the Python 3.11 driver
environment:

```bash
uv venv --managed-python --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[cli,ray]"
```

Get the model images ([Model images](#model-images)), then run your scripts
with `.venv/bin/python` and `runtime="ray"`.

- **Cluster.** `load_model` connects to the cluster in `RAY_ADDRESS`, otherwise it starts a local one.
- **GPUs.** `device="cuda:0"` gives the actor the model's GPU share, `ray.num_gpus` in its `model.json` (default 1), so small models share a GPU. Other actor options go in `ray_options`, e.g. `{"num_gpus": 1}`.
- **Examples.** The `run.py` scripts in [examples/](../examples/) run unchanged with `VHMODELS_RUNTIME=ray`. [examples/ray/two_models.py](../examples/ray/two_models.py) runs two models in parallel.
- **Inputs.** Paths must be visible where the actor runs; relative paths need a shared filesystem.

## Model images

| Cluster | The actor runs in |
| --- | --- |
| Local or Slurm | the model's `.sif` image, found as for Apptainer: `image_path=`, `$VHMODELS_IMAGE_DIR/vhmodels-<project>.sif` or `./vhmodels-<project>.sif` |
| [Kubernetes](#kubernetes), whose head has the label `vhmodels/image-nodes=true` | the model's worker pods |

- **Get an image** with `apptainer pull vhmodels-<project>.sif docker://ghcr.io/helmholtzai-consultants-munich/vhmodels-<project>:ray`, or with the [Slurm image jobs](../slurm/README.md#images), whose images also work with `runtime="apptainer"`.
- **Apptainer mounts.** Inputs, outputs and caches outside Apptainer's default mounts go in `APPTAINER_BINDPATH`, set before Ray starts.

## Slurm cluster

[`slurm/ray/cluster.sbatch`](../slurm/ray/cluster.sbatch)
starts a long-lived single-node Ray cluster; scripts run on it as
[Ray Jobs](https://docs.ray.io/en/latest/cluster/running-applications/job-submission/quickstart.html).

| Step | Command (login node) |
| --- | --- |
| Prepare | Per model, `sbatch slurm/pull_image.sbatch /abs/config.json <project>`, with a copy of [`ray/config.json`](../slurm/ray/config.json) ([Slurm jobs](../slurm/README.md)) |
| Start | `sbatch slurm/ray/cluster.sbatch /abs/config.json [/abs/serve.yaml]`; the log prints `RAY_ADDRESS`; a Serve config is deployed at start |
| Connect | `export PATH=<repo>/.venv/bin:$PATH` and `source ~/.vhmodels/ray-cluster.env`, which the cluster job writes |
| Submit | `ray job submit --working-dir examples/mole -- python run.py` |
| Monitor | `ray job list`, `ray job logs -f <id>`, dashboard at `RAY_ADDRESS` |
| Cancel a job | `ray job stop <id>` |
| Serve models | `serve deploy examples/ray/serve.yaml`; see [Ray Serve](#ray-serve) |
| Stop the cluster | `scancel <cluster job id>` (default time limit: 30 min) |

- **Scripts are unchanged.** `load_model(runtime="ray")` inside a job connects to the cluster; `--no-wait` returns right after submitting.
- **Environment.** Jobs get the caches, `VHMODELS_RUNTIME=ray`, `VHMODELS_DEVICE=cuda:0`, `VHMODELS_IMAGE_DIR`, `VHMODELS_DATA_DIR` and `VHMODELS_OUTPUT_DIR` from the config. Per-job settings go in `--runtime-env-json`.
- **Paths.** Model images see only `DATA_DIR`, `OUTPUT_DIR`, the caches and `/tmp`, where Ray unpacks a job's `--working-dir`; inputs and outputs must live there.
- **GPUs.** 2 GPUs by default, shared by the model actors according to their GPU shares. Other GPUs, e.g. A100 MIG slices: `sbatch --gres=gpu:a100_3g.20gb:2 ...` (longer queue).

## Ray Serve

Ray Serve keeps models loaded as HTTP apps, one per model, until you remove
them or the cluster ends; failed replicas are restarted. With `load_model`, a
model lives only as long as your script.

The table lists the commands to deploy, call and remove models on the
[Slurm cluster](#slurm-cluster), run from the login node; for Kubernetes, see
[below](#kubernetes).

| Step | Command (login node, connected as above) |
| --- | --- |
| Connect | As above; the env file also sets `RAY_DASHBOARD_ADDRESS` for the `serve` CLI and `VHMODELS_SERVE_URL` |
| Deploy | `serve deploy examples/ray/serve.yaml` (one app per model), or pass the config to `ray/cluster.sbatch` |
| Status | `serve status`; the dashboard's Serve tab |
| Embed | `curl -X POST <serve URL>/hyformer/embed -H 'Content-Type: application/json' -d '{"input": [...]}'` |
| Upload files | `curl -F input=@examples_molecules.tsv <serve URL>/mole/predict/files`; see [File uploads](#file-uploads) |
| Other routes | `POST <app>/predict`, `GET <app>/info`; the body holds the keyword arguments of `embed`/`predict` |
| API docs | `<serve URL>/<app>/docs` (OpenAPI) |
| Remove | `serve delete <app>` or `serve shutdown` |

- **Serve URL.** `$VHMODELS_SERVE_URL` after connecting; `ray/cluster.sbatch` also prints it.
- **Config.** In an app's `args`, `ray_options` goes to the replica (e.g. `num_gpus: 0.5`) and every other key to `load_model`. `num_replicas` or `autoscaling_config` go under the app's `deployments` (name `ModelDeployment`).
- **One request at a time per replica;** further requests wait in a queue.
- **Input** has the model's [input type](../vhmodels/models/README.md#input-types), which `GET <app>/info` shows. Other body fields go to the model as keyword arguments. Paths resolve on the replica, so use absolute paths under `DATA_DIR`, or upload the files.
- **Responses** are the model's result, e.g. `{"output": [[...]]}`.
- **Python clients** connected to the same Ray cluster, i.e. Ray Jobs on the Slurm cluster, can skip HTTP: `serve.get_app_handle("hyformer").embed.remote(input=[...]).result()`. Other clients, including all on Kubernetes, use HTTP.

| Status | Cause |
| --- | --- |
| 422 | Body is not JSON, or `input` does not match the model's input type; for uploads, no `input` file or `kwargs` not a JSON object |
| 415 | Upload to a model that takes JSON input (`sequences`) |
| 400 | The model raised `ValueError`, `TypeError` or `FileNotFoundError` (bad input or kwargs) |
| 501 | The model raised `NotImplementedError` (e.g. `predict` on an embed-only model) |
| 500 | Any other model error |

### File uploads

Clients that don't share the replica's disk (laptops, web apps) POST the
files to `<app>/embed/files` or `<app>/predict/files` as `multipart/form-data`.
The replica keeps them only for that request.

| Input type | Form fields | Example |
| --- | --- | --- |
| `file` | one `input` file | `curl -F input=@examples_molecules.tsv <serve URL>/mole/predict/files` |
| `images` | one or more `input` files, embedded in upload order | `curl -F input=@a.tif -F input=@b.tif <serve URL>/hoptimus0/embed/files` |
| `named_files` | one file per key | `curl -F technology_mean=@mean.npy -F data=@cells.h5ad <serve URL>/nicheformer/embed/files` |

- **Keyword arguments** go in a `kwargs` field as a JSON object, e.g. `-F 'kwargs={"batch_size": 8}'`.
- **Large files** on the cluster: paths under `DATA_DIR` avoid the upload.

## Kubernetes

The head's `vhmodels/image-nodes=true` label tells vhmodels that each model
runs on Ray worker pods started from its image; the same scripts and Serve
configs run as on Slurm. Input paths
must exist on the pod: pass the files in a Ray job's `--working-dir`, or upload
them to Serve. Setup and usage: [k8s/README.md](../k8s/README.md).
