# vhmodels on Kubernetes (experimental)

Runs the [Ray runtime](../docs/ray.md) on Kubernetes, in namespace `chc`, as a
[KubeRay](https://docs.ray.io/en/latest/cluster/kubernetes/index.html) Ray
cluster: a Ray head pod and, per model, a Ray worker pod started from the
model's [image](../README.md#runtimes). A worker runs only while its model is
in use: Ray's autoscaler starts it for a Serve request or Ray job, and stops it
when idle. Scripts and Serve configs are the same as on Slurm.

The dashboard and Ray Jobs need the cluster's [Ray token](#setup-once) and are
reached only through `kubectl port-forward`. Serve has no authentication; it is
reached through the port-forward and, from campus or VPN, through the cluster's
shared ingress ([ingress.yaml](#open-serve-to-campus-and-vpn)).

```text
k8s/
├── raycluster.yaml  Ray cluster: the head (dashboard, Ray Jobs, Ray Serve, autoscaler) and a worker per model
├── volumes.yaml     cache volume per model, for its downloads; kept when the cluster is deleted
├── serve.yaml       Serve config, one app per model, deployed by the head on every start
├── ingress.yaml     Serve for clients on campus or VPN, without kubectl
├── pin-images.sh    pins raycluster.yaml's images to the ones CI last pushed
└── run.sh           end-to-end test
```

## Models

| Model | Serve app | Variant | Resources | Cache volume |
| --- | --- | --- | --- | --- |
| MolE | `/mole` | | 2 CPUs, 6Gi | 5Gi |
| DinoBloom | `/dinobloom` | `s` | 2 CPUs, 6Gi | 10Gi |
| H-Optimus-0 | `/hoptimus0` | | 2 CPUs, 16Gi, 1 GPU | 10Gi |
| Hyformer | `/hyformer` | `hyformer_molecules_8M` | 2 CPUs, 4Gi | 5Gi |
| Nicheformer | `/nicheformer` | | 2 CPUs, 4Gi | 5Gi |
| ProtTrans | `/prottrans` | `prot_bert` | 2 CPUs, 8Gi | 20Gi |

- **GPU.** H-Optimus-0 runs on the namespace's GPU; its app and one Ray job share it. The other models run on CPU.
- **Memory** fits the app plus one Ray job of a model of similar size. DinoBloom `g` and the ProtTrans T5 variants need more; see [Add a model](#add-a-model).
- **On demand.** A model's worker starts with its first Serve request or Ray job, which waits for it: about a minute (two for H-Optimus-0), or about 6 minutes when its node pulls the image first. The worker stops about 12 minutes after the last request, or a minute after a Ray job without requests. Idle, the cluster holds only the head: 1.5 CPUs and 4.5Gi. With every worker running, it takes 13.5 CPUs, 48.5Gi and the GPU.
- **H-Optimus-0** is gated; its worker reads a Hugging Face token from a Secret ([Setup](#setup-once)).

## Setup (once)

```bash
brew install kubectl int128/kubelogin/kubelogin
export KUBECONFIG=<path to the namespace's kubeconfig>
kubectl auth whoami
```

Put the `export` in `~/.zshrc`; `kubectl auth whoami` opens the browser login.
Create the driver env `.venv` as in the
[Ray setup](../docs/ray.md#setup). It has the cluster's Ray version; use
`.venv/bin/ray` for `ray` commands.

**Tokens** are stored in two Secrets in `chc`, which the pods read when they
start. They already exist; there is nothing to set up.

| Secret | Holds | Read by |
| --- | --- | --- |
| `vhmodels-ray-token` | The Ray token, key `auth_token` | The head and every worker; your `ray` commands and the dashboard ([How to use](#how-to-use)) |
| `vhmodels-hf-token` | A Hugging Face read token with access to H-Optimus-0 | The H-Optimus-0 worker |

## How to use

**Run the test** from the repo root. [run.sh](run.sh) starts the Ray cluster
and the Serve config. Then, per model, it sends an example input to its app
and runs an example as a Ray job. Afterwards it deletes what it started;
`KEEP=1` leaves it running. Without arguments it tests every model; pass model
ids to test only those; only their workers start. A model's first start takes
several minutes (image pull and model downloads).

```bash
k8s/run.sh
k8s/run.sh mole hyformer
KEEP=1 k8s/run.sh
```

**Start the service** without the test. Only the head starts; each worker
starts when its model is first used:

```bash
kubectl -n chc apply -f k8s/volumes.yaml -f k8s/serve.yaml -f k8s/raycluster.yaml
```

**Use a running service.** Open the tunnels in one terminal and leave it open:

```bash
kubectl -n chc port-forward svc/vhmodels-head 8265:8265 8000:8000
```

Then, in another terminal, use [Ray Serve](../docs/ray.md#ray-serve) with
Serve URL `localhost:8000`:

```bash
curl -F input=@examples/mole/data/examples_molecules.tsv localhost:8000/mole/predict/files
```

Ray Jobs and other `ray` commands need the Ray token; load it into the
terminal first:

```bash
export RAY_AUTH_MODE=token
export RAY_AUTH_TOKEN=$(kubectl -n chc get secret vhmodels-ray-token -o jsonpath='{.data.auth_token}' | base64 -d)
.venv/bin/ray job submit --address http://localhost:8265 --working-dir <dir> -- python <script>.py
```

The dashboard is at <http://localhost:8265>: jobs, logs, actors and Serve apps.
It asks for the token once; `echo $RAY_AUTH_TOKEN` prints it.

**Change the Serve config:** apply it, wait up to a minute until the head sees
the change, then deploy it:

```bash
kubectl -n chc apply -f k8s/serve.yaml
kubectl -n chc exec svc/vhmodels-head -c ray-head -- serve deploy /etc/vhmodels/serve.yaml
```

**Change the cluster** (images, resources, workers): apply `raycluster.yaml`
again. The head restarts and the workers stop: running Ray jobs end, the apps
come back by themselves, and each worker starts again when its model is next
used.

**Update the images.** `raycluster.yaml` names each image by the commit it was
built from (`sha-<commit>`), so the cluster keeps its images when CI pushes
new ones. To move to the images CI last pushed for the current branch
(`latest` on `main`; `k8s/pin-images.sh <tag>` for another tag), pin them and
change the cluster:

```bash
k8s/pin-images.sh
kubectl -n chc apply -f k8s/raycluster.yaml
```

**Watch the cluster.** Worker pods carry the label
`vhmodels/project=<model id>`; the autoscaler's log shows when it starts or
stops one:

```bash
kubectl -n chc get raycluster vhmodels
kubectl -n chc get pods -w
kubectl -n chc logs -f -l vhmodels/project=mole
kubectl -n chc logs -f svc/vhmodels-head -c autoscaler
```

**Stop everything.** The second command also deletes the models' downloaded
files; `kubectl -n chc delete pvc cache-vhmodels-<model id>-0` deletes one
model's:

```bash
kubectl -n chc delete -f k8s/ingress.yaml -f k8s/serve.yaml -f k8s/raycluster.yaml
kubectl -n chc delete -f k8s/volumes.yaml
```

## Open Serve to campus and VPN

```bash
kubectl -n chc apply -f k8s/ingress.yaml
```

Clients on campus or VPN then use Serve URL `https://<ingress address>/vhmodels`,
without kubectl:

```bash
curl -k -F input=@examples/mole/data/examples_molecules.tsv https://<ingress address>/vhmodels/mole/predict/files
```

- **No authentication:** anyone on campus or VPN can send requests. Remove access with `kubectl -n chc delete -f k8s/ingress.yaml`.
- **`curl -k`:** the ingress has a self-signed certificate.
- **Limits:** uploads up to 500 MB, requests up to 1 h.
- **Idle apps** hold the first request until the model's worker has started.
- **API docs** (`/<app>/docs`) work only through the port-forward.

## Add a model

Copy a worker group in `raycluster.yaml` and set the model's id as `groupName`
and in its label (`vhmodels/project=<model id>`), its image, resources and
cache volume; keep `maxReplicas: 1`, as only one pod can mount the volume.
Then add the volume to `volumes.yaml`, the app to `serve.yaml` with
`deployments: *scale-to-zero`, and its test to `test_spec` in `run.sh`. Once
CI has pushed the model's image, run `k8s/pin-images.sh`: it pins that image
and a head image that knows the model.

- **More memory** for bigger variants: raise `requests` and `limits` together.
- **CPUs and GPUs** for Ray come from the container's `limits`.
- **GPU workers** request `nvidia.com/gpu: 1` and tolerate the GPU nodes' taint, like the `hoptimus0` group. Their Serve app sets `device: cuda:0`; the model's GPU share in `model.json` (`ray.num_gpus`, 0.5 for H-Optimus-0) leaves the rest of the GPU to Ray jobs.
- **Gated models** read `HF_TOKEN` from a Secret, like the `hoptimus0` group.
