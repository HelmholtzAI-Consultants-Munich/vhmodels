# vhmodels on Kubernetes (experimental)

Serves three models with [Ray Serve](../docs/ray.md#ray-serve) on Kubernetes,
in namespace `chc`, as a
[KubeRay](https://docs.ray.io/en/latest/cluster/kubernetes/index.html) Ray
cluster: a Ray head pod and, per model, a Ray worker pod started from the
model's CPU image. A worker runs only while its model is in use: Ray's
autoscaler starts it for a Serve request and stops it when idle. All pods run
on one node, which keeps the images, so no worker waits for an image download.

The dashboard needs the cluster's [Ray token](#setup-once) and is reached only
through `kubectl port-forward`. Serve has no authentication; it is reached
through the port-forward and, from campus or VPN, through the cluster's shared
ingress ([ingress.yaml](#open-serve-to-campus-and-vpn)). Ray jobs run on
[Slurm](../slurm/README.md); the workers here are sized for Serve.

```text
k8s/
├── raycluster.yaml  Ray cluster: the head (dashboard, Ray Serve, autoscaler) and a worker per model
├── keepalive.yaml   keeps the workers' images on the node while no worker runs
├── volumes.yaml     cache volume per model, for its downloads; kept when the cluster is deleted
├── serve.yaml       Serve config, one app per model, deployed by the head on every start
├── ingress.yaml     Serve for clients on campus or VPN, without kubectl
├── pin-images.sh    pins the images to the ones CI last pushed
└── run.sh           end-to-end test
```

## Models

| Model | Serve app | Variant | Per request, at most | RAM, reserved / limit | Cache volume |
| --- | --- | --- | --- | --- | --- |
| MolE | `/models/mole` | | 500 molecules | 2Gi / 4Gi | 5Gi |
| DinoBloom | `/models/dinobloom` | `s` | 128 images | 1Gi / 2Gi | 10Gi |
| Nicheformer | `/models/nicheformer` | | 16 cells, embedded 4 at a time | 1.25Gi / 3Gi | 5Gi |

- **CPU.** Each worker reserves 1 CPU and uses up to 2.
- **RAM.** A worker reserves what its model takes loaded and idle, and may use up to its limit while it handles a request. Requests above the per-request maximum get an error (HTTP 400), as do uploads above 2 MB (HTTP 413).
- **On demand.** A model's worker starts with its first request, which waits for it: about a minute. The worker stops about 6 minutes after the last request. Idle, the cluster holds the head: 1.1 CPUs and 1.4Gi of RAM. With every worker running, it holds 4.1 CPUs and 5.7Gi.
- **Speed.** MolE and DinoBloom answer in about a second, Nicheformer takes about 4.5 s per cell.

## Setup (once)

```bash
brew install kubectl int128/kubelogin/kubelogin
export KUBECONFIG=<path to the namespace's kubeconfig>
kubectl auth whoami
```

Put the `export` in `~/.zshrc`; `kubectl auth whoami` opens the browser login.
The manifests name the service's node `<node>`; the commands below fill it in
from `VHMODELS_NODE`, which the developer notes give. Put it in `~/.zshrc` too:

```bash
export VHMODELS_NODE=<the service's node>
```

**Secrets** in `chc` hold the tokens and the Serve certificate; the pods and
the ingress read them when they start. They already exist; there is nothing
to set up.

| Secret | Holds | Read by |
| --- | --- | --- |
| `vhmodels-ray-token` | The Ray token, key `auth_token` | The head and every worker; the dashboard ([How to use](#how-to-use)) |
| `vhmodels-tls` | The TLS certificate and key of the Serve URL | The ingress ([Open Serve to campus and VPN](#open-serve-to-campus-and-vpn)) |

## How to use

**Run the test** from the repo root. [run.sh](run.sh) starts the Ray cluster,
`keepalive.yaml` and the Serve config. Then, per model, it sends an example
input to its app. Afterwards it deletes what it started; `KEEP=1` leaves it
running. Without arguments it tests every model; pass model ids to test only
those; only their workers start. A model's first start also downloads its
sources.

```bash
k8s/run.sh
k8s/run.sh mole nicheformer
KEEP=1 k8s/run.sh
```

**Start the service** without the test. Only the head starts; each worker
starts when its model is first used:

```bash
kubectl -n chc apply -f k8s/volumes.yaml -f k8s/serve.yaml
sed "s/<node>/$VHMODELS_NODE/" k8s/raycluster.yaml | kubectl -n chc apply -f -
sed "s/<node>/$VHMODELS_NODE/" k8s/keepalive.yaml | kubectl -n chc apply -f -
```

**Use a running service.** Open the tunnels in one terminal and leave it open:

```bash
kubectl -n chc port-forward svc/vhmodels-head 8265:8265 8000:8000
```

Then, in another terminal, use [Ray Serve](../docs/ray.md#ray-serve) with
Serve URL `localhost:8000/vhmodels`:

```bash
curl -F input=@examples/mole/data/examples_molecules.tsv localhost:8000/vhmodels/mole/predict/files
```

The dashboard is at <http://localhost:8265>: logs, actors and Serve apps. It
asks once for the Ray token, which this prints:

```bash
kubectl -n chc get secret vhmodels-ray-token -o jsonpath='{.data.auth_token}' | base64 -d
```

**Change the Serve config:** apply it, wait up to a minute until the head sees
the change, then deploy it:

```bash
kubectl -n chc apply -f k8s/serve.yaml
kubectl -n chc exec svc/vhmodels-head -c ray-head -- serve deploy /etc/vhmodels/serve.yaml
```

**Change the cluster** (images, resources, workers): apply `raycluster.yaml`
again, as in Start the service, and `keepalive.yaml` with it when the images
change. The head restarts and the workers stop: the apps come back by
themselves, and each worker starts again when its model is next used.

**Update the images.** `raycluster.yaml` and `keepalive.yaml` name each image
by the commit it was built from (`sha-<commit>`), so the cluster keeps its
images when CI pushes new ones. To move to the images CI last pushed for the
current branch (`latest` on `main`; `k8s/pin-images.sh <tag>` for another
tag), pin them and change the cluster. An image without that tag keeps its
pin.

```bash
k8s/pin-images.sh
sed "s/<node>/$VHMODELS_NODE/" k8s/raycluster.yaml | kubectl -n chc apply -f -
sed "s/<node>/$VHMODELS_NODE/" k8s/keepalive.yaml | kubectl -n chc apply -f -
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
kubectl -n chc delete -f k8s/ingress.yaml -f k8s/serve.yaml -f k8s/raycluster.yaml -f k8s/keepalive.yaml
kubectl -n chc delete -f k8s/volumes.yaml
```

## Open Serve to campus and VPN

```bash
kubectl -n chc apply -f k8s/ingress.yaml
```

Clients on campus or VPN then use Serve URL
`https://vhmodels.helmholtz-munich.de/vhmodels`, without kubectl:

```bash
curl -F input=@examples/mole/data/examples_molecules.tsv https://vhmodels.helmholtz-munich.de/vhmodels/mole/predict/files
```

- **No authentication:** anyone on campus or VPN can send requests. Remove access with `kubectl -n chc delete -f k8s/ingress.yaml`.
- **HTTPS only:** `http://` requests get no answer.
- **Limits:** uploads up to 2 MB, requests up to 1 h, and each model's maximum per request ([Models](#models)).
- **Idle apps** hold the first request until the model's worker has started.
- **API docs:** `https://vhmodels.helmholtz-munich.de/vhmodels/<app>/docs`.

## Add a model

Copy a worker group in `raycluster.yaml` and set the model's id as `groupName`
and in its label (`vhmodels/project=<model id>`), its CPU image, resources and
cache volume; keep `maxReplicas: 1`, as only one pod can mount the volume.
Then add the image to `keepalive.yaml`, the volume to `volumes.yaml`, the app
to `serve.yaml` with `max_inputs` and `deployments: *scale-to-zero`, and its
test to `test_spec` in `run.sh`. Once CI has pushed the model's image, run
`k8s/pin-images.sh`: it pins that image and a head image that knows the model.

- **RAM:** set `requests` to what the loaded model takes idle and `limits` to its peak at `max_inputs`, as measured with `kubectl top pod`.
- **CPUs** for Ray come from the container's `limits`.
