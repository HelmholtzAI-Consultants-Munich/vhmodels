#!/usr/bin/env bash
# End-to-end test of the k8s service: per model, its Serve app, then its example as a Ray job.
# Usage: k8s/run.sh [MODEL ...]; KEEP=1 leaves it running, RAY=/path/to/ray overrides the CLI.
# Details: "How to use" in k8s/README.md.
set -euo pipefail

NS=${NS:-chc}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
CLUSTER=$HERE/raycluster.yaml
# The cluster's Ray version, which the local Ray CLI must have.
RAY_VERSION=$(sed -n 's/^ *rayVersion: *"\([^"]*\)".*/\1/p' "$CLUSTER")
RAY=${RAY:-$ROOT/.venv/bin/ray}
STAGE=$(mktemp -d)
PIDS=()
OWNED=()
APPLIED=
SERVE=

# Prints the size of a Serve response's output: predictions or embeddings.
SUMMARY='import json, sys
output = json.load(open(sys.argv[1]))["output"]
if isinstance(output, dict):
    print(len(output), "predictions, the first five:")
    for key, value in list(output.items())[:5]:
        print(f"  {key}\t{value}")
else:
    shape = []
    while isinstance(output, list):
        shape.append(len(output))
        output = output[0] if output else None
    print("output of shape", "x".join(map(str, shape)))'

# test_spec MODEL sets FILES (copied to the job's working_dir), SCRIPT (job.py when no
# example fits), JOB (the job's command), ROUTE and REQUEST (the Serve request).
test_spec() {
    FILES=()
    SCRIPT=
    case $1 in
        mole)
            FILES=(examples/mole/run.py examples/mole/data/examples_molecules.tsv)
            JOB='python examples/mole/run.py && head -n 6 output/mole_predictions.tsv'
            ROUTE=/mole/predict/files
            REQUEST=(-F "input=@$ROOT/${FILES[1]}")
            ;;
        dinobloom)
            FILES=(examples/dinobloom/run.py examples/dinobloom/data/001.bmp)
            JOB='python examples/dinobloom/run.py'
            ROUTE=/dinobloom/embed/files
            REQUEST=(-F "input=@$ROOT/${FILES[1]}")
            ;;
        hoptimus0)
            # examples/hoptimus0/run.py on cuda:0; the job and the Serve replica
            # take half the GPU each (H-Optimus-0's model.json).
            FILES=(examples/hoptimus0/data/TUM-AACHEHDV.tif)
            read -r -d '' SCRIPT <<EOF || true
import vhmodels

with vhmodels.load_model(project="hoptimus0", runtime="ray", device="cuda:0") as model:
    print("GPU", model.info()["cuda_visible_devices"])
    embeddings = model.embed(input="${FILES[0]}", batch_size=1)
print(len(embeddings), "embedding of dimension", len(embeddings[0]))
EOF
            JOB='python job.py'
            ROUTE=/hoptimus0/embed/files
            REQUEST=(-F "input=@$ROOT/${FILES[0]}")
            ;;
        hyformer)
            FILES=(examples/hyformer/run.py examples/hyformer/data/molecules.smi
                examples/hyformer/data/peptides.txt)
            JOB='python examples/hyformer/run.py'
            ROUTE=/hyformer/embed
            REQUEST=(-H 'Content-Type: application/json' -d '{"input": ["CCO", "c1ccccc1O"]}')
            ;;
        nicheformer)
            FILES=(examples/nicheformer/run.py examples/nicheformer/data/xenium_mean_script.npy
                examples/nicheformer/data/preprocessed/Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE_outs_sample-1000.h5ad)
            JOB='python examples/nicheformer/run.py'
            ROUTE=/nicheformer/embed/files
            REQUEST=(-F "technology_mean=@$ROOT/${FILES[1]}" -F "data=@$ROOT/${FILES[2]}"
                -F 'kwargs={"max_cells": 4}')
            ;;
        prottrans)
            # examples/prottrans/run.py uses prot_t5_xxl_bfd, which does not fit the
            # worker (raycluster.yaml): the same call with Serve's variant.
            read -r -d '' SCRIPT <<'EOF' || true
import vhmodels

with vhmodels.load_model(project="prottrans", model="prot_bert", runtime="ray") as model:
    embeddings = model.embed(input=["PRTEINO", "SEQWENCE"])
print(len(embeddings), "embeddings of", [len(embedding) for embedding in embeddings], "residues")
EOF
            JOB='python job.py'
            ROUTE=/prottrans/embed
            REQUEST=(-H 'Content-Type: application/json' -d '{"input": ["PRTEINO", "SEQWENCE"]}')
            ;;
        *)
            echo "run.sh has no test for '$1'; add one to test_spec" >&2
            return 1
            ;;
    esac
}

# The Ray CLI must be the cluster's version with the ray[default] extras, or
# `ray job` fails with "require the ray[default] installation".
check_ray() {
    if [[ ! -x "$RAY" ]]; then
        echo "no Ray CLI at $RAY: create .venv as in k8s/README.md (Setup), or set RAY=/path/to/ray" >&2
        return 1
    fi
    local python
    python=$(dirname "$RAY")/python
    [[ -x "$python" ]] || python=$(head -1 "$RAY" | sed 's/^#!//')
    if [[ ! -x "$python" ]]; then
        echo "the Python behind $RAY ($python) is missing: recreate .venv as in k8s/README.md (Setup)" >&2
        return 1
    fi
    if ! "$python" -c "import sys, aiohttp, requests, ray; sys.exit(ray.__version__ != '$RAY_VERSION')" 2>/dev/null; then
        echo "$RAY is not ray[default]==$RAY_VERSION; install it with:" >&2
        echo "    $python -m pip install 'ray[default]==$RAY_VERSION'" >&2
        return 1
    fi
}

# Applies the manifests and remembers the ones this run created. The others
# belong to a service that was already running, which cleanup keeps.
apply_manifests() {
    local args=() f
    for f in "$@"; do
        kubectl -n "$NS" get -f "$f" >/dev/null 2>&1 || OWNED+=("$f")
        args+=(-f "$f")
    done
    kubectl -n "$NS" apply "${args[@]}"
}

# check_secrets MANIFEST: the Secrets its pods read must exist, or they never
# start.
check_secrets() {
    local secret
    for secret in $(sed -n -e 's/.*secretKeyRef: *{name: *\([^,} ]*\).*/\1/p' \
        -e 's/^ *secretName: *\([^ ]*\).*/\1/p' "$1"); do
        if ! kubectl -n "$NS" get secret "$secret" >/dev/null 2>&1; then
            echo "$(basename "$1") reads the Secret $secret, which does not exist in $NS; see k8s/README.md (Setup)" >&2
            return 1
        fi
    done
}

# port_forward SERVICE PORT: forwards the port to a free local port and sets
# LOCAL_PORT, so tunnels you already have open on 8265 or 8000 are not affected.
port_forward() {
    LOCAL_PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    kubectl -n "$NS" port-forward "$1" "$LOCAL_PORT:$2" >/dev/null &
    PIDS+=($!)
    for _ in $(seq 30); do
        nc -z localhost "$LOCAL_PORT" 2>/dev/null && return 0
        sleep 1
    done
    echo "port-forward of $1 on $LOCAL_PORT did not come up" >&2
    return 1
}

# wait_for_app DASHBOARD APP: waits until the Serve app is RUNNING, or failed.
# An idle app is RUNNING without a replica; the first request starts one.
wait_for_app() {
    local status=NONE
    for _ in $(seq 120); do
        status=$(curl -fsS -H "Authorization: Bearer $RAY_AUTH_TOKEN" \
            "$1/api/serve/applications/" 2>/dev/null | python3 -c 'import json, sys
app = json.load(sys.stdin)["applications"].get(sys.argv[1], {})
print(app.get("status", "NONE"), app.get("message", ""))' "$2") || status=UNREACHABLE
        # UNHEALTHY is not final: an app whose worker pod was just replaced
        # is UNHEALTHY until Serve restarts its replica on the new pod.
        case ${status%% *} in
            RUNNING) return 0 ;;
            DEPLOY_FAILED) break ;;
        esac
        sleep 5
    done
    echo "app $2: $status" >&2
    return 1
}

# test_model MODEL: Ray Serve, then Ray Core. It runs with errexit off (it is
# called with ||), so every step returns on failure itself.
test_model() {
    local model=$1 dir=$STAGE/$1 file
    test_spec "$model" || return 1
    mkdir -p "$dir" || return 1
    for file in ${FILES[@]+"${FILES[@]}"}; do
        mkdir -p "$dir/$(dirname "$file")" && cp "$ROOT/$file" "$dir/$file" || return 1
    done
    [[ -z $SCRIPT ]] || printf '%s\n' "$SCRIPT" >"$dir/job.py" || return 1

    echo "--- $model: Ray Serve, waiting for the app"
    wait_for_app "$DASHBOARD" "$model" || return 1
    if [[ -z $SERVE ]] || ! nc -z localhost "${SERVE##*:}" 2>/dev/null; then
        # Only now: kubectl port-forward exits if the port is closed on first use,
        # and after an upload the app rejected, so the next model reopens it.
        port_forward svc/vhmodels-head 8000 || return 1
        SERVE=http://localhost:$LOCAL_PORT
    fi
    # The request waits for the model's worker if it is idle: a node without the
    # image pulls it first (~5 min), and a first start downloads the sources.
    echo "--- $model: Ray Serve, POST $ROUTE (starts the model's worker if it is idle)"
    if ! curl -sS --fail-with-body --max-time 1200 -o "$STAGE/$model.json" \
        "${REQUEST[@]}" "$SERVE$ROUTE"; then
        cat "$STAGE/$model.json" >&2 2>/dev/null
        echo >&2
        return 1
    fi
    python3 -c "$SUMMARY" "$STAGE/$model.json" || return 1

    echo "--- $model: Ray Core, $JOB"
    "$RAY" job submit --address "$DASHBOARD" --working-dir "$dir" -- bash -c "$JOB" || return 1
    echo "--- $model: passed"
}

cleanup() {
    local pid args=() f
    for pid in ${PIDS[@]+"${PIDS[@]}"}; do
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    rm -rf "$STAGE"
    [[ -z $APPLIED || "${KEEP:-0}" == 1 ]] && return
    echo "--- deleting inference resources"
    for f in ${OWNED[@]+"${OWNED[@]}"}; do
        args+=(-f "$f")
    done
    if [[ ${#args[@]} -gt 0 ]]; then
        kubectl -n "$NS" delete "${args[@]}" --ignore-not-found --wait=false
    else
        echo "nothing to delete: everything was already running before this run"
    fi
}
trap cleanup EXIT

check_ray

# Each worker group in raycluster.yaml is a model.
WORKER_GROUPS=($(sed -n 's/^ *- groupName: *\([^ ]*\).*/\1/p' "$CLUSTER"))
MODELS=("$@")
if [[ ${#MODELS[@]} -eq 0 ]]; then
    MODELS=("${WORKER_GROUPS[@]}")
fi
for model in "${MODELS[@]}"; do
    if [[ " ${WORKER_GROUPS[*]} " != *" $model "* ]]; then
        echo "no worker for '$model': raycluster.yaml has no worker group $model" >&2
        exit 1
    fi
    test_spec "$model"
done
check_secrets "$CLUSTER"

# The Ray CLI and the dashboard API calls below send the cluster's Ray token.
export RAY_AUTH_MODE=token
RAY_AUTH_TOKEN=$(kubectl -n "$NS" get secret vhmodels-ray-token -o jsonpath='{.data.auth_token}' | base64 -d)
if [[ -z $RAY_AUTH_TOKEN ]]; then
    echo "the Secret vhmodels-ray-token has no key auth_token, which the cluster reads; see k8s/README.md (Setup)" >&2
    exit 1
fi
export RAY_AUTH_TOKEN

echo "--- applying manifests: the head; the autoscaler starts a model's worker when it is used"
APPLIED=1
# The cache volumes outlive the cluster: cleanup leaves them.
kubectl -n "$NS" apply -f "$HERE/volumes.yaml"
apply_manifests "$HERE/serve.yaml"
# A running cluster is left as it is: applying the file again would reset the
# worker counts its autoscaler set.
if kubectl -n "$NS" get raycluster vhmodels >/dev/null 2>&1; then
    echo "--- the Ray cluster is already running; raycluster.yaml is not applied again"
else
    apply_manifests "$CLUSTER"
fi
# Not --for=condition=HeadPodReady: that also waits for status.observedGeneration,
# which KubeRay leaves behind after a spec change that does not change the status.
kubectl -n "$NS" wait raycluster/vhmodels --timeout=15m \
    --for=jsonpath='{.status.conditions[?(@.type=="HeadPodReady")].status}'=True

# A head that was already running has the Serve config it started with.
echo "--- deploying serve.yaml"
kubectl -n "$NS" get configmap vhmodels-serve -o jsonpath='{.data.serve\.yaml}' \
    | kubectl -n "$NS" exec -i svc/vhmodels-head -c ray-head -- \
        bash -c 'cat >/tmp/serve.yaml && serve deploy /tmp/serve.yaml'

echo "--- port-forwarding"
port_forward svc/vhmodels-head 8265
DASHBOARD=http://localhost:$LOCAL_PORT

FAILED=()
for model in "${MODELS[@]}"; do
    test_model "$model" || {
        echo "--- $model: FAILED; its worker pod:" >&2
        kubectl -n "$NS" get pods -l "vhmodels/project=$model" >&2 || true
        FAILED+=("$model")
    }
done

if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "--- failed: ${FAILED[*]}" >&2
    exit 1
fi
echo "--- passed: ${MODELS[*]}"
