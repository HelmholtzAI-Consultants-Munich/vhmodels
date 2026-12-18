#!/usr/bin/env bash
# End-to-end test of the k8s service: per model, a request to its Serve app.
# Usage: VHMODELS_NODE=<node> k8s/run.sh [MODEL ...]; KEEP=1 leaves it running.
# Details: "How to use" in k8s/README.md.
set -euo pipefail

NS=${NS:-chc}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
CLUSTER=$HERE/raycluster.yaml
# The node every pod runs on; the manifests name it <node>.
: "${VHMODELS_NODE:?set VHMODELS_NODE to the node of the service, see k8s/README.md}"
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

# test_spec MODEL sets ROUTE and REQUEST: the model's example as a Serve request.
test_spec() {
    case $1 in
        mole)
            ROUTE=/mole/predict/files
            REQUEST=(-F "input=@$ROOT/examples/mole/data/examples_molecules.tsv")
            ;;
        dinobloom)
            ROUTE=/dinobloom/embed/files
            REQUEST=(-F "input=@$ROOT/examples/dinobloom/data/001.bmp")
            ;;
        nicheformer)
            ROUTE=/nicheformer/embed/files
            REQUEST=(-F "technology_mean=@$ROOT/examples/nicheformer/data/xenium_mean_script.npy"
                -F "data=@$ROOT/examples/nicheformer/data/preprocessed/Xenium_Preview_Human_Non_diseased_Lung_With_Add_on_FFPE_outs_sample-1000.h5ad"
                -F 'kwargs={"max_cells": 4}')
            ;;
        *)
            echo "run.sh has no test for '$1'; add one to test_spec" >&2
            return 1
            ;;
    esac
}

# Applies the manifests, with <node> filled in, and remembers the ones this run
# created. The others belong to a service that was already running, which
# cleanup keeps.
apply_manifests() {
    local f
    for f in "$@"; do
        kubectl -n "$NS" get -f "$f" >/dev/null 2>&1 || OWNED+=("$f")
        sed "s/<node>/$VHMODELS_NODE/" "$f" | kubectl -n "$NS" apply -f -
    done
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

# test_model MODEL: a request to its Serve app. It runs with errexit off (it is
# called with ||), so every step returns on failure itself.
test_model() {
    local model=$1
    test_spec "$model" || return 1

    echo "--- $model: Ray Serve, waiting for the app"
    wait_for_app "$DASHBOARD" "$model" || return 1
    if [[ -z $SERVE ]] || ! nc -z localhost "${SERVE##*:}" 2>/dev/null; then
        # Only now: kubectl port-forward exits if the port is closed on first use,
        # and after an upload the app rejected, so the next model reopens it.
        port_forward svc/vhmodels-head 8000 || return 1
        SERVE=http://localhost:$LOCAL_PORT/models
    fi
    # The request waits for the model's worker if it is idle (about a minute);
    # a first start also downloads the model's sources.
    echo "--- $model: Ray Serve, POST $ROUTE (starts the model's worker if it is idle)"
    if ! curl -sS --fail-with-body --max-time 1200 -o "$STAGE/$model.json" \
        "${REQUEST[@]}" "$SERVE$ROUTE"; then
        cat "$STAGE/$model.json" >&2 2>/dev/null
        echo >&2
        return 1
    fi
    python3 -c "$SUMMARY" "$STAGE/$model.json" || return 1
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

# The dashboard API calls below send the cluster's Ray token.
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
apply_manifests "$HERE/keepalive.yaml"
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
