#!/usr/bin/env bash
# Pins every image in raycluster.yaml and keepalive.yaml to the sha-<commit> tag
# of the image that CI last pushed as TAG, so the cluster runs those images until
# they are pinned again. An image without TAG, such as the head on a branch that
# CI builds only the model images of, keeps its pin.
# Usage: k8s/pin-images.sh [TAG]; TAG defaults to the branch's tag (main: latest).
# Details: "Update the images" in k8s/README.md.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
FILES=("$HERE/raycluster.yaml" "$HERE/keepalive.yaml")
BRANCH=$(git -C "$HERE" branch --show-current)
[[ $BRANCH == main ]] && BRANCH=latest
TAG=${1:-${BRANCH//\//-}}
: "${TAG:?Usage: k8s/pin-images.sh TAG}"
command -v jq > /dev/null || { echo "pin-images.sh needs jq" >&2; exit 1; }
ACCEPT=application/vnd.oci.image.index.v1+json,application/vnd.oci.image.manifest.v1+json

# Fetches a path of image REPO from GHCR; the images are public, so any token will do.
fetch() {
    curl -fsSL -H "Authorization: Bearer $TOKEN" -H "Accept: $ACCEPT" "https://ghcr.io/v2/$REPO/$1"
}

EDITS=()
for image in $(grep -ohE 'ghcr\.io/[^:[:space:]]+' "${FILES[@]}" | awk '!seen[$0]++'); do
    REPO=${image#ghcr.io/}
    TOKEN=$(curl -fsS "https://ghcr.io/token?scope=repository:$REPO:pull" | jq -r .token)
    manifest=$(fetch "manifests/$TAG" 2> /dev/null) || {
        printf '%-22s kept: no tag %s\n' "${image##*/}" "$TAG"
        continue
    }
    # CI's images are an index of the amd64 image and its build attestation.
    platform=$(jq -r '.manifests[]? | select(.platform.architecture == "amd64") | .digest' <<< "$manifest")
    if [[ -n $platform ]]; then
        manifest=$(fetch "manifests/$platform")
    fi
    # CI labels each image with the commit it was built from.
    commit=$(fetch "blobs/$(jq -r .config.digest <<< "$manifest")" \
        | jq -r '.config.Labels["org.opencontainers.image.revision"] // empty')
    [[ -n $commit ]] || { echo "$image:$TAG has no commit label" >&2; exit 1; }
    pin=sha-${commit:0:7}
    fetch "manifests/$pin" > /dev/null || { echo "No image $image:$pin" >&2; exit 1; }
    EDITS+=(-e "s#${image//./\\.}:[^[:space:]]+#$image:$pin#")
    printf '%-22s %s  %s\n' "${image##*/}" "$pin" \
        "$(git -C "$HERE" log -1 --format='%cs %s' "$commit" 2> /dev/null || true)"
done

[[ ${#EDITS[@]} -gt 0 ]] || { echo "No image has the tag $TAG" >&2; exit 1; }
# Rewrites the files only once every image is resolved.
for file in "${FILES[@]}"; do
    sed -E "${EDITS[@]}" "$file" > "$file.new"
    mv "$file.new" "$file"
done
