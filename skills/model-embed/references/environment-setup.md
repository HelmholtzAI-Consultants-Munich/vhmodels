# Environment setup (Apptainer)

Embed needs each model's **Apptainer image**. Host `pip install -e "<repo_root>.[cli]"` only installs the thin `vhmodels` proxy + `vh-checker` CLI.

**Platforms:** Linux and macOS only. No Windows support.

## When to use this reference

- The platform runtime (`apptainer` or `limactl`) is missing
- `vh-checker create-apptainer-image <project>` fails

## Diagnose (then stop probing)

```bash
uname -s && uname -m
command -v apptainer limactl
```

Host Python tooling (`uv`, `pip`, `poetry`) does **not** replace the model
image. The uv executable used to build an image is supplied inside the image
build, so it is not a host requirement.

## Install the runtime

**Docker not supported.** Linux/x86_64 hosts, including HPC systems, require
Apptainer. macOS hosts require Lima instead; `vhmodels` automatically creates
and reuses its Linux VM. Apple Silicon uses VZ and Rosetta's fast translation
mode.

Linux install: [apptainer.org/docs/admin/main/installation.html](https://apptainer.org/docs/admin/main/installation.html)

macOS install:

```bash
brew install lima
```

## Build a model image

```bash
vh-checker create-apptainer-image <project>   # image: vhmodels-<project>.sif
```

On macOS, keep the checkout, SIF, and input data under your home directory. The
generated Linux/AMD64 SIF can be copied to an x86_64 HPC system and run there
directly.

Each model folder supplies the image's `requirements.txt`, and its `model.json`
the optional PyTorch backend under `image`; every image uses Python 3.11. The Ubuntu 24.04 image uses uv during the build and
installs the finished environment at `/opt/venv`. Completed uv downloads and
managed Python archives are kept in the per-user build cache at
`${XDG_CACHE_HOME:-~/.cache}/vhmodels/apptainer/uv`; the cache is not included in
the SIF. Override it with `UV_CACHE_DIR`, for example to use a
fast per-user scratch filesystem on HPC. On macOS, the override must be under
the user's home directory so Lima can access it. This cache reduces repeated
downloads; rebuilding still creates and compresses a complete SIF, so it does
not reduce the image size.

Then `load_model(...)`: it finds `vhmodels-<project>.sif` in `image_path=`, `$VHMODELS_IMAGE_DIR` or the current folder.

Definition template: `vhmodels/envs/Apptainer` in the repository checkout.

The first image build and model run can download large dependencies and
Hugging Face weights — warn the user about time, disk, and GPU requirements.

## Environment errors

| Error | Fix |
|-------|-----|
| `apptainer` / `limactl` not found | Install Apptainer (Linux) or Lima (macOS), see above |
| SIF not found | `vh-checker create-apptainer-image <project>` |
| Import errors in host Python | Expected — inference runs in the model image |
