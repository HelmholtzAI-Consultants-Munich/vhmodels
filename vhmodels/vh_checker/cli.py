"""Command-line interface for listing, preparing, and running models."""

import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from vhmodels.models.registry import REGISTRY
from vhmodels.utils import lima_utils
from vhmodels.utils.uv_utils import MODEL_PYTHON, RAY_VERSION, model_uv_spec
from vhmodels.utils.uv_utils import uv_build_cache_dir as _uv_build_cache_dir


@click.group()
def main():
    """vhmodels: Manage and run isolated genomic models."""
    pass


console = Console()

_UV_BUILD_CACHE_DEST = "/opt/uv-cache"


@main.command()
def list():
    """Display all registered models and their descriptions."""

    table = Table(
        title="Available models",
        header_style="bold magenta",
        border_style="bright_black",
    )

    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Model Name", style="bold green")
    table.add_column("Description", style="white")

    for i, (name, manifest) in enumerate(REGISTRY.list_models().items(), 1):
        table.add_row(str(i), name, manifest.model.description)

    console.print(table)


@main.command()
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Where to write the catalog [default: vhmodels/models/README.md].",
)
def catalog(output):
    """Write the model catalog from the manifests and Hugging Face model cards."""
    from vhmodels.models import catalog as model_catalog
    from vhmodels.models import discovery

    output = output or discovery.models_dir() / "README.md"
    models, problems = model_catalog.collect(REGISTRY)
    problems += model_catalog.unused_repos(REGISTRY, model_catalog.list_org_repos())
    output.write_text(model_catalog.render(models), encoding="utf-8")
    for problem in problems:
        click.echo(f"{problem.level}: {problem.message}", err=True)
    click.echo(f"Wrote {output}")
    if any(problem.level == "error" for problem in problems):
        raise SystemExit(1)


def _check_conda_installed():
    """Check if Conda is available"""
    try:
        subprocess.run(
            ["conda", "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        return True
    except FileNotFoundError:
        click.echo("Error: Conda is not installed or not found in PATH.")
        return False
    except subprocess.CalledProcessError:
        click.echo(
            "Error: Conda is installed but returned an error. Check your Conda installation."
        )
        return False


def _check_pip_installed(env_name):
    result = subprocess.run(
        ["conda", "run", "-n", env_name, "python", "-m", "pip", "--version"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return result.returncode == 0


def _check_apptainer_installed():
    """Check if Apptainer is available."""
    try:
        subprocess.run(
            ["apptainer", "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        return True
    except FileNotFoundError:
        raise click.ClickException("Apptainer is not installed or not found in PATH.")
    except subprocess.CalledProcessError:
        raise click.ClickException(
            "Apptainer is installed but returned an error. "
            "Check your Apptainer installation."
        )


def _determine_current_platform():
    system_map = {"Linux": "linux", "Darwin": "macos"}
    current_system = system_map.get(platform.system(), platform.system().lower())
    current_machine = platform.machine()
    return f"{current_system}-{current_machine}"


@main.command()
@click.argument("project")
def create_env(project):
    """Create a Conda environment for a specific model."""
    if not _check_conda_installed():
        return

    if not REGISTRY.has_model(project):
        click.echo(f"Error: Model '{project}' is not registered.")
        return

    manifest = REGISTRY.get_model(project)
    supported_platforms = manifest.supported_platforms
    current_platform = _determine_current_platform()
    if current_platform not in supported_platforms:
        click.echo(
            f"Error: current platform '{current_platform}' is not supported; supported platforms are: {', '.join(supported_platforms)}"
        )
        return

    conda_runtime = manifest.runtimes.conda
    if conda_runtime is None or current_platform not in conda_runtime.platforms:
        click.echo(
            f"Error: no Conda environment is registered for platform '{current_platform}'."
        )
        return

    env_name = conda_runtime.env_name
    target_dir = Path(manifest.model_dir)
    env_file = conda_runtime.platforms[current_platform].environment
    env_path = target_dir / env_file

    if not env_path.exists():
        click.echo(f"Error: environment.yml not found at {env_path}")
        return

    click.echo(f"Creating environment '{env_name}'...")
    try:
        subprocess.run(
            ["conda", "env", "create", "-n", env_name, "-f", str(env_path)], check=True
        )
        # install vhmodels for communication with host
        if not _check_pip_installed(env_name):
            click.echo(
                f"pip not installed via '{env_path}'. Additionally installing pip..."
            )
            subprocess.run(
                ["conda", "install", "-y", "-n", env_name, "pip"],
                check=True,
            )
        click.echo(f"Installing vhmodels into '{env_name}'...")
        project_root = Path(__file__).resolve().parent.parent.parent
        subprocess.run(
            [
                "conda",
                "run",
                "-n",
                env_name,
                "python",
                "-m",
                "pip",
                "install",
                "--no-deps",
                "-e",
                str(project_root),
            ],
            check=True,
        )

        click.echo(f"Successfully created {env_name}.")
    except subprocess.CalledProcessError:
        click.echo(
            "Failed to create environment. Ensure Conda is installed and functional."
        )


def _image_build_args(project, manifest):
    """Return the image build arguments of a model after checking its uv spec."""
    uv_spec = model_uv_spec(manifest)
    requirements_path = uv_spec.requirements_path
    exclude_path = uv_spec.exclude_path

    if manifest.runtimes.apptainer is None or requirements_path is None:
        raise click.ClickException(
            f"Apptainer dependency configuration is missing for project '{project}'."
        )
    if not requirements_path.is_file():
        raise click.ClickException(
            f"Apptainer requirements file not found at {requirements_path}"
        )
    if exclude_path is not None and not exclude_path.is_file():
        raise click.ClickException(
            f"Apptainer exclude file not found at {exclude_path}"
        )

    return {
        "MODEL_DIR": Path(manifest.model_dir).name,
        "REQUIREMENTS_FILE": requirements_path.name,
        "EXCLUDE_FILE": exclude_path.name if exclude_path else "",
        "TORCH_BACKEND": uv_spec.torch_backend or "",
        "PYTHON_VERSION": MODEL_PYTHON,
        "RAY_VERSION": RAY_VERSION,
    }


@main.command()
@click.argument("projects", nargs=-1)
@click.option("--head", is_flag=True, help="Print the model-free Ray head image.")
def image_spec(projects, head):
    """Print the OCI image name, tag and build args of models as JSON."""
    if head:
        if projects:
            raise click.UsageError("--head takes no model IDs.")
        spec = {
            "id": "head",
            "model_dir": "",
            "image": "vhmodels-head",
            "tag": f"ray{RAY_VERSION}",
            "build_args": {"PYTHON_VERSION": MODEL_PYTHON, "RAY_VERSION": RAY_VERSION},
        }
        click.echo(json.dumps([spec], indent=2))
        return

    models = REGISTRY.list_models()
    for project in projects:
        if project not in models:
            raise click.ClickException(f"Model '{project}' is not registered.")
    if not projects:
        projects = [
            name for name, manifest in models.items() if manifest.runtimes.apptainer
        ]

    specs = []
    for project in projects:
        manifest = models[project]
        specs.append(
            {
                "id": project,
                "model_dir": Path(manifest.model_dir).name,
                "image": f"vhmodels-{project}",
                "tag": f"{manifest.model.version}-ray{RAY_VERSION}",
                "build_args": _image_build_args(project, manifest),
            }
        )
    click.echo(json.dumps(specs, indent=2))


@main.command()
@click.argument("project")
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Output SIF path (default: vhmodels-<project>.sif).",
)
def create_apptainer_image(project, output):
    """Create an Apptainer image for a specific model."""
    if not REGISTRY.has_model(project):
        raise click.ClickException(f"Model '{project}' is not registered.")

    manifest = REGISTRY.get_model(project)

    host_platform = _determine_current_platform()
    use_lima = host_platform.startswith("macos-")
    if not use_lima and not host_platform.startswith("linux-"):
        raise click.ClickException(
            "Apptainer images can only be built on Linux or on macOS with Lima."
        )
    # macOS builds the linux-x86_64 image in an ARM Lima VM with Rosetta.
    target_platform = "linux-x86_64" if use_lima else host_platform

    supported_platforms = manifest.supported_platforms
    if target_platform not in supported_platforms:
        raise click.ClickException(
            f"Target platform '{target_platform}' is not supported; "
            f"supported platforms are: {', '.join(supported_platforms)}"
        )

    package_dir = Path(__file__).resolve().parent.parent
    template_path = package_dir / "envs" / "Apptainer"

    if not template_path.is_file():
        raise click.ClickException(
            f"Apptainer definition template not found at {template_path}"
        )
    build_args = _image_build_args(project, manifest)

    image_path = Path(output or f"vhmodels-{project}.sif").expanduser().resolve()
    if image_path.exists():
        raise click.ClickException(
            f"Output image '{image_path}' already exists; choose another "
            "path or remove it first."
        )

    if not image_path.parent.is_dir():
        raise click.ClickException(
            f"Output directory '{image_path.parent}' does not exist."
        )
    if use_lima and not lima_utils.is_lima_shared_path(image_path):
        raise click.ClickException(
            "On macOS, the output image must be under your home directory "
            "so Lima can access it."
        )

    uv_cache_path = _uv_build_cache_dir()
    if use_lima and not lima_utils.is_lima_shared_path(uv_cache_path):
        raise click.ClickException(
            "On macOS, the uv build cache must be under your home "
            "directory so Lima can access it. Set "
            "UV_CACHE_DIR to a path under your home directory."
        )

    if use_lima:
        try:
            lima_utils.ensure_lima_instance()
        except RuntimeError as error:
            raise click.ClickException(str(error)) from error
    else:
        _check_apptainer_installed()

    try:
        uv_cache_path.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise click.ClickException(
            f"Could not create Apptainer build cache at '{uv_cache_path}'."
        ) from error

    click.echo(f"Using uv build cache '{uv_cache_path}'.")

    definition = template_path.read_text(encoding="utf-8")
    model_dir = build_args["MODEL_DIR"]
    torch_backend = build_args["TORCH_BACKEND"]
    exclude_file = build_args["EXCLUDE_FILE"]
    replacements = {
        "{project}": project,
        "{model_dir}": model_dir,
        "{python_version}": build_args["PYTHON_VERSION"],
        "{ray_version}": build_args["RAY_VERSION"],
        "{requirements_file}": build_args["REQUIREMENTS_FILE"],
        "{torch_backend_arg}": (
            f"--torch-backend {torch_backend}" if torch_backend else ""
        ),
        "{exclude_arg}": (
            f"--excludes /opt/vhmodels-src/vhmodels/models/{model_dir}/{exclude_file}"
            if exclude_file
            else ""
        ),
    }
    for placeholder, value in replacements.items():
        definition = definition.replace(placeholder, value)

    click.echo(f"Building Apptainer image '{image_path}'...")
    try:
        temp_parent = image_path.parent if use_lima else None
        with tempfile.TemporaryDirectory(
            prefix="vhmodels-apptainer-", dir=temp_parent
        ) as temp_dir:
            build_context = Path(temp_dir)
            shutil.copytree(
                package_dir,
                build_context / "vhmodels",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            definition_path = build_context / "Apptainer.def"
            definition_path.write_text(definition, encoding="utf-8")
            build_command = ["apptainer", "build"]
            if use_lima:
                # Lima's /tmp is a small RAM disk; build on the VM's disk.
                build_command = [
                    "env",
                    "APPTAINER_TMPDIR=/var/tmp",
                    *build_command,
                    "--arch",
                    "amd64",
                ]
            build_command += [
                "--bind",
                f"{uv_cache_path}:{_UV_BUILD_CACHE_DEST}",
                str(image_path),
                str(definition_path),
            ]
            if use_lima:
                build_command = lima_utils.lima_shell_command(
                    build_command, build_context
                )
            subprocess.run(
                build_command,
                check=True,
                cwd=build_context,
            )
        click.echo(f"Successfully created Apptainer image '{image_path}'.")
    except subprocess.CalledProcessError as error:
        raise click.ClickException("Failed to build Apptainer image.") from error


@main.command()
@click.argument("project", required=False)
@click.option("--all", "all_models", is_flag=True, help="Build every model with runtimes.uv.")
@click.option("--force", is_flag=True, help="Rebuild an up-to-date venv.")
def create_ray_env(project, all_models, force):
    """Create the uv venv (under $VHMODELS_VENV_DIR) a model's Ray actor runs in."""
    from vhmodels.vh_ray.envs import build_model_venv

    if all_models == bool(project):
        raise click.UsageError("Pass either a PROJECT or --all.")
    if project and not REGISTRY.has_model(project):
        raise click.ClickException(f"Model '{project}' is not registered.")
    if all_models:
        models = REGISTRY.list_models().items()
        projects = [name for name, manifest in models if manifest.runtimes.uv]
    else:
        projects = [project]
    # With --all, one failed build does not stop the others.
    failed = []
    for name in projects:
        try:
            build_model_venv(name, REGISTRY.get_model(name), force=force)
        except subprocess.CalledProcessError:
            failed.append(name)
            click.echo(f"Failed to build the Ray venv for '{name}'.", err=True)
        except (FileNotFoundError, RuntimeError) as error:
            failed.append(name)
            click.echo(str(error), err=True)
    if failed:
        raise click.ClickException(f"Ray venvs not built: {', '.join(failed)}.")


@main.command()
@click.argument("model_id")
@click.argument("data_json")
@click.option(
    "--runtime",
    type=click.Choice(["conda", "apptainer", "ray"]),
    default="apptainer",
    show_default=True,
)
@click.option(
    "--image-path",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Path to a custom Apptainer SIF image.",
)
def run(model_id, data_json, runtime, image_path):
    """Run a model directly from the CLI using a JSON string as input."""
    from vhmodels.vh_checker.factory import load_model

    try:
        data = json.loads(data_json)
        with load_model(model_id, runtime=runtime, image_path=image_path) as model:
            result = model.embed(data)
        click.echo(json.dumps(result, indent=2))
    except Exception as error:
        raise click.ClickException(str(error)) from error


if __name__ == "__main__":
    main()
