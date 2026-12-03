"""Where a model's Ray actor runs: its Apptainer image, or its image's nodes on Kubernetes."""

import shlex

IMAGE_NODES_LABEL = "vhmodels/image-nodes"


def image_nodes():
    """Whether the cluster's head carries ``vhmodels/image-nodes=true``: each model runs on nodes started from its image."""
    import ray

    if not ray.is_initialized():
        ray.init()
    return any(
        node["Alive"] and node["Labels"].get(IMAGE_NODES_LABEL) == "true"
        for node in ray.nodes()
    )


def image_node_selector(project):
    """Return the label_selector of the nodes that run the model's image."""
    return {"vhmodels/project": project}


def image_runtime_env(image_path, gpu=False):
    """Return the Ray runtime_env that runs an actor in the model's Apptainer image."""
    command = ["apptainer", "exec", *(["--nv"] if gpu else [])]
    command += [str(image_path), "/opt/venv/bin/python"]
    return {"py_executable": shlex.join(command)}
