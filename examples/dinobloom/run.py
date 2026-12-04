"""Embed one example blood cell image with DinoBloom.

Runs locally or in the Slurm jobs, which set the VHMODELS_* variables."""

import os
from pathlib import Path

import vhmodels


data_dir = Path(__file__).resolve().parent / "data"
output_dir = Path(os.environ.get("VHMODELS_OUTPUT_DIR", "output"))

with vhmodels.load_model(project="dinobloom", model="s") as model:
    embeddings = model.embed(input=str(data_dir / "001.bmp"))

output_path = output_dir / "dinobloom_embeddings.txt"
output_path.parent.mkdir(parents=True, exist_ok=True)
with output_path.open("w", encoding="utf-8") as output_file:
    for index, embedding in enumerate(embeddings, start=1):
        output_file.write(f"embedding{index}:\n\n{embedding}\n\n")
print(f"Wrote embeddings to {output_path}.")
