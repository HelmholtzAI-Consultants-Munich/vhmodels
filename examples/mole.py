"""Predict antimicrobial activity for example molecules with MolE.

Runs locally or in the Slurm jobs, which set the VHMODELS_* variables."""

import os
from pathlib import Path

import vhmodels


default_data_dir = Path(__file__).resolve().parent.parent / "example_data"
data_dir = Path(os.environ.get("VHMODELS_DATA_DIR", str(default_data_dir)))
output_dir = Path(os.environ.get("VHMODELS_OUTPUT_DIR", "output"))

with vhmodels.load_model(project="mole") as model:
    results = model.predict(
        input=str(data_dir / "MolE" / "examples_molecules.tsv")
    )

output_path = output_dir / "mole_predictions.tsv"
output_path.parent.mkdir(parents=True, exist_ok=True)
with output_path.open("w", encoding="utf-8") as output_file:
    output_file.write("pred_id\tantimicrobial_predictive_probability\n")
    for pred_id, probability in results.items():
        output_file.write(f"{pred_id}\t{probability}\n")
print(f"Wrote predictions to {output_path}.")
