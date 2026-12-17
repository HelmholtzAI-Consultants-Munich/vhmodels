import anndata as ad
import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from vhmodels.utils.device import resolve_torch_device
from vhmodels.vh_checker.base import BaseModel


class Nicheformer(BaseModel):
    PROJECT = "nicheformer"
    DEFAULT_BATCH_SIZE = 32

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = None
        self.batch_size = None

    def load_model(self, model, resources, **kwargs):
        """Load the Nicheformer model and tokenizer from Hugging Face.

        Options: ``device``; ``max_inputs``, the most cells per request; and
        ``batch_size``, the most cells embedded at once, which bounds a
        request's memory. Neither is limited by default.
        """
        weights = resources["weights"]

        self.device = resolve_torch_device(torch, kwargs.get("device", "auto"))
        self.max_inputs = kwargs.get("max_inputs")
        self.batch_size = kwargs.get("batch_size")
        self.model = AutoModelForMaskedLM.from_pretrained(
            weights["repo_id"], trust_remote_code=True
        ).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            weights["repo_id"], trust_remote_code=True
        )
        self.model.eval()

    def embed(self, input, **kwargs):
        """Create cell embeddings from technology-mean and AnnData paths.

        Parameters
        ----------
        input : dict
            Mapping with ``technology_mean`` (a ``.npy`` path) and ``data``
            (an ``.h5ad`` path).
        batch_size : int, optional
            Number of cells tokenized and embedded at once. Defaults to 32,
            and to at most the load option ``batch_size``.
        max_cells : int, optional
            Limit processing to the first cells in the dataset. Good for smoke tests. Defaults to None (process all cells).

        Returns
        -------
        dict
            A dictionary containing ``output`` as a list of cell embeddings.
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        batch_size = kwargs.get("batch_size", self.batch_size or self.DEFAULT_BATCH_SIZE)
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer.")
        if self.batch_size:
            batch_size = min(batch_size, self.batch_size)

        max_cells = kwargs.get("max_cells")
        if max_cells is not None and (
            not isinstance(max_cells, int)
            or isinstance(max_cells, bool)
            or max_cells <= 0
        ):
            raise ValueError("max_cells must be a positive integer.")

        technology_mean = np.load(input["technology_mean"])
        self.tokenizer._load_technology_mean(technology_mean)

        adata = ad.read_h5ad(input["data"], backed="r")
        embeddings = []
        try:
            cell_count = adata.n_obs
            if max_cells is not None:
                cell_count = min(cell_count, max_cells)
            self.check_input_count(
                cell_count, "cells", "Pass max_cells to embed only the first cells."
            )

            for start in range(0, cell_count, batch_size):
                stop = min(start + batch_size, cell_count)
                batch_adata = adata[start:stop].to_memory()
                tokenized = self.tokenizer(batch_adata)
                input_ids = tokenized["input_ids"].to(self.device)
                attention_mask = tokenized["attention_mask"].to(self.device)

                with torch.no_grad():
                    batch_embeddings = self.model.get_embeddings(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        layer=-1,
                        with_context=False,
                    )

                embeddings.extend(batch_embeddings.cpu().tolist())
        finally:
            adata.file.close()

        return {"output": embeddings}

    def predict(self, input, **kwargs):
        raise NotImplementedError("Nicheformer does not support predict().")

    def generate(self, input, **kwargs):
        pass
