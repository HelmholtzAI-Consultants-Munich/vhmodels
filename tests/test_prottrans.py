# The file contains (basic) tests for ProtTrans
import pytest


_SEQUENCE = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQ"


@pytest.mark.integration
def test_t5_embeddings_are_reproducible_across_loads(load_model_or_skip):
    def embed():
        with load_model_or_skip("prottrans", "prot_t5_xl_uniref50") as model:
            return model.embed(input=[_SEQUENCE])

    assert embed() == embed()
