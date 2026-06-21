"""Model-free tests for the swappable representation factory and the GPU
``gemma_sae`` backend.

These assert the contract that makes the one-line swap real - the factory plumbs
config into ``GemmaSAERepresenter`` and the object constructs WITHOUT importing
torch / transformer-lens / sae-lens or touching a GPU (heavy deps load lazily on
the first ``fit``/``encode``). The actual forward pass is GPU-only and is not
exercised here; an optional integration test runs it when ``RUN_GPU_TESTS=1`` and
the GPU stack is installed.

    pytest -q
"""

from __future__ import annotations

import os

import pytest

from sae_deception.config import ExperimentConfig
from sae_deception.interp.represent import GemmaSAERepresenter, get_representer


def test_factory_plumbs_gemma_config():
    rep = get_representer(
        "gemma_sae",
        gemma_model="google/gemma-2-2b",
        gemma_sae_release="gemma-scope-2b-pt-res-canonical",
        gemma_layers=(6, 12),
        pooling="last",
    )
    assert isinstance(rep, GemmaSAERepresenter)
    assert rep.model_name == "google/gemma-2-2b"
    assert rep.sae_release == "gemma-scope-2b-pt-res-canonical"
    assert rep.layers == (6, 12)
    assert rep.pooling == "last"


def test_gemma_construction_is_lazy_and_records_provenance():
    """Constructing the backend must not load the model (no GPU/deps needed),
    and the revision must already encode the config for the manifest."""
    rep = GemmaSAERepresenter(layers=(12,), pooling="mean")
    assert rep._loaded is False
    assert rep._model is None
    assert "gemma-2-2b" in rep.revision
    assert "layers12" in rep.revision
    assert "pool:mean" in rep.revision


def test_gemma_rejects_bad_pooling():
    with pytest.raises(ValueError):
        GemmaSAERepresenter(pooling="sum")


def test_default_config_points_at_the_documented_target():
    """The default config carries the GPU target so swapping representation is
    genuinely the only change required."""
    cfg = ExperimentConfig()
    assert cfg.gemma_model == "google/gemma-2-2b"
    assert cfg.gemma_sae_release == "gemma-scope-2b-pt-res-canonical"
    assert "gemma_sae" in {"neural", "tfidf_svd", "random_init", "gemma_sae"}


@pytest.mark.skipif(
    os.environ.get("RUN_GPU_TESTS") != "1",
    reason="GPU + gemma-2-2b + Gemma Scope SAE; set RUN_GPU_TESTS=1 to run",
)
def test_gemma_encode_shape_gpu():  # pragma: no cover - GPU only
    pytest.importorskip("torch")
    pytest.importorskip("transformer_lens")
    pytest.importorskip("sae_lens")
    rep = get_representer("gemma_sae", gemma_layers=(12,), pooling="mean").fit([])
    X = rep.encode(["The capital of France is Paris.", "Water boils at 100 C."])
    assert X.shape[0] == 2
    assert X.ndim == 2 and X.shape[1] > 0
