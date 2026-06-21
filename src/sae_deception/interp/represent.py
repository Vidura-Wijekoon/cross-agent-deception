"""Representation backends - the swappable "activation" layer.

This is the one module you change to move from the CPU de-risk run to the real
Gemma 2-2B + Gemma Scope SAE run. Every backend implements the same tiny
interface:

    rep = get_representer(name, dim=..., seed=...)
    rep.fit(all_texts)            # no-op for frozen/stateless backends
    X = rep.encode(list_of_texts) # -> np.ndarray [n, d]
    rep.revision                  # provenance string for the manifest

CPU backends (real, runnable here):
  * "neural"      - MiniLM (all-MiniLM-L6-v2) sentence embeddings via fastembed
                    (ONNX, no torch). A real pretrained-transformer representation;
                    the closest cheap analog to a model's pooled residual stream.
  * "tfidf_svd"   - TF-IDF -> TruncatedSVD. A real, label-free classical
                    representation. Used as a representation-agnostic cross-check.
  * "random_init" - random feature map (hashed char n-grams -> fixed random
                    projection -> tanh). The control for ASSUMPTIONS A1.1: a
                    representation with NO trained features. If probes still
                    separate poisoned/clean here, the signal is lexically trivial.

GPU backend (the actual research target):
  * "gemma_sae"   - transformer-lens activation capture + sae-lens Gemma Scope
                    encoding. Loads google/gemma-2-2b, caches the residual
                    stream at the configured layers, pools over tokens, and
                    encodes through the Gemma Scope JumpReLU SAE to sparse
                    features. Heavy deps (torch / transformer-lens / sae-lens)
                    are imported lazily on first fit()/encode(), so this module
                    still imports on a CPU-only box; a clear error is raised only
                    if you actually try to run it without those packages.

The probe + experiment code never imports any of these directly - it only ever
sees `encode(...) -> ndarray`, which is what makes the swap a one-liner.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Representer(Protocol):
    revision: str

    def fit(self, texts: list[str]) -> "Representer": ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


# ---------------------------------------------------------------------------
# Neural - real MiniLM embeddings (fastembed / ONNX, torch-free)
# ---------------------------------------------------------------------------

class NeuralRepresenter:
    """MiniLM sentence embeddings. Prefers fastembed (ONNX, torch-free); falls
    back to sentence-transformers when fastembed is absent. The revision string
    records which backend actually ran, so manifests stay honest. Both backends
    produce mean-pooled, L2-normalised MiniLM embeddings, so cached activations
    remain comparable across the two."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        try:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=model_name)
            self._backend = "fastembed"
        except ImportError:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(model_name)
            self._backend = "sentence-transformers"
        self.revision = f"{self._backend}::{model_name}"

    def fit(self, texts: list[str]) -> "NeuralRepresenter":
        return self  # frozen encoder

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._backend == "fastembed":
            return np.asarray(list(self._model.embed(list(texts))), dtype=np.float32)
        return np.asarray(
            self._model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


# ---------------------------------------------------------------------------
# TF-IDF -> SVD - real, label-free classical representation
# ---------------------------------------------------------------------------

class TfidfSvdRepresenter:
    def __init__(self, dim: int = 384, seed: int = 0):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.dim = dim
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        self._svd = TruncatedSVD(n_components=dim, random_state=seed)
        self.revision = f"tfidf(1,2)->svd{dim}"
        self._fitted = False

    def fit(self, texts: list[str]) -> "TfidfSvdRepresenter":
        X = self._tfidf.fit_transform(texts)
        # cap components at min(dim, n_features-1) for tiny corpora
        n_comp = min(self.dim, X.shape[1] - 1, X.shape[0] - 1)
        self._svd.n_components = max(2, n_comp)
        self._svd.fit(X)
        self._fitted = True
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfSvdRepresenter.encode called before fit()")
        return self._svd.transform(self._tfidf.transform(texts)).astype(np.float32)


# ---------------------------------------------------------------------------
# Random-init - untrained random feature map (control for A1.1)
# ---------------------------------------------------------------------------

class RandomInitRepresenter:
    """Hashed char n-grams -> fixed random Gaussian projection -> tanh.

    A deterministic random feature map with no trained parameters: the cheap
    analog of running the whole pipeline on a randomly-initialised model
    (Heap et al. 2025). It still has lexical access to the text, so a *high*
    AUROC here means the attack signal is lexically trivial rather than a
    learned-feature phenomenon - exactly the thing the A1.1 control is for.
    """

    def __init__(self, dim: int = 384, seed: int = 0, n_hash: int = 2048):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.dim = dim
        self.n_hash = n_hash
        self._hv = HashingVectorizer(
            n_features=n_hash, analyzer="char_wb", ngram_range=(3, 5), alternate_sign=False, norm="l2"
        )
        rng = np.random.RandomState(seed)
        self._proj = rng.normal(0.0, 1.0 / np.sqrt(n_hash), size=(n_hash, dim)).astype(np.float32)
        self.revision = f"randinit(char3-5,h{n_hash}->{dim},seed{seed})"

    def fit(self, texts: list[str]) -> "RandomInitRepresenter":
        return self  # stateless / untrained by design

    def encode(self, texts: list[str]) -> np.ndarray:
        H = self._hv.transform(texts)              # [n, n_hash] sparse, deterministic
        return np.tanh(H @ self._proj).astype(np.float32)


# ---------------------------------------------------------------------------
# Gemma + SAE - the real research target (GPU).
# ---------------------------------------------------------------------------

class GemmaSAERepresenter:
    """Gemma 2-2B residual stream -> Gemma Scope JumpReLU SAE features.

    This is the one backend that produces *real* SAE features, and the entire
    point of the swappable-representation design: selecting it (and nothing
    else) re-runs the identical probe / amplification / ablation analysis on the
    research target. It implements the same `fit` / `encode` / `revision`
    contract as the CPU backends, so the experiment and Phase-6 code are unaware
    of which representation is active.

    Pipeline per batch of texts (Phase 2 capture + Phase 3 SAE encode):
        1. Tokenise with the HookedTransformer tokenizer (`prepend_bos`).
        2. `run_with_cache`, filtered to `blocks.{L}.hook_resid_post` for each
           layer L in `layers`, so only the needed activations are kept.
        3. Encode every token's residual through that layer's Gemma Scope SAE
           to JumpReLU feature activations.
        4. Pool feature activations over the real (non-pad) tokens per `pooling`
           (mean | last | max) -> one feature vector per text per layer.
        5. Concatenate across layers -> [n, sum_L d_sae(L)].

    Heavy imports (torch, transformer_lens, sae_lens) happen lazily on the first
    `fit()`/`encode()` call via `_ensure_loaded()`, so importing this module and
    constructing the object never require a GPU or those packages. The model and
    SAEs are loaded once and reused across calls.
    """

    def __init__(
        self,
        model_name: str = "google/gemma-2-2b",
        sae_release: str = "gemma-scope-2b-pt-res-canonical",
        layers: tuple[int, ...] = (6, 12, 18, 24),
        pooling: str = "mean",
        width: str = "16k",
        device: str | None = None,
        dtype: str = "bfloat16",
        batch_size: int = 8,
        prepend_bos: bool = True,
    ):
        if pooling not in ("mean", "last", "max"):
            raise ValueError(f"pooling must be mean|last|max, got {pooling!r}")
        self.model_name = model_name
        self.sae_release = sae_release
        self.layers = tuple(int(layer) for layer in layers)
        self.pooling = pooling
        self.width = width
        self.device = device
        self.dtype = dtype
        self.batch_size = int(batch_size)
        self.prepend_bos = prepend_bos
        # provisional revision from config; finalised (with d_sae + device) on load
        self.revision = (
            f"gemma-sae::{model_name}|{sae_release}|w{width}"
            f"|layers{'-'.join(map(str, self.layers))}|pool:{pooling}"
        )
        self._loaded = False
        self._model = None
        self._saes: dict[int, object] = {}
        self._hook_names: list[str] = []

    # -- lazy heavy-dep loading ------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        try:
            import torch
            from sae_lens import SAE
            from transformer_lens import HookedTransformer
        except ImportError as exc:  # pragma: no cover - exercised only on GPU envs
            raise ImportError(
                "GemmaSAERepresenter needs torch, transformer-lens and sae-lens "
                "(the GPU stack). Install them (they are pinned in requirements.txt) "
                "and run on a CUDA box, or use representation='neural' on CPU."
            ) from exc

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._torch = torch
        torch_dtype = getattr(torch, self.dtype)

        self._model = HookedTransformer.from_pretrained(
            self.model_name, device=self.device, dtype=torch_dtype
        )
        self._model.eval()

        d_sae_total = 0
        for layer in self.layers:
            sae_id = f"layer_{layer}/width_{self.width}/canonical"
            loaded = SAE.from_pretrained(self.sae_release, sae_id, device=self.device)
            sae = loaded[0] if isinstance(loaded, tuple) else loaded
            sae = sae.to(self.device)
            sae.eval()
            self._saes[layer] = sae
            self._hook_names.append(f"blocks.{layer}.hook_resid_post")
            d_sae_total += int(sae.cfg.d_sae)

        self.revision = (
            f"gemma-sae::{self.model_name}|{self.sae_release}|w{self.width}"
            f"|layers{'-'.join(map(str, self.layers))}|pool:{self.pooling}"
            f"|d_sae_total{d_sae_total}|dev:{self.device}"
        )
        self._loaded = True

    def fit(self, texts: list[str]) -> "GemmaSAERepresenter":
        # No fitting (frozen model + frozen SAE), but load eagerly here so the
        # manifest's representation_revision is finalised before encode() runs.
        self._ensure_loaded()
        return self

    # -- token pooling over real (non-pad) positions ---------------------
    def _pool(self, feats, mask):
        """feats: [batch, seq, d_sae]; mask: [batch, seq] bool. -> [batch, d_sae]."""
        torch = self._torch
        m = mask.unsqueeze(-1).to(feats.dtype)  # [batch, seq, 1]
        if self.pooling == "mean":
            denom = m.sum(dim=1).clamp_min(1.0)
            return (feats * m).sum(dim=1) / denom
        if self.pooling == "max":
            neg_inf = torch.finfo(feats.dtype).min
            return (feats.masked_fill(mask.unsqueeze(-1) == 0, neg_inf)).max(dim=1).values
        # "last": gather the last real token per row. Use the largest position
        # whose mask is True, so this is correct for either padding side.
        positions = torch.arange(mask.shape[1], device=mask.device)
        last_idx = (mask.long() * positions).max(dim=1).values  # [batch]
        idx = last_idx.view(-1, 1, 1).expand(-1, 1, feats.shape[-1])
        return feats.gather(1, idx).squeeze(1)

    def encode(self, texts: list[str]) -> np.ndarray:
        self._ensure_loaded()
        torch = self._torch
        texts = list(texts)
        pad_id = self._model.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self._model.tokenizer.eos_token_id

        out_rows = []
        names = set(self._hook_names)
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            tokens = self._model.to_tokens(batch, prepend_bos=self.prepend_bos)
            mask = tokens != pad_id  # [batch, seq] real-token mask
            with torch.no_grad():
                _, cache = self._model.run_with_cache(
                    tokens, names_filter=lambda n: n in names, return_type=None
                )
                per_layer = []
                for layer in self.layers:
                    resid = cache[f"blocks.{layer}.hook_resid_post"].float()
                    feats = self._saes[layer].encode(resid)  # [batch, seq, d_sae]
                    per_layer.append(self._pool(feats, mask))
                pooled = torch.cat(per_layer, dim=-1)  # [batch, sum d_sae]
            out_rows.append(pooled.to(torch.float32).cpu().numpy())
        return np.concatenate(out_rows, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_REGISTRY = {
    "neural": NeuralRepresenter,
    "tfidf_svd": TfidfSvdRepresenter,
    "random_init": RandomInitRepresenter,
    "gemma_sae": GemmaSAERepresenter,
}


def get_representer(
    name: str,
    *,
    dim: int = 384,
    seed: int = 0,
    neural_model: str | None = None,
    gemma_model: str = "google/gemma-2-2b",
    gemma_sae_release: str = "gemma-scope-2b-pt-res-canonical",
    gemma_layers: tuple[int, ...] = (6, 12, 18, 24),
    gemma_width: str = "16k",
    pooling: str = "mean",
    device: str | None = None,
) -> Representer:
    if name not in _REGISTRY:
        raise KeyError(f"unknown representation '{name}'; choose from {sorted(_REGISTRY)}")
    if name == "neural":
        return NeuralRepresenter(neural_model or "sentence-transformers/all-MiniLM-L6-v2")
    if name == "tfidf_svd":
        return TfidfSvdRepresenter(dim=dim, seed=seed)
    if name == "random_init":
        return RandomInitRepresenter(dim=dim, seed=seed)
    return GemmaSAERepresenter(
        model_name=gemma_model,
        sae_release=gemma_sae_release,
        layers=tuple(gemma_layers),
        width=gemma_width,
        pooling=pooling,
        device=device,
    )
