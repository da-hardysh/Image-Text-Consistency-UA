"""Dual (image/text) encoders for both paths, image-feature caching and the consistency head.

Path A: SigLIP 2 (multilingual) scores the image against the Ukrainian text directly.
Path B: CLIP scores the image against the English translation of the text.
Both image towers stay frozen, so image embeddings are computed once and cached on disk.
"""
from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from semconsist import config

log = logging.getLogger(__name__)

PATH_MODELS = {"A": config.PATH_A_MODEL, "B": config.PATH_B_MODEL}
TEXT_COLUMNS = {"A": "text_uk", "B": "text_en"}

ImageLike = Image.Image | str | Path


def load_image(image: ImageLike) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    with Image.open(image) as im:
        return im.convert("RGB")


def _pooled(output) -> torch.Tensor:
    """transformers 5 returns a model output from get_*_features; older versions return a tensor."""
    return output if isinstance(output, torch.Tensor) else output.pooler_output


class DualEncoder:
    """Thin wrapper over a SigLIP/CLIP checkpoint with the text conventions each model was trained with."""

    def __init__(
        self,
        model_id: str,
        device: str | None = None,
        max_length: int | None = None,
        *,
        model: nn.Module | None = None,
        tokenizer=None,
        image_processor=None,
    ):
        self.model_id = model_id
        self.device = device or config.get_device()
        if model is None:
            from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

            model = AutoModel.from_pretrained(model_id, dtype=torch.float32)
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            image_processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.family = "siglip" if "siglip" in self.model.config.model_type else "clip"
        # SigLIP 2 was trained on lowercased text padded to exactly 64 tokens (pooling uses the last position).
        self.lowercase = self.family == "siglip"
        self.max_length = max_length or (64 if self.family == "siglip" else 77)
        self.model.requires_grad_(False)

    # ------------------------------------------------------------------ properties
    @property
    def text_projection(self) -> nn.Module:
        return self.model.text_model.head if self.family == "siglip" else self.model.text_projection

    @property
    def text_layers(self) -> nn.ModuleList:
        return self.model.text_model.encoder.layers

    @property
    def dim(self) -> int:
        return self.text_projection.out_features

    def zero_shot_params(self) -> tuple[float, float]:
        """(scale, bias) of the zero-shot probability sigmoid(scale * cos + bias).

        SigLIP: its own logit_scale and logit_bias plus the prior shift from config (the native bias is
        tuned for one match among thousands of captions); CLIP: constants from config.
        """
        if self.family == "siglip":
            bias = float(self.model.logit_bias) + config.SIGLIP_ZERO_SHOT_BIAS_SHIFT
            return float(self.model.logit_scale.exp()), bias
        return config.CLIP_ZERO_SHOT_SCALE, config.CLIP_ZERO_SHOT_BIAS

    # ------------------------------------------------------------------ text
    def tokenize(self, texts: Sequence[str]) -> dict[str, torch.Tensor]:
        texts = [str(t).lower() if self.lowercase else str(t) for t in texts]
        if self.family == "siglip":
            enc = self.tokenizer(
                texts, padding="max_length", max_length=self.max_length, truncation=True, return_tensors="pt"
            )
            enc = {"input_ids": enc["input_ids"]}  # SigLIP attends over padding, exactly as in pre-training
        else:
            enc = self.tokenizer(
                texts, padding=True, max_length=self.max_length, truncation=True, return_tensors="pt"
            )
            enc = {k: enc[k] for k in ("input_ids", "attention_mask") if k in enc}
        return {k: v.to(self.device) for k, v in enc.items()}

    def n_tokens(self, texts: Sequence[str]) -> list[int]:
        """Token count of each text without truncation (to detect texts longer than ``max_length``)."""
        texts = [str(t).lower() if self.lowercase else str(t) for t in texts]
        return [len(ids) for ids in self.tokenizer(texts, truncation=False)["input_ids"]]

    def text_forward(self, tokens: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """L2-normalised text embeddings; keeps the autograd graph (used in training)."""
        return F.normalize(_pooled(self.model.get_text_features(**tokens)), dim=-1)

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str], batch_size: int = 128) -> torch.Tensor:
        texts = list(texts)
        if not texts:
            return torch.empty(0, self.dim)
        chunks = [
            self.text_forward(self.tokenize(texts[i : i + batch_size])).float().cpu()
            for i in range(0, len(texts), batch_size)
        ]
        return torch.cat(chunks)

    # ------------------------------------------------------------------ images
    def image_forward(self, images: Sequence[Image.Image]) -> torch.Tensor:
        pixel_values = self.image_processor(images=list(images), return_tensors="pt")["pixel_values"]
        emb = _pooled(self.model.get_image_features(pixel_values=pixel_values.to(self.device)))
        return F.normalize(emb, dim=-1)

    @torch.no_grad()
    def encode_images(self, images: Sequence[ImageLike], batch_size: int = 32, num_threads: int = 4) -> torch.Tensor:
        images = list(images)
        if not images:
            return torch.empty(0, self.dim)
        chunks = []
        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            for i in range(0, len(images), batch_size):
                batch = list(pool.map(load_image, images[i : i + batch_size]))
                chunks.append(self.image_forward(batch).float().cpu())
        return torch.cat(chunks)

    # ------------------------------------------------------------------ fine-tuning helpers
    def text_tower_named_parameters(self, last_n: int) -> dict[str, nn.Parameter]:
        """Parameters of the last `last_n` text transformer layers + final norm + text projection.

        Nothing from the image tower, the token embeddings or the earlier text layers is ever returned.
        """
        if last_n <= 0:
            return {}
        n_layers = len(self.text_layers)
        last_n = min(last_n, n_layers)
        wanted = [f"text_model.encoder.layers.{i}." for i in range(n_layers - last_n, n_layers)]
        wanted.append("text_model.final_layer_norm.")
        wanted.append("text_model.head." if self.family == "siglip" else "text_projection.")
        return {
            name: p for name, p in self.model.named_parameters() if any(name.startswith(w) for w in wanted)
        }

    def text_tower_parameters(self, last_n: int) -> list[nn.Parameter]:
        return list(self.text_tower_named_parameters(last_n).values())

    def set_trainable_text(self, last_n: int) -> list[nn.Parameter]:
        """Freeze everything, then unfreeze only the selected text-tower parameters."""
        self.model.requires_grad_(False)
        params = self.text_tower_parameters(last_n)
        for p in params:
            p.requires_grad_(True)
        return params

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().cpu().clone() for n, p in self.model.named_parameters() if p.requires_grad}

    def load_text_state(self, state: Mapping[str, torch.Tensor]) -> None:
        own = dict(self.model.named_parameters())
        unknown = [k for k in state if k not in own or not k.startswith(("text_model.", "text_projection."))]
        if unknown:
            raise KeyError(f"Unexpected parameters in text checkpoint: {unknown[:5]}")
        with torch.no_grad():
            for name, value in state.items():
                own[name].copy_(value.to(own[name].device, own[name].dtype))


# ---------------------------------------------------------------------- image feature cache
def features_path(model_key: str, features_dir: Path | None = None) -> Path:
    return Path(features_dir or config.FEATURES_DIR) / f"{model_key}.pt"


def load_feature_store(model_key: str, features_dir: Path | None = None) -> tuple[list[str], torch.Tensor]:
    path = features_path(model_key, features_dir)
    if not path.exists():
        return [], torch.empty(0)
    store = torch.load(path, map_location="cpu", weights_only=True)
    if store.get("model_id") != PATH_MODELS[model_key]:
        log.warning("Ignoring %s: cached for %s", path, store.get("model_id"))
        return [], torch.empty(0)
    return list(store["ids"]), store["feats"]


def _save_feature_store(model_key: str, ids: list[str], feats: torch.Tensor, features_dir: Path | None) -> None:
    path = features_path(model_key, features_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model_id": PATH_MODELS[model_key], "ids": ids, "feats": feats}, tmp)
    tmp.replace(path)


def cache_image_features(
    model_key: str,
    image_paths: Iterable[str | Path] | Mapping[str, str | Path],
    encoder: DualEncoder | None = None,
    batch_size: int = 32,
    device: str | None = None,
    features_dir: Path | None = None,
    chunk_size: int = 1024,
    show_progress: bool = True,
) -> dict[str, torch.Tensor]:
    """Return {image_id: embedding} for the requested images, encoding only those not yet in
    FEATURES_DIR/{model_key}.pt. `image_paths` is a list of paths (image_id = file stem) or a mapping
    image_id -> path. Unreadable images are skipped with a warning."""
    if model_key not in PATH_MODELS:
        raise ValueError(f"model_key must be one of {list(PATH_MODELS)}")
    if isinstance(image_paths, Mapping):
        wanted = {str(k): Path(v) for k, v in image_paths.items()}
    else:
        wanted = {Path(p).stem: Path(p) for p in image_paths}

    ids, feats = load_feature_store(model_key, features_dir)
    known = set(ids)
    missing = [i for i in wanted if i not in known]
    if missing:
        encoder = encoder or DualEncoder(PATH_MODELS[model_key], device=device)
        n_before = len(ids)
        chunks = range(0, len(missing), chunk_size)
        if show_progress and len(missing) > chunk_size:
            from tqdm.auto import tqdm

            chunks = tqdm(chunks, desc=f"image features {model_key}", unit="chunk")
        for start in chunks:
            chunk = [i for i in missing[start : start + chunk_size] if _readable(wanted[i])]
            if not chunk:
                continue
            new = encoder.encode_images([wanted[i] for i in chunk], batch_size=batch_size)
            ids = ids + chunk
            feats = torch.cat([feats.reshape(-1, new.shape[1]), new])
            # Save after every chunk so an interrupted run resumes where it stopped.
            _save_feature_store(model_key, ids, feats, features_dir)
        log.info("Encoded %d new images for path %s", len(ids) - n_before, model_key)

    index = {i: n for n, i in enumerate(ids)}
    return {i: feats[index[i]] for i in wanted if i in index}


def _readable(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception as exc:  # noqa: BLE001 - any decoding problem means "skip this image"
        log.warning("Skipping unreadable image %s: %s", path, exc)
        return False


# ---------------------------------------------------------------------- head
class ConsistencyHead(nn.Module):
    """Scores an (image, text) embedding pair.

    logit = scale * cos + bias + MLP([cos, img*txt, |img-txt|])
    `scale`/`bias` start from the backbone's zero-shot calibration and the MLP's last layer starts at zero,
    so before training the head reproduces the zero-shot probability and fine-tuning learns a correction.
    """

    def __init__(
        self,
        dim: int,
        hidden: int = 256,
        dropout: float = 0.1,
        init_scale: float = 10.0,
        init_bias: float = 0.0,
    ):
        super().__init__()
        self.dim, self.hidden, self.dropout = dim, hidden, dropout
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.bias = nn.Parameter(torch.tensor(float(init_bias)))
        self.mlp = nn.Sequential(
            nn.Linear(2 * dim + 1, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def features(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        cos = (img * txt).sum(-1, keepdim=True)
        # Rescale element-wise terms of unit vectors to O(1) magnitude.
        return torch.cat([cos, img * txt * self.dim, (img - txt).abs() * math.sqrt(self.dim)], dim=-1)

    def forward(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        cos = (img * txt).sum(-1)
        return self.scale * cos + self.bias + self.mlp(self.features(img, txt)).squeeze(-1)

    def init_kwargs(self) -> dict:
        return {"dim": self.dim, "hidden": self.hidden, "dropout": self.dropout}
