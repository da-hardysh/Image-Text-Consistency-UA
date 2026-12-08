"""Inference for one path: P(consistent | image, text) from a trained checkpoint or zero-shot."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image

from semconsist import config
from semconsist.models.encoders import (
    PATH_MODELS,
    TEXT_COLUMNS,
    ConsistencyHead,
    DualEncoder,
    ImageLike,
    cache_image_features,
)

log = logging.getLogger(__name__)


class PathModel:
    """Path A (SigLIP 2 on Ukrainian text) or path B (CLIP or SigLIP 2 on the English translation).

    In zero-shot mode the head has a zero MLP and the backbone calibration, i.e. it computes
    sigmoid(scale * cos + bias): SigLIP's own logit_scale and logit_bias (+ the prior shift from config),
    CLIP's constants from config. A checkpoint is used only if training finished ("complete" in meta.json);
    its backbone is read from meta.json. Without a checkpoint Path B uses ``backbone`` (default:
    ``config.PATH_B_BACKBONE``).
    """

    def __init__(self, path_key: str, encoder: DualEncoder, head: ConsistencyHead, mode: str, meta: dict | None = None):
        self.path_key = path_key
        self.encoder = encoder
        self.head = head.to(encoder.device).eval()
        self._mode = mode
        self.meta = meta or {}

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def text_col(self) -> str:
        return TEXT_COLUMNS[self.path_key]

    @property
    def backbone(self) -> str:
        """Short backbone name: "siglip2" or "clip"."""
        return config.backbone_of(self.encoder.model_id)

    @property
    def feature_key(self) -> str:
        """Image-feature cache of this backbone (shared by all paths with the same frozen image tower)."""
        return config.feature_cache_key(self.encoder.model_id, self.path_key)

    @classmethod
    def load(
        cls,
        path_key: str,
        checkpoint_dir: str | Path | None = None,
        device: str | None = None,
        *,
        zero_shot: bool = False,
        encoder: DualEncoder | None = None,
        backbone: str | None = None,
    ) -> "PathModel":
        """Load the trained checkpoint (default CHECKPOINTS/path_{key}) or fall back to zero-shot.

        ``backbone`` ("clip" / "siglip2") selects the network of a zero-shot Path B; a trained checkpoint
        always uses the backbone it was trained with.
        """
        if path_key not in PATH_MODELS:
            raise ValueError("path_key must be 'A' or 'B'")
        ckpt = Path(checkpoint_dir) if checkpoint_dir else config.CHECKPOINTS / f"path_{path_key}"
        files = all((ckpt / f).exists() for f in ("meta.json", "head.pt", "text_layers.pt"))
        meta = json.loads((ckpt / "meta.json").read_text()) if files else {}
        has_ckpt = files and bool(meta.get("complete"))
        if files and not has_ckpt and not zero_shot:
            log.warning("Checkpoint %s is not marked complete (interrupted training?) - using zero-shot path %s",
                        ckpt, path_key)
        elif checkpoint_dir and not files and not zero_shot:
            log.warning("No checkpoint in %s - using zero-shot path %s", ckpt, path_key)

        if has_ckpt and not zero_shot:
            encoder = encoder or DualEncoder(meta["model_id"], device=device, max_length=meta.get("max_length"))
            encoder.load_text_state(torch.load(ckpt / "text_layers.pt", map_location="cpu", weights_only=True))
            saved = torch.load(ckpt / "head.pt", map_location="cpu", weights_only=True)
            head = ConsistencyHead(**saved["init_kwargs"])
            head.load_state_dict(saved["state_dict"])
            return cls(path_key, encoder, head, "trained", {**meta, "checkpoint_dir": str(ckpt)})

        encoder = encoder or DualEncoder(config.path_model_id(path_key, backbone), device=device)
        scale, bias = encoder.zero_shot_params()
        head = ConsistencyHead(encoder.dim, init_scale=scale, init_bias=bias)
        meta = {"path_key": path_key, "model_id": encoder.model_id, "zero_shot_scale": scale, "zero_shot_bias": bias}
        return cls(path_key, encoder, head, "zero-shot", meta)

    # ------------------------------------------------------------------ scoring
    @torch.no_grad()
    def score_embeddings(self, img_emb: torch.Tensor, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        """P(consistent) for image embeddings [N, D] (or one [D] broadcast to all texts) and N texts."""
        texts = list(texts)
        if img_emb.ndim == 1:
            img_emb = img_emb.unsqueeze(0).expand(len(texts), -1)
        if len(img_emb) != len(texts):
            raise ValueError(f"{len(img_emb)} image embeddings for {len(texts)} texts")
        dev = self.encoder.device
        out = []
        for i in range(0, len(texts), batch_size):
            txt = self.encoder.encode_texts(texts[i : i + batch_size], batch_size=batch_size).to(dev)
            out.append(torch.sigmoid(self.head(img_emb[i : i + batch_size].to(dev), txt)).float().cpu())
        return torch.cat(out).numpy() if out else np.empty(0, dtype=np.float32)

    def encode_images(self, images: Sequence[ImageLike]) -> torch.Tensor:
        return self.encoder.encode_images(images)

    def predict_proba(self, images: Sequence[ImageLike] | ImageLike, texts: Sequence[str] | str) -> np.ndarray:
        """Pairwise P(consistent). A single image is scored against every text."""
        texts = [texts] if isinstance(texts, str) else list(texts)
        images = [images] if isinstance(images, (Image.Image, str, Path)) else list(images)
        if len(images) == 1 and len(texts) > 1:
            return self.score_embeddings(self.encode_images(images)[0], texts)
        return self.score_embeddings(self.encode_images(images), texts)

    def score_pairs(
        self,
        pairs_df: pd.DataFrame,
        text_col: str | None = None,
        batch_size: int = 256,
        features_dir: Path | None = None,
    ) -> np.ndarray:
        """P(consistent) for every row of a pairs table (image_id, image_path, text column).

        Image embeddings come from (and extend) the on-disk feature cache; identical texts are encoded once.
        Rows whose image cannot be read get NaN.
        """
        text_col = text_col or self.text_col
        images = dict(zip(pairs_df["image_id"].astype(str), pairs_df["image_path"]))
        feats = cache_image_features(self.feature_key, images, encoder=self.encoder, features_dir=features_dir)
        ids = pairs_df["image_id"].astype(str).to_numpy()
        ok = np.array([i in feats for i in ids])
        result = np.full(len(pairs_df), np.nan, dtype=np.float32)
        if not ok.any():
            return result

        texts = pairs_df[text_col].astype(str).to_numpy()[ok]
        uniq, inverse = np.unique(texts, return_inverse=True)
        txt_emb = self.encoder.encode_texts(list(uniq), batch_size=batch_size)
        img_emb = torch.stack([feats[i] for i in ids[ok]])
        txt_emb = txt_emb[torch.from_numpy(inverse.reshape(-1))]
        dev = self.encoder.device
        probs = []
        with torch.no_grad():
            for i in range(0, len(img_emb), 4096):
                logits = self.head(img_emb[i : i + 4096].to(dev), txt_emb[i : i + 4096].to(dev))
                probs.append(torch.sigmoid(logits).float().cpu())
        result[ok] = torch.cat(probs).numpy()
        return result
