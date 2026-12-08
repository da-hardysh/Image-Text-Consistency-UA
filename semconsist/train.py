"""Fine-tuning of one path (A: SigLIP 2 + Ukrainian text, B: CLIP or SigLIP 2 + English translation).

The image tower is frozen and its embeddings are read from the feature cache; only the last N layers of the
text tower and the ConsistencyHead are trained with binary cross-entropy on consistent / inconsistent pairs.

Checkpoints are written to ``<checkpoint_dir>.partial`` during training and moved into place only when
training ends, with ``"complete": true`` in meta.json; an interrupted run never replaces a finished model.

CLI:
    python -m semconsist.train --path A --epochs 5 --limit-images 2000
    python -m semconsist.train --path B --backbone siglip2
    python -m semconsist.train --path both
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from semconsist import config
from semconsist.config import TrainConfig
from semconsist.models.encoders import (
    PATH_MODELS,
    TEXT_COLUMNS,
    ConsistencyHead,
    DualEncoder,
    cache_image_features,
)

log = logging.getLogger(__name__)

LOG_COLUMNS = ["epoch", "train_loss", "val_loss", "val_acc", "val_auc", "seconds"]


def default_checkpoint_dir(path_key: str) -> Path:
    return config.CHECKPOINTS / f"path_{path_key}"


def backbone_checkpoint_dir(root: Path, backbone: str) -> Path:
    """Checkpoint of Path B with a given backbone inside a checkpoint root (e.g. path_B_siglip2)."""
    return Path(root) / f"path_B_{backbone}"


def _limit_images(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    if n is None:
        return df
    ids = np.sort(df["image_id"].unique())
    if len(ids) <= n:
        return df
    keep = np.random.default_rng(seed).choice(ids, size=n, replace=False)
    return df[df["image_id"].isin(keep)]


def _ensure_text_column(pairs: pd.DataFrame, path_key: str) -> pd.DataFrame:
    col = TEXT_COLUMNS[path_key]
    if col in pairs.columns and pairs[col].notna().all():
        return pairs
    from semconsist.translate import add_translations

    log.info("Column %s is missing - translating with NLLB", col)
    return add_translations(pairs)


class _PairBatches:
    """Index-based view of pairs: image embedding row ids, texts and labels."""

    def __init__(self, df: pd.DataFrame, text_col: str, image_index: dict[str, int]):
        self.img_idx = torch.tensor([image_index[i] for i in df["image_id"]], dtype=torch.long)
        self.texts = df[text_col].astype(str).tolist()
        self.labels = torch.tensor(df["label"].to_numpy(), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.texts)

    def batches(self, batch_size: int, order: np.ndarray | None = None):
        order = np.arange(len(self)) if order is None else order
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            yield self.img_idx[idx], [self.texts[i] for i in idx], self.labels[idx]


@torch.no_grad()
def _evaluate(encoder: DualEncoder, head: ConsistencyHead, img_mat: torch.Tensor, data: _PairBatches,
              batch_size: int) -> dict[str, float]:
    encoder.model.eval()
    head.eval()
    logits = []
    for img_idx, texts, _ in data.batches(batch_size * 2):
        txt = encoder.text_forward(encoder.tokenize(texts))
        logits.append(head(img_mat[img_idx.to(img_mat.device)], txt).float().cpu())
    logits = torch.cat(logits)
    y = data.labels
    probs = torch.sigmoid(logits).numpy()
    auc = roc_auc_score(y.numpy(), probs) if len(np.unique(y.numpy())) == 2 else float("nan")
    return {
        "val_loss": float(F.binary_cross_entropy_with_logits(logits, y)),
        "val_acc": float(((probs >= 0.5) == y.numpy().astype(bool)).mean()),
        "val_auc": float(auc),
    }


def _save_checkpoint(out_dir: Path, encoder: DualEncoder, head: ConsistencyHead, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in head.state_dict().items()},
                "init_kwargs": head.init_kwargs()}, out_dir / "head.pt")
    torch.save(encoder.trainable_state_dict(), out_dir / "text_layers.pt")
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))


def read_meta(checkpoint_dir: Path) -> dict | None:
    path = Path(checkpoint_dir) / "meta.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def is_complete(checkpoint_dir: Path) -> bool:
    """True when the directory holds a checkpoint whose training ran to the end."""
    meta = read_meta(checkpoint_dir)
    files = all((Path(checkpoint_dir) / f).exists() for f in ("head.pt", "text_layers.pt"))
    return bool(meta and meta.get("complete") and files)


def _publish(staging: Path, final: Path) -> None:
    """Mark the staged checkpoint complete and swap it in place of the previous one."""
    meta = read_meta(staging) or {}
    (staging / "meta.json").write_text(json.dumps({**meta, "complete": True}, ensure_ascii=False, indent=2))
    old = final.with_name(final.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if final.exists():
        os.replace(final, old)
    os.replace(staging, final)
    shutil.rmtree(old, ignore_errors=True)


def training_signature(model_id: str, cfg: TrainConfig, train_df: pd.DataFrame, val_df: pd.DataFrame,
                       text_col: str) -> str:
    """Fingerprint of everything that determines the trained weights (data, model, hyperparameters, seed)."""
    init = (config.SIGLIP_ZERO_SHOT_BIAS_SHIFT, config.CLIP_ZERO_SHOT_SCALE, config.CLIP_ZERO_SHOT_BIAS)
    h = hashlib.sha1(json.dumps({"model_id": model_id, "cfg": asdict(cfg), "init": init}, sort_keys=True).encode())
    for df in (train_df, val_df):
        cols = df[["image_id", text_col, "label"]].astype(str)
        h.update(pd.util.hash_pandas_object(cols, index=False).to_numpy().tobytes())
    return h.hexdigest()


def train_path(
    path_key: str,
    pairs: pd.DataFrame | None = None,
    cfg: TrainConfig = TrainConfig(),
    *,
    device: str | None = None,
    encoder: DualEncoder | None = None,
    checkpoint_dir: Path | None = None,
    log_path: Path | None = None,
    features_dir: Path | None = None,
    verbose: bool = True,
    skip_if_trained: bool = False,
    backbone: str | None = None,
) -> dict:
    """Fine-tune path `A` or `B`; returns dict(best_epoch, best_val_auc, log_path, checkpoint_dir).

    ``backbone`` ("clip" / "siglip2", default ``config.PATH_B_BACKBONE``) is the network of Path B; it is
    ignored when ``encoder`` is given. Both backbones are trained the same way (the last text layers + head;
    SigLIP 2 with its own text conventions: lowercase, 64 tokens).

    The CSV log starts with epoch 0 = the zero-shot state before any update.
    `cfg.limit_images` caps the number of train images; validation keeps max(limit // 4, 100) images.
    With ``skip_if_trained`` a complete checkpoint trained on the same data with the same settings is
    reused (training is deterministic for a fixed seed), which lets an interrupted multi-run resume.
    """
    if path_key not in PATH_MODELS:
        raise ValueError("path_key must be 'A' or 'B'")
    config.set_seed(cfg.seed)
    checkpoint_dir = Path(checkpoint_dir or default_checkpoint_dir(path_key))
    log_path = Path(log_path or config.RESULTS / f"train_log_{path_key}.csv")
    text_col = TEXT_COLUMNS[path_key]

    if pairs is None:
        pairs = pd.read_parquet(config.PAIRS_PATH)
    pairs = pairs[pairs["label"].isin([0, 1]) & pairs["split"].isin(["train", "val"])]
    train_df = _limit_images(pairs[pairs["split"] == "train"], cfg.limit_images, cfg.seed)
    val_limit = None if cfg.limit_images is None else max(cfg.limit_images // 4, 100)
    val_df = _limit_images(pairs[pairs["split"] == "val"], val_limit, cfg.seed)
    if train_df.empty or val_df.empty:
        raise ValueError("Both 'train' and 'val' splits must contain labelled pairs")
    both = _ensure_text_column(pd.concat([train_df, val_df]), path_key)
    train_df, val_df = both[both["split"] == "train"], both[both["split"] == "val"]

    model_id = encoder.model_id if encoder else config.path_model_id(path_key, backbone)
    signature = training_signature(model_id, cfg, train_df, val_df, text_col)
    if skip_if_trained and is_complete(checkpoint_dir):
        meta = read_meta(checkpoint_dir)
        if meta.get("signature") == signature:
            log.info("[%s] %s already holds this training run - skipping", path_key, checkpoint_dir)
            return {"best_epoch": meta["best_epoch"], "best_val_auc": meta["best_val_auc"],
                    "log_path": str(log_path), "checkpoint_dir": str(checkpoint_dir), "skipped": True}

    max_len = cfg.max_len_a if "siglip" in model_id.lower() else cfg.max_len_b
    encoder = encoder or DualEncoder(model_id, device=device, max_length=max_len)
    dev = encoder.device

    images = dict(zip(both["image_id"].astype(str), both["image_path"]))
    feats = cache_image_features(config.feature_cache_key(encoder.model_id, path_key), images, encoder=encoder,
                                 features_dir=features_dir)
    image_ids = sorted(feats)
    image_index = {i: n for n, i in enumerate(image_ids)}
    img_mat = torch.stack([feats[i] for i in image_ids]).to(dev)
    train_df = train_df[train_df["image_id"].astype(str).isin(image_index)]
    val_df = val_df[val_df["image_id"].astype(str).isin(image_index)]
    train_data = _PairBatches(train_df.assign(image_id=train_df["image_id"].astype(str)), text_col, image_index)
    val_data = _PairBatches(val_df.assign(image_id=val_df["image_id"].astype(str)), text_col, image_index)

    text_params = encoder.set_trainable_text(cfg.unfreeze_last_n_text_layers)
    scale, bias = encoder.zero_shot_params()
    head = ConsistencyHead(encoder.dim, init_scale=scale, init_bias=bias).to(dev)

    def groups(params, lr):
        decay = [p for p in params if p.ndim >= 2]
        no_decay = [p for p in params if p.ndim < 2]
        return [{"params": decay, "lr": lr, "weight_decay": cfg.weight_decay},
                {"params": no_decay, "lr": lr, "weight_decay": 0.0}]

    optimizer = torch.optim.AdamW(groups(text_params, cfg.lr_text) + groups(list(head.parameters()), cfg.lr_head))
    steps_per_epoch = max(1, -(-len(train_data) // cfg.batch_size))
    total_steps = steps_per_epoch * cfg.epochs
    warmup = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:  # linear warm-up, then linear decay to zero
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    meta = {
        "path_key": path_key,
        "model_id": encoder.model_id,
        "backbone": config.backbone_of(encoder.model_id),
        "family": encoder.family,
        "text_col": text_col,
        "max_length": encoder.max_length,
        "unfreeze_last_n_text_layers": cfg.unfreeze_last_n_text_layers,
        "zero_shot_scale": scale,
        "zero_shot_bias": bias,
        "n_train_pairs": len(train_data),
        "n_val_pairs": len(val_data),
        "n_train_images": int(train_df["image_id"].nunique()),
        "train_seed": cfg.seed,
        "train_config": asdict(cfg),
        "signature": signature,
        "complete": False,
    }
    staging = checkpoint_dir.with_name(checkpoint_dir.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    def write_row(row: dict) -> None:
        rows.append(row)
        with open(log_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=LOG_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        if verbose:
            log.info("[%s] " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
                     path_key)

    t0 = time.perf_counter()
    write_row({"epoch": 0, "train_loss": float("nan"), **_evaluate(encoder, head, img_mat, val_data, cfg.batch_size),
               "seconds": round(time.perf_counter() - t0, 2)})
    best = {"epoch": 0, "auc": rows[0]["val_auc"]}
    _save_checkpoint(staging, encoder, head, {**meta, "best_epoch": 0, "best_val_auc": best["auc"]})
    rng = np.random.default_rng(cfg.seed)
    stale = 0

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        encoder.model.text_model.train(bool(text_params))
        head.train()
        losses = []
        batches = train_data.batches(cfg.batch_size, rng.permutation(len(train_data)))
        if verbose:
            from tqdm.auto import tqdm

            batches = tqdm(batches, total=steps_per_epoch, desc=f"path {path_key} epoch {epoch}", leave=False)
        for img_idx, texts, y in batches:
            txt = encoder.text_forward(encoder.tokenize(texts))
            logits = head(img_mat[img_idx.to(dev)], txt)
            loss = F.binary_cross_entropy_with_logits(logits, y.to(dev))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(text_params + list(head.parameters()), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())

        metrics = _evaluate(encoder, head, img_mat, val_data, cfg.batch_size)
        write_row({"epoch": epoch, "train_loss": float(np.mean(losses)), **metrics,
                   "seconds": round(time.perf_counter() - t0, 2)})
        if metrics["val_auc"] > best["auc"]:
            best = {"epoch": epoch, "auc": metrics["val_auc"]}
            stale = 0
            _save_checkpoint(staging, encoder, head, {**meta, "best_epoch": epoch, "best_val_auc": best["auc"]})
        else:
            stale += 1
            if stale >= cfg.early_stopping_patience:
                log.info("[%s] early stopping after epoch %d", path_key, epoch)
                break

    encoder.model.eval()
    _publish(staging, checkpoint_dir)
    return {"best_epoch": best["epoch"], "best_val_auc": best["auc"],
            "log_path": str(log_path), "checkpoint_dir": str(checkpoint_dir)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tune path A (SigLIP 2, uk) and/or path B (CLIP, en).")
    parser.add_argument("--path", choices=["A", "B", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--limit-images", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--unfreeze", type=int, default=TrainConfig.unfreeze_last_n_text_layers,
                        help="number of last text-transformer layers to fine-tune (0 = head only)")
    parser.add_argument("--lr-text", type=float, default=TrainConfig.lr_text)
    parser.add_argument("--lr-head", type=float, default=TrainConfig.lr_head)
    parser.add_argument("--backbone", choices=tuple(config.PATH_B_BACKBONES), default=config.PATH_B_BACKBONE,
                        help="network of path B (default: %(default)s)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = replace(TrainConfig(), epochs=args.epochs, limit_images=args.limit_images, batch_size=args.batch_size,
                  unfreeze_last_n_text_layers=args.unfreeze, lr_text=args.lr_text, lr_head=args.lr_head)
    pairs = pd.read_parquet(config.PAIRS_PATH)
    for key in (["A", "B"] if args.path == "both" else [args.path]):
        result = train_path(key, pairs, cfg, device=args.device, backbone=args.backbone)
        print(json.dumps({"path": key, **result}, ensure_ascii=False))


if __name__ == "__main__":
    main()
