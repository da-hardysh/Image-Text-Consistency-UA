"""Shared configuration: paths, model ids, device selection and training hyperparameters.

Importing this module sets HF_HOME so that all model weights live inside the project folder.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "models_cache"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "models_cache" / "ultralytics"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
CHECKPOINTS = OUTPUTS / "checkpoints"
RESULTS = OUTPUTS / "results"
FIGURES = RESULTS / "figures"

MULTI30K_UK_DIR = DATA_RAW / "multi30k_uk"          # train.json, test_*.json (JSON lines: {"en", "uk"})
MULTI30K_SPLITS_DIR = DATA_RAW / "multi30k_splits"  # train.txt, test_*.txt (image file names, line-aligned)
FLICKR_DIR = DATA_RAW / "flickr30k"                 # flickr30k-images.zip
FLICKR_IMAGES_DIR = FLICKR_DIR / "images"           # extracted jpgs
XM3600_DIR = DATA_RAW / "xm3600" / "data"           # uk-00000-of-00001.parquet, en-00000-of-00001.parquet
XM3600_IMAGES_DIR = DATA_RAW / "xm3600" / "images"

PAIRS_PATH = DATA_PROC / "pairs.parquet"
TRANSLATIONS_CACHE = DATA_PROC / "translations.parquet"
FEATURES_DIR = DATA_PROC / "features"

# Popular, free pretrained networks used by the method.
PATH_A_MODEL = "google/siglip2-base-patch16-224"   # Path A: image + Ukrainian text (multilingual)
PATH_B_MODEL = "openai/clip-vit-base-patch32"      # Path B: image + English translation
MT_MODEL = "facebook/nllb-200-distilled-600M"      # Ukrainian -> English translation
MT_SRC_LANG = "ukr_Cyrl"
MT_TGT_LANG = "eng_Latn"
YOLO_MODEL = "yolo11n.pt"                          # optional object detector (COCO, 80 classes)

LABEL_CONSISTENT = 1
LABEL_INCONSISTENT = 0
VERDICTS = ("consistent", "inconsistent", "unsure")
VERDICTS_UK = {
    "consistent": "Узгоджено",
    "inconsistent": "Невідповідність",
    "unsure": "Не впевнений",
}

SEED = 42


@dataclass
class TrainConfig:
    epochs: int = 5
    batch_size: int = 64
    lr_text: float = 2e-5
    lr_head: float = 1e-3
    weight_decay: float = 0.01
    unfreeze_last_n_text_layers: int = 2
    early_stopping_patience: int = 2
    max_len_a: int = 64   # SigLIP 2 was trained with padding="max_length", max_length=64, lowercased text
    max_len_b: int = 77   # CLIP context length
    seed: int = SEED
    limit_images: int | None = None  # use a subset of images for quick runs


@dataclass
class SplitConfig:
    val_images: int = 1000
    decision_images: int = 2000
    seed: int = SEED


def get_device() -> str:
    import torch

    forced = os.environ.get("SEMCONSIST_DEVICE", "").strip().lower()  # e.g. "cpu": a computer without a GPU
    if forced in ("cpu", "cuda", "mps"):
        return forced
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int = SEED) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_dirs() -> None:
    for d in (DATA_PROC, FEATURES_DIR, CHECKPOINTS, RESULTS, FIGURES, FLICKR_IMAGES_DIR, XM3600_IMAGES_DIR):
        d.mkdir(parents=True, exist_ok=True)

# Zero-shot calibration for Path B: CLIP has no sigmoid bias, so P(consistent) = sigmoid(a * cos + b).
# Chosen so that a typical matching Flickr caption (cos ~0.30) maps above 0.5 and a random caption (cos ~0.20) below.
CLIP_ZERO_SHOT_SCALE = 40.0
CLIP_ZERO_SHOT_BIAS = -10.0
# Zero-shot calibration for Path A. SigLIP 2's own logit_bias (about -16.8) encodes the prior of its
# pre-training batches, where one caption in tens of thousands matches an image, so the native probability
# of a correct caption is ~0.015. For a balanced "does this caption fit?" question we add a prior shift:
# 6.3 = -logit(0.0018), the accuracy-optimal threshold on native probabilities on the decision split.
# It changes only calibration (never the ranking), and the trained head starts from the shifted bias.
SIGLIP_ZERO_SHOT_BIAS_SHIFT = 6.3


def required_models(path_b_backbones=None) -> tuple[str, ...]:
    """Hugging Face ids the method needs: path A, the translator and path B of each given backbone.

    Without ``path_b_backbones`` only the configured Path B backbone (PATH_B_BACKBONE) counts, so a copy of the
    program that ships SigLIP 2 + NLLB-200 (and no CLIP) is complete for the web app.
    """
    backbones = list(path_b_backbones or [PATH_B_BACKBONE])
    return tuple(dict.fromkeys([PATH_A_MODEL, MT_MODEL, *(PATH_B_BACKBONES[b] for b in backbones)]))


def models_cached(path_b_backbones=None) -> bool:
    """True when all Hugging Face models of the method (see :func:`required_models`) are in the local cache."""
    hub = Path(os.environ.get("HF_HOME", ROOT / "models_cache")) / "hub"
    return all(any((hub / f"models--{m.replace('/', '--')}" / "snapshots").glob("*/config.json"))
               for m in required_models(path_b_backbones))


def enable_offline_mode(path_b_backbones=None) -> bool:
    """Forbid Hub network calls (update checks, safetensors auto-conversion) once models are local.

    Must run before ``huggingface_hub`` is imported; returns whether offline mode is on.
    """
    if models_cached(path_b_backbones):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    return os.environ.get("HF_HUB_OFFLINE") == "1"


# ---------------------------------------------------------------------------- Path B backbone
# Path B scores the image against the English NLLB translation. "clip" is CLIP ViT-B/32 (the original
# design); "siglip2" is the same SigLIP 2 network as Path A, so the two paths then differ only in the
# language of the text (Ukrainian vs its English translation) and their disagreement isolates
# language / translation effects. Both are fine-tuned the same way (last text layers + head).
PATH_B_BACKBONES = {"clip": PATH_B_MODEL, "siglip2": PATH_A_MODEL}
# Default backbone of Path B, chosen on the decision split by `scripts/run_all.py --compare`
# (6000 images, 3 epochs, 2026-10-14; see outputs/results/summary.md); SEMCONSIST_PATH_B_BACKBONE overrides it.
PATH_B_BACKBONE = os.environ.get("SEMCONSIST_PATH_B_BACKBONE", "siglip2")
if PATH_B_BACKBONE not in PATH_B_BACKBONES:
    raise ValueError(f"PATH_B_BACKBONE must be one of {tuple(PATH_B_BACKBONES)}, got {PATH_B_BACKBONE!r}")
PATH_B_BACKBONE_UK = {"clip": "CLIP", "siglip2": "SigLIP 2"}

# Abstention ("unsure") rule of the decision module and the fusion feature set, chosen on the decision split
# by cross-validated AURC with the one-standard-error rule (semconsist.decision.select_configuration; 6000 images,
# 3 epochs, re-run 2026-10-14 with the maximum-probability baseline). No disagreement-based rule ("veto",
# "soft:*", "learned:conf+dis*") nor the learned error predictor beat the plain confidence of the predicted class
# there; they stay available via --uncertainty.
DEFAULT_UNCERTAINTY = "confidence"
DEFAULT_FUSION_FEATURES = "probs"


def path_model_id(path_key: str, backbone: str | None = None) -> str:
    """Hugging Face id of the backbone of path ``A`` or ``B`` (Path B: ``backbone`` or PATH_B_BACKBONE)."""
    if path_key == "A":
        return PATH_A_MODEL
    if path_key != "B":
        raise ValueError("path_key must be 'A' or 'B'")
    backbone = backbone or PATH_B_BACKBONE
    if backbone not in PATH_B_BACKBONES:
        raise ValueError(f"Unknown Path B backbone {backbone!r}; expected one of {tuple(PATH_B_BACKBONES)}")
    return PATH_B_BACKBONES[backbone]


def backbone_of(model_id: str) -> str:
    """Short backbone name ("siglip2" / "clip") of a model id; unknown ids keep their own name."""
    return next((k for k, v in PATH_B_BACKBONES.items() if v == model_id), model_id)


def feature_cache_key(model_id: str, fallback: str) -> str:
    """Name of the on-disk image-feature cache of a backbone.

    The image towers are frozen, so the features depend only on the backbone: SigLIP 2 features live in
    ``A.pt`` (shared by Path A and a SigLIP 2 Path B), CLIP features in ``B.pt``.
    """
    return {PATH_A_MODEL: "A", PATH_B_MODEL: "B"}.get(model_id, fallback)
