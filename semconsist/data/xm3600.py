"""Crossmodal-3600 (XM3600) Ukrainian captions as an out-of-domain test set.

The parquet files embed the images as JPEG bytes; they are written once to XM3600_IMAGES_DIR.
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from semconsist import config

UK_PARQUET = "uk-00000-of-00001.parquet"
EN_PARQUET = "en-00000-of-00001.parquet"
JPEG_MAGIC = b"\xff\xd8\xff"

COLUMNS = ["image_id", "image_path", "caption_uk", "caption_en"]


def _write_image(data: bytes, target: Path) -> None:
    if target.exists() and target.stat().st_size > 0:
        return
    tmp = target.with_suffix(".jpg.part")
    if data[:3] == JPEG_MAGIC:
        tmp.write_bytes(data)
    else:
        Image.open(io.BytesIO(data)).convert("RGB").save(tmp, format="JPEG", quality=95)
    tmp.replace(target)


def _english_captions(data_dir: Path) -> dict[str, list[str]]:
    path = data_dir / EN_PARQUET
    if not path.exists():
        return {}
    table = pq.read_table(path, columns=["image_id", "captions"])
    return {
        image_id: [str(c).strip() for c in captions if str(c).strip()]
        for image_id, captions in zip(table.column("image_id").to_pylist(), table.column("captions").to_pylist())
    }


def load_xm3600_uk(
    limit: int | None = None,
    data_dir: Path | None = None,
    images_dir: Path | None = None,
) -> pd.DataFrame:
    """Load XM3600 Ukrainian captions; one row per caption.

    ``limit`` caps the number of images (taken in file order, which is sorted by a hash-like id).
    ``caption_en`` is an English caption of the same image (the i-th one for the i-th Ukrainian
    caption, cycling), or None if the English file is unavailable.
    """
    data_dir = Path(data_dir or config.XM3600_DIR)
    images_dir = Path(images_dir or config.XM3600_IMAGES_DIR)
    images_dir.mkdir(parents=True, exist_ok=True)
    uk_path = data_dir / UK_PARQUET
    if not uk_path.exists():
        raise FileNotFoundError(f"XM3600 Ukrainian parquet not found: {uk_path}")

    en_captions = _english_captions(data_dir)
    rows: list[dict] = []
    n_images = 0
    parquet = pq.ParquetFile(uk_path)
    for batch in parquet.iter_batches(batch_size=128, columns=["image_id", "captions", "image"]):
        for image_id, captions, image in zip(
            batch.column("image_id").to_pylist(),
            batch.column("captions").to_pylist(),
            batch.column("image").to_pylist(),
        ):
            if limit is not None and n_images >= limit:
                break
            captions = [str(c).strip() for c in captions or [] if str(c).strip()]
            if not captions or not image or not image.get("bytes"):
                continue
            target = images_dir / f"{image_id}.jpg"
            _write_image(image["bytes"], target)
            english = en_captions.get(image_id) or []
            for i, caption in enumerate(captions):
                rows.append(
                    {
                        "image_id": image_id,
                        "image_path": str(target),
                        "caption_uk": caption,
                        "caption_en": english[i % len(english)] if english else None,
                    }
                )
            n_images += 1
        if limit is not None and n_images >= limit:
            break

    return pd.DataFrame(rows, columns=COLUMNS)
