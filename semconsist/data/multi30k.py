"""Multi30K-uk loader and selective extraction of Flickr30K images.

Multi30K-uk ships captions as JSON lines ({"en", "uk"}); the image file names come from
the original Multi30K split lists, which are line-aligned with the JSON files.
"""
from __future__ import annotations

import logging
import os
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from semconsist import config

log = logging.getLogger(__name__)

DEFAULT_SPLITS = ("train", "test_2016_flickr", "test_2017_flickr", "test_2018_flickr")
FLICKR_ZIP_NAME = "flickr30k-images.zip"

COLUMNS = ["image_id", "image_file", "caption_uk", "caption_en", "source_split"]


def _read_split(split: str, captions_dir: Path, splits_dir: Path) -> pd.DataFrame:
    captions_path = captions_dir / f"{split}.json"
    names_path = splits_dir / f"{split}.txt"
    for p in (captions_path, names_path):
        if not p.exists():
            raise FileNotFoundError(f"Multi30K file not found: {p}")

    captions = pd.read_json(captions_path, lines=True, dtype=False)
    image_files = [line.strip() for line in names_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(image_files) != len(captions):
        raise ValueError(
            f"{split}: {len(captions)} captions but {len(image_files)} image names; files are not aligned"
        )

    df = pd.DataFrame(
        {
            "image_file": image_files,
            "caption_uk": captions["uk"].astype(str).str.strip(),
            "caption_en": captions["en"].astype(str).str.strip(),
        }
    )
    df["image_id"] = df["image_file"].map(lambda f: Path(f).stem)
    df["source_split"] = split
    return df[COLUMNS]


def load_multi30k(
    splits: tuple[str, ...] = DEFAULT_SPLITS,
    captions_dir: Path | None = None,
    splits_dir: Path | None = None,
) -> pd.DataFrame:
    """Load Multi30K-uk captions joined with their Flickr image file names.

    Returns one row per caption: image_id (file stem), image_file, caption_uk, caption_en, source_split.
    """
    captions_dir = Path(captions_dir or config.MULTI30K_UK_DIR)
    splits_dir = Path(splits_dir or config.MULTI30K_SPLITS_DIR)
    frames = [_read_split(s, captions_dir, splits_dir) for s in splits]
    df = pd.concat(frames, ignore_index=True)
    df = df[df["caption_uk"] != ""].reset_index(drop=True)
    return df


def _zip_index(zf: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    """Map bare file name -> zip entry, ignoring directories and macOS resource forks."""
    index: dict[str, zipfile.ZipInfo] = {}
    for info in zf.infolist():
        if info.is_dir() or info.filename.startswith("__MACOSX"):
            continue
        name = os.path.basename(info.filename)
        if name and not name.startswith("._"):
            index.setdefault(name, info)
    return index


def ensure_flickr_images(
    image_files: list[str],
    zip_path: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Path]:
    """Extract only the requested Flickr30K images from the archive (idempotent).

    Returns image_file -> local Path for every image that is available. Files missing from the
    archive (e.g. Multi30K test 2017/2018 images, which are not part of Flickr30K) are skipped
    with a warning.
    """
    zip_path = Path(zip_path or config.FLICKR_DIR / FLICKR_ZIP_NAME)
    out_dir = Path(out_dir or config.FLICKR_IMAGES_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = list(dict.fromkeys(image_files))
    result: dict[str, Path] = {}
    pending: list[str] = []
    for name in wanted:
        target = out_dir / name
        if target.exists() and target.stat().st_size > 0:
            result[name] = target
        else:
            pending.append(name)
    if not pending:
        return result

    if not zip_path.exists():
        raise FileNotFoundError(f"Flickr30K archive not found: {zip_path}")

    missing: list[str] = []
    with zipfile.ZipFile(zip_path) as zf:
        index = _zip_index(zf)
        for name in pending:
            info = index.get(name)
            if info is None:
                missing.append(name)
                continue
            target = out_dir / name
            tmp = target.with_suffix(target.suffix + ".part")
            with zf.open(info) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst)
            tmp.replace(target)
            result[name] = target

    if missing:
        log.warning(
            "%d of %d requested images are not in %s (e.g. %s)",
            len(missing), len(wanted), zip_path.name, ", ".join(missing[:3]),
        )
    return result
