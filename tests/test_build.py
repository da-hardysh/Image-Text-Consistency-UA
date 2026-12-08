"""Tests for Multi30K / XM3600 loaders, image-disjoint splits and pair building (synthetic data)."""
from __future__ import annotations

import io
import json
import random
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from semconsist import config
from semconsist.config import SplitConfig
from semconsist.data import build
from semconsist.data.build import PAIR_COLUMNS, build_dataset, build_pairs, make_splits
from semconsist.data.multi30k import ensure_flickr_images, load_multi30k
from semconsist.data.xm3600 import load_xm3600_uk


# ---------------------------------------------------------------- helpers

def image_bytes(fmt: str = "JPEG", color=(200, 30, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format=fmt)
    return buf.getvalue()


def fake_negatives(caption: str, rng: random.Random, types=None) -> list[dict]:
    """Two negative types for captions containing 'червоний', none otherwise."""
    if "червоний" not in caption:
        return []
    return [
        {"text": caption.replace("червоний", "зелений"), "neg_type": "color",
         "changed_from": "червоний", "changed_to": "зелений"},
        {"text": caption.replace("червоний", "жовтий"), "neg_type": "color",
         "changed_from": "червоний", "changed_to": "жовтий"},
        {"text": caption + " і кіт", "neg_type": "object", "changed_from": "", "changed_to": "кіт"},
    ]


def fake_traps(caption: str) -> list[dict]:
    if "синій" not in caption:
        return []
    return [{"text": caption.replace("синій", "блакитний"), "neg_type": "translation_trap",
             "changed_from": "синій", "changed_to": "блакитний"}]


def write_multi30k(root: Path, splits: dict[str, list[tuple[str, str, str]]]) -> tuple[Path, Path]:
    """splits: name -> [(image_file, uk, en)]; returns (captions_dir, splits_dir)."""
    captions_dir, splits_dir = root / "uk", root / "splits"
    captions_dir.mkdir(parents=True)
    splits_dir.mkdir(parents=True)
    for name, rows in splits.items():
        with open(captions_dir / f"{name}.json", "w", encoding="utf-8") as f:
            for _, uk, en in rows:
                f.write(json.dumps({"en": en, "uk": uk}, ensure_ascii=False) + "\n")
        (splits_dir / f"{name}.txt").write_text("".join(f"{img}\n" for img, _, _ in rows), encoding="utf-8")
    return captions_dir, splits_dir


def write_flickr_zip(path: Path, names: list[str]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for name in names:
            zf.writestr(f"flickr30k-images/{name}", image_bytes())
            zf.writestr(f"__MACOSX/flickr30k-images/._{name}", b"junk")


def write_xm3600(data_dir: Path, items: list[tuple[str, list[str], list[str], bytes]]) -> None:
    """items: (image_id, uk_captions, en_captions, image_bytes)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for lang, idx in (("uk", 1), ("en", 2)):
        table = pa.table({
            "image_id": [it[0] for it in items],
            "image_locale": ["en"] * len(items),
            "captions": [it[idx] for it in items],
            "image": [{"bytes": it[3], "path": None} for it in items],
        })
        pq.write_table(table, data_dir / f"{lang}-00000-of-00001.parquet")


def captions_df(n_train: int = 40, n_test: int = 10, n_xm: int = 6) -> pd.DataFrame:
    rows = []
    for i in range(n_train):
        for j in range(2 if i % 5 == 0 else 1):
            rows.append((f"tr{i}", f"Собака {i} грає, варіант {j}, червоний м'яч", "train"))
    for i in range(n_test):
        rows.append((f"te{i}", f"Чоловік {i} у синій куртці", "test_2016_flickr"))
    for i in range(n_xm):
        rows.append((f"xm{i}", f"Кіт {i} на червоний дивані", "xm3600"))
    df = pd.DataFrame(rows, columns=["image_id", "caption_uk", "source_split"])
    df["image_path"] = "/img/" + df["image_id"] + ".jpg"
    return df


# ---------------------------------------------------------------- multi30k

def test_load_multi30k_aligns_captions_and_images(tmp_path):
    captions_dir, splits_dir = write_multi30k(tmp_path, {
        "train": [("1.jpg", "Собака біжить.", "A dog runs."), ("2.jpg", " Двоє дітей. ", "Two kids.")],
        "test_2016_flickr": [("3.jpg", "Жінка читає.", "A woman reads.")],
    })
    df = load_multi30k(("train", "test_2016_flickr"), captions_dir=captions_dir, splits_dir=splits_dir)
    assert list(df.columns) == ["image_id", "image_file", "caption_uk", "caption_en", "source_split"]
    assert df["image_id"].tolist() == ["1", "2", "3"]
    assert df["caption_uk"].tolist()[1] == "Двоє дітей."
    assert df["source_split"].tolist() == ["train", "train", "test_2016_flickr"]


def test_load_multi30k_rejects_misaligned_files(tmp_path):
    captions_dir, splits_dir = write_multi30k(tmp_path, {"train": [("1.jpg", "а", "a")]})
    (splits_dir / "train.txt").write_text("1.jpg\n2.jpg\n")
    with pytest.raises(ValueError):
        load_multi30k(("train",), captions_dir=captions_dir, splits_dir=splits_dir)


def test_ensure_flickr_images_extracts_only_requested(tmp_path):
    zip_path, out_dir = tmp_path / "f.zip", tmp_path / "images"
    write_flickr_zip(zip_path, ["1.jpg", "2.jpg", "3.jpg"])

    got = ensure_flickr_images(["1.jpg", "3.jpg", "missing.jpg", "1.jpg"], zip_path=zip_path, out_dir=out_dir)
    assert set(got) == {"1.jpg", "3.jpg"}
    assert sorted(p.name for p in out_dir.iterdir()) == ["1.jpg", "3.jpg"]
    assert Image.open(got["1.jpg"]).size == (8, 8)

    # Idempotent: already extracted files are served without touching the archive.
    zip_path.unlink()
    again = ensure_flickr_images(["1.jpg", "3.jpg"], zip_path=zip_path, out_dir=out_dir)
    assert again == got
    with pytest.raises(FileNotFoundError):
        ensure_flickr_images(["2.jpg"], zip_path=zip_path, out_dir=out_dir)


# ---------------------------------------------------------------- xm3600

def test_load_xm3600_uk_one_row_per_caption(tmp_path):
    data_dir, images_dir = tmp_path / "data", tmp_path / "images"
    write_xm3600(data_dir, [
        ("aaa", ["Кіт спить", "Сірий кіт"], ["A cat sleeps", "A grey cat"], image_bytes("JPEG")),
        ("bbb", ["Червоне авто"], ["A red car"], image_bytes("PNG")),
        ("ccc", ["Гори"], ["Mountains"], image_bytes("JPEG")),
    ])
    df = load_xm3600_uk(limit=2, data_dir=data_dir, images_dir=images_dir)
    assert list(df.columns) == ["image_id", "image_path", "caption_uk", "caption_en"]
    assert df["image_id"].tolist() == ["aaa", "aaa", "bbb"]
    assert df["caption_en"].tolist() == ["A cat sleeps", "A grey cat", "A red car"]
    assert sorted(p.name for p in images_dir.iterdir()) == ["aaa.jpg", "bbb.jpg"]
    for path in df["image_path"].unique():
        with Image.open(path) as im:
            assert im.format == "JPEG"  # PNG input is re-encoded


# ---------------------------------------------------------------- splits

def test_make_splits_is_image_disjoint_and_deterministic():
    df = captions_df(n_train=200)
    out = make_splits(df, SplitConfig(val_images=20, decision_images=30, seed=1))
    assert set(out["split"]) == {"train", "val", "decision", "test_multi30k", "test_xm3600"}
    assert out.groupby("image_id")["split"].nunique().max() == 1
    images = out.groupby("split")["image_id"].nunique()
    assert images["val"] == 20 and images["decision"] == 30 and images["train"] == 150
    assert (out.loc[out["source_split"] == "xm3600", "split"] == "test_xm3600").all()

    again = make_splits(df.sample(frac=1, random_state=0), SplitConfig(val_images=20, decision_images=30, seed=1))
    key = ["image_id", "caption_uk"]
    merged = out.merge(again, on=key, suffixes=("", "_again"))
    assert (merged["split"] == merged["split_again"]).all()


def test_make_splits_scales_down_for_small_subsets_and_drops_leaks():
    df = captions_df(n_train=20)
    leak = pd.DataFrame([{"image_id": "te0", "caption_uk": "Витік", "source_split": "train",
                          "image_path": "/img/te0.jpg"}])
    out = make_splits(pd.concat([df, leak], ignore_index=True), SplitConfig())
    images = out.groupby("split")["image_id"].nunique()
    assert images["val"] == 3 and images["decision"] == 4 and images["train"] == 13
    assert "Витік" not in set(out["caption_uk"])


def test_make_splits_rejects_unknown_source():
    df = captions_df()
    df.loc[0, "source_split"] = "mystery"
    with pytest.raises(ValueError):
        make_splits(df)


# ---------------------------------------------------------------- pairs

def splitted(n_train: int = 40) -> pd.DataFrame:
    return make_splits(captions_df(n_train=n_train), SplitConfig(val_images=5, decision_images=5, seed=0))


def test_build_pairs_structure_and_labels():
    df = splitted()
    pairs = build_pairs(df, random.Random(0), neg_fn=fake_negatives, trap_fn=fake_traps)
    assert list(pairs.columns) == PAIR_COLUMNS
    assert pairs["pair_id"].is_unique

    pos = pairs[pairs["label"] == 1]
    assert len(pos) == len(df) and (pos["neg_type"] == "none").all()
    assert (pairs["label"] == 0).sum() == len(df)  # one negative per positive
    assert set(pairs["neg_type"]) <= {"none", "other_image", "color", "object", "translation_trap"}

    traps = pairs[pairs["neg_type"] == "translation_trap"]
    assert (traps["label"] == -1).all()
    assert set(traps["split"]) == {"test_multi30k"}  # only captions with "синій", never in train
    assert traps["text_uk"].str.contains("блакитн").all()

    # Every pair keeps the image and split of its source caption.
    image_split = df.drop_duplicates("image_id").set_index("image_id")["split"]
    assert (pairs["split"] == pairs["image_id"].map(image_split)).all()


def test_other_image_negatives_come_from_same_split_and_other_image():
    df = splitted()
    pairs = build_pairs(df, random.Random(0), other_image_neg_prob=1.0, neg_fn=fake_negatives, trap_fn=fake_traps)
    neg = pairs[pairs["label"] == 0]
    assert (neg["neg_type"] == "other_image").all()
    assert (neg["changed_to"] != neg["image_id"]).all()
    caption_image = df.set_index("caption_uk")["image_id"]
    assert (neg["text_uk"].map(caption_image) == neg["changed_to"]).all()
    image_split = df.drop_duplicates("image_id").set_index("image_id")["split"]
    assert (neg["changed_to"].map(image_split) == neg["split"]).all()


def test_textual_negatives_fall_back_to_other_image():
    df = splitted()
    pairs = build_pairs(df, random.Random(0), other_image_neg_prob=0.0, include_traps=False,
                        neg_fn=fake_negatives, trap_fn=fake_traps)
    neg = pairs[pairs["label"] == 0].merge(
        df[["image_id", "caption_uk"]].drop_duplicates("image_id"), on="image_id")
    has_red = neg["caption_uk"].str.contains("червоний")
    assert neg.loc[has_red, "neg_type"].isin(["color", "object"]).all()
    assert (neg.loc[~has_red, "neg_type"] == "other_image").all()
    assert (pairs["neg_type"] != "translation_trap").all()


def test_multiple_negatives_prefer_distinct_types():
    df = splitted()
    pairs = build_pairs(df, random.Random(0), neg_per_pos=2, other_image_neg_prob=0.0, include_traps=False,
                        neg_fn=fake_negatives, trap_fn=fake_traps)
    neg = pairs[pairs["label"] == 0]
    red_images = df.loc[df["caption_uk"].str.contains("червоний"), "image_id"]
    textual = neg[neg["image_id"].isin(red_images)]
    # Two negatives per caption, no duplicates, and both negative types used.
    assert len(neg) == 2 * len(df)
    assert not neg.duplicated(["image_id", "text_uk"]).any()
    assert set(textual["neg_type"]) == {"color", "object"}


def test_build_pairs_is_deterministic():
    df = splitted()
    a = build_pairs(df, random.Random(7), neg_fn=fake_negatives, trap_fn=fake_traps)
    b = build_pairs(df, random.Random(7), neg_fn=fake_negatives, trap_fn=fake_traps)
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------- end to end

def test_build_dataset_end_to_end(tmp_path, monkeypatch):
    train = [(f"{i}.jpg", f"Хлопчик {i} тримає червоний прапор", f"Boy {i}") for i in range(30)]
    test = [(f"{100 + i}.jpg", f"Жінка {i} в синій сукні", f"Woman {i}") for i in range(8)]
    test17 = [("x_abc.jpg", "Не з Flickr30K", "Not in Flickr30K")]
    captions_dir, splits_dir = write_multi30k(
        tmp_path, {"train": train, "test_2016_flickr": test, "test_2017_flickr": test17})
    flickr_dir = tmp_path / "flickr"
    flickr_dir.mkdir()
    write_flickr_zip(flickr_dir / "flickr30k-images.zip", [f for f, _, _ in train + test])
    write_xm3600(tmp_path / "xm", [(f"h{i}", [f"Кіт {i}", f"Кішка {i}"], [f"Cat {i}"], image_bytes())
                                    for i in range(4)])

    monkeypatch.setattr(config, "MULTI30K_UK_DIR", captions_dir)
    monkeypatch.setattr(config, "MULTI30K_SPLITS_DIR", splits_dir)
    monkeypatch.setattr(config, "FLICKR_DIR", flickr_dir)
    monkeypatch.setattr(config, "FLICKR_IMAGES_DIR", flickr_dir / "images")
    monkeypatch.setattr(config, "XM3600_DIR", tmp_path / "xm")
    monkeypatch.setattr(config, "XM3600_IMAGES_DIR", tmp_path / "xm_images")
    out_path = tmp_path / "processed" / "pairs.parquet"
    monkeypatch.setattr(config, "PAIRS_PATH", out_path)

    pairs = build_dataset(limit_images=20, seed=3, xm3600_limit=3,
                          splits=("train", "test_2016_flickr", "test_2017_flickr"),
                          neg_fn=fake_negatives, trap_fn=fake_traps)
    assert out_path.exists()
    pd.testing.assert_frame_equal(pd.read_parquet(out_path), pairs, check_dtype=False)

    images = pairs.groupby("split")["image_id"].nunique()
    assert images[["train", "val", "decision"]].sum() == 20
    assert images["test_multi30k"] == 8 and images["test_xm3600"] == 3
    assert "test_multi30k_2017" not in images  # image missing from the archive -> dropped
    assert pairs["image_path"].map(lambda p: Path(p).exists()).all()
    assert len(list((flickr_dir / "images").iterdir())) == 28  # only the needed files
    assert set(build.summarize_pairs(pairs).index) >= {"train", "test_multi30k", "test_xm3600", "total"}


# ---------------------------------------------------------------- real data (if downloaded)

@pytest.mark.skipif(not (config.MULTI30K_UK_DIR / "train.json").exists(), reason="Multi30K-uk not downloaded")
def test_real_multi30k_counts():
    df = load_multi30k()
    counts = df["source_split"].value_counts()
    assert counts["train"] == 29000 and counts["test_2016_flickr"] == 1000
    assert counts["test_2017_flickr"] == 1000 and counts["test_2018_flickr"] == 1071
    assert df["image_file"].str.endswith(".jpg").all()


@pytest.mark.skipif(not (config.XM3600_DIR / "uk-00000-of-00001.parquet").exists(), reason="XM3600 not downloaded")
def test_real_xm3600_sample(tmp_path):
    df = load_xm3600_uk(limit=3, images_dir=tmp_path)
    assert df["image_id"].nunique() == 3
    assert df["caption_uk"].str.len().gt(0).all() and df["caption_en"].notna().all()
    assert all(Path(p).exists() for p in df["image_path"])


def test_generator_crash_falls_back_to_other_image(caplog):
    def flaky(caption, rng, types=None):
        if "варіант 0" in caption:
            raise AttributeError("boom")
        return fake_negatives(caption, rng)

    df = splitted()
    pairs = build_pairs(df, random.Random(0), other_image_neg_prob=0.0, include_traps=False,
                        neg_fn=flaky, trap_fn=fake_traps)
    # Pairs are emitted as (positive, its negative), so the negative follows its positive.
    pos, neg = pairs.iloc[0::2].reset_index(drop=True), pairs.iloc[1::2].reset_index(drop=True)
    assert (pos["label"] == 1).all() and (neg["label"] == 0).all()
    crashed = pos["text_uk"].str.contains("варіант 0")
    assert crashed.any()
    assert (neg.loc[crashed, "neg_type"] == "other_image").all()
    assert neg.loc[~crashed & pos["text_uk"].str.contains("червоний"), "neg_type"].isin(["color", "object"]).all()
    assert "flaky failed" in caplog.text


def test_test_pairs_do_not_depend_on_training_subset():
    small = splitted(n_train=40)
    large = make_splits(captions_df(n_train=120), SplitConfig(val_images=5, decision_images=5, seed=0))
    cols = ["image_id", "text_uk", "label", "neg_type", "changed_to"]

    def test_pairs(df):
        pairs = build_pairs(df, random.Random(5), neg_fn=fake_negatives, trap_fn=fake_traps)
        return pairs.loc[pairs["split"].str.startswith("test"), cols].reset_index(drop=True)

    pd.testing.assert_frame_equal(test_pairs(small), test_pairs(large))


def test_source_pair_id_and_collapsed_traps():
    from semconsist.data.build import mark_collapsed_traps

    df = pd.DataFrame({"image_id": ["a", "b"], "image_path": ["a.jpg", "b.jpg"],
                       "caption_uk": ["Синій велосипед стоїть.", "Синя машина їде."], "split": "test_multi30k"})
    trap_text = {"Синій велосипед стоїть.": "Блакитний велосипед стоїть.", "Синя машина їде.": "Блакитна машина їде."}

    def traps(caption):
        return [{"text": trap_text[caption], "neg_type": "translation_trap", "changed_from": caption.split()[0].lower(),
                 "changed_to": trap_text[caption].split()[0].lower()}]

    pairs = build_pairs(df, random.Random(0), other_image_neg_prob=0.0, neg_fn=fake_negatives, trap_fn=traps)
    assert (pairs["label"] == -1).sum() == 2
    positives = pairs[pairs["label"] == 1].set_index("image_id")["pair_id"]
    for row in pairs.itertuples():
        assert row.source_pair_id == positives[row.image_id]

    translations = {"Синій велосипед стоїть.": "A blue bike is standing.",
                    "Блакитний велосипед стоїть.": "The blue bike is standing",   # collapses
                    "Синя машина їде.": "A blue car is driving.",
                    "Блакитна машина їде.": "A light blue car is driving."}       # stays visible
    pairs["text_en"] = pairs["text_uk"].map(translations).fillna("other")
    marked = mark_collapsed_traps(pairs)
    types = marked[marked["label"] == -1].set_index("image_id")["neg_type"]
    assert types["a"] == "translation_trap" and types["b"] == "trap_visible"
    assert (marked["label"] == pairs["label"]).all()  # labels stay -1 (no correct answer)
    assert mark_collapsed_traps(marked).equals(marked)  # idempotent
    # A rephrasing of another part of the sentence does not keep the distinction: still a trap.
    pairs["text_en"] = pairs["text_uk"].map({**translations, "Блакитна машина їде.": "A blue vehicle is moving."})
    types = mark_collapsed_traps(pairs).set_index("image_id").loc[lambda d: d["label"] == -1, "neg_type"]
    assert types["b"] == "translation_trap"


def test_distinction_visible_by_kind():
    from semconsist.data.build import distinction_visible, trap_kind

    assert trap_kind("дівчина", "дівчинка") == "girl" and trap_kind("синій", "блакитний") == "blue"
    assert trap_kind("кухар", "кухарка") == "gender" and trap_kind("капелюсі", "шапці") == "hat"
    assert distinction_visible("A girl rides a bike.", "A little girl rides a bike.", "дівчина", "дівчинка")
    assert not distinction_visible("A girl rides a bike.", "The girl is riding a bicycle.", "дівчина", "дівчинка")
    assert not distinction_visible("The cook in different colours.", "The cook in various kinds.", "кухар", "кухарка")
    assert distinction_visible("Three football players.", "Three women.", "футболістів", "футболісток")
    assert not distinction_visible("Blue hieroglyphs on a wall.", "Blue letters on a wall.", "синій", "блакитний")
    assert distinction_visible("A man in a hat.", "A man in a cap.", "капелюсі", "шапці")
