"""Tests for translation, encoders, training and scoring.

Fast tests use tiny randomly initialised SigLIP/CLIP models and a fake tokenizer (no downloads);
tests marked `slow` load the real pretrained models from models_cache.
"""
from __future__ import annotations

import csv
import json
import math

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from semconsist import config
from semconsist.config import TrainConfig
from semconsist.models.encoders import ConsistencyHead, DualEncoder, cache_image_features, load_feature_store
from semconsist.scoring import PathModel
from semconsist.train import LOG_COLUMNS, train_path
from semconsist.translate import Translator, add_translations

VOCAB = 100
COLORS = {"red": (220, 30, 30), "green": (30, 200, 40), "blue": (30, 40, 220)}


class FakeTokenizer:
    """Character-level stand-in for a HF tokenizer (eos id 1, pad id 0)."""

    def __init__(self):
        self.calls: list[tuple[list[str], object]] = []

    def __call__(self, texts, padding=True, max_length=16, truncation=True, return_tensors="pt"):
        texts = list(texts)
        self.calls.append((texts, padding))
        ids = [[3 + ord(c) % (VOCAB - 3) for c in t][: max_length - 1] + [1] for t in texts]
        length = max_length if padding == "max_length" else max(len(x) for x in ids)
        input_ids = torch.zeros(len(ids), length, dtype=torch.long)
        mask = torch.zeros(len(ids), length, dtype=torch.long)
        for row, seq in enumerate(ids):
            input_ids[row, : len(seq)] = torch.tensor(seq)
            mask[row, : len(seq)] = 1
        return {"input_ids": input_ids, "attention_mask": mask}


def make_tiny_encoder(family: str, seed: int = 0) -> DualEncoder:
    from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel, SiglipConfig, SiglipImageProcessor, SiglipModel

    torch.manual_seed(seed)
    text = dict(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                num_attention_heads=2, max_position_embeddings=16)
    vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                  image_size=32, patch_size=16)
    if family == "siglip":
        model = SiglipModel(SiglipConfig(text_config=text, vision_config=vision))
        processor = SiglipImageProcessor(size={"height": 32, "width": 32})
        model_id = "google/siglip2-base-patch16-224"
    else:
        text.update(eos_token_id=1, bos_token_id=0, pad_token_id=0)
        model = CLIPModel(CLIPConfig(text_config=text, vision_config=vision, projection_dim=16))
        processor = CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32})
        model_id = "openai/clip-vit-base-patch32"
    return DualEncoder(model_id, device="cpu", max_length=16, model=model, tokenizer=FakeTokenizer(),
                       image_processor=processor)


@pytest.fixture(scope="module")
def color_images(tmp_path_factory):
    root = tmp_path_factory.mktemp("images")
    paths = {}
    for n in range(12):
        name = list(COLORS)[n % 3]
        rgb = tuple(min(255, c + 3 * n) for c in COLORS[name])
        path = root / f"img{n:02d}_{name}.png"
        Image.new("RGB", (40, 30), rgb).save(path)
        paths[path.stem] = path
    return paths


def make_pairs(color_images) -> pd.DataFrame:
    rows = []
    for n, (image_id, path) in enumerate(color_images.items()):
        color = image_id.split("_")[1]
        wrong = [c for c in COLORS if c != color][n % 2]
        split = "train" if n < 8 else "val"
        for text, label in ((f"a {color} square", 1), (f"a {wrong} square", 0)):
            rows.append(dict(pair_id=len(rows), image_id=image_id, image_path=str(path), text_uk=text.upper(),
                             text_en=text, label=label, neg_type="none" if label else "color", split=split))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- head
def test_head_starts_at_zero_shot_calibration():
    head = ConsistencyHead(8, init_scale=5.0, init_bias=-2.0)
    img = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    txt = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    expected = 5.0 * (img * txt).sum(-1) - 2.0
    assert torch.allclose(head(img, txt), expected, atol=1e-6)
    assert head.features(img, txt).shape == (4, 17)


# ---------------------------------------------------------------------- encoders
@pytest.mark.parametrize("family", ["siglip", "clip"])
def test_encoders_return_unit_vectors(family, color_images):
    enc = make_tiny_encoder(family)
    img = enc.encode_images(list(color_images.values())[:5], batch_size=2)
    txt = enc.encode_texts(["one", "two words", "three"], batch_size=2)
    assert img.shape == (5, enc.dim) and txt.shape == (3, enc.dim)
    assert torch.allclose(img.norm(dim=-1), torch.ones(5), atol=1e-5)
    assert torch.allclose(txt.norm(dim=-1), torch.ones(3), atol=1e-5)
    assert not img.requires_grad and not txt.requires_grad


def test_siglip_lowercases_and_pads_to_max_length():
    enc = make_tiny_encoder("siglip")
    tokens = enc.tokenize(["Червоний М'ЯЧ"])
    texts, padding = enc.tokenizer.calls[-1]
    assert texts == ["червоний м'яч"] and padding == "max_length"
    assert set(tokens) == {"input_ids"} and tokens["input_ids"].shape[1] == 16

    clip = make_tiny_encoder("clip")
    clip.tokenize(["A Red Ball"])
    assert clip.tokenizer.calls[-1] == (["A Red Ball"], True)


@pytest.mark.parametrize("family", ["siglip", "clip"])
def test_only_last_text_layers_become_trainable(family):
    enc = make_tiny_encoder(family)
    params = enc.set_trainable_text(2)
    names = {n for n, p in enc.model.named_parameters() if p.requires_grad}
    assert len(params) == len(names) > 0
    assert all(n.startswith(("text_model.", "text_projection.")) for n in names)
    assert not any(n.startswith("text_model.encoder.layers.0.") for n in names)
    assert any(n.startswith("text_model.encoder.layers.2.") for n in names)
    assert not any("embeddings" in n or "vision" in n for n in names)
    assert enc.set_trainable_text(0) == []
    assert not any(p.requires_grad for p in enc.model.parameters())


def test_trainable_state_roundtrip():
    enc = make_tiny_encoder("clip")
    enc.set_trainable_text(1)
    state = {k: v + 1.0 for k, v in enc.trainable_state_dict().items()}
    other = make_tiny_encoder("clip", seed=1)
    other.load_text_state(state)
    params = dict(other.model.named_parameters())
    assert all(torch.equal(params[k], v) for k, v in state.items())
    with pytest.raises(KeyError):
        other.load_text_state({"vision_model.post_layernorm.weight": torch.zeros(32)})


def test_image_feature_cache_is_reused(tmp_path, color_images):
    enc = make_tiny_encoder("siglip")
    calls = []
    original = enc.image_forward
    enc.image_forward = lambda imgs: calls.append(len(imgs)) or original(imgs)
    paths = list(color_images.values())

    first = cache_image_features("A", paths[:4], encoder=enc, features_dir=tmp_path)
    assert sorted(first) == sorted(p.stem for p in paths[:4]) and sum(calls) == 4
    second = cache_image_features("A", {p.stem: p for p in paths[:6]}, encoder=enc, features_dir=tmp_path)
    assert sum(calls) == 6  # only the two new images were encoded
    assert torch.equal(first[paths[0].stem], second[paths[0].stem])
    ids, feats = load_feature_store("A", tmp_path)
    assert len(ids) == 6 and feats.shape == (6, enc.dim)


def test_unreadable_images_are_skipped(tmp_path, color_images):
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not an image")
    path = next(iter(color_images.values()))
    feats = cache_image_features("B", [path, broken], encoder=make_tiny_encoder("clip"), features_dir=tmp_path)
    assert set(feats) == {path.stem}


# ---------------------------------------------------------------------- translation
class EchoTranslator(Translator):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.generated: list[str] = []

    def _generate(self, texts):
        self.generated.extend(texts)
        return [f"EN:{t}" for t in texts]


def test_translator_uses_persistent_cache(tmp_path):
    cache = tmp_path / "translations.parquet"
    tr = EchoTranslator(cache_path=cache, batch_size=2, device="cpu")
    assert tr.translate(["кіт", "пес", "кіт", ""]) == ["EN:кіт", "EN:пес", "EN:кіт", ""]
    assert sorted(tr.generated) == ["кіт", "пес"]

    again = EchoTranslator(cache_path=cache, device="cpu")
    pairs = pd.DataFrame({"text_uk": ["пес", "кінь"]})
    out = add_translations(pairs, again, show_progress=False)
    assert out["text_en"].tolist() == ["EN:пес", "EN:кінь"]
    assert again.generated == ["кінь"]
    assert "text_en" not in pairs.columns


def test_translation_cache_is_keyed_by_decoding_settings(tmp_path):
    cache = tmp_path / "translations.parquet"
    greedy = EchoTranslator(cache_path=cache, device="cpu")
    greedy.translate(["кіт"])
    beams = EchoTranslator(cache_path=cache, device="cpu", num_beams=4)
    beams.translate(["кіт"])
    assert beams.generated == ["кіт"]  # greedy output is not reused for beam search
    again = EchoTranslator(cache_path=cache, device="cpu")
    again.translate(["кіт"])
    assert again.generated == []  # both settings survive in the same file
    assert set(pd.read_parquet(cache)["setting"]) == {greedy.setting, beams.setting}
    assert greedy.settings["num_beams"] == 1 and beams.settings["num_beams"] == 4


def test_legacy_cache_rows_count_as_default_fp16(tmp_path):
    from semconsist.translate import LEGACY_SETTING

    cache = tmp_path / "translations.parquet"
    pd.DataFrame({"text_uk": ["пес"], "text_en": ["dog"]}).to_parquet(cache)
    fp16 = EchoTranslator(cache_path=cache, device="cpu", half=True)
    assert fp16.setting == LEGACY_SETTING and fp16.translate(["пес"]) == ["dog"] and fp16.generated == []
    fp32 = EchoTranslator(cache_path=cache, device="cpu", half=False)
    assert fp32.translate(["пес"]) == ["EN:пес"]


# ---------------------------------------------------------------------- training + scoring
@pytest.mark.parametrize("path_key,family", [("A", "siglip"), ("B", "clip")])
def test_train_then_load_path_model(tmp_path, color_images, path_key, family):
    pairs = make_pairs(color_images)
    cfg = TrainConfig(epochs=2, batch_size=4, lr_head=5e-3, unfreeze_last_n_text_layers=1,
                      early_stopping_patience=5)
    ckpt, log_path = tmp_path / "ckpt", tmp_path / "log.csv"
    result = train_path(path_key, pairs, cfg, encoder=make_tiny_encoder(family), checkpoint_dir=ckpt,
                        log_path=log_path, features_dir=tmp_path / "features", verbose=False)

    with open(log_path) as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == LOG_COLUMNS
    assert [int(r["epoch"]) for r in rows] == [0, 1, 2]
    assert all(math.isfinite(float(r["train_loss"])) for r in rows[1:])
    assert result["best_epoch"] in (0, 1, 2) and 0.0 <= result["best_val_auc"] <= 1.0
    meta = json.loads((ckpt / "meta.json").read_text())
    assert meta["best_epoch"] == result["best_epoch"] and meta["text_col"] == ("text_uk" if path_key == "A" else "text_en")

    model = PathModel.load(path_key, ckpt, encoder=make_tiny_encoder(family, seed=7))
    assert model.mode == "trained"
    saved = torch.load(ckpt / "text_layers.pt", weights_only=True)
    params = dict(model.encoder.model.named_parameters())
    assert all(torch.equal(params[k], v) for k, v in saved.items())

    scores = model.score_pairs(pairs, features_dir=tmp_path / "features")
    assert scores.shape == (len(pairs),) and np.all((scores >= 0) & (scores <= 1))
    image = next(iter(color_images.values()))
    direct = model.predict_proba([image, image], ["a red square", "a blue square"])
    broadcast = model.predict_proba(image, ["a red square", "a blue square"])
    assert np.allclose(direct, broadcast, atol=1e-5)


def test_zero_shot_matches_native_siglip_formula(tmp_path, color_images):
    enc = make_tiny_encoder("siglip")
    model = PathModel.load("A", tmp_path / "missing", encoder=enc)
    assert model.mode == "zero-shot"
    image = next(iter(color_images.values()))
    texts = ["a red square", "a green square"]
    cos = enc.encode_images([image]) @ enc.encode_texts(texts).T
    bias = enc.model.logit_bias + config.SIGLIP_ZERO_SHOT_BIAS_SHIFT  # prior shift for a balanced question
    expected = torch.sigmoid(cos * enc.model.logit_scale.exp() + bias).squeeze(0)
    assert np.allclose(model.predict_proba(image, texts), expected.detach().numpy(), atol=1e-5)


def test_score_pairs_gives_nan_for_missing_images(tmp_path, color_images):
    model = PathModel.load("B", zero_shot=True, encoder=make_tiny_encoder("clip"))
    pairs = make_pairs(color_images).head(2).copy()
    pairs.loc[1, ["image_id", "image_path"]] = ["ghost", str(tmp_path / "ghost.jpg")]
    scores = model.score_pairs(pairs, features_dir=tmp_path)
    assert math.isfinite(scores[0]) and math.isnan(scores[1])


# ---------------------------------------------------------------------- real models (slow)
@pytest.mark.slow
def test_real_translation(tmp_path):
    (en,) = Translator(cache_path=tmp_path / "t.parquet").translate(["Собака біжить по зеленій траві."])
    assert "dog" in en.lower() and "grass" in en.lower()


@pytest.mark.slow
@pytest.mark.parametrize("path_key,texts", [
    ("A", ["червоне яблуко на столі", "синій автомобіль на дорозі"]),
    ("B", ["a red apple on a table", "a blue car on the road"]),
])
def test_real_zero_shot_prefers_matching_text(path_key, texts):
    image = Image.new("RGB", (224, 224), (250, 250, 250))
    from PIL import ImageDraw

    ImageDraw.Draw(image).ellipse((50, 50, 174, 174), fill=(200, 20, 20))
    model = PathModel.load(path_key, zero_shot=True)
    p_match, p_other = model.predict_proba(image, texts)
    assert p_match > p_other


def test_checkpoint_is_published_only_when_training_ends(tmp_path, color_images):
    pairs = make_pairs(color_images)
    cfg = TrainConfig(epochs=1, batch_size=4, unfreeze_last_n_text_layers=1)
    ckpt = tmp_path / "ckpt"
    kwargs = dict(checkpoint_dir=ckpt, log_path=tmp_path / "log.csv", features_dir=tmp_path / "f", verbose=False)
    first = train_path("B", pairs, cfg, encoder=make_tiny_encoder("clip"), **kwargs)
    meta = json.loads((ckpt / "meta.json").read_text())
    assert meta["complete"] is True and meta["train_seed"] == cfg.seed and "signature" in meta
    assert not (tmp_path / "ckpt.partial").exists() and "skipped" not in first

    # Same data and settings: reused; another seed: trained again.
    again = train_path("B", pairs, cfg, encoder=make_tiny_encoder("clip"), skip_if_trained=True, **kwargs)
    assert again["skipped"] and again["best_val_auc"] == first["best_val_auc"]
    other = train_path("B", pairs, TrainConfig(epochs=1, batch_size=4, unfreeze_last_n_text_layers=1, seed=7),
                       encoder=make_tiny_encoder("clip"), skip_if_trained=True, **kwargs)
    assert "skipped" not in other

    # A checkpoint whose training did not finish is never used as "trained".
    (ckpt / "meta.json").write_text(json.dumps({**meta, "complete": False}))
    assert PathModel.load("B", ckpt, encoder=make_tiny_encoder("clip")).mode == "zero-shot"
