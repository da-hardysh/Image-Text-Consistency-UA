"""The web pipeline and the decision module: which model files are loaded together, which extra features
reach ``DecisionModel.decide`` and how the result page names Path B (fake models; no downloads)."""
from __future__ import annotations

import io
import json
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
from PIL import Image

from semconsist import config
from semconsist.decision import DecisionModel, fit_decision_model
from semconsist.pipeline import ConsistencyChecker, finished_checkpoint, path_b_files
from tests.test_decision import synth_frame
from tests.test_explain import FakeTranslator, fake_checker
from tests.test_webapp import FakeChecker, _png_bytes

SIGLIP, CLIP = config.PATH_B_BACKBONES["siglip2"], config.PATH_B_BACKBONES["clip"]
TWO_CLAUSES = "Чоловік у червоній сорочці стоїть на драбині, а жінка сидить на лаві."


class ScoringTranslator(FakeTranslator):
    """Fake translator that also reports a translation confidence (like Translator.translate_with_scores)."""

    def __init__(self):
        super().__init__()
        self.scored: list[list[str]] = []

    def translate_with_scores(self, texts):
        texts = list(texts)
        self.scored.append(texts)
        return self.translate(texts), np.array([-0.1 * (1 + len(t) % 7) for t in texts])


def decision_with_extras(path_b_backbone: str | None = None) -> DecisionModel:
    rng = np.random.default_rng(0)
    df = synth_frame(600, "decision", rng, zero_shot=False)
    df["dis_clause_max"] = np.abs(df["pA"] - df["pB"]) + rng.uniform(0, 0.1, len(df))
    df["mt_logprob"] = rng.normal(-0.5, 0.2, len(df))
    return fit_decision_model(df, save_path=None, features="probs", uncertainty="learned:conf+dis+mt",
                              path_b_backbone=path_b_backbone)


def spy_decide(model: DecisionModel) -> list:
    seen: list = []
    real = model.decide

    def decide(p_a, p_b, extra=None):
        seen.append(extra)
        return real(p_a, p_b, extra)

    model.decide = decide
    return seen


# ---------------------------------------------------------------------------- extra features

def test_pipeline_passes_every_required_extra_feature():
    ch = fake_checker({"синій": 0.6}, {"blue": 0.5})
    ch.translator = ScoringTranslator()
    ch.decision = decision_with_extras()
    seen = spy_decide(ch.decision)
    res = ch.check(Image.new("RGB", (32, 32)), TWO_CLAUSES)

    assert set(res["required_extra"]) == {"dis_clause_max", "mt_logprob"}
    extra = seen[0]
    assert set(extra) == {"dis_clause_max", "mt_logprob"}
    # The NLLB confidence of the translated sentence (the minimum over the units of the verdict text).
    units = ch.translator.scored[0]
    assert units == [TWO_CLAUSES]
    assert extra["mt_logprob"] == pytest.approx(-0.1 * (1 + len(TWO_CLAUSES) % 7))
    # The largest clause-level disagreement of the clauses shown on the page.
    assert len(res["clauses"]) >= 2
    gap = max(abs(c["p_a"] - c["p_b"]) for c in res["clauses"])
    assert extra["dis_clause_max"] == pytest.approx(gap, abs=1e-3)
    assert res["extra_features"] == {k: pytest.approx(v, abs=1e-4) for k, v in extra.items()}
    # uncertainty > 1 exactly for "unsure"; the rule is described in Ukrainian.
    assert (res["uncertainty"] > 1) == (res["verdict"] == "unsure")
    assert res["uncertainty_rule"] == "learned:conf+dis+mt"
    assert "Не впевнений" in res["rule_uk"] and "розбіжність шляхів" in res["rule_uk"]
    assert res["thresholds"]["threshold"] == pytest.approx(ch.decision.threshold)


def test_translation_confidence_only_when_the_rule_needs_it():
    ch = fake_checker({"синій": 0.6}, {"blue": 0.5})
    ch.translator = ScoringTranslator()
    ch.decision = DecisionModel(features="probs", uncertainty="learned:conf").fit(*synth_frame(
        400, "decision", np.random.default_rng(1), zero_shot=False)[["pA", "pB", "label"]].to_numpy().T)
    assert ch.required_extra() == []
    seen = spy_decide(ch.decision)
    res = ch.check(Image.new("RGB", (32, 32)), TWO_CLAUSES)
    assert ch.translator.scored == []  # no extra NLLB pass
    assert set(seen[0]) == {"dis_clause_max"} and set(res["extra_features"]) == {"dis_clause_max"}
    assert res["required_extra"] == []


def test_single_clause_disagreement_is_the_whole_description():
    ch = fake_checker({"синій": 0.6}, {"blue": 0.5})
    seen = spy_decide(ch.decision)
    res = ch.check(Image.new("RGB", (32, 32)), "Чоловік у червоній сорочці стоїть на драбині.")
    assert res["clauses"] == []
    assert seen[0]["dis_clause_max"] == pytest.approx(abs(res["p_a"] - res["p_b"]), abs=1e-3)


def test_multi_sentence_translation_confidence_is_the_weakest_sentence():
    ch = fake_checker({}, {})
    ch.translator = ScoringTranslator()
    ch.decision = decision_with_extras()
    seen = spy_decide(ch.decision)
    ch.check(Image.new("RGB", (32, 32)), "Кіт лежить на дивані. Поруч стоїть червоний стілець.")
    units = ch.translator.scored[0]
    assert units == ["Кіт лежить на дивані.", "Поруч стоїть червоний стілець."]
    assert seen[0]["mt_logprob"] == pytest.approx(min(-0.1 * (1 + len(u) % 7) for u in units))


# ---------------------------------------------------------------------------- one image encoding for SigLIP 2

@pytest.mark.parametrize("ids, encoded_b", [((SIGLIP, SIGLIP), 0), ((SIGLIP, CLIP), 1)])
def test_shared_image_tower_encodes_the_image_once(ids, encoded_b):
    ch = fake_checker({"синій": 0.6}, {"blue": 0.5})
    ch.path_a.encoder = SimpleNamespace(model_id=ids[0], device="cpu")
    ch.path_b.encoder = SimpleNamespace(model_id=ids[1], device="cpu")
    ch.check(Image.new("RGB", (32, 32)), "Чоловік у червоній сорочці стоїть на драбині.")
    assert ch.path_a.encoded == 1 and ch.path_b.encoded == encoded_b


# ---------------------------------------------------------------------------- model files

def make_ckpt(root, name, model_id, complete=True):
    d = root / name
    d.mkdir(parents=True)
    for f in ("head.pt", "text_layers.pt"):
        (d / f).write_bytes(b"")
    (d / "meta.json").write_text(json.dumps({"model_id": model_id, "complete": complete}))
    return d


def test_path_b_files_pairs_checkpoint_and_decision(tmp_path):
    make_ckpt(tmp_path, "path_B", SIGLIP)
    make_ckpt(tmp_path, "path_B_clip", CLIP)
    assert path_b_files("siglip2", tmp_path) == (tmp_path / "path_B", [tmp_path / "decision.joblib",
                                                                       tmp_path / "decision_siglip2.joblib"])
    assert path_b_files("clip", tmp_path) == (tmp_path / "path_B_clip", [tmp_path / "decision_clip.joblib"])
    (tmp_path / "path_B_clip" / "head.pt").unlink()
    assert path_b_files("clip", tmp_path) == (None, [])


def test_unfinished_published_checkpoint_falls_back_to_backbone_copy(tmp_path):
    make_ckpt(tmp_path, "path_B", SIGLIP, complete=False)
    make_ckpt(tmp_path, "path_B_siglip2", SIGLIP)
    assert finished_checkpoint(tmp_path / "path_B") is None
    assert path_b_files("siglip2", tmp_path)[0] == tmp_path / "path_B_siglip2"


class StubPath:
    def __init__(self, mode, backbone):
        self.mode, self.backbone, self.meta = mode, backbone, {}


@pytest.fixture()
def stub_models(monkeypatch):
    """PathModel.load / Translator replaced by stubs that read only meta.json (path A is always trained)."""
    from semconsist import scoring, translate

    def load(key, checkpoint_dir=None, device=None, *, zero_shot=False, encoder=None, backbone=None):
        if key == "A":
            return StubPath("trained", "siglip2")
        if zero_shot:
            return StubPath("zero-shot", backbone)
        meta = json.loads((checkpoint_dir / "meta.json").read_text())
        return StubPath("trained", config.backbone_of(meta["model_id"]))

    monkeypatch.setattr(scoring.PathModel, "load", staticmethod(load))
    monkeypatch.setattr(translate, "Translator", lambda **kwargs: SimpleNamespace())


def save_decision(path, backbone):
    model = DecisionModel.default()
    model.path_b_backbone = backbone
    model.save(path)


def test_load_skips_a_decision_module_fitted_on_another_path_b(tmp_path, stub_models):
    make_ckpt(tmp_path, "path_B", SIGLIP)
    save_decision(tmp_path / "decision.joblib", "clip")         # stale: fitted on CLIP scores
    save_decision(tmp_path / "decision_siglip2.joblib", "siglip2")
    ch = ConsistencyChecker(device="cpu", use_yolo=False, path_b_backbone="siglip2", checkpoints=tmp_path)
    ch.load()
    assert ch.path_b.backbone == "siglip2" and ch.mode == "trained"
    assert ch.decision_path == tmp_path / "decision_siglip2.joblib"


def test_load_uses_configured_backbone(tmp_path, stub_models):
    make_ckpt(tmp_path, "path_B", SIGLIP)
    make_ckpt(tmp_path, "path_B_clip", CLIP)
    save_decision(tmp_path / "decision.joblib", "siglip2")
    save_decision(tmp_path / "decision_clip.joblib", "clip")
    ch = ConsistencyChecker(device="cpu", use_yolo=False, path_b_backbone="clip", checkpoints=tmp_path)
    ch.load()
    assert ch.path_b.backbone == "clip" and ch.decision_path == tmp_path / "decision_clip.joblib"


def test_load_without_checkpoint_of_the_backbone_is_mixed(tmp_path, stub_models):
    make_ckpt(tmp_path, "path_B", SIGLIP)
    save_decision(tmp_path / "decision.joblib", "siglip2")
    ch = ConsistencyChecker(device="cpu", use_yolo=False, path_b_backbone="clip", checkpoints=tmp_path)
    ch.load()
    assert ch.path_b.mode == "zero-shot" and ch.path_b.backbone == "clip"
    assert ch.mode == "mixed" and ch.decision_path is None and ch.decision.mode == "default"


def test_unknown_backbone_rejected():
    with pytest.raises(ValueError):
        ConsistencyChecker(device="cpu", path_b_backbone="resnet")


# ---------------------------------------------------------------------------- decision files

def test_decision_records_its_path_b_backbone(tmp_path):
    model = decision_with_extras(path_b_backbone="clip")
    model.save(tmp_path / "d.joblib")
    assert DecisionModel.load(tmp_path / "d.joblib").path_b_backbone == "clip"
    state = joblib.load(tmp_path / "d.joblib")
    del state["path_b_backbone"]  # a file saved before the field existed
    joblib.dump(state, tmp_path / "old.joblib")
    assert DecisionModel.load(tmp_path / "old.joblib").path_b_backbone is None


# ---------------------------------------------------------------------------- result page

class RuleChecker(FakeChecker):
    def __init__(self, backbone_uk=None, rule=None, delta=None):
        super().__init__("unsure")
        self.backbone_uk, self.rule, self.delta = backbone_uk, rule, delta

    def check(self, image, text_uk):
        out = {**super().check(image, text_uk), "thresholds": {"threshold": 0.42, "delta": self.delta,
                                                               "tau_low": 0.3, "tau_high": 0.68},
               "rule_uk": "«Не впевнений», якщо ризик помилки високий.",
               "findings": [{"kind": "color", "word_uk": "собаки", "status": "mismatch", "evidence": "B",
                             "message_uk": "Колір інший.", "char_start": 0, "char_end": 4, "confidence": 0.8}],
               "confirmed": []}
        if self.backbone_uk:
            out["path_b_backbone_uk"] = self.backbone_uk
        if self.rule:
            out["uncertainty_rule"] = self.rule
        return out


def render(tmp_path, checker) -> str:
    from webapp.app import create_app

    app = create_app(checker=checker, results_dir=tmp_path)
    app.extensions["model_service"].get(timeout=10)
    resp = app.test_client().post("/check", data={"text": "Кіт", "image": (io.BytesIO(_png_bytes()), "a.png")},
                                  content_type="multipart/form-data")
    assert resp.status_code == 200
    return resp.get_data(as_text=True)


def test_result_page_names_path_b(tmp_path):
    html = render(tmp_path, RuleChecker(backbone_uk="CLIP", rule="learned:conf"))
    assert "через переклад · CLIP" in html and "{b}" not in html
    # The decision module's abstention rule ("«Не впевнений», якщо ...") is not shown: the page is binary.
    assert "ризик помилки високий" not in html and "Не впевнений" not in html
    assert "Поріг рішення" in html and "42" in html  # the decision threshold in the method table
    # p_final 0.5 >= threshold 0.42, inside the gray zone: "відповідає" with reduced reliability.
    assert "findings-consistent" in html and "Що варто перевірити" in html and "finding-list" in html
    assert "помітив лише шлях B" in html


def test_result_page_default_path_b(tmp_path):
    html = render(tmp_path, RuleChecker(rule="learned:conf+dis"))
    net = config.PATH_B_BACKBONE_UK[config.PATH_B_BACKBONE]
    assert f"через переклад · {net}" in html
    assert "Розбіжність шляхів" in html and "шляхи дійшли" in html
