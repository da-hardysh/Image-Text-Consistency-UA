"""Tests of the disagreement-based abstention rules, the extra features, the Path B backbone option
and the experiment helpers (synthetic scores and tiny models; no downloads)."""
from __future__ import annotations

import importlib.util
import json
import re

import joblib
import numpy as np
import pandas as pd
import pytest

from semconsist import config
from semconsist.config import VERDICTS
from semconsist.decision import (
    CANDIDATE_UNCERTAINTY,
    DecisionModel,
    fit_decision_model,
    parse_uncertainty,
    predicted_confidence,
    ranking_aurc,
    select_configuration,
    uncertainty_inputs,
)
from semconsist.evaluate import auroc, bootstrap_selective, conditional_auroc, evaluate_all
from semconsist.features import (
    clause_disagreement,
    clause_disagreement_column,
    clause_table,
    compute_extra,
    disagreement_features,
    extra_from_frame,
)
from tests.test_decision import synth_disagreement, synth_frame, synth_scores

CYRILLIC = re.compile(r"[а-щьюяєіїґ]", re.IGNORECASE)


def selective_accuracy(pred, y, answered):
    return float(np.mean(pred[answered] == y[answered]))


def mt_signal(y_wrong: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Translation confidence that is lower on the given (wrong) pairs."""
    return np.where(y_wrong, rng.normal(-1.2, 0.2, y_wrong.size), rng.normal(-0.3, 0.1, y_wrong.size))


# ---------------------------------------------------------------------------- specs and inputs
def test_parse_uncertainty():
    assert parse_uncertainty("confidence") == ("confidence", ())
    assert parse_uncertainty("veto") == ("veto", ("dis_prob",))
    assert parse_uncertainty("soft:dis_logit") == ("soft", ("margin", "dis_logit"))
    assert parse_uncertainty("learned:conf+mt") == ("learned", ("margin", "signed_margin", "mt_logprob"))
    assert parse_uncertainty("learned")[1] == parse_uncertainty("learned:conf+dis+mt")[1]
    for bad in ("soft", "soft:mt_logprob", "learned:dis", "learned:conf+xyz", "veto:dis_prob", "gray"):
        with pytest.raises(ValueError):
            parse_uncertainty(bad)
    for spec in CANDIDATE_UNCERTAINTY:
        parse_uncertainty(spec)


def test_disagreement_features_and_inputs():
    f = disagreement_features([0.9, 0.5], [0.1, 0.5])
    np.testing.assert_allclose(f["dis_prob"], [0.8, 0.0])
    np.testing.assert_allclose(f["dis_logit"], [2 * np.log(9), 0.0])
    np.testing.assert_allclose(f["dis_signed"], [2 * np.log(9), 0.0])
    x = uncertainty_inputs([0.9, 0.2], [0.6, 0.2], [0.8, 0.3], 0.5,
                           {"dis_clause_max": [np.nan, 0.7], "mt_logprob": [-0.2, np.nan]}, {"mt_logprob": -0.4})
    np.testing.assert_allclose(x["margin"], [0.8, 0.7])  # probability of the predicted class
    np.testing.assert_allclose(x["signed_margin"], [0.3, -0.2])
    legacy = uncertainty_inputs([0.9, 0.2], [0.6, 0.2], [0.8, 0.3], 0.5, {}, confidence="distance")
    np.testing.assert_allclose(legacy["margin"], [0.3, 0.2])  # decision files of format < 4
    np.testing.assert_allclose(predicted_confidence([0.3, 0.45, 0.9], 0.4), [0.7, 0.45, 0.9])
    np.testing.assert_allclose(x["dis_clause"], [0.3, 0.7])  # missing clause value -> |pA - pB|
    np.testing.assert_allclose(x["mt_logprob"], [-0.2, -0.4])  # missing MT confidence -> calibration median
    assert ranking_aurc(np.array([0.0, 1.0]), np.array([0, 1]), np.zeros(2)) == pytest.approx(0.25)


# ---------------------------------------------------------------------------- soft and learned rules
def test_soft_rule_uses_disagreement_only_when_it_helps():
    rng = np.random.default_rng(20)
    a, b, y = synth_scores(3000, rng)  # disagreement marks the hard pairs
    soft = DecisionModel(uncertainty="soft:dis_prob").fit(a, b, y).calibrate(a, b, y, target_coverage=0.8)
    assert soft.rule.lam > 0 and soft.required_extra() == []
    assert soft.policy_info["coverage"] >= 0.8 - 1e-9
    assert soft.policy_info["unsure_by_disagreement"] > 0
    assert not np.isfinite(soft.delta) and soft.tau_low <= soft.threshold <= soft.tau_high

    a, b, y = noisy_paths(3000, rng)  # both paths equally noisy, disagreement independent of the error
    easy = DecisionModel(uncertainty="soft:dis_prob").fit(a, b, y).calibrate(a, b, y)
    conf = DecisionModel(uncertainty="confidence").fit(a, b, y).calibrate(a, b, y)
    if easy.rule.lam == 0:
        # lambda = 0 is exactly the confidence baseline: the same ranking of pairs.
        u, uc = easy.uncertainty_score(a, b), conf.uncertainty_score(a, b)
        assert np.array_equal(np.argsort(u, kind="stable"),
                              np.argsort(-predicted_confidence(easy.predict_proba(a, b), easy.threshold), kind="stable"))
        assert uc.shape == u.shape


@pytest.mark.parametrize("spec", ["soft:dis_prob", "soft:dis_logit", "learned:conf+dis", "learned:conf+dis+mt"])
def test_rules_beat_confidence_when_disagreement_marks_errors(spec):
    rng = np.random.default_rng(21)
    a, b, y = synth_disagreement(4000, rng)
    at, bt, yt = synth_disagreement(4000, rng)
    model = DecisionModel(uncertainty=spec).fit(a, b, y).calibrate(a, b, y, target_coverage=0.8)
    base = DecisionModel(uncertainty="confidence").fit(a, b, y).calibrate(a, b, y, target_coverage=0.8)
    p = model.predict_proba(at, bt)
    errors = (p >= model.threshold) != (yt == 1)
    margin = predicted_confidence(p, model.threshold)
    assert ranking_aurc(model.uncertainty_score(at, bt), errors, margin) < \
        ranking_aurc(base.uncertainty_score(at, bt), errors, margin) - 0.02
    res = model.decide_batch(at, bt)
    answered = res["verdict"] != "unsure"
    # abstain <=> uncertainty > 1, for the vectorised result and the score function alike
    assert np.array_equal(~answered, res["uncertainty"] > 1)
    np.testing.assert_allclose(res["uncertainty"], model.uncertainty_score(at, bt))
    assert 0.7 < answered.mean() < 0.9


def noisy_paths(n: int, rng: np.random.Generator):
    """Two equally noisy paths (about a quarter of the fused answers are wrong); disagreement is uninformative."""
    y = rng.integers(0, 2, n)
    s = np.where(y == 1, 1.0, -1.0)
    sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    return sig(s + rng.normal(0, 1.5, n)), sig(s + rng.normal(0, 1.5, n)), y


def test_learned_rule_uses_translation_confidence():
    rng = np.random.default_rng(22)
    a, b, y = noisy_paths(4000, rng)
    probe = DecisionModel().fit(a, b, y)
    wrong = (probe.predict_proba(a, b) >= 0.5) != (y == 1)
    mt = mt_signal(wrong, rng)
    model = DecisionModel(uncertainty="learned:conf+mt").fit(a, b, y).calibrate(a, b, y, {"mt_logprob": mt})
    assert model.required_extra() == ["mt_logprob"]
    coef = model.rule.coefficients()
    assert coef["mt_logprob"] < 0  # a less confident translator -> more errors
    res = model.decide_batch(a, b, {"mt_logprob": mt})
    assert np.mean(res["reason"] == "translation") > 0.05
    single = model.decide(float(a[0]), float(b[0]), {"mt_logprob": -2.0})
    assert single["verdict"] == "unsure" and single["reason"] == "translation" and CYRILLIC.search(single["reason_uk"])
    assert "перекладач" in single["reason_uk"].lower()


def test_decide_interface_keys_and_missing_extra():
    rng = np.random.default_rng(23)
    a, b, y = synth_scores(2000, rng)
    clause = np.abs(a - b) + rng.random(a.size) * 0.1
    model = DecisionModel(uncertainty="learned:conf+dis+mt").fit(a, b, y).calibrate(
        a, b, y, {"dis_clause_max": clause, "mt_logprob": rng.normal(-0.4, 0.1, a.size)})
    assert model.required_extra() == ["dis_clause_max", "mt_logprob"]
    full = model.decide(0.9, 0.1, compute_extra(0.9, 0.1, [0.9, 0.8], [0.1, 0.7], [-0.3, -0.5]))
    assert set(full) == {"verdict", "verdict_uk", "p_final", "disagreement", "reason", "reason_uk", "uncertainty"}
    assert full["verdict"] in VERDICTS and CYRILLIC.search(full["reason_uk"])
    without = model.decide(0.9, 0.1)  # extras missing: neutral values, still a verdict
    assert without["verdict"] in VERDICTS and np.isfinite(without["uncertainty"])
    assert set(model.decide(0.9, 0.1, {"mt_logprob": None})) == set(full)
    # Veto / confidence rules need no extra features and accept (ignore) them.
    veto = DecisionModel().fit(a, b, y).choose_policy(a, b, y)
    assert veto.required_extra() == []
    assert veto.decide(0.9, 0.1, {"mt_logprob": -9})["verdict"] == veto.decide(0.9, 0.1)["verdict"]
    assert "uncertainty" in veto.decide(0.6, 0.55)
    for m in (model, veto, DecisionModel.default()):
        assert CYRILLIC.search(m.rule_description_uk())


def test_soft_and_learned_roundtrip(tmp_path):
    rng = np.random.default_rng(24)
    a, b, y = synth_scores(2000, rng)
    mt = rng.normal(-0.4, 0.1, a.size)
    for spec in ("soft:dis_logit", "learned:conf+dis+mt"):
        model = DecisionModel(uncertainty=spec, features="probs").fit(a, b, y).calibrate(a, b, y, {"mt_logprob": mt})
        loaded = DecisionModel.load(model.save(tmp_path / f"{spec.replace(':', '_')}.joblib"))
        assert loaded.uncertainty == spec and loaded.rule.cut == model.rule.cut
        assert loaded.required_extra() == model.required_extra()
        np.testing.assert_allclose(loaded.uncertainty_score(a, b, {"mt_logprob": mt}),
                                   model.uncertainty_score(a, b, {"mt_logprob": mt}))
        assert list(loaded.decide_batch(a, b)["verdict"]) == list(model.decide_batch(a, b)["verdict"])
        assert loaded.describe()["uncertainty"] == spec


def test_old_checkpoints_load_as_veto(tmp_path):
    rng = np.random.default_rng(25)
    a, b, y = synth_scores(1000, rng)
    model = DecisionModel().fit(a, b, y).choose_policy(a, b, y)
    state = joblib.load(model.save(tmp_path / "d.joblib"))
    for key in ("uncertainty", "rule", "selection_info"):
        state.pop(key)
    state["format"] = 2
    joblib.dump(state, tmp_path / "old.joblib")
    old = DecisionModel.load(tmp_path / "old.joblib")
    assert old.uncertainty == "veto" and old.required_extra() == []
    assert list(old.decide_batch(a, b)["verdict"]) == list(model.decide_batch(a, b)["verdict"])


# ---------------------------------------------------------------------------- selection on the decision split
def test_select_configuration_prefers_disagreement_only_when_informative():
    rng = np.random.default_rng(26)
    a, b, y = synth_scores(1500, rng)
    best, table = select_configuration({"x": (a, b, y, None)}, uncertainties=("confidence", "veto", "soft:dis_prob"),
                                       feature_sets=("probs",), n_repeats=1)
    assert len(table) == 3 and table["selected"].sum() == 1
    assert best["uncertainty"] != "confidence" and best["diff_vs_confidence"] < 0
    assert {"within_one_se", "diff_vs_lowest", "lowest_aurc"} <= set(table.columns)
    assert table.loc[table["uncertainty"] == "confidence", "diff_vs_confidence"].iloc[0] == 0

    # "allowed" restricts the choice but every row is still reported.
    best, table = select_configuration({"x": (a, b, y, None)}, uncertainties=("confidence", "soft:dis_prob"),
                                       feature_sets=("probs",), n_repeats=1,
                                       allowed=lambda bk, fs, spec: spec == "confidence")
    assert best["uncertainty"] == "confidence" and len(table) == 2


def test_select_configuration_compares_backbones_on_the_same_pairs():
    rng = np.random.default_rng(27)
    a, b, y = synth_scores(1200, rng)
    noisy_b = np.clip(b + rng.normal(0, 0.3, b.size), 0, 1)
    best, table = select_configuration({"good": (a, b, y, None), "noisy": (a, noisy_b, y, None)},
                                       uncertainties=("confidence", "soft:dis_prob"), feature_sets=("probs",),
                                       n_repeats=1)
    assert set(table["backbone"]) == {"good", "noisy"} and (table["n_pairs"] == 1200).all()
    with pytest.raises(ValueError):
        select_configuration({"x": (a, b, y, None), "z": (a, b, 1 - y, None)})


def test_fit_decision_model_auto_rule(tmp_path):
    rng = np.random.default_rng(28)
    df = pd.concat([synth_frame(1500, "decision", rng, n_traps=20), synth_frame(300, "test_multi30k", rng)],
                   ignore_index=True)
    df["mt_logprob"] = rng.normal(-0.4, 0.1, len(df))
    dm = fit_decision_model(df, save_path=tmp_path / "d.joblib", uncertainty="auto")
    assert dm.uncertainty in CANDIDATE_UNCERTAINTY and dm.features in ("full", "probs")
    assert dm.selection_info and sum(r["selected"] for r in dm.selection_info) == 1
    assert DecisionModel.load(tmp_path / "d.joblib").selection_info == dm.selection_info
    fixed = fit_decision_model(df, save_path=None, features="probs", uncertainty="soft:dis_logit")
    assert fixed.uncertainty == "soft:dis_logit" and fixed.policy_info["n"] == 1500


# ---------------------------------------------------------------------------- extra features
def test_compute_extra_and_clause_disagreement():
    assert clause_disagreement(0.8, 0.3) == pytest.approx(0.5)  # one clause: whole-text gap
    assert clause_disagreement(0.8, 0.3, [0.9], [0.2]) == pytest.approx(0.5)
    assert clause_disagreement(0.8, 0.3, [0.9, 0.4], [0.85, 0.95]) == pytest.approx(0.55)
    with pytest.raises(ValueError):
        clause_disagreement(0.5, 0.5, [0.1, 0.2], [0.3])
    extra = compute_extra(0.8, 0.3, mt_logprobs=[-0.2, np.nan, -0.7])
    assert extra == {"dis_clause_max": pytest.approx(0.5), "mt_logprob": pytest.approx(-0.7)}
    assert "mt_logprob" not in compute_extra(0.5, 0.5, mt_logprobs=[np.nan])
    assert compute_extra(0.5, 0.4, mt_logprobs=-0.3)["mt_logprob"] == pytest.approx(-0.3)


def test_clause_table_and_column():
    frame = pd.DataFrame({"text_uk": ["Собака біжить по траві, а кіт спить на дивані.", "Червоне яблуко на столі."],
                          "image_id": ["i1", "i2"], "image_path": ["p1", "p2"]})
    clauses = clause_table(frame)
    assert set(clauses["row"]) == {0} and len(clauses) == 2  # the one-clause text is left out
    assert (clauses["image_id"] == "i1").all()
    col = clause_disagreement_column(2, clauses, [0.9, 0.2], [0.8, 0.9], [0.6, 0.7], [0.5, 0.1])
    np.testing.assert_allclose(col, [0.7, 0.6])
    empty = clause_table(frame.iloc[[1]])
    np.testing.assert_allclose(clause_disagreement_column(1, empty, [], [], [0.7], [0.1]), [0.6])
    assert extra_from_frame(pd.DataFrame({"mt_logprob": [-0.1], "x": [1]})).keys() == {"mt_logprob"}


def test_translation_confidence_is_cached(tmp_path):
    from semconsist.translate import Translator

    class Fake(Translator):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.scored: list[str] = []

        def _generate(self, texts):
            return [f"EN:{t}" for t in texts]

        def _logprobs(self, sources, targets):
            self.scored.extend(sources)
            return [-0.1 * len(s) for s in sources]

    cache = tmp_path / "t.parquet"
    pd.DataFrame({"text_uk": ["пес"], "text_en": ["dog"]}).to_parquet(cache)  # legacy cache: no scores
    tr = Fake(cache_path=cache, device="cpu", half=True)
    en, lp = tr.translate_with_scores(["пес", "кіт", "пес", ""])
    assert en == ["dog", "EN:кіт", "dog", ""]
    np.testing.assert_allclose(lp[:3], [-0.3, -0.3, -0.3]) and np.isnan(lp[3])
    assert sorted(tr.scored) == ["кіт", "пес"]
    again = Fake(cache_path=cache, device="cpu", half=True)
    _, lp2 = again.translate_with_scores(["кіт", "пес"])
    assert again.scored == [] and np.allclose(lp2, [-0.3, -0.3])
    assert "mt_logprob" in pd.read_parquet(cache).columns


# ---------------------------------------------------------------------------- evaluation
def test_auroc_helpers():
    assert auroc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) == 1.0
    assert auroc([0.5, 0.5], [False, True]) == 0.5
    assert np.isnan(auroc([0.1, 0.2], [True, True]))
    rng = np.random.default_rng(29)
    margin = rng.random(4000)
    errors = rng.random(4000) < 0.5 - 0.4 * margin  # errors depend on the margin only
    assert auroc(-margin, errors) > 0.6
    # Within bins of equal confidence the confidence itself (almost) stops separating errors.
    assert conditional_auroc(-margin, errors, margin) < auroc(-margin, errors) - 0.05
    assert abs(conditional_auroc(rng.random(4000), errors, margin) - 0.5) < 0.05


def test_bootstrap_selective_signs():
    rng = np.random.default_rng(30)
    n = 600
    y = rng.integers(0, 2, n)
    forced = y.copy()
    forced[:90] = 1 - y[:90]
    good_u = rng.random(n)
    good_u[:90] += 1.0  # errors are the most uncertain
    outs = {"base": {"forced": forced, "uncertainty": rng.random(n), "margin": np.zeros(n)},
            "good": {"forced": forced, "uncertainty": good_u, "margin": np.zeros(n)}}
    t = bootstrap_selective(outs, y, [("base", "good")], n_boot=100).iloc[0]
    assert t["diff_aurc"] < 0 and t["diff_aurc_high"] < 0
    assert t["diff_selacc_80"] > 0 and t["diff_selacc_80_low"] > 0
    assert t["err_auroc"] > 0.95 and t["err_auroc_ref"] < 0.65
    assert t["selacc_90"] == pytest.approx(1 - 30 / 540)


def test_evaluate_all_reports_the_disagreement_question(tmp_path):
    rng = np.random.default_rng(31)
    df = pd.concat([synth_frame(1500, "decision", rng, n_traps=40), synth_frame(1200, "test_multi30k", rng, n_traps=40),
                    synth_frame(500, "test_xm3600", rng, n_traps=10)], ignore_index=True)
    df["mt_logprob"] = rng.normal(-0.4, 0.1, len(df))
    df["dis_clause_max"] = (df["pA"] - df["pB"]).abs()
    dm = fit_decision_model(df, save_path=None, features="probs", uncertainty="soft:dis_prob")
    res = evaluate_all(df, dm, results_dir=tmp_path, figures_dir=tmp_path / "fig", n_boot=40, path_b_backbone="siglip2")
    unc = pd.read_csv(tmp_path / "metrics_uncertainty.csv")
    assert {"full", "unc_veto", "unc_learned_conf_dis_mt"} <= set(unc["variant"])
    assert {("unc_learned_conf", "unc_learned_conf_dis")} <= set(zip(unc["reference"], unc["variant"]))
    full = unc[(unc["variant"] == "full") & (unc["split"] == "test_multi30k")].iloc[0]
    assert full["diff_aurc_high"] < 0  # disagreement is informative in the synthetic data
    for col in ("selacc_80", "selacc_90", "err_auroc", "diff_selacc_80_low", "err_auroc_ref_high"):
        assert np.isfinite(full[col])
    sig = pd.read_csv(tmp_path / "metrics_signals.csv").set_index(["split", "signal"])
    assert sig.loc[("test_multi30k", "dis_prob"), "cond_auroc"] > 0.55
    traps = res["traps"].set_index(["group", "split", "variant"])
    assert "unsure_by_translation" in traps.columns
    assert traps.loc[("translation_trap", "all_test", "unc_veto"), "share_unsure"] >= 0
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    for text in ("## Чи допомагає розбіжність шляхів", "### Перевірка на тестових вибірках", "SigLIP 2",
                 "### Які сигнали знаходять помилки", "Чистий внесок сигналу", "\\|pA − pB\\|"):
        assert text in summary, text
    # Rule variants are reported in their own section, not in the main table of the summary.
    main_table = summary[summary.index("## Основні результати"):summary.index("## Вибіркова точність")]
    assert "Відмова —" not in main_table
    assert (tmp_path / "fig" / "rule_delta_test_multi30k.png").exists()


# ---------------------------------------------------------------------------- Path B backbone
def test_backbone_config_helpers():
    assert config.path_model_id("A") == config.PATH_A_MODEL
    assert config.path_model_id("B", "siglip2") == config.PATH_A_MODEL
    assert config.path_model_id("B", "clip") == config.PATH_B_MODEL
    with pytest.raises(ValueError):
        config.path_model_id("B", "bert")
    assert config.feature_cache_key(config.PATH_A_MODEL, "B") == "A"  # SigLIP 2 features are shared
    assert config.feature_cache_key(config.PATH_B_MODEL, "A") == "B"
    assert config.backbone_of(config.PATH_A_MODEL) == "siglip2"


def test_path_b_can_use_siglip(tmp_path):
    from semconsist.config import TrainConfig
    from semconsist.scoring import PathModel
    from semconsist.train import backbone_checkpoint_dir, train_path
    from tests.test_models import COLORS, make_pairs, make_tiny_encoder

    from PIL import Image

    images = {}
    for n in range(10):
        name = list(COLORS)[n % 3]
        path = tmp_path / f"img{n:02d}_{name}.png"
        Image.new("RGB", (40, 30), COLORS[name]).save(path)
        images[path.stem] = path
    pairs = make_pairs(images)
    ckpt = backbone_checkpoint_dir(tmp_path / "ckpt", "siglip2")
    assert ckpt.name == "path_B_siglip2"
    cfg = TrainConfig(epochs=1, batch_size=4, unfreeze_last_n_text_layers=1)
    train_path("B", pairs, cfg, encoder=make_tiny_encoder("siglip"), checkpoint_dir=ckpt,
               log_path=tmp_path / "log.csv", features_dir=tmp_path / "features", verbose=False)
    meta = json.loads((ckpt / "meta.json").read_text())
    assert meta["backbone"] == "siglip2" and meta["text_col"] == "text_en"
    assert (tmp_path / "features" / "A.pt").exists() and not (tmp_path / "features" / "B.pt").exists()
    model = PathModel.load("B", ckpt, encoder=make_tiny_encoder("siglip", seed=3))
    assert model.mode == "trained" and model.backbone == "siglip2" and model.feature_key == "A"
    scores = model.score_pairs(pairs, features_dir=tmp_path / "features")
    assert np.all((scores >= 0) & (scores <= 1))


# ---------------------------------------------------------------------------- run_all helpers
@pytest.fixture(scope="module")
def run_all_module():
    spec = importlib.util.spec_from_file_location("run_all", config.ROOT / "scripts" / "run_all.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_all_backbone_helpers(run_all_module, tmp_path):
    ra = run_all_module
    assert ra.is_score_column("pB_siglip2") and ra.is_score_column("mt_logprob") and ra.is_score_column("pA_zs")
    assert not ra.is_score_column("pair_id") and not ra.is_score_column("pBx")
    part = pd.DataFrame({"pA": [0.1], "pB": [0.9], "pB_zs": [0.8], "pB_clip": [0.2], "pB_siglip2": [0.3],
                         "pB_zs_siglip2": [0.4], "dis_clause_max_siglip2": [0.5]})
    sig = ra.backbone_frame(part, "siglip2")
    assert (sig["pB"].iloc[0], sig["pB_zs"].iloc[0], sig["dis_clause_max"].iloc[0]) == (0.3, 0.4, 0.5)
    clip = ra.backbone_frame(part, "clip")
    assert clip["pB"].iloc[0] == 0.2 and "pB_zs" not in clip and "dis_clause_max" not in clip

    src, dst = tmp_path / "path_B_siglip2", tmp_path / "path_B"
    src.mkdir()
    (src / "meta.json").write_text("{}")
    dst.mkdir()
    (dst / "old.txt").write_text("x")
    ra.publish_checkpoint(src, dst)
    assert (dst / "meta.json").exists() and not (dst / "old.txt").exists() and src.exists()


def test_run_all_arguments(run_all_module):
    args = run_all_module.parse_args(["--compare", "--quick"])
    assert args.path_b_backbones == ["clip", "siglip2"] and args.uncertainty == "auto"
    args = run_all_module.parse_args(["--uncertainty", "soft:dis_logit", "--path-b-backbones", "siglip2"])
    assert args.uncertainty == "soft:dis_logit" and args.path_b_backbones == ["siglip2"]
    default = run_all_module.parse_args([])
    assert default.path_b_backbones == [config.PATH_B_BACKBONE] and default.uncertainty == config.DEFAULT_UNCERTAINTY
    with pytest.raises(SystemExit):
        run_all_module.parse_args(["--uncertainty", "soft:nothing"])


def test_calibrated_disagreement_removes_a_systematic_offset():
    from semconsist.decision import calibrated_disagreement, fit_path_calibration

    rng = np.random.default_rng(32)
    y = rng.integers(0, 2, 3000)
    la = np.where(y == 1, 1.5, -1.5) + rng.normal(0, 1.2, y.size)
    p_a, p_b = 1 / (1 + np.exp(-la)), 1 / (1 + np.exp(-(la - 1.0)))  # same information, path B shifted down
    calib = fit_path_calibration(p_a, p_b, y)
    raw, cal = np.abs(p_a - p_b), calibrated_disagreement(p_a, p_b, calib)
    assert raw.mean() > 0.1 and cal.mean() < 0.01
    np.testing.assert_allclose(calibrated_disagreement(p_a, p_b, None), raw)
    model = DecisionModel(uncertainty="soft:dis_cal").fit(p_a, p_b, y).calibrate(p_a, p_b, y)
    assert set(model.rule.calib) == {"a", "b"} and model.required_extra() == []


def test_one_se_rule_prefers_the_simpler_equivalent_rule():
    rng = np.random.default_rng(33)
    a, b, y = synth_scores(1500, rng)
    mt = rng.normal(-0.4, 0.1, a.size)  # pure noise: adds nothing to the learned predictor
    specs = ("learned:conf+dis", "learned:conf+dis+mt")
    best, table = select_configuration({"x": (a, b, y, {"mt_logprob": mt})}, uncertainties=specs,
                                       feature_sets=("probs",), n_repeats=1)
    assert best["uncertainty"] == "learned:conf+dis" and best["within_one_se"]
    low, _ = select_configuration({"x": (a, b, y, {"mt_logprob": mt})}, uncertainties=specs, feature_sets=("probs",),
                                  n_repeats=1, one_se=False)
    assert low["lowest_aurc"] and low["cv_aurc"] <= best["cv_aurc"]
