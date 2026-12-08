"""The binary conclusion and its reliability (semconsist.reliability), the presentation fields of the pipeline and the
offline evaluation script (scripts/eval_reliability.py) - no models needed."""
from __future__ import annotations

import importlib.util
import math

import numpy as np
import pandas as pd
import pytest

from semconsist import config, reliability
from semconsist.reliability import assess

TH = dict(threshold=0.42, tau_low=0.31, tau_high=0.69)
BOTH = {"kind": "object", "status": "mismatch", "evidence": "both", "word_uk": "кішки", "suggestion_uk": "собака"}
ONLY_A = {**BOTH, "evidence": "A"}


def rel(p_a, p_b, p_final, **kw):
    return assess(p_a, p_b, p_final, TH["threshold"], TH["tau_low"], TH["tau_high"], **kw)


# ---------------------------------------------------------------------------- the rule

def test_consistent_with_agreeing_paths_far_from_the_threshold_is_high():
    r = rel(0.9, 0.85, 0.93)
    assert (r.verdict, r.level, r.reason) == ("consistent", "high", "agree")
    assert r.paths_agree and not r.in_gray_zone
    assert all(ok for _, ok in r.checks) and len(r.checks) == 2


def test_verdict_is_the_side_of_the_threshold():
    assert rel(0.5, 0.5, 0.42).verdict == "consistent"   # p_final == threshold -> consistent
    assert rel(0.5, 0.5, 0.4199).verdict == "inconsistent"


def test_inconsistent_needs_a_finding_confirmed_by_both_paths():
    assert rel(0.2, 0.25, 0.2, findings=[BOTH]).level == "high"
    assert rel(0.2, 0.25, 0.2, findings=[BOTH]).reason == "agree_confirmed"
    only_a = rel(0.2, 0.25, 0.2, findings=[ONLY_A])
    assert (only_a.level, only_a.reason) == ("reduced", "one_path_only")
    assert only_a.reason_uk == "невідповідність помітив лише один шлях"
    assert rel(0.2, 0.25, 0.2, findings=[]).reason == "no_concrete_finding"
    assert rel(0.2, 0.25, 0.2, findings=[{**BOTH, "evidence": "yolo"}]).reason == "detector_only"
    # A part of the description both paths reject counts as a confirmed mismatch, too.
    clause = {"kind": "clause", "status": "mismatch", "evidence": "both", "word_uk": "навколо сніг"}
    assert rel(0.2, 0.25, 0.2, findings=[clause]).level == "high"


def test_inconsistent_with_very_low_scores_of_both_paths_is_high():
    r = rel(0.05, reliability.VERY_LOW, 0.03)
    assert (r.level, r.reason, r.very_low) == ("high", "agree_very_low", True)
    assert rel(0.05, reliability.VERY_LOW + 0.01, 0.03).level == "reduced"


def test_paths_on_different_sides_reduce_reliability():
    r = rel(0.8, 0.3, 0.72)
    assert (r.verdict, r.level, r.reason, r.paths_agree) == ("consistent", "reduced", "paths_differ", False)
    assert r.reason_uk == "шляхи перевірки оцінили опис по-різному"
    assert not r.checks[0][1]


def test_gray_zone_reduces_reliability_even_when_paths_agree():
    r = rel(0.5, 0.6, 0.55)
    assert (r.verdict, r.level, r.reason, r.in_gray_zone) == ("consistent", "reduced", "near_threshold", True)
    assert r.reason_uk == "оцінка близька до межі рішення"


def test_decision_verdict_unsure_maps_to_the_binary_side_with_reduced_reliability():
    r = rel(0.75, 0.8, 0.75, decision_verdict="unsure", decision_reason="gray_zone")
    assert (r.verdict, r.level, r.reason) == ("consistent", "reduced", "near_threshold")
    veto = rel(0.75, 0.8, 0.75, decision_verdict="unsure", decision_reason="disagreement")
    assert veto.reason == "paths_differ"
    mt = rel(0.75, 0.8, 0.75, decision_verdict="unsure", decision_reason="translation")
    assert mt.reason == "translation_doubt"
    # The score is outside the gray zone, so the listed conditions name the module's own doubt instead.
    assert veto.checks[1] == (reliability.CHECK_ZONE_UK, True)
    assert veto.checks[2] == ("Модуль рішень не вагався через розбіжність шляхів", False)
    assert mt.checks[2] == ("Модуль рішень не сумнівався в перекладі", False)
    assert rel(0.75, 0.8, 0.75, decision_verdict="consistent").level == "high"


def test_listed_conditions_match_the_score_track():
    # A soft / learned rule abstaining for the paths' disagreement far from the threshold (review finding).
    r = assess(0.95, 0.62, 0.85, 0.5, 0.4, 0.6, decision_verdict="unsure", decision_reason="disagreement")
    assert (r.level, r.reason, r.outside_zone) == ("reduced", "paths_differ", True)
    assert [ok for _, ok in r.checks] == [True, True, False]
    # An answer inside the gray zone is not highly reliable either: condition 2 is about where p_final lies.
    inside = rel(0.75, 0.8, 0.6, decision_verdict="consistent")
    assert (inside.level, inside.reason, inside.outside_zone) == ("reduced", "near_threshold", False)
    assert inside.checks[1] == (reliability.CHECK_ZONE_UK, False)
    # Every reduced conclusion lists at least one unmet condition; every high one lists none.
    for args, kw in [((0.9, 0.85, 0.93), {}), ((0.2, 0.25, 0.2), {"findings": [BOTH]}), ((0.8, 0.3, 0.72), {}),
                     ((0.5, 0.6, 0.55), {}), ((0.2, 0.25, 0.2), {"findings": []}),
                     ((0.75, 0.8, 0.75), {"decision_verdict": "unsure", "decision_reason": "gray_zone"})]:
        r = rel(*args, **kw)
        assert all(ok for _, ok in r.checks) == r.high, (args, kw, r.checks)


def test_missing_path_score_is_unavailable_not_zero():
    r = assess(0.9, None, 0.9, 0.5, 0.4, 0.6, decision_verdict="consistent")
    assert (r.level, r.reason, r.paths_available, r.side_b) == ("reduced", "one_path_missing", False, None)
    assert r.reason_uk == "один зі шляхів перевірки недоступний"
    assert r.checks[0] == ("Доступні обидва шляхи перевірки", False)
    assert assess(float("nan"), 0.9, 0.9, 0.5).reason == "one_path_missing"
    # Without p_final the known score stands in for it.
    assert assess(None, 0.2, None, 0.5).verdict == "inconsistent"


def test_both_paths_against_the_fused_side_is_near_the_threshold():
    r = rel(0.40, 0.41, 0.45, decision_verdict="consistent")
    assert r.paths_agree and r.verdict == "consistent" and r.reason == "near_threshold"


def test_translation_trap_explains_path_a_rejecting_what_path_b_accepts():
    trap = {"word_uk": "Блакитний", "word_en": "blue", "partner_uk": "синій"}
    r = rel(0.3, 0.8, 0.52, trap=trap)
    assert (r.level, r.reason) == ("reduced", "translation_trap")
    assert r.reason_uk == ("слово «блакитний» в перекладі стає «blue», як і «синій», тож англійський шлях не бачить "
                           "різниці")
    assert reliability.trap_reason_uk({"word_uk": "блакитний", "word_en": "blue"}) == (
        "слово «блакитний» в перекладі стає «blue», тож англійський шлях не бачить різниці")
    # Path B rejecting what path A accepts is not explained by the trap.
    assert rel(0.8, 0.3, 0.6, trap=trap).reason == "paths_differ"
    # Without the English word the partner is named.
    assert "«синій»" in reliability.trap_reason_uk({"word_uk": "блакитний", "partner_uk": "синій"})


def test_same_translation_finding_is_a_translation_trap():
    finding = {**ONLY_A, "b_note": "same_translation", "word_uk": "блакитному", "suggestion_uk": "синьому"}
    r = rel(0.2, 0.25, 0.2, findings=[finding])
    assert (r.level, r.reason) == ("reduced", "translation_trap")
    assert "«блакитному» і «синьому»" in r.reason_uk


def test_missing_gray_zone_uses_a_margin_around_the_threshold():
    r = assess(0.55, 0.56, 0.55, 0.5)
    assert r.in_gray_zone and r.level == "reduced"
    assert reliability.gray_zone(0.5) == pytest.approx((0.4, 0.6))
    assert assess(0.9, 0.9, 0.9, None).level == "high"   # no threshold at all: 0.5


def test_conclusion_wording():
    assert reliability.conclusion_uk("consistent", "high") == "Висновок: опис відповідає зображенню."
    assert reliability.conclusion_uk("inconsistent", "high") == "Висновок: опис не відповідає зображенню."
    assert reliability.conclusion_uk("consistent", "reduced") == "Висновок: опис, найімовірніше, відповідає зображенню."
    assert reliability.conclusion_uk("inconsistent", "reduced") == (
        "Висновок: опис, найімовірніше, не відповідає зображенню.")
    line = reliability.reliability_line_uk(rel(0.9, 0.85, 0.93))
    assert line.startswith("Надійність висновку: висока — ") and line.endswith(".")


def test_word_kinds_match_the_explanation_module():
    from semconsist.explain import WORD_KINDS

    assert set(reliability.WORD_KINDS) == set(WORD_KINDS)


def test_no_unsure_wording_anywhere_in_the_rule():
    texts = [*reliability.REASONS_UK.values(), *reliability.CONCLUSION_UK.values()]
    assert not any("впевнений" in t.lower() for t in texts)


# ---------------------------------------------------------------------------- pipeline presentation fields

def _result(**kw):
    base = {"verdict": "inconsistent", "reason": "confident", "p_a": 0.04, "p_b": 0.07, "p_final": 0.03,
            "thresholds": TH, "text_uk": "Дві кішки граються на зеленій траві.",
            "text_en": "Two cats are playing on the green grass.", "findings": []}
    return {**base, **kw}


def test_presentation_fields_for_a_confirmed_mismatch():
    from semconsist.pipeline import presentation_fields

    finding = {**BOTH, "lemma": "кішка", "suggestion_lemma": "собака", "char_start": 4, "char_end": 9,
               "message_uk": "Тварина: в описі «кішки», а на фото, схоже, собака."}
    out = presentation_fields(_result(findings=[finding]))
    assert out["verdict_binary"] == "inconsistent" and out["reliability"] == "high"
    assert out["conclusion_uk"] == "Висновок: опис не відповідає зображенню."
    assert out["conclusion_detail_uk"] == "На фото собаки, а не кішки."
    assert out["paths_agree"] is True and out["reliability_reason_uk"]
    assert {"verdict_binary", "conclusion_uk", "conclusion_detail_uk", "reliability", "reliability_reason_uk",
            "paths_agree"} <= set(out)


def test_presentation_fields_hedge_and_fallbacks():
    from semconsist.pipeline import presentation_fields

    color = {"kind": "color", "status": "mismatch", "evidence": "A", "word_uk": "зеленій", "lemma": "зелений",
             "suggestion_uk": "біла трава", "char_start": 22, "char_end": 29, "message_uk": "Колір: …"}
    out = presentation_fields(_result(p_a=0.25, p_b=0.3, p_final=0.25, findings=[color]))
    assert out["reliability"] == "reduced"
    assert out["conclusion_detail_uk"] == "На фото, схоже, біла трава, а не зелена."
    unrelated = presentation_fields(_result(p_a=0.02, p_b=0.05, p_final=0.01))
    assert unrelated["reliability"] == "high" and "не стосується" in unrelated["conclusion_detail_uk"]
    fine = presentation_fields(_result(verdict="consistent", p_a=0.9, p_b=0.88, p_final=0.92))
    assert fine["conclusion_detail_uk"] is None and fine["reliability"] == "high"


BIKE_TEXT = "Блакитний велосипед стоїть у приміщенні біля вікна."
BIKE_EN = "A blue bicycle stands indoors by the window."


def test_presentation_fields_unsure_bike():
    from semconsist.pipeline import presentation_fields

    proven = {"kind": "translation", "word_uk": "Блакитний", "suggestion_uk": "синій", "status": "unsure",
              "evidence": "B", "char_start": 0, "char_end": 9, "text_en": BIKE_EN, "confidence": 1.0}
    out = presentation_fields(_result(verdict="unsure", reason="gray_zone", p_a=0.29, p_b=0.78, p_final=0.52,
                                      text_uk=BIKE_TEXT, text_en=BIKE_EN, findings=[proven]))
    assert out["verdict_binary"] == "consistent" and out["reliability"] == "reduced"
    assert out["conclusion_uk"] == "Висновок: опис, найімовірніше, відповідає зображенню."
    assert out["translation_trap"] == {"word_uk": "Блакитний", "word_en": "blue", "partner_uk": "синій"}
    assert out["reliability_reason_uk"] == ("слово «блакитний» в перекладі стає «blue», як і «синій», тож англійський "
                                            "шлях не бачить різниці")
    # The detail sentence names the same word and its partner, so the reason does not argue with the conclusion.
    assert out["conclusion_detail_uk"] == ("Напряму українською опис оцінено нижче порогу: можливо, на фото не "
                                           "«блакитний», а «синій» — англійською обидва перекладаються як «blue».")
    # The proof made by the check itself (trap_proof) counts the same way.
    by_check = presentation_fields(_result(verdict="unsure", p_a=0.29, p_b=0.78, p_final=0.52, text_uk=BIKE_TEXT,
                                           text_en=BIKE_EN, trap_proof=[{"word_uk": "Блакитний", "partner_uk": "синій",
                                                                          "word_en": "blue"}]))
    assert by_check["reliability_reason"] == "translation_trap" and "«синій»" in by_check["conclusion_detail_uk"]


def test_translation_trap_needs_a_proof():
    from semconsist.pipeline import presentation_fields, translation_trap

    # The word alone is no proof: the translator may keep the distinction, or the paths may disagree elsewhere.
    plain = presentation_fields(_result(verdict="unsure", p_a=0.29, p_b=0.78, p_final=0.52, text_uk=BIKE_TEXT,
                                        text_en=BIKE_EN))
    assert plain["translation_trap"] is None and plain["reliability_reason"] == "paths_differ"
    assert plain["conclusion_detail_uk"] is None
    checked = presentation_fields(_result(verdict="unsure", p_a=0.29, p_b=0.78, p_final=0.52, text_uk=BIKE_TEXT,
                                          text_en=BIKE_EN, trap_proof=[]))
    assert checked["reliability_reason"] == "paths_differ"
    # «Дівчина грає з собакою.»: path A sees a cat instead of the dog; "дівчина" -> "girl" is not the reason.
    dog = {"kind": "object", "word_uk": "собакою", "lemma": "собака", "suggestion_uk": "кішка",
           "suggestion_lemma": "кішка", "status": "mismatch", "evidence": "A", "char_start": 15, "char_end": 22,
           "message_uk": "Тварина: …"}
    girl = _result(verdict="unsure", p_a=0.20, p_b=0.60, p_final=0.40, text_uk="Дівчина грає з собакою.",
                   text_en="A girl is playing with a dog.", findings=[dog], findings_source="default")
    assert translation_trap(girl) is None
    out = presentation_fields(girl)
    assert out["reliability_reason"] == "paths_differ"
    assert out["conclusion_detail_uk"] == "На фото, схоже, кішка, а не собака."


def test_prove_translation_traps_compares_both_translations():
    from semconsist.explain import sentence_spans
    from semconsist.pipeline import prove_translation_traps

    def translator(mapping):
        def translate(texts):
            out = []
            for t in texts:
                for uk, en in mapping.items():
                    t = t.replace(uk, en)
                out.append(t)
            return out
        return translate

    spans = sentence_spans("Блакитний велосипед стоїть біля вікна.")
    alike = prove_translation_traps(spans, translator({"Блакитний": "Blue", "Синій": "Blue"}))
    assert alike == [{"word_uk": "Блакитний", "partner_uk": "синій", "word_en": "blue", "char_start": 0, "char_end": 9}]
    kept = prove_translation_traps(spans, translator({"Блакитний": "Light blue", "Синій": "Blue"}))
    assert kept == []


def test_detail_prefers_what_made_reliability_high():
    from semconsist.pipeline import presentation_fields

    color = {"kind": "color", "status": "mismatch", "evidence": "A", "word_uk": "червоній", "lemma": "червоний",
             "suggestion_uk": "синя сорочка", "char_start": 10, "char_end": 18, "message_uk": "Колір: …"}
    clause = {"kind": "clause", "status": "mismatch", "evidence": "both", "word_uk": "а навколо лежить сніг"}
    out = presentation_fields(_result(p_a=0.2, p_b=0.25, p_final=0.2, findings=[color, clause],
                                      text_uk="Чоловік у червоній сорочці, а навколо лежить сніг."))
    assert out["reliability"] == "high" and out["reliability_reason"] == "agree_confirmed"
    assert out["conclusion_detail_uk"] == "Фото не підтверджує частину опису: «а навколо лежить сніг»."
    reduced = presentation_fields(_result(verdict="unsure", p_a=0.35, p_b=0.38, p_final=0.36, findings=[clause],
                                          text_uk="Чоловік у червоній сорочці, а навколо лежить сніг."))
    assert reduced["conclusion_detail_uk"] == "Фото, схоже, не підтверджує частину опису: «а навколо лежить сніг»."
    generic = presentation_fields(_result(p_a=0.3, p_b=0.32, p_final=0.3))
    assert generic["conclusion_detail_uk"] == (
        "Окремого невідповідного слова не знайдено — схоже, опис не підходить до фото загалом.")


def test_pipeline_check_adds_presentation_fields():
    from PIL import Image

    from tests.test_explain import fake_checker

    ch = fake_checker({"синій": 0.6}, {"blue": 0.5})
    res = ch.check(Image.new("RGB", (32, 32)), "Чоловік у червоній сорочці стоїть на драбині.")
    assert res["verdict"] in config.VERDICTS  # the decision module's own verdict is kept
    assert res["verdict_binary"] in ("consistent", "inconsistent")
    assert res["reliability"] in ("high", "reduced") and res["conclusion_uk"].startswith("Висновок: ")
    assert isinstance(res["paths_agree"], bool)
    if res["verdict"] == "unsure":
        assert res["reliability"] == "reduced"


class _MapTranslator:
    """NLLB stand-in: word-for-word replacements, every call recorded."""

    def __init__(self, mapping):
        self.mapping, self.calls, self.cache = mapping, [], {}

    def translate(self, texts):
        texts = list(texts)
        self.calls.append(texts)
        out = []
        for t in texts:
            for uk, en in self.mapping.items():
                t = t.replace(uk, en)
            out.append(t)
        return out


def test_pipeline_check_proves_the_trap_it_names():
    from PIL import Image

    from tests.test_explain import fake_checker

    text = "Блакитний велосипед стоїть біля вікна."
    ch = fake_checker({}, {"bicycle": 0.45})  # path A 0.30 (below the threshold), path B 0.75
    ch.translator = _MapTranslator({"Блакитний": "Blue", "Синій": "Blue", "велосипед": "bicycle"})
    res = ch.check(Image.new("RGB", (32, 32)), text)
    assert res["p_a"] < res["thresholds"]["threshold"] <= res["p_b"]
    assert res["trap_proof"] == [{"word_uk": "Блакитний", "partner_uk": "синій", "word_en": "blue",
                                  "char_start": 0, "char_end": 9}]
    assert res["reliability_reason"] == "translation_trap" and "як і «синій»" in res["reliability_reason_uk"]
    assert any("Синій велосипед" in t for call in ch.translator.calls for t in call)  # the partner was translated

    kept = fake_checker({}, {"bicycle": 0.45})
    kept.translator = _MapTranslator({"Блакитний": "Light blue", "Синій": "Blue", "велосипед": "bicycle"})
    res = kept.check(Image.new("RGB", (32, 32)), text)
    assert res["trap_proof"] == [] and res["reliability_reason"] == "paths_differ"

    agree = fake_checker({"велосипед": 0.5}, {"bicycle": 0.45})  # both paths accept: nothing to prove
    agree.translator = _MapTranslator({"Блакитний": "Blue", "Синій": "Blue", "велосипед": "bicycle"})
    res = agree.check(Image.new("RGB", (32, 32)), text)
    assert res["trap_proof"] is None and res["translation_trap"] is None
    assert not any("Синій велосипед" in t for call in agree.translator.calls for t in call)


# ---------------------------------------------------------------------------- scripts/eval_reliability.py

def _load_script():
    spec = importlib.util.spec_from_file_location("eval_reliability", config.ROOT / "scripts" / "eval_reliability.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_scores(n=400, seed=0):
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, n)
    p_a = np.clip(np.where(label == 1, rng.beta(5, 2, n), rng.beta(2, 5, n)), 0.001, 0.999)
    p_b = np.clip(p_a + rng.normal(0, 0.15, n), 0.001, 0.999)
    df = pd.DataFrame({"pair_id": np.arange(n), "split": "test_multi30k", "label": label, "pA": p_a, "pB": p_b,
                       "neg_type": np.where(label == 1, "none", "color"), "text_uk": "Кіт лежить.",
                       "text_en": "A cat lies."})
    traps = df.head(20).assign(pair_id=np.arange(n, n + 20), label=-1, neg_type="translation_trap")
    return pd.concat([df, traps], ignore_index=True)


def test_eval_reliability_on_synthetic_scores(tmp_path):
    from semconsist.decision import DecisionModel

    script = _load_script()
    scored = _synthetic_scores()
    scored.to_parquet(tmp_path / "scored_pairs.parquet")
    decision = DecisionModel.default()
    decision.save(tmp_path / "decision.joblib")
    explain = pd.DataFrame({"pair_id": scored["pair_id"].head(100), "split": "test_multi30k",
                            "top_kind": ["color"] * 50 + [None] * 50, "top_evidence": ["both"] * 25 + ["A"] * 25 + [None] * 50})
    explain.to_csv(tmp_path / "explain_test_rows.csv", index=False)
    script.main(["--scored", str(tmp_path / "scored_pairs.parquet"), "--decision", str(tmp_path / "decision.joblib"),
                 "--explain-rows", str(tmp_path / "explain_test_rows.csv"), "--out-dir", str(tmp_path / "out"),
                 "--n-boot", "50", "--no-traps"])
    metrics = pd.read_csv(tmp_path / "out" / "metrics_reliability.csv")
    assert {"split", "mode", "group", "metric", "value", "ci_low", "ci_high", "n"} <= set(metrics.columns)
    assert set(metrics["mode"]) == {"all", "explained"}
    main = metrics[(metrics["mode"] == "all") & (metrics["group"] == "all")].set_index("metric")
    assert main.loc["share_high", "n"] == 400  # traps carry no label: not in the accuracy groups
    assert 0 <= main.loc["share_high", "value"] <= 1
    assert main.loc["accuracy_high", "ci_low"] <= main.loc["accuracy_high", "value"] <= main.loc["accuracy_high", "ci_high"]
    assert math.isclose(main.loc["accuracy_gap", "value"],
                        main.loc["accuracy_high", "value"] - main.loc["accuracy_reduced", "value"], abs_tol=1e-9)
    traps = metrics[metrics["group"] == "translation_trap"]
    assert set(traps["metric"]) == {"share_high", "share_trap_reason"} and (traps["n"] == 20).all()
    summary = (tmp_path / "out" / "summary_reliability.md").read_text(encoding="utf-8")
    assert "Надійність висновку" in summary and "впевнений»" not in summary
    assert "," in summary.split("| Multi30K")[1].split("|")[2]  # Ukrainian decimal comma


def test_eval_reliability_matches_the_rule_row_by_row():
    from semconsist.decision import DecisionModel

    script = _load_script()
    scored = _synthetic_scores(120, seed=3)
    scored = scored[scored["label"] >= 0].reset_index(drop=True)
    decision = DecisionModel.default()
    rows = script.apply_rule(scored, decision, traps=False)
    res = decision.decide_batch(scored["pA"], scored["pB"])
    for i in range(len(scored)):
        r = assess(scored["pA"][i], scored["pB"][i], res["p_final"][i], decision.threshold, decision.tau_low,
                   decision.tau_high, findings=None, decision_verdict=str(res["verdict"][i]),
                   decision_reason=str(res["reason"][i]))
        assert (rows["verdict"][i], rows["level"][i]) == (r.verdict, r.level)
    # Pairs the decision module answered "unsure" never get high reliability.
    assert not (rows["decision_verdict"].eq("unsure") & rows["high"]).any()


def test_bootstrap_intervals_cover_the_point_estimate():
    script = _load_script()
    rng = np.random.default_rng(1)
    correct = rng.random(300) < 0.8
    high = rng.random(300) < 0.6
    conf = rng.random(300)
    point = script.point_metrics(correct, high, conf)
    ci = script.bootstrap(correct, high, conf, n_boot=200, seed=0)
    for key in ("share_high", "accuracy", "accuracy_high", "accuracy_reduced"):
        assert ci[key][0] <= point[key] <= ci[key][1]


def test_eval_reliability_proves_traps_from_existing_translations():
    from semconsist.decision import DecisionModel

    script = _load_script()
    blue, navy = "Блакитний велосипед стоїть біля вікна.", "Синій велосипед стоїть біля вікна."
    same = {blue: "A blue bicycle stands by the window.", navy: "A blue bicycle stands by the window."}
    assert [(p["word_uk"], p["partner_uk"]) for p in script.trap_proof(blue, same)] == [("Блакитний", "синій")]
    assert script.trap_proof(blue, {blue: same[blue]}) == []  # the partner was never translated: no proof
    assert script.trap_proof(blue, {**same, navy: "A dark blue bicycle stands by the window."}) == []

    decision = DecisionModel.default()
    rng = np.random.default_rng(0)
    filler = pd.DataFrame({"pair_id": np.arange(2, 42), "label": np.tile([0, 1], 20),
                           "pA": rng.uniform(0.05, 0.95, 40), "neg_type": np.tile(["color", "none"], 20),
                           "text_uk": "Кіт лежить.", "text_en": "A cat lies."})
    filler["pB"] = filler["pA"]
    frame = pd.concat([pd.DataFrame({
        "pair_id": [0, 1], "label": [-1, 1], "pA": [0.1, 0.2], "pB": [0.9, 0.95], "neg_type": ["translation_trap", "none"],
        "text_uk": [navy, blue], "text_en": [same[navy], same[blue]]}), filler], ignore_index=True)
    rows = script.apply_rule(frame, decision)
    assert list(rows["reason"][:2]) == ["translation_trap", "translation_trap"]
    metrics = pd.DataFrame(script.summarize(rows.assign(split="test_multi30k"), "test_multi30k", "all", 0, 0))
    precision = metrics[metrics["metric"] == "trap_reason_precision"].iloc[0]
    assert (precision["value"], precision["n"]) == (0.5, 2)  # one of the two named traps is a real one
    # A word-level finding in another word overrules a proven trap (explained mode, as on the site).
    lookup = script.translation_lookup(frame)
    on_trap = script.apply_rule(frame.head(1), decision, findings={0: [
        {"kind": "color", "status": "mismatch", "evidence": "A", "word_uk": "Синій"}]}, translations=lookup)
    assert on_trap["reason"][0] == "translation_trap"
    elsewhere = script.apply_rule(frame.head(1), decision, findings={0: [
        {"kind": "object", "status": "mismatch", "evidence": "A", "word_uk": "вікна"}]}, translations=lookup)
    assert elsewhere["reason"][0] == "paths_differ"
