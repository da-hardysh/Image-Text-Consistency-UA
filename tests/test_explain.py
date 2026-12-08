"""Tests of the word-level explanation ("що саме не так") with fake scorers - no real models are loaded."""
from __future__ import annotations

import json
import random

import numpy as np
import pytest
import torch
from PIL import Image

from semconsist import config, explain
from semconsist.data.negatives import (
    counterfactual_slots,
    make_negatives,
    noun_mentions,
    numeral_phrase,
)
from semconsist.decision import DecisionModel


# ------------------------------------------------------------------------------------- fake scorers

def scorer(rules: dict[str, float], base: float = 0.3):
    """Path A/B stand-in: P(consistent) = base + the bonus of every substring of the text found in ``rules``."""
    calls: list[list[str]] = []

    def score(texts):
        texts = list(texts)
        calls.append(texts)
        out = []
        for t in texts:
            p = base + sum(v for k, v in rules.items() if k in t.lower())
            out.append(min(max(p, 0.001), 0.999))
        return np.array(out)

    score.calls = calls
    return score


def translator(mapping: dict[str, str] | None = None):
    """Word-by-word fake translation; untranslated Ukrainian words stay as they are."""
    mapping = mapping or {}

    def translate(texts):
        out = []
        for t in texts:
            for uk, en in mapping.items():
                t = t.replace(uk, en)
            out.append(t)
        return out

    return translate


PARAMS = {**explain.DEFAULT_PARAMS, "margins": {k: 1.0 for k in explain.PROBE_KINDS}}


def findings_of(text, score_a, **kw):
    kw.setdefault("params", PARAMS)
    return explain.explain_mismatch(text, score_a, **kw)


# ------------------------------------------------------------------------------------- probing

def test_colour_mismatch_points_at_the_word_and_suggests_the_colour():
    text = "Чоловік у червоній сорочці стоїть на драбині."
    found = findings_of(text, scorer({"синій": 0.6}))
    assert found, "a clearly better colour must be reported"
    top = found[0]
    assert top["kind"] == "color" and top["evidence"] == "A"
    assert text[top["char_start"]:top["char_end"]] == "червоній"
    assert top["word_uk"] == "червоній"
    assert top["suggestion_uk"] == "синя сорочка"
    assert "«червоній сорочці»" in top["message_uk"] and "синя сорочка" in top["message_uk"]
    assert top["message_uk"].startswith("Колір:")
    assert 0.5 < top["confidence"] <= 1.0
    assert set(top) >= {"kind", "word_uk", "suggestion_uk", "message_uk", "confidence", "evidence"}


def test_no_finding_when_the_description_is_best():
    text = "Чоловік у червоній сорочці стоїть на драбині."
    res = explain.analyze(text, scorer({"червоній": 0.6, "стоїть": 0.1}), params=PARAMS)
    assert res["findings"] == []
    kinds = {c["kind"] for c in res["confirmed"]}
    assert "color" in kinds
    assert all(c["status"] == "confirmed" for c in res["confirmed"])


def test_margin_is_respected():
    text = "Чоловік у червоній сорочці стоїть на драбині."
    weak = scorer({"синій": 0.05})  # the alternative is only slightly better
    assert findings_of(text, weak) == []
    strict = {**PARAMS, "margins": {k: 10.0 for k in explain.PROBE_KINDS}}
    assert findings_of(text, scorer({"синій": 0.6}), params=strict) == []


def test_image_scored_once_per_check_in_one_batch():
    score_a = scorer({"синій": 0.6})
    findings_of("Чоловік у червоній сорочці стоїть на драбині.", score_a)
    assert len(score_a.calls) == 1  # original and every alternative in a single batch
    assert len(score_a.calls[0]) > 10


@pytest.mark.parametrize("text, rules, kind, word, suggestion", [
    ("Двоє собак біжать по траві.", {"собака біжить": 0.6}, "number", "Двоє собак", "собака"),
    ("Чоловік стоїть на лавці.", {"сидить": 0.6}, "action", "стоїть", "сидить"),
    ("Жінка тримає кота.", {"собаку": 0.6}, "object", "кота", "собака"),
])
def test_other_kinds(text, rules, kind, word, suggestion):
    top = findings_of(text, scorer(rules))[0]
    assert top["kind"] == kind
    assert text[top["char_start"]:top["char_end"]] == word
    assert top["suggestion_uk"] == suggestion


def test_people_get_a_people_label():
    top = findings_of("Чоловік стоїть біля стіни.", scorer({"жінка": 0.6}))[0]
    assert top["kind"] == "object" and top["message_uk"].startswith("Хто на фото:")


def test_reverse_contrast_suggests_the_original_word():
    # Negatives turn "гуляє" into "бігає"; the explanation of "бігає" must be able to offer "гуляє" back.
    top = findings_of("Собака бігає по траві.", scorer({"гуляє": 0.6}))[0]
    assert top["kind"] == "action" and top["suggestion_uk"] == "гуляє"


def test_second_sentence_offsets_refer_to_the_whole_description():
    text = "Біля будинку тихо. Чоловік у червоній сорочці стоїть."
    top = findings_of(text, scorer({"синій": 0.6}))[0]
    assert text[top["char_start"]:top["char_end"]] == "червоній"
    assert top["sentence_index"] == 1


def test_one_finding_per_stretch_of_text():
    # "Чоловік" is probed both as a number slot and as an object slot: only the stronger one is kept.
    found = findings_of("Чоловік стоїть біля стіни.", scorer({"жінка": 0.6, "чоловіки": 0.3}))
    spans = [(f["char_start"], f["char_end"]) for f in found]
    assert len(spans) == len(set(spans))


def test_probe_failure_does_not_break(monkeypatch):
    import semconsist.data.negatives as negatives

    def boom(*_args, **_kwargs):
        raise RuntimeError("odd sentence")

    monkeypatch.setattr(negatives, "counterfactual_slots", boom)
    assert findings_of("Чоловік у червоній сорочці.", scorer({})) == []


# ------------------------------------------------------------------------------------- path B

def test_path_b_confirms_the_alternative():
    text = "Чоловік у червоній сорочці стоїть на драбині."
    tr = translator({"червоній": "red", "синій": "blue", "сорочці": "shirt"})
    found = findings_of(text, scorer({"синій": 0.6}), score_b=scorer({"blue": 0.5}), translate=tr)
    assert found[0]["evidence"] == "both"
    assert found[0]["p_b_alt"] > found[0]["p_b_orig"]


def test_path_b_cannot_see_a_collapsed_word():
    text = "Чоловік у синій сорочці стоїть."
    # A prefers "блакитній", but both colours become "blue" in English.
    # синій -> блакитний is a close shade and is never probed; use a clearly different colour whose (fake)
    # translation is the same, so path B cannot tell the two sentences apart.
    tr = translator({"синій": "blue", "блакитній": "blue", "зеленій": "blue"})
    params = {**PARAMS, "margins": {**PARAMS["margins"], "color": 0.5}}
    found = findings_of(text, scorer({"зеленій": 0.6}), score_b=scorer({}), translate=tr, params=params)
    assert found[0]["evidence"] == "A"
    assert found[0].get("b_note") == "same_translation"


def test_path_b_rejection_drops_or_keeps_the_finding():
    text = "Чоловік у червоній сорочці стоїть на драбині."
    tr = translator({"червоній": "red", "синій": "blue", "сорочці": "shirt"})
    score_b = scorer({"red": 0.5})  # path B clearly prefers the description
    res = explain.analyze(text, scorer({"синій": 0.6}), score_b=score_b, translate=tr,
                          params={**PARAMS, "b_reject": "drop"})
    assert not [f for f in res["findings"] if f["kind"] == "color"]
    assert res["unconfirmed"] and res["unconfirmed"][0]["b_note"] == "b_prefers_original"
    kept = explain.analyze(text, scorer({"синій": 0.6}), score_b=score_b, translate=tr,
                           params={**PARAMS, "b_reject": "keep"})["findings"]
    assert kept[0]["kind"] == "color" and kept[0]["evidence"] == "A" and kept[0]["b_note"] == "b_prefers_original"


def test_weak_path_b_support_is_not_called_both():
    text = "Чоловік у червоній сорочці стоїть на драбині."
    tr = translator({"червоній": "red", "синій": "blue", "сорочці": "shirt"})
    weak = scorer({"blue": 0.05})  # gain of path B well below b_margin
    found = findings_of(text, scorer({"синій": 0.6}), score_b=weak, translate=tr,
                        params={**PARAMS, "b_margin": 1.0})
    assert found[0]["evidence"] == "A" and found[0]["b_note"] == "b_weak"


def test_precision_replaces_the_raw_confidence():
    text = "Чоловік у червоній сорочці стоїть на драбині."
    params = {**PARAMS, "precision": {"color|A": {"value": 0.62, "n": 40}, "action|A": {"value": 0.9, "n": 3}}}
    found = findings_of(text, scorer({"синій": 0.6}), params=params)
    assert found[0]["precision"] == pytest.approx(0.62)
    assert "%" not in found[0]["message_uk"]  # no uncalibrated percentage in the text
    found = findings_of("Чоловік стоїть на драбині.", scorer({"сидить": 0.6}), params=params)
    assert found and "precision" not in found[0]  # too few calibration findings of that kind


def test_translation_candidates_are_batched_with_the_description():
    text = "Чоловік у червоній сорочці стоїть на драбині."
    probes = explain.probe_sentences(explain.sentence_spans(text), scorer({"синій": 0.6}))
    cands = explain.translation_candidates(probes, explain.sentence_spans(text), PARAMS)
    assert cands[0] == text
    assert any("синій" in c for c in cands)
    assert len(cands) <= 1 + PARAMS["b_confirm_top"]


# ------------------------------------------------------------------------------------- YOLO

def test_yolo_counts_fewer_than_described():
    found = findings_of("Троє собак біжать по траві.", scorer({}), instances=[("dog", 0.9)])
    count = [f for f in found if f["kind"] == "count"]
    assert count and count[0]["evidence"] == "yolo"
    assert "лише 1" in count[0]["message_uk"]
    assert count[0]["suggestion_count"] == 1 and count[0]["suggestion_uk"] == "собака"


def test_yolo_counts_more_than_described():
    found = findings_of("Двоє собак біжать по траві.", scorer({}),
                        instances=[("dog", 0.9), ("dog", 0.8), ("dog", 0.85)])
    assert any(f["kind"] == "count" and f["suggestion_count"] == 3 for f in found)


def test_yolo_confirms_matching_count():
    res = explain.analyze("Двоє собак біжать по траві.", scorer({}), params=PARAMS,
                          instances=[("dog", 0.9), ("dog", 0.8)])
    assert not [f for f in res["findings"] if f["kind"] == "count"]
    assert any(c["kind"] == "count" and "2" in c["message_uk"] for c in res["confirmed"])


def test_yolo_missing_object_with_a_suggestion_of_the_same_group():
    found = findings_of("Кіт сидить на траві.", scorer({}), instances=[("dog", 0.92)])
    missing = [f for f in found if f["kind"] == "missing_object"]
    assert missing and missing[0]["suggestion_uk"] == "собака"
    assert missing[0]["word_uk"] == "Кіт"


def test_yolo_missing_only_for_reliable_classes():
    # a vase is not in the reliable list: its absence is not reported
    assert not [f for f in findings_of("Ваза стоїть на столі.", scorer({}), instances=[])
                if f["kind"] == "missing_object"]


def test_people_in_background_do_not_raise_count_alarm():
    found = findings_of("Чоловік стоїть на вулиці.", scorer({}), instances=[("person", 0.9)] * 6)
    assert not [f for f in found if f["kind"] == "count"]


def test_yolo_can_be_disabled():
    params = {**PARAMS, "yolo": {**PARAMS["yolo"], "enabled": False}}
    assert findings_of("Кіт сидить на траві.", scorer({}), instances=[("dog", 0.92)], params=params) == []


def test_objects_from_instances_match_detect_format():
    objs = explain.objects_from_instances([("dog", 0.9), ("dog", 0.4), ("dog", 0.2), ("cat", 0.5)])
    assert objs[0] == {"label_en": "dog", "label_uk": "собака", "count": 2, "conf": 0.9}
    assert {o["label_en"] for o in objs} == {"dog", "cat"}


# ------------------------------------------------------------------------------------- "unsure"

def test_unsure_names_the_collapsed_word_and_its_translation():
    text = "Чоловік у синій сорочці стоїть."
    tr = translator({"синій": "blue", "блакитній": "blue", "сорочці": "shirt"})
    found = findings_of(text, scorer({}), verdict="unsure", translate=tr, score_b=scorer({}))
    trans = [f for f in found if f["kind"] == "translation"]
    assert trans and trans[0]["word_uk"] == "синій"
    assert "«blue»" in trans[0]["message_uk"] and "блакитній" in trans[0]["message_uk"]
    assert found[0]["kind"] == "translation"  # the reasons of "unsure" lead
    assert text[trans[0]["char_start"]:trans[0]["char_end"]] == "синій"


def test_unsure_skips_a_distinction_the_translator_keeps():
    tr = translator({"синій": "blue", "блакитній": "light blue"})
    found = findings_of("Чоловік у синій сорочці стоїть.", scorer({}), verdict="unsure", translate=tr,
                        score_b=scorer({}))
    assert not [f for f in found if f["kind"] == "translation" and f["word_uk"] == "синій"]


def test_unsure_word_where_paths_disagree():
    text = "Чоловік стоїть на лавці."
    tr = translator({"стоїть": "stands", "сидить": "sits", "лежить": "lies"})
    # Path A prefers "сидить" beyond the margin, path B rejects it: the finding is dropped and, for "unsure",
    # reported as the word the paths see differently.
    found = findings_of(text, scorer({"сидить": 0.6}), score_b=scorer({"stands": 0.6}), translate=tr,
                        verdict="unsure", params={**PARAMS, "b_reject": "drop"})
    assert not [f for f in found if f["kind"] == "action"]
    word = [f for f in found if f["kind"] == "translation" and f["word_uk"] == "стоїть"]
    assert word and word[0]["evidence"] == "A" and "«сидить»" in word[0]["message_uk"]
    assert "вище" in word[0]["message_uk"] and "схоже" not in word[0]["message_uk"]


def test_unsure_word_needs_a_real_preference_and_skips_reported_details():
    text = "Чоловік стоїть на лавці."
    tr = translator({"стоїть": "stands", "сидить": "sits", "лежить": "lies"})
    # Path A's preference is below the margin of its kind: noise, not a disagreement.
    weak = findings_of(text, scorer({"сидить": 0.1}), score_b=scorer({"stands": 0.6}), translate=tr,
                       verdict="unsure", params={**PARAMS, "margins": {k: 5.0 for k in explain.PROBE_KINDS}})
    assert not [f for f in weak if f["kind"] == "translation" and f["word_uk"] == "стоїть"]
    # A detail already shown as a mismatch is not repeated as a disagreement.
    kept = findings_of(text, scorer({"сидить": 0.6}), score_b=scorer({"stands": 0.6}), translate=tr,
                       verdict="unsure", params={**PARAMS, "b_reject": "keep"})
    assert [f for f in kept if f["kind"] == "action"]
    assert not [f for f in kept if f["kind"] == "translation" and f["word_uk"] == "стоїть"]


def test_unsure_clause_with_largest_gap():
    clauses = [{"text_uk": "Чоловік стоїть", "text_en": "A man stands", "p_a": 0.8, "p_b": 0.75},
               {"text_uk": "собака спить", "text_en": "a dog sleeps", "p_a": 0.2, "p_b": 0.9}]
    found = findings_of("Чоловік стоїть, а собака спить.", scorer({}), verdict="unsure", clauses=clauses)
    clause = [f for f in found if f["kind"] == "clause"]
    assert clause and clause[0]["word_uk"] == "собака спить" and clause[0]["evidence"] == "A"


def test_inconsistent_clause_is_reported_only_when_it_stands_out():
    clauses = [{"text_uk": "Чоловік стоїть", "text_en": "", "p_a": 0.9, "p_b": 0.8},
               {"text_uk": "собака спить", "text_en": "", "p_a": 0.1, "p_b": 0.2}]
    found = findings_of("Чоловік стоїть, а собака спить.", scorer({}), verdict="inconsistent", clauses=clauses)
    assert [f for f in found if f["kind"] == "clause"]
    flat = [{**c, "p_a": 0.3, "p_b": 0.3} for c in clauses]
    found = findings_of("Чоловік стоїть, а собака спить.", scorer({}), verdict="inconsistent", clauses=flat)
    assert not [f for f in found if f["kind"] == "clause"]


def test_every_kind_is_known():
    tr = translator({"синій": "blue", "блакитній": "blue"})
    found = findings_of("Двоє собак у синій шапці стоять.", scorer({"сидять": 0.6, "кіт": 0.5}),
                        score_b=scorer({}), translate=tr, verdict="unsure", instances=[("dog", 0.9)])
    assert found
    for f in found:
        assert f["kind"] in explain.FINDING_KINDS
        assert f["evidence"] in ("A", "B", "both", "yolo")
        assert isinstance(f["message_uk"], str) and f["message_uk"]


# ------------------------------------------------------------------------------------- calibration and params

def test_calibrate_margins_keeps_false_alarms_within_target():
    rng = np.random.default_rng(0)
    gains = {"color": rng.normal(-2, 1, 400), "number": rng.normal(-1, 1, 400),
             "object": np.where(rng.random(400) < 0.5, -np.inf, rng.normal(-2, 1, 400)),
             "action": rng.normal(-3, 1, 400)}
    margins, info = explain.calibrate_margins(gains, target_fa=0.10)
    fires = np.zeros(400, dtype=bool)
    for k, g in gains.items():
        fires |= g > margins[k]
    assert fires.mean() <= 0.10 + 1e-9
    assert info["fa"] == pytest.approx(fires.mean())
    # a detector that already fires on 8 % leaves less room for the probes
    base = rng.random(400) < 0.08
    strict, info2 = explain.calibrate_margins(gains, target_fa=0.10, base_fires=base)
    assert all(strict[k] >= margins[k] for k in gains)
    assert info2["fa"] <= 0.10 + 1e-9


def test_calibrate_margins_switches_probes_off_when_budget_is_spent():
    gains = {"color": np.zeros(10)}
    margins, info = explain.calibrate_margins(gains, target_fa=0.05, base_fires=np.ones(10, dtype=bool))
    assert margins["color"] == float("inf") and info["q"] is None


def test_params_roundtrip_per_mode(tmp_path):
    path = tmp_path / "explain_params.json"
    explain.save_params({"margins": {"color": 2.5}}, "trained", path, meta={"n": 3})
    explain.save_params({"margins": {"color": 0.7}}, "zero-shot", path)
    trained = explain.load_params("trained", path)
    assert trained["margins"]["color"] == 2.5 and trained["margins"]["number"] == explain.DEFAULT_PARAMS["margins"]["number"]
    assert trained["source"] == "calibrated"
    assert explain.load_params("zero-shot", path)["margins"]["color"] == 0.7
    assert explain.load_params("trained", tmp_path / "missing.json")["margins"] == explain.DEFAULT_PARAMS["margins"]
    assert json.loads(path.read_text())["meta"]["trained"] == {"n": 3}


# ------------------------------------------------------------------------------------- negatives helpers

def test_counterfactual_slots_are_deterministic_and_grammatical():
    text = "Маленька дівчинка в синій сукні сидить на лавці."
    slots = counterfactual_slots(text)
    assert slots == counterfactual_slots(text)
    by_kind = {s["kind"]: s for s in slots}
    color = by_kind["color"]
    assert text[color["char_start"]:color["char_end"]] == color["span"] == "синій"
    alts = {a["text"] for a in color["alternatives"]}
    assert "Маленька дівчинка в червоній сукні сидить на лавці." in alts
    assert not any("блакитній" in a or "фіолетовій" in a for a in alts)  # close shades are not contrasts
    number = [s for s in slots if s["kind"] == "number"][0]
    assert "Дві маленькі дівчинки в синіх сукнях сидять на лавці." in {a["text"] for a in number["alternatives"]}
    assert {a["count"] for a in number["alternatives"]} >= {"plur", 2, 3}


def test_probing_does_not_change_random_negatives():
    caption = "Чоловік у синій сорочці стоїть на драбині."
    before = [make_negatives(caption, random.Random(s)) for s in range(5)]
    counterfactual_slots(caption)
    after = [make_negatives(caption, random.Random(s)) for s in range(5)]
    assert before == after


def test_noun_mentions_and_numeral_phrase():
    mentions = noun_mentions("Жінка тримає двох чорних котів.")
    assert [(m["lemma"], m["count"]) for m in mentions] == [("жінка", 1), ("кіт", 2)]
    assert mentions[1]["span"] == "двох чорних котів"
    assert numeral_phrase("собака", 1) == "собака"
    assert numeral_phrase("собака", 3) == "три собаки"
    assert numeral_phrase("дитина", 2) == "двоє дітей"


def test_lemma_class():
    assert explain.lemma_class("цуценя") == "dog"
    assert explain.lemma_class("велосипедист") == "person"
    assert explain.lemma_class("мавпа") is None


# ------------------------------------------------------------------------------------- pipeline integration

class FakePath:
    def __init__(self, rules, mode="trained"):
        self.score = scorer(rules)
        self.mode = mode
        self.encoded = 0

    def encode_images(self, images):
        self.encoded += 1
        return torch.zeros(len(images), 4)

    def score_embeddings(self, img_emb, texts):
        return self.score(texts)


class FakeTranslator:
    def __init__(self):
        self.calls = []
        self.cache = {}

    def translate(self, texts):
        texts = list(texts)
        todo = [t for t in texts if t not in self.cache]
        if todo:
            self.calls.append(todo)
            self.cache.update({t: t.replace("червоній", "red").replace("синій", "blue") for t in todo})
        return [self.cache[t] for t in texts]


def fake_checker(rules_a, rules_b):
    from semconsist.pipeline import ConsistencyChecker

    ch = ConsistencyChecker(device="cpu", use_yolo=False)
    ch.path_a, ch.path_b = FakePath(rules_a), FakePath(rules_b)
    ch.translator = FakeTranslator()
    ch.decision = DecisionModel.default()
    ch.mode = "trained"
    ch.explain_params = PARAMS
    return ch


def test_pipeline_attaches_findings_and_translates_once():
    ch = fake_checker({"синій": 0.6}, {"blue": 0.5})
    res = ch.check(Image.new("RGB", (32, 32)), "Чоловік у червоній сорочці стоїть на драбині.")
    assert res["findings"] and res["findings"][0]["kind"] == "color"
    assert res["findings"][0]["evidence"] == "both"
    assert len(ch.translator.calls) == 1  # the alternative was translated with the description
    assert ch.path_a.encoded == 1 and ch.path_b.encoded == 1  # each path encodes the image once
    assert {"explain_probe", "explain"} <= set(res["timings_ms"])
    assert "confirmed" in res


def test_pipeline_without_explanation():
    ch = fake_checker({"синій": 0.6}, {})
    ch.explain = False
    res = ch.check(Image.new("RGB", (32, 32)), "Чоловік у червоній сорочці стоїть на драбині.")
    assert res["findings"] == [] and res["confirmed"] == []


# ------------------------------------------------------------------------------------- web page

def _result(verdict, findings, confirmed=()):
    p = {"consistent": 0.9, "inconsistent": 0.1, "unsure": 0.5}[verdict]
    return {"verdict": verdict, "verdict_uk": config.VERDICTS_UK[verdict], "p_a": p, "p_b": p, "p_final": p,
            "disagreement": 0.0, "text_uk": "Чоловік у червоній <сорочці> стоїть.", "text_en": "A man",
            "clauses": [], "objects": [], "missing_objects": [], "thresholds": {}, "explanation_uk": "Тест.",
            "mode": "trained", "findings": list(findings), "confirmed": list(confirmed), "timings_ms": {"total": 1}}


class PageChecker:
    mode, device = "trained", "cpu"

    def __init__(self, result):
        self.result = result

    def check(self, image, text):
        return self.result


def _render(tmp_path, result):
    import base64
    import io

    from webapp.app import create_app

    app = create_app(checker=PageChecker(result), results_dir=tmp_path)
    app.config["TESTING"] = True
    app.extensions["model_service"].get(timeout=10)
    buf = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buf, format="PNG")
    data = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    resp = app.test_client().post("/check", data={"text": "Чоловік у червоній сорочці стоїть.", "image_data": data})
    assert resp.status_code == 200
    return resp.get_data(as_text=True)


COLOR_FINDING = {"kind": "color", "word_uk": "червоній", "suggestion_uk": "синя сорочка", "status": "mismatch",
                 "message_uk": "Колір: в описі «червоній сорочці», а на фото, схоже, синя сорочка (82 %).",
                 "confidence": 0.82, "evidence": "both", "char_start": 10, "char_end": 18}


def test_page_shows_what_is_wrong(tmp_path):
    html = _render(tmp_path, _result("inconsistent", [COLOR_FINDING]))
    assert "Що саме не так" in html
    assert '<mark class="hl hl-mismatch" data-ref="0" title="Можливо: синя сорочка">червоній<sup' in html
    assert "&lt;сорочці&gt;" in html  # the description is escaped
    assert "синя сорочка" in html and "підтверджено обома шляхами" in html and "82" in html
    assert html.index("Висновок:") < html.index("Що саме не так") < html.index("Як працював метод")


def test_page_unsure_and_consistent_titles(tmp_path):
    unsure = {**COLOR_FINDING, "kind": "translation", "status": "unsure", "evidence": "B",
              "message_uk": "Переклад: слово «червоній» перекладено як «red»."}
    html = _render(tmp_path, _result("unsure", [unsure]))
    assert "Що варто перевірити" in html and "найімовірніше" in html  # binary side, reduced reliability
    assert "впевнений" not in html
    confirmed = {"kind": "color", "status": "confirmed", "message_uk": "Колір: «червоній сорочці» підтверджено.",
                 "confidence": 0.9, "evidence": "A", "char_start": 10, "char_end": 18}
    html = _render(tmp_path, _result("consistent", [], [confirmed]))
    assert "Що підтверджено" in html and "hl-confirmed" in html


def test_page_without_findings_explains_why(tmp_path):
    html = _render(tmp_path, _result("inconsistent", []))
    assert "Окремого слова" in html


def test_mark_findings_skips_bad_and_overlapping_spans():
    from webapp.app import mark_findings

    text = "Двоє собак біжать"
    items = [{"char_start": 0, "char_end": 10, "status": "mismatch"}, {"char_start": 5, "char_end": 10},
             {"char_start": -1, "char_end": 3}, {"char_start": 11, "char_end": 99}]
    html = str(mark_findings(text, items))
    assert html.count("<mark") == 1 and html.endswith(" біжать")
    assert str(mark_findings("a<b", [])) == "a&lt;b"


def test_params_of_another_checkpoint_are_not_used(tmp_path):
    path = tmp_path / "explain_params.json"
    explain.save_params({"margins": {"color": 2.5}}, "trained", path, meta={"signature": "abc"})
    assert explain.load_params("trained", path, signature="abc")["margins"]["color"] == 2.5
    other = explain.load_params("trained", path, signature="xyz")
    assert other["margins"] == explain.DEFAULT_PARAMS["margins"] and other["source"] == "default_checkpoint_changed"


def test_negated_mention_is_not_a_missing_object():
    assert not [f for f in findings_of("Чоловік без велосипеда стоїть.", scorer({}), instances=[("person", 0.9)])
                if f["kind"] == "missing_object"]


def test_experiments_page_shows_explanation_results(tmp_path):
    from webapp.app import collect_experiments

    (tmp_path / "summary_explain.md").write_text("## Пояснення «Що саме не так»\n\nтекст", encoding="utf-8")
    (tmp_path / "metrics_explain.csv").write_text(
        "split,group,group_uk,metric,metric_uk,value,ci_low,ci_high,n\n"
        "test_multi30k,none,правильні описи,false_alarm,Хибна тривога,0.1,0.08,0.15,300\n", encoding="utf-8")
    data = collect_experiments(tmp_path)
    assert "Що саме не так" in str(data["summary_html"])
    table = next(t for t in data["tables"] if t["name"] == "metrics_explain.csv")
    assert "Хибна тривога" in str(table["html"]) and "false_alarm" not in str(table["html"])
    assert table["title"].startswith("Пояснення")


def test_unsure_clause_both_paths_reject_while_the_rest_fits():
    clauses = [{"text_uk": "Чоловік і жінка сидять у кареті", "text_en": "", "p_a": 0.95, "p_b": 0.88},
               {"text_uk": "навколо лежить сніг", "text_en": "", "p_a": 0.01, "p_b": 0.02}]
    text = "Чоловік і жінка сидять у кареті, а навколо лежить сніг."
    found = findings_of(text, scorer({}), verdict="unsure", clauses=clauses)
    clause = [f for f in found if f["kind"] == "clause"]
    assert clause and clause[0]["word_uk"] == "навколо лежить сніг" and clause[0]["evidence"] == "both"
    assert clause[0]["status"] == "unsure" and text[clause[0]["char_start"]:clause[0]["char_end"]] == "навколо лежить сніг"
    # Both clauses equally weak: nothing stands out, nothing is reported.
    flat = [{**c, "p_a": 0.3, "p_b": 0.3} for c in clauses]
    assert not [f for f in findings_of(text, scorer({}), verdict="unsure", clauses=flat) if f["kind"] == "clause"]


def test_unsure_puts_a_mismatch_both_paths_confirm_before_path_disagreement():
    text = "Червона машина стоїть на дорозі."
    tr = translator({"Червона": "Red", "Синя": "Blue", "Біла": "White", "машина": "car", "стоїть": "stands",
                     "на дорозі": "on the road", "на пляжі": "on the beach"})
    # Both paths see a blue car; only path A prefers "на пляжі" (the paths disagree about the place).
    found = findings_of(text, scorer({"синя": 0.6, "пляжі": 0.65}), score_b=scorer({"blue": 0.6}), translate=tr,
                        verdict="unsure")
    kinds = [(f["kind"], f["evidence"]) for f in found]
    assert kinds[0] == ("color", "both"), kinds
    assert any(f["kind"] == "translation" and f["status"] == "unsure" for f in found[1:]), kinds


def test_mark_findings_prefers_the_earlier_item_on_overlap():
    from webapp.app import mark_findings

    text = "Червона гоночна машина їде."
    items = [{"char_start": 0, "char_end": 7, "status": "mismatch"},      # 1: the colour (more important)
             {"char_start": 0, "char_end": 22, "status": "unsure"}]       # 2: the whole phrase
    html = str(mark_findings(text, items))
    assert html.count("<mark") == 1 and 'data-ref="0"' in html and ">Червона<sup" in html


def test_large_counts_are_not_offered_as_a_correction():
    found = findings_of("Два коти лежать на килимку.", scorer({"п'ять": 0.6}))
    number = [f for f in found if f["kind"] == "number"]
    assert number and number[0]["suggestion_uk"] is None and number[0]["suggestion_count"] is None
    assert "кількість на фото, схоже, інша" in number[0]["message_uk"]
    # A small count is still suggested, and the singular is available.
    found = findings_of("Два коти лежать на килимку.", scorer({"кіт лежить": 0.6}))
    assert found[0]["suggestion_count"] == 1 and found[0]["suggestion_uk"] == "кіт"
