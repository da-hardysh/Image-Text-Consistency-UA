"""Web app tests with a fake checker (fast) plus one real-model smoke test (marked slow)."""
from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

from semconsist import config
from semconsist.pipeline import (
    ConsistencyChecker,
    build_explanation,
    mark_mentions,
    mentioned_but_missing,
    split_clauses,
    split_sentences,
)
from webapp.app import create_app
from webapp.examples import load_examples


class FakeChecker:
    mode = "zero-shot"
    device = "cpu"

    def __init__(self, verdict: str = "consistent"):
        self.verdict = verdict
        self.calls: list[tuple[tuple[int, int], str]] = []
        self.warmed = False

    def warmup(self, progress=None):
        if progress:
            progress("Пробний прогін…")
        self.warmed = True

    def check(self, image, text_uk):
        self.calls.append((image.size, text_uk))
        p = {"consistent": 0.9, "inconsistent": 0.1, "unsure": 0.5}[self.verdict]
        return {
            "verdict": self.verdict, "verdict_uk": config.VERDICTS_UK[self.verdict],
            "p_a": p, "p_b": 1 - p if self.verdict == "unsure" else p, "p_final": p, "disagreement": 0.05,
            "text_uk": text_uk, "text_en": "Two dogs are sleeping on a couch.",
            "clauses": [
                {"text_uk": "Дві собаки сплять", "text_en": "Two dogs are sleeping", "p_a": 0.9, "p_b": 0.8},
                {"text_uk": "кіт бігає", "text_en": "a cat is running", "p_a": 0.2, "p_b": 0.3},
            ],
            "weakest_clause_a": {"index": 1, "text_uk": "кіт бігає", "text_en": "a cat is running", "p": 0.2},
            "weakest_clause_b": {"index": 1, "text_uk": "кіт бігає", "text_en": "a cat is running", "p": 0.3},
            "objects": [{"label_en": "dog", "label_uk": "собака", "count": 2, "conf": 0.91, "mentioned": True}],
            "missing_objects": ["кіт"],
            "thresholds": {"delta": 0.35, "tau_low": 0.4, "tau_high": 0.6},
            "explanation_uk": "Тестове пояснення.", "mode": self.mode,
            "timings_ms": {"total": 12},
        }


def _png_bytes(size=(64, 48), color=(200, 30, 30), fmt="PNG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture()
def checker():
    return FakeChecker()


@pytest.fixture()
def client(checker, tmp_path):
    app = create_app(checker=checker, results_dir=tmp_path / "results")
    app.config["TESTING"] = True
    app.extensions["model_service"].get(timeout=10)  # wait for the (instant) warm-up
    return app.test_client()


def test_pages_render(client):
    for url in ("/", "/method", "/experiments"):
        resp = client.get(url)
        assert resp.status_code == 200, url
        html = resp.get_data(as_text=True)
        assert 'lang="uk"' in html
        assert "cdn" not in html.lower() and "googleapis" not in html  # fully offline
    assert "Перевірити опис" in client.get("/").get_data(as_text=True)
    assert "Результатів поки немає" in client.get("/experiments").get_data(as_text=True)
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_status_ready(client, checker):
    data = client.get("/status").get_json()
    assert data["state"] == "ready" and data["ready"] is True
    assert data["mode"] == "zero-shot"
    assert checker.warmed


def test_api_check_upload(client, checker):
    resp = client.post("/api/check", data={"text": "Дві собаки сплять на дивані",
                                           "image": (io.BytesIO(_png_bytes()), "photo.png")},
                       content_type="multipart/form-data")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["verdict"] == "consistent" and data["verdict_uk"] == "Узгоджено"
    for key in ("p_a", "p_b", "p_final", "disagreement", "text_en", "clauses", "weakest_clause_a",
                "weakest_clause_b", "objects", "explanation_uk", "mode", "timings_ms"):
        assert key in data
    assert checker.calls == [((64, 48), "Дві собаки сплять на дивані")]


def test_api_check_webp_and_json_data_uri(client, checker):
    resp = client.post("/api/check", data={"text": "Червоний квадрат",
                                           "image": (io.BytesIO(_png_bytes(fmt="WEBP")), "x.webp")},
                       content_type="multipart/form-data")
    assert resp.status_code == 200
    uri = "data:image/png;base64," + base64.b64encode(_png_bytes((10, 10))).decode()
    resp = client.post("/api/check", json={"text": "Червоний квадрат", "image_data": uri})
    assert resp.status_code == 200
    assert checker.calls[-1][0] == (10, 10)


@pytest.mark.parametrize("data, message", [
    ({"text": ""}, "Введіть опис"),
    ({"text": "Two dogs", "example": "dogs"}, "українською"),
    ({"text": "A dog runs on the grass і", "example": "dogs"}, "українською"),
    ({"text": "Кошка сидит на диване", "example": "dogs"}, "не українською"),
    ({"text": "Кіт " * 60, "example": "dogs"}, "задовгий"),
    ({"text": "Собака"}, "Додайте зображення"),
    ({"text": "Собака", "example": "no-such-example"}, "Такого прикладу немає"),
])
def test_api_check_validation(client, data, message):
    resp = client.post("/api/check", data=data, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert message in resp.get_json()["error"]


def test_rejects_bad_files(client):
    resp = client.post("/api/check", data={"text": "Собака", "image": (io.BytesIO(b"hello"), "notes.txt")},
                       content_type="multipart/form-data")
    assert resp.status_code == 400 and "JPG" in resp.get_json()["error"]
    resp = client.post("/api/check", data={"text": "Собака", "image": (io.BytesIO(b"not an image"), "fake.jpg")},
                       content_type="multipart/form-data")
    assert resp.status_code == 400 and "Не вдалося прочитати" in resp.get_json()["error"]


def test_too_large_upload(client):
    big = b"\0" * (10 * 1024 * 1024 + 1)
    resp = client.post("/api/check", data={"text": "Собака", "image": (io.BytesIO(big), "big.jpg")},
                       content_type="multipart/form-data")
    assert resp.status_code == 413
    assert "10 МБ" in resp.get_json()["error"]
    resp = client.post("/check", data={"text": "Собака", "image": (io.BytesIO(big), "big.jpg")},
                       content_type="multipart/form-data")
    assert resp.status_code == 413
    assert "10 МБ" in resp.get_data(as_text=True)


def test_html_check_renders_result(client):
    resp = client.post("/check", data={"text": "Дві собаки сплять на дивані",
                                       "image": (io.BytesIO(_png_bytes()), "photo.png")},
                       content_type="multipart/form-data")
    html = resp.get_data(as_text=True)
    assert resp.status_code == 200
    assert "Висновок: опис відповідає зображенню." in html and "conclusion-consistent" in html
    assert "Надійність висновку:" in html and "Не впевнений" not in html
    assert "Two dogs are sleeping on a couch." in html          # translation shown
    assert "Шлях A" in html and "Шлях B" in html and "90" in html  # both paths in the method table
    assert "Як працював метод" in html and "Поріг рішення" in html
    assert "собака" in html and "×2" in html                      # object chips
    assert "найслабша частина" in html                            # clause-level analysis
    assert "data:image/jpeg;base64," in html                      # image preview + re-check form


@pytest.mark.parametrize("verdict, css, conclusion", [
    ("inconsistent", "conclusion-inconsistent", "Висновок: опис не відповідає зображенню."),
    # "unsure" (p = 0.5 at the default threshold 0.5) is shown as the binary side with reduced reliability.
    ("unsure", "conclusion-consistent", "Висновок: опис, найімовірніше, відповідає зображенню."),
])
def test_binary_conclusion(tmp_path, verdict, css, conclusion):
    app = create_app(checker=FakeChecker(verdict), results_dir=tmp_path)
    resp = app.test_client().post("/check", data={"text": "Кіт", "image": (io.BytesIO(_png_bytes()), "a.png")},
                                  content_type="multipart/form-data")
    html = resp.get_data(as_text=True)
    assert css in html and conclusion in html
    assert "Не впевнений" not in html and "не впевнений" not in html
    if verdict == "unsure":
        assert "reliability-reduced" in html and "<strong class=\"reliability-value\">знижена</strong>" in html


def test_examples_available_and_checkable(client, checker):
    examples = load_examples()
    assert 4 <= len(examples) <= 6
    assert {"consistent", "inconsistent", "ambiguous"} <= {e["expected"] for e in examples}
    assert any("блакитн" in e["text_uk"].lower() for e in examples)
    ex = examples[0]
    resp = client.post("/check", data={"text": ex["text_uk"], "example": ex["id"]})
    assert resp.status_code == 200
    assert checker.calls[-1][1] == ex["text_uk"]
    assert client.get(f"/static/examples/{ex['file']}").status_code == 200


def test_experiments_page_with_results(tmp_path):
    results = tmp_path / "results"
    (results / "figures").mkdir(parents=True)
    (results / "summary.md").write_text(
        "# Підсумок\n\n| Варіант | AUC |\n|---|---|\n| A | 0.9 |\n\n![Втрати](figures/train_loss.png)\n\n"
        "## Рисунки\n\n![ROC](figures/roc_test_multi30k.png)\n", encoding="utf-8")
    (results / "metrics_policy.csv").write_text(
        "variant,name_uk,fusion_model,features,source,objective,delta\n"
        "full,Повний метод,logreg,full,tuned,min_risk_at_coverage,inf\n", encoding="utf-8")
    (results / "metrics_main.csv").write_text(
        "split,variant,name_uk,accuracy,coverage\ntest_multi30k,full,Повний метод,0.912345,0.8\n", encoding="utf-8")
    (results / "metrics_rc_points.csv").write_text(
        "variant,coverage,risk\n" + "".join(f"full,{i / 300:.4f},0.1\n" for i in range(300)), encoding="utf-8")
    (results / "train_log_A.csv").write_text("epoch,train_loss,val_auc\n1,0.5,0.8\n", encoding="utf-8")
    Image.new("RGB", (20, 20), "white").save(results / "figures" / "roc_test_multi30k.png")
    Image.new("RGB", (20, 20), "white").save(results / "figures" / "train_loss.png")
    app = create_app(checker=FakeChecker(), results_dir=results)
    client = app.test_client()
    html = client.get("/experiments").get_data(as_text=True)
    assert "<table" in html and "Підсумок" in html
    assert "Основні метрики варіантів" in html and "Покриття" in html and "0,912" in html
    # Policy table: Ukrainian headers and values, infinity shown as a symbol.
    assert "Критерій підбору" in html and "логістична регресія" in html and "∞" in html
    assert "min_risk_at_coverage" not in html and "objective" not in html
    # Images of the summary resolve to the results route; its own figure list is not duplicated.
    import re
    srcs = re.findall(r'<img[^>]*src="([^"]+)"', html)
    assert srcs and all(src.startswith(("/experiments/files/", "/static/")) for src in srcs)
    assert all(client.get(src).status_code == 200 for src in srcs)
    assert "## Рисунки" not in html and ">Рисунки<" not in html
    assert "Повний метод" in html and ">full<" not in html.split("Точки кривих")[0]  # raw key column dropped
    assert "ROC-криві — Multi30K" in html and "Функція втрат за епохами" in html
    assert html.index("Функція втрат") < html.index("ROC-криві")  # training curves first
    assert "Точки кривих «ризик — покриття»" in html and "рядків: 300" in html
    assert "Журнал навчання, шлях A" in html
    assert client.get("/experiments/files/figures/roc_test_multi30k.png").status_code == 200
    assert client.get("/experiments/files/../secret.py").status_code == 404


def test_warmup_failure_reported(tmp_path):
    class Broken(FakeChecker):
        def warmup(self, progress=None):
            raise RuntimeError("weights missing")

    app = create_app(checker=Broken(), results_dir=tmp_path)
    client = app.test_client()
    resp = client.post("/api/check", data={"text": "Кіт", "image": (io.BytesIO(_png_bytes()), "a.png")},
                       content_type="multipart/form-data")
    assert resp.status_code == 503
    status = client.get("/status").get_json()
    assert status["state"] == "error" and "weights missing" in status["error"]


def test_check_crash_reported(tmp_path):
    class Crashing(FakeChecker):
        def check(self, image, text_uk):
            raise RuntimeError("MPS out of memory")

    app = create_app(checker=Crashing(), results_dir=tmp_path)
    resp = app.test_client().post("/api/check", data={"text": "Кіт", "image": (io.BytesIO(_png_bytes()), "a.png")},
                                  content_type="multipart/form-data")
    assert resp.status_code == 500 and "сталася помилка" in resp.get_json()["error"]


def test_404_page(client):
    resp = client.get("/no-such-page")
    assert resp.status_code == 404 and "Сторінку не знайдено" in resp.get_data(as_text=True)


# ---------------------------------------------------------------------------- pipeline helpers

def test_split_clauses():
    assert split_clauses("Чоловік і жінка сидять у червоній кареті, а навколо лежить глибокий сніг.") == [
        "Чоловік і жінка сидять у червоній кареті", "навколо лежить глибокий сніг"]
    assert split_clauses("Собака біжить по траві, діти грають з м'ячем.") == [
        "Собака біжить по траві", "діти грають з м'ячем"]
    # coordinated subjects / predicates and relative clauses stay together
    assert len(split_clauses("Дівчинка тримає велосипед і посміхається.")) == 1
    assert len(split_clauses("Чоловік у синій куртці, яка розстебнута, тримає собаку.")) == 1
    assert split_clauses("Кіт") == ["Кіт"]
    assert split_clauses("   ") == []


def test_mentions_and_explanation():
    objs = mark_mentions([{"label_en": "dog", "label_uk": "собака", "count": 2, "conf": 0.9},
                          {"label_en": "couch", "label_uk": "диван", "count": 1, "conf": 0.7}],
                         "Два пси сплять на ліжку")
    assert [o["mentioned"] for o in objs] == [True, False]

    base = {"p_a": 0.3, "p_b": 0.8, "p_final": 0.55, "disagreement": 0.5, "thresholds": {"delta": 0.35},
            "text_uk": "Блакитний велосипед", "objects": objs, "missing_objects": []}
    text = build_explanation({**base, "verdict": "unsure"})
    assert "розходяться" in text and "«блакитний»" in text and "собака ×2" in text
    no_collapse = build_explanation({**base, "verdict": "unsure", "text_uk": "Кіт лежить"})
    assert "blue" not in no_collapse
    assert "не відповідає" in build_explanation({**base, "verdict": "inconsistent", "disagreement": 0.1})
    assert "узгоджується" in build_explanation({**base, "verdict": "consistent", "disagreement": 0.1})


def test_detect_label_map_complete():
    from semconsist.detect import COCO_UK, mention_lemmas

    assert len(COCO_UK) == 80
    assert {"кіт", "кішка"} <= mention_lemmas("cat")


def test_detect_graceful_without_ultralytics(monkeypatch):
    import builtins

    from semconsist import detect

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("ultralytics"):
            raise ImportError("no ultralytics")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(detect, "_model", None)
    monkeypatch.setattr(detect, "_unavailable", False)
    assert detect.detect_objects(Image.new("RGB", (32, 32))) == []


# ---------------------------------------------------------------------------- real models

@pytest.mark.slow
def test_real_checker_on_example():
    from semconsist.pipeline import ConsistencyChecker

    examples = {e["id"]: e for e in load_examples()}
    ex = examples.get("dogs") or next(iter(examples.values()))
    app = create_app(checker=ConsistencyChecker(), results_dir=config.RESULTS)
    resp = app.test_client().post("/api/check", data={"text": ex["text_uk"], "example": ex["id"]})
    assert resp.status_code == 200, resp.get_data(as_text=True)
    data = resp.get_json()
    assert data["verdict"] in config.VERDICTS
    assert 0.0 <= data["p_a"] <= 1.0 and 0.0 <= data["p_b"] <= 1.0
    assert data["text_en"]


def test_api_check_rejects_non_object_json(client):
    for body in ([1, 2], "Кіт"):
        resp = client.post("/api/check", json=body)
        assert resp.status_code == 400 and "JSON" in resp.get_json()["error"]


def test_huge_image_rejected_with_clear_message(client):
    buf = io.BytesIO()
    Image.new("1", (8000, 8000)).save(buf, format="PNG")  # 64 Mpx, tiny file
    resp = client.post("/api/check", data={"text": "Кіт", "image": (io.BytesIO(buf.getvalue()), "big.png")},
                       content_type="multipart/form-data")
    assert resp.status_code == 400 and "Мп" in resp.get_json()["error"]


def test_infinite_delta_is_valid_json_and_hidden(tmp_path):
    import json

    class NoDelta(FakeChecker):
        def check(self, image, text_uk):
            return {**super().check(image, text_uk), "thresholds": {"delta": float("inf"), "tau_low": 0.4,
                                                                    "tau_high": 0.6}}

    app = create_app(checker=NoDelta(), results_dir=tmp_path)
    app.extensions["model_service"].get(timeout=10)
    client = app.test_client()
    data = {"text": "Кіт", "image": (io.BytesIO(_png_bytes()), "a.png")}
    raw = client.post("/api/check", data=data, content_type="multipart/form-data").get_data(as_text=True)
    assert json.loads(raw, parse_constant=lambda c: pytest.fail(f"non-standard JSON constant {c}"))["thresholds"]["delta"] is None
    html = client.post("/check", data={"text": "Кіт", "image": (io.BytesIO(_png_bytes()), "a.png")},
                       content_type="multipart/form-data").get_data(as_text=True)
    assert "inf" not in html.lower().replace("info", "") and "Поріг рішення" in html


def test_checker_thresholds_map_infinity_to_none():
    from semconsist.decision import DecisionModel, Policy

    checker = ConsistencyChecker(device="cpu", use_yolo=False)
    checker.decision = DecisionModel(policy=Policy(threshold=0.5, delta=float("inf"), tau_low=0.4, tau_high=0.6))
    assert checker.thresholds() == {"threshold": 0.5, "delta": None, "tau_low": 0.4, "tau_high": 0.6}


def test_conjunction_nizh_is_not_a_knife():
    objs = [{"label_en": "cat", "label_uk": "кіт", "count": 1, "conf": 0.9}]
    assert mentioned_but_missing(objs, "Кіт лежить на килимку, він більший, ніж подушка.") == []
    assert mentioned_but_missing(objs, "Кіт більший ніж подушка.") == []
    assert "ніж" in mentioned_but_missing(objs, "Поруч із котом лежить ніж.")


def test_split_sentences_and_multi_sentence_explanation():
    assert split_sentences("Рудий кіт лежить. Він дивиться в камеру!") == ["Рудий кіт лежить.", "Він дивиться в камеру!"]
    assert split_sentences("Кіт") == ["Кіт"] and split_sentences("  ") == []
    result = {"verdict": "inconsistent", "p_a": 0.1, "p_b": 0.2, "p_final": 0.1, "disagreement": 0.1,
              "aggregation": "min_sentences", "truncated": {"A": True, "B": False},
              "sentences": [{"text_uk": "Кіт лежить.", "p_a": 0.9, "p_b": 0.8},
                            {"text_uk": "Поруч три папуги.", "p_a": 0.1, "p_b": 0.2}]}
    text = build_explanation(result)
    assert "2 речення" in text and "«Поруч три папуги.»" in text and "шляху A" in text


def test_leading_pronoun_takes_previous_subject():
    from semconsist.pipeline import resolve_leading_pronoun

    assert resolve_leading_pronoun("Він дивиться в камеру.", ["Смугастий кіт з білими лапками лежить."]) == (
        "Кіт дивиться в камеру.", "кіт")
    assert resolve_leading_pronoun("Вони сплять.", ["Дві собаки лежать на дивані."])[0] == "Собаки сплять."
    assert resolve_leading_pronoun("Вона червона.", ["Кіт лежить."]) == ("Вона червона.", None)  # no agreement
    assert resolve_leading_pronoun("Навколо сніг.", ["Кіт лежить."]) == ("Навколо сніг.", None)


def test_lower_translation_path_is_not_blamed_without_evidence():
    base = {"verdict": "inconsistent", "p_a": 0.8, "p_b": 0.3, "p_final": 0.35, "disagreement": 0.5,
            "thresholds": {}, "text_uk": "Дві чорні собаки сплять на дивані", "findings": []}
    neutral = build_explanation(base)
    assert "переклад неточний" not in neutral and "Якщо англійський переклад точний" in neutral
    doubt = build_explanation({**base, "translation_doubt": True})
    assert "переклад неточний" in doubt and "мало впевнений" in doubt
    both = build_explanation({**base, "findings": [{"kind": "number", "evidence": "both", "word_uk": "Дві"}]})
    assert "Обидва шляхи бачать проблему в «Дві»" in both and "переклад неточний" not in both


def _render_result(tmp_path, result: dict) -> str:
    class Fixed(FakeChecker):
        def check(self, image, text_uk):
            return {**super().check(image, text_uk), **result}

    app = create_app(checker=Fixed("unsure"), results_dir=tmp_path)
    app.extensions["model_service"].get(timeout=10)
    resp = app.test_client().post("/check", data={"text": "Пес спить на дивані.",
                                                  "image": (io.BytesIO(_png_bytes()), "a.png")},
                                  content_type="multipart/form-data")
    assert resp.status_code == 200
    return resp.get_data(as_text=True)


def test_unsure_without_findings_does_not_contradict_the_gap(tmp_path):
    wide = _render_result(tmp_path, {"findings": [], "confirmed": [], "disagreement": 0.34, "p_a": 0.81, "p_b": 0.46})
    assert "Шляхи оцінюють опис по-різному (розбіжність 34\u00a0п.\u00a0п.)" in wide  # number and unit kept together
    assert "Шляхи не розходяться щодо окремого слова" not in wide
    narrow = _render_result(tmp_path, {"findings": [], "confirmed": [], "disagreement": 0.05})
    assert "Шляхи не розходяться щодо окремого слова" in narrow


def test_finding_shows_calibrated_precision_not_raw_confidence(tmp_path):
    finding = {"kind": "color", "status": "mismatch", "evidence": "both", "confidence": 0.98, "precision": 0.71,
               "message_uk": "Колір: в описі «червона», а на фото, схоже, синя.", "suggestion_uk": "синя",
               "char_start": 0, "char_end": 3}
    weak = {**finding, "evidence": "A", "b_note": "b_weak", "precision": None, "char_start": 4, "char_end": 8}
    html = _render_result(tmp_path, {"verdict": "inconsistent", "verdict_uk": "Невідповідність",
                                     "findings": [finding, weak], "confirmed": []})
    assert "влучність 71" in html and "98" not in html
    assert "шлях B підтримує лише слабко" in html
    assert "підтверджено обома шляхами" in html and "помітив лише шлях A" in html


# ---------------------------------------------------------------------------- binary conclusion and the site's wording

def test_api_returns_the_binary_conclusion_fields(client):
    data = client.post("/api/check", data={"text": "Дві собаки сплять на дивані",
                                           "image": (io.BytesIO(_png_bytes()), "photo.png")},
                       content_type="multipart/form-data").get_json()
    for key in ("verdict_binary", "conclusion_uk", "conclusion_detail_uk", "reliability", "reliability_reason_uk",
                "paths_agree"):
        assert key in data
    assert data["verdict_binary"] == "consistent" and data["reliability"] in ("high", "reduced")
    assert data["verdict"] == "consistent"  # the decision module's own verdict is kept for compatibility


def test_result_page_order_and_reliability_line(tmp_path):
    class Mismatch(FakeChecker):
        def check(self, image, text_uk):
            return {**super().check(image, text_uk), "p_a": 0.05, "p_b": 0.08, "p_final": 0.04,
                    "thresholds": {"threshold": 0.42, "tau_low": 0.31, "tau_high": 0.69},
                    "text_uk": "Дві кішки граються на траві.",
                    "findings": [{"kind": "object", "word_uk": "кішки", "lemma": "кішка", "suggestion_uk": "собака",
                                  "suggestion_lemma": "собака", "status": "mismatch", "evidence": "both",
                                  "char_start": 4, "char_end": 9, "confidence": 0.9,
                                  "message_uk": "Тварина: в описі «кішки», а на фото, схоже, собака."}]}

    app = create_app(checker=Mismatch("inconsistent"), results_dir=tmp_path)
    app.extensions["model_service"].get(timeout=10)
    html = app.test_client().post("/check", data={"text": "Дві кішки граються на траві.",
                                                  "image": (io.BytesIO(_png_bytes()), "a.png")},
                                  content_type="multipart/form-data").get_data(as_text=True)
    # Design D: the checked image sits in the conclusion card (after the conclusion and its reliability), and the
    # translation is shown inside path B («Переклад англійською»).
    order = ["Висновок: опис не відповідає зображенню.", "На фото собаки, а не кішки.", "Надійність висновку:",
             "Перевірене зображення", "Що саме не так", "Як працював метод", "Шлях A", "Шлях B",
             "Переклад англійською", "Розбіжність шляхів", "Підсумкова оцінка", "Поріг рішення"]
    positions = [html.index(s) for s in order]
    assert positions == sorted(positions)
    assert "<strong class=\"reliability-value\">висока</strong>" in html
    assert "підтверджено обома шляхами" in html and "42" in html and "31–69" in html


def test_no_unsure_wording_on_any_page(tmp_path):
    results = tmp_path / "results"
    (results / "figures").mkdir(parents=True)
    (results / "summary.md").write_text(
        "# Підсумок\n\nМетод каже «Не впевнений» у 20 % випадків. Чому не впевнений — див. нижче.\n\n"
        "![Матриці](figures/confusion_test_multi30k.png)\n", encoding="utf-8")
    (results / "metrics_traps.csv").write_text(
        "split,group,variant,name_uk,n,share_unsure\n"
        "test_multi30k,translation_trap,full,Метод (правило «Не впевнений»: базове),176,0.3\n", encoding="utf-8")
    for name in ("confusion_test_multi30k", "risk_coverage_test_multi30k", "rule_delta_test_multi30k",
                 "roc_test_multi30k"):
        Image.new("RGB", (20, 20), "white").save(results / "figures" / f"{name}.png")
    app = create_app(checker=FakeChecker("unsure"), results_dir=results)
    app.extensions["model_service"].get(timeout=10)
    client = app.test_client()
    pages = [client.get(url).get_data(as_text=True) for url in ("/", "/method", "/experiments", "/nope")]
    pages.append(client.post("/check", data={"text": "Кіт", "image": (io.BytesIO(_png_bytes()), "a.png")},
                             content_type="multipart/form-data").get_data(as_text=True))
    for html in pages:
        assert "Не впевнений" not in html and "не впевнений»" not in html and "Чому не впевнений" not in html
    experiments = pages[2]
    assert "Метод знижує надійність у 20 % випадків" in experiments  # phrase-level wording, not word for word
    assert "Метод (правило сірої зони: базове)" in experiments
    assert "Частка в сірій зоні (знижена надійність)" in experiments
    # Figures labelled with the three-way verdict are not shown; the others are.
    assert "confusion_test_multi30k.png" not in experiments and "risk_coverage_" not in experiments
    assert "rule_delta_" not in experiments and "roc_test_multi30k.png" in experiments


def test_experiments_key_results_reliability_and_chart(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "metrics_main.csv").write_text(
        "split,variant,name_uk,n,accuracy,roc_auc,coverage,selective_accuracy\n"
        "test_multi30k,path_A,A,2000,0.761,0.831,1.0,0.761\n"
        "test_multi30k,path_B,B,2000,0.794,0.8655,1.0,0.794\n"
        "test_multi30k,full,M,2000,0.797,0.867,0.7935,0.8507\n", encoding="utf-8")
    (results / "metrics_reliability.csv").write_text(
        "split,mode,mode_uk,group,group_uk,metric,metric_uk,value,ci_low,ci_high,n\n"
        "test_multi30k,all,усі тестові пари,all,усі пари,share_high,x,0.6366,0.615,0.6575,2000\n"
        "test_multi30k,all,усі тестові пари,all,усі пари,accuracy_high,x,0.8704,0.8533,0.8895,1273\n"
        "test_multi30k,all,усі тестові пари,all,усі пари,accuracy_reduced,x,0.6671,0.6321,0.7014,727\n"
        "test_multi30k,all,усі тестові пари,all,усі пари,accuracy,x,0.7965,0.7795,0.8145,2000\n"
        "test_multi30k,all,усі тестові пари,all,усі пари,accuracy_confident_same_share,x,0.881,0.861,0.90,1273\n",
        encoding="utf-8")
    (results / "metrics_rc_points.csv").write_text(
        "split,variant,coverage,selective_accuracy\n" + "".join(
            f"test_multi30k,{v},{c},{a - 0.1 * c}\n" for v, a in (("full", 0.95), ("msp_A", 0.9), ("msp_B", 0.94))
            for c in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)), encoding="utf-8")
    app = create_app(checker=FakeChecker(), results_dir=results)
    html = app.test_client().get("/experiments").get_data(as_text=True)
    assert "Головні результати" in html and "76,1" in html and "0,866" in html and "79,4" in html
    assert "Метод: поєднання та сіра зона" in html and "85,1" in html
    assert "Надійність висновку" in html and "63,7" in html and "87,0" in html and "66,7" in html
    assert "88,1" in html  # the same share of the most confident conclusions, for comparison
    assert '<svg class="chart chart--wide"' in html and "Лише шлях A" in html and "Метод (A + B)" in html
    assert "0.761" not in html.split("Усі таблиці")[0]  # decimal commas in the curated tables


# ---------------------------------------------------------------------------- review fixes: wording and layout

# Sentences of the reports written by semconsist.evaluate and scripts/eval_explanations.py (the wording of the full run).
REPORT_PHRASES = """Модуль рішення поєднує обидві ймовірності й відповідає «Не впевнений», коли відповідь ненадійна: підсумкова ймовірність близька до межі рішення.
- Правило «Не впевнений»: **лише сукупна впевненість (базовий)**. «Не впевнений», якщо підсумкова ймовірність потрапляє в сіру зону від 31 % до 69 %.
| Тип пари | Пар | Шлях A | Метод: точність відповідей | Метод: «не впевнений» |
правильної відповіді тут немає, тому бажана поведінка — «Не впевнений». Для порівняння подано частку «Не впевнений» на правильних описах тих самих вибірок.
| Варіант | «Узгоджено» | «Невідповідність» | «Не впевнений» |
| Метод (правило «Не впевнений»: лише сукупна впевненість (базовий)) | 63,7 % | 10,3 % | 26,0 % |
Частка «Не впевнений» за групами:
Метод відповів «Не впевнений» для 26,0 % пасток: через розбіжність шляхів — 0,0 %, через сіру зону — 26,0 %.
Порівнюємо кілька правил «Не впевнений» з базовим.
- **жорстке вето** — «Не впевнений», якщо |pA − pB| > δ (старе правило);
- Пастки перекладу (653): «Не впевнений» — 26,0 % (базовий — 26,0 %).
На цих даних розбіжність шляхів не покращує рішення «Не впевнений» понад впевненість самої системи; (1) двошляхова перевірка (напряму і через переклад) з модулем відмови «Не впевнений»; (2) ...
### Пастки перекладу: чи каже система «Не впевнений»
Пасток перекладу в тестових вибірках: 653. Бажана відповідь — «Не впевнений». Для порівняння — частка «Не впевнений» на правильних описах.
| Правило | «Не впевнений» на пастках | з них через розбіжність шляхів | через непевний переклад | «Не впевнений» на правильних описах |
| Вид пастки | Пасток | «Не впевнений»: базовий | «Не впевнений»: вибране | з них через розбіжність |
Частки «Не впевнений» — за однакового загального покриття.
- Метод (правило «Не впевнений»: x) відповідає на 79,3 % пар із точністю 85,1 % (без відмов — 79,7 %).
- На пастках перекладу метод каже «Не впевнений» у 26,0 % випадків, на правильних описах — у 21,3 %.
**«Не впевнений».** Коли модуль рішення каже «Не впевнений» на зміненому описі (n = 150), перший пункт пояснення «Чому не впевнений» вказує на змінене слово у 50,7 % випадків.
і сайт будує це пояснення лише для вердикту «Не впевнений». Модуль рішення каже «Не впевнений» на 24,5 % пасток.
"""
BROKEN_PATTERNS = ("каже «знижена надійність»", "відповів «знижена надійність»", "відповідає «знижена надійність»",
                   "правило «знижена надійність»", "правил «знижена надійність»", "— «знижена надійність»",
                   "вердикту «знижена надійність»", "модулем відмови «знижена", "рішення «знижена надійність»",
                   "частку «знижена надійність»", "«Узгоджено» | «Невідповідність»", "впевнений")


def test_report_wording_stays_grammatical():
    from webapp.app import site_terms

    out = site_terms(REPORT_PHRASES)
    for broken in BROKEN_PATTERNS:
        assert broken not in out, broken
    for expected in ("й знижує надійність висновку, коли він сумнівний", "Правило сірої зони:",
                     "Надійність знижена, якщо підсумкова", "— надійність знижена, якщо |pA − pB|",
                     "Метод: частка зі зниженою надійністю", "бажано, щоб надійність була зниженою",
                     "подано частку висновків зі зниженою надійністю", "Сіра зона (знижена надійність) |",
                     "Метод позначив надійність як знижену для 26,0 % пасток", "правил сірої зони",
                     "рішення про знижену надійність", "із сірою зоною біля межі рішення",
                     "### Пастки перекладу: чи знижує система надійність", "Бажано, щоб надійність була зниженою.",
                     "| Знижена надійність на пастках |", "| Знижена надійність: базовий |",
                     "дає висновок поза сірою зоною для 79,3 % пар", "метод знижує надійність у 26,0 % випадків",
                     "Коли модуль рішення потрапляє в сіру зону", "лише тоді, коли модуль рішення потрапляє в сіру зону",
                     "Модуль рішення знижує надійність на 24,5 % пасток"):
        assert expected in out, expected


def test_real_report_wording_if_present():
    from webapp.app import site_terms

    texts = [p.read_text(encoding="utf-8") for p in (config.RESULTS / "summary.md", config.RESULTS / "summary_explain.md")
             if p.exists()]
    if not texts:
        pytest.skip("no experiment results yet")
    for text in texts:
        out = site_terms(text)
        for broken in BROKEN_PATTERNS:
            assert broken not in out.replace("мало впевнений", ""), broken


def test_api_never_says_unsure():
    class Unsure(FakeChecker):
        def check(self, image, text_uk):
            return {**super().check(image, text_uk), "p_a": 0.45, "p_b": 0.5, "p_final": 0.47,
                    "thresholds": {"threshold": 0.42, "tau_low": 0.31, "tau_high": 0.69}, "reason": "gray_zone",
                    "rule_uk": "«Не впевнений», якщо підсумкова ймовірність потрапляє в сіру зону від 31 % до 69 %.",
                    "reason_uk": "Перекладач NLLB-200 сам не впевнений у своєму перекладі, тому оцінці шляху через "
                                 "переклад довіряти не можна і система не береться робити висновок.",
                    "explanation_uk": "Шляхи розходяться на 5 п. п. Система не робить категоричного висновку."}

    app = create_app(checker=Unsure("unsure"))
    app.extensions["model_service"].get(timeout=10)
    data = app.test_client().post("/api/check", data={"text": "Дві собаки сплять",
                                                      "image": (io.BytesIO(_png_bytes()), "a.png")},
                                  content_type="multipart/form-data").get_json()
    assert data["verdict"] == "unsure"  # the decision module's own (machine-readable) answer stays
    assert data["verdict_uk"] == "Узгоджено (знижена надійність)" and data["verdict_binary"] == "consistent"
    assert data["rule_uk"].startswith("Надійність знижена, якщо")
    assert "і надійність висновку знижена" in data["reason_uk"] and "сам сумнівається" in data["reason_uk"]
    assert data["explanation_uk"].endswith("Надійність висновку знижена.")
    assert "впевнений" not in str(data)


def _page(tmp_path, result: dict) -> str:
    class One(FakeChecker):
        def check(self, image, text_uk):
            return {**super().check(image, text_uk), **result}

    app = create_app(checker=One(result.get("verdict", "consistent")), results_dir=tmp_path)
    app.extensions["model_service"].get(timeout=10)
    return app.test_client().post("/check", data={"text": result.get("text_uk", "Кіт"),
                                                  "image": (io.BytesIO(_png_bytes()), "a.png")},
                                  content_type="multipart/form-data").get_data(as_text=True)


TH = {"threshold": 0.418, "tau_low": 0.311, "tau_high": 0.689}


def test_result_page_translation_trap_names_both_words(tmp_path):
    text = "Блакитний велосипед стоїть у приміщенні біля вікна."
    finding = {"kind": "translation", "word_uk": "Блакитний", "suggestion_uk": "синій", "status": "unsure",
               "evidence": "B", "char_start": 0, "char_end": 9, "confidence": 1.0,
               "text_en": "A blue bicycle stands indoors by the window.",
               "message_uk": "Переклад: слово «Блакитний» перекладено як «blue», і так само перекладається «синій»."}
    html = _page(tmp_path, {"verdict": "unsure", "reason": "gray_zone", "p_a": 0.29, "p_b": 0.78, "p_final": 0.52,
                            "thresholds": TH, "text_uk": text, "text_en": finding["text_en"], "findings": [finding],
                            "clauses": [], "weakest_clause_a": None, "weakest_clause_b": None})
    assert "Висновок: опис, найімовірніше, відповідає зображенню." in html
    assert ("Напряму українською опис оцінено нижче порогу: можливо, на фото не «блакитний», а «синій» — "
            "англійською обидва перекладаються як «blue».") in html
    assert "слово «блакитний» в перекладі стає «blue», як і «синій», тож англійський шлях не бачить різниці" in html
    assert "Умови високої надійності:" in html


def test_result_page_says_things_once(tmp_path):
    unrelated = _page(tmp_path, {"verdict": "inconsistent", "p_a": 0.04, "p_b": 0.06, "p_final": 0.03,
                                 "thresholds": TH, "findings": [], "clauses": [], "weakest_clause_a": None,
                                 "weakest_clause_b": None})
    assert unrelated.count("не стосується того, що на фото") == 1
    assert "обидва шляхи оцінили весь опис дуже низько" in unrelated
    generic = _page(tmp_path, {"verdict": "inconsistent", "p_a": 0.3, "p_b": 0.33, "p_final": 0.3,
                               "thresholds": TH, "findings": [], "clauses": [], "weakest_clause_a": None,
                               "weakest_clause_b": None})
    assert "Окремого невідповідного слова не знайдено — схоже, опис не підходить до фото загалом." in generic
    assert generic.count("загалом") == 1 and "слова, яке не так" not in generic
    assert "у жодному з них явної заміни не знайшлося" in generic
    # The checklist names the condition that failed, under a visible label.
    assert "Умови високої надійності:" in generic and "Обидва шляхи підтвердили конкретну невідповідність" in generic


def test_result_page_with_a_missing_path_score(tmp_path):
    html = _page(tmp_path, {"verdict": "consistent", "p_a": 0.9, "p_b": None, "p_final": 0.9, "thresholds": TH,
                            "findings": [], "clauses": [], "weakest_clause_a": None, "weakest_clause_b": None})
    assert "один зі шляхів перевірки недоступний" in html and "шлях недоступний" in html
    assert "нижче порогу — не відповідає" not in html  # path B is not shown as a score of 0


def test_experiments_formatting_and_takeaway(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    rows = [("share_high", 0.706, 0.698, 0.714, 14430), ("accuracy_high", 0.894, 0.887, 0.899, 10191),
            ("accuracy_reduced", 0.621, 0.607, 0.635, 4239), ("accuracy", 0.814, 0.808, 0.82, 14430),
            ("accuracy_confident_same_share", 0.893, 0.887, 0.898, 10191),
            ("accuracy_gap", 0.273, 0.257, 0.287, 14430), ("gap_vs_confident", 0.001, -0.003, 0.005, 14430)]
    (results / "metrics_reliability.csv").write_text(
        "split,mode,mode_uk,group,group_uk,metric,metric_uk,value,ci_low,ci_high,n\n" + "".join(
            f"test_xm3600,all,усі тестові пари,all,усі пари,{m},x,{v},{lo},{hi},{n}\n" for m, v, lo, hi, n in rows),
        encoding="utf-8")
    (results / "metrics_main.csv").write_text(
        "split,variant,name_uk,n,accuracy,roc_auc,coverage,selective_accuracy\n"
        "test_xm3600,full,M,14430,0.81,0.88,0.8,0.86\n", encoding="utf-8")
    (results / "metrics_rc_points.csv").write_text(
        "split,variant,coverage,selective_accuracy\n" + "".join(
            f"test_xm3600,{v},{c},{0.95 - 0.1 * c}\n" for v in ("full", "msp_A") for c in (0.5, 0.75, 1.0)),
        encoding="utf-8")
    (results / "train_log_B_siglip2.csv").write_text("epoch,train_loss\n1,0.5\n", encoding="utf-8")
    html = create_app(checker=FakeChecker(), results_dir=results).test_client().get("/experiments").get_data(as_text=True)
    assert "14 430 пар" in html and "14430" not in html.split("Усі таблиці")[0]
    assert "Журнал навчання, шлях B (SigLIP 2)" in html
    assert ("Висновки з високою надійністю помітно точніші за висновки зі зниженою надійністю, але за тієї самої "
            "частки не точніші, ніж відбір лише за впевненістю модуля рішень") in html
    assert "Частка найвпевненіших висновків, %" in html and "на які система відповідає" not in html


def test_grid_items_do_not_widen_the_page():
    css = (config.ROOT / "webapp" / "static" / "style.css").read_text(encoding="utf-8")
    assert ".chart-figure { margin: 0; min-width: 0; }" in css and ".figure { margin: 0; min-width: 0; }" in css


def test_method_page_wording(client):
    html = client.get("/method").get_data(as_text=True)
    assert '<h2 id="nets-title">Моделі</h2>' in html and "Логістична регресія (не нейромережа)" in html
    assert "Нейромережі</h2>" not in html
    assert html.count("Згода шляхів") == 2  # both schemes show that the paths' agreement sets the reliability


def test_result_page_scale_and_reliability_segments(tmp_path):
    # The gray zone on the score scale spans tau_low..tau_high (31,1–68,9 %), whatever the reliability level.
    html = _page(tmp_path, {"verdict": "inconsistent", "p_a": 0.04, "p_b": 0.06, "p_final": 0.03, "thresholds": TH,
                            "findings": [], "clauses": [], "weakest_clause_a": None, "weakest_clause_b": None})
    assert 'class="gray-zone" style="left: 31.1%; width: 37.8%"' in html
    assert 'class="thr" style="left: 41.8%"' in html
    # High reliability fills all three segments of the meter (the three conditions of the method page).
    assert "3 з 3 умов" in html and html.count('<i class="on"></i>') == 6  # inline meter + reliability card
    reduced = _page(tmp_path, {"verdict": "consistent", "p_a": 0.3, "p_b": 0.8, "p_final": 0.55, "thresholds": TH,
                               "findings": [], "clauses": [], "weakest_clause_a": None, "weakest_clause_b": None})
    assert "Знижена надійність" in reduced and "1 з 3 умов" in reduced  # paths differ, inside the gray zone
    assert "потрібна лише для висновку «не відповідає»" in reduced  # condition 3 does not apply to «відповідає»


def test_example_note_only_for_its_own_description(client):
    ex = next(e for e in load_examples() if e.get("note_uk"))
    own = client.post("/check", data={"text": ex["text_uk"], "example": ex["id"]}).get_data(as_text=True)
    assert ex["note_uk"] in own and f"Приклад «{ex['title']}»" in own
    edited = client.post("/check", data={"text": "Якийсь інший опис цього фото.", "example": ex["id"]})
    html = edited.get_data(as_text=True)
    assert f"Приклад «{ex['title']}»" in html and ex["note_uk"] not in html


def test_consistent_result_does_not_call_its_findings_mismatches(tmp_path):
    # «Відповідає» with high reliability, but the word probes found a point worth checking (status "mismatch",
    # seen by both paths): the page must not show «невідповідність» next to the green conclusion.
    text = "Дівчинка в білому шоломі стоїть із велосипедом на мокрій дорозі."
    finding = {"kind": "color", "word_uk": "білому", "suggestion_uk": "рожевому", "status": "mismatch",
               "evidence": "both", "char_start": 12, "char_end": 18, "confidence": 0.7, "precision": 0.8,
               "message_uk": "Колір: в описі «білому шоломі», а на фото, схоже, рожевому шоломі (0 %)."}
    html = _page(tmp_path, {"verdict": "consistent", "p_a": 0.93, "p_b": 0.91, "p_final": 0.92, "thresholds": TH,
                            "text_uk": text, "findings": [finding], "confirmed": [], "clauses": [],
                            "weakest_clause_a": None, "weakest_clause_b": None})
    assert "conclusion-consistent" in html and "Що варто перевірити" in html
    assert '<span class="sub">1 пункт</span>' in html
    assert "hl-mismatch" not in html and "k-mismatch" not in html and "status-mismatch" not in html
    assert 'class="hl hl-unsure"' in html and "k-unsure" in html and "status-unsure" in html
    assert "підтверджено обома шляхами" in html  # the marker of the paths stays
    assert "(0\u00a0%)" in html  # a number keeps its unit on the same line
    # A «не відповідає» result still counts its findings as mismatches.
    bad = _page(tmp_path, {"verdict": "inconsistent", "p_a": 0.05, "p_b": 0.08, "p_final": 0.04, "thresholds": TH,
                           "text_uk": text, "findings": [finding], "confirmed": [], "clauses": [],
                           "weakest_clause_a": None, "weakest_clause_b": None})
    assert '<span class="sub">1 невідповідність</span>' in bad and 'class="hl hl-mismatch"' in bad


def test_unreadable_image_after_yolo_patches_pil(client, monkeypatch):
    # Once ultralytics is loaded it patches Image.open, which then fails on a non-image with ModuleNotFoundError
    # (pi_heif); that is still a bad file (400 with the Ukrainian message), not a server error.
    import webapp.app as webapp_app

    def broken_open(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'pi_heif'")

    monkeypatch.setattr(webapp_app.Image, "open", broken_open)
    data = {"text": "Собака", "image": (io.BytesIO(b"not an image"), "fake.jpg")}
    resp = client.post("/api/check", data=data, content_type="multipart/form-data")
    assert resp.status_code == 400 and "Не вдалося прочитати зображення" in resp.get_json()["error"]
    resp = client.post("/check", data={"text": "Собака", "image": (io.BytesIO(b"not an image"), "fake.jpg")},
                       content_type="multipart/form-data")
    assert resp.status_code == 400 and "Не вдалося прочитати зображення" in resp.get_data(as_text=True)
    resp = client.post("/api/check", json={"text": "Собака", "image_data": "data:image/png;base64,aGVsbG8gd29ybGQ="})
    assert resp.status_code == 400 and "Не вдалося прочитати зображення" in resp.get_json()["error"]


def test_experiments_tables_numbers_and_figure_layout(tmp_path):
    from webapp.app import figure_layout

    # Wide figures take a whole row; a figure without a pair takes a whole row too, so no row is half empty.
    assert figure_layout([1.59, 2.58, 0.98, 0.98, 1.47, 1.73]) == ["solo", "wide", "pair", "pair", "pair", "pair"]
    assert figure_layout([1.5, 1.5, 1.5]) == ["pair", "pair", "solo"]
    assert figure_layout([None, 3.0]) == ["solo", "wide"]

    results = tmp_path / "results"
    (results / "figures").mkdir(parents=True)
    (results / "metrics_main.csv").write_text(
        "split,variant,name_uk,accuracy,coverage\ntest_multi30k,full,Повний метод,0.912345,0.8\n", encoding="utf-8")
    (results / "metrics_rc_points.csv").write_text(
        "split,variant,coverage,selective_accuracy\n" + "".join(
            f"test_xm3600,{v},{c},{0.95 - 0.1 * c}\n" for v in ("full", "msp_A") for c in (0.5, 0.75, 1.0)),
        encoding="utf-8")
    Image.new("RGB", (20, 20), "white").save(results / "figures" / "roc_test_xm3600.png")
    Image.new("RGB", (20, 20), "white").save(results / "figures" / "roc_test_multi30k.png")
    Image.new("RGB", (60, 20), "white").save(results / "figures" / "train_val_acc_auc.png")
    html = create_app(checker=FakeChecker(), results_dir=results).test_client().get("/experiments").get_data(as_text=True)
    # Numbers of the CSV tables are right-aligned like on every other table; text columns are not.
    assert '<td class="num">0,912</td>' in html and "<td>Повний метод</td>" in html
    assert '<th scope="col" class="num">Точність</th>' in html
    # The two ROC curves sit side by side (Multi30K first); the two-panel training figure takes a whole row.
    assert html.index("roc_test_multi30k.png") < html.index("roc_test_xm3600.png")
    assert 'figure figure--wide' in html and html.count('figure figure--pair') == 2
    # Phones get a compact version of the inline chart, so that its text stays readable.
    assert "chart--wide" in html and "chart--compact" in html

