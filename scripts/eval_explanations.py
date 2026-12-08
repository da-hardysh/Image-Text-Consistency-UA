"""Evaluate the word-level explanations ("що саме не так") on controlled negatives.

Every test negative of type colour / number / object / action is a correct caption with one detail
replaced, and the pairs table stores both words (``changed_from`` = the word of the original caption,
``changed_to`` = the word now in the description). For each such description the explainer (path A
counterfactual probes + path B re-check of every finding + YOLO counts) is run on its image, and we measure:

* localization accuracy - the top finding points at the changed word;
* correction accuracy   - the top finding points at it *and* suggests the original word (same lemma;
                          for quantities the same count);
* precision of everything shown - share of all displayed word findings that point at the changed word;
* false-alarm rate      - share of correct descriptions (label 1) with at least one finding.

Everything the explainer decides is chosen ONLY on the calibration splits (decision + val): the probe margins
keep false alarms on correct calibration descriptions within ``--fa-target``; whether a finding that path B
rejects is shown (``b_reject``) and how much path B must agree for "шляхи A і B" (``b_margin``) maximise the
calibration localization at that false-alarm rate; the shown percentage of a finding is the calibration hit
rate of its (kind, evidence). Test numbers are reported per test split with percentile-bootstrap 95 % CIs,
whatever they turn out to be. By default the test negatives are sampled in the natural proportions of the
split, so the overall rows are test-set rates (``--sampling equal`` gives equal shares per type instead).

Also reported: how often the "unsure" explanation names the changed word when the decision module says
"Не впевнений" (verdicts of ``decision.joblib`` on ``outputs/results/scored_pairs.parquet``), and for the
translation traps both the conditional rate (by construction high) and the end-to-end rate "verdict unsure
AND the trap word named" - what a user actually sees.

Writes outputs/results/metrics_explain.csv, a Ukrainian section of outputs/results/summary_explain.md
and the calibrated parameters (outputs/checkpoints/explain_params.json, used by the web app).

    python scripts/eval_explanations.py                       # 600 + 600 descriptions per test split
    python scripts/eval_explanations.py --limit 300 --latency 20
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from semconsist import config  # noqa: E402  (sets HF_HOME before any model is loaded)

log = logging.getLogger("eval_explanations")

NEG_KINDS = ("color", "number", "object", "action")
CALIB_SPLITS = ("decision", "val")
TEST_SPLITS = ("test_multi30k", "test_xm3600")
TEST_SPLIT = TEST_SPLITS[0]  # the main test split of the report
METRICS_PATH = config.RESULTS / "metrics_explain.csv"
SUMMARY_PATH = config.RESULTS / "summary_explain.md"
SCORED_PATH = config.RESULTS / "scored_pairs.parquet"
TRANSLATIONS_CACHE = config.DATA_PROC / "translations_explain.parquet"
SECTION_BEGIN = "<!-- explain-eval:begin -->"
SECTION_END = "<!-- explain-eval:end -->"
B_MARGINS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)
MIN_GROUP = 30  # fewer findings in a group: no comparison of groups is made
# Finding kinds that may stand for a changed detail of each negative type.
KIND_MATCH = {"color": {"color"}, "number": {"number", "count"}, "object": {"object", "missing_object"},
              "action": {"action"}}
SPLIT_UK = {"test_multi30k": "Multi30K, тест 2016", "test_xm3600": "Crossmodal-3600 (описи носіїв мови)",
            "calibration": "калібрувальні дані (decision + val)"}
GROUP_UK = {"color": "заміна кольору", "number": "заміна кількості", "object": "заміна об'єкта",
            "action": "заміна дії", "all_negatives": "усі змінені описи", "none": "правильні описи",
            "translation_trap": "пастки перекладу", "unsure": "змінені описи з вердиктом «Не впевнений»"}
METRIC_UK = {
    "explained": "Є хоча б одне пояснення",
    "loc_top1": "Локалізація: перше пояснення вказує на змінене слово",
    "loc_any": "Локалізація: змінене слово серед пояснень",
    "kind_top1": "Перше пояснення вказує на змінене слово і правильний тип",
    "corr_top1": "Виправлення: перше пояснення пропонує початкове слово",
    "loc_given_explained": "Локалізація серед описів із поясненням",
    "precision_all": "Усі показані пояснення: частка тих, що вказують на змінене слово",
    "extra_wrong": "Зайві пояснення (не на зміненому слові) на один пояснений опис",
    "both_share": "Перше пояснення підтвердили обидва шляхи",
    "loc_given_both": "Локалізація, коли підтвердили обидва шляхи",
    "random_slot_loc": "Випадковий вибір деталі (базова лінія)",
    "random_given_explained": "Випадкова деталь у тих самих описах, де є пояснення",
    "loc_given_a_only": "Локалізація, коли пояснення лише від шляху A",
    "loc_given_yolo": "Локалізація, коли пояснення від детектора об'єктів",
    "checkable": "Є хоча б одна деталь, яку програма вміє перевірити",
    "false_alarm": "Хибна тривога (будь-яке пояснення)",
    "false_alarm_probe": "Хибна тривога через заміни слів (шлях A)",
    "false_alarm_yolo": "Хибна тривога через детектор об'єктів",
    "unsure_first_loc": "«Не впевнений»: перший пункт пояснення вказує на змінене слово",
    "unsure_any_loc": "«Не впевнений»: змінене слово серед пунктів пояснення",
    "trap_located": "Пояснення «Переклад» називає слово-пастку (за умови, що його будують)",
    "trap_unsure": "Вердикт «Не впевнений» на пастці",
    "trap_end_to_end": "Вердикт «Не впевнений» і названо слово-пастку (що бачить користувач)",
}


# ------------------------------------------------------------------------------------- text helpers

_WORD = re.compile(r"[^\W\d_]+(?:['’ʼ`\-][^\W\d_]+)*")


def _norm(word: str) -> str:
    return word.lower().replace("’", "'").replace("ʼ", "'").replace("`", "'")


def changed_span(text: str, changed: str) -> tuple[int, int] | None:
    """Character span of the phrase ``changed`` (as stored in the pairs table) inside ``text``."""
    tokens = [(m.start(), m.end(), _norm(m.group())) for m in _WORD.finditer(text)]
    target = [_norm(w) for w in _WORD.findall(str(changed))]
    if not target:
        return None
    for i in range(len(tokens) - len(target) + 1):
        if [t[2] for t in tokens[i:i + len(target)]] == target:
            return tokens[i][0], tokens[i + len(target) - 1][1]
    return None


def lemmas_of(word: str) -> set[str]:
    from semconsist.data.negatives import _COLOR_ALIASES, _color_parts, _parses

    out = set()
    for w in _WORD.findall(_norm(str(word))):
        base = _color_parts(w)[1] or w
        out.add(w)
        out.update(_COLOR_ALIASES.get(p.lemma, p.lemma) for p in _parses(base))
    return out


def count_of(phrase: str):
    """Stated quantity of a noun phrase from the pairs table: numeral value, 1, "plur" or "many"."""
    from semconsist.data.negatives import _NUM_SURFACE, _QUANTIFIERS, _parses

    words = [_norm(w) for w in _WORD.findall(str(phrase))]
    for w in words:
        if w in _NUM_SURFACE:
            return _NUM_SURFACE[w][0][0]
        if w in _QUANTIFIERS:
            return "many"
        if w in ("один", "одна", "одне", "одного", "одну", "одному", "одним", "одній"):
            return 1
    if not words:
        return None
    nouns = [p for p in _parses(words[-1]) if p.pos == "NOUN"]
    if not nouns:
        return None
    return "plur" if all(p.number == "plur" for p in nouns) else 1


def _plural(count) -> bool:
    return count in ("plur", "many") or (isinstance(count, int) and count >= 2)


def suggestion_matches(finding: dict, neg_type: str, changed_from: str) -> bool:
    """The finding suggests the original detail (same lemma; quantities: same count, any plural = plural)."""
    from semconsist.explain import lemma_class

    if neg_type == "number" or finding["kind"] in ("number", "count"):
        want, got = count_of(changed_from), finding.get("suggestion_count")
        if want is None or got is None:
            return False
        return want == got or (want in ("plur", "many") and _plural(got))
    original = lemmas_of(changed_from)
    if finding["kind"] == "missing_object":
        label = finding.get("suggestion_label_en")
        return bool(label) and any(lemma_class(l) == label for l in original)
    suggested = finding.get("suggestion_lemma") or finding.get("suggestion_uk") or ""
    return bool(lemmas_of(suggested) & original)


def overlaps(f: dict, span: tuple[int, int]) -> bool:
    return f.get("char_start", -1) < span[1] and span[0] < f.get("char_end", -1)


# ------------------------------------------------------------------------------------- statistics

def bootstrap_ci(values, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean of a 0/1 (or real) vector with a percentile-bootstrap confidence interval."""
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def compare_rates(hits_a: int, n_a: int, hits_b: int, n_b: int, min_n: int = MIN_GROUP) -> dict:
    """Fisher's exact test of two hit rates; ``comparable`` is False when a group is too small to compare."""
    from scipy.stats import fisher_exact

    out = {"n_a": n_a, "n_b": n_b, "rate_a": hits_a / n_a if n_a else float("nan"),
           "rate_b": hits_b / n_b if n_b else float("nan"), "p_value": float("nan"),
           "comparable": n_a >= min_n and n_b >= min_n}
    if n_a and n_b:
        out["p_value"] = float(fisher_exact([[hits_a, n_a - hits_a], [hits_b, n_b - hits_b]])[1])
    return out


# ------------------------------------------------------------------------------------- data and models

def select_rows(pairs: pd.DataFrame, splits, limit: int | None, pos_limit: int | None, seed: int,
                sampling: str = "natural") -> pd.DataFrame:
    """Negatives of the four edit types and correct descriptions of ``splits``.

    ``sampling="natural"``: a stratified sample in the proportions of the split, so averages over all
    negatives are rates of the split; ``"equal"``: equal shares per type (a smaller type leaves its share to
    the others), which makes the per-type numbers more precise but the overall row an equal-weight average.
    """
    part = pairs[pairs["split"].isin(splits)]
    neg = part[part["neg_type"].isin(NEG_KINDS)]
    pos = part[part["neg_type"] == "none"]
    if limit is not None and len(neg) > limit:
        per_type = {t: g.sample(frac=1.0, random_state=seed) for t, g in neg.groupby("neg_type")}
        chosen = []
        if sampling == "equal":
            order = sorted(per_type, key=lambda t: len(per_type[t]))
            quota = limit
            for k, t in enumerate(order):
                take = min(len(per_type[t]), quota // (len(order) - k))
                chosen.append(per_type[t].head(take))
                quota -= take
        else:
            total = len(neg)
            shares = {t: limit * len(g) / total for t, g in per_type.items()}
            takes = {t: int(math.floor(v)) for t, v in shares.items()}
            for t in sorted(shares, key=lambda t: -(shares[t] - takes[t]))[: limit - sum(takes.values())]:
                takes[t] += 1  # largest remainders: the sample size is exactly ``limit``
            chosen = [per_type[t].head(takes[t]) for t in per_type]
        neg = pd.concat(chosen)
    if pos_limit is not None and len(pos) > pos_limit:
        pos = pos.sample(n=pos_limit, random_state=seed)
    return pd.concat([neg, pos]).reset_index(drop=True)


def image_features(path_model, key: str, images: dict[str, str]):
    """Image embeddings from the on-disk feature cache (read only); missing images are encoded in memory."""
    import torch

    from semconsist.models.encoders import load_feature_store

    ids, feats = load_feature_store(key)
    index = {i: n for n, i in enumerate(ids)}
    out = {i: feats[index[i]] for i in images if i in index}
    missing = [i for i in images if i not in out]
    if missing:
        log.info("Encoding %d images for path %s", len(missing), key)
        for k in range(0, len(missing), 64):
            chunk = missing[k:k + 64]
            new = path_model.encode_images([images[i] for i in chunk])
            out.update(zip(chunk, torch.unbind(new)))
    return out


def detect_all(images: dict[str, str]) -> dict[str, list]:
    from PIL import Image

    from semconsist import detect
    from semconsist.explain import detect_instances

    if not detect.is_available():
        log.warning("YOLO unavailable: object findings are skipped")
        return {}
    out = {}
    for i, path in images.items():
        with Image.open(path) as im:
            out[i] = detect_instances(im.convert("RGB"))
    return out


# ------------------------------------------------------------------------------------- probing and path B

def probe_rows(rows: pd.DataFrame, path_a, feats_a) -> list[dict]:
    """Path A probes of every description (thresholds are applied later, so calibration is cheap)."""
    from semconsist.explain import probe_sentences, sentence_spans
    from semconsist.pipeline import normalize_text

    out = []
    for r in rows.itertuples():
        text = normalize_text(r.text_uk)
        sentences = sentence_spans(text)
        img = feats_a[str(r.image_id)]
        probes = probe_sentences(sentences, lambda texts, img=img: path_a.score_embeddings(img, list(texts)))
        out.append({"text": text, "sentences": sentences, "probes": probes})
    return out


class PathB:
    """Path B for the evaluation: translations and scores of every text the explainer can ask for,
    computed once per description (the explainer then reads them from memory)."""

    def __init__(self, path_b, feats_b: dict, translator):
        self.path_b, self.feats_b, self.translator = path_b, feats_b, translator
        self.scores: dict[str, dict[str, float]] = {}

    def prepare(self, rows: pd.DataFrame, probed: list[dict], with_unsure: bool = False) -> None:
        from semconsist.data.negatives import collapse_partner

        todo = {}
        for r, item in zip(rows.itertuples(), probed):
            texts = [s for s, _ in item["sentences"]] + [p.alternative()["text"] for p in item["probes"] if p.p_alts.size]
            if with_unsure:
                for sentence, _ in item["sentences"]:
                    try:
                        texts += [pair["text"] for pair in collapse_partner(sentence)]
                    except Exception:
                        pass
            todo[r.Index] = list(dict.fromkeys(texts))
        all_texts = list(dict.fromkeys(t for texts in todo.values() for t in texts))
        self.translator.translate(all_texts, show_progress=len(all_texts) > 200)
        for r, item in zip(rows.itertuples(), probed):
            key = str(r.image_id)
            english = list(dict.fromkeys(self.translator.translate(todo[r.Index])))
            known = self.scores.setdefault(key, {})
            new = [e for e in english if e not in known]
            if new:
                known.update(zip(new, np.asarray(self.path_b.score_embeddings(self.feats_b[key], new), float).reshape(-1)))

    def score_fn(self, image_id: str):
        key = str(image_id)

        def score(texts):
            known = self.scores.setdefault(key, {})
            new = [t for t in dict.fromkeys(texts) if t not in known]
            if new:
                known.update(zip(new, np.asarray(self.path_b.score_embeddings(self.feats_b[key], new), float).reshape(-1)))
            return np.array([known[t] for t in texts], dtype=float)

        return score

    def translate(self, texts):
        return self.translator.translate(list(texts))

    def gain(self, image_id: str, sentence: str, alternative: str) -> float | None:
        """Logit gain of path B for the alternative; None when both translate the same."""
        from semconsist.explain import _logit

        en_orig, en_alt = self.translate([sentence, alternative])
        if en_orig.strip().lower() == en_alt.strip().lower():
            return None
        p = self.score_fn(image_id)([en_orig, en_alt])
        return float(_logit(p[1]) - _logit(p[0]))


def best_gains(probed: list[dict], keep=None) -> dict[str, np.ndarray]:
    """Best path A gain per kind and description; ``keep(n, probe)`` can exclude probes (e.g. rejected by B)."""
    gains = {k: np.full(len(probed), -np.inf) for k in NEG_KINDS}
    for n, item in enumerate(probed):
        for p in item["probes"]:
            if p.p_alts.size and (keep is None or keep(n, p)):
                gains[p.kind][n] = max(gains[p.kind][n], p.gain)
    return gains


def yolo_fires(rows, probed, instances, params) -> np.ndarray:
    from semconsist.explain import yolo_findings

    fires = np.zeros(len(rows), dtype=bool)
    for n, (r, item) in enumerate(zip(rows.itertuples(), probed)):
        found, _ = yolo_findings(item["sentences"], instances.get(str(r.image_id), []), params)
        fires[n] = bool(found)
    return fires


def run_explainer(rows, probed, instances, params, b: PathB | None, verdicts=None) -> list[dict]:
    """The explainer exactly as the web app runs it, for every row (verdict-independent part by default)."""
    from semconsist.explain import analyze

    out = []
    for n, (r, item) in enumerate(zip(rows.itertuples(), probed)):
        out.append(analyze(item["text"], score_a=None, probes=item["probes"], params=params,
                           instances=instances.get(str(r.image_id), []) if instances else None,
                           score_b=b.score_fn(r.image_id) if b else None, translate=b.translate if b else None,
                           verdict=verdicts[n] if verdicts is not None else None))
    return out


def localization(rows, probed, results) -> float:
    """Share of negatives whose first word finding points at the changed word."""
    from semconsist.explain import WORD_KINDS

    hits, n = 0, 0
    for r, item, res in zip(rows.itertuples(), probed, results):
        span = changed_span(item["text"], r.changed_to)
        if span is None:
            continue
        top = next((f for f in res["findings"] if f["kind"] in WORD_KINDS), None)
        hits += bool(top) and overlaps(top, span)
        n += 1
    return hits / max(n, 1)


def false_alarm(results) -> float:
    from semconsist.explain import WORD_KINDS

    return float(np.mean([any(f["kind"] in WORD_KINDS for f in res["findings"]) for res in results])) if results else 0.0


# ------------------------------------------------------------------------------------- calibration

def calibrate(calib: pd.DataFrame, probed: list[dict], instances: dict, fa_target: float,
              b: PathB | None = None) -> dict:
    """Every explainer parameter, chosen on the calibration splits only.

    1. For every YOLO rule set (or no YOLO findings at all) the probe margins are fitted so that the
       false-alarm rate on correct calibration descriptions stays within ``fa_target``; the combination that
       localises most calibration negatives wins (without path B).
    2. With path B: findings that path B rejects are either kept or dropped (``b_reject``; with "drop" the
       margins are fitted again on the gains that path B does not reject, at the same false-alarm target),
       and ``b_margin`` (path B gain needed for "шляхи A і B", which also orders the findings) is taken from
       a grid; the pair with the highest calibration localization wins (ties: fewer false alarms, then drop).
    3. The hit rate of every (kind, evidence) of the shown findings becomes the shown percentage.
    """
    from itertools import product

    from semconsist.explain import DEFAULT_PARAMS, calibrate_margins

    is_pos = (calib["neg_type"] == "none").to_numpy()
    pos_rows, neg_rows = calib[is_pos], calib[~is_pos]
    pos_probed = [p for p, keep in zip(probed, is_pos) if keep]
    neg_probed = [p for p, keep in zip(probed, is_pos) if not keep]
    pos_gains = best_gains(pos_probed)

    configs: list[dict] = [{**DEFAULT_PARAMS["yolo"], "enabled": False}]
    if instances:
        for miss, singular, extra, low, person_more in product((0.05, 0.10), (True, False), (1, 2), (0.15, 0.25),
                                                                (True, False)):
            configs.append({**DEFAULT_PARAMS["yolo"], "miss_conf": miss, "count_singular": singular,
                            "count_more_extra": extra, "count_low_conf": low, "person_more": person_more})
    report, best = [], None
    for cfg in configs:
        base_params = {**json.loads(json.dumps(DEFAULT_PARAMS)), "yolo": cfg, "precision": {}}
        base = (yolo_fires(pos_rows, pos_probed, instances, base_params) if cfg["enabled"]
                else np.zeros(len(pos_rows), dtype=bool))
        margins, info = calibrate_margins(pos_gains, target_fa=fa_target, base_fires=base)
        trial = {**base_params, "margins": margins}
        loc = localization(neg_rows, neg_probed, run_explainer(neg_rows, neg_probed, instances, trial, None))
        entry = {**{k: cfg[k] for k in ("enabled", "miss_conf", "count_singular", "count_more_extra",
                                         "count_low_conf", "person_more")},
                 "fa_yolo": float(base.mean()), "fa_total": info.get("fa"), "quantile": info.get("q"),
                 "loc_calib": loc}
        report.append(entry)
        # most localised calibration negatives; ties -> fewer false alarms, then without YOLO
        key = (round(loc, 6), -(info.get("fa") or 0.0), not cfg["enabled"])
        if best is None or key > best[0]:
            best = (key, trial, entry, info, base)
    _, params, entry, info, yolo_base = best
    params["calibration"] = {
        "splits": list(CALIB_SPLITS), "n_positives": int(is_pos.sum()), "n_negatives": int((~is_pos).sum()),
        "fa_target": fa_target, "quantile": info.get("q"), "fa_calib": info.get("fa"),
        "fa_calib_yolo": entry["fa_yolo"], "loc_calib": entry["loc_calib"], "n_configs": len(configs),
        "loc_calib_without_yolo": report[0]["loc_calib"], "fa_calib_without_yolo": report[0]["fa_total"],
        "grid": report,
    }
    if b is None:
        params["b_reject"] = "keep"
        return params

    # Stage 2: path B. Gains of path B for the best alternative of every probe (None: same translation).
    gain_b: list[dict[int, float | None]] = []
    for r, item in zip(calib.itertuples(), probed):
        gain_b.append({id(p): b.gain(r.image_id, p.sentence, p.alternative()["text"])
                       for p in item["probes"] if p.p_alts.size})
    pos_index = np.flatnonzero(is_pos)

    def not_rejected(n, p, rows_index=pos_index):
        g = gain_b[rows_index[n]].get(id(p))
        return g is None or g > 0

    drop_margins, drop_info = calibrate_margins(best_gains(pos_probed, keep=not_rejected), target_fa=fa_target,
                                                base_fires=yolo_base)
    b_grid = []
    best_b = None
    for b_reject, margins in (("keep", params["margins"]), ("drop", drop_margins)):
        for b_margin in B_MARGINS:
            trial = {**params, "margins": margins, "b_reject": b_reject, "b_margin": b_margin}
            loc = localization(neg_rows, neg_probed, run_explainer(neg_rows, neg_probed, instances, trial, b))
            fa = false_alarm(run_explainer(pos_rows, pos_probed, instances, trial, b)) if b_margin == B_MARGINS[0] \
                else b_grid[-1]["fa_calib"]  # b_margin orders the findings; it does not change the false alarms
            b_grid.append({"b_reject": b_reject, "b_margin": b_margin, "loc_calib": loc, "fa_calib": fa,
                           "margins": margins})
            key = (round(loc, 6), -round(fa, 6), b_reject == "drop", -b_margin)
            if best_b is None or key > best_b[0]:
                best_b = (key, b_grid[-1])
    chosen = best_b[1]
    params.update(margins=chosen["margins"], b_reject=chosen["b_reject"], b_margin=chosen["b_margin"])
    params["calibration"].update(
        loc_calib_without_b=params["calibration"]["loc_calib"], fa_calib_without_b=params["calibration"]["fa_calib"],
        loc_calib=chosen["loc_calib"], fa_calib=chosen["fa_calib"], quantile_drop=drop_info.get("q"),
        b_grid=[{k: v for k, v in g.items() if k != "margins"} for g in b_grid])
    return params


def precision_table(rows, probed, results) -> dict:
    """Hit rate of the shown word findings by (kind, evidence): a finding on a negative hits when it points at
    the changed word; every finding on a correct description is a miss."""
    from semconsist.explain import WORD_KINDS, precision_key

    cells: dict[str, list[int]] = {}
    for r, item, res in zip(rows.itertuples(), probed, results):
        span = None if r.neg_type == "none" else changed_span(item["text"], r.changed_to)
        if r.neg_type != "none" and span is None:
            continue
        for f in res["findings"]:
            if f["kind"] in WORD_KINDS:
                cells.setdefault(precision_key(f), []).append(int(span is not None and overlaps(f, span)))
    return {k: {"value": float(np.mean(v)), "n": len(v)} for k, v in sorted(cells.items())}


# ------------------------------------------------------------------------------------- evaluation

def row_outcome(r, item, res) -> dict:
    from semconsist.explain import WORD_KINDS

    findings = [f for f in res["findings"] if f["kind"] in WORD_KINDS]
    top = findings[0] if findings else None
    out = {"pair_id": r.pair_id, "split": r.split, "neg_type": r.neg_type, "text": item["text"],
           "n_findings": len(findings), "explained": bool(findings), "top_kind": top["kind"] if top else None,
           "top_message": top["message_uk"] if top else None, "top_evidence": top["evidence"] if top else None,
           "any_probe": any(f["evidence"] != "yolo" for f in findings),
           "any_yolo": any(f["evidence"] == "yolo" for f in findings),
           "checkable": any(p.p_alts.size for p in item["probes"]),
           "n_unconfirmed": len(res.get("unconfirmed") or [])}
    if r.neg_type == "none":
        return out
    span = changed_span(item["text"], r.changed_to)
    out["span_found"] = span is not None
    if span is None:
        return out
    slots = [p for p in item["probes"] if p.p_alts.size]
    out["random_slot_loc"] = (sum(p.char_start < span[1] and span[0] < p.char_end for p in slots) / len(slots)
                              if slots else 0.0)
    hits = [overlaps(f, span) for f in findings]
    out["loc_top1"] = bool(top) and hits[0]
    out["loc_any"] = any(hits)
    out["n_hits"], out["n_wrong"] = int(sum(hits)), int(len(hits) - sum(hits))
    out["kind_top1"] = out["loc_top1"] and top["kind"] in KIND_MATCH[r.neg_type]
    out["corr_top1"] = out["loc_top1"] and suggestion_matches(top, r.neg_type, r.changed_from)
    out["both"] = bool(top) and top["evidence"] == "both"
    return out


def summarize(outcomes: pd.DataFrame, split: str, n_boot: int) -> list[dict]:
    rows = []

    def add(group: str, metric: str, values) -> None:
        values = list(values)
        mean, low, high = bootstrap_ci(values, n_boot=n_boot)
        n = sum(v is not None and not (isinstance(v, float) and math.isnan(v)) for v in values)
        rows.append({"split": split, "group": group, "group_uk": GROUP_UK.get(group, group), "metric": metric,
                     "metric_uk": METRIC_UK[metric], "value": mean, "ci_low": low, "ci_high": high, "n": n})

    found = outcomes["span_found"].fillna(False).astype(bool) if "span_found" in outcomes else False
    neg = outcomes[outcomes["neg_type"].isin(NEG_KINDS) & found]
    for group, part in [(t, neg[neg["neg_type"] == t]) for t in NEG_KINDS] + [("all_negatives", neg)]:
        if part.empty:
            continue
        add(group, "explained", part["explained"].astype(float))
        add(group, "loc_top1", part["loc_top1"].astype(float))
        add(group, "loc_any", part["loc_any"].astype(float))
        add(group, "kind_top1", part["kind_top1"].astype(float))
        add(group, "corr_top1", part["corr_top1"].astype(float))
        add(group, "loc_given_explained", part.loc[part["explained"], "loc_top1"].astype(float))
        # Every shown word finding (not only the first), pooled over descriptions.
        shown = [1.0] * int(part["n_hits"].sum()) + [0.0] * int(part["n_wrong"].sum())
        add(group, "precision_all", shown)
        add(group, "extra_wrong", part.loc[part["explained"], "n_wrong"].astype(float))
        add(group, "both_share", part["both"].astype(float))
        add(group, "loc_given_both", part.loc[part["both"], "loc_top1"].astype(float))
        add(group, "loc_given_a_only", part.loc[part["top_evidence"] == "A", "loc_top1"].astype(float))
        add(group, "loc_given_yolo", part.loc[part["top_evidence"] == "yolo", "loc_top1"].astype(float))
        add(group, "random_slot_loc", part["random_slot_loc"].astype(float))
        add(group, "random_given_explained", part.loc[part["explained"], "random_slot_loc"].astype(float))
        add(group, "checkable", part["checkable"].astype(float))
    pos = outcomes[outcomes["neg_type"] == "none"]
    if not pos.empty:
        add("none", "false_alarm", pos["explained"].astype(float))
        add("none", "false_alarm_probe", pos["any_probe"].astype(float))
        add("none", "false_alarm_yolo", pos["any_yolo"].astype(float))
        add("none", "checkable", pos["checkable"].astype(float))
    return rows


def decision_verdicts(pair_ids, checkpoint_dir: Path, scored_path: Path = SCORED_PATH) -> dict:
    """Verdict of the decision module (decision.joblib) for pairs of the scored table (pair_id -> verdict)."""
    from semconsist.decision import DecisionModel
    from semconsist.features import extra_from_frame

    path = Path(checkpoint_dir) / "decision.joblib"
    if not path.exists() or not Path(scored_path).exists():
        return {}
    scored = pd.read_parquet(scored_path)
    part = scored[scored["pair_id"].isin(set(pair_ids))].dropna(subset=["pA", "pB"])
    if part.empty:
        return {}
    res = DecisionModel.load(path).decide_batch(part["pA"], part["pB"], extra_from_frame(part))
    return dict(zip(part["pair_id"], res["verdict"]))


def evaluate_unsure(rows, probed, instances, params, b: PathB, verdicts: dict) -> list[dict]:
    """For negatives whose verdict is "unsure": does the "Чому не впевнений" list point at the changed word?"""
    keep = [n for n, r in enumerate(rows.itertuples()) if r.neg_type in NEG_KINDS and verdicts.get(r.pair_id) == "unsure"]
    if not keep:
        return []
    sub, sub_probed = rows.iloc[keep], [probed[n] for n in keep]
    b.prepare(sub, sub_probed, with_unsure=True)
    results = run_explainer(sub, sub_probed, instances, params, b, verdicts=["unsure"] * len(sub))
    out = []
    for r, item, res in zip(sub.itertuples(), sub_probed, results):
        span = changed_span(item["text"], r.changed_to)
        if span is None:
            continue
        items = [f for f in res["findings"] if f.get("char_start", -1) >= 0]
        out.append({"first": bool(items) and overlaps(items[0], span), "any": any(overlaps(f, span) for f in items)})
    return out


def evaluate_traps(pairs: pd.DataFrame, split: str, translator, limit: int, seed: int, verdicts: dict) -> dict:
    """Translation traps: is the trap word named (conditional on the explanation being built), how often the
    verdict is "unsure", and both at once (what the user of the site sees)."""
    from semconsist.explain import _collapse_findings, sentence_spans
    from semconsist.pipeline import normalize_text

    traps = pairs[(pairs["split"] == split) & (pairs["neg_type"] == "translation_trap")]
    if len(traps) > limit:
        traps = traps.sample(n=limit, random_state=seed)
    located, unsure, both = [], [], []
    for r in traps.itertuples():
        text = normalize_text(r.text_uk)
        span = changed_span(text, str(r.changed_to).split()[-1])
        if span is None:
            continue
        found = _collapse_findings(sentence_spans(text), getattr(r, "text_en", "") or "", translator.translate)
        named = any(f["kind"] == "translation" and overlaps(f, span) for f in found)
        located.append(float(named))
        if r.pair_id in verdicts:
            u = verdicts[r.pair_id] == "unsure"
            unsure.append(float(u))
            both.append(float(u and named))
    return {"trap_located": located, "trap_unsure": unsure, "trap_end_to_end": both}


# ------------------------------------------------------------------------------------- latency

def measure_latency(pairs: pd.DataFrame, n: int, seed: int, checkpoint_dir: Path, params: dict) -> dict:
    """Full web-app checks on real test images with an empty translation cache (worst case: every text is new)."""
    from PIL import Image

    from semconsist import pipeline
    from semconsist.decision import DecisionModel
    from semconsist.scoring import PathModel

    scratch = config.DATA_PROC / "translations_latency.tmp.parquet"
    pipeline.WEB_TRANSLATIONS_CACHE = scratch  # never touch the web app's own cache
    checker = pipeline.ConsistencyChecker()
    checker.load()
    # The checkpoints under evaluation (they may differ from the ones the web app uses right now).
    checker.path_a = PathModel.load("A", checkpoint_dir / "path_A", device=checker.device, encoder=checker.path_a.encoder)
    checker.path_b = PathModel.load("B", checkpoint_dir / "path_B", device=checker.device, encoder=checker.path_b.encoder)
    if (checkpoint_dir / "decision.joblib").exists():
        checker.decision = DecisionModel.load(checkpoint_dir / "decision.joblib")
    checker.explain_params = {k: v for k, v in params.items() if k != "calibration"}
    checker.warmup()
    rows = pairs[(pairs["split"] == TEST_SPLIT) & pairs["neg_type"].isin(NEG_KINDS + ("none",))]
    rows = rows.sample(n=min(n, len(rows)), random_state=seed)
    out = {"with": [], "without": [], "explain_part": [], "overhead": []}
    try:
        # Paired and interleaved: every description is checked without and then with the explanation, so a
        # change of machine load during the measurement affects both conditions alike.
        for r in rows.itertuples():
            with Image.open(r.image_path) as im:
                image = im.convert("RGB")
            totals = {}
            for flag in (False, True):
                checker.explain = flag
                checker.translator.cache.clear()
                t = checker.check(image, r.text_uk)["timings_ms"]
                totals[flag] = t["total"]
                out["with" if flag else "without"].append(t["total"])
                if flag:
                    out["explain_part"].append(t.get("explain_probe", 0) + t.get("explain", 0))
            out["overhead"].append(totals[True] - totals[False])
    finally:
        for p in (scratch, scratch.with_suffix(".tmp.parquet")):
            p.unlink(missing_ok=True)
    stats = {}
    for key, values in out.items():
        if values:
            v = sorted(values)
            stats[key] = {"median": statistics.median(v), "p90": v[min(len(v) - 1, int(0.9 * len(v)))],
                          "max": v[-1], "n": len(v)}
    stats["device"] = checker.device
    return stats


# ------------------------------------------------------------------------------------- report

def _p(v: float) -> str:
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.1f} %".replace(".", ",")


def _num(v) -> str:
    return "—" if v is None or not math.isfinite(float(v)) else f"{float(v):.2f}".replace(".", ",")


def _ci(row) -> str:
    return "—" if row is None else f"{_p(row['value'])} [{_p(row['ci_low'])}; {_p(row['ci_high'])}]"


def _getter(metrics: pd.DataFrame, split: str):
    test = metrics[metrics["split"] == split]

    def get(group, metric):
        m = test[(test["group"] == group) & (test["metric"] == metric)]
        return m.iloc[0] if len(m) else None

    return get


def reliability_text(outcomes: pd.DataFrame, net_b: str) -> str:
    """Does agreement of the two paths make the first finding more reliable? Claimed only when both groups are
    large enough and Fisher's exact test finds a difference."""
    neg = outcomes[outcomes["neg_type"].isin(NEG_KINDS) & outcomes.get("span_found", pd.Series(False, index=outcomes.index)).fillna(False).astype(bool)]
    both = neg[neg["top_evidence"] == "both"]["loc_top1"].astype(bool)
    a_only = neg[neg["top_evidence"] == "A"]["loc_top1"].astype(bool)
    cmp = compare_rates(int(both.sum()), len(both), int(a_only.sum()), len(a_only))
    head = (f"Коли перше пояснення підтвердили обидва шляхи (переклад + {net_b}), воно влучає в змінене слово у "
            f"{_p(cmp['rate_a'])} випадків (n = {cmp['n_a']}); коли його бачить лише шлях A — у {_p(cmp['rate_b'])} "
            f"(n = {cmp['n_b']}).")
    if not cmp["comparable"]:
        return head + (f" Пояснень лише від шляху A замало (потрібно хоча б {MIN_GROUP} в кожній групі), тож порівнювати "
                       "надійність двох груп не можна.")
    p = cmp["p_value"]
    p_text = "p < 0,001" if p < 0.001 else f"p = {p:.3f}".replace(".", ",")
    if p < 0.05:
        better = "надійніші" if cmp["rate_a"] > cmp["rate_b"] else "менш надійні"
        return head + f" Різниця статистично значуща (точний тест Фішера, {p_text}): підтверджені обома шляхами пояснення {better}."
    return head + f" Різниця статистично не значуща (точний тест Фішера, {p_text})."


def render_section(metrics: pd.DataFrame, params: dict, meta: dict, examples: list[dict], latency: dict | None,
                   outcomes: dict[str, pd.DataFrame]) -> str:
    cal = params.get("calibration", {})
    margins = params.get("margins", {})
    reject_uk = {"drop": "не показуємо", "keep": "показуємо з позначкою «шлях B не погоджується»"}
    n_cfg = int(cal.get("n_configs") or 1)
    yolo_text = (f"чи вмикати детектор об'єктів і який із {n_cfg - 1} наборів його правил брати" if n_cfg > 1
                 else "детектор об'єктів не перевірявся")
    tests_text = ", ".join(f"{SPLIT_UK.get(s, s)} — {meta['n_test'][s][0]} змінених описів і {meta['n_test'][s][1]} правильних"
                           for s in meta["test_splits"])
    lines = [SECTION_BEGIN, "", "## Пояснення «Що саме не так»: перевірка на змінених описах", "",
             f"Дата: {meta['date']}. Шлях A: {meta['mode_a']}, шлях B: {meta['mode_b']}. Тест: {tests_text}. "
             + ("Змінені описи вибрано в природній пропорції типів (як у всій тестовій частині), тож рядок «усі змінені "
                "описи» — це частота для тестової частини." if meta["sampling"] == "natural" else
                "Змінені описи вибрано порівну за типами, тож рядок «усі змінені описи» — середнє з однаковою вагою "
                "типів, а не частота для тестової частини."), "",
             "**Як рахуємо.** Для кожного зміненого опису ми знаємо, яке слово замінили і яким воно було. "
             "*Локалізація* — перше пояснення вказує саме на замінене слово. *Виправлення* — воно ще й пропонує "
             "початкове слово (для кількості — ту саму кількість). *Усі показані* — частка всіх показаних пояснень "
             "(не лише першого), що вказують на змінене слово. *Хибна тривога* — на правильному описі з'явилося "
             f"хоча б одне пояснення «що не так». У дужках — 95 % довірчий інтервал (бутстреп, {meta['n_boot']} повторів).", "",
             "**Підбір параметрів.** Усе підібрано лише на частинах «decision» і «val» "
             f"({cal.get('n_positives', '—')} правильних і {cal.get('n_negatives', '—')} змінених описів): пороги "
             f"(запас, на який заміна слова має перемогти слово з опису) так, щоб хибна тривога на правильних описах "
             f"була не більшою за {_p(cal.get('fa_target'))}; {yolo_text}; що робити з поясненням, якого не "
             "підтверджує шлях B, і наскільки шлях B має "
             "погодитися, щоб пояснення мало позначку «шляхи A і B». На тесті нічого не підбиралося. "
             f"Пороги (логіти): колір {_num(margins.get('color'))}, кількість {_num(margins.get('number'))}, "
             f"об'єкт {_num(margins.get('object'))}, дія {_num(margins.get('action'))}; детектор об'єктів "
             f"{'увімкнено' if (params.get('yolo') or {}).get('enabled', True) else 'вимкнено'}; пояснення, яке шлях B "
             f"відкидає, {reject_uk.get(params.get('b_reject'), '—')}; «шляхи A і B» — якщо шлях B віддає перевагу заміні "
             f"більш ніж на {_num(params.get('b_margin'))} логіта. На калібрувальних даних: хибна тривога "
             f"{_p(cal.get('fa_calib'))}, локалізація {_p(cal.get('loc_calib'))} (без перевірки шляхом B — "
             f"{_p(cal.get('loc_calib_without_b'))} за хибної тривоги {_p(cal.get('fa_calib_without_b'))}). Відсоток біля "
             "пояснення на сайті — це влучність таких самих пояснень (того самого типу і з тими самими шляхами) на "
             "калібрувальних даних, а не «впевненість» моделі.", ""]

    lines += ["Система не відповідає «наосліп»: якщо жодна заміна не перемагає з запасом, пояснення «що не так» "
              "немає. Тому влучність варто порівнювати з випадковим вибором деталі **в тих самих описах**, а частку "
              "описів із поясненням показано окремо.", ""]
    for split in meta["test_splits"]:
        get = _getter(metrics, split)
        if get("all_negatives", "loc_top1") is None:
            continue
        lines += [f"### {SPLIT_UK.get(split, split)}", "",
                  "| Тип зміни | К-сть | Є пояснення | Влучання, коли пояснення є | Випадкова деталь у тих самих описах "
                  "| Локалізація (усі описи) | Виправлення (усі описи) | Усі показані пояснення |",
                  "|---|---|---|---|---|---|---|---|"]
        for group in (*NEG_KINDS, "all_negatives"):
            row = get(group, "loc_top1")
            if row is None:
                continue
            rnd = get(group, "random_given_explained")
            lines.append(f"| {GROUP_UK[group]} | {int(row['n'])} | {_ci(get(group, 'explained'))} | "
                         f"{_ci(get(group, 'loc_given_explained'))} | {_p(rnd['value']) if rnd is not None else '—'} | "
                         f"{_ci(row)} | {_ci(get(group, 'corr_top1'))} | {_ci(get(group, 'precision_all'))} |")
        fa, extra = get("none", "false_alarm"), get("all_negatives", "extra_wrong")
        chk_pos, chk_neg = get("none", "checkable"), get("all_negatives", "checkable")
        if fa is not None:
            lines += ["", f"**Хибна тривога на правильних описах:** {_ci(fa)} (n = {int(fa['n'])}); з них через заміни "
                      f"слів {_ci(get('none', 'false_alarm_probe'))}, через детектор об'єктів {_ci(get('none', 'false_alarm_yolo'))}."]
        if extra is not None:
            lines.append(f"Зайвих пояснень (не на зміненому слові) на один пояснений змінений опис у середньому "
                         f"{_num(extra['value'])}.")
        if chk_pos is not None:
            lines.append(f"Хоча б одну деталь, яку програма вміє перевірити (колір, кількість, предмет, дію зі свого "
                         f"словника), мають {_p(chk_pos['value'])} правильних описів"
                         + (f" і {_p(chk_neg['value'])} змінених" if chk_neg is not None else "")
                         + (": решту описів пояснення «що не так» перевірити не може." if chk_pos["value"] < 1 else "."))
        if split in outcomes and not outcomes[split].empty:
            lines += ["", "**Два шляхи як ознака надійності пояснення.** " + reliability_text(outcomes[split], meta.get("net_b", "—"))]
        uf, ua = get("unsure", "unsure_first_loc"), get("unsure", "unsure_any_loc")
        if uf is not None:
            lines += ["", f"**«Не впевнений».** Коли модуль рішення каже «Не впевнений» на зміненому описі (n = {int(uf['n'])}), "
                      f"перший пункт пояснення «Чому не впевнений» вказує на змінене слово у {_ci(uf)} випадків, а змінене "
                      f"слово є серед пунктів у {_ci(ua)}."]
        tl, tu, te = get("translation_trap", "trap_located"), get("translation_trap", "trap_unsure"), \
            get("translation_trap", "trap_end_to_end")
        if tl is not None:
            text = (f"**Пастки перекладу.** Пояснення «Переклад» називає слово-пастку у {_ci(tl)} випадків (n = {int(tl['n'])}), "
                    "але це перевірка за побудовою: пастки відібрано тим самим правилом, яким пояснення шукає такі слова, "
                    "і сайт будує це пояснення лише для вердикту «Не впевнений».")
            if tu is not None and te is not None:
                text += (f" Модуль рішення каже «Не впевнений» на {_ci(tu)} пасток, тож користувач справді бачить назване "
                         f"слово-пастку лише у {_ci(te)} випадків.")
            lines += ["", text]
        lines.append("")
    if latency:
        w, wo, part = latency.get("with", {}), latency.get("without", {}), latency.get("explain_part", {})
        over = latency.get("overhead", {})
        lines += [f"**Швидкість** ({latency.get('device')}, {w.get('n', 0)} описів, кожен перевірено без пояснення "
                  "і з ним, порожній кеш перекладів — найгірший випадок): уся перевірка з поясненням — медіана "
                  f"{w.get('median', 0):.0f} мс, 90-й перцентиль {w.get('p90', 0):.0f} мс (без пояснення — "
                  f"{wo.get('median', 0):.0f} і {wo.get('p90', 0):.0f} мс). Пояснення додає в медіані "
                  f"{over.get('median', 0):.0f} мс (90-й перцентиль {over.get('p90', 0):.0f} мс); самі кроки пояснення — "
                  f"медіана {part.get('median', 0):.0f} мс." + (f" {meta['latency_note']}" if meta.get("latency_note") else ""), ""]
    if examples:
        lines += [f"**Приклади з тесту {SPLIT_UK.get(TEST_SPLIT, TEST_SPLIT)}** (перше пояснення системи):", ""]
        for ex in examples:
            mark = "✓" if ex["ok"] else "✗"
            lines.append(f"- {mark} *{ex['neg_type_uk']}*: «{ex['text']}» (було: «{ex['changed_from']}») → {ex['message']}")
        lines.append("")
    lines += ["**Висновок.** " + meta["conclusion"], "", SECTION_END, ""]
    return "\n".join(lines)


def conclusion_uk(metrics: pd.DataFrame, params: dict, train_info: str = "", splits=TEST_SPLITS) -> str:
    parts = []
    for split in splits:
        get = _getter(metrics, split)
        loc, fa = get("all_negatives", "loc_top1"), get("none", "false_alarm")
        expl, prec = get("all_negatives", "explained"), get("all_negatives", "loc_given_explained")
        rnd, shown = get("all_negatives", "random_given_explained"), get("all_negatives", "precision_all")
        if loc is None or prec is None:
            continue
        text = (f"{SPLIT_UK.get(split, split)}: пояснення «що не так» з'являється для {_p(expl['value'])} змінених описів, "
                f"і тоді перше з них у {_p(prec['value'])} випадків (95 % ДІ {_p(prec['ci_low'])}–{_p(prec['ci_high'])}) "
                f"вказує саме на змінене слово (випадкова деталь тих самих описів — {_p(rnd['value']) if rnd is not None else '—'}); "
                f"з усіх показаних пояснень на змінене слово вказують {_p(shown['value']) if shown is not None else '—'}. "
                f"Загалом по всіх змінених описах перше пояснення влучає в {_p(loc['value'])} (ДІ {_p(loc['ci_low'])}–"
                f"{_p(loc['ci_high'])})")
        by_type = [(g, get(g, "loc_top1")) for g in NEG_KINDS]
        by_type = [(g, r) for g, r in by_type if r is not None]
        if by_type:
            best = max(by_type, key=lambda x: x[1]["value"])
            worst = min(by_type, key=lambda x: x[1]["value"])
            text += (f"; найкраще знаходиться {GROUP_UK[best[0]]} ({_p(best[1]['value'])}), найгірше — "
                     f"{GROUP_UK[worst[0]]} ({_p(worst[1]['value'])})")
        if fa is not None:
            text += f". Хибна тривога на правильних описах — {_p(fa['value'])} (ціль на калібруванні — 10 %)"
        parts.append(text + ".")
    margins = params.get("margins") or {}
    finite = {k: v for k, v in margins.items() if v is not None and math.isfinite(v)}
    if finite:
        top = max(finite, key=finite.get)
        kind_gen = {"color": "кольору", "number": "кількості", "object": "об'єкта", "action": "дії"}
        parts.append(f"Найвищий поріг на калібрувальних даних — для {kind_gen.get(top, top)} ({_num(finite[top])} логіта).")
    parts.append("Обмеження: змінені описи зроблено тим самим словником замін, яким користується пояснення, тож це "
                 f"перевірка в «знайомих» умовах; шлях A навчено {train_info or 'на частині даних'}, тому після "
                 "повного навчання числа варто перерахувати тією самою командою (параметри підберуться заново на decision і val).")
    return " ".join(parts) if parts else "Даних для висновку замало."


def write_section(path: Path, section: str) -> None:
    text = path.read_text(encoding="utf-8") if path.exists() else "# Пояснення результатів перевірки\n\n"
    if SECTION_BEGIN in text and SECTION_END in text:
        head, rest = text.split(SECTION_BEGIN, 1)
        _, tail = rest.split(SECTION_END, 1)
        text = head + section.rstrip("\n") + tail
    else:
        text = text.rstrip("\n") + "\n\n" + section
    path.write_text(text, encoding="utf-8")


def pick_examples(outcomes: pd.DataFrame, rows: pd.DataFrame, k_per_type: int = 1) -> list[dict]:
    out = []
    merged = outcomes.merge(rows[["pair_id", "changed_from"]], on="pair_id")
    for t in NEG_KINDS:
        part = merged[(merged["neg_type"] == t) & merged["explained"]]
        for ok in (True, False):
            sub = (part[part["corr_top1"].fillna(False).astype(bool)] if ok
                   else part[~part["loc_top1"].fillna(False).astype(bool)])
            for r in sub.head(k_per_type if ok else (1 if t in ("color", "object") else 0)).itertuples():
                out.append({"neg_type_uk": GROUP_UK.get(t, t), "text": r.text, "changed_from": r.changed_from,
                            "message": r.top_message, "ok": bool(ok)})
    return out


def _metric_rows(split: str, group: str, metric: str, values, n_boot: int) -> dict:
    mean, low, high = bootstrap_ci(values, n_boot=n_boot)
    return {"split": split, "group": group, "group_uk": GROUP_UK.get(group, group), "metric": metric,
            "metric_uk": METRIC_UK[metric], "value": mean, "ci_low": low, "ci_high": high, "n": len(values)}


def seed_translations(translator, pairs: pd.DataFrame) -> int:
    """The dataset translations of the descriptions (same NLLB settings) go into the explanation cache."""
    from semconsist.pipeline import normalize_text

    if "text_en" not in pairs.columns:
        return 0
    added = 0
    for uk, en in zip(pairs["text_uk"], pairs["text_en"]):
        uk = normalize_text(uk)
        if isinstance(en, str) and en and uk not in translator.cache:
            translator.cache[uk] = en
            added += 1
    return added


# ------------------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Оцінювання пояснень «що саме не так» на змінених описах.")
    parser.add_argument("--limit", type=int, default=600, help="скільки змінених описів узяти з кожної тестової частини")
    parser.add_argument("--pos-limit", type=int, default=None, help="скільки правильних описів (типово = --limit)")
    parser.add_argument("--test-splits", nargs="+", default=list(TEST_SPLITS), help="тестові частини")
    parser.add_argument("--sampling", choices=("natural", "equal"), default="natural",
                        help="природна пропорція типів змін (типово) або порівну за типами")
    parser.add_argument("--calib-limit", type=int, default=None, help="обмеження калібрувальних описів кожного виду")
    parser.add_argument("--fa-target", type=float, default=0.10)
    parser.add_argument("--trap-limit", type=int, default=1000)
    parser.add_argument("--latency", type=int, default=0, help="виміряти швидкість на N реальних перевірках")
    parser.add_argument("--latency-note", default="", help="примітка до вимірювання швидкості (умови, навантаження)")
    parser.add_argument("--latency-only", action="store_true",
                        help="лише виміряти швидкість (пороги беруться з outputs/checkpoints/explain_params.json)")
    parser.add_argument("--no-b", action="store_true", help="без перевірки шляхом B")
    parser.add_argument("--no-yolo", action="store_true")
    parser.add_argument("--no-save-params", action="store_true")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--device", default=None)
    parser.add_argument("--pairs", type=Path, default=config.PAIRS_PATH, help="таблиця пар (типово data/processed/pairs.parquet)")
    parser.add_argument("--scored", type=Path, default=SCORED_PATH,
                        help="бали шляхів для вердиктів модуля рішення (типово outputs/results/scored_pairs.parquet)")
    parser.add_argument("--checkpoint-dir", type=Path, default=config.CHECKPOINTS,
                        help="тека з path_A, path_B і decision.joblib (типово outputs/checkpoints)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config.enable_offline_mode()
    t_start = time.perf_counter()

    from semconsist.explain import PARAMS_PATH, save_params
    from semconsist.scoring import PathModel
    from semconsist.translate import Translator

    pairs = pd.read_parquet(args.pairs)
    if args.latency_only:
        from semconsist.explain import load_params

        meta_a = json.loads((args.checkpoint_dir / "path_A" / "meta.json").read_text())
        params = load_params("trained" if meta_a.get("complete") else "zero-shot", PARAMS_PATH, meta_a.get("signature"))
        latency = measure_latency(pairs, args.latency or 20, args.seed, args.checkpoint_dir, params)
        print(json.dumps({"latency": latency, "params_source": params.get("source", "default")}, indent=1))
        return
    splits = [s for s in args.test_splits if (pairs["split"] == s).any()]
    calib = select_rows(pairs, CALIB_SPLITS, args.calib_limit, args.calib_limit, args.seed)
    tests = {s: select_rows(pairs, (s,), args.limit, args.pos_limit or args.limit, args.seed, args.sampling)
             for s in splits}
    log.info("Calibration rows: %d, test rows: %s", len(calib), {s: len(t) for s, t in tests.items()})

    device = args.device or config.get_device()
    path_a = PathModel.load("A", args.checkpoint_dir / "path_A", device=device)
    path_b = None if args.no_b else PathModel.load("B", args.checkpoint_dir / "path_B", device=device)
    mode_a, mode_b = path_a.mode, (path_b.mode if path_b else "—")
    net_b = config.PATH_B_BACKBONE_UK.get(path_b.backbone, path_b.backbone) if path_b else "—"
    label_b = f"{mode_b} ({net_b})" if path_b is not None else mode_b
    n_img, epochs = path_a.meta.get("n_train_images"), (path_a.meta.get("train_config") or {}).get("epochs")
    train_info = (f"на {n_img} фото за {epochs} епох{'и' if epochs in (2, 3, 4) else ('у' if epochs == 1 else '')}"
                  if n_img and epochs else "")
    ckpt_meta = {"checkpoint": path_a.meta.get("checkpoint_dir"), "signature": path_a.meta.get("signature"),
                 "n_train_images": path_a.meta.get("n_train_images"),
                 "epochs": (path_a.meta.get("train_config") or {}).get("epochs")}
    every = pd.concat([calib, *tests.values()])
    images = {str(i): p for i, p in zip(every["image_id"], every["image_path"])}
    # Feature stores are per backbone (A.pt = SigLIP 2, B.pt = CLIP): a SigLIP 2 path B reads A.pt.
    feats_a = image_features(path_a, path_a.feature_key, images)
    feats_b = (feats_a if path_b is not None and path_b.feature_key == path_a.feature_key
               else image_features(path_b, path_b.feature_key, images) if path_b else {})
    instances = {} if args.no_yolo else detect_all(images)

    t0 = time.perf_counter()
    probed_calib = probe_rows(calib, path_a, feats_a)
    probed_test = {s: probe_rows(t, path_a, feats_a) for s, t in tests.items()}
    log.info("Probed %d descriptions in %.1fs", len(every), time.perf_counter() - t0)

    translator = Translator(device=device, cache_path=TRANSLATIONS_CACHE) if path_b else None
    b = None
    if path_b is not None:
        log.info("Seeded %d dataset translations", seed_translations(translator, every))
        b = PathB(path_b, feats_b, translator)
        t0 = time.perf_counter()
        b.prepare(calib, probed_calib)
        for s, t in tests.items():
            b.prepare(t, probed_test[s])
        translator.save_cache()
        log.info("Path B prepared in %.1fs", time.perf_counter() - t0)

    params = calibrate(calib, probed_calib, instances, args.fa_target, b)
    calib_results = run_explainer(calib, probed_calib, instances, {**params, "precision": {}}, b)
    params["precision"] = precision_table(calib, probed_calib, calib_results)
    scored = pd.read_parquet(args.scored) if args.scored.exists() else None
    if scored is not None and "mt_logprob" in scored.columns:
        mt = scored.loc[scored["split"] == "decision", "mt_logprob"].dropna()
        if len(mt):
            params["mt_low"] = float(np.quantile(mt, 0.10))
    log.info("Calibrated: margins %s, b_reject %s, b_margin %s (calibration FA %.3f)", params["margins"],
             params.get("b_reject"), params.get("b_margin"), params["calibration"]["fa_calib"])

    metrics, outcomes_by_split, all_outcomes = [], {}, []
    pair_ids = set(every["pair_id"]) | set(pairs.loc[pairs["neg_type"] == "translation_trap", "pair_id"])
    verdicts = decision_verdicts(pair_ids, args.checkpoint_dir, args.scored)
    for s, t in tests.items():
        results = run_explainer(t, probed_test[s], instances, params, b)
        outcomes = pd.DataFrame([row_outcome(r, item, res) for r, item, res in zip(t.itertuples(), probed_test[s], results)])
        outcomes_by_split[s] = outcomes
        all_outcomes.append(outcomes)
        metrics += summarize(outcomes, s, args.n_boot)
        if b is not None and verdicts:
            unsure = evaluate_unsure(t, probed_test[s], instances, params, b, verdicts)
            if unsure:
                metrics.append(_metric_rows(s, "unsure", "unsure_first_loc", [float(u["first"]) for u in unsure], args.n_boot))
                metrics.append(_metric_rows(s, "unsure", "unsure_any_loc", [float(u["any"]) for u in unsure], args.n_boot))
        if translator is not None and args.trap_limit:
            traps = evaluate_traps(pairs, s, translator, args.trap_limit, args.seed, verdicts)
            for metric, values in traps.items():
                if values:
                    metrics.append(_metric_rows(s, "translation_trap", metric, values, args.n_boot))
    # The same metrics on the calibration splits (optimistic by construction; shown for comparison only).
    calib_outcomes = pd.DataFrame([row_outcome(r, item, res)
                                   for r, item, res in zip(calib.itertuples(), probed_calib, calib_results)])
    metrics += summarize(calib_outcomes, "calibration", args.n_boot)
    if translator is not None:
        translator.save_cache()
    metrics_df = pd.DataFrame(metrics)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(METRICS_PATH, index=False)
    pd.concat(all_outcomes, ignore_index=True).to_csv(config.RESULTS / "explain_test_rows.csv", index=False)

    latency = None
    if args.latency:
        import gc

        import torch

        del path_a, path_b, translator, feats_a, feats_b, b
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        latency = measure_latency(pairs, args.latency, args.seed, args.checkpoint_dir, params)
    meta = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "mode_a": mode_a, "mode_b": label_b, "net_b": net_b,
            "test_splits": list(tests), "sampling": args.sampling,
            "n_test": {s: (int(t["neg_type"].isin(NEG_KINDS).sum()), int((t["neg_type"] == "none").sum()))
                       for s, t in tests.items()},
            "n_boot": args.n_boot, "conclusion": conclusion_uk(metrics_df, params, train_info, list(tests)),
            "latency_note": args.latency_note}
    main_split = TEST_SPLIT if TEST_SPLIT in tests else next(iter(tests))
    write_section(SUMMARY_PATH, render_section(metrics_df, params, meta,
                                               pick_examples(outcomes_by_split[main_split], tests[main_split]),
                                               latency, outcomes_by_split))

    if not args.no_save_params:
        stored = {k: v for k, v in params.items()
                  if k in ("margins", "yolo", "confirm_margin", "b_margin", "b_reject", "precision", "mt_low")}
        save_params(stored, mode_a, PARAMS_PATH, meta={
            **{k: v for k, v in params["calibration"].items() if k not in ("grid", "b_grid")},
            **ckpt_meta, "date": meta["date"]})
    print(json.dumps({"margins": params["margins"], "b_reject": params.get("b_reject"), "b_margin": params.get("b_margin"),
                      "yolo": {k: params["yolo"][k] for k in
                               ("enabled", "miss_conf", "count_singular", "count_more_extra", "count_low_conf", "person_more")},
                      "calibration": {k: v for k, v in params["calibration"].items() if k != "grid"},
                      "precision": params.get("precision"), "mt_low": params.get("mt_low"), "latency": latency,
                      "seconds": round(time.perf_counter() - t_start, 1)}, ensure_ascii=False, indent=1, default=str))
    test_metrics = metrics_df[metrics_df["split"].isin(list(tests))]
    print(test_metrics[["split", "group", "metric", "value", "ci_low", "ci_high", "n"]].to_string(index=False))


if __name__ == "__main__":
    main()
