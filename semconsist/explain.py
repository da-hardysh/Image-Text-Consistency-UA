"""Concrete explanations: which word of the description does not fit the image and what fits instead.

The verdict says *whether* a description matches the image; this module says *what exactly* is wrong
("Що саме не так"), why the system is not sure ("Чому не впевнений") or what was confirmed.

Word-level counterfactual probing (path A)
    The editable details of every sentence - colours, quantities, swappable nouns (people, animals,
    vehicles, clothing, things, places) and contrasting verbs - are found with
    :func:`semconsist.data.negatives.counterfactual_slots`. Every alternative is the whole sentence with
    one detail replaced and inflected into the same grammatical form ("у червоній сорочці" ->
    "у синій сорочці"). Path A scores the original and all alternatives in one batch (the image is encoded
    once by the caller). A detail is reported when its best alternative beats the original by more than
    a margin on the logit scale. The margins are calibrated on the decision/val splits so that correct
    descriptions rarely raise a false alarm (``scripts/eval_explanations.py``); never on test data.

Path B confirmation
    Every finding of a probe is translated and scored by path B. If path B also prefers the alternative by
    more than ``b_margin`` (logits), the evidence is "both"; a smaller positive gain is only noted
    ("b_weak"); if the translation of the alternative equals the translation of the description, path B
    cannot see the difference at all ("same_translation"). A finding that path B rejects (it prefers the
    description: "b_prefers_original") is dropped when ``b_reject`` is "drop" (kept in ``unconfirmed``).
    ``b_margin`` and ``b_reject`` are chosen on the decision/val splits like the margins.

Shown percentage
    A mismatch finding shows how often findings of its kind and evidence pointed at the really changed word
    on the calibration splits (``precision``, calibrated); the logit gain itself is only used for ordering.

Objects (YOLO11n)
    Counts of COCO objects are compared with the numerals of the description ("двоє собак", 3 dogs found);
    a mentioned object that the detector cannot find even at a low confidence is reported only for classes
    it detects reliably.

"Unsure"
    For the verdict "unsure" the module points at the word or clause where path A and path B disagree
    most, and at words whose Ukrainian distinction disappears in English (синій / блакитний -> "blue"),
    showing that both words get the same translation.

Every finding is a dict with ``kind`` (color, number, object, action, count, missing_object,
translation, clause), ``word_uk``, ``suggestion_uk``, ``message_uk``, ``confidence``, ``evidence``
(A, B, both, yolo) and the character span of the word in the description (``char_start``, ``char_end``).
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from semconsist import config

log = logging.getLogger(__name__)

PROBE_KINDS = ("color", "number", "object", "action")
FINDING_KINDS = ("color", "number", "object", "action", "count", "missing_object", "translation", "clause")
WORD_KINDS = PROBE_KINDS + ("count", "missing_object")  # findings that point at one detail of the text
PARAMS_PATH = config.CHECKPOINTS / "explain_params.json"

ScoreFn = Callable[[Sequence[str]], np.ndarray]
TranslateFn = Callable[[Sequence[str]], list[str]]

DEFAULT_PARAMS: dict = {
    # Logit gain the best alternative needs over the original before a detail is reported.
    # Replaced by the values calibrated on the decision/val splits (explain_params.json) when available.
    "margins": {"color": 1.5, "number": 1.5, "object": 1.5, "action": 1.5},
    # A detail counts as confirmed when the original beats every alternative by this logit gain.
    "confirm_margin": 1.0,
    "max_alternatives": 10,      # per slot, in the order of the vocabulary
    "max_texts": 160,            # per check: bounds the latency of the path A batch
    "max_findings": 4,
    "b_confirm_top": 8,          # findings re-checked by path B (each costs one translation); >= max_findings
    "b_margin": 0.5,             # path B gain (logits) a finding needs for the evidence "both"
    "b_reject": "drop",          # findings path B rejects: "drop" (not shown) or "keep" (shown as path A only)
    "precision": {},             # "kind|evidence" -> {"value", "n"}: share of such findings that hit (calibrated)
    "precision_min_n": 20,       # fewer calibration findings: no percentage is shown
    "b_unsure_top": 3,           # slots compared by both paths for the verdict "unsure"
    "clause_gap": 0.25,          # |pA - pB| of a clause worth reporting for "unsure"
    "word_gap": 2.0,             # |gain A - gain B| (logits) of a word worth reporting for "unsure"
    "max_suggested_count": 4,    # larger counts are not offered as a correction (path A prefers big numbers)
    "yolo": {
        "miss_conf": 0.10,       # a mentioned class with no box above this is "not found"
        "count_low_conf": 0.25,  # boxes counted when the description says "more" than found
        "count_high_conf": 0.60, # boxes counted when the detector finds "more" than described
        "count_more_extra": 1,   # how many extra objects make "more" worth reporting (people: +1)
        "suggest_conf": 0.50,    # a detected, unmentioned class of the same group offered instead
        "count_singular": True,  # also compare a plain singular ("собака") with the count (not for people)
        "person_more": True,     # report "more people than described" (crowds in the background...)
        "enabled": True,
        "reliable": ["person", "dog", "cat", "horse", "sheep", "cow", "elephant", "bear", "zebra",
                     "giraffe", "car", "bus", "train", "motorcycle", "bicycle", "airplane"],
    },
}

KIND_LABELS_UK = {
    "color": "Колір", "number": "Кількість", "object": "Предмет", "action": "Дія",
    "count": "Кількість", "missing_object": "Об'єкт", "translation": "Переклад", "clause": "Частина опису",
}
# Object slots get the name of their semantic group ("Хто на фото" reads better than "Предмет" for people).
OBJECT_GROUP_LABELS_UK = {
    "people": "Хто на фото", "animals": "Тварина", "vehicles": "Транспорт", "clothing": "Одяг",
    "objects": "Предмет", "places": "Місце",
}
EVIDENCE_UK = {"A": "шлях A", "B": "шлях B", "both": "шляхи A і B", "yolo": "детектор об'єктів"}
B_NOTE_UK = {"b_prefers_original": "шлях B не погоджується", "b_weak": "шлях B погоджується слабко",
             "same_translation": "шлях B різниці не бачить (однаковий переклад)"}

# Ukrainian words whose English translation hides a distinction (shown for the verdict "unsure").
# Pairs come from the translation traps of semconsist.data.negatives; these have no partner word.
COLLAPSE_ONLY = {"рука": "hand / arm", "нога": "leg / foot", "палець": "finger / toe",
                 "годинник": "clock / watch", "дерево": "tree / wood"}
# English words to quote for the collapse pairs (the first one found in the translation is shown).
COLLAPSE_ENGLISH = {
    "синій": ("blue",), "блакитний": ("light blue", "blue"), "дівчина": ("girl", "woman"),
    "дівчинка": ("little girl", "girl"), "капелюх": ("hat", "cap"), "шапка": ("hat", "cap", "beanie"),
}

# COCO classes of the detector that a description can name: lemma -> class.
_COCO_GROUPS = {
    "animals": {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"},
    "vehicles": {"bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"},
}
_EXTRA_LEMMAS = {
    "dog": {"собачка", "цуценя", "песик"}, "cat": {"кошеня", "котик"}, "horse": {"поні", "кобила", "лоша"},
    "cow": {"теля", "бик", "корова"}, "bird": {"качка", "гуска", "курка", "голуб", "пташка", "птах"},
    "sheep": {"вівця", "баран", "ягня"}, "elephant": {"слон"}, "bear": {"ведмідь"},
}


# ------------------------------------------------------------------------------------- utilities

def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-x)))


def _pct(p: float) -> str:
    return f"{round(100 * float(p))} %"


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:] if text[:1].isupper() and text[1:2].islower() else text


def load_params(mode: str | None = None, path: Path | str | None = PARAMS_PATH,
                signature: str | None = None) -> dict:
    """Default parameters, overridden by the calibrated ones for path A in ``mode`` (trained / zero-shot).

    Margins live on the logit scale of one particular path A checkpoint: when ``signature`` (of the loaded
    checkpoint) differs from the one the parameters were calibrated on, the defaults are used instead and
    ``scripts/eval_explanations.py`` should be run again.
    """
    params = json.loads(json.dumps(DEFAULT_PARAMS))
    path = Path(path) if path is not None else None
    if path is None or not path.exists():
        return params
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("Cannot read %s: %s", path, exc)
        return params
    mode = mode or "trained"
    calibrated = (stored.get("modes") or {}).get(mode)
    if not calibrated:
        return params
    calibrated_for = ((stored.get("meta") or {}).get(mode) or {}).get("signature")
    if signature and calibrated_for and signature != calibrated_for:
        log.warning("Explanation margins in %s were calibrated for another path A checkpoint; using defaults "
                    "(run scripts/eval_explanations.py to recalibrate)", path)
        params["source"] = "default_checkpoint_changed"
        return params
    for key, value in calibrated.items():
        if isinstance(value, dict) and isinstance(params.get(key), dict):
            params[key].update(value)
        else:
            params[key] = value
    params["source"] = "calibrated"
    return params


def save_params(params: dict, mode: str, path: Path | str = PARAMS_PATH, meta: dict | None = None) -> Path:
    """Store calibrated parameters for one path-A mode (other modes in the file are kept)."""
    path = Path(path)
    stored = {}
    if path.exists():
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            stored = {}
    stored.setdefault("modes", {})[mode] = params
    if meta:
        stored.setdefault("meta", {})[mode] = meta
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(stored, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def sentence_spans(text_uk: str) -> list[tuple[str, int]]:
    """Sentences of the description with their character offsets in the normalised text."""
    from semconsist.pipeline import normalize_text, split_sentences

    text = normalize_text(text_uk)
    out, cursor = [], 0
    for sentence in split_sentences(text):
        at = text.find(sentence, cursor)
        if at < 0:
            at = cursor
        out.append((sentence, at))
        cursor = at + len(sentence)
    return out


# ------------------------------------------------------------------------------------- probing

@dataclass
class Probe:
    """Path A scores of one slot: the original sentence against each grammatical alternative."""

    slot: dict
    sentence: str
    sentence_index: int
    offset: int                   # character offset of the sentence in the description
    p_orig: float
    p_alts: np.ndarray = field(default_factory=lambda: np.empty(0))

    @property
    def gains(self) -> np.ndarray:
        """Logit gain of every alternative over the original (positive = the alternative fits better)."""
        return _logit(self.p_alts) - _logit(self.p_orig) if self.p_alts.size else np.empty(0)

    @property
    def best(self) -> int | None:
        return int(np.argmax(self.p_alts)) if self.p_alts.size else None

    @property
    def gain(self) -> float:
        """Gain of the best alternative; -inf when the slot has no alternative."""
        return float(self.gains.max()) if self.p_alts.size else float("-inf")

    @property
    def kind(self) -> str:
        return self.slot["kind"]

    @property
    def char_start(self) -> int:
        return self.offset + self.slot["char_start"]

    @property
    def char_end(self) -> int:
        return self.offset + self.slot["char_end"]

    def alternative(self, k: int | None = None) -> dict:
        return self.slot["alternatives"][self.best if k is None else k]


def probe_sentences(sentences: Iterable[tuple[str, int]], score_a: ScoreFn, kinds: Sequence[str] = PROBE_KINDS,
                    max_alternatives: int = DEFAULT_PARAMS["max_alternatives"],
                    max_texts: int = DEFAULT_PARAMS["max_texts"]) -> list[Probe]:
    """Find the slots of every sentence and score original + alternatives with path A in one batch."""
    from semconsist.data.negatives import counterfactual_slots

    pending: list[tuple[dict, str, int, int]] = []
    for n, (sentence, offset) in enumerate(sentences):
        try:
            slots = counterfactual_slots(sentence, tuple(kinds))
        except Exception as exc:  # an odd sentence must never break a check
            log.warning("Counterfactual slots failed on %r: %r", sentence, exc)
            continue
        for slot in slots:
            slot["alternatives"] = slot["alternatives"][:max_alternatives]
            pending.append((slot, sentence, n, offset))
    if not pending:
        return []
    texts = list(dict.fromkeys(s for _, s, _, _ in pending))
    for slot, *_ in pending:
        texts.extend(a["text"] for a in slot["alternatives"])
    texts = list(dict.fromkeys(texts))
    if len(texts) > max_texts:  # keep the latency bounded: drop the tail of long alternative lists
        keep = set(texts[:max_texts])
        for slot, *_ in pending:
            slot["alternatives"] = [a for a in slot["alternatives"] if a["text"] in keep]
        texts = texts[:max_texts]
    scores = dict(zip(texts, np.asarray(score_a(texts), dtype=float).reshape(-1)))
    return [Probe(slot, sentence, n, offset, float(scores[sentence]),
                  np.array([scores[a["text"]] for a in slot["alternatives"]], dtype=float))
            for slot, sentence, n, offset in pending]


# ------------------------------------------------------------------------------------- messages

def _object_group(lemma: str) -> str | None:
    from semconsist.data.negatives import OBJECT_GROUPS

    for group, swaps in OBJECT_GROUPS.items():
        if lemma in swaps or any(lemma in targets for targets in swaps.values()):
            return group
    return None


def kind_label(kind: str, lemma: str | None = None) -> str:
    if kind == "object" and lemma:
        return OBJECT_GROUP_LABELS_UK.get(_object_group(lemma) or "", KIND_LABELS_UK["object"])
    return KIND_LABELS_UK.get(kind, kind)


def _hidden_count(alt: dict, params: dict | None = None) -> bool:
    """A count above ``max_suggested_count`` is not offered as a correction: path A systematically prefers large
    numbers ("п'ятеро котів" for one cat), so only "the number differs" is reported."""
    limit = (params or {}).get("max_suggested_count", DEFAULT_PARAMS["max_suggested_count"])
    count = alt.get("count")
    return isinstance(count, int) and count > limit


def _probe_message(probe: Probe, params: dict | None = None) -> tuple[str, str | None, str]:
    """(word in the description, suggestion or None, message) for a probe whose best alternative wins."""
    slot, alt = probe.slot, probe.alternative()
    kind = slot["kind"]
    said = slot["context"]
    if kind == "color":
        instead = alt.get("display") or alt["replacement"]
        message = f"в описі «{_lower_first(said)}», а на фото, схоже, {instead}"
    elif kind == "object":
        instead = alt["lemma"]
        message = f"в описі «{_lower_first(said)}», а на фото, схоже, {instead}"
    elif kind == "number" and _hidden_count(alt, params):
        instead = None
        message = f"в описі «{_lower_first(said)}», але кількість на фото, схоже, інша"
    else:  # number / action: the inflected form reads best in quotes
        instead = alt["replacement"]
        message = f"в описі «{_lower_first(said)}», а на фото, схоже, «{instead}»"
    label = kind_label(kind, slot.get("lemma"))
    return said, instead, f"{label}: {message}."


def _confirmed_message(probe: Probe) -> str:
    slot = probe.slot
    others = [a.get("display") or a["replacement"] for a in slot["alternatives"]]
    if slot["kind"] == "color":
        names = [a["lemma"] for a in slot["alternatives"]][:3]
        tail = f" (інші кольори — {', '.join(names)}{' тощо' if len(slot['alternatives']) > 3 else ''} — підходять гірше)"
    elif slot["kind"] == "number":
        tail = " (інша кількість підходить гірше)"
    else:
        tail = f" (варіанти «{'», «'.join(others[:2])}» підходять гірше)" if others else ""
    return f"{kind_label(slot['kind'], slot.get('lemma'))}: «{_lower_first(slot['context'])}» підтверджено{tail}."


# ------------------------------------------------------------------------------------- findings

def _probe_finding(probe: Probe, params: dict | None = None) -> dict:
    confidence = _sigmoid(probe.gain)  # orders the findings; the page shows the calibrated precision instead
    word, suggestion, message = _probe_message(probe, params)
    alt = probe.alternative()
    hidden = probe.kind == "number" and _hidden_count(alt, params)
    return {
        "kind": probe.kind, "word_uk": probe.slot["span"], "context_uk": word, "suggestion_uk": suggestion,
        "message_uk": message, "confidence": round(confidence, 4), "evidence": "A", "status": "mismatch",
        "char_start": probe.char_start, "char_end": probe.char_end, "sentence_index": probe.sentence_index,
        "suggested_text_uk": alt["text"], "suggestion_lemma": None if hidden else alt.get("lemma"),
        "suggestion_count": None if hidden else alt.get("count"),
        "p_a_orig": round(probe.p_orig, 4), "p_a_alt": round(float(probe.p_alts[probe.best]), 4),
        "gain_a": round(probe.gain, 4), "lemma": probe.slot.get("lemma"),
    }


def _overlaps(a: dict, b: dict) -> bool:
    return a["char_start"] < b["char_end"] and b["char_start"] < a["char_end"]


def _dedupe(findings: list[dict]) -> list[dict]:
    """Keep the strongest finding for every stretch of text (one word may be probed as number and object)."""
    out: list[dict] = []
    for f in sorted(findings, key=lambda f: -f["confidence"]):
        if not any(_overlaps(f, g) for g in out if g["kind"] in WORD_KINDS and f["kind"] in WORD_KINDS):
            out.append(f)
    return out


def probe_findings(probes: Sequence[Probe], params: dict) -> list[dict]:
    """Findings of the probes whose best alternative beats the original by the margin of their kind."""
    margins = params.get("margins") or DEFAULT_PARAMS["margins"]
    hits = [p for p in probes if p.p_alts.size and p.gain > margins.get(p.kind, math.inf)]
    return _dedupe([_probe_finding(p, params) for p in hits])


def confirmed_details(probes: Sequence[Probe], params: dict, limit: int = 4) -> list[dict]:
    """Details where the description beats every alternative clearly (shown as "Що підтверджено")."""
    margin = params.get("confirm_margin", DEFAULT_PARAMS["confirm_margin"])
    out = []
    for p in sorted(probes, key=lambda p: p.gain):
        if not p.p_alts.size or p.gain > -margin:
            continue
        out.append({"kind": p.kind, "word_uk": p.slot["span"], "message_uk": _confirmed_message(p),
                    "confidence": round(1 - _sigmoid(p.gain), 4), "evidence": "A", "status": "confirmed",
                    "char_start": p.char_start, "char_end": p.char_end})
    return _dedupe(out)[:limit]


def confirm_with_b(findings: list[dict], sentences: Sequence[tuple[str, int]], score_b: ScoreFn,
                   translate: TranslateFn, top: int = DEFAULT_PARAMS["b_confirm_top"],
                   b_margin: float = 0.0) -> None:
    """Re-check the strongest ``top`` findings with path B (translation + SigLIP 2 or CLIP), in place.

    evidence becomes "both" when path B also prefers the alternative by more than ``b_margin`` logits.
    ``b_note`` records why it does not: "same_translation" (the two sentences get one English translation),
    "b_weak" (path B prefers the alternative only slightly) or "b_prefers_original".
    """
    todo = [f for f in findings if f["kind"] in PROBE_KINDS][:top]
    if not todo:
        return
    originals = [sentences[f["sentence_index"]][0] for f in todo]
    texts = list(dict.fromkeys(originals + [f["suggested_text_uk"] for f in todo]))
    english = dict(zip(texts, translate(texts)))
    en_texts = list(dict.fromkeys(english.values()))
    p_b = dict(zip(en_texts, np.asarray(score_b(en_texts), dtype=float).reshape(-1)))
    for f, orig in zip(todo, originals):
        en_orig, en_alt = english[orig], english[f["suggested_text_uk"]]
        f["text_en_orig"], f["text_en_alt"] = en_orig, en_alt
        f["p_b_orig"], f["p_b_alt"] = round(float(p_b[en_orig]), 4), round(float(p_b[en_alt]), 4)
        if en_orig.strip().lower() == en_alt.strip().lower():
            f["b_note"] = "same_translation"
            continue
        gain_b = float(_logit(p_b[en_alt]) - _logit(p_b[en_orig]))
        f["gain_b"] = round(gain_b, 4)
        if gain_b > b_margin:
            f["evidence"] = "both"
        else:
            f["b_note"] = "b_weak" if gain_b > 0 else "b_prefers_original"


# ------------------------------------------------------------------------------------- objects (YOLO)

def detect_instances(image, conf: float = 0.05, device: str = "cpu") -> list[tuple[str, float]]:
    """Every YOLO11n box above ``conf`` as (COCO class, confidence); [] when the detector is unavailable."""
    from semconsist import detect

    model = detect.load_detector()
    if model is None:
        return []
    try:
        with detect._model_lock:  # ultralytics predictors are not thread-safe
            result = model.predict(image.convert("RGB"), conf=conf, device=device, verbose=False)[0]
    except Exception as exc:
        log.warning("Object detection failed: %s", exc)
        return []
    names = result.names
    return [(names[int(c)], float(s)) for c, s in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist())]


def objects_from_instances(instances: Iterable[tuple[str, float]], conf: float = 0.35) -> list[dict]:
    """The same per-class summary as :func:`semconsist.detect.detect_objects` (boxes above ``conf``)."""
    from semconsist.detect import COCO_UK

    found: dict[str, dict] = {}
    for label, score in instances:
        if score < conf:
            continue
        item = found.setdefault(label, {"label_en": label, "label_uk": COCO_UK.get(label, label),
                                        "count": 0, "conf": 0.0})
        item["count"] += 1
        item["conf"] = round(max(item["conf"], float(score)), 3)
    return sorted(found.values(), key=lambda d: (-d["count"], -d["conf"]))


def _lemma_classes() -> dict[str, str]:
    from semconsist.data.negatives import ANIMALS, OBJECT_GROUPS
    from semconsist.detect import COCO_UK, mention_lemmas

    out: dict[str, str] = {}
    for label in COCO_UK:
        for lemma in mention_lemmas(label):
            out.setdefault(lemma, label)
    for label, lemmas in _EXTRA_LEMMAS.items():
        for lemma in lemmas:
            out.setdefault(lemma, label)
    people = OBJECT_GROUPS["people"]
    for lemma in {*people, *(t for ts in people.values() for t in ts)}:
        out.setdefault(lemma, "person")
    for lemma in ANIMALS:  # animals the detector does not know (мавпа, лев...) must not count as persons
        out.setdefault(lemma, "")
    return {k: v for k, v in out.items() if v}


_LEMMA_CLASS: dict[str, str] | None = None


def lemma_class(lemma: str) -> str | None:
    """COCO class named by a Ukrainian noun lemma ("цуценя" -> "dog"), or None."""
    global _LEMMA_CLASS
    if _LEMMA_CLASS is None:
        _LEMMA_CLASS = _lemma_classes()
    return _LEMMA_CLASS.get(lemma)


def _same_group(label: str) -> set[str]:
    return next((g for g in _COCO_GROUPS.values() if label in g), set()) - {label}


_NEGATING = {"без", "немає", "нема", "ні"}


@lru_cache(maxsize=4096)
def _noun_mentions_cached(sentence: str) -> tuple[dict, ...]:
    from semconsist.data.negatives import noun_mentions

    lemma_class("")  # builds the lemma -> class table
    return tuple(noun_mentions(sentence, prefer=frozenset(_LEMMA_CLASS or ())))


def _noun_mentions(sentence: str) -> list[dict]:
    return [dict(m) for m in _noun_mentions_cached(sentence)]


def yolo_findings(sentences: Sequence[tuple[str, int]], instances: Sequence[tuple[str, float]],
                  params: dict) -> tuple[list[dict], list[dict]]:
    """Count mismatches and missing objects (findings) plus matching counts (confirmations)."""
    from semconsist.data.negatives import numeral_phrase
    from semconsist.detect import COCO_UK

    cfg = {**DEFAULT_PARAMS["yolo"], **(params.get("yolo") or {})}
    reliable = set(cfg["reliable"])
    mentions: dict[str, list[dict]] = {}
    for sentence, offset in sentences:
        try:
            found = _noun_mentions(sentence)
        except Exception as exc:
            log.warning("noun_mentions failed on %r: %r", sentence, exc)
            continue
        for m in found:
            label = lemma_class(m["lemma"])
            before = sentence[:m["char_start"]].rstrip().rsplit(" ", 1)[-1].lower()
            if label and before not in _NEGATING:  # "без велосипеда" does not claim a bicycle
                mentions.setdefault(label, []).append({**m, "char_start": m["char_start"] + offset,
                                                       "char_end": m["char_end"] + offset})
    confs: dict[str, list[float]] = {}
    for label, score in instances:
        confs.setdefault(label, []).append(float(score))

    findings, confirmed = [], []
    for label, ms in mentions.items():
        scores = sorted(confs.get(label, []), reverse=True)
        best = scores[0] if scores else 0.0
        first = ms[0]
        base = {"word_uk": first["span"], "char_start": first["char_start"], "char_end": first["char_end"],
                "evidence": "yolo", "label_en": label, "lemma": first["lemma"]}
        if best < cfg["miss_conf"]:
            if label not in reliable:
                continue
            others = [o for o in _same_group(label) if o not in mentions
                      and max(confs.get(o, [0.0])) >= cfg["suggest_conf"]]
            instead = max(others, key=lambda o: max(confs[o])) if others else None
            message = (f"{KIND_LABELS_UK['missing_object']}: в описі згадано «{_lower_first(first['span'])}», "
                       "але детектор об'єктів цього на фото не знайшов")
            message += f"; натомість знайдено: {COCO_UK.get(instead, instead)}." if instead else "."
            findings.append({**base, "kind": "missing_object", "status": "mismatch",
                             "suggestion_uk": COCO_UK.get(instead, instead) if instead else None,
                             "suggestion_lemma": COCO_UK.get(instead) if instead else None,
                             "suggestion_label_en": instead,
                             "confidence": round(1.0 - best, 4), "message_uk": message})
            continue
        if len(ms) != 1 or not isinstance(first["count"], int):
            continue  # "двоє чоловіків і жінка": several mentions of one class - no single count to compare
        stated = first["count"]
        low = sum(s >= cfg["count_low_conf"] for s in scores)
        high = sum(s >= cfg["count_high_conf"] for s in scores)
        # People in the background are common ("Чоловік у синій сорочці ..." in a crowd): for them
        # "more than described" needs one extra person and never applies to a plain singular.
        enough_more = high >= stated + cfg["count_more_extra"] + (1 if label == "person" else 0) and (
            label != "person" or cfg.get("person_more", True))
        singular_ok = stated >= 2 or (cfg.get("count_singular", True) and label != "person")
        said = _lower_first(first["span"])
        if stated >= 2 and 1 <= low < stated:
            found_n, more = low, False
        elif enough_more and singular_ok:
            found_n, more = high, True
        else:
            if stated >= 2 and low == stated:
                confirmed.append({**base, "kind": "count", "status": "confirmed", "confidence": round(best, 4),
                                  "message_uk": f"Кількість: «{said}» — детектор теж нарахував {stated}."})
            elif stated == 1 and high >= 1:
                confirmed.append({**base, "kind": "count", "status": "confirmed", "confidence": round(best, 4),
                                  "message_uk": f"Об'єкт «{said}» детектор знайшов на фото."})
            continue
        phrase = numeral_phrase(first["lemma"], found_n) or str(found_n)
        message = (f"{KIND_LABELS_UK['count']}: в описі «{said}», а детектор об'єктів нарахував на фото "
                   f"{'лише ' if not more else ''}{found_n}.")
        findings.append({**base, "kind": "count", "status": "mismatch", "suggestion_uk": phrase,
                         "suggestion_count": found_n, "confidence": round(scores[found_n - 1], 4),
                         "message_uk": message})
    return findings, confirmed


# ------------------------------------------------------------------------------------- "unsure"

def _known_lemma(word: str, vocabulary) -> str:
    """A lemma of ``word`` that is in ``vocabulary`` (any morphological reading), else the lowercased word."""
    from semconsist.pipeline import _morph

    word = word.lower()
    morph = _morph()
    lemmas = [p.normal_form for p in morph.parse(word)] if morph is not None else []
    return next((lemma for lemma in [word, *lemmas] if lemma in vocabulary), word)


def _collapse_findings(sentences: Sequence[tuple[str, int]], text_en: str, translate: TranslateFn | None) -> list[dict]:
    """Words whose distinction English loses, with proof: both variants render the word the same way.

    The two translations are compared like the translation traps of the experiment
    (:func:`semconsist.data.build.distinction_visible`): a rephrasing of another part of the sentence does
    not count, a word that carries the distinction ("little girl" vs "girl") does.
    """
    from semconsist.data.build import distinction_visible
    from semconsist.data.negatives import collapse_partner
    from semconsist.pipeline import _WORD_RE

    out = []
    for sentence, offset in sentences:
        try:
            pairs = collapse_partner(sentence)
        except Exception as exc:
            log.warning("collapse_partner failed on %r: %r", sentence, exc)
            pairs = []
        if pairs and translate is not None:
            english = translate([sentence] + [p["text"] for p in pairs])
            same = [not distinction_visible(english[0], e, pair["word"], pair["partner"])
                    for pair, e in zip(pairs, english[1:])]
        else:
            english, same = [text_en], [None] * len(pairs)
        for pair, is_same in zip(pairs, same):
            if is_same is False:
                continue  # the translator keeps this distinction: not a reason for disagreement
            lemma = _known_lemma(pair["word"], COLLAPSE_ENGLISH)
            en_word = next((w for w in COLLAPSE_ENGLISH.get(lemma, ()) if w in english[0].lower()), None)
            shown = f"«{en_word}»" if en_word else f"«{english[0]}»"
            partner = pair["partner"]
            message = (f"{KIND_LABELS_UK['translation']}: слово «{pair['word']}» перекладено як {shown}, "
                       f"і так само перекладається «{partner}». Шлях B через переклад цієї різниці не бачить, "
                       "тому шляхи можуть розходитися.")
            out.append({"kind": "translation", "word_uk": pair["word"], "suggestion_uk": partner,
                        "message_uk": message, "confidence": 1.0 if is_same else 0.5, "evidence": "B",
                        "status": "unsure", "char_start": pair["char_start"] + offset,
                        "char_end": pair["char_end"] + offset, "text_en": english[0]})
        for m in _WORD_RE.finditer(sentence):
            lemma = _known_lemma(m.group(), COLLAPSE_ONLY)
            if lemma in COLLAPSE_ONLY:
                out.append({"kind": "translation", "word_uk": m.group(), "suggestion_uk": None,
                            "message_uk": (f"{KIND_LABELS_UK['translation']}: слово «{m.group()}» англійською може "
                                           f"означати різне ({COLLAPSE_ONLY[lemma]}), тож переклад для шляху B "
                                           "може бути неточним."),
                            "confidence": 0.5, "evidence": "B", "status": "unsure",
                            "char_start": m.start() + offset, "char_end": m.end() + offset})
    return out


def _word_disagreement(probes: Sequence[Probe], sentences: Sequence[tuple[str, int]], score_b: ScoreFn,
                       translate: TranslateFn, params: dict, findings: Sequence[dict] = ()) -> list[dict]:
    """The detail where the two paths disagree most: path A prefers the alternative, path B the original
    (or vice versa).

    Only a real preference counts: the path that prefers the alternative must beat the calibrated margin of
    the detail's kind (the same one a finding needs), and details already reported as a mismatch are skipped.
    """
    margins = params.get("margins") or DEFAULT_PARAMS["margins"]
    shown = [f for f in findings if f.get("kind") in WORD_KINDS]
    pool = [p for p in probes if p.p_alts.size
            and not any(p.char_start < f["char_end"] and f["char_start"] < p.char_end for f in shown)]
    candidates = sorted(pool, key=lambda p: -abs(p.gain))[:params["b_unsure_top"]]
    if not candidates:
        return []
    originals = [p.sentence for p in candidates]
    alts = [p.alternative()["text"] for p in candidates]
    texts = list(dict.fromkeys(originals + alts))
    english = dict(zip(texts, translate(texts)))
    en_texts = list(dict.fromkeys(english.values()))
    p_b = dict(zip(en_texts, np.asarray(score_b(en_texts), dtype=float).reshape(-1)))
    best, best_gap = None, params["word_gap"]
    for p, orig, alt in zip(candidates, originals, alts):
        if english[orig].strip().lower() == english[alt].strip().lower():
            gain_b = 0.0
        else:
            gain_b = float(_logit(p_b[english[alt]]) - _logit(p_b[english[orig]]))
        gap = abs(p.gain - gain_b)
        margin = margins.get(p.kind, math.inf)
        real = (p.gain > margin and gain_b <= 0) or (gain_b > margin and p.gain <= 0)
        if real and gap > best_gap:
            best, best_gap = (p, gain_b, english[orig], english[alt]), gap
    if best is None:
        return []
    p, gain_b, en_orig, en_alt = best
    alt = p.alternative()
    instead = alt.get("display") or alt["replacement"]
    said = _lower_first(p.slot["context"])
    if p.gain > 0:
        message = (f"Шляхи розходяться щодо «{said}»: прямий шлях (A) оцінює варіант «{instead}» вище, ніж опис, "
                   "а шлях через переклад (B) — навпаки, опис вище.")
        evidence = "A"
    else:
        message = (f"Шляхи розходяться щодо «{said}»: прямий шлях (A) оцінює опис вище, а шлях через переклад (B) — "
                   f"варіант «{instead}».")
        evidence = "B"
    if en_orig.strip().lower() == en_alt.strip().lower():
        message += " Англійський переклад обох варіантів однаковий, тож шлях B різниці не бачить."
    return [{"kind": "translation", "word_uk": p.slot["span"], "suggestion_uk": instead, "message_uk": message,
             "confidence": round(_sigmoid(best_gap / 2), 4), "evidence": evidence, "status": "unsure",
             "char_start": p.char_start, "char_end": p.char_end, "gain_a": round(p.gain, 4),
             "gain_b": round(gain_b, 4), "text_en_orig": en_orig, "text_en_alt": en_alt}]


def _clause_findings(text_uk: str, clauses: Sequence[dict], verdict: str | None, params: dict) -> list[dict]:
    """The clause with the largest |pA - pB| (unsure; without such a gap, a clause both paths reject while the
    rest fits) or the least supported clause (inconsistent)."""
    if not clauses or len(clauses) < 2:
        return []
    out = []

    def weakest_standing_out() -> dict | None:
        """The least supported clause, when both paths reject it and every other clause is clearly better."""
        c = min(clauses, key=lambda c: c["p_a"] + c["p_b"])
        others = [d for d in clauses if d is not c]
        if max(c["p_a"], c["p_b"]) < 0.5 and all(d["p_a"] + d["p_b"] > c["p_a"] + c["p_b"] + 0.2 for d in others):
            return c
        return None

    if verdict == "unsure":
        c = max(clauses, key=lambda c: abs(c["p_a"] - c["p_b"]))
        gap = abs(c["p_a"] - c["p_b"])
        weak = weakest_standing_out()
        if gap >= params["clause_gap"]:
            message = (f"{KIND_LABELS_UK['clause']}: найбільше шляхи розходяться в «{c['text_uk']}» — напряму "
                       f"{_pct(c['p_a'])}, через переклад {_pct(c['p_b'])} (переклад: «{c.get('text_en', '')}»).")
            out.append({"kind": "clause", "word_uk": c["text_uk"], "suggestion_uk": None, "message_uk": message,
                        "confidence": round(gap, 4), "evidence": "A" if c["p_a"] < c["p_b"] else "B",
                        "status": "unsure"})
        elif weak is not None:
            # A partly wrong description: one part fits, the other does not, so the overall score is middling.
            message = (f"{KIND_LABELS_UK['clause']}: обидва шляхи майже не підтверджують «{weak['text_uk']}» "
                       f"(напряму {_pct(weak['p_a'])}, через переклад {_pct(weak['p_b'])}), а решта опису підходить, "
                       "тому загальна оцінка опинилася біля межі.")
            out.append({"kind": "clause", "word_uk": weak["text_uk"], "suggestion_uk": None, "message_uk": message,
                        "confidence": round(1 - (weak["p_a"] + weak["p_b"]) / 2, 4), "evidence": "both",
                        "status": "unsure"})
    elif verdict == "inconsistent":
        c = weakest_standing_out()
        if c is not None:
            message = (f"{KIND_LABELS_UK['clause']}: найменше підтверджено «{c['text_uk']}» — напряму "
                       f"{_pct(c['p_a'])}, через переклад {_pct(c['p_b'])}.")
            out.append({"kind": "clause", "word_uk": c["text_uk"], "suggestion_uk": None, "message_uk": message,
                        "confidence": round(1 - (c["p_a"] + c["p_b"]) / 2, 4), "evidence": "both",
                        "status": "mismatch"})
    for f in out:
        at = text_uk.find(f["word_uk"])
        f["char_start"], f["char_end"] = (at, at + len(f["word_uk"])) if at >= 0 else (-1, -1)
    return out


# ------------------------------------------------------------------------------------- entry points

def translation_candidates(probes: Sequence[Probe], sentences: Sequence[tuple[str, int]], params: dict | None = None,
                           include_unsure: bool = False, max_extra: int = 8) -> list[str]:
    """Sentences path B needs for the explanation, to be translated in one NLLB batch.

    NLLB on Apple MPS takes ~0.3 s per call and little more for a few extra sentences, so the pipeline
    translates the alternatives that already passed the margin together with the description; the
    explanation then finds them in the translator's cache. With ``include_unsure`` the list also has the
    alternatives with the largest |gain| (word-level comparison of the paths) and the partner sentences of
    words that collapse in English - needed only for the verdict "unsure", so they are translated lazily.
    """
    from semconsist.data.negatives import collapse_partner

    params = {**DEFAULT_PARAMS, **(params or {})}
    # The same findings, in the same order, that confirm_with_b will re-check.
    extra = [f["suggested_text_uk"] for f in probe_findings(probes, params)][: params["b_confirm_top"]]
    max_extra = max(max_extra, params["b_confirm_top"])
    if include_unsure:
        with_alts = [p for p in probes if p.p_alts.size]
        extra += [p.alternative()["text"] for p in sorted(with_alts, key=lambda p: -abs(p.gain))[: params["b_unsure_top"]]]
    if include_unsure:
        for sentence, _ in sentences:
            try:
                extra.extend(pair["text"] for pair in collapse_partner(sentence))
            except Exception:
                pass
    extra = list(dict.fromkeys(extra))[:max_extra]
    return list(dict.fromkeys([s for s, _ in sentences] + extra))


def analyze(text_uk: str, score_a: ScoreFn, *, score_b: ScoreFn | None = None,
            translate: TranslateFn | None = None, verdict: str | None = None,
            instances: Sequence[tuple[str, float]] | None = None, clauses: Sequence[dict] | None = None,
            text_en: str = "", params: dict | None = None, kinds: Sequence[str] = PROBE_KINDS,
            probes: Sequence[Probe] | None = None) -> dict:
    """Full explanation of one check.

    ``score_a(texts_uk)`` and ``score_b(texts_en)`` return P(consistent) of the *same* image for each text
    (the caller encodes the image once); ``translate(texts_uk)`` returns English translations;
    ``instances`` are YOLO boxes (class, confidence); ``probes`` are path A probes computed earlier by
    :func:`probe_sentences` (then ``score_a`` is not called). Everything except ``score_a`` is optional.
    Returns ``{"findings", "confirmed", "unconfirmed" (findings path B rejected and the rule dropped), "n_probes",
    "n_texts", "timings_ms"}``.
    """
    from semconsist.pipeline import normalize_text

    params = {**DEFAULT_PARAMS, **(params or {})}
    text_uk = normalize_text(text_uk)
    timings: dict[str, int] = {}
    t0 = time.perf_counter()
    sentences = sentence_spans(text_uk)
    if probes is None:
        probes = probe_sentences(sentences, score_a, kinds, params["max_alternatives"], params["max_texts"])
    probes = list(probes)
    timings["probe_a"] = round(1000 * (time.perf_counter() - t0))

    findings = probe_findings(probes, params)
    confirmed = confirmed_details(probes, params)
    if instances is not None and (params.get("yolo") or {}).get("enabled", True):
        y_find, y_conf = yolo_findings(sentences, instances, params)
        findings = _dedupe(findings + y_find)
        confirmed = _dedupe(confirmed + y_conf)
    findings.sort(key=lambda f: -f["confidence"])

    t1 = time.perf_counter()
    unconfirmed: list[dict] = []
    if score_b is not None and translate is not None and findings:
        try:
            confirm_with_b(findings, sentences, score_b, translate, params["b_confirm_top"], params.get("b_margin", 0.0))
        except Exception as exc:  # path B is only a confirmation: never fail the check because of it
            log.warning("Path B confirmation failed: %r", exc)
        if params.get("b_reject", "keep") == "drop":
            unconfirmed = [f for f in findings if f.get("b_note") == "b_prefers_original"]
            findings = [f for f in findings if f.get("b_note") != "b_prefers_original"]
    timings["confirm_b"] = round(1000 * (time.perf_counter() - t1))
    attach_precision(findings, params)

    collapse: list[dict] = []
    word: list[dict] = []
    if verdict == "unsure":
        t2 = time.perf_counter()
        try:
            if translate is not None:  # one NLLB batch for everything the comparison needs (then cached)
                translate(translation_candidates(probes, sentences, params, include_unsure=True))
            collapse = _collapse_findings(sentences, text_en, translate)
            if score_b is not None and translate is not None:
                word = _word_disagreement(probes, sentences, score_b, translate, params, findings)
        except Exception as exc:
            log.warning("Unsure explanation failed: %r", exc)
        timings["unsure"] = round(1000 * (time.perf_counter() - t2))
    clause = _clause_findings(text_uk, clauses or [], verdict, params)
    # Mismatches confirmed by both paths first, then by confidence.
    findings.sort(key=lambda f: (f["evidence"] != "both", -f["confidence"]))
    findings = findings[: params["max_findings"]]
    if verdict == "unsure":
        # "Unsure": words that English merges lead (the translation path cannot see them), then details that
        # both paths agree are wrong (the likeliest reason for a middling score), then where the paths disagree.
        both = [f for f in findings if f["evidence"] == "both"]
        findings = collapse + both + word + clause + [f for f in findings if f["evidence"] != "both"]
    else:
        findings = findings + clause
    timings["total"] = round(1000 * (time.perf_counter() - t0))
    return {"findings": findings, "confirmed": confirmed, "unconfirmed": unconfirmed, "n_probes": len(probes),
            "n_texts": sum(p.p_alts.size for p in probes) + len({p.sentence for p in probes}),
            "timings_ms": timings, "params_source": params.get("source", "default")}


def precision_key(finding: dict) -> str:
    return f"{finding.get('kind')}|{finding.get('evidence')}"


def attach_precision(findings: Sequence[dict], params: dict) -> None:
    """Calibrated hit rate of every mismatch finding's (kind, evidence) as ``precision`` (in place)."""
    table = params.get("precision") or {}
    min_n = params.get("precision_min_n", DEFAULT_PARAMS["precision_min_n"])
    for f in findings:
        cell = table.get(precision_key(f))
        if f.get("kind") in WORD_KINDS and cell and cell.get("n", 0) >= min_n:
            f["precision"] = round(float(cell["value"]), 4)


def explain_mismatch(text_uk: str, score_a: ScoreFn, **kwargs) -> list[dict]:
    """Concrete findings "що саме не так" for one (image, description) pair; see :func:`analyze`."""
    return analyze(text_uk, score_a, **kwargs)["findings"]


# ------------------------------------------------------------------------------------- calibration

def calibrate_margins(pos_gains: dict[str, np.ndarray], target_fa: float = 0.10,
                      levels: Sequence[float] | None = None, floor: float = 0.0,
                      base_fires: np.ndarray | None = None) -> tuple[dict[str, float], dict]:
    """Per-kind margins from *correct* descriptions of a calibration split.

    ``pos_gains[kind][i]`` is the best logit gain over the alternatives of that kind in description i
    (-inf when it has no slot of that kind); all arrays are aligned by description. Every kind gets the
    same quantile level q of its own gain distribution (kinds differ in how many alternatives they try);
    q is the lowest level whose overall false-alarm rate (any kind fires, or ``base_fires`` - e.g. the
    object detector - is already true) stays within ``target_fa``.
    """
    kinds = list(pos_gains)
    n = len(next(iter(pos_gains.values()))) if pos_gains else 0
    if n == 0:
        return dict(DEFAULT_PARAMS["margins"]), {"q": None, "fa": None, "n": 0}
    base = np.zeros(n, dtype=bool) if base_fires is None else np.asarray(base_fires, dtype=bool)
    levels = np.linspace(0.5, 0.999, 500) if levels is None else np.asarray(levels)
    chosen = None
    for q in levels:
        margins = {}
        for k in kinds:
            g = np.asarray(pos_gains[k], dtype=float)
            g = g[np.isfinite(g)]
            margins[k] = max(floor, float(np.quantile(g, q))) if g.size else floor
        fires = base.copy()
        for k in kinds:
            fires |= np.asarray(pos_gains[k], dtype=float) > margins[k]
        fa = float(fires.mean())
        if fa <= target_fa:
            chosen = (float(q), margins, fa)
            break
    if chosen is None:  # even the strictest margins exceed the budget: switch the probes off
        margins = {k: math.inf for k in kinds}
        return margins, {"q": None, "fa": float(base.mean()), "n": n}
    q, margins, fa = chosen
    return margins, {"q": q, "fa": fa, "n": n}
