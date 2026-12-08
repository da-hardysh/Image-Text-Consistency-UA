"""End-to-end consistency check for one image and its Ukrainian description (used by the web app).

Path A scores the image against the Ukrainian text directly (SigLIP 2), Path B against its NLLB
translation (``config.PATH_B_BACKBONE``: SigLIP 2 by default, or CLIP); the decision module turns
(pA, pB) and the extra features its abstention rule needs (``DecisionModel.required_extra``, computed
with :func:`semconsist.features.compute_extra`) into a verdict. The description is also split into
clauses so that the explanation can point at the least supported part of the text.

Model files: Path B and the decision module are loaded as a matching pair -
``checkpoints/path_B`` + ``decision.joblib`` (the configuration published by ``scripts/run_all.py``) when
that checkpoint has the configured backbone, otherwise ``checkpoints/path_B_<backbone>`` +
``decision_<backbone>.joblib``; zero-shot paths use ``decision_zero_shot.joblib``.

Both paths were trained on one-sentence captions, so a description of several sentences is translated
and scored sentence by sentence, and the verdict uses the least supported sentence of each path
(a description is consistent only if all its sentences are).

Presentation: :func:`presentation_fields` adds the binary conclusion the web page shows (``verdict_binary``,
``conclusion_uk``, ``conclusion_detail_uk``) and its reliability (``reliability`` = "high" / "reduced",
``reliability_reason_uk``, ``paths_agree``; the rule is :func:`semconsist.reliability.assess`). The decision
module's own three-way ``verdict`` stays in the result unchanged. A translation trap («слово «блакитний» в
перекладі стає «blue», як і «синій»») is named only when proven: when path A rejects what path B accepts, the
check also translates the sentence with the partner word and compares the two translations (``trap_proof``).
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from semconsist import config, reliability
from semconsist.decision import AGREEMENT_GAP

log = logging.getLogger(__name__)

WEB_TRANSLATIONS_CACHE = config.DATA_PROC / "translations_webapp.parquet"
MAX_CLAUSES = 6
WARMUP_TEXT = "Сіре зображення."

# ---------------------------------------------------------------------------- text utilities

_WORD_RE = re.compile(r"[A-Za-zА-Яа-яІіЇїЄєҐґ'ʼ’-]+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+|\s*;\s*")
_ADVERSATIVE_SPLIT = re.compile(r"\s*,?\s+(?:а|але|проте|однак|зате|тоді як)\s+", re.IGNORECASE)
_SOFT_SPLIT = re.compile(r"(\s*,\s*|\s+(?:і|й|та)\s+)", re.IGNORECASE)
# "ніж" is both "knife" and "than": after a comma or a comparative ("більший, ніж ...") it is the conjunction.
_CONJ_HOMONYMS = {"ніж"}
_COMPARATIVE = re.compile(r"(?:ший|щий|ша|ща|ше|ще)$")
_RELATIVE_WORDS = {"який", "яка", "яке", "які", "якого", "якої", "якому", "яким", "якій", "яких",
                   "що", "де", "куди", "котрий", "котра", "котре", "котрі", "чий", "чия", "чиє", "чиї"}

# Lemmas whose meaning differs in Ukrainian but collapses in English (used for the explanation only).
_TRANSLATION_COLLAPSE = {
    "синій": "blue", "блакитний": "blue", "голубий": "blue",
    "рука": "hand/arm", "нога": "leg/foot", "палець": "finger/toe",
    "годинник": "clock/watch", "дерево": "tree/wood",
}


@lru_cache(maxsize=1)
def _morph():
    try:
        import pymorphy3

        return pymorphy3.MorphAnalyzer(lang="uk")
    except Exception as exc:  # dictionaries missing -> punctuation-only splitting
        log.warning("pymorphy3 (uk) unavailable: %s", exc)
        return None


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()  # \s also covers non-breaking spaces


def words(text: str) -> list[str]:
    return [w.lower().strip("'ʼ’-") for w in _WORD_RE.findall(text) if w.strip("'ʼ’-")]


def lemmas(text: str) -> set[str]:
    """All candidate lemmas of the words in ``text`` (plus the lowercased words themselves)."""
    morph = _morph()
    out: set[str] = set()
    for w in words(text):
        out.add(w)
        if morph is not None:
            out.update(p.normal_form for p in morph.parse(w))
    return out


def object_lemmas(text: str) -> set[str]:
    """Like :func:`lemmas`, but skips words used as conjunctions that coincide with object names."""
    morph = _morph()
    out: set[str] = set()
    tokens = list(_WORD_RE.finditer(text or ""))
    for n, m in enumerate(tokens):
        w = m.group().lower().strip("'ʼ’-")
        if not w:
            continue
        if w in _CONJ_HOMONYMS and n:
            prev = tokens[n - 1].group().lower()
            if "," in text[tokens[n - 1].end():m.start()] or _COMPARATIVE.search(prev) or prev in ("більш", "менш"):
                continue
        out.add(w)
        if morph is not None:
            out.update(p.normal_form for p in morph.parse(w))
    return out


_UKRAINIAN_ONLY = re.compile(r"[ІіЇїЄєҐґ'ʼ’]")


def looks_non_ukrainian(text: str) -> bool:
    """True for Cyrillic text that is most likely Russian: no letters specific to Ukrainian and most
    words of three or more letters unknown to the Ukrainian dictionary ("Кошка сидит на диване")."""
    morph = _morph()
    if morph is None or _UKRAINIAN_ONLY.search(text or ""):
        return False
    long_words = [w for w in words(text) if len(w) >= 3]
    unknown = sum(not morph.word_is_known(w) for w in long_words)
    return bool(long_words) and unknown / len(long_words) > 0.5


def split_sentences(text: str) -> list[str]:
    """Sentences of a description (split on . ! ? … and ;); at least one element for non-empty text."""
    text = normalize_text(text)
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(text) if p and p.strip(" .!?…;")]
    return parts or ([text] if text else [])


_PERSONAL_PRONOUNS = {"він": ("masc", "sing"), "вона": ("femn", "sing"), "воно": ("neut", "sing"),
                      "вони": (None, "plur")}


def _antecedent(sentence: str, gender: str | None, number: str) -> str | None:
    """First common noun in the nominative of ``sentence`` that agrees with a personal pronoun."""
    morph = _morph()
    if morph is None:
        return None
    for m in _WORD_RE.finditer(sentence):
        word = m.group().lower()
        for p in morph.parse(word):
            tag = p.tag
            if tag.POS != "NOUN" or {"Surn", "Name", "Patr"} & set(tag.grammemes) or tag.case not in ("nomn", None):
                continue
            if ("plur" if "plur" in tag else "sing") == number and (gender is None or tag.gender == gender):
                return word
    return None


def resolve_leading_pronoun(sentence: str, previous: list[str]) -> tuple[str, str | None]:
    """Replace a personal pronoun that opens a sentence by the subject it refers to.

    Every sentence is scored on its own, and "Він дивиться в камеру" alone does not say who looks;
    the nearest earlier sentence with an agreeing nominative noun supplies it ("Кіт дивиться в камеру").
    Returns the (possibly) rewritten sentence and the noun used, or None.
    """
    head, _, rest = sentence.partition(" ")
    agreement = _PERSONAL_PRONOUNS.get(head.lower())
    if agreement is None or not rest:
        return sentence, None
    for prev in reversed(previous):
        noun = _antecedent(prev, *agreement)
        if noun:
            return f"{noun[:1].upper()}{noun[1:]} {rest}", noun
    return sentence, None


def _is_clause(text: str) -> bool:
    """A fragment is a clause when it has a finite verb and a noun/pronoun (its own subject or object)."""
    toks = words(text)
    if len(toks) < 2:
        return False
    morph = _morph()
    if morph is None:
        return len(toks) >= 3
    pos = [morph.parse(t)[0].tag.POS for t in toks]
    return "VERB" in pos and any(p in ("NOUN", "NPRO") for p in pos)


def _split_soft(part: str) -> list[str]:
    """Split on commas / і / й / та only where both sides are full clauses."""
    pieces = _SOFT_SPLIT.split(part)
    clauses = [pieces[0]]
    inside_relative = False  # "X, який ..., <predicate of X>" must stay together
    for sep, piece in zip(pieces[1::2], pieces[2::2]):
        first = words(piece)[:1]
        starts_relative = bool(first) and first[0] in _RELATIVE_WORDS
        if starts_relative or inside_relative or not (_is_clause(clauses[-1]) and _is_clause(piece)):
            clauses[-1] = clauses[-1] + sep + piece
            inside_relative = starts_relative and "," in sep
        else:
            clauses.append(piece)
    return clauses


def split_clauses(text: str, max_clauses: int = MAX_CLAUSES) -> list[str]:
    """Split a Ukrainian description into short self-contained clauses.

    Sentences are split on terminal punctuation, then on adversative conjunctions (а, але, проте...),
    then on commas / і / та when both sides contain their own verb and noun. Fragments shorter
    than two words are merged back. Always returns at least one element (the whole text).
    """
    text = normalize_text(text)
    if not text:
        return []
    out: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(text):
        for part in _ADVERSATIVE_SPLIT.split(sentence):
            for clause in _split_soft(part):
                clause = clause.strip(" ,;:.!?…—-")
                if not clause:
                    continue
                if out and len(words(clause)) < 2:
                    out[-1] = f"{out[-1]} {clause}"
                else:
                    out.append(clause)
    if not out:
        return [text]
    if len(out) > max_clauses:  # keep the analysis readable: fold the tail into the last clause
        out = out[: max_clauses - 1] + [", ".join(out[max_clauses - 1:])]
    if len(out) == 1:
        return [text]
    return out


def mark_mentions(objects: list[dict], text_uk: str) -> list[dict]:
    """Flag detected objects that are mentioned in the description (by lemma)."""
    from semconsist.detect import mention_lemmas

    text_lemmas = object_lemmas(text_uk)
    return [dict(o, mentioned=bool(mention_lemmas(o["label_en"]) & text_lemmas)) for o in objects]


def mentioned_but_missing(objects: list[dict], text_uk: str) -> list[str]:
    """COCO classes named in the text that the detector did not find (Ukrainian display names)."""
    from semconsist.detect import COCO_UK, mention_lemmas

    text_lemmas = object_lemmas(text_uk)
    found = {o["label_en"] for o in objects}
    return [uk for en, uk in COCO_UK.items() if en not in found and mention_lemmas(en) & text_lemmas]


# ---------------------------------------------------------------------------- explanation

def _pct(p: float) -> str:
    return f"{round(100 * float(p))} %"


def build_explanation(result: dict) -> str:
    """Compose a short Ukrainian explanation from a (partially filled) check result.

    The decision module's own reason (``reason_uk``) leads when present; the pipeline adds hints about
    the direction of the disagreement, the weakest clause and the detected objects.
    """
    verdict = result["verdict"]
    pa, pb, pf = result["p_a"], result["p_b"], result["p_final"]
    gap = result["disagreement"]
    delta = (result.get("thresholds") or {}).get("delta")
    disagree = result.get("reason") == "disagreement" or (
        verdict == "unsure" and gap > (delta if delta is not None else 0.3))
    parts: list[str] = []

    reason = (result.get("reason_uk") or "").strip()
    if reason:
        parts.append(reason if reason.endswith((".", "!", "?")) else reason + ".")
    elif verdict == "consistent":
        parts.append(f"Опис узгоджується із зображенням: прямий шлях (українською) дає {_pct(pa)}, "
                     f"шлях через переклад — {_pct(pb)}, підсумкова оцінка — {_pct(pf)}.")
    elif verdict == "inconsistent":
        parts.append(f"Опис, імовірно, не відповідає зображенню: підсумкова оцінка узгодженості лише {_pct(pf)} "
                     f"(прямий шлях — {_pct(pa)}, через переклад — {_pct(pb)}).")
    elif disagree:
        parts.append(f"Шляхи розходяться на {round(100 * gap)} п. п.: напряму українською — {_pct(pa)}, "
                     f"через англійський переклад — {_pct(pb)}. Система не робить категоричного висновку.")
    else:
        parts.append(f"Підсумкова оцінка ({_pct(pf)}) потрапила в «сіру зону»: ознак замало для впевненого "
                     "висновку, тому краще перевірити опис вручну.")

    # Hint at the direction of a noticeable gap whenever the answer is not a confident "consistent". A bad
    # translation is mentioned only with evidence (NLLB's own low confidence, or a word English merges).
    if disagree or (verdict != "consistent" and gap > AGREEMENT_GAP):
        collapsed = sorted(lemmas(result.get("text_uk", "")) & _TRANSLATION_COLLAPSE.keys())
        word_kinds = ("color", "number", "object", "action")
        both = next((f for f in result.get("findings") or []
                     if f.get("evidence") == "both" and f.get("kind") in word_kinds), None)
        doubt = result.get("translation_doubt")
        if both is not None:
            stronger = "шлях через переклад" if pa > pb else "прямий шлях"
            parts.append(f"Обидва шляхи бачать проблему в «{both.get('word_uk', '')}», {stronger} реагує на неї "
                         "сильніше — звідси й різниця оцінок.")
        elif pa < pb and collapsed:
            word = collapsed[0]
            parts.append(f"Прямий шлях оцінює опис нижче. Можлива причина: слово «{word}» в англійському "
                         f"перекладі стає «{_TRANSLATION_COLLAPSE[word]}», і ця деталь для шляху B зникає.")
        elif pa < pb:
            parts.append("Прямий шлях оцінює опис нижче, ніж шлях через переклад. Можливо, деталь, яку помічає "
                         "прямий шлях, губиться в перекладі — або прямий шлях помиляється.")
        elif pa > pb and doubt:
            parts.append("Шлях через переклад оцінює опис нижче, а перекладач NLLB-200 сам мало впевнений у цьому "
                         "перекладі (менше, ніж у 90 % описів калібрувальної вибірки): можливо, переклад неточний — "
                         "перевірте англійський варіант.")
        elif pa > pb:
            parts.append("Шлях через переклад оцінює опис нижче, ніж прямий шлях. Якщо англійський переклад точний, "
                         "імовірніше, прямий шлях не помітив невідповідну деталь.")

    sentences = result.get("sentences") or []
    by_sentence = result.get("aggregation") == "min_sentences" and bool(sentences)
    if by_sentence:
        ia = min(range(len(sentences)), key=lambda i: sentences[i]["p_a"])
        ib = min(range(len(sentences)), key=lambda i: sentences[i]["p_b"])
        where = (f"«{sentences[ia]['text_uk']}»" if ia == ib else
                 f"для шляху A — «{sentences[ia]['text_uk']}», для шляху B — «{sentences[ib]['text_uk']}»")
        n = len(sentences)
        noun = "речення" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else "речень"
        parts.append(f"Опис має {n} {noun}. Моделі навчено на описах з одного речення, тому "
                     f"кожне речення оцінено окремо, а вердикт визначає найменш підтверджене: {where}.")
        resolved = [f"«{s['pronoun']}» → «{s['antecedent']}»" for s in sentences if s.get("antecedent")]
        if resolved:
            parts.append(f"Займенник на початку речення замінено на підмет попереднього речення ({', '.join(resolved)}), "
                         "щоб речення можна було оцінити окремо.")
    truncated = [k for k, v in (result.get("truncated") or {}).items() if v]
    if truncated:
        parts.append(f"Текст задовгий для моделі шляху {' і '.join(truncated)}: кінець речення обрізано, тож його "
                     "не враховано. Скоротіть опис до одного-двох коротких речень.")

    wa, wb = result.get("weakest_clause_a"), result.get("weakest_clause_b")
    if by_sentence and len(result.get("clauses") or []) == len(sentences):
        wa = wb = None  # the clauses are the sentences: already explained above
    if wa and wb and verdict != "consistent":
        if wa["index"] == wb["index"]:
            parts.append(f"Найменш підтверджена частина опису для обох шляхів: «{wa['text_uk']}» "
                         f"(A — {_pct(wa['p'])}, B — {_pct(wb['p'])}).")
        else:
            parts.append(f"Найслабше місце для прямого шляху — «{wa['text_uk']}» ({_pct(wa['p'])}), "
                         f"для шляху через переклад — «{wb['text_uk']}» ({_pct(wb['p'])}).")

    objects = result.get("objects") or []
    if objects:
        listed = ", ".join(o["label_uk"] + (f" ×{o['count']}" if o["count"] > 1 else "") for o in objects[:6])
        parts.append(f"Детектор об'єктів знайшов: {listed}.")
        mentioned = [o["label_uk"] for o in objects if o.get("mentioned")]
        if mentioned:
            parts.append(f"З них згадано в описі: {', '.join(mentioned)}.")
    missing = result.get("missing_objects") or []
    if missing:
        parts.append(f"В описі згадано «{', '.join(missing)}», але детектор цього не знайшов "
                     "(це лише підказка: детектор знає 80 типових класів і на вердикт не впливає).")
    return " ".join(parts)


# ---------------------------------------------------------------------------- binary conclusion (presentation)

_BLUE_SHADES = ("light", "dark", "navy", "sky", "pale", "baby", "royal")
# Pairs whose Ukrainian distinction English merges (the translation traps of semconsist.data.negatives):
# lemma -> (the shared English word, qualifiers that keep the distinction visible, the partner word).
_MERGED_IN_ENGLISH = {
    "синій": ("blue", _BLUE_SHADES, "блакитний"),
    "блакитний": ("blue", _BLUE_SHADES, "синій"),
    "голубий": ("blue", _BLUE_SHADES, "синій"),
    "дівчина": ("girl", ("little",), "дівчинка"),
    "дівчинка": ("girl", ("little",), "дівчина"),
    "капелюх": ("hat", (), "шапка"),
    "шапка": ("hat", (), "капелюх"),
}


def _merged_english(word: str, text_en: str, proven: bool = False) -> str | None:
    """The English word a Ukrainian word turns into when the translation loses its distinction.

    ``proven``: both variants are already known to translate alike, so the first English candidate found in the
    translation is quoted as is ("light blue" included); otherwise the plain shared word must be there.
    """
    low = (text_en or "").lower()
    found = lemmas(word)
    if proven:
        from semconsist.explain import COLLAPSE_ENGLISH

        for lemma in found:
            hit = next((w for w in COLLAPSE_ENGLISH.get(lemma, ()) if re.search(rf"\b{re.escape(w)}", low)), None)
            if hit:
                return hit
    for lemma in found:
        if lemma in _MERGED_IN_ENGLISH:
            english, qualifiers, _ = _MERGED_IN_ENGLISH[lemma]
            if re.search(rf"\b{english}s?\b", low) and not any(
                    re.search(rf"\b{q}[ -]{english}", low) for q in qualifiers):
                return english
    return None


def translation_trap(result: dict) -> dict | None:
    """A word of the description whose Ukrainian distinction provably disappears in the English translation.

    Only proven traps count - both variants of the word were translated and English renders them alike:

    1. a "translation" finding of the explanation that compared the two translations (verdict "unsure");
    2. a mismatch whose alternative gets the same translation as the description (``b_note == "same_translation"``);
    3. ``result["trap_proof"]``: the same comparison made by :meth:`ConsistencyChecker.check` (when path A rejects
       what path B accepts) or by the offline evaluation from translations it already has.

    The mere presence of "синій" / "дівчина" in the text is no proof: the translator often keeps the distinction
    ("light blue", "little girl"). A proven collapse (sources 1 and 3) is not named either when the explanation
    found a word-level mismatch in another word: the paths then most likely disagree about that word. Returns
    ``{"word_uk", "word_en", "partner_uk"}`` or None.
    """
    text_uk, text_en = result.get("text_uk") or "", result.get("text_en") or ""
    findings = [f for f in result.get("findings") or [] if isinstance(f, dict)]
    mismatches = reliability.word_mismatches(findings)

    def explains(trap: dict) -> bool:
        return not any(not _overlaps_word(f, trap, text_uk) for f in mismatches)

    for f in findings:
        # A proven collapse pair has a partner word; the word-level path comparison carries gain_a.
        if f.get("kind") == "translation" and "gain_a" not in f and f.get("word_uk") and f.get("suggestion_uk"):
            word = f["word_uk"]
            trap = {"word_uk": word, "word_en": _merged_english(word, f.get("text_en") or text_en, proven=True),
                    "partner_uk": f["suggestion_uk"]}
            if explains(trap):
                return trap
    for f in findings:
        if f.get("b_note") == "same_translation" and f.get("word_uk"):
            word = f["word_uk"]
            return {"word_uk": word, "word_en": _merged_english(word, f.get("text_en_orig") or text_en, proven=True),
                    "partner_uk": f.get("suggestion_uk")}
    for p in result.get("trap_proof") or []:
        if isinstance(p, dict) and p.get("word_uk") and p.get("partner_uk"):
            word = p["word_uk"]
            trap = {"word_uk": word, "word_en": p.get("word_en") or _merged_english(word, text_en, proven=True),
                    "partner_uk": p["partner_uk"]}
            if explains(trap):
                return trap
    return None


def prove_translation_traps(sentences: list[tuple[str, int]], translate: Callable[[list[str]], list[str]],
                            text_en: str = "") -> list[dict]:
    """Words of the description whose distinction the translator provably loses.

    For every word English may merge (синій / блакитний, дівчина / дівчинка, капелюх / шапка) the sentence with the
    partner word is translated too, and the two translations are compared the way the experiment selects its
    translation traps (:func:`semconsist.data.build.distinction_visible`). ``sentences`` are ``(sentence, offset)``
    pairs. Returns ``[{"word_uk", "partner_uk", "word_en", "char_start", "char_end"}]`` - empty when nothing is lost.
    """
    from semconsist.explain import _collapse_findings

    out = []
    for f in _collapse_findings(sentences, text_en, translate):
        # With a translator every pair is compared: confidence 1.0 = both variants translate alike.
        if f.get("kind") == "translation" and f.get("suggestion_uk") and f.get("confidence") == 1.0:
            word = f["word_uk"]
            out.append({"word_uk": word, "partner_uk": f["suggestion_uk"],
                        "word_en": _merged_english(word, f.get("text_en") or text_en, proven=True),
                        "char_start": f.get("char_start", -1), "char_end": f.get("char_end", -1)})
    return out


def _nominative_noun(lemma: str | None, plural: bool) -> str | None:
    if not lemma:
        return None
    if not plural:
        return lemma
    try:
        from semconsist.data.negatives import _noun_form

        return _noun_form(lemma, "nomn", "plur") or lemma
    except Exception:
        return lemma


def _is_plural_mention(text_uk: str, finding: dict) -> bool:
    """The noun of a finding stands for several things ("Дві кішки", "Собаки сплять")."""
    try:
        from semconsist.data.negatives import noun_mentions
    except Exception:
        return False
    start, end = finding.get("char_start", -1), finding.get("char_end", -1)
    from semconsist.explain import sentence_spans

    for sentence, offset in sentence_spans(text_uk):
        if not offset <= start < offset + len(sentence) + 1:
            continue
        try:
            mentions = noun_mentions(sentence)
        except Exception:
            return False
        for m in mentions:
            s, e = m["char_start"] + offset, m["char_end"] + offset
            if s < end and start < e:
                return m.get("count") not in (1, None)
    return False


def _color_pair(finding: dict) -> tuple[str, str] | None:
    """("біла трава", "зелена") for a colour finding: the suggested phrase and the described colour agreed with it."""
    shown = (finding.get("suggestion_uk") or "").strip()
    lemma = finding.get("lemma")
    if not shown or not lemma or " " not in shown:
        return None
    try:
        from semconsist.data.negatives import _adj_form, _parses
    except Exception:
        return None
    head = shown.split()[0].lower()
    adj = next((p for p in _parses(head) if p.pos == "ADJF" and p.case == "nomn"), None)
    if adj is None:
        return None
    said = _adj_form(lemma, "ADJF", "nomn", adj.number, adj.gender, False)
    return (shown, said) if said and said != head else None


def _strip_label(message: str) -> str:
    """"Колір: в описі ..." -> "В описі ..." (the label of a finding is redundant in one sentence)."""
    head, sep, rest = message.partition(": ")
    text = rest if sep and len(head) <= 20 else message
    text = text.strip()
    return (text[:1].upper() + text[1:]) if text else text


def finding_sentence_uk(finding: dict, text_uk: str = "", hedge: bool = True) -> str:
    """One plain sentence about what a finding says is wrong ("На фото собаки, а не кішки.")."""
    kind = finding.get("kind")
    seems = ", схоже," if hedge else ""
    word = (finding.get("word_uk") or "").strip()
    if kind == "object" and (finding.get("suggestion_lemma") or finding.get("suggestion_uk")):
        plural = _is_plural_mention(text_uk, finding)
        instead = _nominative_noun(finding.get("suggestion_lemma") or finding.get("suggestion_uk"), plural)
        said = _nominative_noun(finding.get("lemma"), plural) or word.lower()
        if instead and said and instead != said:
            return f"На фото{seems} {instead}, а не {said}."
    if kind == "color":
        pair = _color_pair(finding)
        if pair:
            return f"На фото{seems} {pair[0]}, а не {pair[1]}."
    if kind == "action" and finding.get("suggestion_uk") and word:
        return f"На фото{seems} інша дія: «{finding['suggestion_uk']}», а не «{word.lower()}»."
    if kind == "number":
        said = (finding.get("context_uk") or word).strip()
        said = said[:1].lower() + said[1:] if said[1:2].islower() else said
        if finding.get("suggestion_uk"):
            return f"На фото{seems} інша кількість: «{finding['suggestion_uk']}», а не «{said}»."
        return f"Кількість на фото{seems} не така, як в описі («{said}»)."
    message = (finding.get("message_uk") or "").strip()
    return _strip_label(message) if message else ""


def presentation_fields(result: dict) -> dict:
    """The binary conclusion of a check result, as the web page shows it.

    Adds ``verdict_binary`` ("consistent" / "inconsistent": the side of the decision threshold), ``conclusion_uk``,
    ``conclusion_detail_uk`` (what exactly is wrong, or None), ``reliability`` ("high" / "reduced"),
    ``reliability_reason_uk``, ``paths_agree`` and the details behind them (``reliability_reason``,
    ``reliability_checks``, ``translation_trap``). The decision module's own verdict ("unsure" included) stays in
    ``verdict``: "unsure" becomes the side of the threshold with reduced reliability.
    """
    th = result.get("thresholds") or {}
    findings = result.get("findings")
    trap = translation_trap(result)
    rel = reliability.assess(result.get("p_a"), result.get("p_b"), result.get("p_final"),
                             th.get("threshold", 0.5), th.get("tau_low"), th.get("tau_high"),
                             findings=findings, trap=trap, decision_verdict=result.get("verdict"),
                             decision_reason=result.get("reason"))
    return _presentation_dict(rel, trap, conclusion_detail(result, rel, trap))


DETAIL_UNRELATED_UK = "Опис загалом не стосується того, що на фото."
DETAIL_NO_WORD_UK = "Окремого невідповідного слова не знайдено — схоже, опис не підходить до фото загалом."


def trap_detail_uk(trap: dict, verdict: str) -> str:
    """The plain sentence under the conclusion when the main reason is a translation trap."""
    word = reliability.lower_first(trap.get("word_uk"))
    partner = reliability.lower_first(trap.get("partner_uk"))
    english = trap.get("word_en")
    if partner and partner != word:
        alike = (f"англійською обидва перекладаються як «{english}»" if english
                 else "англійською ці слова перекладаються однаково")
        if verdict == "consistent":
            return (f"Напряму українською опис оцінено нижче порогу: можливо, на фото не «{word}», а «{partner}» — "
                    f"{alike}.")
        return f"Можливо, на фото не «{word}», а «{partner}»: {alike}, тож різницю помітив лише прямий шлях."
    if verdict == "consistent":
        return (f"Напряму українською опис оцінено нижче порогу: можливо, справа в слові «{word}», відтінок якого "
                "губиться в перекладі.")
    return f"Можливо, справа в слові «{word}»: його відтінок губиться в перекладі, тож це помітив лише прямий шлях."


def _overlaps_word(finding: dict, trap: dict, text_uk: str) -> bool:
    """The finding points at the trap word (by position, or by the word itself, also inside a quoted phrase)."""
    word = (trap.get("word_uk") or "").lower()
    if word and word in _WORD_RE.findall((finding.get("word_uk") or "").lower()):
        return True
    start, end = finding.get("char_start", -1), finding.get("char_end", -1)
    if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end):
        return False
    at = text_uk.lower().find(word) if word else -1
    return at >= 0 and start < at + len(word) and at < end


def conclusion_detail(result: dict, rel, trap: dict | None = None) -> str | None:
    """``conclusion_detail_uk``: one plain sentence about what exactly is wrong (None when nothing is).

    Order for "не відповідає": a word-level mismatch both paths confirm, then a part of the description both paths
    reject (the condition that may make reliability high), then any other word-level mismatch, then very low scores,
    then the generic sentence. When the main reason of reduced reliability is a translation trap, the sentence names
    the trap word and its partner for either conclusion - so the reason and the detail speak about the same word.
    """
    text_uk = result.get("text_uk") or ""
    findings = [f for f in result.get("findings") or [] if isinstance(f, dict)]
    mismatches = reliability.word_mismatches(findings)

    def phrase(finding: dict, hedge: bool) -> str | None:
        try:
            return finding_sentence_uk(finding, text_uk, hedge=hedge) or None
        except Exception:  # an odd finding must never break the conclusion
            log.exception("Cannot phrase the finding")
            return _strip_label(str(finding.get("message_uk") or "")) or None

    if rel.reason == "translation_trap" and trap:
        on_word = next((f for f in mismatches if _overlaps_word(f, trap, text_uk)), None)
        if rel.verdict == "inconsistent" and on_word is not None:
            return phrase(on_word, hedge=True)
        return trap_detail_uk(trap, rel.verdict)
    if rel.verdict != "inconsistent":
        return None
    both = next((f for f in mismatches if f.get("evidence") == "both"), None)
    clause = next((f for f in findings if f.get("kind") == "clause" and f.get("evidence") == "both"
                   and f.get("word_uk")), None)
    if both is not None:
        detail = phrase(both, hedge=not rel.high)
    elif clause is not None:
        detail = (f"Фото не підтверджує частину опису: «{clause['word_uk']}»." if rel.high
                  else f"Фото, схоже, не підтверджує частину опису: «{clause['word_uk']}».")
    elif mismatches:
        detail = phrase(mismatches[0], hedge=True)
    elif rel.very_low:
        detail = DETAIL_UNRELATED_UK
    else:
        detail = DETAIL_NO_WORD_UK
    return detail


def _presentation_dict(rel, trap: dict | None, detail: str | None) -> dict:
    return {
        "verdict_binary": rel.verdict,
        "verdict_binary_uk": reliability.VERDICT_UK[rel.verdict],
        "conclusion_uk": reliability.conclusion_uk(rel.verdict, rel.level),
        "conclusion_detail_uk": detail,
        "reliability": rel.level,
        "reliability_uk": reliability.LEVEL_UK[rel.level],
        "reliability_reason": rel.reason,
        "reliability_reason_uk": rel.reason_uk,
        "reliability_checks": [{"text_uk": text, "ok": bool(ok)} for text, ok in rel.checks],
        "paths_agree": rel.paths_agree,
        "path_sides": {"A": rel.side_a, "B": rel.side_b},
        "in_gray_zone": rel.in_gray_zone,
        "outside_gray_zone": rel.outside_zone,
        "translation_trap": trap,
    }


# ---------------------------------------------------------------------------- model files

def finished_checkpoint(ckpt: Path) -> dict | None:
    """meta.json of a finished path checkpoint in ``ckpt`` (the criteria of ``PathModel.load``), else None."""
    ckpt = Path(ckpt)
    if not all((ckpt / name).exists() for name in ("meta.json", "head.pt", "text_layers.pt")):
        return None
    try:
        meta = json.loads((ckpt / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return meta if meta.get("complete") else None


def path_b_files(backbone: str | None = None, checkpoints: Path | None = None) -> tuple[Path | None, list[Path]]:
    """Path B checkpoint of ``backbone`` and the decision-module files fitted on its scores, in order of preference.

    ``scripts/run_all.py`` publishes the chosen configuration as ``path_B`` + ``decision.joblib`` and keeps every
    trained backbone as ``path_B_<backbone>`` + ``decision_<backbone>.joblib``. Returns ``(None, [])`` when no
    finished checkpoint of that backbone exists (Path B then runs zero-shot).
    """
    backbone = backbone or config.PATH_B_BACKBONE
    root = Path(checkpoints) if checkpoints is not None else config.CHECKPOINTS
    own = root / f"decision_{backbone}.joblib"
    for ckpt, decisions in ((root / "path_B", [root / "decision.joblib", own]), (root / f"path_B_{backbone}", [own])):
        meta = finished_checkpoint(ckpt)
        if meta and config.backbone_of(str(meta.get("model_id", ""))) == backbone:
            return ckpt, decisions
    return None, []


# ---------------------------------------------------------------------------- checker

class ConsistencyChecker:
    """Lazily loads all models once and checks (image, Ukrainian text) pairs."""

    def __init__(self, device: str | None = None, use_yolo: bool = True, explain: bool = True,
                 path_b_backbone: str | None = None, checkpoints: Path | str | None = None):
        self.device = device or config.get_device()
        self.use_yolo = use_yolo
        self.explain = explain  # word-level explanation ("що саме не так")
        # Network of path B ("siglip2" / "clip"); the configured default unless given explicitly.
        self.path_b_backbone = path_b_backbone or config.PATH_B_BACKBONE
        if self.path_b_backbone not in config.PATH_B_BACKBONES:
            raise ValueError(f"Unknown path B backbone {self.path_b_backbone!r}")
        self.checkpoints = Path(checkpoints) if checkpoints is not None else config.CHECKPOINTS
        self.translator = None
        self.path_a = None
        self.path_b = None
        self.decision = None
        self.decision_path: Path | None = None
        self.mode: str | None = None
        self.explain_params: dict | None = None
        self._lock = threading.RLock()

    @property
    def loaded(self) -> bool:
        return self.decision is not None

    def load(self, progress: Callable[[str], None] | None = None) -> None:
        with self._lock:
            if self.loaded:
                return
            from semconsist.decision import DECISION_ZERO_SHOT_PATH, DecisionModel
            from semconsist.scoring import PathModel
            from semconsist.translate import Translator

            note = progress or (lambda msg: log.info(msg))
            note("Завантаження перекладача NLLB-200…")
            # Separate cache: user texts from the web app must not mix with the dataset translations.
            self.translator = Translator(device=self.device, cache_path=WEB_TRANSLATIONS_CACHE)
            # Load NLLB eagerly: translate() would skip it for cached texts. Translator has no public hook.
            eager_load = getattr(self.translator, "_load_model", None)
            if eager_load is not None:
                eager_load()
            root = self.checkpoints
            note("Завантаження шляху A (SigLIP 2)…")
            self.path_a = PathModel.load("A", root / "path_A", device=self.device)
            backbone = self.path_b_backbone
            note(f"Завантаження шляху B ({config.PATH_B_BACKBONE_UK.get(backbone, backbone)})…")
            ckpt_b, decision_files = path_b_files(backbone, root)
            if ckpt_b is not None:
                self.path_b = PathModel.load("B", ckpt_b, device=self.device)
            else:
                other = finished_checkpoint(root / "path_B")
                if other:
                    log.warning("%s holds a %s path B, but the configured backbone is %s: path B runs zero-shot",
                                root / "path_B", config.backbone_of(str(other.get("model_id", ""))), backbone)
                self.path_b = PathModel.load("B", root / "path_B", device=self.device, zero_shot=True,
                                             backbone=backbone)

            note("Завантаження модуля рішень…")
            modes = {self.path_a.mode, self.path_b.mode}
            # The decision module must match the scores it was fitted on: trained paths -> the decision file
            # published with that path B, zero-shot paths -> decision_zero_shot.joblib (scripts/run_all.py).
            candidates = {frozenset({"trained"}): decision_files,
                          frozenset({"zero-shot"}): [root / DECISION_ZERO_SHOT_PATH.name]}.get(frozenset(modes), [])
            decision = None
            for path in candidates:
                if not path.exists():
                    continue
                try:
                    loaded = DecisionModel.load(path)
                except Exception as exc:
                    log.warning("Cannot load %s (%s)", path, exc)
                    continue
                fitted_for = getattr(loaded, "path_b_backbone", None)
                if fitted_for and fitted_for != self.path_b.backbone:
                    log.warning("%s was fitted on a %s path B, not %s: skipped", path, fitted_for, self.path_b.backbone)
                    continue
                decision, self.decision_path = loaded, path
                break
            if decision is None and candidates:
                log.warning("No decision module for these paths (%s); using the default rule", ", ".join(map(str, candidates)))
            self.decision = decision or DecisionModel.default()
            if modes == {"trained"}:
                self.mode = "trained" if decision is not None else "mixed"
            else:
                self.mode = "zero-shot" if modes == {"zero-shot"} else "mixed"

            from semconsist.explain import PARAMS_PATH, load_params

            # Margins of the word-level explanation were calibrated for this path A (trained or zero-shot).
            self.explain_params = load_params(self.path_a.mode, root / PARAMS_PATH.name,
                                              signature=(self.path_a.meta or {}).get("signature"))

            if self.use_yolo:
                note("Завантаження детектора об'єктів YOLO11n…")
                from semconsist import detect

                if not detect.is_available():
                    self.use_yolo = False

    def warmup(self, progress: Callable[[str], None] | None = None) -> dict:
        """Load everything and run one dummy check so that the first real request is fast."""
        self.load(progress)
        if progress:
            progress("Пробний прогін моделей…")
        dummy = Image.new("RGB", (224, 224), (128, 128, 128))
        return self.check(dummy, WARMUP_TEXT)["timings_ms"]

    def thresholds(self) -> dict:
        """Policy thresholds; a disabled rule (infinite delta) is reported as None (valid JSON).

        ``threshold`` is the decision boundary of the fused probability; tau_low / tau_high bound the gray zone
        (for a learned or soft abstention rule: the zone when both paths agree).
        """
        d = self.decision
        out = {}
        for k in ("threshold", "delta", "tau_low", "tau_high"):
            v = getattr(d, k, None)
            if v is not None:
                out[k] = float(v) if math.isfinite(float(v)) else None
        return out

    def required_extra(self) -> list[str]:
        """Extra decision features the loaded abstention rule uses (see semconsist.features)."""
        required = getattr(self.decision, "required_extra", None)
        return list(required()) if callable(required) else []

    def rule_uk(self) -> str:
        """One Ukrainian sentence: when the loaded decision module answers "Не впевнений"."""
        describe = getattr(self.decision, "rule_description_uk", None)
        try:
            return describe() if callable(describe) else ""
        except Exception:  # a description must never break a check
            log.exception("Cannot describe the abstention rule")
            return ""

    def _path_b_backbone(self) -> str:
        """Backbone of the loaded path B ("siglip2" / "clip"); the configured one before loading."""
        backbone = getattr(self.path_b, "backbone", None)
        return backbone if isinstance(backbone, str) else self.path_b_backbone

    def _shared_image_tower(self) -> bool:
        """True when both paths use the same frozen image tower (SigLIP 2 path B): one image encoding serves both."""
        ea, eb = getattr(self.path_a, "encoder", None), getattr(self.path_b, "encoder", None)
        id_a, id_b = getattr(ea, "model_id", None), getattr(eb, "model_id", None)
        return id_a is not None and id_a == id_b and getattr(ea, "device", None) == getattr(eb, "device", None)

    def _extra_features(self, score_a: float, score_b: float, verdict_texts: list[str],
                        clause_p_a: list[float], clause_p_b: list[float]) -> dict[str, float]:
        """Extra inputs of the decision module (``semconsist.features.compute_extra``) for one description.

        dis_clause_max costs nothing (the clauses are scored anyway); the NLLB confidence ``mt_logprob`` needs
        one more pass of the translator, so it is computed only when the loaded rule uses it. The units are the
        sentences that were actually translated for the verdict texts (minimum over sentences).
        """
        from semconsist.features import compute_extra

        mt = None
        if "mt_logprob" in self.required_extra():
            units = list(dict.fromkeys(s for t in verdict_texts for s in (split_sentences(t) or [t])))
            try:
                _, mt = self.translator.translate_with_scores(units)
            except Exception:  # without it the decision module uses a typical value
                log.exception("NLLB translation confidence failed")
                mt = None
        two = len(clause_p_a) >= 2
        return compute_extra(score_a, score_b, clause_p_a if two else None, clause_p_b if two else None, mt)

    def _translation_doubt(self, verdict_texts: list[str], extra: dict) -> bool:
        """NLLB is less sure of this translation than of 90 % of the decision-split descriptions.

        The cut-off (``mt_low`` of explain_params.json) is a quantile of the decision split; without it there
        is no evidence either way. Reuses the confidence of the decision features when it was computed.
        """
        low = (self.explain_params or {}).get("mt_low")
        if low is None:
            return False
        mt = extra.get("mt_logprob")
        if mt is None:
            units = list(dict.fromkeys(s for t in verdict_texts for s in (split_sentences(t) or [t])))
            try:
                _, scores = self.translator.translate_with_scores(units)
                mt = float(np.min(scores)) if len(scores) else None
            except Exception:
                log.exception("NLLB translation confidence failed")
                return False
        return mt is not None and math.isfinite(float(mt)) and float(mt) < float(low)

    def _translate(self, texts: list[str]) -> list[str]:
        """Translate sentence by sentence: NLLB tends to drop a sentence of a multi-sentence input."""
        sentences = [split_sentences(t) or [t] for t in texts]
        unique = list(dict.fromkeys(s for group in sentences for s in group))
        english = dict(zip(unique, self.translator.translate(unique)))
        return [" ".join(english[s] for s in group) for group in sentences]

    @staticmethod
    def _truncated(model, texts: list[str]) -> bool:
        encoder = getattr(model, "encoder", None)
        if encoder is None or not hasattr(encoder, "n_tokens"):
            return False
        try:
            return max(encoder.n_tokens(texts)) > encoder.max_length
        except Exception:  # tokenizer quirks must not break a check
            return False

    def _probe(self, text_uk: str, img_a) -> tuple[list, list[str]]:
        """Path A counterfactual probes and the sentences worth translating with the description."""
        from semconsist.explain import probe_sentences, sentence_spans, translation_candidates

        if not self.explain:
            return [], []
        try:
            params = self.explain_params or {}
            spans = sentence_spans(text_uk)
            probes = probe_sentences(spans, lambda texts: self.path_a.score_embeddings(img_a, list(texts)),
                                     max_alternatives=params.get("max_alternatives", 10),
                                     max_texts=params.get("max_texts", 160))
            return probes, translation_candidates(probes, spans, params)
        except Exception:
            log.exception("Counterfactual probing failed")
            return [], []

    def _trap_proof(self, text_uk: str, text_en: str, score_a: float, score_b: float) -> list[dict] | None:
        """Proven translation traps of the description, checked only when path A rejects what path B accepts.

        The sentence with the partner word ("синій" for "блакитний") is translated as well - one short NLLB batch,
        usually already cached by the explanation - and the reliability reason names a trap only when the two
        translations really coincide. None = not checked (or the check failed).
        """
        threshold = self.thresholds().get("threshold")
        threshold = 0.5 if threshold is None else threshold
        if not score_a < threshold <= score_b:
            return None
        from semconsist.explain import sentence_spans

        try:
            return prove_translation_traps(sentence_spans(text_uk), lambda texts: self.translator.translate(list(texts)),
                                           text_en)
        except Exception:  # the proof only shapes the wording of the reason: never fail the check over it
            log.exception("Translation-trap proof failed")
            return None

    def _explain(self, text_uk: str, img_a, img_b, verdict: str, instances, clauses: list[dict],
                 text_en: str, probes: list | None = None) -> dict:
        """Word-level explanation ("що саме не так"); a failure here never breaks the check itself."""
        from semconsist.explain import analyze

        if not self.explain:
            return {"findings": [], "confirmed": [], "params_source": None}

        def translate(texts: list[str]) -> list[str]:
            return self.translator.translate(list(texts))

        try:
            return analyze(
                text_uk,
                score_a=lambda texts: self.path_a.score_embeddings(img_a, list(texts)),
                score_b=lambda texts: self.path_b.score_embeddings(img_b, list(texts)),
                translate=translate, verdict=verdict, instances=instances, clauses=clauses,
                text_en=text_en, params=self.explain_params, probes=probes,
            )
        except Exception:
            log.exception("Word-level explanation failed")
            return {"findings": [], "confirmed": [], "params_source": None}

    def check(self, image: Image.Image, text_uk: str) -> dict:
        text_uk = normalize_text(text_uk)
        if not text_uk:
            raise ValueError("empty description")
        image = image.convert("RGB")
        timings: dict[str, int] = {}
        t_start = time.perf_counter()

        def tick(name: str, t0: float) -> float:
            now = time.perf_counter()
            timings[name] = round(1000 * (now - t0))
            return now

        with self._lock:
            self.load()
            t = time.perf_counter()
            sentences = split_sentences(text_uk)
            sentences = sentences if len(sentences) > 1 else []
            antecedents: dict[str, tuple[str, str]] = {}  # scored sentence -> (pronoun, noun)
            for k in range(1, len(sentences)):
                resolved, noun = resolve_leading_pronoun(sentences[k], sentences[:k])
                if noun:
                    antecedents[resolved] = (sentences[k].split(" ", 1)[0], noun)
                    sentences[k] = resolved
            clauses = split_clauses(text_uk)
            clauses = clauses if len(clauses) > 1 else []
            texts_uk = list(dict.fromkeys([text_uk, *sentences, *clauses]))

            # One image against all texts: each path encodes the image only once (the explanation reuses it).
            img_a = self.path_a.encode_images([image])[0]
            p_a = np.asarray(self.path_a.score_embeddings(img_a, texts_uk), dtype=float).reshape(-1)
            t = tick("path_a", t)
            # Word-level probes of path A run before the translation, so that the few alternatives path B
            # may have to re-check are translated in the same NLLB batch as the description.
            probes, extra_uk = self._probe(text_uk, img_a)
            t = tick("explain_probe", t)

            texts_en = self._translate(texts_uk + [s for s in extra_uk if s not in texts_uk])[: len(texts_uk)]
            t = tick("translate", t)
            # A SigLIP 2 path B has the same frozen image tower as path A: its image embedding is path A's.
            img_b = img_a if self._shared_image_tower() else self.path_b.encode_images([image])[0]
            p_b = np.asarray(self.path_b.score_embeddings(img_b, texts_en), dtype=float).reshape(-1)
            t = tick("path_b", t)

            index = {s: i for i, s in enumerate(texts_uk)}
            used = [index[s] for s in sentences] or [0]  # verdict texts: every sentence, or the whole text
            score_a, score_b = float(p_a[used].min()), float(p_b[used].min())
            extra = self._extra_features(score_a, score_b, [texts_uk[i] for i in used],
                                         [float(p_a[index[c]]) for c in clauses], [float(p_b[index[c]]) for c in clauses])
            decision = self.decision.decide(score_a, score_b, extra)
            truncated = {"A": self._truncated(self.path_a, [texts_uk[i] for i in used]),
                         "B": self._truncated(self.path_b, [texts_en[i] for i in used])}
            t = tick("decision", t)

            objects: list[dict] = []
            instances: list[tuple[str, float]] | None = None
            if self.use_yolo:
                from semconsist.explain import detect_instances, objects_from_instances

                # One low-threshold pass: the chips use boxes above 0.35, the explanation all of them.
                instances = detect_instances(image)
                objects = mark_mentions(objects_from_instances(instances), text_uk)
                t = tick("detect", t)

            clause_rows = [{"text_uk": c, "text_en": texts_en[index[c]], "p_a": round(float(p_a[index[c]]), 4),
                            "p_b": round(float(p_b[index[c]]), 4)} for c in clauses]
            explanation = self._explain(text_uk, img_a, img_b, decision["verdict"], instances, clause_rows,
                                        texts_en[0], probes)
            t = tick("explain", t)
            trap_proof = self._trap_proof(text_uk, texts_en[0], score_a, score_b)

        def row(text: str) -> dict:
            i = index[text]
            return {"text_uk": text, "text_en": texts_en[i], "p_a": round(float(p_a[i]), 4),
                    "p_b": round(float(p_b[i]), 4)}

        def weakest(key: str) -> dict | None:
            if len(clause_rows) < 2:
                return None
            i = int(np.argmin([row[key] for row in clause_rows]))
            return {"index": i, "text_uk": clause_rows[i]["text_uk"], "text_en": clause_rows[i]["text_en"],
                    "p": clause_rows[i][key]}

        verdict = decision["verdict"]
        doubt = False
        if verdict != "consistent" and score_a - score_b > AGREEMENT_GAP:
            with self._lock:
                doubt = self._translation_doubt([texts_uk[i] for i in used], extra)
        result = {
            "verdict": verdict,
            "verdict_uk": config.VERDICTS_UK[verdict],
            "p_a": round(score_a, 4),
            "p_b": round(score_b, 4),
            "p_a_whole": round(float(p_a[0]), 4),
            "p_b_whole": round(float(p_b[0]), 4),
            "aggregation": "min_sentences" if sentences else "whole",
            "sentences": [{**row(sent), **({"pronoun": antecedents[sent][0], "antecedent": antecedents[sent][1]}
                                           if sent in antecedents else {})} for sent in sentences],
            "truncated": truncated,
            "p_final": round(float(decision["p_final"]), 4),
            "disagreement": round(float(decision["disagreement"]), 4),
            "reason": decision.get("reason"),
            "reason_uk": decision.get("reason_uk", ""),
            # Abstention: uncertainty > 1 means "unsure"; the rule, its extra inputs and their values.
            "uncertainty": (round(float(decision["uncertainty"]), 4) if decision.get("uncertainty") is not None
                            else None),
            "uncertainty_rule": getattr(self.decision, "uncertainty", None),
            "rule_uk": self.rule_uk(),
            "required_extra": self.required_extra(),
            "extra_features": {k: round(float(v), 4) for k, v in extra.items()},
            "text_uk": text_uk,
            "text_en": texts_en[0],
            "clauses": clause_rows,
            "weakest_clause_a": weakest("p_a"),
            "weakest_clause_b": weakest("p_b"),
            "objects": objects,
            "missing_objects": mentioned_but_missing(objects, text_uk) if self.use_yolo else [],
            "findings": explanation["findings"],
            "confirmed": explanation["confirmed"],
            "unconfirmed": explanation.get("unconfirmed", []),
            "translation_doubt": bool(doubt),
            # Words whose distinction the translator provably loses (None: not checked - the paths do not
            # disagree in the direction a translation trap would explain).
            "trap_proof": trap_proof,
            "findings_source": explanation.get("params_source"),
            "thresholds": self.thresholds(),
            "mode": self.mode,
            "path_modes": {"A": self.path_a.mode, "B": self.path_b.mode},
            "path_b_backbone": self._path_b_backbone(),
            "path_b_backbone_uk": config.PATH_B_BACKBONE_UK.get(self._path_b_backbone(), self._path_b_backbone()),
        }
        result["explanation_uk"] = build_explanation(result)
        # Binary conclusion + reliability for the web page; the decision module's verdict above is unchanged.
        result.update(presentation_fields(result))
        timings["total"] = round(1000 * (time.perf_counter() - t_start))
        result["timings_ms"] = timings
        return result
