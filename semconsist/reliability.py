"""Reliability of the binary conclusion ("Надійність висновку: висока / знижена").

The decision module fuses path A (SigLIP 2 on the Ukrainian description) and path B (NLLB-200 translation +
SigLIP 2 or CLIP on the English text) into one probability ``p_final`` and may abstain ("unsure") inside the gray
zone around the decision threshold. The web app never abstains: its conclusion is always the side of the decision
threshold that ``p_final`` falls on ("відповідає" when ``p_final >= threshold``), and it says how far that
conclusion can be trusted.

Reliability is HIGH when all of these hold:

1. both paths are on the same side of the decision threshold as the conclusion (the two independent readings of
   the description - in Ukrainian and through the English translation - support it);
2. the fused probability is outside the gray zone ``(tau_low, tau_high)`` and the decision module did not abstain
   (with the default confidence rule the two are the same; a soft / learned rule may also abstain because of the
   paths' disagreement or the translator's doubt, which the page lists as a separate unmet condition);
3. for "не відповідає" only: at least one concrete mismatch was confirmed by both paths - a word-level finding
   with ``evidence == "both"``, or a part of the description (clause) that both paths reject while the rest fits -
   or both paths score the description very low (``max(pA, pB) <= VERY_LOW``).

Otherwise it is REDUCED, with one main reason, chosen in this order:

* ``one_path_missing``  - the score of a path is unavailable (never in the live pipeline: path B falls back to
  zero-shot);
* ``translation_doubt`` - the abstention rule blamed NLLB's own low confidence (soft / learned rules only);
* ``translation_trap``  - path A sees a problem that path B cannot see, because a word that matters
  ("блакитний") gets the same English translation as its alternative ("синій" -> "blue"); the caller passes
  ``trap`` only when that was proven by translating both variants;
* ``paths_differ``      - the paths are on different sides of the threshold (or the decision module abstained
  because of their disagreement);
* ``near_threshold``    - the fused probability is in the gray zone, or both paths contradict the fused side;
* ``one_path_only`` / ``detector_only`` - "не відповідає", but the mismatches found were seen by one path only
  (or only by the object detector);
* ``no_concrete_finding`` - "не відповідає" without any concrete mismatch and without very low scores.

Everything here is a pure function of numbers and plain dicts, so the same rule is applied by the web app
(:mod:`semconsist.pipeline`) and by the offline evaluation (``scripts/eval_reliability.py``).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Iterable, Mapping

# Both paths at or below this probability: the description is clearly unrelated to the image. On the decision
# split of the 6000-image run (calibration data, never the test splits) 97.5 % of such pairs were wrong descriptions.
VERY_LOW = 0.15
# Gray zone used when the decision module reports no zone of its own (threshold +- this margin).
DEFAULT_GRAY_MARGIN = 0.1
# Findings that point at one detail of the text (the same set as semconsist.explain.WORD_KINDS).
WORD_KINDS = ("color", "number", "object", "action", "count", "missing_object")

LEVELS = ("high", "reduced")
VERDICTS = ("consistent", "inconsistent")

REASONS_UK = {
    "agree": "обидва шляхи перевірки дійшли того самого висновку, а оцінка далека від межі рішення",
    "agree_confirmed": "обидва шляхи дійшли того самого висновку й обидва підтвердили, що саме не так",
    "agree_very_low": "обидва шляхи оцінили опис дуже низько",
    "translation_doubt": "перекладач сам сумнівається у своєму перекладі, тож шляху через переклад важко довіряти",
    "translation_trap": "слово в перекладі втрачає свій відтінок, тож англійський шлях не бачить різниці",
    "paths_differ": "шляхи перевірки оцінили опис по-різному",
    "near_threshold": "оцінка близька до межі рішення",
    "one_path_only": "невідповідність помітив лише один шлях",
    "detector_only": "невідповідність помітив лише детектор об'єктів, а не шляхи перевірки",
    "no_concrete_finding": "не вдалося вказати, що саме не так",
    "one_path_missing": "один зі шляхів перевірки недоступний",
}
# The conditions of HIGH as the result page lists them («Умови високої надійності»).
CHECK_PATHS_UK = "Обидва шляхи підтримують висновок"
CHECK_PATHS_MISSING_UK = "Доступні обидва шляхи перевірки"
CHECK_ZONE_UK = "Оцінка поза сірою зоною біля межі рішення"
CHECK_MODULE_UK = {  # the decision module abstained although the score is outside the gray zone
    "disagreement": "Модуль рішень не вагався через розбіжність шляхів",
    "translation": "Модуль рішень не сумнівався в перекладі",
}
CHECK_MODULE_OTHER_UK = "Модуль рішень не вагався з висновком"
CHECK_CONFIRMED_UK = "Обидва шляхи підтвердили конкретну невідповідність"
CHECK_VERY_LOW_UK = "Обидва шляхи оцінили опис дуже низько"
CONCLUSION_UK = {
    ("consistent", "high"): "Висновок: опис відповідає зображенню.",
    ("inconsistent", "high"): "Висновок: опис не відповідає зображенню.",
    ("consistent", "reduced"): "Висновок: опис, найімовірніше, відповідає зображенню.",
    ("inconsistent", "reduced"): "Висновок: опис, найімовірніше, не відповідає зображенню.",
}
VERDICT_UK = {"consistent": "відповідає", "inconsistent": "не відповідає"}
LEVEL_UK = {"high": "висока", "reduced": "знижена"}


@dataclass(frozen=True)
class Reliability:
    """The binary conclusion and how far it can be trusted."""

    verdict: str                # "consistent" / "inconsistent": the side of the decision threshold
    level: str                  # "high" / "reduced"
    reason: str                 # key of REASONS_UK
    reason_uk: str              # the main reason, one short Ukrainian clause (no final full stop)
    paths_agree: bool           # both paths are available and on the same side of the threshold
    side_a: bool | None         # path A says "відповідає" (pA >= threshold); None when path A is unavailable
    side_b: bool | None         # path B says "відповідає"; None when path B is unavailable
    in_gray_zone: bool          # condition 2 fails: the decision module abstained or p_final is inside the zone
    confirmed_by_both: bool     # a concrete mismatch (word or clause) confirmed by both paths
    very_low: bool              # both paths <= VERY_LOW
    checks: list = field(default_factory=list)  # [(Ukrainian statement, bool)] - the conditions of HIGH
    outside_zone: bool = True   # p_final is outside the gray zone (what the score track on the page shows)
    paths_available: bool = True  # both path scores are known

    @property
    def high(self) -> bool:
        return self.level == "high"

    def as_dict(self) -> dict:
        return asdict(self)


def _f(value, default: float | None = None) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def gray_zone(threshold: float, tau_low=None, tau_high=None) -> tuple[float, float]:
    """(low, high) of the gray zone; the decision module answers only when p <= low or p >= high."""
    low, high = _f(tau_low), _f(tau_high)
    if low is None or high is None:
        low, high = threshold - DEFAULT_GRAY_MARGIN, threshold + DEFAULT_GRAY_MARGIN
    return max(0.0, min(low, threshold)), min(1.0, max(high, threshold))


def word_mismatches(findings: Iterable[Mapping] | None) -> list[Mapping]:
    """Word-level mismatch findings (what the page lists under «Що саме не так»)."""
    return [f for f in findings or [] if isinstance(f, Mapping) and f.get("kind") in WORD_KINDS
            and (f.get("status") or "mismatch") == "mismatch"]


def confirmed_by_both(findings: Iterable[Mapping] | None) -> bool:
    """A concrete mismatch both paths agree on: a word-level finding or a rejected part of the description."""
    for f in findings or []:
        if not isinstance(f, Mapping) or f.get("evidence") != "both":
            continue
        word = f.get("kind") in WORD_KINDS and (f.get("status") or "mismatch") == "mismatch"
        if word or f.get("kind") == "clause":
            return True
    return False


def lower_first(word: str | None) -> str:
    """"Блакитний" (the first word of the description) -> "блакитний"; abbreviations stay as they are."""
    word = (word or "").strip()
    return word[:1].lower() + word[1:] if word[:1].isupper() and word[1:2].islower() else word


def trap_reason_uk(trap: Mapping | None) -> str:
    """«слово «X» в перекладі стає «Y», як і «Z», тож англійський шлях не бачить різниці» (as much as the trap
    tells)."""
    if not trap or not trap.get("word_uk"):
        return REASONS_UK["translation_trap"]
    word, english, partner = lower_first(trap.get("word_uk")), trap.get("word_en"), lower_first(trap.get("partner_uk"))
    if english and partner and partner != word:
        return (f"слово «{word}» в перекладі стає «{english}», як і «{partner}», тож англійський шлях не бачить "
                "різниці")
    if english:
        return f"слово «{word}» в перекладі стає «{english}», тож англійський шлях не бачить різниці"
    if partner:
        return f"слова «{word}» і «{partner}» в перекладі збігаються, тож англійський шлях не бачить різниці"
    return f"слово «{word}» в перекладі втрачає свій відтінок, тож англійський шлях не бачить різниці"


def _trap_from_finding(finding: Mapping) -> dict:
    return {"word_uk": finding.get("word_uk"), "word_en": None, "partner_uk": finding.get("suggestion_uk")}


def assess(p_a: float, p_b: float, p_final: float, threshold: float | None = 0.5, tau_low: float | None = None,
           tau_high: float | None = None, *, findings: Iterable[Mapping] | None = None, trap: Mapping | None = None,
           decision_verdict: str | None = None, decision_reason: str | None = None,
           very_low: float = VERY_LOW) -> Reliability:
    """Binary conclusion and its reliability for one description (see the module docstring for the rule).

    ``findings`` are the word-level explanation items (``kind``, ``status``, ``evidence``, ``b_note``); ``None``
    means no explanation was computed. ``trap`` is ``{"word_uk", "word_en", "partner_uk"}`` for a word whose
    distinction English loses - proven by translating both variants (``None`` when there is none or no proof).
    ``decision_verdict`` / ``decision_reason`` are the decision module's own answer ("unsure" -> condition 2 fails;
    reason "gray_zone" / "disagreement" / "translation"). A missing or non-finite path score makes that path
    unavailable (reason ``one_path_missing``), never a score of 0.
    """
    threshold = _f(threshold, 0.5)
    p_a, p_b = _f(p_a), _f(p_b)
    known = [p for p in (p_a, p_b) if p is not None]
    available = len(known) == 2
    p_final = _f(p_final, sum(known) / len(known) if known else threshold)
    verdict = "consistent" if p_final >= threshold else "inconsistent"
    side = verdict == "consistent"
    side_a = None if p_a is None else p_a >= threshold
    side_b = None if p_b is None else p_b >= threshold
    paths_agree = available and side_a == side_b
    supported = paths_agree and side_a == side
    low, high = gray_zone(threshold, tau_low, tau_high)
    outside_zone = not (low < p_final < high)
    abstained = decision_verdict == "unsure"
    # Condition 2: the decision module did not abstain and the score is outside the zone. With the confidence rule
    # the two coincide; a soft / learned rule may also abstain for the paths' disagreement or the translator's doubt.
    in_gray = abstained or not outside_zone
    mismatches = word_mismatches(findings)
    confirmed = confirmed_by_both(findings)
    very = available and max(p_a, p_b) <= very_low
    same_translation = next((f for f in mismatches if f.get("b_note") == "same_translation"), None)

    checks = [(CHECK_PATHS_UK if available else CHECK_PATHS_MISSING_UK, supported),
              (CHECK_ZONE_UK, outside_zone)]
    if abstained and outside_zone:  # the listed conditions must explain the reduced reliability
        checks.append((CHECK_MODULE_UK.get(decision_reason, CHECK_MODULE_OTHER_UK), False))
    if verdict == "inconsistent":
        checks.append((CHECK_VERY_LOW_UK if very and not confirmed else CHECK_CONFIRMED_UK, confirmed or very))

    def result(level: str, reason: str, reason_uk: str | None = None) -> Reliability:
        return Reliability(verdict=verdict, level=level, reason=reason, reason_uk=reason_uk or REASONS_UK[reason],
                           paths_agree=paths_agree, side_a=side_a, side_b=side_b, in_gray_zone=in_gray,
                           confirmed_by_both=confirmed, very_low=very, checks=checks, outside_zone=outside_zone,
                           paths_available=available)

    if not available:
        return result("reduced", "one_path_missing")
    if abstained and decision_reason == "translation":
        return result("reduced", "translation_doubt")
    if not paths_agree:
        if trap and not side_a and side_b:  # path A sees a problem the translation hides
            return result("reduced", "translation_trap", trap_reason_uk(trap))
        return result("reduced", "paths_differ")
    if abstained and decision_reason == "disagreement":
        return result("reduced", "paths_differ")
    if in_gray or side_a != side:
        return result("reduced", "near_threshold")
    if verdict == "consistent":
        return result("high", "agree")
    if confirmed:
        return result("high", "agree_confirmed")
    if very:
        return result("high", "agree_very_low")
    if same_translation is not None:
        return result("reduced", "translation_trap", trap_reason_uk(trap or _trap_from_finding(same_translation)))
    if any(f.get("evidence") in ("A", "B") for f in mismatches):
        return result("reduced", "one_path_only")
    if mismatches:
        return result("reduced", "detector_only")
    return result("reduced", "no_concrete_finding")


def conclusion_uk(verdict: str, level: str) -> str:
    """«Висновок: опис (найімовірніше,) (не) відповідає зображенню.»"""
    return CONCLUSION_UK[(verdict, level)]


def reliability_line_uk(rel: Reliability) -> str:
    """«Надійність висновку: висока — <reason>.»"""
    return f"Надійність висновку: {LEVEL_UK[rel.level]} — {rel.reason_uk}."
