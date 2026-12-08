"""Reliability of the binary conclusion on the test splits ("Надійність висновку: висока / знижена").

The web page always gives a binary conclusion (the side of the decision threshold) and marks it as highly reliable
only when both paths agree with it, the fused probability is outside the gray zone and - for "не відповідає" - a
concrete mismatch is confirmed by both paths or both paths score the description very low
(:func:`semconsist.reliability.assess`). This script applies exactly that rule to the scored test pairs and measures,
per test split:

* the share of conclusions with high reliability;
* the accuracy of the binary conclusion - overall, with high and with reduced reliability, and the difference
  (percentile-bootstrap 95 % confidence intervals);
* the same share of the most confident conclusions of the decision module alone (ranked by the probability of the
  predicted class) - does the agreement of the two paths add anything beyond the fused confidence at equal coverage?
* the main reasons of reduced reliability and how translation traps are labelled, including the precision of the
  reason «слово-пастка» (the share of conclusions with that reason that are real traps). As on the site, a trap is
  named only when proven: here from translations the experiment already made (the description and the sentence
  with the partner word must both be in ``scored_pairs.parquet``).

Two modes:

* ``all``       - every test pair of ``scored_pairs.parquet``, without the word-level explanation (it needs the image
                  models): for "не відповідає" high reliability then requires very low scores of both paths;
* ``explained`` - the test pairs of ``explain_test_rows.csv`` (``scripts/eval_explanations.py``: correct descriptions
                  and descriptions with one changed word) with the explanation's top finding, as the site shows it.
                  Clause-level findings are not stored there, so this mode slightly underestimates high reliability.

Nothing is fitted here: the decision module comes from ``decision.joblib`` (fitted on the decision split) and the rule's
constants were fixed beforehand. Writes ``metrics_reliability.csv`` and ``summary_reliability.md`` (Ukrainian).

    python scripts/eval_reliability.py
    python scripts/eval_reliability.py --scored some/scored_pairs.parquet --decision some/decision.joblib --out-dir /tmp/x
"""
from __future__ import annotations

import argparse
import logging
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Mapping

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from semconsist import config, reliability  # noqa: E402

log = logging.getLogger("eval_reliability")

TEST_SPLITS = ("test_multi30k", "test_xm3600")
SPLIT_UK_FALLBACK = {"test_multi30k": "Multi30K, тест 2016 (Flickr)", "test_xm3600": "Crossmodal-3600 (українські описи)"}
MODES_UK = {"all": "усі тестові пари (без пояснень)", "explained": "пари з поясненнями «що саме не так»"}
GROUPS_UK = {
    "all": "усі пари",
    "verdict_consistent": "висновок «відповідає»",
    "verdict_inconsistent": "висновок «не відповідає»",
    "correct_descriptions": "правильні описи",
    "wrong_descriptions": "хибні описи",
    "translation_trap": "пастки перекладу",
}
METRICS_UK = {
    "share_high": "Частка висновків з високою надійністю",
    "accuracy": "Точність усіх висновків",
    "accuracy_high": "Точність висновків з високою надійністю",
    "accuracy_reduced": "Точність висновків зі зниженою надійністю",
    "accuracy_gap": "Різниця точності: висока − знижена",
    "accuracy_confident_same_share": "Точність тієї самої частки найвпевненіших висновків (лише модуль рішень)",
    "gap_vs_confident": "Різниця: висока надійність − найвпевненіші висновки",
    "trap_reason_precision": "Серед висновків із причиною «слово-пастка» — справжні пастки",
}
REASON_METRIC_UK = "Частка причини серед висновків зі зниженою надійністю"

# --------------------------------------------------------------------------------------------- labels


def split_names() -> dict:
    try:
        from semconsist.evaluate import SPLIT_UK

        return {**SPLIT_UK_FALLBACK, **SPLIT_UK}
    except Exception:  # plotting libraries missing
        return dict(SPLIT_UK_FALLBACK)


def _pct(value: float, digits: int = 1) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{100 * float(value):.{digits}f}".replace(".", ",") + " %"


def _pp(value: float, digits: int = 1) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    sign = "+" if value > 0 else ("−" if value < 0 else "")
    return f"{sign}{abs(100 * float(value)):.{digits}f}".replace(".", ",") + " п. п."


# --------------------------------------------------------------------------------------------- the rule


def translation_lookup(frame: pd.DataFrame) -> dict[str, str]:
    """text_uk -> text_en of every scored pair: the NLLB translations the experiment already made."""
    if not {"text_uk", "text_en"} <= set(frame.columns):
        return {}
    sub = frame.dropna(subset=["text_uk", "text_en"])
    return dict(zip(sub["text_uk"].astype(str), sub["text_en"].astype(str)))


def trap_proof(text_uk: str, translations: Mapping[str, str]) -> list[dict]:
    """The proof the live check makes (:func:`semconsist.pipeline.prove_translation_traps`), from translations that
    already exist: the description and the same sentence with the partner word must both have been translated.
    Without the partner's translation nothing is proven (the reason then stays "шляхи оцінили опис по-різному")."""
    from semconsist.explain import sentence_spans
    from semconsist.pipeline import prove_translation_traps

    def translate(texts):
        return [translations[t] for t in texts]  # KeyError: this translation was never made

    try:
        return prove_translation_traps(sentence_spans(text_uk), translate)
    except KeyError:
        return []


def apply_rule(frame: pd.DataFrame, decision, findings: dict | None = None, traps: bool = True,
               translations: Mapping[str, str] | None = None) -> pd.DataFrame:
    """Binary conclusion and reliability of every pair (columns pA, pB, label, text_uk, text_en, pair_id).

    ``findings`` maps pair_id -> list of finding dicts (explained mode); None = no explanation. Translation traps
    (they only change the stated reason) are proven like the live check does, for pairs where path A rejects what
    path B accepts, from ``translations`` (text_uk -> text_en; default: the translations of ``frame``).
    """
    from semconsist.features import extra_from_frame

    res = decision.decide_batch(frame["pA"].to_numpy(float), frame["pB"].to_numpy(float), extra_from_frame(frame))
    pol = decision.policy
    threshold, tau_low, tau_high = float(pol.threshold), float(pol.tau_low), float(pol.tau_high)
    rows = []
    trap_of = None
    if traps:
        try:
            from semconsist.pipeline import translation_trap

            trap_of = translation_trap
        except Exception as exc:  # morphology tools missing: reasons without the trap wording
            log.warning("Translation traps unavailable: %s", exc)
    if trap_of is not None and translations is None:
        translations = translation_lookup(frame)
    for i, r in enumerate(frame.itertuples(index=False)):
        p_a, p_b = float(r.pA), float(r.pB)
        found = None if findings is None else findings.get(r.pair_id, [])
        trap = None
        if trap_of is not None and p_a < threshold <= p_b:
            text_uk = str(getattr(r, "text_uk", "") or "")
            trap = trap_of({"text_uk": text_uk, "text_en": getattr(r, "text_en", ""), "findings": found or [],
                            "trap_proof": trap_proof(text_uk, translations or {})})
        rel = reliability.assess(p_a, p_b, float(res["p_final"][i]), threshold, tau_low, tau_high, findings=found,
                                 trap=trap, decision_verdict=str(res["verdict"][i]), decision_reason=str(res["reason"][i]))
        rows.append({"pair_id": r.pair_id, "verdict": rel.verdict, "level": rel.level, "reason": rel.reason,
                     "paths_agree": rel.paths_agree, "in_gray_zone": rel.in_gray_zone,
                     "decision_verdict": str(res["verdict"][i]), "p_final": float(res["p_final"][i])})
    out = pd.DataFrame(rows)
    out["high"] = out["level"] == "high"
    out["label"] = frame["label"].to_numpy()
    out["neg_type"] = frame["neg_type"].to_numpy() if "neg_type" in frame.columns else "none"
    # Defined for labelled pairs only (correct = 1, wrong = 0); translation traps carry no label.
    out["correct"] = (out["verdict"] == "consistent") == (out["label"] == config.LABEL_CONSISTENT)
    p = out["p_final"].to_numpy(float)
    out["confidence"] = np.where(p >= threshold, p, 1.0 - p)
    return out


def findings_from_rows(rows: pd.DataFrame) -> dict:
    """pair_id -> [top finding] from explain_test_rows.csv (the top finding is a both-paths one whenever any is).

    The word of the finding is the first «quoted» phrase of its message ("в описі «біжать», а на фото ..."), so that a
    proven translation trap in another word is not named as the reason (as on the site).
    """
    out = {}
    for r in rows.itertuples(index=False):
        kind, evidence = getattr(r, "top_kind", None), getattr(r, "top_evidence", None)
        if isinstance(kind, str) and isinstance(evidence, str):
            message = getattr(r, "top_message", None)
            quoted = re.search(r"«([^»]+)»", message) if isinstance(message, str) else None
            out[r.pair_id] = [{"kind": kind, "status": "mismatch", "evidence": evidence,
                               "word_uk": quoted.group(1) if quoted else None}]
        else:
            out[r.pair_id] = []
    return out


# --------------------------------------------------------------------------------------------- statistics


def _top_share(conf: np.ndarray, k: int) -> np.ndarray:
    """Mask of the k most confident items (stable order for ties)."""
    mask = np.zeros(conf.shape[0], dtype=bool)
    if k > 0:
        mask[np.argsort(-conf, kind="stable")[:k]] = True
    return mask


def point_metrics(correct: np.ndarray, high: np.ndarray, conf: np.ndarray) -> dict:
    n_high = int(high.sum())
    top = _top_share(conf, n_high)
    acc_high = float(correct[high].mean()) if n_high else float("nan")
    acc_red = float(correct[~high].mean()) if n_high < len(high) else float("nan")
    acc_conf = float(correct[top].mean()) if n_high else float("nan")
    return {"share_high": float(high.mean()) if len(high) else float("nan"),
            "accuracy": float(correct.mean()) if len(correct) else float("nan"),
            "accuracy_high": acc_high, "accuracy_reduced": acc_red, "accuracy_gap": acc_high - acc_red,
            "accuracy_confident_same_share": acc_conf, "gap_vs_confident": acc_high - acc_conf}


def bootstrap(correct: np.ndarray, high: np.ndarray, conf: np.ndarray, n_boot: int = 1000, seed: int = 42,
              chunk: int = 50) -> dict:
    """Percentile-bootstrap 95 % intervals of every point metric (pairs resampled with replacement)."""
    n = len(correct)
    keys = list(point_metrics(correct[:1], high[:1], conf[:1]))
    if n == 0 or n_boot <= 0:
        return {k: (float("nan"), float("nan")) for k in keys}
    rng = np.random.default_rng(seed)
    samples = {k: [] for k in keys}
    done = 0
    while done < n_boot:
        m = min(chunk, n_boot - done)
        idx = rng.integers(0, n, size=(m, n))
        for row in idx:
            vals = point_metrics(correct[row], high[row], conf[row])
            for k in keys:
                samples[k].append(vals[k])
        done += m
    out = {}
    for k, vals in samples.items():
        v = np.asarray(vals, dtype=float)
        v = v[np.isfinite(v)]
        out[k] = (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) if v.size else (float("nan"), float("nan"))
    return out


LABELS = (config.LABEL_CONSISTENT, config.LABEL_INCONSISTENT)


def _mean_ci(values: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    if len(values) == 0 or n_boot <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.array([values[rng.integers(0, len(values), len(values))].mean() for _ in range(n_boot)])
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize(scored: pd.DataFrame, split: str, mode: str, n_boot: int, seed: int) -> list[dict]:
    """Metric rows of one split and mode.

    Accuracy needs a label: only correct (1) and wrong (0) descriptions are evaluated, like the main test tables.
    Translation traps have no label (the right answer is "not sure"), so for them only the share of conclusions with
    high reliability is reported - the lower, the better.
    """
    base = {"split": split, "mode": mode, "mode_uk": MODES_UK[mode]}
    labeled = scored[scored["label"].isin(LABELS)]
    groups = {
        "all": np.ones(len(labeled), dtype=bool),
        "verdict_consistent": (labeled["verdict"] == "consistent").to_numpy(),
        "verdict_inconsistent": (labeled["verdict"] == "inconsistent").to_numpy(),
        "correct_descriptions": (labeled["label"] == config.LABEL_CONSISTENT).to_numpy(),
        "wrong_descriptions": (labeled["label"] == config.LABEL_INCONSISTENT).to_numpy(),
    }
    rows = []
    for group, mask in groups.items():
        part = labeled[mask]
        if part.empty:
            continue
        correct, high = part["correct"].to_numpy(bool), part["high"].to_numpy(bool)
        conf = part["confidence"].to_numpy(float)
        point = point_metrics(correct, high, conf)
        ci = bootstrap(correct, high, conf, n_boot if len(part) >= 20 else 0, seed)
        sizes = {"share_high": len(part), "accuracy": len(part), "accuracy_high": int(high.sum()),
                 "accuracy_reduced": int((~high).sum()), "accuracy_gap": len(part),
                 "accuracy_confident_same_share": int(high.sum()), "gap_vs_confident": len(part)}
        for metric, value in point.items():
            low, up = ci[metric]
            rows.append({**base, "group": group, "group_uk": GROUPS_UK[group], "metric": metric,
                         "metric_uk": METRICS_UK[metric], "value": value, "ci_low": low, "ci_high": up,
                         "n": sizes[metric]})
        if group == "all":
            reduced = part[~part["high"]]
            for reason, count in reduced["reason"].value_counts().items():
                rows.append({**base, "group": group, "group_uk": GROUPS_UK[group], "metric": f"reason:{reason}",
                             "metric_uk": f"{REASON_METRIC_UK}: {reliability.REASONS_UK.get(reason, reason)}",
                             "value": count / len(reduced), "ci_low": float("nan"), "ci_high": float("nan"),
                             "n": int(count)})
    traps = scored[scored["neg_type"] == "translation_trap"]
    if len(traps):
        high = traps["high"].to_numpy(float)
        low, up = _mean_ci(high, n_boot if len(traps) >= 20 else 0, seed)
        rows.append({**base, "group": "translation_trap", "group_uk": GROUPS_UK["translation_trap"],
                     "metric": "share_high", "metric_uk": METRICS_UK["share_high"], "value": float(high.mean()),
                     "ci_low": low, "ci_high": up, "n": len(traps)})
        named = (traps["reason"] == "translation_trap").to_numpy(float)
        rows.append({**base, "group": "translation_trap", "group_uk": GROUPS_UK["translation_trap"],
                     "metric": "share_trap_reason", "metric_uk": "Частка, де причиною названо слово-пастку",
                     "value": float(named.mean()), "ci_low": float("nan"), "ci_high": float("nan"), "n": len(traps)})
    # Precision of the reason: of all conclusions whose reason names a translation trap, how many are real traps.
    labelled_trap = scored[scored["reason"] == "translation_trap"]
    if len(labelled_trap):
        real = (labelled_trap["neg_type"] == "translation_trap").to_numpy(float)
        low, up = _mean_ci(real, n_boot if len(real) >= 20 else 0, seed)
        rows.append({**base, "group": "translation_trap", "group_uk": GROUPS_UK["translation_trap"],
                     "metric": "trap_reason_precision", "metric_uk": METRICS_UK["trap_reason_precision"],
                     "value": float(real.mean()), "ci_low": low, "ci_high": up, "n": len(real)})
    return rows


# --------------------------------------------------------------------------------------------- report


def _cell(df: pd.DataFrame, split: str, mode: str, metric: str, group: str = "all") -> dict | None:
    hit = df[(df["split"] == split) & (df["mode"] == mode) & (df["group"] == group) & (df["metric"] == metric)]
    return None if hit.empty else hit.iloc[0].to_dict()


def _with_ci(cell: dict | None, fmt=_pct) -> str:
    if not cell:
        return "—"
    text = fmt(cell["value"])
    low, high = cell.get("ci_low"), cell.get("ci_high")
    if low is not None and high is not None and math.isfinite(float(low)) and math.isfinite(float(high)):
        text += f" [{fmt(low)}; {fmt(high)}]"
    return text


def render_summary(metrics: pd.DataFrame, meta: dict) -> str:
    names = split_names()
    lines = ["# Надійність висновку", "",
             f"Сформовано автоматично ({meta['date']}) скриптом `scripts/eval_reliability.py`.", "",
             "Сайт завжди дає двійковий висновок — «опис відповідає зображенню» або «не відповідає» (бік порогу рішення, "
             "на який потрапляє підсумкова оцінка) — і позначає його надійність. Надійність **висока**, коли обидва шляхи "
             "(напряму українською і через переклад) з того самого боку порогу, що й висновок, підсумкова оцінка поза "
             "сірою зоною, а для «не відповідає» — обидва шляхи підтвердили конкретну невідповідність або обидва оцінили "
             f"опис дуже низько (не вище {_pct(reliability.VERY_LOW, 0)}). Інакше надійність **знижена**.", "",
             "Тут те саме правило застосовано до тестових пар. Модуль рішень — "
             f"`{meta['decision']}` (підібраний лише на калібрувальній вибірці), бали шляхів — `{meta['scored']}`. "
             f"У квадратних дужках — 95 % довірчий інтервал (бутстреп, {meta['n_boot']} повторів).", "",
             "Режим «усі тестові пари» не має пояснень «що саме не так» (для них потрібні моделі зображень), тож висновок "
             "«не відповідає» там отримує високу надійність лише за дуже низьких оцінок обох шляхів. Режим «пари з "
             "поясненнями» бере верхню знахідку з `explain_test_rows.csv` (правильні описи й описи з однією заміненою "
             "деталлю).", "",
             "## Точність висновків з високою та зі зниженою надійністю", "",
             "| Вибірка | Пари | Частка з високою надійністю | Точність: висока | Точність: знижена | Різниця | "
             "Та сама частка найвпевненіших висновків |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for split in meta["splits"]:
        for mode in meta["modes"]:
            share = _cell(metrics, split, mode, "share_high")
            if share is None:
                continue
            lines.append(f"| {names.get(split, split)} | {MODES_UK[mode]} ({int(share['n'])}) | {_with_ci(share)} | "
                         f"{_with_ci(_cell(metrics, split, mode, 'accuracy_high'))} | "
                         f"{_with_ci(_cell(metrics, split, mode, 'accuracy_reduced'))} | "
                         f"{_with_ci(_cell(metrics, split, mode, 'accuracy_gap'), _pp)} | "
                         f"{_with_ci(_cell(metrics, split, mode, 'accuracy_confident_same_share'))} |")
    lines += ["", "Останній стовпець — точність тієї самої кількості висновків, вибраних лише за впевненістю модуля "
              "рішень (ймовірністю вибраного висновку), без умови згоди шляхів. Якщо точність висновків з високою "
              "надійністю не вища, згода шляхів не додає інформації понад саму впевненість.", ""]

    lines += ["## За видом висновку", "", "| Вибірка | Режим | Висновок | Частка з високою надійністю | Точність: висока | "
              "Точність: знижена |", "|---|---|---|---:|---:|---:|"]
    for split in meta["splits"]:
        for mode in meta["modes"]:
            for group in ("verdict_consistent", "verdict_inconsistent"):
                share = _cell(metrics, split, mode, "share_high", group)
                if share is None:
                    continue
                lines.append(f"| {names.get(split, split)} | {MODES_UK[mode]} | {GROUPS_UK[group]} ({int(share['n'])}) | "
                             f"{_with_ci(share)} | {_with_ci(_cell(metrics, split, mode, 'accuracy_high', group))} | "
                             f"{_with_ci(_cell(metrics, split, mode, 'accuracy_reduced', group))} |")
    lines.append("")

    trap_rows = [(split, _cell(metrics, split, "all", "share_high", "translation_trap"),
                  _cell(metrics, split, "all", "share_high", "correct_descriptions")) for split in meta["splits"]]
    trap_rows = [t for t in trap_rows if t[1] is not None]
    if trap_rows:
        lines += ["## Пастки перекладу", "",
                  "Пастка — хибний опис, де слово замінено на інше, яке англійською перекладається так само "
                  "(«синій» → «блакитний», обидва *blue*). Для пасток бажано, щоб надійність була зниженою.", "",
                  "Причину «слово «X» в перекладі стає «Y»» сайт називає лише з доказом: речення з парним словом "
                  "теж перекладено, і обидва переклади збігаються. Тут доказ береться з перекладів, які експеримент "
                  "уже має; без перекладу парного речення причина лишається «шляхи оцінили опис по-різному». "
                  "Передостанній стовпець — яка частка висновків із цією причиною справді є пастками.", "",
                  "| Вибірка | Пасток | Частка з високою надійністю: пастки | Причиною названо слово-пастку | "
                  "Причина «слово-пастка» влучна | Частка з високою надійністю: правильні описи |",
                  "|---|---:|---:|---:|---:|---:|"]
        for split, trap, ok in trap_rows:
            named = _cell(metrics, split, "all", "share_trap_reason", "translation_trap")
            precision = _cell(metrics, split, "all", "trap_reason_precision", "translation_trap")
            precision_text = f"{_with_ci(precision)} (n = {int(precision['n'])})" if precision else "—"
            lines.append(f"| {names.get(split, split)} | {int(trap['n'])} | {_with_ci(trap)} | "
                         f"{_pct(named['value']) if named else '—'} | {precision_text} | {_with_ci(ok)} |")
        lines.append("")

    lines += ["## Головні причини зниженої надійності", "", "| Вибірка | Режим | Причина | Частка серед знижених |",
              "|---|---|---|---:|"]
    reasons = metrics[metrics["metric"].str.startswith("reason:")]
    for r in reasons.itertuples(index=False):
        reason = reliability.REASONS_UK.get(r.metric.split(":", 1)[1], r.metric)
        lines.append(f"| {names.get(r.split, r.split)} | {MODES_UK[r.mode]} | {reason} | {_pct(r.value)} ({int(r.n)}) |")
    lines += ["", "## Висновок (сформовано автоматично)", ""]
    for split in meta["splits"]:
        gap = _cell(metrics, split, "all", "accuracy_gap")
        vs = _cell(metrics, split, "all", "gap_vs_confident")
        high, red = _cell(metrics, split, "all", "accuracy_high"), _cell(metrics, split, "all", "accuracy_reduced")
        share = _cell(metrics, split, "all", "share_high")
        if not (gap and vs and high and red and share):
            continue
        significant = math.isfinite(gap["ci_low"]) and gap["ci_low"] > 0
        text = (f"- {names.get(split, split)}: висока надійність у {_pct(share['value'])} висновків; їхня точність "
                f"{_pct(high['value'])} проти {_pct(red['value'])} зі зниженою (різниця {_pp(gap['value'])}, "
                f"{'ДІ не містить нуля' if significant else 'ДІ містить нуль або різниця від’ємна'}). ")
        if math.isfinite(vs["ci_low"]) and vs["ci_low"] > 0:
            text += ("Висновки з високою надійністю точніші за ту саму частку найвпевненіших висновків модуля рішень "
                     f"({_pp(vs['value'])}, ДІ не містить нуля): згода шляхів додає інформацію понад впевненість.")
        elif math.isfinite(vs["ci_high"]) and vs["ci_high"] < 0:
            text += ("Проте та сама частка найвпевненіших висновків модуля рішень точніша "
                     f"({_pp(vs['value'])}): за однакової частки згода шляхів відбирає гірше, ніж сама впевненість.")
        else:
            text += ("Порівняно з тією самою часткою найвпевненіших висновків модуля рішень різниця "
                     f"{_pp(vs['value'])} статистично не значуща: позначка надійності розділяє висновки так само "
                     "добре, як і сама впевненість, і додатково пояснює причину.")
        lines.append(text)
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Надійність висновку на тестових вибірках.")
    parser.add_argument("--scored", type=Path, default=config.RESULTS / "scored_pairs.parquet")
    parser.add_argument("--decision", type=Path, default=config.CHECKPOINTS / "decision.joblib")
    parser.add_argument("--explain-rows", type=Path, default=config.RESULTS / "explain_test_rows.csv")
    parser.add_argument("--out-dir", type=Path, default=config.RESULTS)
    parser.add_argument("--splits", nargs="*", default=list(TEST_SPLITS))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-traps", action="store_true", help="не шукати пастки перекладу (лише для причин)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from semconsist.decision import DecisionModel

    if not args.scored.exists():
        raise SystemExit(f"Немає файлу {args.scored}: спершу запустіть scripts/run_all.py")
    if not args.decision.exists():
        raise SystemExit(f"Немає файлу {args.decision}: спершу запустіть scripts/run_all.py")
    scored = pd.read_parquet(args.scored)
    decision = DecisionModel.load(args.decision)
    for col in ("pA", "pB", "label", "split"):
        if col not in scored.columns:
            raise SystemExit(f"У {args.scored} немає стовпця {col}")
    splits = [s for s in args.splits if (scored["split"] == s).any()]
    if not splits:
        raise SystemExit(f"У {args.scored} немає тестових вибірок {args.splits}")
    explain = pd.read_csv(args.explain_rows) if args.explain_rows and args.explain_rows.exists() else None
    translations = translation_lookup(scored)  # every split: the partner sentence may be scored elsewhere

    metrics, modes = [], ["all"]
    for split in splits:
        part = scored[scored["split"] == split].dropna(subset=["pA", "pB"]).reset_index(drop=True)
        log.info("%s: %d pairs", split, len(part))
        rows = apply_rule(part, decision, traps=not args.no_traps, translations=translations)
        metrics += summarize(rows, split, "all", args.n_boot, args.seed)
        if explain is not None and "pair_id" in explain.columns:
            ex = explain[explain["split"] == split] if "split" in explain.columns else explain
            sub = part[part["pair_id"].isin(set(ex["pair_id"]))].reset_index(drop=True)
            if len(sub):
                rows_ex = apply_rule(sub, decision, findings=findings_from_rows(ex), traps=not args.no_traps,
                                     translations=translations)
                metrics += summarize(rows_ex, split, "explained", args.n_boot, args.seed)
                if "explained" not in modes:
                    modes.append("explained")
    df = pd.DataFrame(metrics)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "metrics_reliability.csv", index=False)
    meta = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "splits": splits, "modes": modes, "n_boot": args.n_boot,
            "decision": _short(args.decision), "scored": _short(args.scored)}
    (args.out_dir / "summary_reliability.md").write_text(render_summary(df, meta), encoding="utf-8")
    main_rows = df[(df["group"] == "all") & df["metric"].isin(["share_high", "accuracy", "accuracy_high",
                                                                "accuracy_reduced", "gap_vs_confident"])]
    print(main_rows[["split", "mode", "metric", "value", "ci_low", "ci_high", "n"]].to_string(index=False))
    print(f"Written: {args.out_dir / 'metrics_reliability.csv'}, {args.out_dir / 'summary_reliability.md'}")


def _short(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return Path(path).name


if __name__ == "__main__":
    main()
