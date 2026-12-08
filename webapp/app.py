"""Offline Flask web interface for the two-path consistency checker.

Run: ``python -m webapp.app`` (http://127.0.0.1:5000). Models warm up in a background thread;
``GET /status`` reports progress. ``create_app(checker=...)`` accepts any object with
``check(image, text_uk) -> dict`` (and optionally ``warmup()``), which the tests use.

The result page always gives a binary conclusion («опис (не) відповідає зображенню») with its reliability
(:mod:`semconsist.reliability`); the decision module's abstention is shown as reduced reliability.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import html as html_lib
import inspect
import io
import logging
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

from flask import Flask, abort, jsonify, render_template, request, send_from_directory, url_for
from markupsafe import Markup, escape
from PIL import Image, ImageOps, UnidentifiedImageError

from semconsist import config, reliability
from webapp.examples import EXAMPLES_DIR, load_examples

log = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "MPO"}
MAX_UPLOAD_MB = 10
MAX_PIXELS = 50_000_000  # larger images are rejected before decoding
# The paths were trained on one-sentence captions; SigLIP 2 reads at most 64 tokens (about 170 characters
# of Ukrainian), longer sentences are scored by their beginning and get a warning in the explanation.
MAX_TEXT_LEN = 200
PREVIEW_SIDE = 1024
_LETTER = re.compile(r"[^\W\d_]")
_CYRILLIC = re.compile(r"[А-Яа-яІіЇїЄєҐґЁёЪъЫыЭэ]")
_RUSSIAN_ONLY = re.compile(r"[ЁёЪъЫыЭэ]")
MIN_CYRILLIC_SHARE = 0.6
NBSP = " "

MODE_UK = {
    "trained": "донавчені моделі",
    "zero-shot": "моделі без донавчання (zero-shot)",
    "mixed": "змішаний режим (частина моделей без донавчання)",
}
PATH_MODE_UK = {"trained": "донавчений", "zero-shot": "без донавчання"}
TIMING_UK = {
    "path_a": "шлях A", "explain_probe": "пояснення: заміни слів", "translate": "переклад",
    "path_b": "шлях B", "decision": "модуль рішень", "detect": "детектор об'єктів",
    "explain": "пояснення: перевірка шляхом B", "total": "разом",
}

# Small text markers of the findings: which paths saw the problem.
EVIDENCE_MARK_UK = {
    "both": "підтверджено обома шляхами",
    "A": "помітив лише шлях A",
    "B": "помітив лише шлях B",
    "yolo": "помітив детектор об'єктів",
}
CONFIRMED_MARK_UK = {"both": "перевірено обома шляхами", "A": "перевірено шляхом A", "B": "перевірено шляхом B",
                     "yolo": "перевірено детектором об'єктів"}
B_NOTE_UK = {"b_prefers_original": "шлях B з цим не згоден", "b_weak": "шлях B підтримує лише слабко",
             "same_translation": "шлях B різниці не бачить: переклад однаковий"}

# Terminology of the site: the decision module's abstention ("Не впевнений" in the reports of semconsist.evaluate
# and scripts/eval_explanations.py, and in the decision module's own texts) is shown as reduced reliability of the
# conclusion, and its rules as rules of the gray zone. Whole phrases are rewritten first, so that the sentences stay
# grammatical; the generic rules at the end only catch wording added later. (regex, replacement), applied in order.
TERM_REPLACEMENTS = (
    # Report headings and sentences (semconsist.evaluate, scripts/eval_explanations.py).
    (r"\*\*«Не впевнений»\.\*\*", "**Сіра зона модуля рішень (знижена надійність).**"),
    (r"перший пункт пояснення «Чому не впевнений»", "перший пункт пояснення"),
    (r"Коли модуль рішення каже «Не впевнений»", "Коли модуль рішення потрапляє в сіру зону"),
    (r"чи каже система «Не впевнений»", "чи знижує система надійність"),
    (r"каже «Не впевнений»", "знижує надійність"),
    (r"відповів «Не впевнений» для", "позначив надійність як знижену для"),
    (r"відповідає «Не впевнений», коли відповідь ненадійна", "знижує надійність висновку, коли він сумнівний"),
    (r"відповідає «Не впевнений»", "позначає надійність як знижену"),
    (r"бажана поведінка — «Не впевнений»", "бажано, щоб надійність була зниженою"),
    (r"Бажана відповідь — «Не впевнений»", "Бажано, щоб надійність була зниженою"),
    (r"лише для вердикту «Не впевнений»", "лише тоді, коли модуль рішення потрапляє в сіру зону"),
    (r"з вердиктом «Не впевнений»", "в сірій зоні модуля рішення"),
    (r"Вердикт «Не впевнений»", "Знижена надійність"),
    (r"вердикт(?:ом)? «Не впевнений»", "знижена надійність"),
    (r"рішення «Не впевнений»", "рішення про знижену надійність"),
    (r"з модулем відмови «Не впевнений»", "із сірою зоною біля межі рішення"),
    (r"([Пп])равил(о|а|ом|) «Не впевнений»", r"\1равил\2 сірої зони"),
    (r"(^|[.!?]\s+)«Не впевнений», якщо", r"\1Надійність знижена, якщо"),
    (r"«Не впевнений», якщо", "надійність знижена, якщо"),
    (r"Метод: «не впевнений»", "Метод: частка зі зниженою надійністю"),
    (r"\| «Узгоджено» \| «Невідповідність» \| «Не впевнений» \|",
     "| «Відповідає», поза сірою зоною | «Не відповідає», поза сірою зоною | Сіра зона (знижена надійність) |"),
    (r"([Чч]астк(?:а|у|и)) «Не впевнений»", r"\1 висновків зі зниженою надійністю"),
    (r"\): «Не впевнений» — ", "): знижена надійність — "),
    (r"(^|\|\s*)«Не впевнений»", r"\1Знижена надійність"),
    (r"відповідає на ([\d,]+\s%) пар із точністю ([\d,]+\s%) \(без відмов — ([\d,]+\s%)\)",
     r"дає висновок поза сірою зоною для \1 пар; їхня точність — \2 (усіх висновків — \3)"),
    # A conclusion of the full run (scripts/run_all.py) written before the site showed reliability.
    (r"розбіжність шляхів сайт показує лише як пояснення \(обидві оцінки і де вони розходяться\), а не як підставу "
     r"для вердикту", "розбіжність шляхів сайт використовує лише для позначки надійності висновку й пояснення (обидві "
     "оцінки і де вони розходяться), а не для самого висновку"),
    # The decision module's own reasons (shown in the JSON of /api/check).
    (r"(тому|і) система не береться робити висновок", r"\1 надійність висновку знижена"),
    (r"система не береться робити висновок", "надійність висновку знижена"),
    (r"тож надійного висновку немає", "тож надійність висновку знижена"),
    (r"Система не робить категоричного висновку\.", "Надійність висновку знижена."),
    (r"сам не впевнений у своєму", "сам сумнівається у своєму"),
    # Generic fallbacks.
    (r"Чому не впевнений", "Чому надійність знижена"),
    (r"«[Нн]е впевнений»", "«знижена надійність»"),
    (r"Не впевнений", "Знижена надійність"),
)
_TERM_PATTERNS = tuple((re.compile(old, re.MULTILINE), new) for old, new in TERM_REPLACEMENTS)

# Captions for the files written by semconsist.evaluate (prefix -> caption; the rest of the stem is a split).
FIGURE_CAPTIONS = [
    ("train_loss", "Функція втрат за епохами"),
    ("train_val", "Точність і ROC-AUC на валідації за епохами"),
    ("roc_", "ROC-криві"),
    ("by_negtype_", "Точність за типами пар"),
    ("disagreement_", "Розбіжність шляхів |pA − pB|"),
    ("risk_coverage_", "Криві «ризик — покриття»"),
    ("confusion_", "Матриці помилок"),
]
# Figures whose labels use the three-way verdict of the decision module; the site shows the same results as its
# own tables and chart instead (the files stay in outputs/results for the thesis).
HIDDEN_FIGURE_PREFIXES = ("confusion_", "risk_coverage_", "rule_delta_")
TABLE_TITLES = {  # metrics_<name>.csv; listed order = display order
    "main": "Основні метрики варіантів",
    "reliability": "Надійність висновку: висока чи знижена",
    "seeds": "Стабільність за зернами навчання (середнє і σ)",
    "seed_tests": "Порівняння, перевірені на всіх зернах навчання",
    "per_negtype": "Метрики за типами пар",
    "traps": "Пастки перекладу: як відповідає система",
    "trap_kinds": "Пастки перекладу за видами",
    "disagreement": "Розбіжність шляхів",
    "uncertainty": "Правила сірої зони порівняно з базовим",
    "signals": "Які сигнали знаходять помилки",
    "negtype_signals": "Сигнали помилок за типами пар",
    "backbones": "Шлях B: SigLIP 2 чи CLIP",
    "policy": "Параметри модуля рішень",
    "roc_ci": "ROC-AUC з довірчими інтервалами",
    "bootstrap": "Бутстреп-оцінки AURC",
    "rc_points": "Точки кривих «ризик — покриття»",
    "explain": "Пояснення «що саме не так»: локалізація, виправлення, хибна тривога",
}
MAX_TABLE_ROWS = 200
COLUMN_UK = {
    "variant": "Варіант", "name_uk": "Варіант", "split": "Вибірка", "neg_type": "Тип пари",
    "neg_type_uk": "Тип пари", "group": "Група", "group_uk": "Група", "n": "К-сть",
    "n_answered": "Поза сірою зоною", "n_pos": "Позитивних", "n_neg": "Негативних",
    "accuracy": "Точність", "f1": "F1", "roc_auc": "ROC-AUC", "coverage": "Покриття",
    "selective_accuracy": "Точність поза сірою зоною", "aurc": "AURC", "e_aurc": "E-AURC",
    "aurc_ci_low": "AURC, ДІ від", "aurc_ci_high": "AURC, ДІ до", "risk": "Ризик",
    "unsure_share": "Частка в сірій зоні (знижена надійність)",
    "share_unsure": "Частка в сірій зоні (знижена надійність)",
    "share_consistent": "Частка «відповідає» поза сірою зоною",
    "share_inconsistent": "Частка «не відповідає» поза сірою зоною",
    "unsure_by_disagreement": "Знижена через розбіжність", "unsure_by_gray_zone": "Знижена через сіру зону",
    "unsure_by_translation": "Знижена через переклад",
    "mean_disagreement": "Середня |A − B|", "median_disagreement": "Медіана |A − B|",
    "share_above_delta": "Частка |A − B| > δ", "threshold": "Поріг", "delta": "δ",
    "tau_low": "τ нижній", "tau_high": "τ верхній", "mode": "Режим", "mode_uk": "Режим",
    "epoch": "Епоха", "train_loss": "Втрати (навч.)", "val_loss": "Втрати (вал.)",
    "val_acc": "Точність (вал.)", "val_auc": "ROC-AUC (вал.)", "seconds": "Час, с",
    "selective_risk": "Ризик поза сірою зоною", "f1_macro": "F1 (макро)", "selective_f1": "F1 поза сірою зоною",
    "source": "Джерело параметрів", "objective": "Критерій підбору", "target_coverage": "Цільове покриття",
    "max_risk": "Максимальний ризик", "accuracy_without_abstention": "Точність без сірої зони",
    "n_policies_searched": "Перевірено політик", "fusion_model": "Модель поєднання", "features": "Ознаки",
    "coef_p_a": "Вага pA", "coef_p_b": "Вага pB", "coef_disagreement": "Вага |pA − pB|",
    "coef_p_a_x_p_b": "Вага pA·pB", "coef_intercept": "Зсув", "cv_aurc_full": "AURC (перехр.), 4 ознаки",
    "cv_aurc_probs": "AURC (перехр.), pA і pB", "aurc_mean": "AURC, середнє", "reference": "Порівнюємо з",
    "diff_aurc": "Δ AURC", "diff_aurc_ci_low": "Δ AURC, ДІ від", "diff_aurc_ci_high": "Δ AURC, ДІ до",
    "share_ref_better": "Частка, де кращий другий", "coverage_ref": "Покриття для порівняння",
    "diff_risk_at_cov": "Δ ризику", "diff_risk_ci_low": "Δ ризику, ДІ від", "diff_risk_ci_high": "Δ ризику, ДІ до",
    "n_boot": "Повторів бутстрепу", "n_seeds": "Зерен", "seed": "Зерно",
    "accuracy_mean": "Точність, середнє", "accuracy_std": "Точність, σ", "roc_auc_mean": "ROC-AUC, середнє",
    "roc_auc_std": "ROC-AUC, σ", "coverage_mean": "Покриття, середнє", "coverage_std": "Покриття, σ",
    "selective_accuracy_mean": "Точність поза сірою зоною, середнє",
    "selective_accuracy_std": "Точність поза сірою зоною, σ",
    "aurc_std": "AURC, σ", "diff_aurc_mean": "Δ AURC, середнє", "diff_aurc_std": "Δ AURC, σ",
    "diff_aurc_by_seed": "Δ AURC за зернами", "same_sign": "Однаковий знак",
    "significant_all_seeds": "Значуща для всіх зерен", "better": "Кращий",
    "metric": "Показник", "metric_uk": "Показник", "value": "Значення", "ci_low": "ДІ від", "ci_high": "ДІ до",
    "backbone": "Мережа шляху B", "uncertainty": "Правило", "uncertainty_uk": "Правило",
    "signal": "Сигнал", "signal_uk": "Сигнал", "n_errors": "Помилок", "auroc": "ROC-AUC помилок",
    "roc_auc_low": "ROC-AUC, ДІ від", "roc_auc_high": "ROC-AUC, ДІ до", "kind": "Вид", "kind_uk": "Вид",
    "error_rate": "Частка помилок", "selacc_80": "Точність за покриття 80 %",
    "selacc_90": "Точність за покриття 90 %", "err_auroc": "ROC-AUC помилок",
}
EXTRA_SPLIT_UK = {"calibration": "калібрування (decision + val)"}
TRAIN_LOG_UK = {"A": "A", "B": "B", "B_clip": "B (CLIP)", "B_siglip2": "B (SigLIP 2)"}  # train_log_<suffix>.csv
VALUE_UK = {  # categorical values of the metric tables
    "logreg": "логістична регресія", "mlp": "нейромережа (MLP)", "trained": "навчений",
    "default": "типове правило", "tuned": "підібрано на калібрувальній вибірці",
    "min_risk_at_coverage": "мінімальний ризик за заданого покриття",
    "max_coverage_at_risk": "максимальне покриття за заданого ризику",
    "min_risk_fallback": "мінімальний ризик (ціль недосяжна)",
    "full": "pA, pB, |pA − pB|, pA·pB", "probs": "pA, pB",
    "reference": "другий", "variant": "перший", "mixed": "залежить від зерна", "equal": "однакові",
    True: "так", False: "ні",
}
# The compact table of the main results: (variant, Ukrainian name).
KEY_VARIANTS = (
    ("zs_A", "Шлях A без донавчання"),
    ("zs_B", "Шлях B без донавчання"),
    ("path_A", "Шлях A — напряму українською"),
    ("path_B", "Шлях B — через переклад"),
    ("fusion", "Поєднання шляхів A і B"),
    ("full", "Метод: поєднання та сіра зона"),
)
# Series of the "accuracy of the most confident conclusions vs their share" chart (metrics_rc_points.csv): variant -> (name, css class).
CHART_SERIES = (
    ("msp_A", "Лише шлях A", "s-a"),
    ("msp_B", "Лише шлях B", "s-b"),
    ("full", "Метод (A + B)", "s-method"),
)


class InputError(ValueError):
    """Invalid user input; the message is shown to the user (Ukrainian)."""


class ServiceError(Exception):
    """The models cannot answer (still loading, failed to load, or crashed); Ukrainian message."""

    def __init__(self, message: str, status: int = 503):
        super().__init__(message)
        self.status = status


class ModelService:
    """Owns the checker and warms it up once in a background thread."""

    def __init__(self, checker: Any = None, factory: Callable[[], Any] | None = None):
        self._checker = checker
        self._factory = factory or _default_checker
        self.state = "idle"
        self.message = "Моделі ще не завантажені"
        self.error: str | None = None
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        with self._lock:
            if self._thread is not None:
                return
            self.state, self.message, self.started_at = "loading", "Завантаження моделей…", time.time()
            self._thread = threading.Thread(target=self._run, name="model-warmup", daemon=True)
            self._thread.start()

    def _progress(self, message: str) -> None:
        self.message = message

    def _run(self) -> None:
        try:
            if self._checker is None:
                self._checker = self._factory()
            warmup = getattr(self._checker, "warmup", None)
            if callable(warmup):
                if "progress" in inspect.signature(warmup).parameters:
                    warmup(progress=self._progress)
                else:
                    warmup()
            self.state, self.message = "ready", "Моделі готові"
        except Exception as exc:  # keep the site alive and report the problem on /status
            log.exception("Model warm-up failed")
            self.state, self.message = "error", "Не вдалося завантажити моделі"
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self.finished_at = time.time()
            self._done.set()

    def get(self, timeout: float | None = None):
        self.start()
        if not self._done.wait(timeout):
            raise TimeoutError("models are still loading")
        if self.state == "error":
            raise RuntimeError(self.error)
        return self._checker

    def status(self) -> dict:
        end = self.finished_at or time.time()
        checker = self._checker if self.state == "ready" else None
        mode = getattr(checker, "mode", None)
        return {
            "state": self.state,
            "ready": self.state == "ready",
            "message": self.message,
            "error": self.error,
            "elapsed_s": round(end - self.started_at, 1) if self.started_at else None,
            "mode": mode,
            "mode_uk": MODE_UK.get(mode),
            "device": getattr(checker, "device", None),
        }


def _default_checker():
    config.enable_offline_mode()
    from semconsist.pipeline import ConsistencyChecker

    return ConsistencyChecker()


# ---------------------------------------------------------------------------- input helpers

def _decode_image(raw: bytes) -> Image.Image:
    if not raw:
        raise InputError("Файл зображення порожній.")
    too_big = InputError(f"Зображення завелике за розміром у пікселях. Зменшіть його до {MAX_PIXELS // 1_000_000} Мп.")
    unreadable = InputError("Не вдалося прочитати зображення. Підтримуються файли JPG, PNG та WebP.")
    try:
        img = Image.open(io.BytesIO(raw))  # reads only the header
        fmt = img.format
        if img.width * img.height > MAX_PIXELS:
            raise too_big
        img.load()
    except InputError:
        raise
    except Image.DecompressionBombError:
        raise too_big from None
    except (UnidentifiedImageError, OSError):
        raise unreadable from None
    except Exception as exc:
        # Any other decoding failure is still a bad file, not a server error. E.g. once the YOLO detector is loaded,
        # ultralytics patches Image.open and, on an unknown file, tries to import pi_heif (ModuleNotFoundError).
        log.info("Cannot decode an uploaded image: %s: %s", type(exc).__name__, exc)
        raise unreadable from None
    if fmt not in ALLOWED_FORMATS:
        raise InputError("Непідтримуваний формат зображення. Завантажте JPG, PNG або WebP.")
    try:
        return ImageOps.exif_transpose(img).convert("RGB")
    except Exception as exc:  # broken EXIF or pixel data
        log.info("Cannot convert an uploaded image: %s: %s", type(exc).__name__, exc)
        raise unreadable from None


def _decode_data_uri(value: str) -> bytes:
    payload = value.split(",", 1)[1] if value.startswith("data:") else value
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise InputError("Не вдалося прочитати передане зображення.") from None


def to_data_uri(image: Image.Image, side: int = PREVIEW_SIDE) -> str:
    preview = image.copy()
    preview.thumbnail((side, side))
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _jsonable(value):
    """Plain Python values for JSON; NaN and infinities become None (strict JSON has no Infinity)."""
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item") and callable(value.item):  # numpy scalars
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def check_language(text: str) -> None:
    """Reject descriptions that are not Ukrainian (mostly Latin letters, or Russian-only letters)."""
    letters = _LETTER.findall(text)
    cyrillic = _CYRILLIC.findall(text)
    if not letters or len(cyrillic) / len(letters) < MIN_CYRILLIC_SHARE:
        raise InputError("Опис має бути українською мовою (кирилицею).")
    if _RUSSIAN_ONLY.search(text):
        raise InputError("Схоже, опис не українською: літер ё, ъ, ы, э в українській немає.")
    from semconsist.pipeline import looks_non_ukrainian

    if looks_non_ukrainian(text):
        raise InputError("Схоже, опис не українською: більшості слів немає в українському словнику.")


def mark_findings(text: str, items: list | None) -> Markup:
    """The description with the words of the findings highlighted (escaped HTML).

    Each item has ``char_start`` / ``char_end`` in the description and a ``status`` (mismatch, unsure,
    confirmed); overlapping or invalid spans are skipped. Marks carry ``data-ref`` = the item's position in
    the list so the page can link a mark and its explanation.
    """
    text = text or ""
    spans = []
    for n, item in enumerate(items or []):
        try:
            start, end = int(item.get("char_start", -1)), int(item.get("char_end", -1))
        except (TypeError, ValueError, AttributeError):
            continue
        # Items come in order of importance: an overlapping span of a later item is not highlighted.
        if 0 <= start < end <= len(text) and not any(start < e and s < end for s, e, _, _ in spans):
            spans.append((start, end, n, item))
    out, pos = [], 0
    for start, end, n, item in sorted(spans, key=lambda s: s[0]):
        status = str(item.get("status") or "mismatch")
        title = item.get("suggestion_uk") or ""
        out.append(str(escape(text[pos:start])))
        out.append(f'<mark class="hl hl-{escape(status)}" data-ref="{n}"'
                   + (f' title="Можливо: {escape(title)}"' if title else "")
                   + f'>{escape(text[start:end])}<sup aria-hidden="true">{n + 1}</sup></mark>')
        pos = end
    out.append(str(escape(text[pos:])))
    return Markup("".join(out))


# ---------------------------------------------------------------------------- result page

def pct(p, digits: int = 0) -> str:
    """0.418 -> "42 %" (Ukrainian: decimal comma, non-breaking space)."""
    try:
        value = 100 * float(p)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(value):
        return "—"
    return f"{value:.{digits}f}".replace(".", ",") + NBSP + "%"


def finding_marker(f: dict) -> str:
    """Small text marker of a finding: which paths saw it."""
    evidence = f.get("evidence")
    if f.get("status") == "confirmed":
        return CONFIRMED_MARK_UK.get(evidence, "")
    if f.get("kind") == "translation":
        return "шляхи оцінили по-різному" if "gain_a" in f else "розрізнення губиться в перекладі"
    if f.get("kind") == "clause":
        return "низько оцінили обидва шляхи" if evidence == "both" else "шляхи оцінили по-різному"
    return EVIDENCE_MARK_UK.get(evidence, "")


_MESSAGE_CATEGORY = re.compile(r"^([^:«»]{2,24}):\s+(.+)$", re.DOTALL)
_FIRST_QUOTE = re.compile(r"«[^«»]+»")
_LIKELY = re.compile(r"(схоже,\s)([^.(;]*[^.(;\s])")


def plural_uk(n: int, one: str, few: str, many: str) -> str:
    """Ukrainian plural form: 1 невідповідність, 2 невідповідності, 5 невідповідностей."""
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def split_message(message: str) -> tuple[str | None, str]:
    """"Тварина: в описі «кішки», а на фото…" -> ("Тварина", "В описі «кішки», а на фото…")."""
    m = _MESSAGE_CATEGORY.match(message or "")
    if not m:
        return None, message or ""
    text = m.group(2).strip()
    return m.group(1).strip(), text[:1].upper() + text[1:]


_UNIT_SPACE = re.compile(r"(\d) (%|п\. п\.)")


def nbsp_units(text):
    """Keep a number with its unit on one line: "0 %" and "34 п. п." get non-breaking spaces (display only)."""
    if not isinstance(text, str):
        return text
    return _UNIT_SPACE.sub(lambda m: m.group(1) + NBSP + m.group(2).replace(" ", NBSP), text)


def message_html(text: str) -> Markup:
    """The finding's sentence with the quoted word of the description and the likely alternative emphasised."""
    html = str(escape(nbsp_units(text)))
    html = _FIRST_QUOTE.sub(lambda m: f'<span class="q">{m.group(0)}</span>', html, count=1)
    html = _LIKELY.sub(r'\1<b class="a">\2</b>', html, count=1)
    return Markup(html)


def _finding_items(items: list[dict]) -> list[dict]:
    out = []
    for f in items:
        note = None
        if f.get("status") != "confirmed" and f.get("evidence") != "both":
            note = B_NOTE_UK.get(f.get("b_note"))
        precision = f.get("precision")
        message = (f.get("message_uk") or "").strip()
        category, text = split_message(message)
        has_precision = isinstance(precision, (int, float)) and math.isfinite(precision) \
            and f.get("status") != "confirmed"
        out.append({
            "message": message,
            "category": category,
            "text_html": message_html(text),
            "marker": finding_marker(f),
            "confirmed_by_both": f.get("evidence") == "both" and f.get("status") != "confirmed",
            "both": f.get("evidence") == "both",
            "note": note,
            "precision": pct(precision) if has_precision else None,
            "precision_pos": f"{max(0.0, min(100.0, 100 * float(precision))):.0f}" if has_precision else None,
            "status": f.get("status") or "mismatch",
        })
    return out


NOT_NEEDED_CHECK_UK = "Підтверджена невідповідність — потрібна лише для висновку «не відповідає»"


def reliability_conditions(checks: list, binary: str, high: bool) -> tuple[list[dict], list[bool] | None]:
    """Rows of «Умови високої надійності» and the three segments of the reliability meter.

    The segments are the three conditions of the method page: (1) both paths support the conclusion, (2) the score
    is far from the decision boundary (outside the gray zone, and the decision module did not hesitate), (3) for
    «не відповідає» - a concrete mismatch confirmed by both paths (not needed for «відповідає», so it counts as met).
    High reliability means all three segments are filled.
    """
    rows = [{"text": nbsp_units(c.get("text_uk")), "ok": bool(c.get("ok"))} for c in checks or [] if isinstance(c, dict)]
    if not rows:
        return [], ([True] * 3 if high else None)
    if binary == "inconsistent" and len(rows) >= 3:
        middle, third = rows[1:-1], rows[-1]["ok"]
    else:
        middle, third = rows[1:], True
    segments = [rows[0]["ok"], all(c["ok"] for c in middle), third]
    if high:
        segments = [True] * 3
    if binary != "inconsistent":
        rows.append({"text": NOT_NEEDED_CHECK_UK, "ok": None})
    return rows, segments


def _anchor(p: float) -> str:
    """Where a label on the 0-100 % scale is anchored, so that it never leaves the track."""
    return "start" if p < 0.12 else ("end" if p > 0.88 else "mid")


def _score(value) -> float | None:
    """A probability from a check result; None when it is missing or not a finite number."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def ensure_presentation(r: dict) -> dict:
    """Make sure a check result has the binary conclusion fields (older or fake checkers lack them)."""
    if all(k in r for k in ("verdict_binary", "conclusion_uk", "reliability", "reliability_reason_uk")):
        return r
    try:
        from semconsist.pipeline import presentation_fields

        r.update(_jsonable(presentation_fields(r)))
    except Exception:  # the page must render even when the morphology tools are missing
        log.exception("Cannot build the conclusion; using numbers only")
        th = r.get("thresholds") or {}
        rel = reliability.assess(r.get("p_a"), r.get("p_b"), r.get("p_final"), th.get("threshold", 0.5),
                                 th.get("tau_low"), th.get("tau_high"), findings=r.get("findings"),
                                 decision_verdict=r.get("verdict"), decision_reason=r.get("reason"))
        r.update({"verdict_binary": rel.verdict, "conclusion_uk": reliability.conclusion_uk(rel.verdict, rel.level),
                  "conclusion_detail_uk": None, "reliability": rel.level, "reliability_reason_uk": rel.reason_uk,
                  "reliability_reason": rel.reason, "paths_agree": rel.paths_agree,
                  "reliability_checks": [{"text_uk": t, "ok": ok} for t, ok in rel.checks],
                  "path_sides": {"A": rel.side_a, "B": rel.side_b}, "in_gray_zone": rel.in_gray_zone,
                  "outside_gray_zone": rel.outside_zone})
    return r


def api_view(r: dict) -> dict:
    """The JSON of /api/check: the same data as the page, in the site's wording.

    The decision module's own fields stay (``verdict`` = "unsure" for its gray zone), but no Ukrainian text says
    «Не впевнений»: for "unsure" ``verdict_uk`` names the binary side with reduced reliability, and the module's
    rule, reason and explanation are reworded the way the site words them.
    """
    out = dict(r)
    for key in ("rule_uk", "reason_uk", "explanation_uk"):
        if isinstance(out.get(key), str):
            out[key] = site_terms(out[key])
    if out.get("verdict") == "unsure":
        binary = out.get("verdict_binary") if out.get("verdict_binary") in config.VERDICTS_UK else "consistent"
        out["verdict_uk"] = f"{config.VERDICTS_UK[binary]} (знижена надійність)"
    return out


def result_view(r: dict, path_b_net: str) -> dict:
    """Everything the result page shows, prepared in Python (the template only lays it out)."""
    ensure_presentation(r)
    th = r.get("thresholds") or {}
    threshold = th.get("threshold")
    threshold = 0.5 if threshold is None else float(threshold)
    low, high = reliability.gray_zone(threshold, th.get("tau_low"), th.get("tau_high"))
    binary = r.get("verdict_binary", "consistent")
    found = [f for f in r.get("findings") or [] if isinstance(f, dict)]
    confirmed = [f for f in r.get("confirmed") or [] if isinstance(f, dict)]
    p_a, p_b = _score(r.get("p_a")), _score(r.get("p_b"))
    both = p_a is not None and p_b is not None
    p_final = _score(r.get("p_final"))
    if p_final is None:
        known = [p for p in (p_a, p_b) if p is not None]
        p_final = sum(known) / len(known) if known else threshold
    gap = abs(p_a - p_b) if both else None
    shown_gap = float(r["disagreement"]) if isinstance(r.get("disagreement"), (int, float)) else gap

    if binary == "inconsistent":
        title, items = "Що саме не так", found
    elif found:
        title, items = "Що варто перевірити", found
    elif confirmed or r.get("reliability") == "high":
        title, items = "Що підтверджено", confirmed
    else:
        title, items = "Що варто перевірити", []
    if binary != "inconsistent":
        # Under «відповідає» a finding is a point worth checking, not a mismatch: the page must not call it
        # «невідповідність» (highlight, legend, numbers and count) next to a green conclusion.
        items = [{**f, "status": "unsure"} if (f.get("status") or "mismatch") == "mismatch" else f for f in items]
    empty = None
    if not items:
        if binary == "inconsistent" and both and max(p_a, p_b) <= reliability.VERY_LOW:
            # The conclusion's detail already says the description is unrelated to the photo.
            empty = "Окремого слова не виділено: обидва шляхи оцінили весь опис дуже низько."
        elif binary == "inconsistent":
            empty = ("Програма перевіряє кольори, кількість, людей, тварин, транспорт, одяг, предмети, місця й дії — "
                     "у жодному з них явної заміни не знайшлося.")
            if not r.get("conclusion_detail_uk"):
                empty = "Окремого невідповідного слова не знайдено. " + empty
        elif r.get("reliability") == "high":
            empty = "Окремих деталей для перевірки в описі не знайшлося — опис підтверджено загалом."
        elif not both:
            empty = "Один зі шляхів перевірки недоступний, тож порівняти їхні оцінки окремих слів неможливо."
        elif not r.get("paths_agree", True) or (shown_gap or 0.0) > 0.2:
            empty = (f"Шляхи оцінюють опис по-різному (розбіжність {round(100 * (shown_gap or 0.0))}{NBSP}п.{NBSP}п.), "
                     "але жодне "
                     "окреме слово, яке програма вміє перевіряти, цього не пояснює.")
        else:
            empty = "Шляхи не розходяться щодо окремого слова: підсумкова оцінка просто близька до межі рішення."

    def side(p: float) -> str:
        return "вище порогу — відповідає" if p >= threshold else "нижче порогу — не відповідає"

    def path_step(key: str, label: str, sub: str, p: float | None) -> dict:
        if p is None:
            return {"key": key, "label": label, "sub": sub, "value": "—", "note": "шлях недоступний"}
        return {"key": key, "label": label, "sub": sub, "value": pct(p), "note": side(p), "p": p, "good": p >= threshold}

    agree = bool(r.get("paths_agree", both and (p_a >= threshold) == (p_b >= threshold)))
    gap_step = {"key": "gap", "label": "Розбіжність шляхів", "sub": "|A − B|"}
    if both:
        gap_step.update(value=f"{round(100 * gap)}{NBSP}п.{NBSP}п.", range=(min(p_a, p_b), max(p_a, p_b)),
                        note="шляхи дійшли того самого висновку" if agree else "шляхи дійшли різних висновків")
    else:
        gap_step.update(value="—", note="порівняти шляхи неможливо")
    steps = [
        path_step("a", "Шлях A", "напряму українською · SigLIP 2", p_a),
        {"key": "mt", "label": "Переклад", "sub": "NLLB-200 · українська → англійська",
         "text_en": r.get("text_en") or "—"},
        path_step("b", "Шлях B", f"через переклад · {r.get('path_b_backbone_uk') or path_b_net}", p_b),
        gap_step,
        {"key": "final", "label": "Підсумкова оцінка", "sub": "поєднання обох шляхів",
         "value": pct(p_final), "note": side(p_final), "p": p_final, "strong": True, "good": p_final >= threshold},
        {"key": "threshold", "label": "Поріг рішення", "sub": "підібрано на окремих даних",
         "value": pct(threshold), "note": f"сіра зона {pct(low).replace(NBSP + '%', '')}–{pct(high)}"},
    ]
    notes = []
    if r.get("aggregation") == "min_sentences":
        notes.append("Опис має кілька речень: кожне оцінено окремо, у таблиці — найменш підтверджене речення.")
    truncated = [k for k, v in (r.get("truncated") or {}).items() if v]
    if truncated:
        notes.append(f"Опис задовгий для моделі шляху {' і '.join(truncated)}: кінець речення не враховано.")

    clauses = []
    for n, c in enumerate(r.get("clauses") or []):
        weak = [k for k, w in (("A", r.get("weakest_clause_a")), ("B", r.get("weakest_clause_b")))
                if isinstance(w, dict) and w.get("index") == n]
        clauses.append({**c, "weak": " і ".join(weak)})
    path_modes = r.get("path_modes") or {}
    is_high = r.get("reliability") == "high"
    conditions, segments = reliability_conditions(r.get("reliability_checks") or [], binary, is_high)
    finding_items = _finding_items(items)
    n_items = len(finding_items)
    if n_items and binary == "inconsistent" and all(f["status"] == "mismatch" for f in finding_items):
        findings_count = f"{n_items} {plural_uk(n_items, 'невідповідність', 'невідповідності', 'невідповідностей')}"
    elif n_items:
        findings_count = f"{n_items} {plural_uk(n_items, 'пункт', 'пункти', 'пунктів')}"
    else:
        findings_count = ""
    marked = {str(f.get("status") or "mismatch") for f in items
              if isinstance(f.get("char_start"), int) and isinstance(f.get("char_end"), int)}
    return {
        "binary": binary,
        "verdict_label": "Відповідає" if binary == "consistent" else "Не відповідає",
        "high": is_high,
        "segments": segments,
        "met": sum(segments) if segments else None,
        "conditions": conditions,
        "findings_count": findings_count,
        "marked": marked,
        "step": {s["key"]: s for s in steps},
        "anchor": {"final": _anchor(p_final), "threshold": _anchor(threshold)},
        "conclusion": r.get("conclusion_uk") or reliability.conclusion_uk(binary, r.get("reliability", "reduced")),
        "detail": nbsp_units(r.get("conclusion_detail_uk")),
        "reliability_uk": reliability.LEVEL_UK.get(r.get("reliability"), "знижена"),
        "reason": nbsp_units(r.get("reliability_reason_uk") or ""),
        "checks": r.get("reliability_checks") or [],
        "findings_title": title,
        "finding_items": finding_items,
        "raw_items": items,
        "empty": empty,
        "steps": steps,
        "threshold": threshold,
        "zone": (low, high),
        "notes": notes,
        "clauses": clauses,
        "mode_uk": MODE_UK.get(r.get("mode"), r.get("mode")),
        "path_modes_uk": {k: PATH_MODE_UK.get(v, v) for k, v in path_modes.items()},
        "timings": [(TIMING_UK.get(k, k), v) for k, v in (r.get("timings_ms") or {}).items()],
    }


# ---------------------------------------------------------------------------- experiments page

def site_terms(text: str) -> str:
    """The site's wording: the decision module's abstention is called reduced reliability (see TERM_REPLACEMENTS)."""
    if not isinstance(text, str) or not text:
        return text
    for pattern, new in _TERM_PATTERNS:
        text = pattern.sub(new, text)
    return text


def _evaluate_labels() -> tuple[dict, dict]:
    """Ukrainian names of splits and pair types, shared with the evaluation module when importable."""
    try:
        from semconsist.evaluate import NEG_TYPE_UK, SPLIT_UK

        return SPLIT_UK, NEG_TYPE_UK
    except Exception:  # matplotlib/sklearn missing - fall back to raw names
        return {}, {}


def figure_caption(stem: str, split_uk: dict | None = None) -> str:
    split_uk = split_uk or {}
    for prefix, title in FIGURE_CAPTIONS:
        if stem.startswith(prefix):
            rest = stem[len(prefix):].strip("_")
            return f"{title} — {split_uk.get(rest, rest)}" if rest and prefix.endswith("_") else title
    return stem.replace("_", " ")


def _figure_order(stem: str) -> tuple[int, int, int, str]:
    """Training curves first, then one kind of figure for both test splits side by side (Multi30K first)."""
    kind = next((i for i, (prefix, _) in enumerate(FIGURE_CAPTIONS) if stem.startswith(prefix)), len(FIGURE_CAPTIONS))
    split = stem.split("_", 1)[-1]
    return (0 if stem.startswith("train") else 1, kind, 0 if split.endswith("test_multi30k") else 1, stem)


WIDE_FIGURE_ASPECT = 1.9  # wider figures (two panels side by side) take a whole row of the figure grid


def figure_layout(aspects: list[float | None]) -> list[str]:
    """Layout of each figure in the two-column grid: "wide" (a whole row, at full width), "pair" (half a row) or
    "solo" (a whole row, at half width) - so that no row of the grid is left half empty."""
    out = ["wide" if a and a > WIDE_FIGURE_ASPECT else "pair" for a in aspects]
    i = 0
    while i < len(out):
        if out[i] == "wide":
            i += 1
        elif i + 1 < len(out) and out[i + 1] == "pair":
            i += 2
        else:
            out[i] = "solo"
            i += 1
    return out


def _aspect(path: Path) -> float | None:
    try:
        with Image.open(path) as img:  # reads only the header
            return img.width / img.height if img.height else None
    except Exception:
        return None


def _evaluate_variant_names() -> dict:
    try:
        from semconsist.evaluate import VARIANT_NAMES_UK

        return VARIANT_NAMES_UK
    except Exception:
        return {}


def _float_uk(value: float) -> str:
    if not math.isfinite(value):
        return "∞" if value > 0 else ("−∞" if value < 0 else "—")
    return f"{value:.3f}".rstrip("0").rstrip(".").replace(".", ",") if value != int(value) else str(int(value))


def _csv_table(path: Path, split_uk: dict, neg_type_uk: dict) -> tuple[str, int]:
    import pandas as pd

    df = pd.read_csv(path)
    variant_uk = _evaluate_variant_names()
    for raw, label in (("variant", "name_uk"), ("neg_type", "neg_type_uk"), ("group", "group_uk"),
                       ("metric", "metric_uk"), ("mode", "mode_uk"), ("signal", "signal_uk"), ("kind", "kind_uk"),
                       ("uncertainty", "uncertainty_uk")):
        if raw in df.columns and label in df.columns:
            df = df.drop(columns=raw)
    for col in ("variant", "reference"):
        if col in df.columns:
            df[col] = df[col].map(lambda v: variant_uk.get(v, v))
    if "split" in df.columns:
        df["split"] = df["split"].map(lambda v: split_uk.get(v, EXTRA_SPLIT_UK.get(v, v)))
    for col in ("neg_type", "group"):
        if col in df.columns:
            df[col] = df[col].map(lambda v: neg_type_uk.get(v, v))
    for col in df.columns:
        if pd.api.types.is_bool_dtype(df[col]) or not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].map(lambda v: site_terms(VALUE_UK.get(v, v)) if isinstance(v, str)
                                  else VALUE_UK.get(v, v) if isinstance(v, bool) else v)
    n_rows = len(df)
    df = df.head(MAX_TABLE_ROWS)
    df = df.rename(columns={c: site_terms(COLUMN_UK.get(str(c).lower(), str(c))) for c in df.columns})
    return _table_html(df), n_rows


def _table_html(df) -> str:
    """A metrics table as HTML; numeric columns get class "num" (right-aligned, tabular figures) like the site's
    other tables."""
    import pandas as pd

    numeric = [pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) for c in df.columns]

    def cell(value) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA:
            return "—"
        if isinstance(value, bool):
            return str(escape(VALUE_UK.get(value, value)))
        if isinstance(value, float):
            return _float_uk(value)
        if hasattr(value, "item") and callable(value.item):  # numpy scalars
            return cell(value.item())
        return str(escape(value))

    num = ' class="num"'
    head = "".join(f'<th scope="col"{num if n else ""}>{escape(c)}</th>' for c, n in zip(df.columns, numeric))
    body = "".join("<tr>" + "".join(f'<td{num if n else ""}>{cell(v)}</td>' for v, n in zip(row, numeric)) + "</tr>"
                   for row in df.itertuples(index=False, name=None))
    return f'<table class="data-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


_IMG_SRC = re.compile(r'(<img\b[^>]*\bsrc=")(?![a-z][a-z0-9+.-]*:|/|#)([^"]+)"', re.IGNORECASE)
_IMG_TAG = re.compile(r'<p>\s*<img\b[^>]*\bsrc="([^"]+)"[^>]*>\s*</p>|<img\b[^>]*\bsrc="([^"]+)"[^>]*>', re.IGNORECASE)


def _summary_html(text: str, file_url: Callable[[str], str]) -> Markup:
    """A Markdown summary as HTML for the experiments page.

    The page shows the figures in its own grid, so the summary's figure list is dropped (and so are images of the
    figures the site hides); any other relative image link is pointed at the results-file route.
    """
    text = re.split(r"^## Рисунки\s*$", text, maxsplit=1, flags=re.MULTILINE)[0]
    text = site_terms(text)
    try:
        import markdown

        html = markdown.markdown(text, extensions=["tables", "sane_lists"])
    except ImportError:
        return Markup(f"<pre>{escape(text)}</pre>")

    def drop_hidden(m: re.Match) -> str:
        src = m.group(1) or m.group(2) or ""
        return "" if Path(src).name.startswith(HIDDEN_FIGURE_PREFIXES) else m.group(0)

    html = _IMG_TAG.sub(drop_hidden, html)
    html = html.replace("<table>", '<div class="table-wrap"><table class="data-table">').replace("</table>",
                                                                                                "</table></div>")
    return Markup(_IMG_SRC.sub(lambda m: f'{m.group(1)}{file_url(m.group(2))}"', html))


def _read_csv(path: Path):
    import pandas as pd

    try:
        return pd.read_csv(path)
    except Exception as exc:
        log.warning("Cannot read %s: %s", path, exc)
        return None


def _num(value, digits: int = 3) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{value:.{digits}f}".replace(".", ",") if math.isfinite(value) else "—"


def count_uk(n) -> str | None:
    """14430 -> "14 430" (Ukrainian thousands separator, non-breaking); None for a missing count."""
    try:
        value = float(n)
    except (TypeError, ValueError):
        return None
    return f"{int(value):,}".replace(",", NBSP) if math.isfinite(value) else None


def key_results(results_dir: Path, split_uk: dict) -> list[dict]:
    """The compact table of the main results: one block per test split, the key variants as rows."""
    df = _read_csv(results_dir / "metrics_main.csv")
    if df is None or not {"split", "variant"} <= set(df.columns):
        return []
    out = []
    for split in [s for s in dict.fromkeys(df["split"]) if str(s).startswith("test")]:
        part = df[df["split"] == split].set_index("variant")
        rows = []
        for variant, name in KEY_VARIANTS:
            if variant not in part.index:
                continue
            row = part.loc[variant]
            if hasattr(row, "iloc") and getattr(row, "ndim", 1) > 1:
                row = row.iloc[0]
            coverage = float(row.get("coverage", float("nan")))
            gray = math.isfinite(coverage) and coverage < 0.9999
            rows.append({"name": name, "accuracy": pct(row.get("accuracy"), 1), "roc_auc": _num(row.get("roc_auc")),
                         "coverage": pct(coverage, 1) if gray else "—",
                         "selective_accuracy": pct(row.get("selective_accuracy"), 1) if gray else "—",
                         "method": variant == "full"})
        if rows:
            n = part["n"].iloc[0] if "n" in part.columns else None
            out.append({"split": split, "split_uk": split_uk.get(split, split), "rows": rows, "n": count_uk(n)})
    return out


def reliability_results(results_dir: Path, split_uk: dict) -> list[dict]:
    """Rows of metrics_reliability.csv (scripts/eval_reliability.py) for the compact reliability table."""
    df = _read_csv(results_dir / "metrics_reliability.csv")
    need = {"split", "mode", "group", "metric", "value"}
    if df is None or not need <= set(df.columns):
        return []
    df = df[df["group"] == "all"]
    out = []
    for (split, mode), part in df.groupby(["split", "mode"], sort=False):
        cell = {m: r for m, r in zip(part["metric"], part.to_dict("records"))}

        def ci(metric: str, cell: dict = cell) -> str:
            r = cell.get(metric)
            if not r:
                return "—"
            low, high = r.get("ci_low"), r.get("ci_high")
            band = (f"<span class=\"ci\">{pct(low, 1).replace(NBSP + '%', '')}–{pct(high, 1)}</span>"
                    if low is not None and high is not None and all(math.isfinite(float(x)) for x in (low, high))
                    else "")
            return Markup(f"{escape(pct(r['value'], 1))}{band}")

        n = cell.get("share_high", {}).get("n")
        mode_uk = (part["mode_uk"].iloc[0] if "mode_uk" in part.columns else mode)
        out.append({"split_uk": split_uk.get(split, split), "mode_uk": mode_uk, "n": count_uk(n),
                    "share_high": ci("share_high"), "accuracy_high": ci("accuracy_high"),
                    "accuracy_reduced": ci("accuracy_reduced"), "accuracy": ci("accuracy"),
                    "accuracy_confident": ci("accuracy_confident_same_share"),
                    "verdict": _reliability_verdict(cell) if mode == "all" else None})
    return out


def _ci_sign(row: dict | None) -> int | None:
    """+1 / -1 when the 95 % interval of a difference lies above / below zero, 0 when it contains zero."""
    try:
        low, high = float(row["ci_low"]), float(row["ci_high"])
    except (TypeError, ValueError, KeyError):
        return None
    if not (math.isfinite(low) and math.isfinite(high)):
        return None
    return 1 if low > 0 else (-1 if high < 0 else 0)


def _reliability_verdict(cell: dict) -> tuple[int, int] | None:
    """(high vs reduced, high vs the same share of the most confident conclusions) as signs of their intervals."""
    vs_reduced, vs_confident = _ci_sign(cell.get("accuracy_gap")), _ci_sign(cell.get("gap_vs_confident"))
    return None if vs_reduced is None or vs_confident is None else (vs_reduced, vs_confident)


RELIABILITY_TAKEAWAY_UK = {
    "reduced": {1: "Висновки з високою надійністю помітно точніші за висновки зі зниженою надійністю",
                0: "Висновки з високою надійністю не помітно точніші за висновки зі зниженою надійністю",
                -1: "Висновки з високою надійністю менш точні, ніж висновки зі зниженою надійністю"},
    "confident": {1: "і точніші, ніж та сама частка висновків, відібраних лише за впевненістю модуля рішень: "
                     "згода шляхів додає інформацію понад саму впевненість.",
                  0: "але за тієї самої частки не точніші, ніж відбір лише за впевненістю модуля рішень: позначка "
                     "надійності розділяє висновки так само добре й додатково називає причину.",
                  -1: "але за тієї самої частки менш точні, ніж відбір лише за впевненістю модуля рішень."},
}


def reliability_takeaway(rows: list[dict]) -> str | None:
    """One plain sentence under the reliability table (when every test split says the same)."""
    verdicts = {row["verdict"] for row in rows if row.get("verdict") is not None}
    if len(verdicts) != 1:
        return None
    vs_reduced, vs_confident = verdicts.pop()
    joiner = RELIABILITY_TAKEAWAY_UK["confident"][vs_confident]
    if vs_reduced <= 0 and vs_confident == 1:
        joiner = "але " + joiner[2:]
    elif vs_reduced <= 0 and vs_confident != 1:
        joiner = joiner.replace("але ", "і ", 1)
    return f"{RELIABILITY_TAKEAWAY_UK['reduced'][vs_reduced]}, {joiner}"


def selective_chart(results_dir: Path, split_uk: dict) -> list[dict]:
    """Inline SVG charts: accuracy of the most confident conclusions vs their share (metrics_rc_points.csv)."""
    df = _read_csv(results_dir / "metrics_rc_points.csv")
    if df is None or not {"split", "variant", "coverage", "selective_accuracy"} <= set(df.columns):
        return []
    charts = []
    for split in [s for s in dict.fromkeys(df["split"]) if str(s).startswith("test")]:
        part = df[df["split"] == split]
        series = []
        for variant, name, css in CHART_SERIES:
            pts = part[part["variant"] == variant].sort_values("coverage")
            if len(pts) >= 2:
                xy = zip(pts["coverage"].astype(float), pts["selective_accuracy"].astype(float))
                series.append((name, css, list(xy)))
        if len(series) < 2:
            continue
        charts.append({"split_uk": split_uk.get(split, split), "svg": Markup(_line_chart_svg(series)),
                       "svg_compact": Markup(_line_chart_svg(series, compact=True)),
                       "legend": [(name, css) for name, css, _ in series],
                       "table": [(name, [(pct(x), pct(y, 1)) for x, y in pts]) for name, _, pts in series]})
    return charts


def _line_chart_svg(series: list[tuple[str, str, list[tuple[float, float]]]], compact: bool = False) -> str:
    """A small, restrained line chart (x: share of the most confident conclusions, y: their accuracy).

    ``compact`` draws the phone version: a narrower drawing area, so that the text (its size is set in the
    stylesheet) stays readable when the chart is only about 300 px wide.
    """
    w, h, ml, mr, mt, mb = (340, 290, 52, 12, 12, 52) if compact else (560, 280, 48, 16, 12, 40)
    xs = [x for _, _, pts in series for x, _ in pts]
    ys = [y for _, _, pts in series for _, y in pts]
    x0, x1 = min(xs), max(xs)
    y0 = math.floor(min(ys) * 20) / 20
    y1 = math.ceil(max(ys) * 20) / 20
    if y1 - y0 < 0.1:
        y1 = y0 + 0.1

    def sx(x: float) -> float:
        return ml + (x - x0) / (x1 - x0 or 1) * (w - ml - mr)

    def sy(y: float) -> float:
        return mt + (1 - (y - y0) / (y1 - y0)) * (h - mt - mb)

    variant = "chart--compact" if compact else "chart--wide"
    parts = [f'<svg class="chart {variant}" viewBox="0 0 {w} {h}" role="img" aria-label="Точність найвпевненіших '
             'висновків залежно від їхньої частки">']
    step = 0.05 if y1 - y0 <= 0.3 else 0.1
    y = y0
    while y <= y1 + 1e-9:
        parts.append(f'<line class="grid" x1="{ml}" x2="{w - mr}" y1="{sy(y):.1f}" y2="{sy(y):.1f}"/>')
        parts.append(f'<text class="tick" x="{ml - 8}" y="{sy(y):.1f}" dy="0.35em" text-anchor="end">'
                     f'{round(100 * y)}</text>')
        y += step
    for x in sorted(set(xs)):
        parts.append(f'<text class="tick" x="{sx(x):.1f}" y="{h - mb + 8}" dy="0.8em" text-anchor="middle">'
                     f'{round(100 * x)}</text>')
    parts.append(f'<line class="axis" x1="{ml}" x2="{w - mr}" y1="{h - mb}" y2="{h - mb}"/>')
    parts.append(f'<text class="axis-title" x="{(ml + w - mr) / 2:.0f}" y="{h - 5}" text-anchor="middle">'
                 'Частка найвпевненіших висновків, %</text>')
    yt = (mt + h - mb) / 2
    parts.append(f'<text class="axis-title" x="4" y="{yt:.0f}" dy="0.8em" text-anchor="middle" '
                 f'transform="rotate(-90 4 {yt:.0f})">Точність цих висновків, %</text>')
    for name, css, pts in series:
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
        parts.append(f'<path class="line {css}" d="{d}"/>')
        for x, y in pts:
            label = html_lib.escape(f"{name}: точність {pct(y, 1)} для {pct(x)} найвпевненіших висновків")
            parts.append(f'<circle class="dot {css}" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4">'
                         f'<title>{label}</title></circle>')
    parts.append("</svg>")
    return "".join(parts)


def collect_experiments(results_dir: Path = config.RESULTS,
                        file_url: Callable[[str], str] = lambda name: f"/experiments/files/{name}") -> dict:
    """Gather summaries, metric tables and figures produced by ``semconsist.evaluate`` and the evaluation scripts."""
    out: dict = {"summary_html": None, "key_results": [], "reliability": [], "reliability_takeaway": None,
                 "charts": [], "tables": [],
                 "extra_tables": [], "train_logs": [], "figures": []}
    if not results_dir.exists():
        return out
    split_uk, neg_type_uk = _evaluate_labels()
    parts = []
    # Main summary, then the word-level explanations (scripts/eval_explanations.py) and the reliability of the
    # conclusion (scripts/eval_reliability.py).
    for name in ("summary.md", "summary_explain.md", "summary_reliability.md"):
        path = results_dir / name
        if path.exists():
            parts.append(_summary_html(path.read_text(encoding="utf-8"), file_url))
    if parts:
        out["summary_html"] = Markup("".join(parts))
    out["key_results"] = key_results(results_dir, split_uk)
    out["reliability"] = reliability_results(results_dir, split_uk)
    out["reliability_takeaway"] = reliability_takeaway(out["reliability"])
    out["charts"] = selective_chart(results_dir, split_uk)

    order = list(TABLE_TITLES)
    csvs = sorted(results_dir.glob("metrics_*.csv"),
                  key=lambda p: (order.index(p.stem[8:]) if p.stem[8:] in order else len(order), p.stem))
    for path in csvs:
        name = path.stem[len("metrics_"):]
        try:
            html, n_rows = _csv_table(path, split_uk, neg_type_uk)
        except Exception as exc:  # empty or malformed table
            log.warning("Cannot read %s: %s", path, exc)
            continue
        out["tables"].append({"title": TABLE_TITLES.get(name, "Метрики: " + name.replace("_", " ")), "name": path.name,
                              "html": Markup(html), "truncated": n_rows > MAX_TABLE_ROWS, "n_rows": n_rows})

    for path in sorted(results_dir.glob("train_log_*.csv")):
        try:
            html, _ = _csv_table(path, split_uk, neg_type_uk)
        except Exception as exc:
            log.warning("Cannot read %s: %s", path, exc)
            continue
        suffix = path.stem[len("train_log_"):]
        out["train_logs"].append({"title": f"Журнал навчання, шлях {TRAIN_LOG_UK.get(suffix, suffix.replace('_', ' '))}",
                                  "name": path.name, "html": Markup(html)})

    figures = sorted({*results_dir.glob("*.png"), *results_dir.glob("figures/*.png")},
                     key=lambda p: _figure_order(p.stem))
    figures = [p for p in figures if not p.stem.startswith(HIDDEN_FIGURE_PREFIXES)]
    for path, layout in zip(figures, figure_layout([_aspect(p) for p in figures])):
        out["figures"].append({"path": path.relative_to(results_dir).as_posix(), "layout": layout,
                               "caption": site_terms(figure_caption(path.stem, split_uk)), "name": path.name})
    return out


# ---------------------------------------------------------------------------- app factory

def asset_version(static_dir: Path) -> str:
    """Cache-busting tag of style.css + app.js (letters only), so a browser never mixes a new page with old CSS."""
    digest = hashlib.sha1()
    for name in ("style.css", "app.js"):
        path = static_dir / name
        if path.exists():
            digest.update(path.read_bytes())
    return digest.hexdigest()[:10].translate(str.maketrans("0123456789abcdef", "ghjkmnpqrstvwxyz"))


def create_app(checker: Any = None, *, warmup: bool = True, results_dir: Path | None = None,
               examples_dir: Path | None = None, checker_timeout: float = 900.0) -> Flask:
    app = Flask(__name__)
    app.config.update(
        MAX_CONTENT_LENGTH=MAX_UPLOAD_MB * 1024 * 1024,
        RESULTS_DIR=Path(results_dir or config.RESULTS),
        EXAMPLES_DIR=Path(examples_dir or EXAMPLES_DIR),
        CHECKER_TIMEOUT=checker_timeout,
    )
    app.json.ensure_ascii = False
    service = ModelService(checker)
    app.extensions["model_service"] = service
    examples = load_examples(app.config["EXAMPLES_DIR"])
    examples_by_id = {ex["id"]: ex for ex in examples}
    path_b_net = config.PATH_B_BACKBONE_UK.get(config.PATH_B_BACKBONE, config.PATH_B_BACKBONE)

    app.jinja_env.globals["asset_v"] = asset_version(Path(app.static_folder or ""))
    app.jinja_env.globals.update(mode_uk=MODE_UK, path_b_net=path_b_net, max_text_len=MAX_TEXT_LEN,
                                 very_low=reliability.VERY_LOW)
    app.jinja_env.filters["mark_findings"] = mark_findings
    app.jinja_env.filters["pct"] = pct
    app.jinja_env.filters["num"] = lambda x, digits=2: f"{float(x):.{digits}f}".replace(".", ",")
    app.jinja_env.filters["pos"] = lambda p: f"{max(0.0, min(100.0, 100 * float(p))):.1f}"

    @app.context_processor
    def inject_status():
        return {"status": service.status()}

    def read_input() -> tuple[Image.Image, str, dict]:
        data = request.get_json(silent=True) if request.is_json else request.form
        if data is None:
            data = {}
        if not hasattr(data, "get"):
            raise InputError("Очікується JSON-об'єкт із полями text та image_data.")
        text = re.sub(r"\s+", " ", str(data.get("text", ""))).strip()
        if not text:
            raise InputError("Введіть опис зображення українською мовою.")
        if len(text) > MAX_TEXT_LEN:
            raise InputError(f"Опис задовгий: максимум {MAX_TEXT_LEN} символів (одне-два речення).")
        check_language(text)

        upload = request.files.get("image")
        if upload is not None and upload.filename:
            ext = upload.filename.rsplit(".", 1)[-1].lower() if "." in upload.filename else ""
            if ext not in ALLOWED_EXTENSIONS:
                raise InputError("Непідтримуваний тип файлу. Завантажте зображення JPG, PNG або WebP.")
            return _decode_image(upload.read()), text, {"kind": "upload", "name": upload.filename}
        if data.get("image_data"):
            return _decode_image(_decode_data_uri(str(data["image_data"]))), text, {"kind": "data"}
        example_id = str(data.get("example") or "")
        if example_id:
            ex = examples_by_id.get(example_id)
            if ex is None:
                raise InputError("Такого прикладу немає.")
            raw = (app.config["EXAMPLES_DIR"] / ex["file"]).read_bytes()
            # The example's note describes its own description; for an edited text it would be misleading.
            note = ex.get("note_uk") if text == ex.get("text_uk") else None
            return _decode_image(raw), text, {"kind": "example", "id": example_id, "title": ex["title"], "note": note}
        raise InputError("Додайте зображення (JPG, PNG або WebP) або виберіть приклад.")

    def run_check(image: Image.Image, text: str) -> dict:
        try:
            checker = service.get(timeout=app.config["CHECKER_TIMEOUT"])
        except TimeoutError:
            raise ServiceError("Моделі ще завантажуються. Спробуйте за хвилину.") from None
        except RuntimeError:
            raise ServiceError("Моделі не вдалося завантажити. Перезапустіть сайт; якщо не допоможе — перевірте, "
                               "чи завантажені моделі в теку models_cache.") from None
        try:
            result = _jsonable(checker.check(image, text))
        except Exception as exc:
            log.exception("Check failed")
            raise ServiceError(f"Під час перевірки сталася помилка ({type(exc).__name__}). "
                               "Спробуйте інше зображення або опис.", status=500) from exc
        return ensure_presentation(result)

    def render_index(error: str | None = None, text: str = "", code: int = 200):
        return render_template("index.html", active="check", examples=examples, error=error, text=text), code

    @app.get("/")
    def index():
        return render_index()

    @app.post("/check")
    def check():
        text = request.form.get("text", "")
        try:
            image, text, source = read_input()
            result = run_check(image, text)
        except InputError as exc:
            return render_index(str(exc), text, 400)
        except ServiceError as exc:
            return render_index(str(exc), text, exc.status)
        return render_template("result.html", active="check", r=result, v=result_view(result, path_b_net),
                               source=source, image_data=to_data_uri(image))

    @app.post("/api/check")
    def api_check():
        try:
            image, text, _ = read_input()
            return jsonify(api_view(run_check(image, text)))
        except InputError as exc:
            return jsonify(error=str(exc)), 400
        except ServiceError as exc:
            return jsonify(error=str(exc)), exc.status

    @app.get("/method")
    def method():
        return render_template("method.html", active="method", very_low_pct=pct(reliability.VERY_LOW))

    @app.get("/experiments")
    def experiments():
        data = collect_experiments(app.config["RESULTS_DIR"],
                                   file_url=lambda name: url_for("experiment_file", name=name))
        return render_template("experiments.html", active="experiments", data=data)

    @app.get("/experiments/files/<path:name>")
    def experiment_file(name: str):
        if Path(name).suffix.lower() not in {".png", ".csv", ".md"}:
            abort(404)
        return send_from_directory(app.config["RESULTS_DIR"], name)

    @app.get("/status")
    def status():
        return jsonify(service.status())

    @app.errorhandler(413)
    def too_large(_exc):
        message = f"Файл завеликий: максимум {MAX_UPLOAD_MB} МБ."
        if request.path.startswith("/api/"):
            return jsonify(error=message), 413
        return render_index(message, "", 413)  # the body was rejected, so the form is not readable

    @app.errorhandler(404)
    def not_found(_exc):
        if request.path.startswith("/api/"):
            return jsonify(error="Не знайдено."), 404
        return render_template("404.html", active=None), 404

    if warmup:
        service.start()
    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Веб-інтерфейс перевірки узгодженості зображення й опису.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--no-yolo", action="store_true", help="не запускати детектор об'єктів")
    parser.add_argument("--quiet", action="store_true",
                        help="не писати в консоль рядок про кожен запит (лише попередження й помилки)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.quiet:  # werkzeug keeps a level set before app.run()
        logging.getLogger("werkzeug").setLevel(logging.WARNING)
    if not config.enable_offline_mode():
        log.warning("Models are not fully cached yet: they will be downloaded from the Hugging Face Hub")

    checker = None
    if args.no_yolo:
        from semconsist.pipeline import ConsistencyChecker

        checker = ConsistencyChecker(use_yolo=False)
    app = create_app(checker)
    print(f"Відкрийте у браузері: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
