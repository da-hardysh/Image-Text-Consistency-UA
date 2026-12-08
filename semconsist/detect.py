"""Optional object detection (YOLO11n, COCO-80) used only to enrich the explanation.

The detector never influences the verdict. If ultralytics or the weights are unavailable,
:func:`detect_objects` silently returns an empty list.
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from PIL import Image

from semconsist import config

log = logging.getLogger(__name__)

os.environ.setdefault("YOLO_OFFLINE", "1")  # no update checks / telemetry once weights are local

YOLO_WEIGHTS = config.ROOT / "models_cache" / "ultralytics" / config.YOLO_MODEL
YOLO_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)  # must exist before ultralytics reads YOLO_CONFIG_DIR

# COCO-80 class names (as used by ultralytics) -> Ukrainian display names.
COCO_UK: dict[str, str] = {
    "person": "людина", "bicycle": "велосипед", "car": "автомобіль", "motorcycle": "мотоцикл",
    "airplane": "літак", "bus": "автобус", "train": "поїзд", "truck": "вантажівка", "boat": "човен",
    "traffic light": "світлофор", "fire hydrant": "пожежний гідрант", "stop sign": "знак «Стоп»",
    "parking meter": "паркомат", "bench": "лавка", "bird": "птах", "cat": "кіт", "dog": "собака",
    "horse": "кінь", "sheep": "вівця", "cow": "корова", "elephant": "слон", "bear": "ведмідь",
    "zebra": "зебра", "giraffe": "жирафа", "backpack": "рюкзак", "umbrella": "парасолька",
    "handbag": "сумка", "tie": "краватка", "suitcase": "валіза", "frisbee": "фрисбі", "skis": "лижі",
    "snowboard": "сноуборд", "sports ball": "м'яч", "kite": "повітряний змій",
    "baseball bat": "бейсбольна бита", "baseball glove": "бейсбольна рукавиця",
    "skateboard": "скейтборд", "surfboard": "дошка для серфінгу", "tennis racket": "тенісна ракетка",
    "bottle": "пляшка", "wine glass": "келих", "cup": "чашка", "fork": "виделка", "knife": "ніж",
    "spoon": "ложка", "bowl": "миска", "banana": "банан", "apple": "яблуко", "sandwich": "сендвіч",
    "orange": "апельсин", "broccoli": "броколі", "carrot": "морква", "hot dog": "хот-дог",
    "pizza": "піца", "donut": "пончик", "cake": "торт", "chair": "стілець", "couch": "диван",
    "potted plant": "вазон", "bed": "ліжко", "dining table": "стіл", "toilet": "унітаз",
    "tv": "телевізор", "laptop": "ноутбук", "mouse": "комп'ютерна миша", "remote": "пульт",
    "keyboard": "клавіатура", "cell phone": "телефон", "microwave": "мікрохвильовка",
    "oven": "духовка", "toaster": "тостер", "sink": "раковина", "refrigerator": "холодильник",
    "book": "книжка", "clock": "годинник", "vase": "ваза", "scissors": "ножиці",
    "teddy bear": "плюшевий ведмедик", "hair drier": "фен", "toothbrush": "зубна щітка",
}

# Ukrainian lemmas that count as "mentioning" a detected class in a description
# (used by the pipeline to highlight object chips). The display name's last word is always included.
COCO_UK_SYNONYMS: dict[str, set[str]] = {
    "person": {"людина", "люди", "чоловік", "жінка", "хлопчик", "дівчинка", "дитина", "діти", "хлопець",
               "дівчина", "малюк", "юнак", "пара", "турист", "спортсмен", "велосипедист", "натовп",
               "чоловіки", "жінки", "дівчата", "хлопці", "людей"},
    "bicycle": {"велосипед", "велосипеди", "байк", "ровер"},
    "car": {"автомобіль", "машина", "авто", "автівка", "кабріолет", "седан"},
    "motorcycle": {"мотоцикл", "мопед", "скутер"},
    "airplane": {"літак", "аероплан", "гідроплан"},
    "train": {"поїзд", "потяг", "електричка", "вагон"},
    "truck": {"вантажівка", "фура"},
    "boat": {"човен", "катер", "яхта", "корабель", "пірога"},
    "bench": {"лавка", "лава"},
    "bird": {"птах", "пташка", "голуб", "чайка", "папуга"},
    "cat": {"кіт", "кішка", "котик", "кошеня"},
    "dog": {"собака", "пес", "цуценя", "песик"},
    "horse": {"кінь", "коні", "поні", "кобила"},
    "sports ball": {"м'яч", "мʼяч"},
    "cup": {"чашка", "кружка", "горнятко"},
    "wine glass": {"келих", "бокал"},
    "couch": {"диван", "канапа", "софа"},
    "dining table": {"стіл", "столик"},
    "tv": {"телевізор", "екран"},
    "cell phone": {"телефон", "смартфон", "мобільний"},
    "book": {"книжка", "книга"},
    "potted plant": {"вазон", "рослина"},
    "handbag": {"сумка", "сумочка"},
}

_model = None
_model_lock = threading.Lock()
_unavailable = False


def _ensure_weights() -> Path | None:
    if YOLO_WEIGHTS.exists():
        return YOLO_WEIGHTS
    YOLO_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    try:  # one-time download of the official release asset into the project cache
        from ultralytics.utils.downloads import attempt_download_asset

        attempt_download_asset(str(YOLO_WEIGHTS))
    except Exception as exc:  # network off, ultralytics missing, ...
        log.warning("YOLO weights unavailable: %s", exc)
    return YOLO_WEIGHTS if YOLO_WEIGHTS.exists() else None


def load_detector():
    """Return the cached YOLO model or ``None`` when detection is unavailable."""
    global _model, _unavailable
    if _model is not None or _unavailable:
        return _model
    with _model_lock:
        if _model is not None or _unavailable:
            return _model
        try:
            from ultralytics import YOLO

            weights = _ensure_weights()
            if weights is None:
                raise FileNotFoundError(YOLO_WEIGHTS)
            _model = YOLO(str(weights))
        except Exception as exc:
            log.warning("Object detection disabled: %s", exc)
            _unavailable = True
    return _model


def is_available() -> bool:
    return load_detector() is not None


def detect_objects(image: Image.Image, conf: float = 0.35, device: str = "cpu") -> list[dict]:
    """Detect COCO objects and aggregate them per class.

    Returns ``[{"label_en", "label_uk", "count", "conf"}]`` sorted by count, then confidence;
    ``conf`` is the highest confidence among the instances of the class.
    """
    model = load_detector()
    if model is None:
        return []
    try:
        with _model_lock:  # ultralytics predictors are not thread-safe
            result = model.predict(image.convert("RGB"), conf=conf, device=device, verbose=False)[0]
    except Exception as exc:
        log.warning("Object detection failed: %s", exc)
        return []

    names = result.names
    found: dict[str, dict] = {}
    for cls_id, score in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        label = names[int(cls_id)]
        item = found.setdefault(label, {"label_en": label, "label_uk": COCO_UK.get(label, label),
                                        "count": 0, "conf": 0.0})
        item["count"] += 1
        item["conf"] = round(max(item["conf"], float(score)), 3)
    return sorted(found.values(), key=lambda d: (-d["count"], -d["conf"]))


def mention_lemmas(label_en: str) -> set[str]:
    """Ukrainian lemmas whose presence in a description counts as mentioning ``label_en``."""
    lemmas = set(COCO_UK_SYNONYMS.get(label_en, set()))
    display = COCO_UK.get(label_en)
    if display:
        lemmas.add(display.split()[-1].strip("«»").lower())
    return lemmas
