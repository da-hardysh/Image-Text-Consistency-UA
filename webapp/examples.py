"""Demo examples for the web app: a few Crossmodal-3600 images with ready Ukrainian descriptions.

Run ``python -m webapp.examples`` once to (re)build ``webapp/static/examples``. When the XM3600
parquet is not available, simple synthetic placeholder images are drawn with PIL instead.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

from PIL import Image, ImageDraw

from semconsist import config

EXAMPLES_DIR = Path(__file__).resolve().parent / "static" / "examples"
EXAMPLES_JSON = EXAMPLES_DIR / "examples.json"
MAX_SIDE = 640

EXPECTED_UK = {
    "consistent": "Правильний опис",
    "inconsistent": "Хибний опис",
    "partial": "Частково хибний",
    "ambiguous": "Неоднозначний",
}

XM3600_EXAMPLES = [
    {"id": "cat", "image_id": "56a1e9f45b126934", "title": "Кіт на килимку", "expected": "consistent",
     "text_uk": "Смугастий кіт з білими лапками лежить на темному килимку.",
     "note_uk": "Звичайний правильний опис."},
    {"id": "girl", "image_id": "1554f6fd493281ec", "title": "Дівчинка з велосипедом", "expected": "consistent",
     "text_uk": "Дівчинка в білому шоломі стоїть із велосипедом на мокрій дорозі.",
     "note_uk": "Правильний опис; детектор знайде людину й велосипед."},
    {"id": "dogs", "image_id": "57f94f44dffb085a", "title": "Собаки на дивані", "expected": "inconsistent",
     "text_uk": "Дві кішки граються на зеленій траві.",
     "note_uk": "Хибний опис: насправді дві собаки сплять на дивані."},
    {"id": "bike", "image_id": "376bf47809f2fab2", "title": "Синій чи блакитний?", "expected": "ambiguous",
     "text_uk": "Блакитний велосипед стоїть у приміщенні біля вікна.",
     "note_uk": "Велосипед темно-синій. Українською «блакитний» тут неточно, "
                "але англійською і «синій», і «блакитний» — це «blue»."},
    {"id": "carriage", "image_id": "043cfbb97cf7d0ef", "title": "Прогулянка в кареті", "expected": "partial",
     "text_uk": "Чоловік і жінка сидять у червоній кареті, а навколо лежить глибокий сніг.",
     "note_uk": "Перша частина правдива, друга — ні: снігу на фото немає."},
    {"id": "race", "image_id": "131c8077544ca677", "title": "Гоночна машина", "expected": "consistent",
     "text_uk": "Синя гоночна машина з номером 9 їде трасою.",
     "note_uk": "Правильний опис з кольором і числом."},
]

PLACEHOLDER_EXAMPLES = [
    {"id": "red-circle", "title": "Червоне коло", "expected": "consistent",
     "text_uk": "Велике червоне коло на білому тлі.", "note_uk": "Синтетичне зображення (заглушка)."},
    {"id": "two-squares", "title": "Два квадрати", "expected": "inconsistent",
     "text_uk": "Три зелені трикутники на чорному тлі.", "note_uk": "Хибний опис: насправді два жовті квадрати."},
    {"id": "navy-square", "title": "Синій чи блакитний?", "expected": "ambiguous",
     "text_uk": "Блакитний квадрат на білому тлі.",
     "note_uk": "Квадрат темно-синій; англійською обидва кольори — «blue»."},
    {"id": "sun-sea", "title": "Сонце над морем", "expected": "consistent",
     "text_uk": "Жовте сонце над синім морем.", "note_uk": "Синтетичне зображення (заглушка)."},
]


def _fit(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def _draw_placeholder(example_id: str) -> Image.Image:
    img = Image.new("RGB", (480, 360), "white")
    d = ImageDraw.Draw(img)
    if example_id == "red-circle":
        d.ellipse((140, 80, 340, 280), fill=(220, 30, 40))
    elif example_id == "two-squares":
        d.rectangle((70, 110, 210, 250), fill=(245, 200, 20))
        d.rectangle((270, 110, 410, 250), fill=(245, 200, 20))
    elif example_id == "navy-square":
        d.rectangle((150, 90, 330, 270), fill=(20, 40, 120))
    else:
        d.rectangle((0, 200, 480, 360), fill=(20, 70, 170))
        d.ellipse((190, 60, 290, 160), fill=(250, 210, 30))
    return img


def build_examples(out_dir: Path = EXAMPLES_DIR) -> list[dict]:
    """Write example images + examples.json; returns the example list."""
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet = config.XM3600_DIR / "uk-00000-of-00001.parquet"
    examples: list[dict] = []
    if parquet.exists():
        import pyarrow.parquet as pq

        wanted = {e["image_id"]: e for e in XM3600_EXAMPLES}
        table = pq.read_table(parquet, columns=["image_id", "image"])
        images = {row["image_id"]: row["image"]["bytes"] for row in table.to_pylist() if row["image_id"] in wanted}
        for ex in XM3600_EXAMPLES:
            if ex["image_id"] not in images:
                continue
            fname = f"{ex['id']}.jpg"
            _fit(Image.open(io.BytesIO(images[ex["image_id"]]))).save(out_dir / fname, quality=88)
            examples.append({**ex, "file": fname, "source": "Crossmodal-3600 (Open Images, CC BY 2.0)"})
    if not examples:
        for ex in PLACEHOLDER_EXAMPLES:
            fname = f"{ex['id']}.png"
            _draw_placeholder(ex["id"]).save(out_dir / fname)
            examples.append({**ex, "file": fname, "source": "синтетичне зображення"})
    for ex in examples:
        ex["expected_uk"] = EXPECTED_UK[ex["expected"]]
    (out_dir / "examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    return examples


def load_examples(examples_dir: Path = EXAMPLES_DIR) -> list[dict]:
    path = examples_dir / "examples.json"
    if not path.exists():
        try:
            return build_examples(examples_dir)
        except OSError:
            return []
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    for ex in build_examples():
        print(f"{ex['file']:<16} {ex['expected']:<13} {ex['text_uk']}")
