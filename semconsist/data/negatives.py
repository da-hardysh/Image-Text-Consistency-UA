"""Automatic generation of Ukrainian negative (inconsistent) captions.

A negative is a minimal edit of a correct caption that makes it contradict the image:

* ``color``     - a colour adjective is replaced by a clearly different colour;
* ``number``    - the number of the subject changes (one -> two/three, two -> four, three -> one ...);
* ``object``    - a noun is replaced by another noun of the same semantic group
                  (people, animals, vehicles, clothing, objects, places);
* ``action``    - a verb is replaced by a contrasting verb (sits -> stands, laughs -> cries ...);
* ``role_swap`` - the animate subject and the animate object exchange roles.

``make_translation_traps`` produces a separate kind of edit: Ukrainian distinctions that collapse
in English (синій/блакитний -> "blue", дівчина/дівчинка -> "girl", велосипедист/велосипедистка ->
"cyclist", ...). Such captions are labelled *ambiguous* and are used only to test whether the
method answers "unsure" when the direct and the translated path disagree.

Every edit keeps Ukrainian agreement (case, number, gender, animacy, numeral government, verb
agreement) with the help of pymorphy3. A word is edited only when all plausible morphological
readings of it lead to the same output; otherwise the edit is skipped (precision over recall).
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from functools import lru_cache

import pymorphy3

NEG_TYPES = ("color", "number", "object", "action", "role_swap")
TRAP_TYPE = "translation_trap"

# --------------------------------------------------------------------------------------------
# Curated vocabularies (frequent Multi30K-uk words)
# --------------------------------------------------------------------------------------------

COLORS = (
    "білий", "чорний", "червоний", "синій", "блакитний", "зелений", "жовтий",
    "помаранчевий", "рожевий", "фіолетовий", "коричневий", "сірий",
)
_COLOR_ALIASES = {"оранжевий": "помаранчевий"}
# Pairs that are perceptually close or often used interchangeably by annotators;
# a negative must not replace one colour by its close neighbour.
_CLOSE_COLORS = {
    frozenset(p) for p in (
        ("синій", "блакитний"), ("синій", "фіолетовий"), ("рожевий", "фіолетовий"),
        ("червоний", "рожевий"), ("червоний", "помаранчевий"), ("жовтий", "помаранчевий"),
        ("коричневий", "помаранчевий"), ("білий", "сірий"), ("чорний", "сірий"),
    )
}
# Shade prefixes and the colours they combine with ("темно-синій", but not "темно-білий").
_CHROMATIC = {"червоний", "синій", "блакитний", "зелений", "жовтий", "помаранчевий", "рожевий", "фіолетовий"}
_COLOR_PREFIXES = {
    "темно": (_CHROMATIC | {"коричневий", "сірий"}) - {"жовтий", "блакитний", "рожевий"},
    "світло": _CHROMATIC | {"коричневий", "сірий"},
    "яскраво": _CHROMATIC,
    "блідо": _CHROMATIC - {"помаранчевий"},
    "ніжно": {"рожевий", "блакитний", "зелений", "фіолетовий", "жовтий"},
}

ANIMAL_COLORS = ("білий", "чорний", "коричневий", "сірий")
ANIMALS = {
    "собака", "пес", "собачка", "цуценя", "кіт", "кішка", "кошеня", "кінь", "поні", "корова", "теля",
    "бик", "вівця", "коза", "птах", "пташка", "голуб", "качка", "гуска", "курка", "верблюд", "слон",
    "ведмідь", "ведмедик", "панда", "мавпа", "кролик", "риба", "рибка", "олень", "білка", "лев", "тигр",
}

# Semantic groups for object swaps: source lemma -> replacements of the same group.
_PEOPLE_SWAPS = {
    "чоловік": ["жінка", "дівчинка", "хлопчик"],
    "жінка": ["чоловік", "хлопчик", "дівчинка"],
    "хлопчик": ["дівчинка", "чоловік", "жінка"],
    "дівчинка": ["хлопчик", "жінка", "чоловік"],
    "хлопець": ["дівчина", "жінка", "дівчинка"],
    "дівчина": ["хлопець", "чоловік", "хлопчик"],
    "дитина": ["чоловік", "жінка"],
    "малюк": ["чоловік", "жінка"],
    "дама": ["чоловік", "хлопчик"],
    "джентльмен": ["жінка", "дівчинка"],
}
_SPORT_PLAYERS = ["футболіст", "баскетболіст", "бейсболіст", "хокеїст", "тенісист", "волейболіст"]
_RIDERS = ["велосипедист", "скейтбордист", "сноубордист", "лижник", "серфер", "мотоцикліст"]
_MUSICIANS = ["гітарист", "барабанщик", "скрипаль"]
_ANIMAL_SWAPS = {
    "собака": ["кіт", "кінь"],
    "пес": ["кіт", "кінь"],
    "кіт": ["собака", "птах"],
    "кішка": ["собака", "птах"],
    "кінь": ["собака", "корова", "верблюд"],
    "корова": ["кінь", "вівця"],
    "вівця": ["корова", "собака"],
    "птах": ["собака", "кіт"],
    "верблюд": ["кінь", "слон"],
    "слон": ["кінь", "верблюд"],
    "качка": ["собака", "кіт"],
}
_VEHICLE_SWAPS = {
    "велосипед": ["мотоцикл", "скейтборд"],
    "мотоцикл": ["велосипед"],
    "скейтборд": ["велосипед"],
    "автомобіль": ["автобус", "мотоцикл", "вантажівка"],
    "машина": ["автобус", "мотоцикл", "вантажівка"],
    "автобус": ["автомобіль", "поїзд"],
    "вантажівка": ["автобус", "автомобіль"],
    "поїзд": ["автобус"],
}
_CLOTHING_SWAPS = {
    "сорочка": ["сукня", "куртка", "светр"],
    "футболка": ["сукня", "куртка", "светр"],
    "куртка": ["сукня", "футболка"],
    "светр": ["футболка", "сукня"],
    "пальто": ["футболка", "купальник"],
    "сукня": ["костюм", "штани", "сорочка"],
    "костюм": ["сукня", "шорти"],
    "шорти": ["штани", "сукня"],
    "штани": ["шорти", "спідниця", "сукня"],
    "джинси": ["шорти", "спідниця"],
    "спідниця": ["штани", "шорти"],
    "капелюх": ["шолом"],
    "шолом": ["капелюх", "шапка"],
    "шапка": ["шолом"],
    "каска": ["капелюх", "шапка"],
    "кепка": ["шолом"],
    "купальник": ["сукня", "пальто"],
}
_THING_SWAPS = {
    "гітара": ["скрипка", "барабан"],
    "скрипка": ["гітара", "барабан"],
    "барабан": ["гітара", "скрипка"],
    "м'яч": ["парасолька", "книга"],
    "книга": ["газета", "телефон"],
    "книжка": ["газета", "телефон"],
    "газета": ["книга"],
    "телефон": ["книга"],
    "парасолька": ["сумка", "прапор"],
    "сумка": ["парасолька"],
    "прапор": ["парасолька"],
    "пляшка": ["чашка"],
    "чашка": ["пляшка"],
}
_PLACE_SWAPS = {
    "вулиця": ["пляж", "сцена", "кухня"],
    "тротуар": ["пляж", "сцена"],
    "дорога": ["пляж", "сцена"],
    "пляж": ["вулиця", "сцена"],
    "сцена": ["вулиця", "пляж", "кухня"],
    "кухня": ["вулиця", "сцена"],
    "ринок": ["пляж", "сцена"],
    "сніг": ["пісок", "трава"],
    "пісок": ["сніг", "трава"],
    "трава": ["пісок", "сніг"],
    "вода": ["пісок", "сніг"],
    "парк": ["магазин", "ресторан"],
    "магазин": ["парк", "ліс"],
    "ліс": ["магазин", "ресторан"],
    "ресторан": ["парк", "ліс"],
    "кімната": ["ліс", "парк"],
    "басейн": ["парк", "ліс"],
    "місто": ["ліс"],
}
# Locative prepositions each place takes ("на вулиці", but "у парку").
_PLACE_PREPS = {
    "вулиця": {"на"}, "тротуар": {"на"}, "дорога": {"на"}, "пляж": {"на"}, "сцена": {"на"},
    "кухня": {"на"}, "ринок": {"на"}, "сніг": {"на", "у"}, "пісок": {"на", "у"},
    "трава": {"на", "у"}, "вода": {"на", "у"}, "парк": {"у"}, "магазин": {"у"}, "ліс": {"у"},
    "ресторан": {"у"}, "кімната": {"у"}, "басейн": {"у"}, "місто": {"у"},
}
# Places that read naturally as a route in the instrumental ("йде вулицею", "біжить пляжем").
_ROUTE_PLACES = {"вулиця", "дорога", "тротуар", "пляж", "парк", "ліс"}
# Open surfaces one can move "по" (along).
_SURFACES = _ROUTE_PLACES | {"сніг", "пісок", "трава", "вода", "сцена"}
_SPATIAL_PREPS = {
    "по", "біля", "через", "вздовж", "уздовж", "до", "від", "з", "із", "зі", "серед", "посеред", "поруч",
    "навколо", "довкола", "перед", "за", "під", "над", "коло", "поблизу", "навпроти", "край", "повз",
}
# Age/sex modifiers restrict which people nouns can replace the head ("маленька дівчинка").
_CHILDREN = {"хлопчик", "дівчинка", "дитина", "малюк"}
_ADULTS = {"чоловік", "жінка", "дама", "джентльмен"}
_PEOPLE_BY_MODIFIER = {
    **dict.fromkeys(("маленький", "крихітний", "малий", "малесенький"), _CHILDREN),
    **dict.fromkeys(("літній", "старий", "дорослий", "старший", "сивий", "лисий"), _ADULTS),
    **dict.fromkeys(("бородатий", "вусатий"), {"чоловік", "джентльмен"}),
    "вагітний": set(),
}
_MALE_CUES = {"борода", "бородатий", "вуса", "вусатий", "лисина"}
# Prepositions after which a swap would produce an odd phrase ("розмовляє по телефону").
_BLOCKED_PREPS = {"телефон": {"по"}}


def _group(names: list[str]) -> dict[str, list[str]]:
    return {n: [m for m in names if m != n] for n in names}


OBJECT_GROUPS: dict[str, dict[str, list[str]]] = {
    "people": {**_PEOPLE_SWAPS, **_group(_SPORT_PLAYERS), **_group(_RIDERS), **_group(_MUSICIANS)},
    "animals": _ANIMAL_SWAPS,
    "vehicles": _VEHICLE_SWAPS,
    "clothing": _CLOTHING_SWAPS,
    "objects": _THING_SWAPS,
    "places": _PLACE_SWAPS,
}
OBJECT_SWAPS: dict[str, list[str]] = {k: v for group in OBJECT_GROUPS.values() for k, v in group.items()}
CLOTHING = set(_CLOTHING_SWAPS)
_INANIMATE_LEMMAS = {
    w for group in (_VEHICLE_SWAPS, _CLOTHING_SWAPS, _THING_SWAPS, _PLACE_SWAPS)
    for k, v in group.items() for w in (k, *v)
}

# Contrasting verbs with compatible government; all imperfective.
ACTION_SWAPS = {
    "стояти": ["сидіти", "лежати"],
    "сидіти": ["стояти", "лежати"],
    "лежати": ["сидіти", "стояти"],
    "йти": ["бігти"],
    "іти": ["бігти"],
    "бігти": ["йти"],
    "бігати": ["ходити"],
    "ходити": ["бігати"],
    "гуляти": ["бігати"],
    "стрибати": ["бігти"],
    "посміхатися": ["плакати"],
    "усміхатися": ["плакати"],
    "сміятися": ["плакати"],
    "плакати": ["сміятися"],
    "читати": ["писати"],
    "писати": ["читати"],
    "їсти": ["готувати"],
    "готувати": ["їсти"],
    "ловити": ["кидати"],
    "кидати": ["ловити"],
    "штовхати": ["тягнути"],
    "тягнути": ["штовхати"],
    "купувати": ["продавати"],
    "продавати": ["купувати"],
    "відкривати": ["закривати"],
    "закривати": ["відкривати"],
    "підніматися": ["спускатися"],
    "спускатися": ["підніматися"],
    "фотографувати": ["малювати"],
    "малювати": ["фотографувати"],
    "обіймати": ["штовхати"],
    "мити": ["фарбувати"],
    "пити": ["наливати"],
    "спати": ["танцювати"],
    "танцювати": ["сидіти", "спати"],
}
GERUND_SWAPS = {
    "сидячи": ["стоячи", "лежачи"],
    "стоячи": ["сидячи", "лежачи"],
    "лежачи": ["сидячи", "стоячи"],
    "посміхаючись": ["плачучи"],
    "усміхаючись": ["плачучи"],
    "сміючись": ["плачучи"],
}
# "Іде дощ" (it rains) or "йде гра" (a game is on) must not become "біжить дощ".
_IMPERSONAL_SUBJECTS = {"дощ", "сніг", "гра", "матч", "змагання", "концерт", "вистава", "робота",
                        "ремонт", "процес", "урок", "фільм", "шоу", "будівництво", "мова", "час"}
_RELATIVE_WORDS = {"який", "яка", "яке", "які", "котрий", "котра", "котре", "котрі"}

# Transitive verbs for role swaps; the value is the preposition introducing the object, if any.
ROLE_VERBS = {
    "обіймати": None, "цілувати": None, "тримати": None, "нести": None, "штовхати": None,
    "тягнути": None, "переслідувати": None, "годувати": None, "фотографувати": None,
    "малювати": None, "кусати": None, "лизати": None, "ловити": None, "тренувати": None,
    "навчати": None, "вчити": None, "нюхати": None, "вигулювати": None, "оглядати": None,
    "розглядати": None, "мити": None, "вести": None, "катати": None, "чесати": None,
    "рятувати": None, "дивитися": "на", "вказувати": "на", "кричати": "на", "гавкати": "на",
    "спостерігати": "за", "гнатися": "за",
}

# Pairs that differ in Ukrainian but collapse into one English word. хлопець/хлопчик is left out:
# NLLB keeps it apart ("young man" / "boy") in about 70 % of Multi30K captions.
TRAP_COLORS = {"синій": "блакитний", "блакитний": "синій"}
TRAP_NOUNS = {
    "дівчина": "дівчинка", "дівчинка": "дівчина",
    "капелюх": "шапка", "шапка": "капелюх",
}
_GENDERED_PROFESSIONS = (
    ("велосипедист", "велосипедистка"), ("футболіст", "футболістка"), ("баскетболіст", "баскетболістка"),
    ("тенісист", "тенісистка"), ("скейтбордист", "скейтбордистка"), ("сноубордист", "сноубордистка"),
    ("турист", "туристка"), ("спортсмен", "спортсменка"), ("студент", "студентка"),
    ("музикант", "музикантка"), ("співак", "співачка"), ("танцюрист", "танцюристка"),
    ("працівник", "працівниця"), ("робітник", "робітниця"), ("учень", "учениця"),
    ("вчитель", "вчителька"), ("кухар", "кухарка"), ("офіціант", "офіціантка"),
    ("продавець", "продавчиня"), ("лікар", "лікарка"), ("серфер", "серферка"),
    ("бігун", "бігунка"), ("гравець", "гравчиня"), ("плавець", "плавчиня"),
)
for _m, _f in _GENDERED_PROFESSIONS:
    TRAP_NOUNS[_m] = _f
    TRAP_NOUNS[_f] = _m

# Nouns denoting groups or masses: they do not take a numeral naturally.
_GROUP_NOUNS = {
    "група", "натовп", "пара", "команда", "сім'я", "родина", "купа", "юрба", "ряд", "черга",
    "гурт", "оркестр", "хор", "компанія", "зграя", "стадо", "табун", "людство", "екіпаж", "клас",
}
_COUNTABLE_THINGS = set(_VEHICLE_SWAPS) | set(_THING_SWAPS) | {"човен", "дерево", "будинок", "стілець"}

# --------------------------------------------------------------------------------------------
# Morphology helpers
# --------------------------------------------------------------------------------------------

_CASES = ("nomn", "gent", "datv", "accs", "ablt", "loct", "voct")
_GENDERS = ("masc", "femn", "neut")
_VERB_KEYS = {"pres", "futr", "past", "1per", "2per", "3per", "sing", "plur", "masc", "femn", "neut", "infn", "impr"}
_BAD_LEXEMES = {"Surn", "Name", "Patr", "Dist", "Infr", "Slng", "Fixd"}

_PREP_CASES = {
    **dict.fromkeys(("у", "в", "уві", "ві"), {"loct", "accs", "gent"}),
    "на": {"loct", "accs"},
    **dict.fromkeys(("з", "із", "зі", "зо"), {"ablt", "gent", "accs"}),
    **dict.fromkeys(
        ("біля", "до", "від", "для", "без", "серед", "навколо", "довкола", "поблизу", "вздовж",
         "уздовж", "коло", "позаду", "посеред", "після", "крім", "проти", "навпроти", "всередині",
         "усередині", "замість", "обабіч", "поверх", "серед", "поруч", "кругом"),
        {"gent"},
    ),
    **dict.fromkeys(("під", "підо"), {"ablt", "accs"}),
    **dict.fromkeys(("над", "наді", "перед", "переді"), {"ablt"}),
    "за": {"ablt", "accs", "gent"},
    **dict.fromkeys(("між", "поміж"), {"ablt", "gent"}),
    **dict.fromkeys(("через", "крізь", "про", "повз", "попри"), {"accs"}),
    "по": {"loct", "datv", "accs"},
    "при": {"loct"},
    **dict.fromkeys(("о", "об"), {"loct", "accs"}),
    **dict.fromkeys(("понад", "поза"), {"ablt", "accs"}),
}
_LOC_PREPS = {"на": "на", "у": "у", "в": "у", "уві": "у", "ві": "у"}

_STOP_WORDS = {
    "а", "але", "поки", "доки", "коли", "що", "де", "куди", "звідки", "бо", "оскільки", "щоб",
    "тоді", "як", "ніби", "наче", "мов", "немов", "хоча", "якщо", "аби", "чий", "чия", "чиє", "чиї",
}
_COORD = {"і", "й", "та"}
_SAM = {"masc": "сам", "femn": "сама", "neut": "саме", "plur": "самі"}
_QUANTIFIERS = {"кілька", "декілька", "багато", "небагато", "чимало", "безліч"}
# Words that make a plural subject distributive ("двоє..., один ..., а інший ...").
_DISTRIBUTIVE = {
    "один", "одна", "одне", "одного", "одному", "інший", "інша", "інше", "інші", "обидва", "обидві",
    "обоє", "кожен", "кожна", "кожний", "кожне", "разом", "другий", "друга", "перший", "перша",
    "деякі", "решта", "всі", "усі", "більшість", "дехто",
}
_GENDERED_ANAPHORS = {"він", "вона", "нього", "неї", "ним", "нею", "йому", "їй", "ньому", "ній", "його", "її"}
# Personal pronouns that may refer back to the subject: changing its number would break them.
_ANAPHORS = {"він", "вона", "вони", "нього", "неї", "них", "ним", "нею", "ними", "йому", "їй", "їм", "ньому", "ній"}

# Numerals: surface forms of 2..6 (cardinal and collective) by case.
_NUMERALS = {
    2: {"card_m": "два", "card_f": "дві", "coll": "двоє", "gent": "двох", "datv": "двом", "ablt": "двома"},
    3: {"card_m": "три", "card_f": "три", "coll": "троє", "gent": "трьох", "datv": "трьом", "ablt": "трьома"},
    4: {"card_m": "чотири", "card_f": "чотири", "coll": "четверо", "gent": "чотирьох", "datv": "чотирьом",
        "ablt": "чотирма"},
    5: {"card_m": "п'ять", "card_f": "п'ять", "coll": "п'ятеро", "gent": "п'ятьох", "datv": "п'ятьом",
        "ablt": "п'ятьма"},
    6: {"card_m": "шість", "card_f": "шість", "coll": "шестеро", "gent": "шістьох", "datv": "шістьом",
        "ablt": "шістьма"},
    7: {"card_m": "сім", "card_f": "сім", "coll": "семеро", "gent": "сімох", "datv": "сімом", "ablt": "сімома"},
    8: {"card_m": "вісім", "card_f": "вісім", "coll": "восьмеро", "gent": "вісьмох", "datv": "вісьмом",
        "ablt": "вісьмома"},
}


def _numeral_surface_table() -> dict[str, list[tuple[int, str, str]]]:
    """surface form -> [(count, kind, case)], kind in {'card', 'coll', 'obl'}."""
    table: dict[str, list[tuple[int, str, str]]] = {}
    for n, forms in _NUMERALS.items():
        for key, kind in (("card_m", "card"), ("card_f", "card"), ("coll", "coll")):
            for case in ("nomn", "accs"):
                entry = (n, kind, case)
                if entry not in table.setdefault(forms[key], []):
                    table[forms[key]].append(entry)
        for case in ("gent", "accs", "loct"):
            table.setdefault(forms["gent"], []).append((n, "obl", case))
        table.setdefault(forms["datv"], []).append((n, "obl", "datv"))
        table.setdefault(forms["ablt"], []).append((n, "obl", "ablt"))
    for word, n in (("п'яти", 5), ("шести", 6)):
        table[word] = [(n, "obl", c) for c in ("gent", "datv", "loct")]
    table["п'ятьома"] = [(5, "obl", "ablt")]
    table["шістьома"] = [(6, "obl", "ablt")]
    return table


_NUM_SURFACE = _numeral_surface_table()

# "люди" is the suppletive plural of "людина"; pymorphy3 does not link them.
_SUPPLETIVE = {
    "людина": {"nomn": "люди", "gent": "людей", "datv": "людям", "accs": "людей", "ablt": "людьми",
               "loct": "людях"},
}
# Indeclinable nouns: one form for every case and number ("у фіолетовому пальто").
_INDECLINABLE = {"пальто", "кафе", "метро", "таксі", "поні", "кіно", "шосе", "кенгуру", "радіо", "піаніно", "кімоно"}
# Plural used after два/три/чотири when it differs from the ordinary plural ("дві дівчини", not "дівчата").
_PAUCAL_FORMS = {"дівчина": "дівчини"}
_SUPPLETIVE_PARSES: dict[str, list[tuple[str, str]]] = {}
for _lemma, _forms in _SUPPLETIVE.items():
    for _case, _form in _forms.items():
        _SUPPLETIVE_PARSES.setdefault(_form, []).append((_lemma, _case))

_morph: pymorphy3.MorphAnalyzer | None = None


def _analyzer() -> pymorphy3.MorphAnalyzer:
    global _morph
    if _morph is None:
        _morph = pymorphy3.MorphAnalyzer(lang="uk")
    return _morph


def _norm(word: str) -> str:
    return word.lower().replace("’", "'").replace("ʼ", "'").replace("`", "'")


def _case_of(grams) -> str | None:
    for c in _CASES:
        if c in grams:
            return c
    return None


def _gender_of(grams) -> str | None:
    for g in _GENDERS:
        if g in grams:
            return g
    return None


@dataclass(frozen=True)
class _P:
    """A simplified morphological parse."""

    lemma: str
    pos: str
    grams: frozenset

    @property
    def case(self) -> str | None:
        return _case_of(self.grams)

    @property
    def number(self) -> str:
        return "plur" if "plur" in self.grams else "sing"

    @property
    def gender(self) -> str | None:
        return _gender_of(self.grams)


@lru_cache(maxsize=None)
def _parses(word: str) -> tuple[_P, ...]:
    """All parses of a normalised word; a missing case of a nominal form means nominative."""
    out = []
    for p in _analyzer().parse(word):
        grams = set(p.tag.grammemes)
        pos = p.tag.POS or ""
        if pos in ("NOUN", "ADJF", "NPRO", "NUMR") and _case_of(grams) is None:
            grams.add("nomn")
        out.append(_P(p.normal_form, pos, frozenset(grams)))
    for lemma, case in _SUPPLETIVE_PARSES.get(word, []):
        out.append(_P(lemma, "NOUN", frozenset({"NOUN", "anim", "plur", case})))
    return tuple(out)


@lru_cache(maxsize=None)
def _known(word: str) -> bool:
    return _analyzer().word_is_known(word)


@lru_cache(maxsize=None)
def _lexeme(lemma: str, pos: str, aspect: str | None = None) -> tuple[tuple[str, frozenset], ...]:
    """Forms of the most complete regular paradigm of ``lemma`` with part of speech ``pos``.

    For verbs that exist in both aspects ("проходити") ``aspect`` selects the paradigm.
    """
    cands = [
        p for p in _analyzer().parse(lemma)
        if p.normal_form == lemma and p.tag.POS == pos and not ({"Surn", "Name", "Patr"} & set(p.tag.grammemes))
    ]
    # Prefer standard paradigms; rare/dialectal ones only when nothing else exists ("білокурий").
    cands = [p for p in cands if not (_BAD_LEXEMES & set(p.tag.grammemes))] or cands
    if aspect is not None:
        cands = [p for p in cands if aspect in p.tag.grammemes] or cands
    if pos == "NOUN" and lemma in _INANIMATE_LEMMAS:
        cands = [p for p in cands if "inan" in p.tag.grammemes] or cands
    if not cands:
        return ()
    best = max(cands, key=lambda p: len(p.lexeme))
    forms = []
    for f in best.lexeme:
        grams = set(f.tag.grammemes)
        if _case_of(grams) is None and pos in ("NOUN", "ADJF", "NPRO", "NUMR"):
            grams.add("nomn")
        forms.append((f.word, frozenset(grams)))
    return tuple(forms)


@dataclass(frozen=True)
class _NounInfo:
    gender: str | None
    anim: bool
    pltm: bool


@lru_cache(maxsize=None)
def _noun_info(lemma: str) -> _NounInfo | None:
    lex = _lexeme(lemma, "NOUN")
    if not lex:
        return None
    grams = lex[0][1]
    pltm = "Pltm" in grams or all("plur" in g for _, g in lex)
    return _NounInfo(None if pltm else _gender_of(grams), "anim" in grams, pltm)


def _noun_form(lemma: str, case: str, number: str, paucal: bool = False) -> str | None:
    if lemma in _INDECLINABLE:
        return lemma
    if paucal and lemma in _PAUCAL_FORMS:
        return _PAUCAL_FORMS[lemma]
    if number == "plur" and lemma in _SUPPLETIVE:
        return _SUPPLETIVE[lemma].get(case)
    info = _noun_info(lemma)
    if info is None:
        return None
    if info.pltm:
        number = "plur"
    forms = _regular([(w, g) for w, g in _lexeme(lemma, "NOUN") if case in g and ("plur" in g) == (number == "plur")])
    if not forms:
        return None
    if case == "accs" and len(forms) > 1:
        ref = _noun_form(lemma, "gent" if info.anim else "nomn", number)
        if ref in forms:
            return ref
    if case == "loct" and number == "sing" and len(forms) > 1:
        for w in forms:  # "на велосипеді", "на снігу" rather than "велосипедові"
            if not w.endswith(("ові", "еві", "єві")):
                return w
    return forms[0]


def _adj_form(lemma: str, pos: str, case: str, number: str, gender: str | None, anim: bool) -> str | None:
    lex = _lexeme(lemma, pos)

    def candidates(c: str) -> list[str]:
        if number == "plur":
            return _regular([(w, g) for w, g in lex if c in g and "plur" in g])
        return _regular([(w, g) for w, g in lex if c in g and "plur" not in g and (gender or "masc") in g])

    forms = candidates(case)
    if not forms:
        return None
    if case == "accs" and (number == "plur" or (gender or "masc") == "masc"):
        ref = candidates("gent" if anim else "nomn")
        if ref and ref[0] in forms:
            return ref[0]
    if case == "loct" and number == "sing" and gender in ("masc", "neut", None):
        for w in forms:
            if w.endswith("ому"):
                return w
    return forms[0]


def _verb_form(lemma: str, grams: set[str], aspect: str | None = None) -> str | None:
    forms = _regular([(w, g) for w, g in _lexeme(lemma, "VERB", aspect) if grams <= g])
    return forms[0] if forms else None


def _aspect(p: _P) -> str | None:
    return "perf" if "perf" in p.grams else "impf" if "impf" in p.grams else None


def _regular(forms: list[tuple[str, frozenset]]) -> list[str]:
    """Words of the given forms, rare/dialectal variants (Dist) only as a fallback."""
    common = [w for w, g in forms if "Dist" not in g]
    return common or [w for w, _ in forms]


def _is_finite(p: _P) -> bool:
    """A finite verb form of the 3rd person or past tense (captions never speak of "I" or "you";
    this also ignores spurious parses such as "червоним" = "we redden")."""
    return (
        p.pos == "VERB" and not ({"impr", "infn"} & p.grams)
        and ("past" in p.grams or ("3per" in p.grams and bool({"pres", "futr"} & p.grams)))
    )


@dataclass(frozen=True)
class _Agr:
    """Subject agreement features: number and (singular) gender."""

    number: str
    gender: str | None

    def matches_verb(self, p: _P) -> bool:
        if not _is_finite(p):
            return False
        if "past" in p.grams:
            if self.number == "plur":
                return "plur" in p.grams
            return "plur" not in p.grams and (self.gender is None or self.gender in p.grams)
        return "3per" in p.grams and p.number == self.number

    def matches_mod(self, p: _P, case: str = "nomn") -> bool:
        if p.case != case:
            return False
        if self.number == "plur":
            return "plur" in p.grams
        return "plur" not in p.grams and (self.gender is None or self.gender in p.grams)

    def verb_grams(self, p: _P) -> set[str]:
        if "past" in p.grams:
            return {"past", "plur"} if self.number == "plur" else {"past", self.gender or "masc"}
        tense = "pres" if "pres" in p.grams else "futr"
        return {tense, "3per", self.number}


def _mod_parses(parses: tuple[_P, ...]) -> list[_P]:
    """Parses usable as an agreeing modifier (adjective, participle, pronominal adjective)."""
    return [p for p in parses if p.pos in ("ADJF", "NPRO") and p.case and not ({"pers", "Fixd"} & p.grams)]


def _agrees(mod: _P, case: str, number: str, gender: str | None) -> bool:
    if mod.case != case:
        return False
    if number == "plur":
        return "plur" in mod.grams
    return "plur" not in mod.grams and (gender is None or gender in mod.grams)


def _mod_agrees(mod: _P, siblings: tuple[_P, ...], noun: _P) -> bool:
    """Agreement of a modifier parse with a noun parse, including animacy in the accusative.

    "зеленого джипа" is genitive only: an inanimate accusative would be "зелений джип".
    """
    if not _agrees(mod, noun.case, noun.number, noun.gender):
        return False
    if mod.case != "accs" or (noun.number == "sing" and (noun.gender or "masc") != "masc"):
        return True

    def has_form(case: str) -> bool:
        return any(q.lemma == mod.lemma and _agrees(q, case, noun.number, noun.gender) for q in siblings)

    return has_form("gent") if "anim" in noun.grams else has_form("nomn")


# --------------------------------------------------------------------------------------------
# Sentence representation and rendering
# --------------------------------------------------------------------------------------------

_WORD_RE = re.compile(r"([^\W\d_]+(?:['’ʼ`\-][^\W\d_]+)*)")


class _Sentence:
    def __init__(self, text: str):
        parts = _WORD_RE.split(text)
        self.text = text
        self.gaps = parts[0::2]
        self.words = parts[1::2]
        self.norm = [_norm(w) for w in self.words]
        counts = {a: text.count(a) for a in ("’", "ʼ")}
        best = max(counts, key=counts.get)
        self.apostrophe = best if counts[best] > text.count("'") else "'"
        self._first_verb: int | None | bool = False

    def __len__(self) -> int:
        return len(self.words)

    def char_spans(self) -> list[tuple[int, int]]:
        """(start, end) character offsets of every word in ``self.text``."""
        spans, pos = [], len(self.gaps[0])
        for k, w in enumerate(self.words):
            spans.append((pos, pos + len(w)))
            pos += len(w) + len(self.gaps[k + 1])
        return spans

    def parses(self, i: int) -> tuple[_P, ...]:
        return _parses(self.norm[i])

    def tight(self, i: int, j: int) -> bool:
        """True if words i..j are separated only by whitespace."""
        return all(not self.gaps[k].strip() for k in range(i + 1, j + 1))

    def is_name(self, i: int) -> bool:
        """A capitalised word inside the sentence is part of a name ("Губка Боб Квадратні Штани")."""
        return i > 0 and self.words[i][:1].isupper()

    def is_prep(self, i: int) -> bool:
        return 0 <= i < len(self) and self.norm[i] in _PREP_CASES and self.tight(i, i + 1)

    def finite(self, i: int) -> list[_P]:
        """Finite verb parses of word ``i``; none for function words ("повз" is not "crawled")
        and for out-of-vocabulary words whose verb reading is only a guess ("драгстер")."""
        parses = self.parses(i)
        if any(p.pos in ("PREP", "CONJ", "PRCL") for p in parses) or not _known(self.norm[i]):
            return []
        return [p for p in parses if _is_finite(p)]

    def first_finite_verb(self) -> int | None:
        if self._first_verb is False:
            self._first_verb = next((i for i in range(len(self)) if self.finite(i)), None)
        return self._first_verb

    def render(self, edits: dict[int, tuple[int, str]]) -> str:
        out = [self.gaps[0]]
        i = 0
        while i < len(self):
            if i in edits:
                end, text = edits[i]
                out.append(text.replace("'", self.apostrophe))
                i = end + 1
            else:
                out.append(self.words[i])
                i += 1
            out.append(self.gaps[i])
        text = "".join(out)
        if self.words and self.words[0][:1].isupper():
            m = re.search(r"[^\W\d_]", text)
            if m:
                text = text[: m.start()] + text[m.start()].upper() + text[m.start() + 1:]
        return text


@dataclass
class _Change:
    edits: dict[int, tuple[int, str]]
    changed_from: str
    changed_to: str


def _merge(*parts: dict[int, tuple[int, str]]) -> dict[int, tuple[int, str]] | None:
    merged: dict[int, tuple[int, str]] = {}
    taken: set[int] = set()
    for part in parts:
        for start, (end, text) in part.items():
            span = set(range(start, end + 1))
            if span & taken:
                return None
            taken |= span
            merged[start] = (end, text)
    return merged


def _unanimous(values) -> object | None:
    values = list(values)
    if not values or any(v is None for v in values):
        return None
    first = values[0]
    return first if all(v == first for v in values) else None


# --------------------------------------------------------------------------------------------
# Noun phrases
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Reading:
    case: str             # case of the whole noun phrase
    number: str           # grammatical number of the phrase ('plur' with numerals >= 2)
    gender: str | None    # gender of the head noun in the singular
    count: int | None     # numeral value, None without numeral
    noun_case: str = ""   # case of the head noun itself ("двоє чоловіків": phrase nomn, noun gent)

    @property
    def agr(self) -> _Agr:
        return _Agr(self.number, self.gender if self.number == "sing" else None)


@dataclass
class _NP:
    start: int
    noun: int
    lemma: str
    mods: list[tuple[int, str, str]]          # (index, lemma, pos) of agreeing modifiers
    readings: list[_Reading]
    has_numeral: bool = False
    quant: int | None = None                  # index of "кілька"/"багато" governing the phrase
    soft: list[_Reading] = field(default_factory=list)

    @property
    def subject_like(self) -> bool:
        return all(r.case == "nomn" for r in self.readings)


def _noun_parses(sent: _Sentence, i: int, lemma: str) -> list[_P]:
    if lemma in _INDECLINABLE and sent.norm[i] == lemma:
        info = _noun_info(lemma)
        gender = info.gender if info else "neut"
        return [_P(lemma, "NOUN", frozenset({"NOUN", c, *(["plur"] if n == "plur" else [gender])}))
                for c in _CASES[:-1] for n in ("sing", "plur")]
    return [
        p for p in sent.parses(i)
        if p.pos == "NOUN" and p.lemma == lemma and p.case not in (None, "voct")
        and not ({"Dist", "Name", "Surn"} & p.grams)
    ]


def _noun_lemmas(sent: _Sentence, i: int) -> list[str]:
    if "-" in sent.norm[i] and not _known(sent.norm[i]):
        return []  # "хлопчик-підліток" inflects both parts; the predictor would inflect only one
    if sent.norm[i] in _QUANTIFIERS or sent.norm[i] in _NUM_SURFACE:
        return []  # "кілька" is not the fish here
    seen = []
    for p in sent.parses(i):
        if p.pos == "NOUN" and p.lemma not in seen and not ({"Name", "Surn", "Dist"} & p.grams):
            seen.append(p.lemma)
    return seen


def _numeral_fits(noun: _P, kind: str, count: int, case: str, anim: bool) -> bool:
    if kind == "obl":
        if case == "accs":
            return anim and noun.case == "accs" and noun.number == "plur"
        return noun.case == case and noun.number == "plur"
    if case == "accs" and anim:
        return False  # animate accusative uses the genitive-like form "двох"
    if kind == "coll" or count >= 5:
        return noun.case == "gent" and noun.number == "plur"
    return noun.case in ("nomn", "accs") and noun.number == "plur"


def _analyze_np(sent: _Sentence, i: int, lemma: str) -> _NP | None:
    nparses = _noun_parses(sent, i, lemma)
    info = _noun_info(lemma)
    if not nparses or info is None:
        return None
    # Agreeing modifiers to the left.
    mods: list[tuple[int, str, str, list[_P]]] = []
    j = i - 1
    while j >= 0 and sent.tight(j, j + 1) and sent.norm[j] not in _NUM_SURFACE:
        siblings = sent.parses(j)
        mparses = [m for m in _mod_parses(siblings) if any(_mod_agrees(m, siblings, n) for n in nparses)]
        if not mparses:
            break
        mods.insert(0, (j, mparses[0].lemma, mparses[0].pos, mparses))
        j -= 1
    noun_readings = [
        n for n in nparses
        if all(any(_mod_agrees(m, sent.parses(idx), n) for m in mp) for idx, _, _, mp in mods)
    ]
    start = mods[0][0] if mods else i
    readings: list[_Reading] = []
    has_numeral = False
    quant = None
    k = start - 1
    prev_parses = sent.parses(k) if k >= 0 and sent.tight(k, start) else ()
    if k >= 0 and sent.norm[k] in _QUANTIFIERS and sent.tight(k, start):
        # "кілька дітей": the noun stays in the genitive plural
        readings = [_Reading("gent", "plur", None, None, "gent") for n in noun_readings
                    if n.case == "gent" and n.number == "plur"][:1]
        quant = k if readings else None
    elif any(p.lemma == "один" and p.pos == "NUMR" for p in prev_parses):
        for n in noun_readings:
            if n.number == "sing" and any(p.lemma == "один" and _agrees(p, n.case, "sing", n.gender) for p in prev_parses):
                r = _Reading(n.case, "sing", n.gender, 1, n.case)
                if r not in readings:
                    readings.append(r)
        if readings:
            start = k
    elif prev_parses and sent.norm[k] in _NUM_SURFACE:
        for count, kind, case in _NUM_SURFACE[sent.norm[k]]:
            for n in noun_readings:
                if _numeral_fits(n, kind, count, case, info.anim):
                    if kind == "obl":
                        noun_case = case
                    elif case == "accs" and info.anim:
                        noun_case = "accs"
                    else:
                        noun_case = "gent" if kind == "coll" or count >= 5 else "nomn"
                    r = _Reading(case, "plur", info.gender, count, noun_case)
                    if r not in readings:
                        readings.append(r)
        if readings:
            has_numeral = True
            start = k
    if not readings and quant is None:
        for n in noun_readings:
            r = _Reading(n.case, n.number, n.gender if n.number == "sing" else None, None, n.case)
            if r not in readings:
                readings.append(r)
    # Hard syntactic constraints.
    if quant is None:
        if start == 0:
            readings = [r for r in readings if r.case == "nomn"]
        elif sent.is_prep(start - 1):
            governed = _PREP_CASES[sent.norm[start - 1]]
            readings = [r for r in readings if r.case in governed]
    if not readings:
        return None
    np = _NP(start, i, lemma, [(idx, lem, pos) for idx, lem, pos, _ in mods], readings, has_numeral, quant)
    np.soft = _soft_filter(sent, np)
    return np


def _soft_filter(sent: _Sentence, np: _NP) -> list[_Reading]:
    """Preferred readings when the hard constraints leave several cases."""
    prev = np.start - 1
    prefer = None
    if prev >= 0 and not sent.is_prep(prev):
        pos = {p.pos for p in sent.parses(prev)}
        if pos and pos <= {"VERB", "GRND"}:
            prefer = {"accs"}
        elif "NOUN" in pos and "VERB" not in pos:
            prefer = {"gent"}
    if prefer is None and prev >= 0 and not sent.is_prep(prev):
        fv = sent.first_finite_verb()
        prefer = {"nomn"} if fv is None or np.noun < fv else {"accs"}
    filtered = [r for r in np.readings if prefer is None or r.case in prefer] or np.readings
    # Captions describe one scene: "на вулиці" is a location, not "onto the streets".
    singular = [r for r in filtered if r.number == "sing"]
    return singular or filtered


def _resolve(np: _NP, fn):
    """Apply ``fn`` to every reading; return the common result, trying preferred readings next."""
    result = _unanimous(fn(r) for r in np.readings)
    if result is None and np.soft != np.readings:
        result = _unanimous(fn(r) for r in np.soft)
    return result


def _takes_collective(lemma: str, info: _NounInfo) -> bool:
    if lemma in ("дитина", "людина") or info.pltm:
        return True
    if not info.anim or lemma in ANIMALS:
        return False
    return info.gender in ("masc", "neut")


def _np_plan(lemma: str, info: _NounInfo, case: str, count: int | None) -> tuple[str | None, str]:
    """Numeral word and the case of modifiers/noun for a phrase with ``count`` items."""
    if count is None or count < 2:
        return None, case
    forms = _NUMERALS[count]
    if case == "nomn" or (case == "accs" and not info.anim):
        if _takes_collective(lemma, info):
            return forms["coll"], "gent"
        if count >= 5:
            return forms["card_m"], "gent"
        return forms["card_f" if info.gender == "femn" else "card_m"], "nomn"
    if case == "accs":
        return forms["gent"], "accs"
    return forms["gent" if case == "loct" else case], case


def _build_np(lemma: str, case: str, number: str, count: int | None, mods: list[tuple[str, str]]) -> str | None:
    """Realise a noun phrase [numeral] [modifiers] noun in the given case."""
    info = _noun_info(lemma)
    if info is None:
        return None
    numeral, ncase = _np_plan(lemma, info, case, count)
    words: list[str | None] = []
    if numeral is None:
        num = "plur" if info.pltm else number
        if count == 1 and num == "sing":
            words.append(_adj_form("один", "NUMR", case, "sing", info.gender, info.anim))
        words += [_adj_form(m, pos, case, num, info.gender, info.anim) for m, pos in mods]
        words.append(_noun_form(lemma, case, num))
    else:
        # Pronouns precede the numeral and agree with the whole phrase: "ці дві жінки", "свої двоє дітей".
        words += [_adj_form(m, pos, case, "plur", info.gender, info.anim) for m, pos in mods if pos == "NPRO"]
        words.append(numeral)
        words += [_adj_form(m, pos, ncase, "plur", info.gender, info.anim) for m, pos in mods if pos != "NPRO"]
        words.append(_noun_form(lemma, ncase, "plur", paucal=ncase == "nomn"))
    if any(w is None for w in words):
        return None
    return " ".join(words)


def _fix_postposed(sent: _Sentence, noun: int, old_case: str, new_case: str, new: _Agr, anim: bool,
                   force: bool = False) -> dict:
    """"Двоє хлопчиків, одягнених у ..." -> "Дві дівчинки, одягнені у ...": a detached participle
    follows the case of the noun, which changes when the numeral changes (``force``: also when only the
    number changes, "дві дівчинки, одягнені" -> "дівчинка, одягнена")."""
    i = noun + 1
    if (old_case == new_case and not force) or i >= len(sent) or "," not in sent.gaps[i]:
        return {}
    mods = [p for p in _mod_parses(sent.parses(i)) if p.pos == "ADJF" and _agrees(p, old_case, "plur", None)]
    if not mods:
        return {}
    form = _adj_form(mods[0].lemma, "ADJF", new_case, new.number, new.gender, anim)
    return {i: (i, form)} if form else {}


def _np_text(sent: _Sentence, np: _NP) -> str:
    return " ".join(sent.words[np.start: np.noun + 1]).lower()


# --------------------------------------------------------------------------------------------
# Agreement propagation
# --------------------------------------------------------------------------------------------


def _repredicate(sent: _Sentence, start: int, old: _Agr, new: _Agr, anim: bool) -> dict | None:
    """Re-agree the predicate chain of a subject that ends before ``start``.

    Changes finite verbs (also coordinated ones: "стоїть ... й миє"), postposed participles
    ("чоловік, одягнений у ...") and the relative pronoun "який". Returns None when the
    structure is unclear (e.g. the first finite verb does not agree with the subject).
    """
    edits: dict[int, tuple[int, str]] = {}
    found_verb = False
    n = len(sent)
    i = start
    while i < n:
        w = sent.norm[i]
        continued = False
        if found_verb and ("," in sent.gaps[i] or ";" in sent.gaps[i] or w in _COORD):
            # A coordinated predicate continues only with another agreeing verb
            # or with a detached participle ("..., загорнутий в рушник").
            j = i + 1 if w in _COORD else i
            if j < n and any(old.matches_verb(p) for p in sent.finite(j)):
                i, w = j, sent.norm[j]
                continued = True
            elif w in _COORD or not any(p.pos == "ADJF" and old.matches_mod(p) for p in _mod_parses(sent.parses(i))):
                break
        parses = sent.parses(i)
        verbs = sent.finite(i)
        rel = [p for p in parses if p.lemma == "який" and p.pos == "NPRO"]
        alone = [p for p in parses if p.lemma == "сам" and old.matches_mod(p)]
        if alone:
            # "Чоловік танцює сам" -> "Двоє чоловіків танцюють самі"
            form = _SAM["plur" if new.number == "plur" else new.gender or "masc"]
            if form != w:
                edits[i] = (i, form)
        elif verbs and found_verb and not continued:
            break  # a verb of another clause ("..., тримає табличку з написом стоп")
        elif verbs and not rel:
            agreeing = [p for p in verbs if old.matches_verb(p)]
            if not agreeing:
                if found_verb:
                    break
                return None
            form = _unanimous(_verb_form(p.lemma, new.verb_grams(p), _aspect(p)) for p in agreeing)
            if form is None:
                return None
            if form != w:
                edits[i] = (i, form)
            found_verb = True
        elif found_verb:
            if rel or w in _STOP_WORDS:
                break
            detached = [p for p in _mod_parses(parses) if p.pos == "ADJF" and old.matches_mod(p)]
            if detached and "," in sent.gaps[i] and not _is_attributive(sent, i):
                form = _adj_form(detached[0].lemma, "ADJF", "nomn", new.number, new.gender, anim)
                if form is None:
                    return None
                if form != w:
                    edits[i] = (i, form)
        elif rel:
            # "Чоловік, який носить ..., стоїть": the relative clause agrees with the subject too.
            if not any(old.matches_mod(p) for p in rel):
                return None
            form = _adj_form("який", "NPRO", "nomn", new.number, new.gender, anim)
            if form is None:
                return None
            edits[i] = (i, form)
        elif w in _STOP_WORDS:
            if w != "що":
                return None
        elif (i == start or "," in sent.gaps[i]) and not sent.is_prep(i - 1):
            mods = [p for p in _mod_parses(parses) if p.pos == "ADJF" and old.matches_mod(p)]
            if mods and not _is_attributive(sent, i):
                form = _adj_form(mods[0].lemma, "ADJF", "nomn", new.number, new.gender, anim)
                if form is None:
                    return None
                edits[i] = (i, form)
        i += 1
    return edits


def _is_attributive(sent: _Sentence, i: int) -> bool:
    """True if the modifier at ``i`` belongs to a following noun ("сині колінні шкарпетки")."""
    mods = _mod_parses(sent.parses(i))
    j = i + 1
    while j < len(sent) and j <= i + 3 and sent.tight(j - 1, j):
        if any(_agrees(m, q.case, q.number, q.gender) for m in mods for q in sent.parses(j) if q.pos == "NOUN"):
            return True
        if not _mod_parses(sent.parses(j)):
            return False
        j += 1
    return False


def _fix_relative(sent: _Sentence, noun: int, old: _Agr, new: _Agr, anim: bool) -> dict:
    """Re-agree "..., який/яка/яке ..." right after a non-subject noun."""
    i = noun + 1
    if i >= len(sent) or "," not in sent.gaps[i]:
        return {}
    rel = [p for p in sent.parses(i) if p.lemma == "який" and p.pos == "NPRO"]
    cases = {p.case for p in rel if old.matches_mod(p, p.case)}
    if len(cases) != 1:
        return {}
    form = _adj_form("який", "NPRO", cases.pop(), new.number, new.gender, anim)
    return {i: (i, form)} if form and form != sent.norm[i] else {}


def _fix_other(sent: _Sentence, noun: int, old: _Agr, new: _Agr, anim: bool, taken: dict) -> dict:
    """"Один чоловік ..., а інший ..." -> "Одна жінка ..., а інша ..." (only the gender changes)."""
    edits = {}
    for i in range(noun + 1, len(sent)):
        if i in taken:
            continue
        others = [p for p in sent.parses(i) if p.lemma == "інший" and old.matches_mod(p)]
        if others and old.number == new.number:
            form = _adj_form("інший", others[0].pos, "nomn", new.number, new.gender, anim)
            if form and form != sent.norm[i]:
                edits[i] = (i, form)
    return edits


def _relocate_attire(sent: _Sentence, after: int, number: str) -> dict:
    """Change the number of clothing in "у синій сорочці" right after the subject."""
    i = after + 1
    if i + 1 >= len(sent) or sent.norm[i] not in ("у", "в") or not sent.tight(after, i + 1):
        return {}
    np = _np_at(sent, i + 1)
    if np is None or np.lemma not in CLOTHING or np.has_numeral:
        return {}
    info = _noun_info(np.lemma)
    if info is None or info.pltm:
        return {}
    mods = [(m, pos) for _, m, pos in np.mods]
    text = _resolve(np, lambda r: _build_np(np.lemma, r.case, number, None, mods) if r.case == "loct" else None)
    return {np.start: (np.noun, text)} if text else {}


# --------------------------------------------------------------------------------------------
# Generators of individual negative types
# --------------------------------------------------------------------------------------------


def _color_parts(word: str) -> tuple[str, str]:
    """Split "темно-синій" into ("темно-", "синій")."""
    if "-" in word:
        prefix, base = word.rsplit("-", 1)
        if prefix in _COLOR_PREFIXES:
            return prefix + "-", base
        return "", ""
    return "", word


def _color_head(sent: _Sentence, i: int, adjs: list[_P]) -> tuple[list[_P], list[_P]]:
    """Readings of a colour adjective restricted by agreement with its head noun (and the head parses)."""
    siblings = _parses(_color_parts(sent.norm[i])[1])
    j = i + 1
    while j < len(sent) and j <= i + 3 and sent.tight(j - 1, j):
        nouns = [p for p in sent.parses(j) if p.pos == "NOUN" and p.case not in (None, "voct")
                 and not ({"Surn", "Name", "Patr"} & p.grams)]
        pairs = [(a, n) for a in adjs for n in nouns if _mod_agrees(a, siblings, n)]
        if pairs:
            return list(dict.fromkeys(a for a, _ in pairs)), list(dict.fromkeys(n for _, n in pairs))
        if not _mod_parses(sent.parses(j)):
            break
        j += 1
    return adjs, []


def _color_change(sent: _Sentence, i: int, target_for) -> _Change | None:
    """Replace the colour adjective at ``i`` by ``target_for(source, is_animal)``."""
    prefix, base = _color_parts(sent.norm[i])
    if not base:
        return None
    adjs = [p for p in _parses(base) if p.pos == "ADJF" and p.case not in (None, "voct")
            and _COLOR_ALIASES.get(p.lemma, p.lemma) in COLORS]
    if not adjs:
        return None
    source = _COLOR_ALIASES.get(adjs[0].lemma, adjs[0].lemma)
    adjs, heads = _color_head(sent, i, adjs)
    animal = any(h.lemma in ANIMALS for h in heads)
    if heads and not animal and all("anim" in h.grams for h in heads):
        return None  # "білий чоловік" refers to skin colour, not to the image palette
    target = target_for(source, animal)
    if target is None:
        return None
    if sent.is_prep(i - 1):
        governed = _PREP_CASES[sent.norm[i - 1]]
        adjs = [a for a in adjs if a.case in governed] or adjs
    anim = bool(heads) and all("anim" in h.grams for h in heads)
    form = _unanimous(_adj_form(target, "ADJF", a.case, a.number, a.gender, anim) for a in adjs)
    if form is None:
        return None
    return _Change({i: (i, prefix + form)}, sent.norm[i], prefix + form)


def _gen_color(sent: _Sentence, rng: random.Random) -> _Change | None:
    def picker(prefix: str):
        def pick(source: str, animal: bool) -> str | None:
            palette = ANIMAL_COLORS if animal else COLORS
            if prefix:
                palette = [c for c in palette if c in _COLOR_PREFIXES[prefix.rstrip("-")]]
            options = [c for c in palette if c != source and frozenset((c, source)) not in _CLOSE_COLORS]
            return rng.choice(options) if options else None
        return pick

    positions = [i for i in range(len(sent)) if _color_parts(sent.norm[i])[1] and not sent.is_name(i)]
    rng.shuffle(positions)
    for i in positions:
        change = _color_change(sent, i, picker(_color_parts(sent.norm[i])[0]))
        if change:
            return change
    return None


def _swap_noun(sent: _Sentence, np: _NP, target: str) -> _Change | None:
    """Replace the head noun of ``np`` by ``target`` keeping numeral, modifiers and agreement."""
    src, tgt = _noun_info(np.lemma), _noun_info(target)
    if src is None or tgt is None:
        return None
    mods = [(m, pos) for _, m, pos in np.mods]

    def number_for(r: _Reading) -> str:
        if (r.count and r.count >= 2) or tgt.pltm:
            return "plur"
        return "sing" if src.pltm else r.number

    text = _resolve(np, lambda r: _build_np(target, r.case, number_for(r), r.count, mods))
    if text is None:
        return None
    if src.anim and tgt.gender != src.gender and _GENDERED_ANAPHORS & set(sent.norm[np.noun + 1:]):
        return None  # "Жінка ..., а за нею її собака": the pronouns would no longer fit
    before = np.start - 1
    if before >= 0 and before != np.quant and sent.tight(before, np.start) and (
        not _known(sent.norm[before]) or (_mod_parses(sent.parses(before)) and not sent.is_prep(before))
    ):
        return None  # an adjective left outside the phrase (or an unknown word) would lose agreement
    fv = sent.first_finite_verb()
    subject = np.quant is None and (np.subject_like or (
        any(r.case == "nomn" for r in np.readings) and (fv is None or np.noun < fv)
    ))
    for r in _reading_choices(np) or np.soft:
        old = r.agr
        new = _Agr(number_for(r), None if number_for(r) == "plur" else tgt.gender)
        new_case = _np_plan(target, tgt, r.case, r.count)[1] if np.quant is None else r.noun_case
        extra: dict | None = _fix_postposed(sent, np.noun, r.noun_case, new_case, new, tgt.anim)
        if old != new:
            if subject:
                pred = _repredicate(sent, np.noun + 1, old, new, tgt.anim)
                if pred is None:
                    continue
                v = np.start - 1  # inverted clause: "На лавці сиділа жінка"
                if v >= 0 and sent.tight(v, np.start) and any(old.matches_verb(p) for p in sent.finite(v)):
                    verbs = [p for p in sent.finite(v) if old.matches_verb(p)]
                    form = _unanimous(_verb_form(p.lemma, new.verb_grams(p), _aspect(p)) for p in verbs)
                    if form is None:
                        continue
                    pred = _merge(pred, {v: (v, form)})
                extra = _merge(extra, pred, _fix_other(sent, np.noun, old, new, tgt.anim, pred))
            else:
                extra = _merge(extra, _fix_relative(sent, np.noun, old, new, tgt.anim))
        merged = _merge({np.start: (np.noun, text)}, extra or {})
        if merged is not None:
            return _Change(merged, sent.norm[np.noun], text.split()[-1])
    return None


def _object_targets(sent: _Sentence, np: _NP, present: set[str]) -> list[str]:
    return _filter_object_targets(sent, np, [t for t in OBJECT_SWAPS.get(np.lemma, []) if t not in present])


def _filter_object_targets(sent: _Sentence, np: _NP, targets: list[str]) -> list[str]:
    """Keep the replacement nouns that fit the context of ``np`` (preposition, place, age/sex cues)."""
    prev = np.start - 1
    prep = sent.norm[prev] if sent.is_prep(prev) else None
    if prep == "без" or (prep and prep in _BLOCKED_PREPS.get(np.lemma, ())):
        return []  # "без сорочки" -> "без сукні" would still be true
    if np.lemma in _PLACE_PREPS:
        if prep in _LOC_PREPS:
            targets = [t for t in targets if _LOC_PREPS[prep] in _PLACE_PREPS.get(t, ())]
        elif prep == "по":
            targets = [t for t in targets if t in _SURFACES]
        elif prep is None and any(r.case == "ablt" for r in np.readings):
            targets = [t for t in targets if t in _ROUTE_PLACES]
        elif prep not in _SPATIAL_PREPS:
            return []  # "лопата для снігу" is not a place
    if np.lemma in OBJECT_GROUPS["people"]:
        for _, mod, _ in np.mods:
            if mod in _PEOPLE_BY_MODIFIER:
                targets = [t for t in targets if t in _PEOPLE_BY_MODIFIER[mod]]
        if _MALE_CUES & {p.lemma for k in range(len(sent)) for p in sent.parses(k)}:
            targets = [t for t in targets if t in ("чоловік", "джентльмен")]
    return targets


def _gen_object(sent: _Sentence, rng: random.Random) -> _Change | None:
    candidates = []
    present = set()
    for i in range(len(sent)):
        for lemma in _noun_lemmas(sent, i):
            present.add(lemma)
            if lemma in OBJECT_SWAPS and not sent.is_name(i):
                candidates.append((i, lemma))
    rng.shuffle(candidates)
    for i, lemma in candidates:
        np = _analyze_np(sent, i, lemma)
        if np is None:
            continue
        targets = _object_targets(sent, np, present)
        rng.shuffle(targets)
        for target in targets:
            change = _swap_noun(sent, np, target)
            if change:
                return change
    return None


def _np_at(sent: _Sentence, start: int, prefer_known: bool = False) -> _NP | None:
    """The longest noun phrase beginning exactly at ``start`` ("молодий чоловік", not "молодий").

    ``prefer_known`` tries lemmas of the edit vocabularies first ("коти" -> кіт, not the footwear "коти").
    """
    best = None
    for k in range(start, min(start + 5, len(sent))):
        for lemma in (_probe_lemmas(sent, k) if prefer_known else _noun_lemmas(sent, k)):
            np = _analyze_np(sent, k, lemma)
            if np is not None and np.start == start:
                best = np
                break
        if not (_mod_parses(sent.parses(k)) or sent.norm[k] in _NUM_SURFACE
                or any(p.lemma == "один" for p in sent.parses(k))):
            break
    return best


def _subject_np(sent: _Sentence, prefer_known: bool = False) -> _NP | None:
    """The noun phrase in nominative that opens the caption ("Маленька дівчинка", "Кілька дітей")."""
    np = _np_at(sent, 0, prefer_known)
    if np is None and len(sent) > 1 and sent.norm[0] in _QUANTIFIERS:
        np = _np_at(sent, 1, prefer_known)
        if np is not None and np.quant != 0:
            return None
    return np


def _reading_choices(np: _NP) -> list[_Reading]:
    """Readings to try in turn; several only when they differ just in gender ("собака")."""
    for readings in (np.readings, np.soft):
        if _unanimous(readings) is not None:
            return [readings[0]]
        if len({(r.case, r.number, r.count) for r in readings}) == 1:
            return list(readings)
    return []


def _is_compound_subject(sent: _Sentence, np: _NP) -> bool:
    i = np.noun + 1
    if i + 1 >= len(sent) or sent.norm[i] not in _COORD:
        return False
    return any(p.case == "nomn" and p.pos in ("NOUN", "ADJF", "NPRO") for p in sent.parses(i + 1))


def _countable(lemma: str, info: _NounInfo) -> bool:
    if lemma in _GROUP_NOUNS or info.pltm:
        return False
    return info.anim or lemma in _COUNTABLE_THINGS


def _renumber_subject(sent: _Sentence, np: _NP, count: int | None, number: str,
                      verb_before: int | None = None) -> _Change | None:
    """Rebuild the subject with a new count and re-agree the predicate.

    ``verb_before`` is the index of the verb of an inverted clause ("На лавці сидить жінка").
    """
    info = _noun_info(np.lemma)
    if info is None:
        return None
    mods = [(m, pos) for _, m, pos in np.mods]
    text = _build_np(np.lemma, "nomn", number, count, mods)
    if text is None:
        return None
    new = _Agr(number, info.gender if number == "sing" else None)
    first = np.start if np.quant is None else np.quant
    new_case = _np_plan(np.lemma, info, "nomn", count)[1]
    for reading in _reading_choices(np):
        old = _Agr("plur", None) if np.quant is not None else reading.agr
        pred = _repredicate(sent, np.noun + 1, old, new, info.anim)
        if verb_before is not None:
            # Inverted clause: the verb before the subject is enough even if the rest is unclear.
            verbs = [p for p in sent.finite(verb_before) if old.matches_verb(p)]
            form = _unanimous(_verb_form(p.lemma, new.verb_grams(p), _aspect(p)) for p in verbs)
            if form is None:
                continue
            pred = _merge(pred or {}, {verb_before: (verb_before, form)})
        if pred is None:
            continue
        if reading.noun_case != "nomn":
            pred = _merge(pred, _fix_postposed(sent, np.noun, reading.noun_case, new_case, new, info.anim))
        merged = _merge({first: (np.noun, text)}, _relocate_attire(sent, np.noun, number), pred or {})
        if merged is not None:
            return _Change(merged, " ".join(sent.words[first: np.noun + 1]).lower(), text)
    return None


def _inverted_subject(sent: _Sentence, prefer_known: bool = False) -> tuple[_NP, int] | None:
    """Subject that follows its verb: "По полю біжить білява дитина" -> (дитина, index of біжить)."""
    fv = sent.first_finite_verb()
    if fv is None or fv + 1 >= len(sent) or not sent.tight(fv, fv + 1):
        return None
    np = _np_at(sent, fv + 1, prefer_known)
    if np is None or np.quant is not None or not np.subject_like:
        return None
    if not any(r.agr.matches_verb(p) for r in np.readings for p in sent.finite(fv)):
        return None
    return np, fv


def _gen_number(sent: _Sentence, rng: random.Random) -> _Change | None:
    options: list[tuple[str, int | None]] = []
    subj = _subject_np(sent)
    verb_before = None
    if subj is None:
        inverted = _inverted_subject(sent)
        if inverted is not None:
            subj, verb_before = inverted
    if subj is not None and not _is_compound_subject(sent, subj):
        info = _noun_info(subj.lemma)
        choices = _reading_choices(subj)
        rest = set(sent.norm[subj.noun + 1:])
        # Pronouns referring back to the subject ("..., а за нею ...") would no longer fit.
        if info is not None and choices and _countable(subj.lemma, info) and not _ANAPHORS & rest:
            # "Чоловік ..." / "Один чоловік ..." -> "Двоє чоловіків ...", "Діти ..." -> "Дитина ..."
            if choices[0].number == "sing" and subj.quant is None:
                options.append(("plural", None))
            elif choices[0].number == "plur" and not _DISTRIBUTIVE & rest:
                options.append(("singular", None))
    options += [("numeral", i) for i, w in enumerate(sent.norm) if w in _NUM_SURFACE]
    rng.shuffle(options)
    for kind, pos in options:
        if kind == "plural":
            change = _renumber_subject(sent, subj, rng.choice((2, 3)), "plur", verb_before)
        elif kind == "singular":
            change = _renumber_subject(sent, subj, None, "sing", verb_before)
        else:
            change = _swap_numeral(sent, pos, rng)
        if change:
            return change
    return None


def _swap_numeral(sent: _Sentence, i: int, rng: random.Random) -> _Change | None:
    for j in range(i + 1, min(i + 5, len(sent))):
        for lemma in _noun_lemmas(sent, j):
            np = _analyze_np(sent, j, lemma)
            if np is None or not np.has_numeral or np.start != i:
                continue
            counts = {r.count for r in np.readings}
            if len(counts) != 1:
                return None
            old_count = counts.pop()
            new_count = rng.choice([c for c in (2, 3, 4, 5) if c != old_count])
            mods = [(m, pos) for _, m, pos in np.mods]
            text = _resolve(np, lambda r: _build_np(lemma, r.case, "plur", new_count, mods))
            reading = _unanimous(np.readings) or _unanimous(np.soft)
            if text is None or reading is None:
                return None
            info = _noun_info(lemma)
            new_case = _np_plan(lemma, info, reading.case, new_count)[1]
            extra = _fix_postposed(sent, np.noun, reading.noun_case, new_case, _Agr("plur", None), info.anim)
            return _Change({np.start: (np.noun, text), **extra}, _np_text(sent, np), text)
    return None


def _noun_animacy(sent: _Sentence, k: int) -> bool | None:
    """True / False for a noun at ``k`` (animate if any noun reading is), None for pronouns and non-nouns."""
    nouns = [p for p in sent.parses(k) if p.pos == "NOUN"]
    if not nouns:
        return None
    return any("anim" in p.grams for p in nouns)


def _subject_animacy(sent: _Sentence, i: int, verb: _P) -> bool | None:
    """Animacy of the subject of the finite verb at ``i``, None when it cannot be found.

    The subject is the nearest nominative noun or pronoun on the left that agrees in number and is not
    governed by a preposition; in a relative clause ("..., який лежить") it is the antecedent of the
    relative word; with inverted order ("Поруч лежить ніж") it is the nearest such noun on the right.
    """
    def nominative(k: int) -> bool:
        if sent.is_prep(k - 1) or (k >= 2 and sent.is_prep(k - 2) and _mod_parses(sent.parses(k - 1))):
            return False
        return any(p.pos in ("NOUN", "NPRO") and p.case == "nomn" and p.number == verb.number
                   for p in sent.parses(k))

    for k in range(i - 1, -1, -1):
        if sent.norm[k] in _RELATIVE_WORDS:
            antecedent = next((j for j in range(k - 1, -1, -1) if _noun_animacy(sent, j) is not None), None)
            return None if antecedent is None else _noun_animacy(sent, antecedent)
        if nominative(k):
            return _noun_animacy(sent, k)
    right = next((k for k in range(i + 1, len(sent)) if nominative(k)), None)
    return None if right is None else _noun_animacy(sent, right)


def _verb_change(sent: _Sentence, i: int, target_for) -> _Change | None:
    w = sent.norm[i]
    if w in GERUND_SWAPS:
        options = [t for t in GERUND_SWAPS[w] if t not in sent.norm]
        if not options:
            return None
        target = target_for(options)
        return _Change({i: (i, target)}, w, target)
    # Only finite verbs: an infinitive ("щоб пити") names an intention, not something visible.
    verbs = [p for p in sent.parses(i) if p.lemma in ACTION_SWAPS and _is_finite(p)]
    if not verbs:
        return None
    lemma = verbs[0].lemma
    if lemma in ("йти", "іти", "бігти") and any(
        p.lemma in _IMPERSONAL_SUBJECTS for k in (i - 1, i + 1) if 0 <= k < len(sent) for p in sent.parses(k)
    ):
        return None
    # Actions and postures belong to people and animals: "автомобілі стоять" must not become "сидять".
    if _subject_animacy(sent, i, verbs[0]) is False:
        return None
    present = {p.lemma for k in range(len(sent)) for p in sent.parses(k) if p.pos == "VERB"}
    options = [t for t in ACTION_SWAPS[lemma] if t not in present]  # avoid "сидить, стоїть" -> "стоїть, стоїть"
    if not options:
        return None
    target = target_for(options)
    form = _unanimous(_verb_form(target, p.grams & _VERB_KEYS, _aspect(p)) for p in verbs if p.lemma == lemma)
    if form is None or form == w:
        return None
    return _Change({i: (i, form)}, w, form)


def _gen_action(sent: _Sentence, rng: random.Random) -> _Change | None:
    positions = [
        i for i in range(len(sent))
        if sent.norm[i] in GERUND_SWAPS or any(p.pos == "VERB" and p.lemma in ACTION_SWAPS for p in sent.parses(i))
    ]
    rng.shuffle(positions)
    for i in positions:
        change = _verb_change(sent, i, rng.choice)
        if change:
            return change
    return None


def _gen_role_swap(sent: _Sentence, rng: random.Random) -> _Change | None:
    """"Собака переслідує кота" -> "Кіт переслідує собаку" (both participants animate)."""
    subj = _subject_np(sent)
    if subj is None or _is_compound_subject(sent, subj):
        return None
    s_info = _noun_info(subj.lemma)
    if s_info is None or not s_info.anim or subj.quant is not None:
        return None
    fv = next((k for k in range(subj.noun + 1, len(sent)) if sent.finite(k)), None)
    if fv is None:
        return None
    for s_reading in _reading_choices(subj):
        verbs = [p for p in sent.finite(fv) if p.lemma in ROLE_VERBS and s_reading.agr.matches_verb(p)]
        if verbs:
            break
    else:
        return None
    prep = ROLE_VERBS[verbs[0].lemma]
    obj_start = fv + 1
    if prep is not None:
        if obj_start >= len(sent) or sent.norm[obj_start] != prep:
            return None
        obj_start += 1
    obj = _np_at(sent, obj_start)
    if obj is None or obj.lemma == subj.lemma or obj.quant is not None:
        return None
    o_info = _noun_info(obj.lemma)
    if o_info is None or not o_info.anim:
        return None
    after = obj.noun + 1
    if after < len(sent) and any(p.lemma in ("який", "що") for p in sent.parses(after)):
        return None  # "..., які пройшли повз" would refer to the wrong participant
    if after < len(sent) and sent.tight(obj.noun, after) and any(
        p.pos == "NOUN" and p.case == "gent" for p in sent.parses(after)
    ):
        return None  # "дитинча крокодила": the complement must not stay behind
    if s_info.gender != o_info.gender and _GENDERED_ANAPHORS & set(sent.norm[subj.noun + 1:]):
        return None
    if any(pos == "NPRO" for *_, pos in subj.mods + obj.mods):
        return None  # "свою дитину" cannot become a subject
    governed = {"accs"} if prep in (None, "на") else {"ablt"}
    o_readings = [r for r in obj.readings if r.case in governed]
    o_reading = _unanimous(o_readings) or _unanimous([r for r in o_readings if r.number == "sing"])
    if o_reading is None:
        return None
    s_mods = [(m, pos) for _, m, pos in subj.mods]
    o_mods = [(m, pos) for _, m, pos in obj.mods]
    new_subj = _build_np(obj.lemma, "nomn", o_reading.number, o_reading.count, o_mods)
    new_obj = _build_np(subj.lemma, o_reading.case, s_reading.number, s_reading.count, s_mods)
    if not new_subj or not new_obj:
        return None
    new_agr = _Agr(o_reading.number, o_info.gender if o_reading.number == "sing" else None)
    pred = _repredicate(sent, subj.noun + 1, s_reading.agr, new_agr, o_info.anim)
    if pred is None:
        return None
    merged = _merge({subj.start: (subj.noun, new_subj), obj.start: (obj.noun, new_obj)}, pred)
    if merged is None:
        return None
    return _Change(merged, f"{_np_text(sent, subj)} / {_np_text(sent, obj)}", f"{new_subj} / {new_obj}")


_GENERATORS = {
    "color": _gen_color,
    "number": _gen_number,
    "object": _gen_object,
    "action": _gen_action,
    "role_swap": _gen_role_swap,
}


# --------------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------------


def make_negatives(caption: str, rng: random.Random, types: tuple | None = None) -> list[dict]:
    """Generate inconsistent variants of a Ukrainian caption.

    Returns at most one negative per type (in the order of ``NEG_TYPES``), each a dict with keys
    ``text``, ``neg_type``, ``changed_from`` and ``changed_to``. Types that cannot be applied to
    the caption are silently skipped, so the list may be empty.
    """
    sent = _Sentence(caption)
    out: list[dict] = []
    seen = {caption}
    for neg_type in NEG_TYPES:
        if types is not None and neg_type not in types:
            continue
        change = _GENERATORS[neg_type](sent, rng)
        if change is None:
            continue
        text = sent.render(change.edits)
        if text in seen:
            continue
        seen.add(text)
        out.append({
            "text": text,
            "neg_type": neg_type,
            "changed_from": change.changed_from,
            "changed_to": change.changed_to,
        })
    return out


def make_translation_traps(caption: str) -> list[dict]:
    """Variants that differ from the caption only in a distinction lost in English translation.

    Deterministic; one trap per matching word. The resulting captions are neither clearly
    consistent nor clearly inconsistent ("ambiguous") and are used only for evaluation.
    """
    sent = _Sentence(caption)
    changes: list[_Change] = []
    for i in range(len(sent)):
        if sent.is_name(i):
            continue
        prefix, base = _color_parts(sent.norm[i])
        if base and not prefix:
            change = _color_change(sent, i, lambda source, _animal: TRAP_COLORS.get(source))
            if change:
                changes.append(change)
                continue
        for lemma in _noun_lemmas(sent, i):
            if lemma in TRAP_NOUNS:
                np = _analyze_np(sent, i, lemma)
                change = _swap_noun(sent, np, TRAP_NOUNS[lemma]) if np else None
                if change:
                    changes.append(change)
                    break
    out, seen = [], {caption}
    for change in changes:
        text = sent.render(change.edits)
        if text not in seen:
            seen.add(text)
            out.append({
                "text": text,
                "neg_type": TRAP_TYPE,
                "changed_from": change.changed_from,
                "changed_to": change.changed_to,
            })
    return out


# --------------------------------------------------------------------------------------------
# Counterfactual probing (used by semconsist.explain): every alternative of every detail
# --------------------------------------------------------------------------------------------

PROBE_KINDS = ("color", "number", "object", "action")
PROBE_COUNTS = (2, 3, 4, 5)


def _symmetric(swaps: dict[str, list[str]]) -> dict[str, list[str]]:
    """Add the reverse of every contrast: "гуляти -> бігати" also gives "бігати -> гуляти".

    The edit vocabularies list contrasts in one direction; an explanation must be able to suggest the
    original word of any edit, so the probes use both directions.
    """
    out = {k: list(v) for k, v in swaps.items()}
    for source, targets in swaps.items():
        for t in targets:
            reverse = out.setdefault(t, [])
            if source != t and source not in reverse:
                reverse.append(source)
    return out


_PROBE_OBJECTS = _symmetric(OBJECT_SWAPS)
_PROBE_ACTIONS = _symmetric(ACTION_SWAPS)
_PROBE_GERUNDS = _symmetric(GERUND_SWAPS)
# Nouns of the edit vocabularies: of several noun readings of a word they are tried first by the probes.
_PROBE_VOCABULARY = frozenset(_PROBE_OBJECTS) | frozenset(ANIMALS) | frozenset(TRAP_NOUNS) | frozenset(_COUNTABLE_THINGS)


def _probe_lemmas(sent: _Sentence, i: int) -> list[str]:
    """Noun lemmas of word ``i``, vocabulary lemmas first ("коти": кіт before the footwear "коти")."""
    return sorted(_noun_lemmas(sent, i), key=lambda lemma: lemma not in _PROBE_VOCABULARY)


def _adjective_before_noun(sent: _Sentence, j: int) -> bool:
    """Word ``j`` can be an adjective agreeing with the noun right after it ("руді собаки", "молоді жінки"),
    so it is a modifier, not the head, even when it also has a noun reading (руда, молодь)."""
    if j + 1 >= len(sent) or not sent.tight(j, j + 1):
        return False
    adjs = [p for p in sent.parses(j) if p.pos == "ADJF" and p.case]
    nouns = [p for p in sent.parses(j + 1) if p.pos == "NOUN" and p.case]
    return any(a.case == n.case and a.number == n.number for a in adjs for n in nouns)
# Spelling variants of one word: probing both gives nothing new.
_VARIANT_OF = {"іти": "йти", "усміхатися": "посміхатися", "усміхаючись": "посміхаючись"}


def color_options(source: str, animal: bool = False, prefix: str = "") -> list[str]:
    """Colours that clearly contradict ``source`` (close shades and the colour itself excluded)."""
    palette = ANIMAL_COLORS if animal else COLORS
    if prefix:
        palette = [c for c in palette if c in _COLOR_PREFIXES[prefix.rstrip("-")]]
    return [c for c in palette if c != source and frozenset((c, source)) not in _CLOSE_COLORS]


def _head_noun(sent: _Sentence, i: int) -> tuple[int, _P] | None:
    """The noun an adjective at ``i`` agrees with ("червоній" -> "сорочці"), within three words."""
    mods = _mod_parses(_parses(_color_parts(sent.norm[i])[1] or sent.norm[i]))
    j = i + 1
    while j < len(sent) and j <= i + 3 and sent.tight(j - 1, j):
        for q in sent.parses(j):
            if q.pos == "NOUN" and q.case not in (None, "voct") and not ({"Surn", "Name", "Patr"} & q.grams):
                if any(_agrees(m, q.case, q.number, q.gender) for m in mods):
                    return j, q
        if not _mod_parses(sent.parses(j)):
            break
        j += 1
    return None


def _nominative_phrase(adj_lemma: str, prefix: str, head: _P | None) -> str | None:
    """"синя сорочка" for the colour ``adj_lemma`` and the head noun reading ``head``."""
    if head is None:
        form = _adj_form(adj_lemma, "ADJF", "nomn", "sing", "masc", False)
        return prefix + form if form else None
    info = _noun_info(head.lemma)
    number = "plur" if info is not None and info.pltm else head.number
    gender = None if number == "plur" else head.gender
    adj = _adj_form(adj_lemma, "ADJF", "nomn", number, gender, "anim" in head.grams)
    noun = _noun_form(head.lemma, "nomn", number)
    return f"{prefix}{adj} {noun}" if adj and noun else None


def _probe_colors(sent: _Sentence) -> list[dict]:
    slots = []
    for i in range(len(sent)):
        prefix, base = _color_parts(sent.norm[i])
        if not base or sent.is_name(i):
            continue
        seen: dict[str, object] = {}

        def pick_for(target: str):
            def pick(source: str, animal: bool) -> str | None:
                seen.update(source=source, animal=animal)
                return target if target in color_options(source, animal, prefix) else None
            return pick

        alternatives = []
        for target in COLORS:
            change = _color_change(sent, i, pick_for(target))
            if change is not None:
                alternatives.append((target, change, {}))
        if "source" not in seen:
            continue
        head = _head_noun(sent, i)
        end = head[0] if head else i
        context = " ".join(sent.words[i:end + 1])
        slot = {"kind": "color", "lemma": seen["source"], "start": i, "end": i, "context": context,
                "display": _nominative_phrase(seen["source"], prefix, head[1] if head else None) or context}
        for target, _change, extra in alternatives:
            extra["display"] = _nominative_phrase(target, prefix, head[1] if head else None)
        slots.append((slot, alternatives))
    return slots


def _np_count(np: _NP) -> int | str | None:
    """Stated quantity of a noun phrase: the numeral, 1 for a singular, "plur" or "many" otherwise."""
    if np.quant is not None:
        return "many"
    if np.has_numeral:
        return _unanimous(r.count for r in np.readings)
    number = _unanimous(r.number for r in np.readings) or _unanimous(r.number for r in np.soft)
    if number is None:
        return None
    return 1 if number == "sing" else "plur"


def _numeral_alternatives(sent: _Sentence, i: int) -> tuple[_NP, list] | None:
    """Every other count (and the singular) for the numeral phrase that starts at ``i``.

    The singular is built here when the phrase is not the subject of its clause (an object, "тримає двох
    собак" -> "тримає собаку", or a part of a compound subject, "Чоловік і дві дівчинки" -> "Чоловік і
    дівчинка"); for the subject the subject branch of :func:`_probe_numbers` re-agrees the verb as well.
    """
    for j in range(i + 1, min(i + 5, len(sent))):
        if _adjective_before_noun(sent, j):
            continue  # "дві руді собаки": the head is "собаки", not the noun reading of "руді"
        for lemma in _probe_lemmas(sent, j):
            np = _analyze_np(sent, j, lemma)
            if np is None or not np.has_numeral or np.start != i:
                continue
            counts = {r.count for r in np.readings}
            reading = _unanimous(np.readings) or _unanimous(np.soft)
            info = _noun_info(lemma)
            if len(counts) != 1 or reading is None or info is None:
                return None
            old_count = counts.pop()
            mods = [(m, pos) for _, m, pos in np.mods]
            out = []
            after_coord = np.start > 0 and sent.norm[np.start - 1] in _COORD
            if reading.case != "nomn" or after_coord:
                text = _resolve(np, lambda r: _build_np(lemma, r.case, "sing", None, mods))
                if text is not None:
                    extra = _fix_postposed(sent, np.noun, reading.noun_case, reading.case,
                                           _Agr("sing", info.gender), info.anim, force=True)
                    out.append((1, _Change({np.start: (np.noun, text), **extra}, _np_text(sent, np), text)))
            for new_count in PROBE_COUNTS:
                if new_count == old_count:
                    continue
                text = _resolve(np, lambda r: _build_np(lemma, r.case, "plur", new_count, mods))
                if text is None:
                    continue
                new_case = _np_plan(lemma, info, reading.case, new_count)[1]
                extra = _fix_postposed(sent, np.noun, reading.noun_case, new_case, _Agr("plur", None), info.anim)
                out.append((new_count, _Change({np.start: (np.noun, text), **extra}, _np_text(sent, np), text)))
            return np, out
    return None


def _probe_numbers(sent: _Sentence) -> list:
    """Subject number (singular <-> plural, every count) and every numeral phrase."""
    by_span: dict[tuple[int, int], tuple[dict, list]] = {}

    def add(start: int, end: int, count, alts: list) -> None:
        slot, existing = by_span.setdefault((start, end), ({"kind": "number", "lemma": None, "start": start,
                                                             "end": end, "count": count}, []))
        known = {c.changed_to for _, c, _ in existing}
        for new_count, change in alts:
            if change is not None and change.changed_to not in known:
                known.add(change.changed_to)
                existing.append((new_count, change, {"count": new_count}))

    subj, verb_before = _subject_np(sent, prefer_known=True), None
    if subj is None:
        inverted = _inverted_subject(sent, prefer_known=True)
        if inverted is not None:
            subj, verb_before = inverted
    if subj is not None and not _is_compound_subject(sent, subj):
        info = _noun_info(subj.lemma)
        choices = _reading_choices(subj)
        rest = set(sent.norm[subj.noun + 1:])
        if info is not None and choices and _countable(subj.lemma, info) and not _ANAPHORS & rest:
            first = subj.start if subj.quant is None else subj.quant
            count = _np_count(subj)
            if choices[0].number == "sing" and subj.quant is None:
                alts = [("plur", _renumber_subject(sent, subj, None, "plur", verb_before))]
                alts += [(n, _renumber_subject(sent, subj, n, "plur", verb_before)) for n in PROBE_COUNTS]
                add(first, subj.noun, count, alts)
            elif choices[0].number == "plur" and not _DISTRIBUTIVE & rest:
                add(first, subj.noun, count, [(1, _renumber_subject(sent, subj, None, "sing", verb_before))])
    for i, w in enumerate(sent.norm):
        if w in _NUM_SURFACE:
            found = _numeral_alternatives(sent, i)
            if found is not None:
                np, alts = found
                add(np.start, np.noun, _np_count(np), alts)
    out = []
    for (start, end), (slot, alts) in sorted(by_span.items()):
        slot["lemma"] = next((p.lemma for p in sent.parses(end) if p.pos == "NOUN"), sent.norm[end])
        slot["context"] = " ".join(sent.words[start:end + 1])
        slot["display"] = slot["context"].lower()
        out.append((slot, [(n, c, extra) for n, c, extra in alts]))
    return out


def _probe_objects(sent: _Sentence) -> list:
    present = {lemma for i in range(len(sent)) for lemma in _noun_lemmas(sent, i)}
    slots = []
    for i in range(len(sent)):
        if sent.is_name(i):
            continue
        for lemma in _noun_lemmas(sent, i):
            if lemma not in _PROBE_OBJECTS:
                continue
            np = _analyze_np(sent, i, lemma)
            if np is None:
                continue
            targets = _filter_object_targets(sent, np, [t for t in _PROBE_OBJECTS[lemma] if t not in present])
            alternatives = []
            for target in targets:
                change = _swap_noun(sent, np, target)
                if change is not None:
                    alternatives.append((target, change, {"display": target}))
            slot = {"kind": "object", "lemma": lemma, "start": i, "end": i, "context": sent.words[i],
                    "display": lemma}
            slots.append((slot, alternatives))
            break
    return slots


def _probe_actions(sent: _Sentence) -> list:
    slots = []
    present = {p.lemma for k in range(len(sent)) for p in sent.parses(k) if p.pos == "VERB"}
    for i in range(len(sent)):
        w = sent.norm[i]
        alternatives = []
        if w in _PROBE_GERUNDS:
            lemma = w
            alternatives = [(t, _Change({i: (i, t)}, w, t), {"display": t}) for t in _PROBE_GERUNDS[w]
                            if t not in sent.norm and _VARIANT_OF.get(t) not in _PROBE_GERUNDS[w]]
        else:
            verbs = [p for p in sent.parses(i) if p.lemma in _PROBE_ACTIONS and _is_finite(p)]
            if not verbs:
                continue
            lemma = verbs[0].lemma
            if lemma in ("йти", "іти", "бігти") and any(
                p.lemma in _IMPERSONAL_SUBJECTS for k in (i - 1, i + 1) if 0 <= k < len(sent) for p in sent.parses(k)
            ):
                continue
            if _subject_animacy(sent, i, verbs[0]) is False:
                continue
            for target in _PROBE_ACTIONS[lemma]:
                if target in present or _VARIANT_OF.get(target) in _PROBE_ACTIONS[lemma]:
                    continue  # "іти" next to "йти" (the same verb) would only repeat the probe
                form = _unanimous(_verb_form(target, p.grams & _VERB_KEYS, _aspect(p)) for p in verbs if p.lemma == lemma)
                if form is not None and form != w:
                    alternatives.append((target, _Change({i: (i, form)}, w, form), {"display": form}))
        slots.append(({"kind": "action", "lemma": lemma, "start": i, "end": i, "context": sent.words[i],
                       "display": w}, alternatives))
    return slots


_PROBES = {"color": _probe_colors, "number": _probe_numbers, "object": _probe_objects, "action": _probe_actions}


def counterfactual_slots(caption: str, kinds: tuple = PROBE_KINDS) -> list[dict]:
    """Every editable detail of a caption with all its grammatical alternatives (deterministic).

    Unlike :func:`make_negatives` (one random edit per type) this enumerates each colour adjective,
    the number of the subject and every numeral phrase, every swappable noun and every contrasting verb,
    and realises *every* replacement in the same grammatical form, with the agreement edits the change
    needs. Contrasts are used in both directions (see ``_symmetric``). Returns a list of slots::

        {"kind", "lemma", "start", "end" (word indices), "char_start", "char_end", "span" (surface text),
         "context" (surface phrase, e.g. adjective + head noun), "display" (dictionary form of the detail),
         "count" (number slots: stated quantity), "alternatives": [{"text" (whole caption after the edit),
         "replacement" (surface of the edited detail), "lemma", "display", "count", "changed_from",
         "changed_to"}]}

    Slots without any grammatical alternative are kept (with an empty list) so that callers can tell
    "nothing to check" from "nothing found".
    """
    sent = _Sentence(caption)
    spans = sent.char_spans()
    out = []
    for kind in kinds:
        for slot, alternatives in _PROBES[kind](sent):
            start, end = slot["start"], slot["end"]
            slot = {**slot, "char_start": spans[start][0], "char_end": spans[end][1],
                    "span": caption[spans[start][0]:spans[end][1]], "alternatives": []}
            seen = {caption}
            for target, change, extra in alternatives:
                text = sent.render(change.edits)
                if text in seen:
                    continue
                seen.add(text)
                slot["alternatives"].append({
                    "text": text, "replacement": change.changed_to,
                    "lemma": slot["lemma"] if kind == "number" else target,
                    "display": extra.get("display") or change.changed_to,
                    "count": extra.get("count"), "changed_from": change.changed_from,
                    "changed_to": change.changed_to,
                })
            out.append(slot)
    return out


def noun_mentions(caption: str, prefer: frozenset | set = frozenset()) -> list[dict]:
    """Nouns of a caption with the quantity the caption states for them.

    ``count`` is the numeral value ("двоє собак" -> 2), 1 for a plain singular, "plur" for a plural
    without numeral, "many" after кілька / багато, and None when the reading is ambiguous.
    Returns ``[{"lemma", "count", "start", "end", "char_start", "char_end", "span", "case"}]`` where
    start..end covers the whole phrase (numeral and modifiers included). Of several noun readings
    ("котів": кіт / коти) lemmas of the edit vocabularies and of ``prefer`` are tried first.
    """
    known = set(prefer) | set(_PROBE_OBJECTS) | ANIMALS
    sent = _Sentence(caption)
    spans = sent.char_spans()
    out = []
    for i in range(len(sent)):
        if sent.is_name(i):
            continue
        for lemma in sorted(_noun_lemmas(sent, i), key=lambda lemma: lemma not in known):
            np = _analyze_np(sent, i, lemma)
            if np is None:
                continue
            start = np.quant if np.quant is not None else np.start
            case = _unanimous(r.case for r in np.readings) or _unanimous(r.case for r in np.soft)
            out.append({"lemma": lemma, "count": _np_count(np), "start": start, "end": i, "case": case,
                        "char_start": spans[start][0], "char_end": spans[i][1],
                        "span": caption[spans[start][0]:spans[i][1]]})
            break
    # "чорного кота": the substantivised adjective "чорного" is a modifier of the next noun, not a mention.
    return [m for m in out if not any(o is not m and o["start"] <= m["start"] and m["end"] < o["end"] for o in out)]


def numeral_phrase(lemma: str, count: int) -> str | None:
    """Nominative phrase for ``count`` items of ``lemma``: 1 -> "собака", 3 -> "три собаки", 12 -> "12 собак"."""
    info = _noun_info(lemma)
    if info is None:
        return None
    if count == 1:
        return _noun_form(lemma, "nomn", "plur" if info.pltm else "sing")
    if count in _NUMERALS:
        return _build_np(lemma, "nomn", "plur", count, [])
    noun = _noun_form(lemma, "gent", "plur")
    return f"{count} {noun}" if noun else None


def collapse_partner(caption: str) -> list[dict]:
    """Words whose Ukrainian distinction disappears in English, with the caption using the partner word.

    A thin wrapper over :func:`make_translation_traps` that also reports where the word is:
    ``[{"word", "partner", "text", "char_start", "char_end"}]``.
    """
    sent = _Sentence(caption)
    spans = sent.char_spans()
    out = []
    for trap in make_translation_traps(caption):
        word = trap["changed_from"]
        i = next((k for k in range(len(sent)) if sent.norm[k] == word), None)
        if i is None:  # a multi-word change: locate its last word (the noun)
            last = word.split()[-1]
            i = next((k for k in range(len(sent)) if sent.norm[k] == last), None)
        if i is None:
            continue
        out.append({"word": sent.words[i], "partner": trap["changed_to"].split()[-1], "text": trap["text"],
                    "char_start": spans[i][0], "char_end": spans[i][1]})
    return out


# --------------------------------------------------------------------------------------------
# Coverage report: python -m semconsist.data.negatives [--limit N] [--examples 30]
# --------------------------------------------------------------------------------------------


def _report(limit: int | None, n_examples: int, seed: int) -> None:
    import json
    from collections import Counter

    from semconsist.config import MULTI30K_UK_DIR

    with open(MULTI30K_UK_DIR / "train.json", encoding="utf-8") as f:
        captions = [json.loads(line)["uk"] for line in f if line.strip()]
    if limit:
        captions = captions[:limit]
    rng = random.Random(seed)
    per_type: Counter = Counter()
    any_neg = 0
    traps = 0
    examples = []
    for cap in captions:
        negs = make_negatives(cap, rng)
        per_type.update(n["neg_type"] for n in negs)
        any_neg += bool(negs)
        trap = make_translation_traps(cap)
        traps += bool(trap)
        examples.extend((cap, n) for n in negs + trap[:1])
    total = len(captions)
    print(f"Підписів: {total}")
    print(f"Хоча б один негатив: {any_neg} ({any_neg / total:.1%})")
    for t in NEG_TYPES:
        print(f"  {t:10s} {per_type[t]:6d} ({per_type[t] / total:.1%})")
    print(f"  {TRAP_TYPE:10s} {traps:6d} ({traps / total:.1%})")
    print()
    for cap, neg in random.Random(seed + 1).sample(examples, min(n_examples, len(examples))):
        print(f"[{neg['neg_type']}] {cap}\n    -> {neg['text']}   ({neg['changed_from']} -> {neg['changed_to']})")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Coverage report for negative caption generation")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--examples", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    _report(args.limit, args.examples, args.seed)
