"""Tests for Ukrainian negative caption generation.

Most tests collect the outputs of many random seeds and compare them with the full set of
grammatical answers, so they check both agreement and that nothing outside the set is produced.
"""
import json
import random

import pytest

from semconsist.config import MULTI30K_UK_DIR
from semconsist.data.negatives import NEG_TYPES, TRAP_TYPE, make_negatives, make_translation_traps

SEEDS = range(40)


def outputs(caption: str, neg_type: str) -> set[str]:
    return {
        neg["text"]
        for seed in SEEDS
        for neg in make_negatives(caption, random.Random(seed), types=(neg_type,))
    }


def traps(caption: str) -> set[str]:
    return {t["text"] for t in make_translation_traps(caption)}


# --------------------------------------------------------------------------------------------
# colour
# --------------------------------------------------------------------------------------------


def test_color_feminine_locative():
    got = outputs("Чоловік у синій сорочці стоїть на драбині.", "color")
    allowed = {
        f"Чоловік у {c} сорочці стоїть на драбині."
        for c in ("білій", "чорній", "червоній", "зеленій", "жовтій", "помаранчевій", "рожевій",
                  "коричневій", "сірій")
    }
    assert got and got <= allowed
    assert len(got) >= 4
    # "блакитна" and "фіолетова" are too close to "синя" to count as a contradiction
    assert not any("блакитній" in t or "фіолетовій" in t for t in got)


def test_color_masculine_locative_uses_long_form():
    got = outputs("Хлопчик у червоному шоломі.", "color")
    allowed = {
        f"Хлопчик у {c} шоломі."
        for c in ("білому", "чорному", "синьому", "блакитному", "зеленому", "жовтому",
                  "фіолетовому", "коричневому", "сірому")
    }
    assert got and got <= allowed


def test_color_accusative_inanimate_masculine():
    got = outputs("Чоловік тримає червоний м'яч.", "color")
    assert got
    assert all(t.endswith(("ий м'яч.", "ій м'яч.")) for t in got)  # inanimate accusative = nominative
    assert "Чоловік тримає зеленого м'яч." not in got


def test_color_accusative_animal_uses_natural_coat_colours():
    got = outputs("Жінка гладить білого кролика.", "color")
    assert got == {"Жінка гладить чорного кролика.", "Жінка гладить коричневого кролика."}


def test_color_feminine_accusative():
    got = outputs("Жінка тримає чорну парасольку.", "color")
    assert got
    assert all(t.split()[2].endswith(("у", "ю")) for t in got)  # "зелену", "синю"
    assert "Жінка тримає зелену парасольку." in got


def test_color_plural():
    got = outputs("Хлопчик у червоних шортах стрибає у воду.", "color")
    assert got and all(t.split()[2].endswith(("их", "іх")) for t in got)  # "зелених", "синіх"


def test_color_shade_prefix_is_kept_and_compatible():
    got = outputs("Жінка в темно-синій сукні.", "color")
    assert got and all(t.startswith("Жінка в темно-") and t.endswith("ій сукні.") for t in got)
    assert not any("темно-біл" in t or "темно-чорн" in t for t in got)


def test_color_of_skin_is_not_changed():
    assert outputs("Білий чоловік йде вулицею.", "color") == set()


def test_color_after_preposition_without_noun():
    got = outputs("Чоловік у чорному грає на гітарі.", "color")
    assert got and all(t.split()[2].endswith("ому") for t in got)


# --------------------------------------------------------------------------------------------
# number
# --------------------------------------------------------------------------------------------


def test_number_singular_subject_becomes_collective_plural():
    got = outputs("Чоловік у синій сорочці стоїть на драбині й миє вікно.", "number")
    assert got == {
        "Двоє чоловіків у синіх сорочках стоять на драбині й миють вікно.",
        "Троє чоловіків у синіх сорочках стоять на драбині й миють вікно.",
    }


def test_number_feminine_subject_takes_cardinal():
    got = outputs("Маленька дівчинка піднімається в дерев'яний будиночок.", "number")
    assert got == {
        "Дві маленькі дівчинки піднімаються в дерев'яний будиночок.",
        "Три маленькі дівчинки піднімаються в дерев'яний будиночок.",
    }


def test_number_collective_numeral_swap_and_singular():
    got = outputs("Двоє чоловіків біля плити готують їжу.", "number")
    assert got <= {
        "Чоловік біля плити готує їжу.",
        "Троє чоловіків біля плити готують їжу.",
        "Четверо чоловіків біля плити готують їжу.",
        "П'ятеро чоловіків біля плити готують їжу.",
    }
    assert "Чоловік біля плити готує їжу." in got and len(got) >= 3


def test_number_cardinal_numeral_swap_changes_noun_after_five():
    got = outputs("Дві жінки сидять на лавці.", "number")
    assert got <= {
        "Жінка сидить на лавці.",
        "Три жінки сидять на лавці.",
        "Чотири жінки сидять на лавці.",
        "П'ять жінок сидять на лавці.",
    }
    assert len(got) >= 3


def test_number_past_tense_and_gender_of_dog():
    got = outputs("Собака сиділа на лавці.", "number")
    assert got == {"Два собаки сиділи на лавці.", "Три собаки сиділи на лавці."}


def test_number_oblique_numeral():
    got = outputs("Група людей на лижах з двома собаками.", "number")
    assert got == {
        "Група людей на лижах з трьома собаками.",
        "Група людей на лижах з чотирма собаками.",
        "Група людей на лижах з п'ятьма собаками.",
    }


def test_number_detached_participle_follows_noun_case():
    got = outputs("Двоє маленьких хлопчиків , одягнених у шорти , біжать.", "number")
    assert "Маленький хлопчик , одягнений у шорти , біжить." in got
    assert got <= {
        "Маленький хлопчик , одягнений у шорти , біжить.",
        "Троє маленьких хлопчиків , одягнених у шорти , біжать.",
        "Четверо маленьких хлопчиків , одягнених у шорти , біжать.",
        "П'ятеро маленьких хлопчиків , одягнених у шорти , біжать.",
    }


def test_number_relative_clause_agrees():
    got = outputs("Чоловік , який носить капелюх , стоїть біля машини.", "number")
    assert got == {
        "Двоє чоловіків , які носять капелюх , стоять біля машини.",
        "Троє чоловіків , які носять капелюх , стоять біля машини.",
    }


def test_number_inverted_subject():
    got = outputs("На лавці сиділа жінка.", "number")
    assert got == {"На лавці сиділи дві жінки.", "На лавці сиділи три жінки."}


def test_number_quantifier_and_suppletive_plural():
    assert outputs("Кілька дітей сидять на траві.", "number") == {"Дитина сидить на траві."}
    assert outputs("Люди йдуть вулицею.", "number") == {"Людина йде вулицею."}


def test_number_skips_groups_and_compound_subjects():
    assert outputs("Група людей стоїть на вулиці.", "number") == set()
    assert outputs("Чоловік і жінка сидять на лавці.", "number") == set()


def test_number_keeps_curly_apostrophe():
    got = outputs("Дві жінки грають з м’ячем.", "number")
    assert "П’ять жінок грають з м’ячем." in got
    assert not any("'" in t for t in got)


# --------------------------------------------------------------------------------------------
# object
# --------------------------------------------------------------------------------------------


def test_object_people_and_clothing_with_gender_agreement():
    got = outputs("Чоловік у синій сорочці.", "object")
    assert got == {
        "Жінка у синій сорочці.",
        "Дівчинка у синій сорочці.",
        "Хлопчик у синій сорочці.",
        "Чоловік у синій сукні.",
        "Чоловік у синій куртці.",
        "Чоловік у синьому светрі.",
    }


def test_object_gender_change_reaches_adjective_and_past_verb():
    got = outputs("Молодий чоловік сидів на лавці.", "object")
    assert got == {
        "Молода жінка сиділа на лавці.",
        "Молода дівчинка сиділа на лавці.",
        "Молодий хлопчик сидів на лавці.",
    }


def test_object_collective_numeral_adapts_to_feminine_noun():
    got = outputs("Двоє чоловіків стоять на вулиці.", "object")
    assert "Дві жінки стоять на вулиці." in got
    assert "Двоє хлопчиків стоять на вулиці." in got
    assert "Двоє жінок стоять на вулиці." not in got


def test_object_places_respect_preposition():
    got = outputs("Собака бігає по пляжу.", "object")
    assert got == {"Кіт бігає по пляжу.", "Кінь бігає по пляжу.", "Собака бігає по вулиці.", "Собака бігає по сцені."}
    got = outputs("Група людей стоїть на вулиці.", "object")
    assert got == {"Група людей стоїть на пляжі.", "Група людей стоїть на сцені.", "Група людей стоїть на кухні."}


def test_object_age_modifier_restricts_people():
    got = outputs("Маленька дівчинка грає в парку.", "object")
    assert "Маленький хлопчик грає в парку." in got
    assert not any("Маленький чоловік" in t or "Маленька жінка" in t for t in got)


def test_object_relative_pronoun_agrees():
    got = outputs("Чоловік , який носить капелюх , стоїть біля машини.", "object")
    assert "Жінка , яка носить капелюх , стоїть біля машини." in got
    assert "Чоловік , який носить шолом , стоїть біля машини." in got


def test_object_not_under_negation_or_beard():
    assert not any("без" in t and "сорочки" not in t for t in outputs("Чоловік без сорочки.", "object"))
    got = outputs("Чоловік з бородою грає на гітарі.", "object")
    assert got == {"Чоловік з бородою грає на барабані.", "Чоловік з бородою грає на скрипці."}


def test_object_pluralia_tantum():
    got = outputs("Хлопчик у червоних шортах.", "object")
    assert "Хлопчик у червоних штанах." in got
    assert "Хлопчик у червоній сукні." in got


def test_object_indeclinable_noun():
    got = outputs("Дівчинка в фіолетовому пальто.", "object")
    assert "Дівчинка в фіолетовій футболці." in got
    assert "Дівчинка в фіолетовому купальнику." in got


# --------------------------------------------------------------------------------------------
# action
# --------------------------------------------------------------------------------------------


def test_action_posture_past_feminine():
    assert outputs("Жінка сиділа на лавці.", "action") == {"Жінка стояла на лавці.", "Жінка лежала на лавці."}


def test_action_plural_and_reflexive():
    assert outputs("Діти біжать по траві.", "action") == {"Діти йдуть по траві."}
    assert outputs("Чоловік посміхається в камеру.", "action") == {"Чоловік плаче в камеру."}


def test_action_gerund_and_transitive():
    got = outputs("Жінка читає книгу , сидячи на лавці.", "action")
    assert got == {
        "Жінка пише книгу , сидячи на лавці.",
        "Жінка читає книгу , стоячи на лавці.",
        "Жінка читає книгу , лежачи на лавці.",
    }


def test_action_skips_impersonal_and_repeats():
    assert outputs("Іде дощ.", "action") == set()
    got = outputs("Діти сидять , стоять і грають.", "action")
    assert "Діти стоять , стоять і грають." not in got


# --------------------------------------------------------------------------------------------
# role swap
# --------------------------------------------------------------------------------------------


def test_role_swap_basic():
    assert outputs("Собака переслідує кота.", "role_swap") == {"Кіт переслідує собаку."}
    assert outputs("Жінка обіймає маленького хлопчика.", "role_swap") == {"Маленький хлопчик обіймає жінку."}


def test_role_swap_past_gender_and_preposition():
    assert outputs("Жінка обіймала чоловіка.", "role_swap") == {"Чоловік обіймав жінку."}
    assert outputs("Собака женеться за козою.", "role_swap") == {"Коза женеться за собакою."}


def test_role_swap_needs_two_animate_participants():
    assert outputs("Жінка тримає чорну парасольку.", "role_swap") == set()


# --------------------------------------------------------------------------------------------
# translation traps
# --------------------------------------------------------------------------------------------


def test_traps_colour_and_age():
    assert traps("Дівчина в синій сукні.") == {"Дівчинка в синій сукні.", "Дівчина в блакитній сукні."}


def test_traps_gendered_profession_agreement():
    assert traps("Молодий велосипедист їхав дорогою.") == {"Молода велосипедистка їхала дорогою."}
    assert traps("Троє робітників стоять на даху.") == {"Три робітниці стоять на даху."}


def test_traps_hat_and_labels():
    result = make_translation_traps("Чоловік у капелюсі.")
    assert [t["text"] for t in result] == ["Чоловік у шапці."]
    assert result[0]["neg_type"] == TRAP_TYPE
    assert result[0]["changed_from"] == "капелюсі" and result[0]["changed_to"] == "шапці"
    assert make_translation_traps("Собака біжить.") == []


# --------------------------------------------------------------------------------------------
# API contract
# --------------------------------------------------------------------------------------------


def test_api_contract_and_determinism():
    caption = "Чоловік у синій сорочці стоїть на драбині й миє вікно."
    a = make_negatives(caption, random.Random(3))
    b = make_negatives(caption, random.Random(3))
    assert a == b
    assert [n["neg_type"] for n in a] == [t for t in NEG_TYPES if t in {n["neg_type"] for n in a}]
    assert len({n["text"] for n in a}) == len(a)
    for neg in a:
        assert set(neg) == {"text", "neg_type", "changed_from", "changed_to"}
        assert neg["text"] != caption
        assert neg["changed_from"] and neg["changed_to"]


def test_types_filter():
    negs = make_negatives("Чоловік у синій сорочці стоїть.", random.Random(0), types=("color", "action"))
    assert {n["neg_type"] for n in negs} == {"color", "action"}


@pytest.mark.parametrize("caption", ["", "   ", "123 !!", "Хм."])
def test_degenerate_captions(caption):
    assert make_negatives(caption, random.Random(0)) == []
    assert make_translation_traps(caption) == []


def test_corpus_sample_coverage():
    path = MULTI30K_UK_DIR / "train.json"
    if not path.exists():
        pytest.skip("Multi30K-uk is not downloaded")
    with open(path, encoding="utf-8") as f:
        captions = [json.loads(line)["uk"] for _, line in zip(range(1000), f)]
    rng = random.Random(0)
    covered = 0
    for caption in captions:
        negs = make_negatives(caption, rng)
        covered += bool(negs)
        assert all(n["text"] != caption for n in negs)
    assert covered / len(captions) >= 0.75


@pytest.mark.parametrize("caption", [
    "Сучасні автомобілі стоять на парковці.",   # inanimate subject on the left
    "Поруч лежить великий ніж.",                # inverted order, inanimate subject on the right
    "Мотоцикл, який стоїть біля стіни.",        # relative clause about a thing
    "Кімната, у якій йде ремонт.",              # impersonal "ремонт іде"
    "Сік у склянці, щоб пити.",                 # infinitive: an intention, not a visible action
])
def test_action_needs_animate_subject_and_finite_verb(caption):
    assert make_negatives(caption, random.Random(0), types=("action",)) == []


@pytest.mark.parametrize("caption", [
    "Чоловік стоїть біля автомобіля.", "Собака, яка лежить на траві.", "На лавці сидить старий чоловік.",
    "Хлопчик і дівчинка стоять на мосту.",
])
def test_action_still_applies_to_people_and_animals(caption):
    assert make_negatives(caption, random.Random(0), types=("action",))


def test_boy_young_man_is_not_a_trap():
    # NLLB translates them differently ("boy" / "young man"), so the distinction is not lost in English.
    assert make_translation_traps("Хлопчик грає у футбол.") == []


# ------------------------------------------------------------------------------------- number probes
def _number_alternatives(caption):
    from semconsist.data.negatives import counterfactual_slots

    return {sl["span"]: {a["count"]: a["text"] for a in sl["alternatives"]}
            for sl in counterfactual_slots(caption, ("number",))}


def test_numeral_slot_offers_the_singular():
    # "коти" is also the footwear lexeme: the vocabulary lemma "кіт" must be preferred, so the singular exists.
    alts = _number_alternatives("Два коти лежать на килимку.")
    assert alts["Два коти"][1] == "Кіт лежить на килимку."
    # Objects and parts of a compound subject get the singular too (the verb stays as it is).
    assert _number_alternatives("Жінка тримає двох собак.")["двох собак"][1] == "Жінка тримає собаку."
    assert _number_alternatives("Чоловік і дві дівчинки йдуть вулицею.")["дві дівчинки"][1] == \
        "Чоловік і дівчинка йдуть вулицею."


@pytest.mark.parametrize("caption, span, three", [
    ("Дві руді собаки сплять.", "Дві руді собаки", "Три руді собаки сплять."),
    ("Три молоді жінки сидять.", "Три молоді жінки", None),
])
def test_adjective_is_not_the_head_of_a_numeral_phrase(caption, span, three):
    alts = _number_alternatives(caption)
    assert list(alts) == [span]  # no slot "Дві руді" / "Три молоді" with the noun reading руда / молодь
    assert all(text.split()[-2] != "собаки" or "п'ять" not in text.lower() for text in alts[span].values())
    if three:
        assert alts[span][3] == three
    assert "Двоє молодих жінки" not in " ".join(alts[span].values())
