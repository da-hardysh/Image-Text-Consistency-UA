"""Tests of the pure helpers of scripts/eval_explanations.py and of the generated conclusions of
scripts/run_all.py (no models are loaded)."""
from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

from semconsist import config


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, config.ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def ev():
    return _load("eval_explanations")


@pytest.fixture(scope="module")
def ra():
    return _load("run_all")


def _pairs(counts: dict[str, int], n_pos: int = 50) -> pd.DataFrame:
    rows = [{"pair_id": f"{t}{i}", "split": "test_multi30k", "neg_type": t} for t, n in counts.items() for i in range(n)]
    rows += [{"pair_id": f"p{i}", "split": "test_multi30k", "neg_type": "none"} for i in range(n_pos)]
    return pd.DataFrame(rows)


def test_select_rows_natural_keeps_the_mix_of_the_split(ev):
    pairs = _pairs({"color": 73, "number": 266, "object": 252, "action": 110})
    natural = ev.select_rows(pairs, ("test_multi30k",), 300, 20, seed=0)
    counts = natural["neg_type"].value_counts()
    assert counts.drop("none").sum() == 300 and counts["none"] == 20
    assert counts["number"] > counts["action"] > counts["color"]  # the proportions of the split
    assert abs(counts["color"] - 300 * 73 / 701) <= 1
    equal = ev.select_rows(pairs, ("test_multi30k",), 300, 20, seed=0, sampling="equal")
    assert set(equal["neg_type"].value_counts().drop("none")) <= {73, 75, 76}


def test_reliability_is_claimed_only_with_enough_data_and_a_test(ev):
    def outcomes(both_hits, both_n, a_hits, a_n):
        rows = [{"neg_type": "color", "span_found": True, "top_evidence": "both", "loc_top1": i < both_hits}
                for i in range(both_n)]
        rows += [{"neg_type": "color", "span_found": True, "top_evidence": "A", "loc_top1": i < a_hits}
                 for i in range(a_n)]
        return pd.DataFrame(rows)

    few = ev.reliability_text(outcomes(160, 169, 5, 6), "SigLIP 2")
    assert "замало" in few and "надійніші" not in few
    same = ev.reliability_text(outcomes(90, 100, 44, 50), "SigLIP 2")
    assert "не значуща" in same
    clear = ev.reliability_text(outcomes(95, 100, 20, 50), "SigLIP 2")
    assert "значуща" in clear and "надійніші" in clear and "не значуща" not in clear


def test_explanation_conclusion_has_no_unchecked_cause(ev):
    rows = []
    for group, metric, value in [("all_negatives", "loc_top1", 0.55), ("none", "false_alarm", 0.06),
                                 ("all_negatives", "explained", 0.6), ("all_negatives", "loc_given_explained", 0.93),
                                 ("all_negatives", "random_given_explained", 0.5),
                                 ("all_negatives", "precision_all", 0.88), ("color", "loc_top1", 0.4),
                                 ("action", "loc_top1", 0.45)]:
        rows.append({"split": "test_multi30k", "group": group, "metric": metric, "value": value,
                     "ci_low": value - 0.05, "ci_high": value + 0.05, "n": 100})
    text = ev.conclusion_uk(pd.DataFrame(rows), {"margins": {"color": 1.4, "number": 1.2, "object": 1.2, "action": 0.8}},
                            splits=("test_multi30k",))
    assert "бо й на правильних описах" not in text
    assert "Найвищий поріг на калібрувальних даних — для кольору" in text


def _unc_row(split, variant, spec, diff, low, high):
    return {"split": split, "variant": variant, "uncertainty": spec, "reference": "base_conf", "aurc": 0.09 + diff,
            "aurc_ref": 0.09, "diff_aurc": diff, "diff_aurc_low": low, "diff_aurc_high": high}


def test_run_all_conclusion_follows_the_numbers(ra):
    signals = pd.DataFrame([{"split": "test_multi30k", "signal": "dis_prob", "signal_uk": "розбіжність |pA − pB|",
                             "cond_auroc": 0.48, "cond_auroc_low": 0.44, "cond_auroc_high": 0.52}])
    negative = {"uncertainty": pd.DataFrame([_unc_row("test_multi30k", "full", "learned:conf", 0.0014, -0.001, 0.004),
                                             _unc_row("test_multi30k", "unc_veto", "veto", 0.001, 0.0002, 0.002)]),
                "signals": signals}
    text = ra.conclusion_text("learned:conf", negative)
    assert "не покращує" in text and "1 значуще гірші" in text
    assert "знижує AURC" not in text and "не краще за стандартну відмову" in text
    positive = {"uncertainty": pd.DataFrame([_unc_row("test_multi30k", "full", "learned:conf+dis", -0.01, -0.02, -0.005),
                                             _unc_row("test_multi30k", "unc_soft_dis_prob", "soft:dis_prob", -0.01,
                                                      -0.02, -0.004)]),
                "signals": signals}
    text = ra.conclusion_text("learned:conf+dis", positive)
    assert "не покращує" not in text and "значуще кращими за базовий" in text
    assert "значуще краще за базовий на всіх тестових вибірках" in text
