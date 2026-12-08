"""Tests of the decision module and the evaluation on synthetic path scores (no real models)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from semconsist.config import VERDICTS, VERDICTS_UK
from semconsist.decision import (
    DEFAULT_DELTA,
    DecisionModel,
    Policy,
    best_threshold,
    fit_decision_model,
    make_features,
    predicted_confidence,
)
from semconsist.evaluate import bootstrap_aurc, evaluate_all, oracle_aurc, risk_coverage, summarize_seeds

CYRILLIC = re.compile(r"[а-щьюяєіїґ]", re.IGNORECASE)
NEG_TYPES = ["color", "number", "object", "action", "role_swap", "other_image"]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def synth_scores(n: int, rng: np.random.Generator, hard_frac: float = 0.25):
    """Two noisy paths that mostly agree; on "hard" pairs one random path is confidently wrong
    while the other is only weakly right. Fused confidence stays moderate there, but the
    disagreement |pA - pB| is large - exactly the signal the method relies on."""
    y = rng.integers(0, 2, n)
    s = np.where(y == 1, 1.0, -1.0)
    la = s * 2 + rng.normal(0, 1.5, n)
    lb = s * 2 + rng.normal(0, 1.5, n)
    hard = rng.random(n) < hard_frac
    a_wrong = rng.random(n) < 0.5
    strong, weak = -s * 5 + rng.normal(0, 0.5, n), s * 0.5 + rng.normal(0, 0.3, n)
    la = np.where(hard, np.where(a_wrong, strong, weak), la)
    lb = np.where(hard, np.where(a_wrong, weak, strong), lb)
    return sigmoid(la), sigmoid(lb), y


def synth_disagreement(n: int, rng: np.random.Generator):
    """Two paths around one shared signal; the more they disagree, the likelier the label is wrong.

    The fused probability is equally confident on such pairs, so only the disagreement |pA - pB| tells
    them apart: a rule that uses it must beat the maximum-probability baseline here."""
    y = rng.integers(0, 2, n)
    s = np.where(y == 1, 1.0, -1.0)
    z = s * 2.5 + rng.normal(0, 1, n)
    e = np.abs(rng.normal(0, 1.2, n)) * rng.choice([-1, 1], n)
    flip = rng.random(n) < sigmoid(-4.5 + 2.0 * np.abs(e))
    return sigmoid(z + e), sigmoid(z - e), np.where(flip, 1 - y, y)


def synth_easy(n: int, rng: np.random.Generator):
    y = rng.integers(0, 2, n)
    s = np.where(y == 1, 1.0, -1.0)
    return sigmoid(s * 2.5 + rng.normal(0, 1, n)), sigmoid(s * 2 + rng.normal(0, 1, n)), y


def synth_frame(n: int, split: str, rng: np.random.Generator, n_traps: int = 0, zero_shot: bool = True):
    a, b, y = synth_scores(n, rng)
    df = pd.DataFrame({"pA": a, "pB": b, "label": y, "split": split,
                       "neg_type": np.where(y == 1, "none", rng.choice(NEG_TYPES, n))})
    if zero_shot:
        df["pA_zs"] = sigmoid(np.log(a / (1 - a)) * 0.4 + rng.normal(0, 1, n))
        df["pB_zs"] = sigmoid(np.log(b / (1 - b)) * 0.4 + rng.normal(0, 1, n))
    if n_traps:
        # Translation traps: the English path sees "blue" either way, the Ukrainian path hesitates.
        traps = pd.DataFrame({"pA": sigmoid(rng.normal(-1, 1, n_traps)), "pB": sigmoid(rng.normal(3, 0.7, n_traps)),
                              "label": -1, "split": split, "neg_type": "translation_trap"})
        if zero_shot:
            traps["pA_zs"], traps["pB_zs"] = traps["pA"], traps["pB"]
        df = pd.concat([df, traps], ignore_index=True)
    return df


def selective_accuracy(pred, y, answered):
    return float(np.mean(pred[answered] == y[answered]))


# ---------------------------------------------------------------------------- features & thresholds
def test_make_features_columns():
    X = make_features([0.9, 0.2], [0.6, 0.2])
    np.testing.assert_allclose(X, [[0.9, 0.6, 0.3, 0.54], [0.2, 0.2, 0.0, 0.04]])
    with pytest.raises(ValueError):
        make_features([0.1, 0.2], [0.3])
    with pytest.raises(ValueError):
        make_features([np.nan], [0.3])


def test_best_threshold_separates_classes():
    scores = np.array([0.05, 0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    y = np.array([0, 0, 0, 0, 1, 1, 1])
    t = best_threshold(scores, y)
    assert 0.3 < t <= 0.7
    assert best_threshold([0.2, 0.4], [1, 1]) == 0.5  # one class only -> neutral threshold


def test_policy_validation():
    with pytest.raises(ValueError):
        Policy(threshold=0.7, tau_low=0.4, tau_high=0.6)
    with pytest.raises(ValueError):
        Policy(delta=-0.1)


# ---------------------------------------------------------------------------- default rule & verdicts
def test_default_model_rule():
    dm = DecisionModel.default()
    assert dm.mode == "default"
    assert dm.delta == pytest.approx(DEFAULT_DELTA) == dm.policy.delta
    np.testing.assert_allclose(dm.predict_proba([0.8, 0.1], [0.6, 0.3]), [0.7, 0.2])

    cases = {
        (0.9, 0.85): ("consistent", "confident"),
        (0.1, 0.05): ("inconsistent", "confident"),
        (0.95, 0.2): ("unsure", "disagreement"),
        (0.55, 0.48): ("unsure", "gray_zone"),
    }
    for (a, b), (verdict, reason) in cases.items():
        res = dm.decide(a, b)
        assert (res["verdict"], res["reason"]) == (verdict, reason), (a, b, res)
        assert res["verdict"] in VERDICTS
        assert res["verdict_uk"] == VERDICTS_UK[verdict]
        assert res["disagreement"] == pytest.approx(abs(a - b))
        assert CYRILLIC.search(res["reason_uk"])
    # Probabilities are shown as percentages and the gap in percentage points.
    reason = dm.decide(0.95, 0.2)["reason_uk"]
    assert "95 %" in reason and "75 п. п." in reason and "0,95" not in reason


def test_decide_batch_matches_decide():
    rng = np.random.default_rng(0)
    a, b, _ = synth_scores(300, rng)
    dm = DecisionModel.default()
    batch = dm.decide_batch(a, b)
    assert set(batch) >= {"verdict", "p_final", "disagreement", "reason"}
    for i in range(0, 300, 17):
        single = dm.decide(a[i], b[i])
        assert single["verdict"] == batch["verdict"][i]
        assert single["p_final"] == pytest.approx(batch["p_final"][i])


# ---------------------------------------------------------------------------- fusion
def test_logreg_fit_learns_and_ignores_traps():
    rng = np.random.default_rng(1)
    a, b, y = synth_easy(2000, rng)
    dm = DecisionModel().fit(a, b, y)
    assert dm.mode == "trained"
    p = dm.predict_proba(a, b)
    assert p.shape == (2000,) and np.all((p >= 0) & (p <= 1))
    from sklearn.metrics import roc_auc_score

    assert roc_auc_score(y, p) > 0.95
    assert set(dm.coefficients()) == {"p_a", "p_b", "disagreement", "p_a_x_p_b", "intercept"}

    # Rows labelled -1 (translation traps) must not influence the fit.
    with_traps = DecisionModel().fit(np.r_[a, [0.1, 0.9]], np.r_[b, [0.9, 0.1]], np.r_[y, [-1, -1]])
    np.testing.assert_allclose(with_traps.predict_proba(a[:50], b[:50]), p[:50])

    with pytest.raises(ValueError):
        DecisionModel().fit([0.2, 0.3], [0.4, 0.1], [1, 1])


def test_mlp_variant():
    rng = np.random.default_rng(2)
    a, b, y = synth_easy(1500, rng)
    dm = DecisionModel(variant="mlp").fit(a, b, y)
    p = dm.predict_proba(a, b)
    assert np.mean((p >= 0.5) == y) > 0.85
    assert dm.coefficients() is None
    with pytest.raises(ValueError):
        DecisionModel(variant="svm")


# ---------------------------------------------------------------------------- policy
@pytest.mark.parametrize("target", [0.7, 0.8, 0.9])
def test_choose_policy_respects_target_coverage(target):
    rng = np.random.default_rng(3)
    a, b, y = synth_scores(3000, rng)
    dm = DecisionModel().fit(a, b, y).choose_policy(a, b, y, target_coverage=target)
    pol = dm.policy
    assert pol.tau_low <= pol.threshold <= pol.tau_high
    answered = dm.decide_batch(a, b)["verdict"] != "unsure"
    assert answered.mean() >= target - 1e-9
    assert dm.policy_info["coverage"] == pytest.approx(answered.mean())
    assert dm.policy_info["selective_accuracy"] > dm.policy_info["accuracy_without_abstention"]


def test_choose_policy_max_risk():
    rng = np.random.default_rng(4)
    a, b, y = synth_scores(3000, rng)
    dm = DecisionModel().fit(a, b, y).choose_policy(a, b, y, max_risk=0.08)
    res = dm.decide_batch(a, b)
    answered = res["verdict"] != "unsure"
    pred = (res["verdict"] == "consistent").astype(int)
    assert 1 - selective_accuracy(pred, y, answered) <= 0.08 + 1e-9
    assert answered.mean() > 0.3
    assert dm.policy_info["objective"] == "max_coverage_at_risk"


def test_policy_without_disagreement_never_blames_paths():
    rng = np.random.default_rng(5)
    a, b, y = synth_scores(2000, rng)
    dm = DecisionModel().fit(a, b, y).choose_policy(a, b, y, use_disagreement=False)
    assert np.isinf(dm.policy.delta)
    assert not np.any(dm.decide_batch(a, b)["reason"] == "disagreement")


@pytest.mark.parametrize("fusion", ["default", "logreg"])
def test_disagreement_beats_confidence_at_matched_coverage(fusion):
    """Core claim: when path disagreement marks the errors, abstaining by it beats abstaining by
    the fused confidence at the same coverage (policy tuned on one sample, checked on another)."""
    rng = np.random.default_rng(6)
    a, b, y = synth_scores(4000, rng)
    at, bt, yt = synth_scores(4000, rng)
    dm = DecisionModel.default() if fusion == "default" else DecisionModel().fit(a, b, y)
    dm.choose_policy(a, b, y, target_coverage=0.8)
    assert np.isfinite(dm.policy.delta), "disagreement threshold should be used"
    assert dm.policy_info["unsure_by_disagreement"] > 0.05

    res = dm.decide_batch(at, bt)
    ans_full = res["verdict"] != "unsure"
    pred_full = (res["verdict"] == "consistent").astype(int)

    t = dm.policy.threshold
    # The maximum-probability baseline: abstain on the least probable predicted classes.
    cut = np.quantile(-predicted_confidence(dm.predict_proba(a, b), t), dm.policy_info["coverage"])
    p = res["p_final"]
    ans_conf = -predicted_confidence(p, t) <= cut
    pred_conf = (p >= t).astype(int)

    assert abs(ans_full.mean() - ans_conf.mean()) < 0.04
    acc_full = selective_accuracy(pred_full, yt, ans_full)
    acc_conf = selective_accuracy(pred_conf, yt, ans_conf)
    assert acc_full > acc_conf + 0.02, (acc_full, acc_conf)  # vs the maximum-probability baseline


def test_uncertainty_score_matches_verdicts():
    rng = np.random.default_rng(7)
    a, b, y = synth_scores(3000, rng)
    dm = DecisionModel().fit(a, b, y).choose_policy(a, b, y)
    at, bt, _ = synth_scores(2000, rng)
    u = dm.uncertainty_score(at, bt)
    unsure = dm.decide_batch(at, bt)["verdict"] == "unsure"
    assert np.mean((u > 1) == unsure) > 0.995
    # Default rule: pure gray-zone and pure disagreement cases.
    d = DecisionModel.default()
    assert d.uncertainty_score([0.52], [0.5])[0] > 1
    assert d.uncertainty_score([0.95], [0.9])[0] < 1


# ---------------------------------------------------------------------------- persistence
def test_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(8)
    a, b, y = synth_scores(1500, rng)
    dm = DecisionModel().fit(a, b, y).choose_policy(a, b, y)
    path = dm.save(tmp_path / "decision.joblib")
    loaded = DecisionModel.load(path)
    assert loaded.mode == "trained" and loaded.policy == dm.policy
    assert loaded.policy_info == dm.policy_info
    np.testing.assert_allclose(loaded.predict_proba(a, b), dm.predict_proba(a, b))
    assert list(loaded.decide_batch(a, b)["verdict"]) == list(dm.decide_batch(a, b)["verdict"])
    assert DecisionModel.load_or_default(tmp_path / "missing.joblib").mode == "default"
    assert "delta" in loaded.describe() and "coef_disagreement" in loaded.describe()


def test_fit_decision_model_uses_decision_split(tmp_path):
    rng = np.random.default_rng(9)
    df = pd.concat([synth_frame(1500, "decision", rng, n_traps=30), synth_frame(500, "test_multi30k", rng)],
                   ignore_index=True)
    dm = fit_decision_model(df, save_path=tmp_path / "d.joblib", target_coverage=0.85)
    assert (tmp_path / "d.joblib").exists()
    assert dm.policy_info["n"] == 1500  # only labelled rows of the decision split
    with pytest.raises(ValueError):
        fit_decision_model(df, split="val", save_path=None)


# ---------------------------------------------------------------------------- evaluation helpers
def test_risk_coverage_and_aurc():
    errors = np.array([0, 1, 0, 1])
    unc = np.array([0.1, 0.9, 0.2, 0.5])
    cov, risk = risk_coverage(errors, unc, np.zeros(4))
    np.testing.assert_allclose(cov, [0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(risk, [0, 0, 1 / 3, 1 / 2])
    assert oracle_aurc(errors) == pytest.approx(risk.mean())  # this ordering is already optimal
    # Ties in uncertainty are broken by the larger margin first.
    _, risk_t = risk_coverage(np.array([1, 0]), np.array([0.0, 0.0]), np.array([0.1, 0.4]))
    np.testing.assert_allclose(risk_t, [0, 0.5])


def test_bootstrap_aurc_reference_row():
    rng = np.random.default_rng(10)
    n = 400
    y = rng.integers(0, 2, n)
    good = {"forced": y.copy(), "uncertainty": rng.random(n), "margin": np.zeros(n), "answered": np.ones(n, bool)}
    good["forced"][:40] = 1 - y[:40]
    good["uncertainty"][:40] += 1.0  # errors are the most uncertain -> low AURC
    bad = {**good, "uncertainty": rng.random(n)}
    table = bootstrap_aurc({"full": good, "base": bad}, y, n_boot=100).set_index("variant")
    assert table.loc["full", "diff_aurc"] == 0 and table.loc["full", "reference"] == "full"
    assert table.loc["base", "diff_aurc_ci_low"] > 0
    assert table.loc["base", "share_ref_better"] == 1.0
    # Arbitrary pairs: the reversed comparison flips the sign.
    pair = bootstrap_aurc({"full": good, "base": bad}, y, n_boot=100, comparisons=[("full", "base")])
    assert len(pair) == 1 and pair["diff_aurc_ci_high"].iloc[0] < 0


# ---------------------------------------------------------------------------- full evaluation
@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    rng = np.random.default_rng(11)
    df = pd.concat([synth_frame(2500, "decision", rng, n_traps=60),
                    synth_frame(2500, "test_multi30k", rng, n_traps=60),
                    synth_frame(800, "test_xm3600", rng, n_traps=20)], ignore_index=True)
    epochs = np.arange(1, 4)
    for key in ("A", "B"):
        pd.DataFrame({"epoch": epochs, "train_loss": [0.6, 0.4, 0.3], "val_loss": [0.5, 0.42, 0.4],
                      "val_acc": [0.75, 0.8, 0.82], "val_auc": [0.82, 0.87, 0.89], "seconds": 10.0}
                     ).to_csv(out / f"train_log_{key}.csv", index=False)
    dm = fit_decision_model(df, save_path=None)
    res = evaluate_all(df, dm, results_dir=out, figures_dir=out / "figures", n_boot=60)
    return out, res


def test_evaluate_all_writes_tables_figures_and_summary(evaluated):
    out, res = evaluated
    for name in ("main", "rc_points", "per_negtype", "traps", "disagreement", "bootstrap", "policy"):
        assert (out / f"metrics_{name}.csv").stat().st_size > 0
    expected_figs = {"train_loss", "train_val_acc_auc", "roc_test_multi30k", "roc_test_xm3600",
                     "risk_coverage_test_multi30k", "risk_coverage_test_xm3600", "confusion_test_multi30k",
                     "by_negtype_test_multi30k", "disagreement_test_multi30k"}
    assert expected_figs <= {p.stem for p in (out / "figures").glob("*.png")}
    summary = (out / "summary.md").read_text(encoding="utf-8")
    for heading in ("# Результати експериментів", "## Основні результати", "## Пастки перекладу",
                    "## Висновки", "figures/risk_coverage_test_multi30k.png", "Чистий тест сигналу розбіжності"):
        assert heading in summary


def test_evaluate_all_variants_and_metrics(evaluated):
    _, res = evaluated
    main = res["main"]
    m = main[main["split"] == "test_multi30k"].set_index("variant")
    assert {"zs_A", "zs_B", "path_A", "path_B", "fusion", "full", "base_conf", "base_dis", "msp_A", "msp_B",
            "base_avg"} <= set(m.index)
    # Both fusion feature sets are reported explicitly, whichever one the method selected.
    assert {"fusion_2f", "full_2f", "base_conf_2f", "fusion_4f", "full_4f", "base_conf_4f"} <= set(m.index)
    boot = res["bootstrap"]
    pairs = set(zip(boot["variant"], boot["reference"]))
    assert {("base_conf_2f", "full_2f"), ("base_conf_4f", "full_4f"), ("base_conf", "full")} <= pairs
    assert (m.loc[["zs_A", "path_A", "fusion"], "coverage"] == 1).all()
    assert m[["accuracy", "f1", "roc_auc", "coverage", "selective_accuracy"]].notna().all().all()
    assert np.isnan(m.loc["fusion", "aurc"]) and np.isfinite(m.loc["full", "aurc"])
    # Baselines are matched to the method's coverage (tuned on the decision split).
    for k in ("base_conf", "base_dis", "msp_A", "msp_B"):
        assert abs(m.loc[k, "coverage"] - m.loc["full", "coverage"]) < 0.05
    # Disagreement is informative in this data, so the method must beat the confidence baselines.
    assert m.loc["full", "aurc"] < m.loc["base_conf", "aurc"]
    assert m.loc["full", "selective_accuracy"] > m.loc["base_conf", "selective_accuracy"]
    assert m.loc["full", "selective_accuracy"] > m.loc["fusion", "accuracy"]

    rc = res["rc_points"]
    assert set(rc["coverage"]) == {0.5, 0.6, 0.7, 0.8, 0.9, 1.0}
    full_at_1 = rc[(rc["split"] == "test_multi30k") & (rc["variant"] == "full") & (rc["coverage"] == 1.0)]
    assert full_at_1["selective_accuracy"].iloc[0] == pytest.approx(m.loc["fusion", "accuracy"])


def test_evaluate_all_negtypes_traps_and_disagreement(evaluated):
    _, res = evaluated
    nt = res["per_negtype"]
    assert set(NEG_TYPES + ["none"]) <= set(nt["neg_type"])
    assert "translation_trap" not in set(nt["neg_type"])  # traps have no correct answer
    traps = res["traps"].set_index(["group", "split", "variant"])
    full = traps.loc[("translation_trap", "all_test", "full")]
    assert full["n"] == 80
    assert full[["share_consistent", "share_inconsistent", "share_unsure"]].sum() == pytest.approx(1.0)
    assert full["share_unsure"] > 0.5  # traps disagree strongly -> mostly "unsure"
    assert full["share_unsure"] > traps.loc[("translation_trap", "all_test", "base_conf"), "share_unsure"]
    assert traps.loc[("translation_trap", "all_test", "fusion"), "share_unsure"] == 0
    # Correct captions of the same splits are reported as the reference "unsure" rate.
    assert traps.loc[("none", "all_test", "full"), "share_unsure"] < full["share_unsure"]
    dis = res["disagreement"].set_index(["split", "group"])
    assert dis.loc[("test_multi30k", "fusion_wrong"), "mean_disagreement"] > \
        dis.loc[("test_multi30k", "fusion_correct"), "mean_disagreement"]


def test_evaluate_all_minimal_input(tmp_path):
    """No zero-shot columns, traps, decision split or train logs: still produces a report."""
    rng = np.random.default_rng(12)
    df = synth_frame(600, "test_multi30k", rng, zero_shot=False)
    res = evaluate_all(df, DecisionModel.default(), results_dir=tmp_path, figures_dir=tmp_path / "fig", n_boot=0)
    keys = set(res["main"]["variant"])
    assert "zs_A" not in keys and "full" in keys
    assert res["traps"].empty and res["bootstrap"].empty
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "Калібрувальної вибірки немає" in summary
    assert not (tmp_path / "fig" / "train_loss.png").exists()
    with pytest.raises(ValueError):
        evaluate_all(df.drop(columns=["pB"]), DecisionModel.default(), results_dir=tmp_path, figures_dir=tmp_path)


def test_summarize_seeds_requires_agreement_of_all_seeds(tmp_path):
    def run(diff, low, high, aurc):
        main = pd.DataFrame({"split": "test_multi30k", "variant": ["full", "base_conf"], "accuracy": 0.8,
                             "roc_auc": 0.85, "coverage": 0.8, "selective_accuracy": 0.85, "aurc": [aurc, aurc + diff]})
        boot = pd.DataFrame({"split": "test_multi30k", "variant": ["base_conf"], "reference": ["full"],
                             "diff_aurc": [diff], "diff_aurc_ci_low": [low], "diff_aurc_ci_high": [high]})
        return {"main": main, "bootstrap": boot}

    lines = summarize_seeds({42: run(0.01, 0.002, 0.02, 0.15), 43: run(0.012, 0.004, 0.02, 0.14)}, tmp_path)
    tests = pd.read_csv(tmp_path / "metrics_seed_tests.csv")
    assert bool(tests["significant_all_seeds"].iloc[0]) and tests["better"].iloc[0] == "reference"
    agg = pd.read_csv(tmp_path / "metrics_seeds.csv").set_index("variant")
    assert agg.loc["full", "aurc_mean"] == pytest.approx(0.145) and agg.loc["full", "n_seeds"] == 2
    assert any("значуща" in line for line in lines)

    summarize_seeds({42: run(0.01, 0.002, 0.02, 0.15), 43: run(-0.003, -0.01, 0.004, 0.14)}, tmp_path)
    tests = pd.read_csv(tmp_path / "metrics_seed_tests.csv")
    assert not tests["significant_all_seeds"].iloc[0] and tests["better"].iloc[0] == "mixed"


def test_feature_set_selection_and_persistence(tmp_path):
    rng = np.random.default_rng(13)
    df = synth_frame(1500, "decision", rng)
    dm = fit_decision_model(df, save_path=tmp_path / "d.joblib")
    assert dm.features in ("full", "probs") and set(dm.feature_info["cv_aurc"]) == {"full", "probs"}
    loaded = DecisionModel.load(tmp_path / "d.joblib")
    assert loaded.features == dm.features and loaded.feature_info == dm.feature_info
    two = fit_decision_model(df, save_path=None, features="probs")
    assert two.features == "probs" and set(two.coefficients()) == {"p_a", "p_b", "intercept"}
    assert make_features([0.2], [0.6], "probs").shape == (1, 2)
