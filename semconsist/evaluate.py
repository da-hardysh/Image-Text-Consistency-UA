"""Evaluation of all method variants and baselines: CSV tables, figures and a Ukrainian summary.

Input: the pairs DataFrame with path probabilities
    pA, pB          - trained paths A and B (required)
    pA_zs, pB_zs    - zero-shot paths (optional; the zero-shot variants are skipped without them)
    label           - 1 consistent / 0 inconsistent / -1 translation trap (ambiguous)
    neg_type, split - as produced by semconsist.data.build

Thresholds of single-path variants and the abstention level of every baseline are tuned on
the ``decision`` split, so test splits stay untouched. Every confidence baseline ranks the verdicts by the
probability of the predicted class (p if p >= threshold else 1 - p, ``decision.predicted_confidence``), the
standard maximum-probability baseline of selective prediction. Baselines that abstain are matched to
the coverage the full method reaches on the decision split, which makes selective accuracy
directly comparable; AURC compares the whole risk-coverage curves. Besides the method itself
(fusion features chosen on the decision split), both feature sets of ``decision.FEATURE_SETS`` are
reported explicitly ("*_2f", "*_4f"), so every training seed has the same variants; "full_2f" vs
"base_conf_2f" tests the disagreement signal with a fusion that does not see |pA - pB| itself.

Every abstention rule of ``decision.CANDIDATE_UNCERTAINTY`` ("unc_*" variants: hard veto, soft
uncertainty, learned error predictor) is also fitted on the decision split with the method's fusion and
compared with the confidence-only baseline on each test split (metrics_uncertainty.csv: AURC, selective
accuracy at 80 % / 90 % coverage and the error-detection ROC-AUC, all with paired bootstrap CIs);
metrics_signals.csv shows how well each uncertainty signal separates the fusion's errors from its
correct answers, overall and within bins of equal confidence.

CLI: python -m semconsist.evaluate --scores <scored pairs .parquet> [--fit-decision]
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

from semconsist.config import (FIGURES, LABEL_CONSISTENT, LABEL_INCONSISTENT, PATH_B_BACKBONE, PATH_B_BACKBONE_UK,
                               RESULTS, SEED, VERDICTS_UK)
from semconsist.decision import (CANDIDATE_UNCERTAINTY, DECISION_PATH, FEATURE_SETS, UNCERTAINTY_UK, DecisionModel,
                                 best_threshold, calibrated_disagreement, fit_decision_model, fit_path_calibration,
                                 predicted_confidence, uncertainty_inputs)
from semconsist.data.build import TRAP_KINDS_UK, trap_kind  # noqa: F401  (trap_kind is re-exported)
from semconsist.features import extra_from_frame

log = logging.getLogger(__name__)

CALIB_SPLIT = "decision"
MAIN_SPLIT = "test_multi30k"
TRAP_LABEL = -1
TRAP_TYPE = "translation_trap"      # the distinction disappears in the English translation
VISIBLE_TRAP_TYPE = "trap_visible"  # the translator keeps the two words apart
FEATURE_SUFFIX = {"full": "4f", "probs": "2f"}
FEATURE_SET_UK = {"full": "pA, pB, |pA − pB|, pA·pB", "probs": "pA, pB"}
COVERAGE_LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
BOOT_COVERAGES = (0.8, 0.9)
LABELS = (LABEL_CONSISTENT, LABEL_INCONSISTENT)
REASONS_UK = {"disagreement": "розбіжність шляхів", "gray_zone": "низька сукупна впевненість",
              "translation": "непевний переклад"}

SPLIT_UK = {
    "train": "навчальна вибірка (train)",
    "val": "валідаційна вибірка (val)",
    "decision": "калібрувальна вибірка (decision)",
    "test_multi30k": "Multi30K, тест 2016 (Flickr)",
    "test_multi30k_2017": "Multi30K, тест 2017 (Flickr)",
    "test_multi30k_2018": "Multi30K, тест 2018 (Flickr)",
    "test_xm3600": "Crossmodal-3600 (українські описи)",
    "all_test": "усі тестові вибірки разом",
}
NEG_TYPE_UK = {
    "none": "правильний опис",
    "other_image": "опис іншого зображення",
    "color": "заміна кольору",
    "number": "заміна кількості",
    "object": "заміна об'єкта",
    "action": "заміна дії",
    "role_swap": "обмін ролями",
    "translation_trap": "пастка перекладу",
    "trap_visible": "пастка, розрізнення якої видно в перекладі",
}
VARIANT_NAMES_UK = {
    "zs_A": "Шлях A без донавчання (zero-shot)",
    "zs_B": "Шлях B без донавчання (zero-shot)",
    "path_A": "Шлях A після донавчання",
    "path_B": "Шлях B після донавчання",
    "fusion": "A + B без відмов",
    "full": "Метод: A + B і вибране правило «Не впевнений»",
    "base_conf": "Базовий: A + B, відмова за сукупною впевненістю",
    "base_dis": "Абляція: A + B, відмова лише за розбіжністю",
    "msp_A": "Базовий: шлях A, відмова за його впевненістю",
    "msp_B": "Базовий: шлях B, відмова за його впевненістю",
    "base_avg": "Базовий: середнє (pA + pB) / 2, відмова за впевненістю",
    "fusion_2f": "A + B на ознаках pA, pB, без відмов",
    "fusion_4f": "A + B на чотирьох ознаках, без відмов",
    "full_2f": "Метод на ознаках pA, pB",
    "full_4f": "Метод на чотирьох ознаках",
    "base_conf_2f": "Базовий: A + B на ознаках pA, pB, відмова за впевненістю",
    "base_conf_4f": "Базовий: A + B на чотирьох ознаках, відмова за впевненістю",
}


def unc_key(spec: str) -> str:
    """Variant key of an abstention rule ("soft:dis_logit" -> "unc_soft_dis_logit")."""
    return "unc_" + spec.replace(":", "_").replace("+", "_")


VARIANT_NAMES_UK.update({unc_key(spec): f"Відмова — {name}" for spec, name in UNCERTAINTY_UK.items()})


def path_b_name(backbone: str | None = None) -> str:
    """Display name of the Path B network ("CLIP" / "SigLIP 2")."""
    backbone = backbone or PATH_B_BACKBONE
    return PATH_B_BACKBONE_UK.get(backbone, backbone)
MT_SPLIT_UK = {
    "test_2016_flickr": "Multi30K-uk, тест 2016",
    "test_2017_flickr": "Multi30K-uk, тест 2017",
    "test_2018_flickr": "Multi30K-uk, тест 2018",
}

# Chart palette (validated for colour-vision deficiencies; entity colours are fixed across figures).
C_FUSION, C_CONF, C_DIS, C_A, C_B = "#2a78d6", "#eb6834", "#52514e", "#1baf7a", "#4a3aa7"
C_ERR, C_OK = "#e34948", "#898781"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SEQ_BLUES = LinearSegmentedColormap.from_list("seq_blue", ["#f5f9fe", "#cde2fb", "#86b6ef", "#2a78d6", "#104281"])

STYLE = {
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2,
    "lines.solid_capstyle": "round", "lines.dash_capstyle": "round", "font.size": 10,
    "font.family": "DejaVu Sans", "savefig.dpi": 160, "savefig.bbox": "tight",
}


# ---------------------------------------------------------------------------- variants
@dataclass
class Variant:
    key: str
    name_uk: str
    score: Callable[[pd.DataFrame], np.ndarray]   # P(consistent)
    threshold: float
    color: str
    linestyle: str = "-"
    uncertainty: Callable[[pd.DataFrame], np.ndarray] | None = None  # higher = abstain earlier
    cut: float = np.inf                                              # answered iff uncertainty <= cut
    verdicts: Callable[[pd.DataFrame], np.ndarray] | None = None     # explicit verdicts (full method)
    plot: bool = True                                                # drawn in ROC / risk-coverage figures
    model: DecisionModel | None = None                               # decision model of a "full" / "unc_*" variant

    def reasons(self, df: pd.DataFrame) -> np.ndarray | None:
        """Why the model abstained (decision.decide_batch reasons), for variants with a decision model."""
        if self.model is None:
            return None
        return self.model.decide_batch(df["pA"], df["pB"], extra_from_frame(df))["reason"]

    @property
    def selective(self) -> bool:
        return self.uncertainty is not None

    def run(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        s = np.asarray(self.score(df), dtype=float)
        forced = (s >= self.threshold).astype(int)
        out = {"score": s, "forced": forced, "pred": forced, "answered": np.ones(len(df), bool),
               "margin": predicted_confidence(s, self.threshold), "uncertainty": None}
        if self.selective:
            out["uncertainty"] = np.asarray(self.uncertainty(df), dtype=float)
            out["answered"] = out["uncertainty"] <= self.cut
        if self.verdicts is not None:
            v = np.asarray(self.verdicts(df))
            out["answered"] = v != "unsure"
            out["pred"] = np.where(out["answered"], (v == "consistent").astype(int), forced)
        return out


def _col(name: str) -> Callable[[pd.DataFrame], np.ndarray]:
    return lambda d: d[name].to_numpy(float)


def _calibrated(decision: DecisionModel, calib: pd.DataFrame, features: str, uncertainty: str) -> DecisionModel:
    """A decision model fitted and tuned on ``calib`` like ``decision``, with another feature set / rule."""
    info = decision.policy_info
    model = DecisionModel(variant=decision.variant, features=features, seed=decision.seed, uncertainty=uncertainty)
    model.fit(calib["pA"], calib["pB"], calib["label"])
    return model.calibrate(calib["pA"], calib["pB"], calib["label"], extra_from_frame(calib),
                           max_risk=info.get("max_risk"), target_coverage=info.get("target_coverage") or 0.8)


def _can_refit(decision: DecisionModel, calib: pd.DataFrame) -> bool:
    return decision.mode == "trained" and calib["label"].nunique() == 2 and len(calib) >= 20


def _models_by_feature_set(decision: DecisionModel, calib: pd.DataFrame) -> dict[str, DecisionModel]:
    """A decision model per fusion feature set, fitted and tuned on ``calib`` like ``decision`` (reused for its own set)."""
    if not _can_refit(decision, calib):
        return {}
    return {fs: decision if fs == decision.features else _calibrated(decision, calib, fs, decision.uncertainty)
            for fs in FEATURE_SETS}


def _models_by_rule(decision: DecisionModel, calib: pd.DataFrame) -> dict[str, DecisionModel]:
    """A decision model per candidate abstention rule, with the fusion feature set of ``decision``."""
    if not _can_refit(decision, calib):
        return {}
    return {spec: decision if spec == decision.uncertainty else _calibrated(decision, calib, decision.features, spec)
            for spec in CANDIDATE_UNCERTAINTY if spec != "confidence"}


def build_variants(decision: DecisionModel, calib: pd.DataFrame, has_zero_shot: dict[str, bool]) -> list[Variant]:
    """All compared variants; thresholds and abstention cut-offs are tuned on ``calib``."""
    y_cal = calib["label"].to_numpy()
    name = VARIANT_NAMES_UK.__getitem__

    def tuned(fn: Callable) -> float:
        return best_threshold(fn(calib), y_cal) if len(calib) else 0.5

    def fused_by(model: DecisionModel) -> Callable:
        return lambda d: model.predict_proba(d["pA"], d["pB"])

    fused = fused_by(decision)
    t = decision.policy.threshold
    variants: list[Variant] = []
    for col, key, color in (("pA_zs", "zs_A", C_A), ("pB_zs", "zs_B", C_B)):
        if has_zero_shot.get(col):
            variants.append(Variant(key, name(key), _col(col), tuned(_col(col)), color, ":"))
    t_a, t_b = tuned(_col("pA")), tuned(_col("pB"))
    variants += [
        Variant("path_A", name("path_A"), _col("pA"), t_a, C_A),
        Variant("path_B", name("path_B"), _col("pB"), t_b, C_B),
        Variant("fusion", name("fusion"), fused, t, C_FUSION),
    ]

    def full_variant(key: str, model: DecisionModel, plot: bool = True) -> Variant:
        label = name(key)
        if key in ("full", "full_2f", "full_4f"):  # name the abstention rule the method actually uses
            label = label.split(":")[0].replace(" і вибране правило «Не впевнений»", "") + \
                f" (правило «Не впевнений»: {UNCERTAINTY_UK.get(model.uncertainty, model.uncertainty)})"
        return Variant(key, label, fused_by(model), model.policy.threshold, C_FUSION, plot=plot, model=model,
                       uncertainty=lambda d: model.uncertainty_score(d["pA"], d["pB"], extra_from_frame(d)),
                       verdicts=lambda d: model.decide_batch(d["pA"], d["pB"], extra_from_frame(d))["verdict"])

    full = full_variant("full", decision)
    target = float(full.run(calib)["answered"].mean()) if len(calib) else 0.8

    def matched(fn: Callable) -> float:
        if not len(calib) or target >= 1.0:
            return np.inf
        return float(np.quantile(fn(calib), target))

    def conf(score: Callable, thr: float) -> Callable:
        # Maximum-probability baseline: abstain on the verdicts whose predicted class is least probable.
        return lambda d: -predicted_confidence(score(d), thr)

    def dis_unc(d):
        return np.abs(d["pA"].to_numpy(float) - d["pB"].to_numpy(float))

    def avg(d):
        return (d["pA"].to_numpy(float) + d["pB"].to_numpy(float)) / 2

    t_avg = tuned(avg)
    variants += [
        full,
        Variant("base_conf", name("base_conf"), fused, t, C_CONF,
                uncertainty=conf(fused, t), cut=matched(conf(fused, t))),
        Variant("base_dis", name("base_dis"), fused, t, C_DIS, ":",
                uncertainty=dis_unc, cut=matched(dis_unc)),
        Variant("msp_A", name("msp_A"), _col("pA"), t_a, C_A, "--",
                uncertainty=conf(_col("pA"), t_a), cut=matched(conf(_col("pA"), t_a))),
        Variant("msp_B", name("msp_B"), _col("pB"), t_b, C_B, "--",
                uncertainty=conf(_col("pB"), t_b), cut=matched(conf(_col("pB"), t_b))),
        Variant("base_avg", name("base_avg"), avg, t_avg, C_DIS, "-.",
                uncertainty=conf(avg, t_avg), cut=matched(conf(avg, t_avg))),
    ]

    for fs, model in _models_by_feature_set(decision, calib).items():
        sfx = FEATURE_SUFFIX[fs]
        fs_fused, t_fs = fused_by(model), model.policy.threshold
        variants += [
            Variant(f"fusion_{sfx}", name(f"fusion_{sfx}"), fs_fused, t_fs, C_FUSION, "--", plot=False),
            full_variant(f"full_{sfx}", model, plot=False),
            Variant(f"base_conf_{sfx}", name(f"base_conf_{sfx}"), fs_fused, t_fs, C_CONF, "--", plot=False,
                    uncertainty=conf(fs_fused, t_fs), cut=matched(conf(fs_fused, t_fs))),
        ]
    for spec, model in _models_by_rule(decision, calib).items():
        variants.append(full_variant(unc_key(spec), model, plot=False))
    return variants


def uncertainty_comparisons(keys: set[str]) -> list[tuple[str, str]]:
    """(confidence baseline, rule) pairs of the abstention-rule comparison (same fusion in both)."""
    rules = ["full"] + [unc_key(s) for s in CANDIDATE_UNCERTAINTY if s != "confidence"]
    pairs = [("base_conf", k) for k in rules if {k, "base_conf"} <= keys]
    # The contribution of each signal to the learned error predictor: the same model with and without it.
    pairs += [p for p in CLEAN_RULE_PAIRS if set(p) <= keys]
    return pairs


CLEAN_RULE_PAIRS = (("unc_learned_conf", "unc_learned_conf_dis"), ("unc_learned_conf", "unc_learned_conf_mt"),
                    ("unc_learned_conf_mt", "unc_learned_conf_dis_mt"))


def same_fusion_pairs(keys: set[str]) -> list[tuple[str, str]]:
    """(confidence baseline, method) pairs that share one fusion, so they differ only by the disagreement rule."""
    pairs = [(f"base_conf_{sfx}", f"full_{sfx}") for sfx in FEATURE_SUFFIX.values()]
    return [p for p in pairs if set(p) <= keys]


def clean_comparison(keys: set[str]) -> tuple[str, str] | None:
    """(baseline, method) whose fusion uses only pA and pB: the clean test of the disagreement signal."""
    pair = ("base_conf_2f", "full_2f")
    return pair if set(pair) <= keys else None


# ---------------------------------------------------------------------------- metrics
def risk_coverage(errors: np.ndarray, uncertainty: np.ndarray, margin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coverage k/n and selective risk of the k most certain samples (ties -> larger margin first)."""
    order = np.lexsort((-margin, uncertainty))
    e = errors[order].astype(float)
    k = np.arange(1, e.size + 1)
    return k / e.size, np.cumsum(e) / k


def oracle_aurc(errors: np.ndarray) -> float:
    n, n_err = errors.size, int(errors.sum())
    k = np.arange(1, n + 1)
    return float(np.mean(np.maximum(0, k - (n - n_err)) / k))


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def _safe_f1(y: np.ndarray, p: np.ndarray, average: str = "binary") -> float:
    if y.size == 0:
        return np.nan
    return float(f1_score(y, p, average=average, labels=[0, 1], zero_division=0))


def variant_metrics(v: Variant, out: dict[str, np.ndarray], y: np.ndarray) -> dict[str, Any]:
    forced, ans, pred = out["forced"], out["answered"], out["pred"]
    n_ans = int(ans.sum())
    row = {
        "variant": v.key, "name_uk": v.name_uk, "n": int(y.size),
        "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
        "threshold": v.threshold,
        "accuracy": float(np.mean(forced == y)) if y.size else np.nan,
        "f1": _safe_f1(y, forced), "f1_macro": _safe_f1(y, forced, "macro"),
        "roc_auc": _safe_auc(y, out["score"]),
        "coverage": n_ans / y.size if y.size else np.nan, "n_answered": n_ans,
        "selective_accuracy": float(np.mean(pred[ans] == y[ans])) if n_ans else np.nan,
        "selective_f1": _safe_f1(y[ans], pred[ans]),
        "aurc": np.nan, "e_aurc": np.nan,
    }
    row["selective_risk"] = 1.0 - row["selective_accuracy"]
    if v.selective and y.size:
        errors = (forced != y)
        _, risk = risk_coverage(errors, out["uncertainty"], out["margin"])
        row["aurc"] = float(risk.mean())
        row["e_aurc"] = row["aurc"] - oracle_aurc(errors)
    return row


def bootstrap_aurc(outs: dict[str, dict], y: np.ndarray, ref: str = "full", n_boot: int = 1000,
                   seed: int = SEED, comparisons: list[tuple[str, str]] | None = None) -> pd.DataFrame:
    """Paired bootstrap of AURC for pairs (variant, reference); default: every selective variant vs ``ref``.

    Each row also compares the selective risk at the coverage the reference reaches on this split.
    ``diff_*`` = variant minus reference, so a positive difference means the reference is better.
    """
    rng = np.random.default_rng(seed)
    n = y.size
    keys = [k for k, o in outs.items() if o["uncertainty"] is not None]
    if comparisons is None:
        comparisons = [(k, ref) for k in keys]
    comparisons = [(k, r) for k, r in comparisons if k in keys and r in keys]
    if not comparisons or n < 10 or n_boot <= 0:
        return pd.DataFrame()
    used = sorted({k for pair in comparisons for k in pair})
    refs = sorted({r for _, r in comparisons})
    ranks, errs = {}, {}
    for k in used:
        o = outs[k]
        order = np.lexsort((-o["margin"], o["uncertainty"]))
        r = np.empty(n, dtype=np.int64)
        r[order] = np.arange(n)
        ranks[k], errs[k] = r, (o["forced"] != y).astype(float)
    k_ref = {r: max(1, int(round(outs[r]["answered"].mean() * n))) for r in refs}
    aurc = {k: np.empty(n_boot) for k in used}
    risk_at = {(k, r): np.empty(n_boot) for k in used for r in refs}
    steps = np.arange(1, n + 1)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        for k in used:
            e = errs[k][idx][np.argsort(ranks[k][idx], kind="stable")]
            risk = np.cumsum(e) / steps
            aurc[k][b] = risk.mean()
            for r in refs:
                risk_at[(k, r)][b] = risk[k_ref[r] - 1]
    rows = []
    for k, r in comparisons:
        diff = aurc[k] - aurc[r]
        diff_risk = risk_at[(k, r)] - risk_at[(r, r)]
        rows.append({
            "variant": k, "reference": r, "aurc_mean": aurc[k].mean(),
            "aurc_ci_low": np.quantile(aurc[k], 0.025), "aurc_ci_high": np.quantile(aurc[k], 0.975),
            "diff_aurc": diff.mean(),
            "diff_aurc_ci_low": np.quantile(diff, 0.025), "diff_aurc_ci_high": np.quantile(diff, 0.975),
            "share_ref_better": float(np.mean(diff > 0)),
            "coverage_ref": k_ref[r] / n,
            "diff_risk_at_cov": diff_risk.mean(),
            "diff_risk_ci_low": np.quantile(diff_risk, 0.025), "diff_risk_ci_high": np.quantile(diff_risk, 0.975),
            "n_boot": n_boot,
        })
    return pd.DataFrame(rows)


def _dense_rank(values: np.ndarray) -> np.ndarray:
    return np.unique(values, return_inverse=True)[1]


def _auroc_from_dense(dense: np.ndarray, positive: np.ndarray, n_groups: int) -> float:
    """ROC-AUC of a score given as dense ranks (ties count 1/2) for the binary target ``positive``."""
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    neg_counts = np.bincount(dense[~positive], minlength=n_groups)
    below = np.cumsum(neg_counts) - neg_counts
    pos = dense[positive]
    return float((below[pos] + 0.5 * neg_counts[pos]).sum() / (n_pos * n_neg))


def auroc(score: Any, positive: Any) -> float:
    """ROC-AUC of ``score`` for a boolean target (rank based, ties count 1/2; NaN with one class)."""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    dense = _dense_rank(score)
    return _auroc_from_dense(dense, positive, int(dense.max()) + 1 if dense.size else 0)


def conditional_auroc(signal: Any, errors: Any, margin: Any, n_bins: int = 10) -> float:
    """ROC-AUC of ``signal`` for the errors within bins of equal confidence (``margin`` deciles).

    Averaged over bins with weights n_err * n_ok. 0.5 = no information beyond the confidence itself.
    """
    signal, errors, margin = np.asarray(signal, float), np.asarray(errors, bool), np.asarray(margin, float)
    edges = np.unique(np.quantile(margin, np.linspace(0, 1, n_bins + 1)))
    bins = np.clip(np.searchsorted(edges, margin, side="right") - 1, 0, max(len(edges) - 2, 0))
    num = den = 0.0
    for k in np.unique(bins):
        m = bins == k
        w = float(errors[m].sum() * (~errors[m]).sum())
        if w > 0:
            num += w * auroc(signal[m], errors[m])
            den += w
    return num / den if den else np.nan


def bootstrap_selective(outs: dict[str, dict], y: np.ndarray, comparisons: list[tuple[str, str]],
                        coverages: tuple[float, ...] = BOOT_COVERAGES, n_boot: int = 1000,
                        seed: int = SEED) -> pd.DataFrame:
    """Paired bootstrap of selective-prediction metrics for (baseline, method) pairs.

    For both variants: AURC, selective accuracy at each fixed coverage and the error-detection ROC-AUC of
    the uncertainty (how well it ranks the forced decision's errors above its correct answers). Point
    estimates are on the full split; ``*_low`` / ``*_high`` are 95 % percentile intervals, and the
    ``diff_*`` columns are method minus baseline (for AURC lower is better, for the others higher).
    """
    keys = sorted({k for pair in comparisons for k in pair if k in outs and outs[k]["uncertainty"] is not None})
    comparisons = [(r, k) for r, k in comparisons if r in keys and k in keys]
    n = y.size
    if not comparisons or n < 10:
        return pd.DataFrame()
    rank, err, dense = {}, {}, {}
    for k in keys:
        o = outs[k]
        order = np.lexsort((-o["margin"], o["uncertainty"]))
        r = np.empty(n, dtype=np.int64)
        r[order] = np.arange(n)
        rank[k], err[k] = r, (o["forced"] != y)
        dense[k] = r  # position in the answering order: higher = more uncertain (ties broken by the margin)
    ks = [max(1, int(np.ceil(c * n - 1e-9))) for c in coverages]
    steps = np.arange(1, n + 1)

    def metrics(k: str, idx: np.ndarray | None) -> np.ndarray:
        r, e, d = (rank[k], err[k], dense[k]) if idx is None else (rank[k][idx], err[k][idx], dense[k][idx])
        risk = np.cumsum(e[np.argsort(r, kind="stable")]) / steps
        return np.array([risk.mean(), *(1.0 - risk[kk - 1] for kk in ks), _auroc_from_dense(d, e, n)])

    point = {k: metrics(k, None) for k in keys}
    rng = np.random.default_rng(seed)
    boot = {k: np.empty((max(n_boot, 0), 2 + len(ks))) for k in keys}
    for b in range(max(n_boot, 0)):
        idx = rng.integers(0, n, n)
        for k in keys:
            boot[k][b] = metrics(k, idx)
    names = ["aurc", *(f"selacc_{int(round(100 * c))}" for c in coverages), "err_auroc"]
    rows = []
    for ref, k in comparisons:
        row = {"variant": k, "reference": ref, "n": n, "n_boot": n_boot}
        for j, name in enumerate(names):
            row[name] = point[k][j]
            row[f"{name}_ref"] = point[ref][j]
            row[f"diff_{name}"] = point[k][j] - point[ref][j]
            if n_boot > 0:
                d = boot[k][:, j] - boot[ref][:, j]
                row[f"{name}_low"], row[f"{name}_high"] = np.nanquantile(boot[k][:, j], [0.025, 0.975])
                row[f"{name}_ref_low"], row[f"{name}_ref_high"] = np.nanquantile(boot[ref][:, j], [0.025, 0.975])
                row[f"diff_{name}_low"], row[f"diff_{name}_high"] = np.nanquantile(d, [0.025, 0.975])
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_roc_auc(y: np.ndarray, scores: dict[str, np.ndarray], n_boot: int = 1000, seed: int = SEED) -> pd.DataFrame:
    """ROC-AUC of each score for the label "consistent" with a 95 % bootstrap interval."""
    rng = np.random.default_rng(seed)
    pos = y == LABEL_CONSISTENT
    dense = {k: _dense_rank(np.asarray(v, float)) for k, v in scores.items()}
    rows = []
    for k, d in dense.items():
        g = int(d.max()) + 1
        vals = [_auroc_from_dense(d[idx], pos[idx], g) for idx in (rng.integers(0, y.size, y.size)
                                                                   for _ in range(max(n_boot, 0)))]
        low, high = np.nanquantile(vals, [0.025, 0.975]) if vals else (np.nan, np.nan)
        rows.append({"variant": k, "roc_auc": _auroc_from_dense(d, pos, g), "roc_auc_low": low, "roc_auc_high": high})
    return pd.DataFrame(rows)


SIGNALS_UK = {
    "confidence": "низька впевненість (1 − ймовірність передбаченого класу)",
    "dis_prob": "розбіжність |pA − pB|",
    "dis_logit": "розбіжність на шкалі логітів",
    "dis_cal": "розбіжність каліброваних шляхів",
    "dis_clause": "найбільша розбіжність серед частин опису",
    "mt_uncertainty": "непевність перекладача (−log-ймовірність)",
}


def signal_rows(split: str, part: pd.DataFrame, decision: DecisionModel, n_boot: int = 300,
                seed: int = SEED, path_calib: dict | None = None) -> list[dict]:
    """How well each uncertainty signal finds the errors of the method's fused verdict on one split.

    ``auroc``: plain error-detection ROC-AUC; ``cond_auroc``: the same within deciles of the fused
    confidence (0.5 = nothing beyond the confidence). Both with bootstrap intervals.
    """
    x = uncertainty_inputs(part["pA"], part["pB"], decision.predict_proba(part["pA"], part["pB"]),
                           decision.policy.threshold, extra_from_frame(part), decision.rule.defaults)
    y = part["label"].to_numpy()
    errors = ((decision.predict_proba(part["pA"], part["pB"]) >= decision.policy.threshold) != (y == LABEL_CONSISTENT))
    signals = {"confidence": -x["margin"], "dis_prob": x["dis_prob"], "dis_logit": x["dis_logit"]}
    if path_calib:
        signals["dis_cal"] = calibrated_disagreement(part["pA"], part["pB"], path_calib)
    if "dis_clause_max" in part.columns:
        signals["dis_clause"] = x["dis_clause"]
    if "mt_logprob" in part.columns and part["mt_logprob"].notna().any():
        signals["mt_uncertainty"] = -x["mt_logprob"]
    rng = np.random.default_rng(seed)
    idxs = [rng.integers(0, y.size, y.size) for _ in range(max(n_boot, 0))]
    rows = []
    for name, sig in signals.items():
        a = auroc(sig, errors)
        c = conditional_auroc(sig, errors, x["margin"]) if name != "confidence" else np.nan
        ab = [auroc(sig[i], errors[i]) for i in idxs]
        cb = [conditional_auroc(sig[i], errors[i], x["margin"][i]) for i in idxs] if name != "confidence" else []
        rows.append({"split": split, "signal": name, "signal_uk": SIGNALS_UK[name], "n": int(y.size),
                     "n_errors": int(errors.sum()), "auroc": a,
                     "auroc_low": np.nanquantile(ab, 0.025) if ab else np.nan,
                     "auroc_high": np.nanquantile(ab, 0.975) if ab else np.nan,
                     "cond_auroc": c, "cond_auroc_low": np.nanquantile(cb, 0.025) if cb else np.nan,
                     "cond_auroc_high": np.nanquantile(cb, 0.975) if cb else np.nan,
                     "mean_on_errors": float(np.mean(sig[errors])) if errors.any() else np.nan,
                     "mean_on_correct": float(np.mean(sig[~errors])) if (~errors).any() else np.nan})
    return rows


def negtype_signal_rows(split: str, part: pd.DataFrame, outs: dict[str, dict], y: np.ndarray) -> list[dict]:
    """Per pair type: error rate of A + B and how well each rule's uncertainty finds those errors."""
    rows = []
    d_logit = np.abs(_logit(part["pA"]) - _logit(part["pB"]))
    rules = [k for k in ("base_conf", "full", "unc_veto", "unc_soft_dis_logit", "unc_learned_conf_dis",
                         "unc_learned_conf_dis_mt") if k in outs]
    for nt, idx in part.groupby("neg_type").indices.items():
        e = outs["fusion"]["forced"][idx] != y[idx]
        row = {"split": split, "neg_type": nt, "neg_type_uk": NEG_TYPE_UK.get(nt, nt), "n": len(idx),
               "error_rate": float(e.mean()),
               "mean_dis_logit_errors": float(d_logit[idx][e].mean()) if e.any() else np.nan,
               "mean_dis_logit_correct": float(d_logit[idx][~e].mean()) if (~e).any() else np.nan,
               "auroc_dis_logit": auroc(d_logit[idx], e)}
        for k in rules:
            o = outs[k]
            row[f"auroc_{k}"] = auroc(o["uncertainty"][idx], o["forced"][idx] != y[idx])
            row[f"unsure_{k}"] = float(1 - o["answered"][idx].mean())
        rows.append(row)
    return rows




def trap_kind_rows(df: pd.DataFrame, test_splits: list[str], by_key: dict[str, Variant]) -> list[dict]:
    """Translation traps of the test splits by kind: does Path A notice the change, do the paths disagree,
    how often each rule answers "unsure". Path B sees the same English rendering of the replaced word for a trap
    and its source caption (at most an unrelated part is rephrased), so disagreement can only appear when
    Path A reacts to the Ukrainian distinction."""
    need = {"pair_id", "source_pair_id", "changed_from", "changed_to"}
    traps = df[df["split"].isin(test_splits) & (df["neg_type"] == TRAP_TYPE)]
    if traps.empty or not need <= set(df.columns):
        return []
    src = df.set_index("pair_id")
    traps = traps[traps["source_pair_id"].isin(src.index)]
    kinds = [trap_kind(f, t) for f, t in zip(traps["changed_from"], traps["changed_to"])]
    rows = []
    for kind in [k for k in TRAP_KINDS_UK if k in set(kinds)] + ["all"]:
        part = traps if kind == "all" else traps[np.array(kinds) == kind]
        s = src.loc[part["source_pair_id"]]
        row = {"kind": kind, "kind_uk": TRAP_KINDS_UK.get(kind, "усі пастки"), "n": len(part),
               "mean_abs_dpa": float(np.mean(np.abs(part["pA"].to_numpy() - s["pA"].to_numpy()))),
               "mean_abs_dpb": float(np.mean(np.abs(part["pB"].to_numpy() - s["pB"].to_numpy()))),
               "mean_dis_trap": float(np.mean(np.abs(part["pA"] - part["pB"]))),
               "mean_dis_source": float(np.mean(np.abs(s["pA"].to_numpy() - s["pB"].to_numpy())))}
        for key in ("base_conf", "full"):
            if key in by_key:
                o = by_key[key].run(part)
                row[f"unsure_{key}"] = float(np.mean(~o["answered"]))
        reasons = by_key["full"].reasons(part) if "full" in by_key else None
        if reasons is not None:
            row["unsure_full_by_disagreement"] = float(np.mean(reasons == "disagreement"))
        rows.append(row)
    return rows


def _logit(p: Any) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p) - np.log1p(-p)


def significance_uk(low: float, high: float, ref_better: str, other_better: str) -> str:
    """Verdict of a 95 % confidence interval of a difference (variant − reference)."""
    if low > 0:
        return f"статистично значуща на користь {ref_better}"
    if high < 0:
        return f"статистично значуща на користь {other_better}"
    return "статистично не значуща"


# ---------------------------------------------------------------------------- evaluation
def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    missing = {"pA", "pB", "label", "neg_type", "split"} - set(df.columns)
    if missing:
        raise ValueError(f"pairs_with_scores lacks columns: {sorted(missing)}")
    out = df.copy()
    out["label"] = out["label"].astype(int)
    bad = out[["pA", "pB"]].isna().any(axis=1)
    if bad.any():
        log.warning("Dropping %d rows without path scores", int(bad.sum()))
        out = out[~bad]
    return out.reset_index(drop=True)


def _test_splits(df: pd.DataFrame) -> list[str]:
    splits = sorted(s for s in df["split"].unique() if str(s).startswith("test"))
    return sorted(splits, key=lambda s: (s != MAIN_SPLIT, s))


def evaluate_all(pairs_with_scores: pd.DataFrame, decision: DecisionModel | None = None,
                 results_dir: str | Path = RESULTS, figures_dir: str | Path = FIGURES,
                 train_logs_dir: str | Path | None = None, n_boot: int = 1000,
                 seed: int = SEED, path_b_backbone: str | None = None) -> dict[str, Any]:
    """Compute every table and figure; returns the DataFrames and written paths.

    ``path_b_backbone`` ("clip" / "siglip2", default config.PATH_B_BACKBONE) only names Path B in the report.
    """
    results_dir, figures_dir = Path(results_dir), Path(figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    decision = decision or DecisionModel.load_or_default()

    df = _prepare(pairs_with_scores)
    labeled = df[df["label"].isin(LABELS)]
    calib = labeled[labeled["split"] == CALIB_SPLIT]
    calib_note = None
    if calib.empty:
        calib = labeled
        calib_note = "Калібрувальної вибірки немає — пороги базових методів підібрано на всіх даних."
    has_zs = {c: c in df.columns and df[c].notna().all() for c in ("pA_zs", "pB_zs")}
    path_calib = (fit_path_calibration(calib["pA"], calib["pB"], calib["label"])
                  if calib_note is None and calib["label"].nunique() == 2 else None)
    variants = build_variants(decision, calib, has_zs)
    by_key = {v.key: v for v in variants}
    test_splits = _test_splits(df)
    if not test_splits:
        raise ValueError("No test splits (split names starting with 'test') in pairs_with_scores")
    selective = [v.key for v in variants if v.selective and not v.key.startswith("unc_")]
    comparisons = [(k, "full") for k in selective] + same_fusion_pairs(set(by_key))
    rule_pairs = uncertainty_comparisons(set(by_key))

    metrics, rc_points, negtype, traps_rows, dis_rows, boots = [], [], [], [], [], []
    unc_rows, sig_rows, negsig_rows, roc_rows = [], [], [], []
    curves: dict[str, dict] = {}
    for split in test_splits:
        part = labeled[labeled["split"] == split]
        if part.empty:
            continue
        y = part["label"].to_numpy()
        outs = {v.key: v.run(part) for v in variants}
        traps = df[(df["split"] == split) & (df["neg_type"] == TRAP_TYPE)]
        curves[split] = {"y": y, "outs": outs, "part": part, "traps": traps}
        for v in variants:
            o = outs[v.key]
            metrics.append({"split": split, **variant_metrics(v, o, y)})
            if v.selective:
                cov, risk = risk_coverage(o["forced"] != y, o["uncertainty"], o["margin"])
                for c in COVERAGE_LEVELS:
                    k = max(1, int(np.ceil(c * y.size))) - 1
                    rc_points.append({"split": split, "variant": v.key, "coverage": c,
                                      "selective_accuracy": 1.0 - risk[k]})
            for nt, idx in part.groupby("neg_type").indices.items():
                ans = o["answered"][idx]
                negtype.append({
                    "split": split, "variant": v.key, "neg_type": nt, "neg_type_uk": NEG_TYPE_UK.get(nt, nt),
                    "n": len(idx), "accuracy": float(np.mean(o["forced"][idx] == y[idx])),
                    "coverage": float(ans.mean()),
                    "selective_accuracy": float(np.mean(o["pred"][idx][ans] == y[idx][ans])) if ans.any() else np.nan,
                    "unsure_share": float(1 - ans.mean()),
                })
        b = bootstrap_aurc(outs, y, n_boot=n_boot, seed=seed, comparisons=comparisons)
        if not b.empty:
            boots.append(b.assign(split=split))
        u = bootstrap_selective(outs, y, rule_pairs, n_boot=n_boot, seed=seed)
        if not u.empty:
            u.insert(0, "split", split)
            u.insert(2, "name_uk", u["variant"].map(lambda k: by_key[k].name_uk))
            u.insert(3, "uncertainty", u["variant"].map(
                lambda k: by_key[k].model.uncertainty if by_key[k].model is not None else ""))
            unc_rows.append(u)
        roc = bootstrap_roc_auc(y, {k: outs[k]["score"] for k in ("path_A", "path_B", "fusion") if k in outs},
                                n_boot=n_boot, seed=seed)
        roc_rows.append(roc.assign(split=split))
        if decision.mode == "trained" or len(part) >= 20:
            sig_rows += signal_rows(split, part, decision, n_boot=min(n_boot, 300), seed=seed, path_calib=path_calib)
        negsig_rows += negtype_signal_rows(split, part, outs, y)
        dis_rows += _disagreement_rows(split, df[df["split"] == split], outs["fusion"], y, decision)

    # Answers on traps; correct captions of the same splits are the reference for the "unsure" share.
    in_test = df["split"].isin(test_splits)
    trap_df = df[in_test & (df["label"] == TRAP_LABEL)]
    if not trap_df.empty:
        groups = [*((nt, df[in_test & (df["neg_type"] == nt)]) for nt in (TRAP_TYPE, VISIBLE_TRAP_TYPE)),
                  ("none", df[in_test & (df["neg_type"] == "none")])]
        for group, gdf in groups:
            for split, part in [*gdf.groupby("split"), ("all_test", gdf)]:
                if part.empty:
                    continue
                for v in variants:
                    o = v.run(part)
                    row = {"split": split, "group": group, "group_uk": NEG_TYPE_UK[group], "variant": v.key,
                           "name_uk": v.name_uk, "n": len(part),
                           "share_consistent": float(np.mean(o["answered"] & (o["pred"] == 1))),
                           "share_inconsistent": float(np.mean(o["answered"] & (o["pred"] == 0))),
                           "share_unsure": float(np.mean(~o["answered"]))}
                    reasons = v.reasons(part)
                    if reasons is not None:
                        for r in REASONS_UK:
                            row[f"unsure_by_{r}"] = float(np.mean(reasons == r))
                    traps_rows.append(row)

    tables = {
        "main": pd.DataFrame(metrics),
        "rc_points": pd.DataFrame(rc_points),
        "per_negtype": pd.DataFrame(negtype),
        "traps": pd.DataFrame(traps_rows),
        "disagreement": pd.DataFrame(dis_rows),
        "bootstrap": pd.concat(boots, ignore_index=True) if boots else pd.DataFrame(),
        "policy": pd.DataFrame([_policy_row(v) for v in variants if v.model is not None]),
        "uncertainty": pd.concat(unc_rows, ignore_index=True) if unc_rows else pd.DataFrame(),
        "signals": pd.DataFrame(sig_rows),
        "negtype_signals": pd.DataFrame(negsig_rows),
        "roc_ci": pd.concat(roc_rows, ignore_index=True) if roc_rows else pd.DataFrame(),
        "trap_kinds": pd.DataFrame(trap_kind_rows(df, test_splits, by_key)),
    }
    if not tables["bootstrap"].empty:
        ci = tables["bootstrap"][["split", "variant", "aurc_ci_low", "aurc_ci_high"]].drop_duplicates(["split", "variant"])
        tables["main"] = tables["main"].merge(ci, on=["split", "variant"], how="left")
    if not tables["roc_ci"].empty:
        tables["main"] = tables["main"].merge(tables["roc_ci"][["split", "variant", "roc_auc_low", "roc_auc_high"]],
                                              on=["split", "variant"], how="left")
    paths = {}
    for name, table in tables.items():
        paths[name] = results_dir / f"metrics_{name}.csv"
        table.to_csv(paths[name], index=False)

    figures = make_figures(curves, variants, decision, tables, figures_dir,
                           Path(train_logs_dir) if train_logs_dir else results_dir, path_b_name(path_b_backbone))
    summary_path = results_dir / "summary.md"
    summary_path.write_text(
        render_summary(tables, by_key, decision, df, test_splits, figures, results_dir, calib_note,
                       path_b_name(path_b_backbone)), encoding="utf-8")
    return {**tables, "paths": paths, "figures": figures, "summary_path": summary_path, "variants": variants}


def _policy_row(v: Variant) -> dict[str, Any]:
    """Decision model of a "full" variant; its classifier type is renamed to ``fusion_model``."""
    info = {("fusion_model" if k == "variant" else k): val for k, val in v.model.describe().items()}
    return {"variant": v.key, "name_uk": v.name_uk, **info}


def _disagreement_rows(split: str, part_all: pd.DataFrame, fusion_out: dict, y: np.ndarray,
                       decision: DecisionModel) -> list[dict]:
    """Path disagreement |pA - pB| by group: pair types, traps, and correct vs wrong A + B answers."""
    d_all = (part_all["pA"] - part_all["pB"]).abs()
    labeled = part_all[part_all["label"].isin(LABELS)]
    d_lab = (labeled["pA"] - labeled["pB"]).abs().to_numpy()
    present = set(part_all["neg_type"])
    order = [t for t in NEG_TYPE_UK if t in present] + sorted(present - set(NEG_TYPE_UK))
    groups = [(f"type:{nt}", NEG_TYPE_UK.get(nt, nt), d_all[part_all["neg_type"] == nt].to_numpy())
              for nt in order]
    wrong = fusion_out["forced"] != y
    groups += [("fusion_correct", "правильні рішення A + B", d_lab[~wrong]),
               ("fusion_wrong", "помилкові рішення A + B", d_lab[wrong])]
    rows = []
    for key, name, d in groups:
        if d.size:
            rows.append({"split": split, "group": key, "group_uk": name, "n": int(d.size),
                         "mean_disagreement": float(d.mean()), "median_disagreement": float(np.median(d)),
                         "share_above_delta": float(np.mean(d > decision.policy.delta))})
    return rows


# ---------------------------------------------------------------------------- figures
def _num(v: float, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:.{digits}f}".replace(".", ",")


def _pct(v: float, digits: int = 1) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{100 * v:.{digits}f} %".replace(".", ",")


_COMMA = FuncFormatter(lambda v, _: np.format_float_positional(round(v, 6), trim="-").replace(".", ","))


def _axes_style(ax, x: bool = True, y: bool = True) -> None:
    if x:
        ax.xaxis.set_major_formatter(_COMMA)
    if y:
        ax.yaxis.set_major_formatter(_COMMA)
    ax.tick_params(length=3, width=0.8)


def _save(fig: Figure, path: Path) -> Path:
    fig.savefig(path)
    return path


def make_figures(curves: dict, variants: list[Variant], decision: DecisionModel, tables: dict,
                 figures_dir: Path, logs_dir: Path, b_name: str | None = None) -> list[Path]:
    paths: list[Path] = []
    with mpl.rc_context(STYLE):
        paths += plot_train_logs(logs_dir, figures_dir, b_name or path_b_name())
        for split, c in curves.items():
            paths.append(plot_roc(split, c, variants, figures_dir))
            paths.append(plot_risk_coverage(split, c, variants, figures_dir))
            paths.append(plot_rule_delta(split, c, variants, figures_dir))
        main = MAIN_SPLIT if MAIN_SPLIT in curves else next(iter(curves), None)
        if main is not None:
            paths.append(plot_confusion(main, curves[main], variants, figures_dir))
            paths.append(plot_negtype_accuracy(main, tables["per_negtype"], figures_dir))
            paths.append(plot_disagreement_hist(main, curves[main], decision, figures_dir))
    return [p for p in paths if p is not None]


def plot_train_logs(logs_dir: Path, figures_dir: Path, b_name: str = "CLIP") -> list[Path]:
    logs = {}
    for key in ("A", "B"):
        p = logs_dir / f"train_log_{key}.csv"
        if p.exists():
            t = pd.read_csv(p)
            if not t.empty:
                logs[key] = t
    if not logs:
        return []
    colors = {"A": C_A, "B": C_B}
    names = {"A": "шлях A (SigLIP 2, укр.)", "B": f"шлях B (переклад + {b_name})"}
    marker = {"marker": "o", "markersize": 5, "markeredgecolor": "white", "markeredgewidth": 1.2}

    fig = Figure(layout="constrained", figsize=(6.4, 4.0))
    ax = fig.subplots()
    for key, t in logs.items():
        ax.plot(t["epoch"], t["train_loss"], color=colors[key], linestyle=(0, (4, 3)),
                label=f"{names[key]}: навчання", **{**marker, "marker": "s"})
        ax.plot(t["epoch"], t["val_loss"], color=colors[key], label=f"{names[key]}: валідація", **marker)
    ax.set_title("Функція втрат (BCE) за епохами")
    ax.set_xlabel("Епоха")
    ax.set_ylabel("Втрати")
    _axes_style(ax)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.legend(loc="outside lower center", ncol=2, fontsize=8, handlelength=4)
    out = [_save(fig, figures_dir / "train_loss.png")]

    fig = Figure(layout="constrained", figsize=(10, 3.8))
    axes = fig.subplots(1, 2)
    for ax, col, title in zip(axes, ("val_acc", "val_auc"), ("Точність на валідації", "ROC-AUC на валідації")):
        for key, t in logs.items():
            if col in t:
                ax.plot(t["epoch"], t[col], color=colors[key], label=names[key], **marker)
        ax.set_title(title)
        ax.set_xlabel("Епоха")
        _axes_style(ax)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylabel("Значення метрики")
    axes[0].legend()
    out.append(_save(fig, figures_dir / "train_val_acc_auc.png"))
    return out


def plot_roc(split: str, c: dict, variants: list[Variant], figures_dir: Path) -> Path | None:
    y = c["y"]
    if len(np.unique(y)) < 2:
        return None
    fig = Figure(layout="constrained", figsize=(5.6, 5.2))
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, label="Випадкове вгадування")
    for v in variants:
        if v.selective or not v.plot:
            continue
        s = c["outs"][v.key]["score"]
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, color=v.color, linestyle=v.linestyle,
                label=f"{v.name_uk} (AUC {_num(roc_auc_score(y, s), 3)})")
    ax.set_title(f"ROC-криві — {SPLIT_UK.get(split, split)}")
    ax.set_xlabel("Частка хибно прийнятих невідповідностей (FPR)")
    ax.set_ylabel("Частка розпізнаних узгоджених пар (TPR)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_aspect("equal")
    _axes_style(ax)
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, figures_dir / f"roc_{split}.png")


def plot_risk_coverage(split: str, c: dict, variants: list[Variant], figures_dir: Path) -> Path | None:
    y = c["y"]
    fig = Figure(layout="constrained", figsize=(7.2, 4.6))
    ax = fig.subplots()
    ymax = 0.0
    for v in variants:
        if not v.selective or not v.plot:
            continue
        o = c["outs"][v.key]
        cov, risk = risk_coverage(o["forced"] != y, o["uncertainty"], o["margin"])
        ymax = max(ymax, risk[cov >= 0.1].max())
        lw = 2.6 if v.key == "full" else 2
        ax.plot(100 * cov, 100 * risk, color=v.color, linestyle=v.linestyle, linewidth=lw,
                label=f"{v.name_uk} (AURC {_num(risk.mean(), 3)})", zorder=3 if v.key == "full" else 2)
        if v.key == "full":
            ans = o["answered"]
            if ans.any():
                op_cov, op_risk = ans.mean(), np.mean(o["pred"][ans] != y[ans])
                ax.plot(100 * op_cov, 100 * op_risk, "o", color=v.color, markersize=8,
                        markeredgecolor="white", markeredgewidth=2, zorder=4)
                ax.annotate("робоча точка методу", (100 * op_cov, 100 * op_risk), xytext=(8, -14),
                            textcoords="offset points", fontsize=8, color=INK2)
    ax.set_title(f"Ризик–покриття — {SPLIT_UK.get(split, split)}")
    ax.set_xlabel("Покриття: частка пар, для яких дано відповідь, %")
    ax.set_ylabel("Ризик: частка помилок серед відповідей, %")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, max(1.0, 100 * ymax * 1.08))
    _axes_style(ax)
    fig.legend(loc="outside lower center", ncol=1, fontsize=8)
    return _save(fig, figures_dir / f"risk_coverage_{split}.png")


RULE_PLOT = (("full", C_FUSION, "-"), ("unc_veto", C_DIS, ":"), ("unc_soft_dis_prob", C_B, "--"),
             ("unc_learned_conf", C_OK, "-."), ("unc_learned_conf_dis", C_A, "-"),
             ("unc_learned_conf_dis_mt", C_ERR, "--"))


def plot_rule_delta(split: str, c: dict, variants: list[Variant], figures_dir: Path) -> Path | None:
    """Selective risk of each abstention rule minus that of the confidence-only baseline, by coverage."""
    by_key = {v.key: v for v in variants}
    if "base_conf" not in c["outs"] or not any(k in c["outs"] for k, _, _ in RULE_PLOT[1:]):
        return None
    y = c["y"]

    def curve(key: str):
        o = c["outs"][key]
        return risk_coverage(o["forced"] != y, o["uncertainty"], o["margin"])

    cov, base = curve("base_conf")
    keep = cov >= 0.3
    fig = Figure(layout="constrained", figsize=(7.2, 4.4))
    ax = fig.subplots()
    ax.axhline(0, color=INK2, linewidth=1)
    for key, color, ls in RULE_PLOT:
        if key not in c["outs"]:
            continue
        _, risk = curve(key)
        label = by_key[key].name_uk
        ax.plot(100 * cov[keep], 100 * (risk - base)[keep], color=color, linestyle=ls,
                linewidth=2.6 if key == "full" else 1.6, label=label)
    ax.set_title(f"Різниця ризику з базовим методом за впевненістю — {SPLIT_UK.get(split, split)}")
    ax.set_xlabel("Покриття: частка пар, для яких дано відповідь, %")
    ax.set_ylabel("Δ ризику, п. п. (нижче нуля — краще за базовий)")
    ax.set_xlim(30, 100)
    _axes_style(ax)
    fig.legend(loc="outside lower center", ncol=1, fontsize=8)
    return _save(fig, figures_dir / f"rule_delta_{split}.png")


def _confusion(y_true: np.ndarray, answered: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Rows: true consistent / inconsistent / trap; columns: consistent / inconsistent / unsure."""
    rows = []
    for t in (LABEL_CONSISTENT, LABEL_INCONSISTENT, TRAP_LABEL):
        m = y_true == t
        rows.append([np.sum(m & answered & (pred == 1)), np.sum(m & answered & (pred == 0)), np.sum(m & ~answered)])
    return np.array(rows)


def plot_confusion(split: str, c: dict, variants: list[Variant], figures_dir: Path) -> Path:
    by_key = {v.key: v for v in variants}
    part = c["part"]
    fig = Figure(layout="constrained", figsize=(10.5, 3.9))
    fig.get_layout_engine().set(wspace=0.06)
    axes = fig.subplots(1, 2)
    col_names = [VERDICTS_UK["consistent"], VERDICTS_UK["inconsistent"], VERDICTS_UK["unsure"]]
    for ax, key, title in zip(axes, ("fusion", "full"), ("A + B без відмов", "Метод (з відмовами)")):
        v = by_key[key]
        o = v.run(part)
        traps = c.get("traps")
        y_true, answered, pred = part["label"].to_numpy(), o["answered"], o["pred"]
        if traps is not None and len(traps):
            ot = v.run(traps)
            y_true = np.concatenate([y_true, traps["label"].to_numpy()])
            answered = np.concatenate([answered, ot["answered"]])
            pred = np.concatenate([pred, ot["pred"]])
        cm = _confusion(y_true, answered, pred)
        row_names = ["Справді узгоджено", "Справді невідповідність", "Пастка перекладу"]
        if cm[2].sum() == 0:
            cm, row_names = cm[:2], row_names[:2]
        share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(share, cmap=SEQ_BLUES, vmin=0, vmax=1, aspect="auto")
        ax.grid(False)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{cm[i, j]}\n{_pct(share[i, j])}", ha="center", va="center", fontsize=9,
                        color="white" if share[i, j] > 0.55 else INK)
        ax.set_xticks(range(3), col_names)
        ax.set_yticks(range(len(row_names)), row_names if ax is axes[0] else [""] * len(row_names))
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title)
        ax.set_xlabel("Вердикт системи")
    fig.suptitle(f"Матриці помилок — {SPLIT_UK.get(split, split)}", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=INK)
    return _save(fig, figures_dir / f"confusion_{split}.png")


def plot_negtype_accuracy(split: str, negtype: pd.DataFrame, figures_dir: Path) -> Path | None:
    part = negtype[(negtype["split"] == split) & negtype["variant"].isin(["path_A", "path_B", "fusion"])]
    if part.empty:
        return None
    order = [t for t in NEG_TYPE_UK if t in set(part["neg_type"])] + \
        sorted(set(part["neg_type"]) - set(NEG_TYPE_UK))
    series = [("path_A", "Шлях A (SigLIP 2, укр.)", C_A), ("path_B", "Шлях B (переклад + CLIP)", C_B),
              ("fusion", "A + B без відмов", C_FUSION)]
    bar_h = 0.24
    fig = Figure(layout="constrained", figsize=(7.4, 0.62 * len(order) + 1.3))
    ax = fig.subplots()
    ypos = np.arange(len(order))
    for i, (key, name, color) in enumerate(series):
        vals = part[part["variant"] == key].set_index("neg_type")["accuracy"].reindex(order)
        ax.barh(ypos + (i - 1) * (bar_h + 0.03), 100 * vals.to_numpy(), height=bar_h, color=color, label=name)
    ax.set_yticks(ypos, [NEG_TYPE_UK.get(t, t) for t in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Точність, %")
    ax.set_title(f"Точність за типами пар — {SPLIT_UK.get(split, split)}")
    ax.grid(axis="y", visible=False)
    _axes_style(ax, y=False)
    fig.legend(loc="outside lower center", ncol=3, fontsize=8)
    ax.tick_params(axis="y", length=0)
    return _save(fig, figures_dir / f"by_negtype_{split}.png")


def plot_disagreement_hist(split: str, c: dict, decision: DecisionModel, figures_dir: Path) -> Path:
    part, y = c["part"], c["y"]
    d = (part["pA"] - part["pB"]).abs().to_numpy()
    wrong = c["outs"]["fusion"]["forced"] != y
    bins = np.linspace(0, 1, 26)
    fig = Figure(layout="constrained", figsize=(7.0, 4.0))
    ax = fig.subplots()
    for mask, name, color in ((~wrong, "правильні рішення A + B", C_OK), (wrong, "помилкові рішення A + B", C_ERR)):
        if mask.any():
            w = np.full(mask.sum(), 100.0 / mask.sum())
            ax.hist(d[mask], bins=bins, weights=w, color=color, alpha=0.12)
            ax.hist(d[mask], bins=bins, weights=w, color=color, histtype="step", linewidth=2,
                    label=f"{name} (n = {int(mask.sum())}, середня розбіжність {_num(d[mask].mean())})")
    delta = decision.policy.delta
    if np.isfinite(delta):
        ax.axvline(delta, color=INK2, linewidth=1)
        right = delta < 0.75
        ax.annotate(f"поріг δ = {_num(delta)}", (delta, 1), xycoords=("data", "axes fraction"),
                    xytext=(5 if right else -6, -12), textcoords="offset points", fontsize=8, color=INK2,
                    ha="left" if right else "right")
    ax.set_title(f"Розбіжність шляхів |pA − pB| — {SPLIT_UK.get(split, split)}")
    ax.set_xlabel("Розбіжність між прямим шляхом і шляхом через переклад")
    ax.set_ylabel("Частка пар у групі, %")
    ax.set_xlim(0, 1)
    _axes_style(ax)
    fig.legend(loc="outside lower center", ncol=1, fontsize=8)
    return _save(fig, figures_dir / f"disagreement_{split}.png")


# ---------------------------------------------------------------------------- summary
def _md_table(df: pd.DataFrame, columns: list[tuple[str, str, Callable]]) -> str:
    head = "| " + " | ".join(title for _, title, _ in columns) + " |"
    sep = "|" + "|".join("---" if i == 0 else "---:" for i in range(len(columns))) + "|"
    body = ["| " + " | ".join(_cell(fmt(row[col])) for col, _, fmt in columns) + " |" for _, row in df.iterrows()]
    return "\n".join([head, sep, *body])


def _cell(text: Any) -> str:
    """Table cell text with Markdown pipes escaped ("|pA − pB|" must not split the cell)."""
    return str(text).replace("|", "\\|")


def _text(v: Any) -> str:
    return str(v)


def render_summary(tables: dict, by_key: dict[str, Variant], decision: DecisionModel, df: pd.DataFrame,
                   test_splits: list[str], figures: list[Path], results_dir: Path,
                   calib_note: str | None, b_name: str = "CLIP") -> str:
    main_tab, pol = tables["main"], decision.policy
    main_tab = main_tab[~main_tab["variant"].str.startswith("unc_")]  # abstention rules: own section below
    info = decision.policy_info
    main = MAIN_SPLIT if MAIN_SPLIT in set(main_tab["split"]) else test_splits[0]
    pct3 = lambda v: _pct(v)  # noqa: E731
    num3 = lambda v: _num(v, 3)  # noqa: E731
    lines = ["# Результати експериментів", "",
             "Метод оцінює узгодженість зображення та українського опису двома шляхами: "
             "**шлях A** — зображення й український текст у багатомовній моделі SigLIP 2; "
             f"**шлях B** — переклад опису англійською (NLLB-200) і модель {b_name}. Модуль рішення "
             "поєднує обидві ймовірності й відповідає «Не впевнений», коли відповідь ненадійна: підсумкова "
             "ймовірність близька до межі рішення або (залежно від вибраного правила) шляхи суттєво розходяться.", ""]

    # Data
    lines += ["## Дані", ""]
    counts = df.groupby("split")["label"].agg(
        n="size", pos=lambda s: int((s == 1).sum()), neg=lambda s: int((s == 0).sum()),
        traps=lambda s: int((s == TRAP_LABEL).sum())).reset_index()
    counts["split_uk"] = counts["split"].map(lambda s: SPLIT_UK.get(s, s))
    lines += [_md_table(counts, [("split_uk", "Вибірка", _text), ("n", "Усього пар", _text),
                                 ("pos", "Узгоджені", _text), ("neg", "Невідповідні", _text),
                                 ("traps", "Пастки перекладу", _text)]), ""]

    # Policy
    model_uk = "логістична регресія" if decision.variant == "logreg" else "невелика нейромережа (MLP)"
    fusion_uk = (f"{model_uk} на ознаках {FEATURE_SET_UK[decision.features]}" if decision.mode == "trained"
                 else "середнє pA і pB")
    lines += ["## Модуль рішення", "",
              f"- Режим: **{'навчений' if decision.mode == 'trained' else 'типове правило (без навчання)'}**"
              f" ({fusion_uk}).",
              f"- Правило «Не впевнений»: **{UNCERTAINTY_UK.get(decision.uncertainty, decision.uncertainty)}**. "
              + decision.rule_description_uk(),
              f"- Поріг рішення без відмов: {_num(pol.threshold, 3)}.",
              f"- Поріг розбіжності шляхів δ: {_num(pol.delta, 3) if np.isfinite(pol.delta) else 'не використовується'}.",
              f"- Сіра зона підсумкової ймовірності{' (коли шляхи згодні)' if decision.method != 'confidence' else ''}: "
              f"від {_num(pol.tau_low, 3)} до {_num(pol.tau_high, 3)}."]
    if decision.method == "soft":
        lines.append(f"- Вага розбіжності λ = {decision.rule.lam:g} (підібрано за AURC на позаблокових прогнозах "
                     "калібрувальної вибірки; λ = 0 — те саме, що відмова лише за впевненістю).")
    err_coef = decision.rule.coefficients()
    if err_coef:
        lines.append("- Ваги моделі, що передбачає помилку (на стандартизованих ознаках; додатна вага — більше "
                     "ризику помилки): " + ", ".join(f"{INPUT_UK.get(k, k)} = {_num(v, 2)}" for k, v in err_coef.items()) + ".")
    if info.get("source") == "tuned":
        goal = (f"мінімальний ризик за покриття не менше {_pct(info['target_coverage'], 0)}"
                if info.get("target_coverage") is not None else
                f"максимальне покриття за ризику не більше {_pct(info['max_risk'])}")
        lines += [f"- Параметри підібрано на калібрувальній вибірці ({info['n']} пар); критерій — {goal}.",
                  f"- На калібрувальній вибірці: покриття {_pct(info['coverage'])}, вибіркова точність "
                  f"{_pct(info['selective_accuracy'])} (без відмов — {_pct(info['accuracy_without_abstention'])}); "
                  f"відмови через розбіжність — {_pct(info['unsure_by_disagreement'])} пар, через сіру зону — "
                  f"{_pct(info['unsure_by_gray_zone'])}."]
    cv = decision.feature_info.get("cv_aurc") or {}
    if len(cv) > 1:
        lines.append("- Набір ознак вибрано перехресною перевіркою (5 частин × 3 повтори) на калібрувальній "
                     "вибірці за AURC: " + "; ".join(f"{FEATURE_SET_UK[k]} — {_num(v, 4)}" for k, v in cv.items())
                     + ". Обидва набори оцінено й окремо (варіанти «на ознаках pA, pB» і «на чотирьох ознаках»).")
    coefs = decision.coefficients()
    if coefs:
        names = {"p_a": "pA", "p_b": "pB", "disagreement": "|pA − pB|", "p_a_x_p_b": "pA·pB", "intercept": "зсув"}
        lines.append("- Ваги логістичної регресії (на стандартизованих ознаках): "
                     + ", ".join(f"{names[k]} = {_num(v, 2)}" for k, v in coefs.items()) + ".")
    if calib_note:
        lines.append(f"- {calib_note}")
    lines.append("")

    # Main table
    cols = [("name_uk", "Варіант", _text), ("accuracy", "Точність (без відмов)", pct3),
            ("f1", "F1 («узгоджено»)", num3), ("roc_auc", "ROC-AUC", num3), ("coverage", "Покриття", pct3),
            ("selective_accuracy", "Вибіркова точність", pct3), ("aurc", "AURC ↓", lambda v: _num(v, 4))]
    lines += [f"## Основні результати — {SPLIT_UK.get(main, main)}", "",
              "Точність і F1 рахуються для примусового рішення за порогом; «вибіркова точність» — лише серед "
              "пар, на які система відповіла; покриття — частка таких пар. AURC — площа під кривою "
              "ризик–покриття (менше — краще); для варіантів без відмов не визначена. Базові методи з "
              "відмовами налаштовані на те саме покриття, що й метод на калібрувальній вибірці.", "",
              _md_table(main_tab[main_tab["split"] == main], cols), ""]
    for split in test_splits:
        if split == main or split not in set(main_tab["split"]):
            continue
        lines += [f"### {SPLIT_UK.get(split, split)}", "", _md_table(main_tab[main_tab["split"] == split], cols), ""]

    # Selective accuracy at fixed coverage
    rc = tables["rc_points"]
    if not rc.empty:
        rc = rc[~rc["variant"].str.startswith("unc_")]
        piv = rc[rc["split"] == main].pivot(index="variant", columns="coverage", values="selective_accuracy")
        piv = piv.reindex([k for k in by_key if k in piv.index])
        piv.insert(0, "name_uk", [by_key[k].name_uk for k in piv.index])
        cov_cols = [(c, f"покриття {_pct(c, 0)}", pct3) for c in piv.columns if c != "name_uk"]
        lines += ["## Вибіркова точність за однакового покриття", "",
                  "Точність серед відповідей, якщо система відповідає лише на вказану частку найвпевненіших пар "
                  f"({SPLIT_UK.get(main, main)}).", "",
                  _md_table(piv.reset_index(drop=True), [("name_uk", "Спосіб відмови", _text), *cov_cols]), ""]

    # Bootstrap
    boot = tables["bootstrap"]
    if not boot.empty:
        bm = boot[(boot["split"] == main) & (boot["variant"] != boot["reference"])].copy()
        bm["name_uk"] = bm["variant"].map(lambda k: by_key[k].name_uk)
        bm["ref_uk"] = bm["reference"].map(lambda k: by_key[k].name_uk)
        bm["ci_aurc"] = [f"[{_num(lo, 4)}; {_num(hi, 4)}]" for lo, hi in zip(bm["diff_aurc_ci_low"], bm["diff_aurc_ci_high"])]
        bm["ci_risk"] = [f"[{_pct(lo, 2)}; {_pct(hi, 2)}]" for lo, hi in zip(bm["diff_risk_ci_low"], bm["diff_risk_ci_high"])]
        lines += ["## Статистична перевірка (бутстреп)", "",
                  f"Парний бутстреп тестових пар ({int(bm['n_boot'].iloc[0]) if len(bm) else 0} повторів): різниця "
                  "AURC «варіант − метод, з яким порівнюємо» (додатна — кращий метод у другому стовпці) і різниця "
                  "ризику за покриття цього методу. Інтервал, що не містить нуля, означає значущу різницю для "
                  "**цього навчання**: бутстреп не враховує випадковість самого донавчання (див. розділ про зерна "
                  "навчання, якщо їх кілька).", "",
                  _md_table(bm, [("name_uk", "Варіант", _text), ("ref_uk", "Порівнюємо з", _text),
                                 ("diff_aurc", "Δ AURC", lambda v: _num(v, 4)),
                                 ("ci_aurc", "95 % ДІ Δ AURC", _text),
                                 ("share_ref_better", "Частка повторів, де кращий другий", pct3),
                                 ("diff_risk_at_cov", "Δ ризику", lambda v: _pct(v, 2)),
                                 ("ci_risk", "95 % ДІ Δ ризику", _text)]), ""]

    # Per negative type
    nt = tables["per_negtype"]
    if not nt.empty:
        sub = nt[(nt["split"] == main) & nt["variant"].isin(["path_A", "path_B", "fusion", "full"])]
        piv = sub.pivot_table(index="neg_type", columns="variant", values="accuracy")
        full_sel = sub[sub["variant"] == "full"].set_index("neg_type")
        piv["full_sel"] = full_sel["selective_accuracy"]
        piv["full_unsure"] = full_sel["unsure_share"]
        piv["n"] = full_sel["n"]
        piv = piv.reindex([t for t in NEG_TYPE_UK if t in piv.index] + sorted(set(piv.index) - set(NEG_TYPE_UK)))
        piv["type_uk"] = [NEG_TYPE_UK.get(t, t) for t in piv.index]
        lines += ["## Точність за типами пар", "",
                  "Для правильних описів точність — це частка визнаних узгодженими, для автоматично "
                  "зіпсованих — частка виявлених невідповідностей.", "",
                  _md_table(piv.reset_index(drop=True),
                            [("type_uk", "Тип пари", _text), ("n", "Пар", lambda v: str(int(v))),
                             ("path_A", "Шлях A", pct3), ("path_B", "Шлях B", pct3), ("fusion", "A + B", pct3),
                             ("full_sel", "Метод: точність відповідей", pct3),
                             ("full_unsure", "Метод: «не впевнений»", pct3)]), ""]

    # Traps
    tr = tables["traps"]
    if not tr.empty:
        allt = tr[tr["split"] == "all_test"]
        collapsed = allt[allt["group"] == TRAP_TYPE]
        n_visible = allt.loc[allt["group"] == VISIBLE_TRAP_TYPE, "n"]
        lines += ["## Пастки перекладу", "",
                  "Описи з українськими розрізненнями, які зникають в англійському перекладі (наприклад, "
                  "«синій» і «блакитний» → blue). Пасткою вважаємо опис, у перекладі якого замінене слово "
                  "передано так само, як у перекладі правильного опису (решта речення може бути перекладена трохи "
                  "інакше: тоді оцінка шляху B змінюється лише через цей шум, див. «Зміна pB» нижче); правильної "
                  "відповіді тут немає, тому бажана поведінка — "
                  f"«Не впевнений». Пасток у тестових вибірках: {int(collapsed['n'].iloc[0]) if len(collapsed) else 0}"
                  + (f"; ще в {int(n_visible.iloc[0])} перекладач передав різницю окремим словом (наприклад, "
                     "«little girl» замість «girl»), їх показано окремо." if len(n_visible) else ".")
                  + " Для порівняння подано частку «Не впевнений» на правильних описах тих самих вибірок.", ""]
        if len(collapsed):
            lines += [_md_table(collapsed, [("name_uk", "Варіант", _text), ("share_consistent", "«Узгоджено»", pct3),
                                            ("share_inconsistent", "«Невідповідність»", pct3),
                                            ("share_unsure", "«Не впевнений»", pct3)]), ""]
        cmp = allt[allt["variant"].isin(["full", "base_conf"])].pivot_table(
            index="group", columns="variant", values="share_unsure")
        if not cmp.empty:
            cmp = cmp.reindex([g for g in (TRAP_TYPE, VISIBLE_TRAP_TYPE, "none") if g in cmp.index])
            cmp.insert(0, "group_uk", [NEG_TYPE_UK[g] for g in cmp.index])
            cmp["n"] = allt[allt["variant"] == "full"].set_index("group")["n"].reindex(cmp.index)
            lines += ["Частка «Не впевнений» за групами:", "",
                      _md_table(cmp.reset_index(drop=True),
                                [("group_uk", "Група", _text), ("n", "Пар", lambda v: str(int(v))),
                                 ("full", "Метод", pct3), ("base_conf", "Базовий за впевненістю", pct3)]), ""]
        full_row = collapsed[collapsed["variant"] == "full"]
        if len(full_row) and "unsure_by_disagreement" in full_row:
            r = full_row.iloc[0]
            lines += [f"Метод відповів «Не впевнений» для {_pct(r['share_unsure'])} пасток: через розбіжність "
                      f"шляхів — {_pct(r['unsure_by_disagreement'])}, через сіру зону — {_pct(r['unsure_by_gray_zone'])}.", ""]

    # Disagreement
    dis = tables["disagreement"]
    if not dis.empty:
        lines += ["## Розбіжність шляхів як сигнал невизначеності", "",
                  _md_table(dis[dis["split"] == main],
                            [("group_uk", "Група пар", _text), ("n", "Пар", _text),
                             ("mean_disagreement", "Середня розбіжність", num3),
                             ("median_disagreement", "Медіана", num3),
                             ("share_above_delta", "Частка з розбіжністю > δ", pct3)]), ""]

    lines += rule_section_lines(tables, by_key, decision, main, test_splits)
    lines += ["## Висновки (сформовано автоматично)", "", *_conclusions(tables, main, by_key, decision), ""]
    lines += _mt_quality_lines(results_dir)
    lines += _seed_lines_from_files(results_dir)

    if figures:
        captions = {"train_loss": "Функція втрат під час донавчання", "train_val_acc_auc": "Точність і ROC-AUC на валідації",
                    "roc": "ROC-криві", "risk_coverage": "Криві ризик–покриття", "confusion": "Матриці помилок",
                    "by_negtype": "Точність за типами пар", "disagreement": "Розподіл розбіжності шляхів",
                    "rule_delta": "Різниця ризику правил відмови з базовим за впевненістю"}
        lines += ["## Рисунки", ""]
        for p in figures:
            stem = p.stem
            key = next((k for k in sorted(captions, key=len, reverse=True) if stem.startswith(k)), stem)
            split = stem[len(key) + 1:] if stem != key else ""
            title = captions.get(key, stem) + (f" — {SPLIT_UK.get(split, split)}" if split else "")
            try:
                rel = p.relative_to(results_dir).as_posix()
            except ValueError:
                rel = p.as_posix()
            lines += [f"![{title}]({rel})", f"*{title}*", ""]
    return "\n".join(lines)


INPUT_UK = {"margin": "впевненість (ймовірність передбаченого класу)", "signed_margin": "p − поріг", "dis_prob": "|pA − pB|",
            "dis_logit": "|logit pA − logit pB|", "dis_signed": "logit pA − logit pB",
            "dis_clause": "розбіжність частин опису", "mt_logprob": "упевненість перекладача", "intercept": "зсув"}
RULE_SECTION = "## Чи допомагає розбіжність шляхів"
RULE_TEST_HEADING = "### Перевірка на тестових вибірках"


def _rule_param(model: DecisionModel | None) -> str:
    """Tuned parameter of a rule for table labels: λ of a soft rule, δ of the veto."""
    if model is None:
        return ""
    if model.method == "soft":
        return f" (λ = {_num(model.rule.lam, 2)}" + (": збігається з базовим)" if model.rule.lam == 0 else ")")
    if model.method == "veto":
        return f" (δ = {_num(model.policy.delta, 2)})" if np.isfinite(model.policy.delta) else " (δ = ∞: вимкнене)"
    return ""


def _ci(low: float, high: float, fmt: Callable) -> str:
    return f"[{fmt(low)}; {fmt(high)}]" if np.isfinite(low) and np.isfinite(high) else "—"


def _signed(v: float, fmt: Callable) -> str:
    return ("+" if v > 0 else "") + fmt(v) if np.isfinite(v) else "—"


def selection_table_lines(table: pd.DataFrame, title: str, backbone_col: bool = False) -> list[str]:
    """Markdown table of decision-split cross-validation results of the abstention rules."""
    if table is None or len(table) == 0:
        return []
    t = table.sort_values(["cv_aurc"]).copy()
    head = "| " + ("Шлях B | " if backbone_col else "") + "Ознаки поєднання | Правило відмови | AURC (перехр. перевірка) ↓ | " \
           "Δ з «лише впевненість» ± SE | Частка блоків, де краще | У межах 1 SE від найнижчого |"
    sep = "|" + "---|" * (2 + backbone_col) + "---:|---:|---:|---:|"
    body = []
    for r in t.itertuples(index=False):
        mark = " ✔" if getattr(r, "selected", False) else ""
        diff = "—" if r.uncertainty == "confidence" else \
            f"{_signed(r.diff_vs_confidence, lambda v: _num(v, 4))} ± {_num(r.diff_vs_confidence_se, 4)}"
        share = "—" if r.uncertainty == "confidence" else _pct(r.share_folds_better, 0)
        near = getattr(r, "within_one_se", None)
        near = "—" if near is None or (isinstance(near, float) and np.isnan(near)) else ("так" if near else "ні")
        body.append("| " + (f"{PATH_B_BACKBONE_UK.get(r.backbone, r.backbone)} | " if backbone_col else "")
                    + f"{_cell(FEATURE_SET_UK.get(r.features, r.features))} | {_cell(UNCERTAINTY_UK.get(r.uncertainty, r.uncertainty))}{mark} "
                    f"| {_num(r.cv_aurc, 4)} | {diff} | {share} | {near} |")
    return [title, "", head, sep, *body, ""]


def rule_section_lines(tables: dict, by_key: dict[str, Variant], decision: DecisionModel, main: str,
                       test_splits: list[str]) -> list[str]:
    """Section «Чи допомагає розбіжність шляхів»: every abstention rule against the confidence baseline."""
    unc = tables.get("uncertainty", pd.DataFrame())
    lines = [RULE_SECTION, "",
             "Новизна методу — використати розбіжність прямого шляху і шляху через переклад як сигнал "
             "невизначеності. Порівнюємо кілька правил «Не впевнений» з базовим, яке відмовляється лише за "
             "низькою сукупною впевненістю: система не відповідає там, де найменша ймовірність вибраної відповіді "
             "(для «узгоджено» — p, для «невідповідність» — 1 − p), тобто найбільша оцінена ймовірність помилки. "
             "Це стандартний базовий метод вибіркового передбачення. Усі правила "
             "використовують те саме поєднання шляхів, тож різниця між ними — лише в тому, на яких парах система "
             "відмовляється відповідати. Параметри кожного правила (δ, λ, ваги моделі помилок, поріг відмови) "
             "підібрано лише на калібрувальній вибірці; тестові вибірки використано один раз для звіту.", "",
             "- **жорстке вето** — «Не впевнений», якщо |pA − pB| > δ (старе правило);",
             "- **м'яке правило** — невизначеність = (1 − впевненість) + λ · розбіжність; λ = 0 означає базовий метод;",
             "- **навчений прогноз помилки** — логістична регресія, яка за впевненістю, розбіжностями шляхів і "
             "впевненістю перекладача передбачає, чи помилиться система (вибіркове передбачення з навченою "
             "невизначеністю); варіант «лише впевненість» показує, скільки дає сама модель без розбіжності.", ""]
    if decision.selection_info:
        lines += selection_table_lines(pd.DataFrame(decision.selection_info),
                                       "### Вибір правила на калібрувальній вибірці")
    if unc.empty:
        return lines
    lines += [RULE_TEST_HEADING, "",
              "AURC — площа під кривою ризик–покриття (менше — краще); «точність за покриття 80 %» — частка "
              "правильних відповідей, якщо система відповідає лише на 80 % найвпевненіших пар; ROC-AUC помилок — "
              "наскільки добре невизначеність правила відрізняє помилки від правильних відповідей (0,5 — ніяк). "
              "У дужках — 95 % бутстреп-інтервали; Δ — різниця з базовим методом (для AURC від'ємна краще, для "
              "точності додатна краще). Позначка ✔ — правило, вибране на калібрувальній вибірці.", ""]
    clean = unc[unc["reference"] != "base_conf"]
    unc = unc[unc["reference"] == "base_conf"]
    for split in [main] + [sp for sp in test_splits if sp != main]:
        part = unc[unc["split"] == split]
        if part.empty:
            continue
        ref = part.iloc[0]
        rows = [("Базовий: лише сукупна впевненість", ref["aurc_ref"], ref.get("aurc_ref_low", np.nan),
                 ref.get("aurc_ref_high", np.nan), np.nan, np.nan, np.nan,
                 ref["selacc_80_ref"], np.nan, np.nan, np.nan, ref["selacc_90_ref"], np.nan, np.nan, np.nan,
                 ref["err_auroc_ref"], ref.get("err_auroc_ref_low", np.nan), ref.get("err_auroc_ref_high", np.nan))]
        seen = set()
        for r in part.itertuples(index=False):
            spec = r.uncertainty
            if r.variant != "full" and spec == decision.uncertainty:
                continue  # the selected rule is shown once, as "full"
            if spec in seen:
                continue
            seen.add(spec)
            name = _cell(UNCERTAINTY_UK.get(spec, spec)) + _rule_param(by_key[r.variant].model) \
                + (" ✔" if r.variant == "full" else "")
            g = r._asdict()
            rows.append((name, g["aurc"], g.get("aurc_low", np.nan), g.get("aurc_high", np.nan), g["diff_aurc"],
                         g.get("diff_aurc_low", np.nan), g.get("diff_aurc_high", np.nan),
                         g["selacc_80"], g.get("diff_selacc_80", np.nan), g.get("diff_selacc_80_low", np.nan),
                         g.get("diff_selacc_80_high", np.nan), g["selacc_90"], g.get("diff_selacc_90", np.nan),
                         g.get("diff_selacc_90_low", np.nan), g.get("diff_selacc_90_high", np.nan),
                         g["err_auroc"], g.get("err_auroc_low", np.nan), g.get("err_auroc_high", np.nan)))
        lines += [f"#### {SPLIT_UK.get(split, split)} ({int(ref['n'])} пар)", "",
                  "| Правило відмови | AURC ↓ | Δ AURC [95 % ДІ] | Точність за покриття 80 % | Δ [95 % ДІ] "
                  "| Точність за покриття 90 % | Δ [95 % ДІ] | ROC-AUC помилок [95 % ДІ] |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        f4, pp = (lambda v: _num(v, 4)), (lambda v: _pct(v, 1))
        for (name, aurc, alo, ahi, da, dlo, dhi, s80, d80, d80lo, d80hi, s90, d90, d90lo, d90hi, ea, elo, ehi) in rows:
            lines.append(f"| {name} | {f4(aurc)} {_ci(alo, ahi, f4)} | "
                         + ("—" if not np.isfinite(da) else f"{_signed(da, f4)} {_ci(dlo, dhi, f4)}") + " | "
                         + f"{pp(s80)} | " + ("—" if not np.isfinite(d80) else f"{_signed(d80, pp)} {_ci(d80lo, d80hi, pp)}")
                         + f" | {pp(s90)} | " + ("—" if not np.isfinite(d90) else f"{_signed(d90, pp)} {_ci(d90lo, d90hi, pp)}")
                         + f" | {_num(ea, 3)} {_ci(elo, ehi, lambda v: _num(v, 3))} |")
        lines.append("")

    if not clean.empty:
        names = {"unc_learned_conf_dis": "розбіжності шляхів", "unc_learned_conf_mt": "упевненість перекладача",
                 "unc_learned_conf_dis_mt": "розбіжності шляхів (до моделі, що вже знає впевненість перекладача)"}
        lines += ["#### Чистий внесок сигналу в навчений прогноз помилки", "",
                  "Та сама логістична модель помилок з сигналом і без нього (обидві підібрано на калібрувальній "
                  "вибірці). Δ — «з сигналом» мінус «без нього».", "",
                  "| Вибірка | Що додано | Δ AURC [95 % ДІ] | Δ точності за покриття 80 % [95 % ДІ] "
                  "| Δ точності за покриття 90 % [95 % ДІ] | Δ ROC-AUC помилок [95 % ДІ] |",
                  "|---|---|---:|---:|---:|---:|"]
        f4, pp, f3 = (lambda v: _num(v, 4)), (lambda v: _pct(v, 1)), (lambda v: _num(v, 3))
        for r in clean.itertuples(index=False):
            g = r._asdict()

            def d(name: str, fmt: Callable) -> str:
                return f"{_signed(g[f'diff_{name}'], fmt)} {_ci(g.get(f'diff_{name}_low', np.nan), g.get(f'diff_{name}_high', np.nan), fmt)}"

            lines.append(f"| {SPLIT_UK.get(r.split, r.split)} | {names.get(r.variant, r.variant)} | {d('aurc', f4)} | "
                         f"{d('selacc_80', pp)} | {d('selacc_90', pp)} | {d('err_auroc', f3)} |")
        lines.append("")

    sig = tables.get("signals", pd.DataFrame())
    if not sig.empty:
        lines += ["### Які сигнали знаходять помилки", "",
                  "ROC-AUC кожного сигналу для пошуку помилок поєднання A + B (1 — ідеально, 0,5 — випадково). "
                  "Стовпець «за однакової впевненості» рахує те саме всередині десяти груп пар з однаковою "
                  "сукупною впевненістю: якщо він близький до 0,5, сигнал не додає нічого понад саму впевненість.", "",
                  "| Вибірка | Сигнал | Помилок / пар | ROC-AUC [95 % ДІ] | За однакової впевненості [95 % ДІ] |",
                  "|---|---|---:|---:|---:|"]
        f3 = lambda v: _num(v, 3)  # noqa: E731
        for r in sig.itertuples(index=False):
            cond = "—" if not np.isfinite(r.cond_auroc) else f"{f3(r.cond_auroc)} {_ci(r.cond_auroc_low, r.cond_auroc_high, f3)}"
            lines.append(f"| {SPLIT_UK.get(r.split, r.split)} | {_cell(r.signal_uk)} | {r.n_errors} / {r.n} | "
                         f"{f3(r.auroc)} {_ci(r.auroc_low, r.auroc_high, f3)} | {cond} |")
        lines.append("")

    tr = tables.get("traps", pd.DataFrame())
    if not tr.empty:
        allt = tr[(tr["split"] == "all_test") & (tr["group"] == TRAP_TYPE)]
        keys = ["base_conf", "full"] + [unc_key(s) for s in CANDIDATE_UNCERTAINTY
                                        if s not in ("confidence", decision.uncertainty)]
        allt = allt.set_index("variant").reindex([k for k in keys if k in set(allt["variant"])])
        if len(allt):
            none = tr[(tr["split"] == "all_test") & (tr["group"] == "none")].set_index("variant")
            lines += ["### Пастки перекладу: чи каже система «Не впевнений»", "",
                      f"Пасток перекладу в тестових вибірках: {int(allt['n'].iloc[0])}. Бажана відповідь — "
                      "«Не впевнений». Для порівняння — частка «Не впевнений» на правильних описах тих самих вибірок "
                      "(чим вона нижча, тим менше зайвих відмов).", "",
                      "| Правило | «Не впевнений» на пастках | з них через розбіжність шляхів | через непевний переклад "
                      "| «Не впевнений» на правильних описах |", "|---|---:|---:|---:|---:|"]
            for k, r in allt.iterrows():
                name = ("Базовий: лише сукупна впевненість" if k == "base_conf" else
                        _cell(UNCERTAINTY_UK.get(by_key[k].model.uncertainty, k)) + _rule_param(by_key[k].model)
                        + (" ✔" if k == "full" else ""))
                lines.append(f"| {name} | {_pct(r['share_unsure'])} | {_pct(r.get('unsure_by_disagreement', np.nan))} | "
                             f"{_pct(r.get('unsure_by_translation', np.nan))} | "
                             f"{_pct(none['share_unsure'].get(k, np.nan))} |")
            lines.append("")

    tk = tables.get("trap_kinds", pd.DataFrame())
    if not tk.empty:
        lines += ["Пастки за видами. «Зміна pA» — наскільки прямий шлях змінив оцінку, коли в описі замінили слово "
                  "(шлях B бачить те саме англійське слово, тож його оцінка змінюється лише тоді, коли перекладач "
                  "інакше сформулював іншу частину речення). Якщо прямий шлях не помічає заміни, розбіжності на пастці "
                  "не буде і правило розбіжності не спрацює.", "",
                  "| Вид пастки | Пасток | Зміна pA | Зміна pB | \\|pA − pB\\| на пастці | \\|pA − pB\\| на вихідному описі "
                  "| «Не впевнений»: базовий | «Не впевнений»: вибране | з них через розбіжність |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in tk.itertuples(index=False):
            g = r._asdict()
            lines.append(f"| {r.kind_uk} | {r.n} | {_num(r.mean_abs_dpa, 3)} | {_num(r.mean_abs_dpb, 3)} | "
                         f"{_num(r.mean_dis_trap, 3)} | {_num(r.mean_dis_source, 3)} | "
                         f"{_pct(g.get('unsure_base_conf', np.nan))} | {_pct(g.get('unsure_full', np.nan))} | "
                         f"{_pct(g.get('unsure_full_by_disagreement', np.nan))} |")
        lines.append("")

    ns = tables.get("negtype_signals", pd.DataFrame())
    if not ns.empty:
        lines += ["### Де розбіжність допомагає: за типами пар", "",
                  "Частка помилок поєднання A + B за типами пар і ROC-AUC, з яким невизначеність знаходить ці помилки "
                  "(для кожного типу окремо): «розбіжність» — сам сигнал |logit pA − logit pB|, далі — базовий метод і "
                  "вибране правило. Частки «Не впевнений» — за однакового загального покриття.", ""]
        for split in [main] + [sp for sp in test_splits if sp != main]:
            part = ns[ns["split"] == split]
            if part.empty:
                continue
            order = [t for t in NEG_TYPE_UK if t in set(part["neg_type"])]
            part = part.set_index("neg_type").reindex(order)
            lines += [f"#### {SPLIT_UK.get(split, split)}", "",
                      "| Тип пари | Пар | Помилок A + B | ROC-AUC: розбіжність | ROC-AUC: базовий | ROC-AUC: вибране правило "
                      "| «Не впевнений»: базовий | «Не впевнений»: вибране |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for nt, r in part.iterrows():
                lines.append(f"| {NEG_TYPE_UK.get(nt, nt)} | {int(r['n'])} | {_pct(r['error_rate'])} | "
                             f"{_num(r['auroc_dis_logit'], 3)} | {_num(r.get('auroc_base_conf', np.nan), 3)} | "
                             f"{_num(r.get('auroc_full', np.nan), 3)} | {_pct(r.get('unsure_base_conf', np.nan))} | "
                             f"{_pct(r.get('unsure_full', np.nan))} |")
            lines.append("")
    return lines


SHORT_UK = {"path_A": "шлях A", "path_B": "шлях B"}
GENITIVE_UK = {"path_A": "шляху A", "path_B": "шляху B"}


def _boot_row(boot: pd.DataFrame, split: str, variant: str, reference: str) -> pd.Series | None:
    if boot.empty:
        return None
    rows = boot[(boot["split"] == split) & (boot["variant"] == variant) & (boot["reference"] == reference)]
    return rows.iloc[0] if len(rows) else None


def _conclusions(tables: dict, main: str, by_key: dict[str, Variant], decision: DecisionModel) -> list[str]:
    m = tables["main"]
    m = m[m["split"] == main].set_index("variant")
    out = []
    singles = [k for k in ("path_A", "path_B") if k in m.index]
    if singles and "fusion" in m.index:
        best = max(singles, key=lambda k: m.loc[k, "roc_auc"])
        diff = m.loc["fusion", "roc_auc"] - m.loc[best, "roc_auc"]
        out.append(f"- Поєднання шляхів дає ROC-AUC {_num(m.loc['fusion', 'roc_auc'], 3)} проти "
                   f"{_num(m.loc[best, 'roc_auc'], 3)} у кращого окремого шляху ({SHORT_UK[best]}); "
                   f"різниця {'+' if diff >= 0 else ''}{_num(diff, 3)}.")
    for zs, tr in (("zs_A", "path_A"), ("zs_B", "path_B")):
        if zs in m.index and tr in m.index:
            out.append(f"- Донавчання змінило точність {GENITIVE_UK[tr]} з {_pct(m.loc[zs, 'accuracy'])} "
                       f"до {_pct(m.loc[tr, 'accuracy'])} (ROC-AUC з {_num(m.loc[zs, 'roc_auc'], 3)} "
                       f"до {_num(m.loc[tr, 'roc_auc'], 3)}).")
    if "full" in m.index:
        f = m.loc["full"]
        out.append(f"- Метод (правило «Не впевнений»: {UNCERTAINTY_UK.get(decision.uncertainty, decision.uncertainty)}) "
                   f"відповідає на {_pct(f['coverage'])} пар із точністю {_pct(f['selective_accuracy'])} "
                   f"(без відмов — {_pct(f['accuracy'])}).")
        for base in ("base_conf", "base_dis", "msp_A", "msp_B", "base_avg"):
            if base not in m.index:
                continue
            b = m.loc[base]
            diff = b["aurc"] - f["aurc"]
            verdict = ("у методу нижчий (кращий) AURC" if diff > 1e-4 else
                       "у методу вищий (гірший) AURC" if diff < -1e-4 else "AURC практично однаковий")
            out.append(f"- Проти варіанта «{by_key[base].name_uk}»: {verdict} — {_num(f['aurc'], 4)} проти "
                       f"{_num(b['aurc'], 4)}; вибіркова точність {_pct(f['selective_accuracy'])} проти "
                       f"{_pct(b['selective_accuracy'])} за покриття {_pct(f['coverage'])} і {_pct(b['coverage'])}.")
    boot = tables["bootstrap"]
    r = _boot_row(boot, main, "base_conf", "full")
    veto_rule = decision.method in ("veto", "confidence")
    if r is not None and decision.method == "confidence":
        out.append("- Для методу на калібрувальній вибірці вибрано саме базову відмову за ймовірністю передбаченого "
                   "класу, тож метод і базовий тут збігаються; правила, що використовують розбіжність шляхів, порівняно "
                   "з ним у розділі «Чи допомагає розбіжність шляхів».")
    elif r is not None and veto_rule and not np.isfinite(decision.policy.delta):
        out.append("- На калібрувальній вибірці для методу підібрано δ = ∞: правило розбіжності вимкнене, тож "
                   "метод тут збігається з базовим за сукупною впевненістю.")
    elif r is not None:
        sig = significance_uk(r["diff_aurc_ci_low"], r["diff_aurc_ci_high"], "методу", "базового методу")
        out.append(f"- Різниця AURC із базовим методом за сукупною впевненістю ({_num(r['diff_aurc'], 4)}) "
                   f"{sig} за бутстрепом пар (95 % ДІ [{_num(r['diff_aurc_ci_low'], 4)}; "
                   f"{_num(r['diff_aurc_ci_high'], 4)}]). Це висновок для одного навчання; випадковість самого "
                   "донавчання бутстреп не враховує.")
    clean = clean_comparison(set(m.index))
    policy = tables["policy"].set_index("variant") if "variant" in tables["policy"] else pd.DataFrame()
    if clean and decision.method != "confidence":
        base, method = clean
        prefix = "- Чистий тест сигналу розбіжності (поєднання лише за pA і pB, тож |pA − pB| не входить в ознаки): "
        delta = policy["delta"].get(method, np.nan) if "delta" in policy else np.nan
        if not veto_rule:
            out.append(prefix + "вибране правило не є вето за розбіжністю, тож порівняння всіх правил з розбіжністю і "
                       "без неї наведено в розділі «Чи допомагає розбіжність шляхів».")
        elif np.isinf(delta):
            out.append(prefix + "на калібрувальній вибірці правило розбіжності не зменшило ризик, тому підібрано "
                       "δ = ∞ (правило вимкнене) і метод збігається з відмовою лише за впевненістю "
                       f"(AURC {_num(m.loc[method, 'aurc'], 4)}). Користі від розбіжності цей тест не виявив.")
        else:
            r = _boot_row(boot, main, base, method)
            diff = m.loc[base, "aurc"] - m.loc[method, "aurc"]
            text = (prefix + f"δ = {_num(delta, 3)}; AURC з правилом розбіжності {_num(m.loc[method, 'aurc'], 4)} "
                    f"проти {_num(m.loc[base, 'aurc'], 4)} без нього (різниця {'+' if diff >= 0 else ''}{_num(diff, 4)}")
            if r is not None:
                sig = significance_uk(r["diff_aurc_ci_low"], r["diff_aurc_ci_high"], "правила розбіжності",
                                      "відмови лише за впевненістю")
                text += f"; {sig}, 95 % ДІ [{_num(r['diff_aurc_ci_low'], 4)}; {_num(r['diff_aurc_ci_high'], 4)}]"
            out.append(text + ").")
    if {"base_conf_2f", "base_conf_4f"} <= set(m.index):
        out.append(f"- Набір ознак поєднання (для методу вибрано {FEATURE_SET_UK[decision.features]}): відмова за "
                   f"впевненістю дає AURC {_num(m.loc['base_conf_4f', 'aurc'], 4)} на чотирьох ознаках і "
                   f"{_num(m.loc['base_conf_2f', 'aurc'], 4)} лише на pA, pB.")
    for base, method in (same_fusion_pairs(set(m.index)) if decision.method != "confidence" else []):
        r = _boot_row(boot, main, base, method)
        if r is None or base not in m.index or method not in m.index:
            continue
        fs = next((k for k, sfx in FEATURE_SUFFIX.items() if base.endswith(sfx)), None)
        sig = significance_uk(r["diff_aurc_ci_low"], r["diff_aurc_ci_high"], "правила методу", "базової відмови")
        out.append(f"- Те саме поєднання на ознаках {FEATURE_SET_UK.get(fs, fs)}: правило методу дає AURC "
                   f"{_num(m.loc[method, 'aurc'], 4)}, базова відмова за ймовірністю передбаченого класу — "
                   f"{_num(m.loc[base, 'aurc'], 4)} (різниця «базова − метод» {_num(r['diff_aurc'], 4)}, 95 % ДІ "
                   f"[{_num(r['diff_aurc_ci_low'], 4)}; {_num(r['diff_aurc_ci_high'], 4)}]; {sig}).")
    tr = tables["traps"]
    if not tr.empty:
        allt = tr[(tr["split"] == "all_test")].set_index(["group", "variant"])
        if (TRAP_TYPE, "full") in allt.index and ("none", "full") in allt.index:
            out.append(f"- На пастках перекладу метод каже «Не впевнений» у "
                       f"{_pct(allt.loc[(TRAP_TYPE, 'full'), 'share_unsure'])} випадків, на правильних описах — у "
                       f"{_pct(allt.loc[('none', 'full'), 'share_unsure'])}"
                       + (f"; базовий за сукупною впевненістю — у {_pct(allt.loc[(TRAP_TYPE, 'base_conf'), 'share_unsure'])}"
                          if (TRAP_TYPE, "base_conf") in allt.index else "") + ".")
    dis = tables["disagreement"]
    if not dis.empty:
        d = dis[dis["split"] == main].set_index("group")
        if {"fusion_wrong", "fusion_correct"} <= set(d.index):
            out.append(f"- Середня розбіжність шляхів на помилкових рішеннях A + B — "
                       f"{_num(d.loc['fusion_wrong', 'mean_disagreement'], 3)}, на правильних — "
                       f"{_num(d.loc['fusion_correct', 'mean_disagreement'], 3)}.")
    return out


def _mt_quality_lines(results_dir: Path) -> list[str]:
    """Section about NLLB translation quality when ``mt_quality.csv`` (written by run_all) is present."""
    path = Path(results_dir) / "mt_quality.csv"
    if not path.exists():
        return []
    mt = pd.read_csv(path)
    lines = ["## Якість машинного перекладу (NLLB-200, українська → англійська)", "",
             "Еталон — людський англійський опис того самого фото з Multi30K. Перекладач не донавчали.", "",
             "| Тестова частина | Речень | BLEU | chrF |", "|---|---:|---:|---:|"]
    for r in mt.itertuples(index=False):
        lines.append(f"| {MT_SPLIT_UK.get(r.split, r.split)} | {r.sentences} | {_num(r.bleu)} | {_num(r.chrf)} |")
    return lines + [""]


# ---------------------------------------------------------------------------- several training seeds
SEED_METRICS = ("accuracy", "roc_auc", "coverage", "selective_accuracy", "aurc")


def summarize_seeds(runs: dict[int, dict], results_dir: str | Path = RESULTS) -> list[str]:
    """Aggregate evaluate_all results of several training seeds (same data, same pairs).

    Writes metrics_seeds.csv (mean and standard deviation per split and variant) and
    metrics_seed_tests.csv (every bootstrap comparison per seed). A difference counts as significant
    only if it has the same sign in every seed and its bootstrap interval excludes zero in each.
    Returns the Ukrainian Markdown section for summary.md.
    """
    results_dir = Path(results_dir)
    seeds = sorted(runs)
    main_all = pd.concat([runs[s]["main"].assign(seed=s) for s in seeds], ignore_index=True)
    agg = main_all.groupby(["split", "variant"], sort=False).agg(
        **{f"{m}_{f}": (m, f) for m in SEED_METRICS for f in ("mean", "std")}, n_seeds=("seed", "nunique")
    ).reset_index()
    agg.insert(2, "name_uk", agg["variant"].map(lambda k: VARIANT_NAMES_UK.get(k, k)))
    agg["seeds"] = ", ".join(map(str, seeds))
    agg.to_csv(results_dir / "metrics_seeds.csv", index=False)

    boots = [runs[s]["bootstrap"].assign(seed=s) for s in seeds if not runs[s]["bootstrap"].empty]
    tests = pd.DataFrame()
    if boots:
        b = pd.concat(boots, ignore_index=True)
        b = b[b["variant"] != b["reference"]]
        rows = []
        for (split, var, ref), g in b.groupby(["split", "variant", "reference"], sort=False):
            pos, neg = (g["diff_aurc"] > 0).all(), (g["diff_aurc"] < 0).all()
            sig = len(g) == len(seeds) and ((pos and (g["diff_aurc_ci_low"] > 0).all())
                                            or (neg and (g["diff_aurc_ci_high"] < 0).all()))
            rows.append({"split": split, "variant": var, "reference": ref, "n_seeds": len(g),
                         "diff_aurc_mean": g["diff_aurc"].mean(), "diff_aurc_std": g["diff_aurc"].std(),
                         "diff_aurc_by_seed": "; ".join(f"{s}: {d:+.4f}" for s, d in zip(g["seed"], g["diff_aurc"])),
                         "same_sign": bool(pos or neg), "significant_all_seeds": bool(sig),
                         "better": ("reference" if pos else "variant" if neg else
                                    "equal" if (g["diff_aurc"] == 0).all() else "mixed")})
        tests = pd.DataFrame(rows)
        tests.to_csv(results_dir / "metrics_seed_tests.csv", index=False)

    return seed_section_lines(agg, tests)


def seed_section_lines(agg: pd.DataFrame, tests: pd.DataFrame) -> list[str]:
    """Ukrainian Markdown section of summary.md from metrics_seeds.csv / metrics_seed_tests.csv tables."""
    seeds = str(agg["seeds"].iloc[0])
    n = int(agg["n_seeds"].max())
    noun = "зерно" if n % 10 == 1 and n % 100 != 11 else (
        "зерна" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else "зерен")
    main_split = MAIN_SPLIT if MAIN_SPLIT in set(agg["split"]) else agg["split"].iloc[0]
    pm = lambda mean, std, fmt: f"{fmt(mean)} ± {fmt(std)}" if np.isfinite(std) else fmt(mean)  # noqa: E731
    lines = [f"## Стабільність за зернами навчання ({n} {noun}: {seeds})", "",
             "Дані й пари однакові, змінюється лише зерно донавчання шляхів A і B (а отже, і модуль рішень). "
             "Подано середнє ± стандартне відхилення між зернами. Різницю вважаємо значущою, лише якщо вона "
             "має той самий знак для кожного зерна і 95 % бутстреп-інтервал не містить нуля для кожного зерна.", ""]
    for split in [main_split] + [sp for sp in agg["split"].unique() if sp != main_split]:
        part = agg[agg["split"] == split]
        lines += [f"### {SPLIT_UK.get(split, split)}", "",
                  "| Варіант | Точність | ROC-AUC | Покриття | Вибіркова точність | AURC ↓ |",
                  "|---|---:|---:|---:|---:|---:|"]
        for r in part.itertuples(index=False):
            lines.append("| " + " | ".join([
                VARIANT_NAMES_UK.get(r.variant, r.variant), pm(r.accuracy_mean, r.accuracy_std, _pct),
                pm(r.roc_auc_mean, r.roc_auc_std, lambda v: _num(v, 3)), pm(r.coverage_mean, r.coverage_std, _pct),
                pm(r.selective_accuracy_mean, r.selective_accuracy_std, _pct),
                pm(r.aurc_mean, r.aurc_std, lambda v: _num(v, 4))]) + " |")
        lines.append("")
        t = tests[tests["split"] == split] if not tests.empty else tests
        if not t.empty:
            lines += ["| Варіант | Порівнюємо з | Δ AURC за зернами | Висновок |", "|---|---|---|---|"]
            for r in t.itertuples(index=False):
                if r.significant_all_seeds:
                    verdict = ("значуща на користь варіанта з другого стовпця" if r.better == "reference"
                               else "значуща на користь варіанта з першого стовпця")
                elif r.better == "equal":
                    verdict = "варіанти збігаються"
                elif r.same_sign:
                    verdict = "той самий знак, але не для всіх зерен значуща"
                else:
                    verdict = "знак залежить від зерна — висновку немає"
                lines.append(f"| {VARIANT_NAMES_UK.get(r.variant, r.variant)} | {VARIANT_NAMES_UK.get(r.reference, r.reference)} "
                             f"| {str(r.diff_aurc_by_seed).replace('.', ',')} | {verdict} |")
            lines.append("")
    return lines


def _seed_lines_from_files(results_dir: Path) -> list[str]:
    """The seed section, rebuilt from the CSV files a multi-seed run_all left in ``results_dir``."""
    path = Path(results_dir) / "metrics_seeds.csv"
    if not path.exists():
        return []
    tests_path = path.with_name("metrics_seed_tests.csv")
    tests = pd.read_csv(tests_path) if tests_path.exists() else pd.DataFrame()
    return seed_section_lines(pd.read_csv(path), tests)


# ---------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate all variants of the two-path method.")
    parser.add_argument("--scores", required=True, type=Path,
                        help="parquet/csv with pairs and columns pA, pB (+ optional pA_zs, pB_zs)")
    parser.add_argument("--decision", type=Path, default=None, help="decision.joblib (default: checkpoints)")
    parser.add_argument("--fit-decision", action="store_true", help="fit the decision model on the decision split first")
    parser.add_argument("--variant", default="logreg", choices=("logreg", "mlp"))
    parser.add_argument("--target-coverage", type=float, default=0.8)
    parser.add_argument("--max-risk", type=float, default=None)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--figures-dir", type=Path, default=None, help="default: <results-dir>/figures")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    scores = pd.read_parquet(args.scores) if args.scores.suffix == ".parquet" else pd.read_csv(args.scores)
    if args.fit_decision:
        decision = fit_decision_model(scores, variant=args.variant, max_risk=args.max_risk,
                                      target_coverage=args.target_coverage,
                                      save_path=args.decision or DECISION_PATH)
    else:
        decision = DecisionModel.load(args.decision) if args.decision else DecisionModel.load_or_default()
    res = evaluate_all(scores, decision, results_dir=args.results_dir,
                       figures_dir=args.figures_dir or args.results_dir / FIGURES.name, n_boot=args.n_boot)
    log.info("Summary: %s; figures: %d", res["summary_path"], len(res["figures"]))


if __name__ == "__main__":
    main()
