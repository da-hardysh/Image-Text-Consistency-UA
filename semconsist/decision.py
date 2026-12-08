"""Decision module: fuses the two paths and decides when to answer "unsure".

Path A (image + Ukrainian text, SigLIP 2) and path B (image + English translation, CLIP or SigLIP 2)
each give P(consistent). The fusion model maps the features of one of two feature sets -
"full" [pA, pB, |pA - pB|, pA * pB] or "probs" [pA, pB] - to the final probability; with
``features="auto"`` the set is chosen by cross-validated AURC on the ``decision`` split.

The abstention ("unsure") rule is one of (``uncertainty``), all tuned on the ``decision`` split:

* ``"confidence"`` - baseline: abstain on the pairs whose predicted class is the least probable, i.e. the
  highest estimated error probability (the standard maximum-probability baseline of selective prediction:
  conf = p if p >= threshold else 1 - p for the calibrated fused probability p);
* ``"veto"`` - hard disagreement veto: |pA - pB| > delta -> "unsure", otherwise the gray zone;
* ``"soft:<feature>"`` - soft uncertainty u = (1 - conf) + lambda * D, where conf is the probability of the
  predicted class (see above) and D a disagreement feature (``dis_prob`` = |pA - pB|, ``dis_logit`` = the same on
  the logit scale, ``dis_cal`` = |pA - pB| after calibrating each path on the decision split (Platt scaling;
  removes a systematic offset between the paths), ``dis_clause`` = the largest clause-level |pA - pB|);
  both terms are standardised and lambda is tuned by AURC on out-of-fold predictions of the decision split
  (lambda = 0 is the baseline);
* ``"learned:<groups>"`` - a logistic regression that predicts whether the fused verdict is wrong (selective
  prediction with a learned uncertainty) from groups of features: ``conf`` (probability of the predicted
  class, signed margin p - threshold), ``dis``
  (dis_prob, dis_logit, dis_signed, dis_cal, dis_clause) and ``mt`` (NLLB translation confidence); it is
  fitted on out-of-fold fused predictions of the decision split.

The confidence of the predicted class replaced the distance |p - threshold| on 2026-10-14: with a threshold
below 0.5 that distance ranks every p near 1 above every p near 0, although "consistent" verdicts are wrong
more often, which made the baseline artificially weak. Decision files saved before (format < 4) keep the
distance so that their verdicts do not change.

For soft and learned rules the pair is answered iff u <= cut, where cut gives the target coverage on the
decision split. :func:`select_configuration` compares rules (and Path B backbones) by cross-validated AURC
on the decision split only. Extra inputs (``dis_clause_max``, ``mt_logprob``) are described in
:mod:`semconsist.features`; :meth:`DecisionModel.required_extra` lists what a model needs.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np

from semconsist.config import CHECKPOINTS, LABEL_CONSISTENT, LABEL_INCONSISTENT, SEED, VERDICTS, VERDICTS_UK
from semconsist.features import disagreement_features, extra_subset

log = logging.getLogger(__name__)

DECISION_PATH = CHECKPOINTS / "decision.joblib"
# Fusion + policy fitted on the zero-shot scores; used by the web app when no path checkpoint exists.
DECISION_ZERO_SHOT_PATH = CHECKPOINTS / "decision_zero_shot.joblib"
DEFAULT_DELTA = 0.35
DEFAULT_GRAY_ZONE = (0.4, 0.6)
AGREEMENT_GAP = 0.2  # below this |pA - pB| the explanation calls the paths "in agreement"
FEATURE_SETS = {
    "full": ("p_a", "p_b", "disagreement", "p_a_x_p_b"),
    "probs": ("p_a", "p_b"),
}
FEATURE_NAMES = FEATURE_SETS["full"]
VARIANTS = ("logreg", "mlp")
_FORMAT_VERSION = 4  # 4: confidence of the predicted class instead of |p - threshold|

UNCERTAINTY_METHODS = ("confidence", "veto", "soft", "learned")
SOFT_FEATURES = ("dis_prob", "dis_logit", "dis_cal", "dis_clause")
LEARNED_GROUPS = {
    "conf": ("margin", "signed_margin"),
    "dis": ("dis_prob", "dis_logit", "dis_signed", "dis_cal", "dis_clause"),
    "mt": ("mt_logprob",),
}
# Candidates compared on the decision split (in order of simplicity: earlier wins ties).
CANDIDATE_UNCERTAINTY = ("confidence", "veto", "soft:dis_prob", "soft:dis_logit", "soft:dis_cal", "soft:dis_clause",
                         "learned:conf", "learned:conf+dis", "learned:conf+mt", "learned:conf+dis+mt")
SOFT_LAMBDAS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0)
# Inputs of an uncertainty rule that need an extra feature (see semconsist.features).
_INPUT_EXTRA = {"dis_clause": "dis_clause_max", "mt_logprob": "mt_logprob"}
_DISAGREEMENT_INPUTS = ("dis_prob", "dis_logit", "dis_signed", "dis_cal", "dis_clause")
UNCERTAINTY_UK = {
    "confidence": "лише сукупна впевненість (базовий)",
    "veto": "жорстке вето за розбіжністю |pA − pB| > δ + сіра зона",
    "soft:dis_prob": "м'яка: (1 − впевненість) + λ·|pA − pB|",
    "soft:dis_logit": "м'яка: (1 − впевненість) + λ·|logit pA − logit pB|",
    "soft:dis_cal": "м'яка: (1 − впевненість) + λ·|pA − pB| після калібрування кожного шляху",
    "soft:dis_clause": "м'яка: (1 − впевненість) + λ·найбільша розбіжність серед частин опису",
    "learned:conf": "навчений прогноз помилки: лише впевненість",
    "learned:conf+dis": "навчений прогноз помилки: впевненість + розбіжності шляхів",
    "learned:conf+mt": "навчений прогноз помилки: впевненість + упевненість перекладача",
    "learned:conf+dis+mt": "навчений прогноз помилки: впевненість + розбіжності + упевненість перекладача",
}


def parse_uncertainty(spec: str) -> tuple[str, tuple[str, ...]]:
    """(method, inputs) of an uncertainty spec such as "veto", "soft:dis_logit" or "learned:conf+dis"."""
    method, _, arg = str(spec).partition(":")
    if method in ("confidence", "veto"):
        if arg:
            raise ValueError(f"{method!r} takes no argument: {spec!r}")
        return method, (() if method == "confidence" else ("dis_prob",))
    if method == "soft":
        if arg not in SOFT_FEATURES:
            raise ValueError(f"soft rule needs one of {SOFT_FEATURES}: {spec!r}")
        return method, ("margin", arg)
    if method == "learned":
        groups = arg.split("+") if arg else list(LEARNED_GROUPS)
        unknown = [g for g in groups if g not in LEARNED_GROUPS]
        if unknown or "conf" not in groups:
            raise ValueError(f"learned rule takes '+'-joined groups of {tuple(LEARNED_GROUPS)} including 'conf': {spec!r}")
        return method, tuple(f for g in LEARNED_GROUPS if g in groups for f in LEARNED_GROUPS[g])
    raise ValueError(f"Unknown uncertainty rule {spec!r}; methods: {UNCERTAINTY_METHODS}")


def fit_path_calibration(p_a: Any, p_b: Any, y: Any) -> dict[str, list[float]]:
    """Platt scaling of each path on labelled pairs: P(consistent) = sigmoid(w * logit(p) + c) -> {path: [w, c]}."""
    from sklearn.linear_model import LogisticRegression

    from semconsist.features import logit

    a, b = _pair(p_a, p_b)
    y = np.asarray(y).reshape(-1)
    keep = np.isin(y, (LABEL_CONSISTENT, LABEL_INCONSISTENT))
    out = {}
    for name, p in (("a", a), ("b", b)):
        lr = LogisticRegression(C=1e4, max_iter=1000).fit(logit(p[keep]).reshape(-1, 1), y[keep] == LABEL_CONSISTENT)
        out[name] = [float(lr.coef_[0, 0]), float(lr.intercept_[0])]
    return out


def calibrated_disagreement(p_a: Any, p_b: Any, calib: Mapping[str, Any] | None) -> np.ndarray:
    """|pA - pB| after Platt scaling of each path (``calib`` from :func:`fit_path_calibration`)."""
    from semconsist.features import logit

    a, b = _pair(p_a, p_b)
    if not calib:
        return np.abs(a - b)
    (wa, ca), (wb, cb) = calib["a"], calib["b"]
    return np.abs(1 / (1 + np.exp(-(wa * logit(a) + ca))) - 1 / (1 + np.exp(-(wb * logit(b) + cb))))


CONFIDENCE_KINDS = ("msp", "distance")


def predicted_confidence(p: Any, threshold: Any, kind: str = "msp") -> np.ndarray:
    """Confidence of the verdict that ``p`` (P(consistent)) gives at ``threshold``.

    "msp" (default): the probability of the predicted class, p if p >= threshold else 1 - p; for a calibrated
    p (the fusion is a logistic regression fitted on the decision split) 1 - msp estimates the error
    probability, so ranking by it is the standard maximum-probability baseline. "distance": |p - threshold|,
    used by decision files saved before format 4.
    """
    p = np.asarray(p, dtype=float).reshape(-1)
    t = np.broadcast_to(np.asarray(threshold, dtype=float), p.shape)
    if kind == "distance":
        return np.abs(p - t)
    if kind != "msp":
        raise ValueError(f"confidence kind must be one of {CONFIDENCE_KINDS}")
    return np.where(p >= t, p, 1.0 - p)


def uncertainty_inputs(p_a: Any, p_b: Any, p_final: Any, threshold: Any, extra: Mapping[str, Any] | None,
                       defaults: Mapping[str, float] | None = None,
                       calib: Mapping[str, Any] | None = None, confidence: str = "msp") -> dict[str, np.ndarray]:
    """Every input an uncertainty rule may use, for arrays of pairs.

    margin = the confidence of the predicted class (:func:`predicted_confidence`, kind ``confidence``),
    signed_margin = p_final - threshold, the disagreement
    features of :func:`semconsist.features.disagreement_features`, dis_cal (|pA - pB| of the paths calibrated
    with ``calib``; |pA - pB| without it), dis_clause (extra ``dis_clause_max``, |pA - pB| when unknown) and
    mt_logprob (extra ``mt_logprob``, ``defaults["mt_logprob"]`` when unknown).
    """
    a, b = _pair(p_a, p_b)
    p = np.asarray(p_final, dtype=float).reshape(-1)
    t = np.broadcast_to(np.asarray(threshold, dtype=float), p.shape)
    out = {"margin": predicted_confidence(p, t, confidence), "signed_margin": p - t, **disagreement_features(a, b),
           "dis_cal": calibrated_disagreement(a, b, calib)}
    extra = extra or {}

    def column(name: str, fallback: np.ndarray) -> np.ndarray:
        if name not in extra or extra[name] is None:
            return fallback.copy()
        v = np.broadcast_to(np.asarray(extra[name], dtype=float).reshape(-1), a.shape).copy()
        bad = ~np.isfinite(v)
        v[bad] = fallback[bad]
        return v

    out["dis_clause"] = column("dis_clause_max", out["dis_prob"])
    mt_default = float((defaults or {}).get("mt_logprob", 0.0))
    out["mt_logprob"] = column("mt_logprob", np.full(a.shape, mt_default))
    return out


def ranking_aurc(uncertainty: np.ndarray, errors: np.ndarray, margin: np.ndarray) -> float:
    """AURC when answering the least uncertain pairs first (ties -> larger margin first)."""
    order = np.lexsort((-np.asarray(margin, float), np.asarray(uncertainty, float)))
    e = np.asarray(errors, float)[order]
    return float(np.mean(np.cumsum(e) / np.arange(1, e.size + 1))) if e.size else float("nan")


@dataclass
class UncertaintyRule:
    """Fitted soft / learned abstention rule: raw score u (higher = less certain), answered iff u <= cut."""

    spec: str = "veto"
    lam: float = 0.0
    scale_margin: float = 1.0
    scale_dis: float = 1.0
    estimator: Any = None
    cut: float = float("inf")
    defaults: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    calib: dict = field(default_factory=dict)  # per-path Platt scaling used by dis_cal
    confidence: str = "msp"  # how "margin" is computed (predicted_confidence); "distance" in old files

    @property
    def method(self) -> str:
        return parse_uncertainty(self.spec)[0]

    @property
    def inputs(self) -> tuple[str, ...]:
        return parse_uncertainty(self.spec)[1]

    def raw(self, x: Mapping[str, np.ndarray]) -> np.ndarray:
        method, inputs = parse_uncertainty(self.spec)
        if method == "soft":
            return -x["margin"] / self.scale_margin + self.lam * x[inputs[1]] / self.scale_dis
        if method == "learned" and self.estimator is not None:
            return self.estimator.predict_proba(np.column_stack([x[f] for f in inputs]))[:, 1]
        return -x["margin"]

    def required_extra(self) -> list[str]:
        method, inputs = parse_uncertainty(self.spec)
        if method in ("confidence", "veto"):
            return []
        return sorted({_INPUT_EXTRA[f] for f in inputs if f in _INPUT_EXTRA})

    def coefficients(self) -> dict[str, float] | None:
        if self.estimator is None:
            return None
        clf = self.estimator[-1]
        out = dict(zip(self.inputs, map(float, clf.coef_[0])))
        out["intercept"] = float(clf.intercept_[0])
        return out


@dataclass
class Policy:
    """Thresholds of the abstention rule.

    verdict = "unsure"        if |pA - pB| > delta
              "consistent"    if p_final >= tau_high
              "inconsistent"  if p_final <= tau_low
              "unsure"        otherwise (gray zone)
    ``threshold`` is the plain decision boundary used when abstention is switched off;
    tau_low <= threshold <= tau_high always holds. ``conf_cut`` (policies tuned since format 4): the zone is
    "confidence of the predicted class < conf_cut" (:func:`predicted_confidence`), i.e.
    tau_high = max(threshold, conf_cut) and tau_low = min(threshold, 1 - conf_cut); pairs are then ranked by
    that confidence. Without it (older files) they are ranked by |p - threshold| relative to the zone width.
    """

    threshold: float = 0.5
    delta: float = DEFAULT_DELTA
    tau_low: float = DEFAULT_GRAY_ZONE[0]
    tau_high: float = DEFAULT_GRAY_ZONE[1]
    conf_cut: float | None = None

    @classmethod
    def from_confidence(cls, threshold: float, conf_cut: float, delta: float = float("inf")) -> "Policy":
        """Gray zone of the predicted-class confidence: answer iff confidence >= conf_cut."""
        t, c = float(threshold), float(conf_cut)
        return cls(threshold=t, delta=float(delta), tau_low=min(t, 1.0 - c), tau_high=max(t, c), conf_cut=c)

    def __post_init__(self) -> None:
        if not self.tau_low <= self.threshold <= self.tau_high:
            raise ValueError(f"Expected tau_low <= threshold <= tau_high, got {self}")
        if self.delta < 0:
            raise ValueError("delta must be non-negative")


def _as_prob(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if np.isnan(arr).any():
        raise ValueError(f"{name} contains NaN")
    return np.clip(arr, 0.0, 1.0)


def _pair(p_a: Any, p_b: Any) -> tuple[np.ndarray, np.ndarray]:
    a, b = _as_prob(p_a, "p_a"), _as_prob(p_b, "p_b")
    if a.shape != b.shape:
        raise ValueError(f"p_a and p_b differ in length: {a.shape} vs {b.shape}")
    return a, b


def make_features(p_a: Any, p_b: Any, features: str = "full") -> np.ndarray:
    """Feature matrix of a feature set: "full" = [pA, pB, |pA - pB|, pA * pB], "probs" = [pA, pB]."""
    if features not in FEATURE_SETS:
        raise ValueError(f"features must be one of {tuple(FEATURE_SETS)}")
    a, b = _pair(p_a, p_b)
    columns = {"p_a": a, "p_b": b, "disagreement": np.abs(a - b), "p_a_x_p_b": a * b}
    return np.column_stack([columns[name] for name in FEATURE_SETS[features]])


def confidence_aurc(p: np.ndarray, y: np.ndarray, threshold: float) -> float:
    """Area under the risk-coverage curve when answering the most confident verdicts first
    (confidence of the predicted class, :func:`predicted_confidence`)."""
    errors = ((p >= threshold) != (y == LABEL_CONSISTENT)).astype(float)
    e = errors[np.argsort(-predicted_confidence(p, threshold), kind="stable")]
    return float(np.mean(np.cumsum(e) / np.arange(1, e.size + 1)))


def best_threshold(scores: Any, y: Any, n_candidates: int = 201) -> float:
    """Threshold on ``scores`` that maximises accuracy (ties -> closest to the median score)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(y)
    keep = np.isin(y, (LABEL_CONSISTENT, LABEL_INCONSISTENT)) & ~np.isnan(s)
    s, y = s[keep], y[keep] == LABEL_CONSISTENT
    if s.size == 0 or y.all() or (~y).all():
        return 0.5
    cands = np.unique(np.quantile(s, np.linspace(0.0, 1.0, n_candidates)))
    # Midpoints between neighbouring candidates generalise better than the observed values.
    cands = np.unique(np.concatenate([cands, (cands[1:] + cands[:-1]) / 2]))
    acc = ((s[:, None] >= cands[None, :]) == y[:, None]).mean(axis=0)
    best = np.flatnonzero(acc >= acc.max() - 1e-12)
    return float(cands[best[np.argmin(np.abs(cands[best] - np.median(s)))]])


def _pct(x: float) -> str:
    """Probability as a rounded percentage ("34 %")."""
    return f"{round(100 * x)} %"


def _pp(x: float) -> str:
    """Difference of probabilities in percentage points ("47 п. п.")."""
    return f"{round(100 * x)} п. п."


class DecisionModel:
    """Fusion of the two paths + abstention rule.

    ``mode`` is "trained" after :meth:`fit` (or when loaded from disk) and "default"
    for the zero-shot rule (plain average of pA and pB). ``uncertainty`` is the abstention rule
    (see the module docstring); :meth:`calibrate` tunes it on held-out data.
    """

    def __init__(self, variant: str = "logreg", policy: Policy | None = None, seed: int = SEED,
                 features: str = "full", uncertainty: str = "veto"):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        if features not in FEATURE_SETS:
            raise ValueError(f"features must be one of {tuple(FEATURE_SETS)}")
        parse_uncertainty(uncertainty)
        self.variant = variant
        self.seed = seed
        self.features = features
        self.uncertainty = uncertainty
        self.policy = policy or Policy()
        self.rule = UncertaintyRule(spec=uncertainty)
        self.estimator = None
        self.policy_info: dict[str, Any] = {"source": "default"}
        self.feature_info: dict[str, Any] = {}
        self.selection_info: list[dict[str, Any]] = []
        # Backbone of the Path B whose scores the model was fitted on ("siglip2" / "clip"; None = unknown):
        # the web pipeline refuses a decision module fitted on another Path B.
        self.path_b_backbone: str | None = None

    # ------------------------------------------------------------------ construction
    @classmethod
    def default(cls) -> "DecisionModel":
        """Zero-shot rule: p_final = (pA + pB) / 2, delta = 0.35, gray zone (0.4, 0.6)."""
        return cls(policy=Policy.from_confidence(0.5, DEFAULT_GRAY_ZONE[1], delta=DEFAULT_DELTA))

    @property
    def mode(self) -> str:
        return "trained" if self.estimator is not None else "default"

    @property
    def method(self) -> str:
        """Abstention method: "confidence", "veto", "soft" or "learned"."""
        return parse_uncertainty(self.uncertainty)[0]

    @property
    def _scored_rule(self) -> bool:
        return self.method in ("soft", "learned")

    # Shortcuts to the policy thresholds (used by the web pipeline).
    @property
    def threshold(self) -> float:
        return self.policy.threshold

    @property
    def delta(self) -> float:
        return self.policy.delta

    @property
    def tau_low(self) -> float:
        return self.policy.tau_low

    @property
    def tau_high(self) -> float:
        return self.policy.tau_high

    def required_extra(self) -> list[str]:
        """Names of the extra features :meth:`decide` uses (see :func:`semconsist.features.compute_extra`).

        Missing ones are replaced by neutral values, so a decision is always possible, but the pipeline
        should pass all of them for the verdicts the model was evaluated with.
        """
        return self.rule.required_extra()

    def _make_estimator(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        if self.variant == "mlp":
            clf = MLPClassifier(hidden_layer_sizes=(16, 8), alpha=1e-3, max_iter=2000,
                                early_stopping=True, n_iter_no_change=20, random_state=self.seed)
        else:
            clf = LogisticRegression(C=1.0, max_iter=1000)
        return make_pipeline(StandardScaler(), clf)

    # ------------------------------------------------------------------ fusion
    def fit(self, p_a: Any, p_b: Any, y: Any) -> "DecisionModel":
        """Fit the fusion model on labelled pairs (labels other than 0/1 are ignored)."""
        X = make_features(p_a, p_b, self.features)
        y = np.asarray(y).reshape(-1)
        keep = np.isin(y, (LABEL_CONSISTENT, LABEL_INCONSISTENT))
        X, y = X[keep], y[keep].astype(int)
        if len(np.unique(y)) < 2:
            raise ValueError("Both classes are needed to fit the decision model")
        self.estimator = self._make_estimator().fit(X, y)
        return self

    def predict_proba(self, p_a: Any, p_b: Any) -> np.ndarray:
        """Final probability that the description matches the image."""
        if self.estimator is None:
            a, b = _pair(p_a, p_b)
            return (a + b) / 2
        return self.estimator.predict_proba(make_features(p_a, p_b, self.features))[:, 1]

    def coefficients(self) -> dict[str, float] | None:
        """Logistic-regression weights on standardised features (for the thesis text)."""
        if self.estimator is None or self.variant != "logreg":
            return None
        clf = self.estimator[-1]
        out = dict(zip(FEATURE_SETS[self.features], map(float, clf.coef_[0])))
        out["intercept"] = float(clf.intercept_[0])
        return out

    # ------------------------------------------------------------------ policy
    def calibrate(self, p_a: Any, p_b: Any, y: Any, extra: Mapping[str, Any] | None = None,
                  max_risk: float | None = None, target_coverage: float = 0.8, n_folds: int = 5) -> "DecisionModel":
        """Tune the abstention rule ``self.uncertainty`` on held-out (decision split) data.

        "veto" and "confidence" use :meth:`choose_policy`; "soft" and "learned" rules are fitted on
        out-of-fold fused predictions (the fusion of each fold is fitted on the other folds) and their
        cut-off gives the target coverage (or the largest coverage with selective risk <= ``max_risk``).
        """
        if self.method == "veto":
            return self.choose_policy(p_a, p_b, y, max_risk=max_risk, target_coverage=target_coverage)
        if self.method == "confidence":
            return self.choose_policy(p_a, p_b, y, max_risk=max_risk, target_coverage=target_coverage,
                                      use_disagreement=False)
        return self._fit_rule(p_a, p_b, y, extra, max_risk, target_coverage, n_folds)

    def choose_policy(self, p_a: Any, p_b: Any, y: Any, max_risk: float | None = None,
                      target_coverage: float = 0.8, use_disagreement: bool = True,
                      use_gray_zone: bool = True, tune_threshold: bool = True,
                      n_grid: int = 50) -> "DecisionModel":
        """Pick threshold, delta and the gray zone on held-out (decision split) data.

        The gray zone is one cut-off on the confidence of the predicted class (p if p >= t else 1 - p,
        :func:`predicted_confidence`): a single parameter keeps the policy from over-fitting a small
        calibration split and makes "abstain by the gray zone" the same ranking as the maximum-probability
        baseline, so the disagreement rule is the only difference to it. With ``max_risk`` the policy maximises coverage
        subject to selective risk (error rate among answered pairs) <= max_risk; otherwise it
        minimises selective risk subject to coverage >= ``target_coverage``. Candidate values are
        quantiles of the observed disagreement and confidences.
        """
        a, b = _pair(p_a, p_b)
        y = np.asarray(y).reshape(-1)
        keep = np.isin(y, (LABEL_CONSISTENT, LABEL_INCONSISTENT))
        a, b, y = a[keep], b[keep], y[keep] == LABEL_CONSISTENT
        n = y.size
        if n == 0 or y.all() or (~y).all():
            raise ValueError("choose_policy needs labelled pairs of both classes")
        if self._scored_rule:
            raise ValueError(f"choose_policy tunes 'veto' / 'confidence' rules; use calibrate() for {self.uncertainty!r}")
        if not use_disagreement and self.uncertainty == "veto":
            self.uncertainty, self.rule = "confidence", UncertaintyRule(spec="confidence")

        p = self.predict_proba(a, b)
        d = np.abs(a - b)
        t = best_threshold(p, y.astype(int)) if tune_threshold else self.policy.threshold
        conf = predicted_confidence(p, t)
        correct = (p >= t) == y

        levels = np.linspace(0.0, 1.0, n_grid + 1)[:-1]  # top level -> inf below
        deltas = np.concatenate([np.unique(np.quantile(d, levels)), [np.inf]]) if use_disagreement else np.array([np.inf])
        # Cut-offs on the confidence; the lowest possible confidence answers every pair (no gray zone).
        floor = min(t, 1.0 - t)
        widths = (np.unique(np.concatenate([[floor], np.quantile(conf, np.linspace(0.0, 0.6, 2 * n_grid + 1))]))
                  if use_gray_zone else np.array([floor]))
        widths = widths[widths >= floor - 1e-12]

        outside = conf[:, None] >= widths[None, :]  # [n, cut-offs]: answered by the gray-zone rule
        n_ans = np.concatenate([outside[d <= delta].sum(0) for delta in deltas]).astype(float)
        n_cor = np.concatenate([outside[(d <= delta) & correct].sum(0) for delta in deltas]).astype(float)
        di, wi = np.repeat(np.arange(deltas.size), widths.size), np.tile(np.arange(widths.size), deltas.size)
        coverage = n_ans / n
        risk = np.where(n_ans > 0, 1.0 - n_cor / np.maximum(n_ans, 1), 1.0)
        delta_rank = -di  # prefer larger delta (less abstention by disagreement) on ties
        width = widths[wi]

        min_answered = max(1, int(np.ceil(0.02 * n)))
        if max_risk is not None:
            feasible = (risk <= max_risk + 1e-12) & (n_ans >= min_answered)
            if feasible.any():
                order = np.lexsort((width, delta_rank, risk, -coverage))
                objective = "max_coverage_at_risk"
            else:
                log.warning("No policy reaches selective risk <= %.3f; using the lowest-risk policy", max_risk)
                feasible = n_ans >= min_answered
                order = np.lexsort((width, delta_rank, -coverage, risk))
                objective = "min_risk_fallback"
        else:
            feasible = coverage >= target_coverage - 1e-12
            order = np.lexsort((width, delta_rank, -coverage, risk))
            objective = "min_risk_at_coverage"
        best = order[feasible[order]][0]

        delta, c = float(deltas[di[best]]), float(widths[wi[best]])
        self.policy = Policy.from_confidence(float(t), c, delta=delta)
        res = self.decide_batch(a, b)
        self.policy_info = {
            "source": "tuned",
            "objective": objective,
            "target_coverage": None if max_risk is not None else float(target_coverage),
            "max_risk": None if max_risk is None else float(max_risk),
            "n": int(n),
            "coverage": float(coverage[best]),
            "selective_risk": float(risk[best]),
            "selective_accuracy": float(1.0 - risk[best]),
            "unsure_by_disagreement": float(np.mean(res["reason"] == "disagreement")),
            "unsure_by_gray_zone": float(np.mean(res["reason"] == "gray_zone")),
            "unsure_by_translation": 0.0,
            "accuracy_without_abstention": float(np.mean(correct)),
            "n_policies_searched": int(n_ans.size),
        }
        return self

    def _oof_fusion(self, a: np.ndarray, b: np.ndarray, y: np.ndarray, n_folds: int) -> tuple[np.ndarray, np.ndarray]:
        """Out-of-fold fused probabilities and the threshold of the fold that produced each of them."""
        from sklearn.model_selection import StratifiedKFold

        y = y.astype(int)
        n_folds = max(2, min(n_folds, int(np.bincount(y, minlength=2).min())))
        p_oof, t_oof = np.empty(y.size), np.empty(y.size)
        for tr, va in StratifiedKFold(n_folds, shuffle=True, random_state=self.seed).split(a.reshape(-1, 1), y):
            fold = DecisionModel(variant=self.variant, features=self.features, seed=self.seed)
            if self.estimator is not None:
                fold.fit(a[tr], b[tr], y[tr])
            p_oof[va] = fold.predict_proba(a[va], b[va])
            t_oof[va] = best_threshold(fold.predict_proba(a[tr], b[tr]), y[tr])
        return p_oof, t_oof

    def _fit_rule(self, p_a: Any, p_b: Any, y: Any, extra: Mapping[str, Any] | None, max_risk: float | None,
                  target_coverage: float, n_folds: int) -> "DecisionModel":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        a, b = _pair(p_a, p_b)
        y = np.asarray(y).reshape(-1)
        keep = np.isin(y, (LABEL_CONSISTENT, LABEL_INCONSISTENT))
        a, b, y, extra = a[keep], b[keep], y[keep].astype(int), extra_subset(extra, keep)
        if y.size == 0 or y.all() or not y.any():
            raise ValueError("calibrate needs labelled pairs of both classes")
        method, inputs = parse_uncertainty(self.uncertainty)
        rule = UncertaintyRule(spec=self.uncertainty)
        mt = extra.get("mt_logprob")
        rule.defaults = {"mt_logprob": float(np.nanmedian(mt)) if mt is not None and np.isfinite(mt).any() else 0.0}
        if "dis_cal" in inputs:
            rule.calib = fit_path_calibration(a, b, y)

        p_oof, t_oof = self._oof_fusion(a, b, y, n_folds)
        x_oof = uncertainty_inputs(a, b, p_oof, t_oof, extra, rule.defaults, rule.calib, rule.confidence)
        err_oof = (p_oof >= t_oof) != (y == LABEL_CONSISTENT)
        aurc_conf = ranking_aurc(-x_oof["margin"], err_oof, x_oof["margin"])
        if method == "soft":
            feat = inputs[1]
            rule.scale_margin = float(np.std(x_oof["margin"])) or 1.0
            rule.scale_dis = float(np.std(x_oof[feat])) or 1.0
            grid = {}
            for lam in SOFT_LAMBDAS:
                u = -x_oof["margin"] / rule.scale_margin + lam * x_oof[feat] / rule.scale_dis
                grid[lam] = ranking_aurc(u, err_oof, x_oof["margin"])
            rule.lam = float(min(grid, key=lambda k: (round(grid[k], 6), k)))
            rule.info = {"aurc_by_lambda": {str(k): v for k, v in grid.items()}, "oof_aurc": grid[rule.lam]}
        else:
            if err_oof.any() and not err_oof.all():
                Z = np.column_stack([x_oof[f] for f in inputs])
                rule.estimator = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(
                    Z, err_oof.astype(int))
            rule.info = {"oof_aurc": ranking_aurc(rule.raw(x_oof), err_oof, x_oof["margin"]),
                         "coefficients": rule.coefficients()}
        rule.info.update({"oof_aurc_confidence": aurc_conf, "oof_error_rate": float(err_oof.mean())})

        # Cut-off on the final fusion's (in-sample) probabilities of the same split.
        p = self.predict_proba(a, b)
        t = best_threshold(p, y)
        x = uncertainty_inputs(a, b, p, t, extra, rule.defaults, rule.calib, rule.confidence)
        u = rule.raw(x)
        correct = (p >= t) == (y == LABEL_CONSISTENT)
        order = np.lexsort((-x["margin"], u))
        n = y.size
        risk = np.cumsum(~correct[order]) / np.arange(1, n + 1)
        min_answered = max(1, int(np.ceil(0.02 * n)))
        if max_risk is not None:
            ok = np.flatnonzero((risk <= max_risk + 1e-12) & (np.arange(1, n + 1) >= min_answered))
            if ok.size:
                k, objective = int(ok.max()) + 1, "max_coverage_at_risk"
            else:
                log.warning("No cut-off reaches selective risk <= %.3f; using the lowest-risk one", max_risk)
                k = int(np.argmin(np.where(np.arange(1, n + 1) >= min_answered, risk, np.inf))) + 1
                objective = "min_risk_fallback"
        else:
            k, objective = max(1, int(np.ceil(target_coverage * n - 1e-9))), "min_risk_at_coverage"
        rule.cut = float(u[order][k - 1]) if k < n else float("inf")
        self.rule = rule
        tau_low, tau_high = self._equivalent_zone(t)
        self.policy = Policy(threshold=float(t), delta=float("inf"), tau_low=tau_low, tau_high=tau_high)

        res = self.decide_batch(a, b, extra)
        answered = res["verdict"] != "unsure"
        self.policy_info = {
            "source": "tuned",
            "objective": objective,
            "target_coverage": None if max_risk is not None else float(target_coverage),
            "max_risk": None if max_risk is None else float(max_risk),
            "n": int(n),
            "coverage": float(answered.mean()),
            "selective_risk": float(1.0 - correct[answered].mean()) if answered.any() else 1.0,
            "selective_accuracy": float(correct[answered].mean()) if answered.any() else 0.0,
            "unsure_by_disagreement": float(np.mean(res["reason"] == "disagreement")),
            "unsure_by_gray_zone": float(np.mean(res["reason"] == "gray_zone")),
            "unsure_by_translation": float(np.mean(res["reason"] == "translation")),
            "accuracy_without_abstention": float(np.mean(correct)),
            "lambda": rule.lam if method == "soft" else None,
            "cut": rule.cut,
            **{f"oof_{k}" if not k.startswith("oof_") else k: v for k, v in rule.info.items()
               if k in ("oof_aurc", "oof_aurc_confidence", "oof_error_rate")},
        }
        return self

    def _equivalent_zone(self, t: float) -> tuple[float, float]:
        """Gray zone of a soft / learned rule when the paths agree (no disagreement, typical translation)."""
        grid = np.unique(np.concatenate([np.linspace(0.0, 1.0, 4001), [t]]))
        x = uncertainty_inputs(np.full(grid.size, 0.5), np.full(grid.size, 0.5), grid, t, {}, self.rule.defaults,
                               confidence=self.rule.confidence)
        answered = self.rule.raw(x) <= self.rule.cut
        above, below = grid[(grid >= t) & answered], grid[(grid <= t) & answered]
        tau_high = float(above.min()) if above.size else 1.0
        tau_low = float(below.max()) if below.size else 0.0
        return min(tau_low, t), max(tau_high, t)

    def _inputs(self, a: np.ndarray, b: np.ndarray, extra: Mapping[str, Any] | None,
                p: np.ndarray | None = None) -> dict[str, np.ndarray]:
        p = self.predict_proba(a, b) if p is None else p
        return uncertainty_inputs(a, b, p, self.policy.threshold, extra, self.rule.defaults, self.rule.calib,
                                  self.rule.confidence)

    def uncertainty_score(self, p_a: Any, p_b: Any, extra: Mapping[str, Any] | None = None) -> np.ndarray:
        """Scalar uncertainty consistent with the verdicts: abstain <=> score > 1.

        Veto / confidence rules: pairs with |pA - pB| > delta get scores in [2, 4] and are always abstained on
        first; other pairs get 1 + (conf_cut - conf) in [0, 2], i.e. they are ranked by the confidence of the
        predicted class (policies saved before format 4: 2w / (w + m), m = |p_final - threshold|, w the
        gray-zone half-width on that side). Soft / learned rules:
        1 + (u - cut). Sweeping a cut-off over this score traces the method's risk-coverage curve (ties
        are broken by the margin in the evaluation).
        """
        a, b = _pair(p_a, p_b)
        if self._scored_rule:
            u = self.rule.raw(self._inputs(a, b, extra))
            return 1.0 + (u - self.rule.cut) if np.isfinite(self.rule.cut) else u
        p, d = self.predict_proba(a, b), np.abs(a - b)
        pol = self.policy
        if pol.conf_cut is not None:
            gray = np.clip(1.0 + (pol.conf_cut - predicted_confidence(p, pol.threshold)), 0.0, 2.0)
        else:
            margin = np.abs(p - pol.threshold)
            w = np.where(p >= pol.threshold, pol.tau_high - pol.threshold, pol.threshold - pol.tau_low)
            with np.errstate(divide="ignore", invalid="ignore"):
                gray = np.where(w > 0, 2 * w / (w + margin), 0.0)
        return np.where(d > pol.delta, 2.0 + gray, gray)

    # ------------------------------------------------------------------ verdicts
    def decide_batch(self, p_a: Any, p_b: Any, extra: Mapping[str, Any] | None = None) -> dict[str, np.ndarray]:
        """Vectorised decisions: arrays verdict, p_final, disagreement, reason, uncertainty.

        reason is one of "disagreement", "gray_zone", "translation" (soft / learned rules only: the low
        confidence of the translator made the difference) and "confident". ``extra`` holds arrays of the
        extra features (:meth:`required_extra`); veto and confidence rules ignore it.
        """
        a, b = _pair(p_a, p_b)
        p, d = self.predict_proba(a, b), np.abs(a - b)
        pol = self.policy
        if self._scored_rule:
            x = self._inputs(a, b, extra, p)
            cut = self.rule.cut
            u = self.rule.raw(x)
            neutral = {k: np.zeros_like(x[k]) for k in _DISAGREEMENT_INPUTS}
            typical_mt = {"mt_logprob": np.full_like(x["mt_logprob"], self.rule.defaults.get("mt_logprob", 0.0))}
            u_conf = self.rule.raw({**x, **neutral, **typical_mt})  # paths agree, typical translation
            u_paths = self.rule.raw({**x, **typical_mt})           # actual disagreement, typical translation
            answered = u <= cut
            cons, incons = answered & (p >= pol.threshold), answered & (p < pol.threshold)
            reason = np.where(answered, "confident", np.where(
                u_conf > cut, "gray_zone", np.where(u_paths > cut, "disagreement", "translation")))
            uncertainty = 1.0 + (u - cut) if np.isfinite(cut) else u
        else:
            disagree = d > pol.delta
            cons = ~disagree & (p >= pol.tau_high)
            incons = ~disagree & ~cons & (p <= pol.tau_low)
            reason = np.full(p.shape, "gray_zone", dtype=object)
            reason[disagree] = "disagreement"
            reason[cons | incons] = "confident"
            uncertainty = self.uncertainty_score(a, b)
        verdict = np.full(p.shape, "unsure", dtype=object)
        verdict[cons], verdict[incons] = "consistent", "inconsistent"
        return {"verdict": verdict.astype(str), "p_final": p, "disagreement": d,
                "reason": np.asarray(reason, dtype=object).astype(str), "uncertainty": np.asarray(uncertainty, float)}

    def decide(self, p_a: float, p_b: float, extra: Mapping[str, float] | None = None) -> dict[str, Any]:
        """Verdict for a single pair with a short explanation in Ukrainian.

        ``extra`` maps the names of :meth:`required_extra` to values (see
        :func:`semconsist.features.compute_extra`); missing ones get neutral values. Output keys: verdict,
        verdict_uk, p_final, disagreement, reason, reason_uk and uncertainty (> 1 means "unsure").
        """
        extra_arr = {k: [np.nan if v is None else float(v)] for k, v in (extra or {}).items()}
        missing = [k for k in self.required_extra() if k not in extra_arr]
        if missing:
            log.debug("decide(): extra features %s not given - using neutral values", missing)
        res = self.decide_batch([p_a], [p_b], extra_arr)
        verdict, reason = str(res["verdict"][0]), str(res["reason"][0])
        assert verdict in VERDICTS
        p, d = float(res["p_final"][0]), float(res["disagreement"][0])
        a, b = float(np.clip(p_a, 0, 1)), float(np.clip(p_b, 0, 1))
        return {
            "verdict": verdict,
            "verdict_uk": VERDICTS_UK[verdict],
            "p_final": p,
            "disagreement": d,
            "reason": reason,
            "reason_uk": self._reason_uk(verdict, reason, a, b, p, d),
            "uncertainty": float(res["uncertainty"][0]),
        }

    def _reason_uk(self, verdict: str, reason: str, a: float, b: float, p: float, d: float) -> str:
        pol = self.policy
        paths = f"прямий шлях (українською) — {_pct(a)}, шлях через переклад — {_pct(b)}"
        if reason == "disagreement" and not self._scored_rule:
            return (f"Шляхи суперечать один одному: {paths}. Розбіжність {_pp(d)} більша за допустимі "
                    f"{_pp(pol.delta)}, тому система не береться робити висновок — ймовірно, частину змісту "
                    "спотворив переклад або опис містить тонку деталь.")
        if reason == "disagreement":
            return (f"Шляхи розходяться на {_pp(d)}: {paths}. Підсумкова ймовірність узгодженості — "
                    f"{_pct(p)}, але з такою розбіжністю шляхів упевненості замало, тому система не береться "
                    "робити висновок — ймовірно, частину змісту спотворив переклад або опис містить тонку деталь.")
        if d <= AGREEMENT_GAP:
            paths_text = f"Обидва шляхи погоджуються: {paths}."
        else:
            limit = f" (допустимо до {_pp(pol.delta)})" if np.isfinite(pol.delta) else ""
            paths_text = f"Шляхи оцінюють опис по-різному: {paths}; розбіжність {_pp(d)}{limit}"
            paths_text += "" if paths_text.endswith(".") else "."
        final = f"Підсумкова ймовірність узгодженості — {_pct(p)}"
        if reason == "translation":
            return (f"{paths_text} {final}. Перекладач NLLB-200 сам не впевнений у своєму англійському перекладі "
                    "цього опису, тому оцінці шляху через переклад довіряти не можна і система не береться робити "
                    "висновок.")
        if reason == "gray_zone":
            if self._scored_rule:
                return (f"{paths_text} {final}: це надто близько до межі рішення ({_pct(pol.threshold)}), "
                        "тож надійного висновку немає.")
            return (f"{paths_text} {final}: це «сіра зона» від {_pct(pol.tau_low)} до {_pct(pol.tau_high)}, "
                    "тож надійного висновку немає.")
        if self._scored_rule:
            side = "вище" if verdict == "consistent" else "нижче"
            tail = "" if verdict == "consistent" else "; отже, опис не відповідає зображенню"
            return f"{paths_text} {final}, тобто впевнено {side} межі рішення {_pct(pol.threshold)}{tail}."
        if verdict == "consistent":
            return f"{paths_text} {final}, не нижче порогу {_pct(pol.tau_high)}."
        return (f"{paths_text} {final}, не вище порогу {_pct(pol.tau_low)}, тобто опис не відповідає "
                "зображенню.")

    def rule_description_uk(self) -> str:
        """One Ukrainian sentence about when the model answers "Не впевнений" (for the web app)."""
        pol = self.policy
        zone = f"сіра зона від {_pct(pol.tau_low)} до {_pct(pol.tau_high)}"
        agree = (f"Коли шляхи згодні, це {zone}." if pol.tau_high - pol.tau_low > 1e-9
                 else "Коли шляхи згодні, система відповідає завжди.")
        if self.method == "confidence":
            return (f"«Не впевнений», якщо підсумкова ймовірність потрапляє в сіру зону від {_pct(pol.tau_low)} до "
                    f"{_pct(pol.tau_high)}: там імовірність помилки найвища. Розбіжність шляхів не враховується.")
        if self.method == "veto":
            limit = (f"розбіжність шляхів більша за {_pp(pol.delta)}" if np.isfinite(pol.delta)
                     else "розбіжність шляхів (зараз правило вимкнене: δ = ∞)")
            return f"«Не впевнений», якщо {limit} або підсумкова ймовірність потрапляє в {zone}."
        if self.method == "soft":
            return ("«Не впевнений», якщо сукупна невизначеність висока: вона росте, коли підсумкова ймовірність "
                    f"близька до межі рішення ({_pct(pol.threshold)}), і тим більше, чим сильніше розходяться шляхи "
                    f"(вага розбіжності λ = {self.rule.lam:g}). {agree}")
        return ("«Не впевнений», якщо окрема логістична модель, навчена передбачати помилки системи, оцінює ризик "
                f"помилки як високий; вона враховує {self._learned_inputs_uk()}. {agree}")

    def _learned_inputs_uk(self) -> str:
        groups = self.uncertainty.partition(":")[2].split("+") if ":" in self.uncertainty else list(LEARNED_GROUPS)
        names = {"conf": "впевненість", "dis": "розбіжність шляхів", "mt": "впевненість перекладача"}
        items = [names[g] for g in groups if g in names]
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " і " + items[-1]

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path) if path is not None else DECISION_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "format": _FORMAT_VERSION,
            "variant": self.variant,
            "features": self.features,
            "uncertainty": self.uncertainty,
            "rule": asdict(self.rule),
            "feature_info": self.feature_info,
            "selection_info": self.selection_info,
            "seed": self.seed,
            "estimator": self.estimator,
            "policy": asdict(self.policy),
            "policy_info": self.policy_info,
            "path_b_backbone": self.path_b_backbone,
        }, path)
        return path

    @classmethod
    def load(cls, path: str | Path | None = None) -> "DecisionModel":
        path = Path(path) if path is not None else DECISION_PATH
        state = joblib.load(path)
        uncertainty = state.get("uncertainty", "veto")  # formats 1-2 had only the veto rule
        model = cls(variant=state["variant"], policy=Policy(**state["policy"]), seed=state.get("seed", SEED),
                    features=state.get("features", "full"), uncertainty=uncertainty)  # format 1: full set only
        model.estimator = state["estimator"]
        if state.get("rule"):
            model.rule = UncertaintyRule(**state["rule"])
        if state.get("format", 1) < 4:  # the confidence was |p - threshold| then; keep the verdicts unchanged
            model.rule.confidence = "distance"
        model.policy_info = state.get("policy_info", {})
        model.feature_info = state.get("feature_info", {})
        model.selection_info = state.get("selection_info", [])
        model.path_b_backbone = state.get("path_b_backbone")  # files saved before 2026-10-14 evening: unknown
        return model

    @classmethod
    def load_or_default(cls, path: str | Path | None = None) -> "DecisionModel":
        """Trained model if the checkpoint exists, otherwise :meth:`default`."""
        path = Path(path) if path is not None else DECISION_PATH
        return cls.load(path) if path.exists() else cls.default()

    def describe(self) -> dict[str, Any]:
        """Flat summary of the model and its policy (used in reports)."""
        rule_coef = self.rule.coefficients() or {}
        return {"variant": self.variant, "features": self.features, "uncertainty": self.uncertainty,
                "mode": self.mode, **asdict(self.policy), **self.policy_info,
                "required_extra": ",".join(self.required_extra()),
                **{f"cv_aurc_{k}": v for k, v in self.feature_info.get("cv_aurc", {}).items()},
                **({f"coef_{k}": v for k, v in (self.coefficients() or {}).items()}),
                **{f"err_coef_{k}": v for k, v in rule_coef.items()}}

    def __repr__(self) -> str:
        pol = self.policy
        return (f"DecisionModel(variant={self.variant!r}, features={self.features!r}, "
                f"uncertainty={self.uncertainty!r}, mode={self.mode!r}, threshold={pol.threshold:.3f}, "
                f"delta={pol.delta:.3f}, gray=({pol.tau_low:.3f}, {pol.tau_high:.3f}))")


def cross_validated_aurc(p_a: Any, p_b: Any, y: Any, features: str, variant: str = "logreg",
                         n_splits: int = 5, n_repeats: int = 3, seed: int = SEED) -> float:
    """Mean AURC of the fused-confidence ranking over repeated stratified k-fold splits.

    In every fold the fusion and its decision threshold are fitted on the training part only.
    """
    from sklearn.model_selection import RepeatedStratifiedKFold

    a, b = _pair(p_a, p_b)
    y = np.asarray(y).reshape(-1)
    keep = np.isin(y, (LABEL_CONSISTENT, LABEL_INCONSISTENT))
    a, b, y = a[keep], b[keep], y[keep].astype(int)
    n_splits = max(2, min(n_splits, int(np.bincount(y, minlength=2).min())))
    folds = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    scores = []
    for tr, va in folds.split(a.reshape(-1, 1), y):
        model = DecisionModel(variant=variant, features=features, seed=seed).fit(a[tr], b[tr], y[tr])
        t = best_threshold(model.predict_proba(a[tr], b[tr]), y[tr])
        scores.append(confidence_aurc(model.predict_proba(a[va], b[va]), y[va], t))
    return float(np.mean(scores))


def select_features(p_a: Any, p_b: Any, y: Any, variant: str = "logreg", seed: int = SEED) -> tuple[str, dict]:
    """Feature set with the lowest cross-validated AURC (ties -> fewer features) and all CV scores."""
    cv = {fs: cross_validated_aurc(p_a, p_b, y, fs, variant, seed=seed) for fs in FEATURE_SETS}
    best = min(cv, key=lambda fs: (round(cv[fs], 6), len(FEATURE_SETS[fs])))
    return best, {"selected": best, "cv_aurc": cv, "criterion": "cv_aurc"}


def _labelled(p_a: Any, p_b: Any, y: Any, extra: Mapping[str, Any] | None):
    a, b = _pair(p_a, p_b)
    y = np.asarray(y).reshape(-1)
    keep = np.isin(y, (LABEL_CONSISTENT, LABEL_INCONSISTENT))
    return a[keep], b[keep], y[keep].astype(int), extra_subset(extra, keep)


def fold_scores(model: DecisionModel, p_a: Any, p_b: Any, y: Any,
                extra: Mapping[str, Any] | None = None) -> dict[str, float]:
    """AURC (ranking by the model's uncertainty) and selective risk at the model's own cut-off."""
    a, b = _pair(p_a, p_b)
    y = np.asarray(y).reshape(-1)
    p = model.predict_proba(a, b)
    errors = (p >= model.policy.threshold) != (y == LABEL_CONSISTENT)
    u = model.uncertainty_score(a, b, extra)
    answered = model.decide_batch(a, b, extra)["verdict"] != "unsure"
    return {"aurc": ranking_aurc(u, errors, predicted_confidence(p, model.policy.threshold)),
            "coverage": float(answered.mean()),
            "risk": float(errors[answered].mean()) if answered.any() else float("nan")}


def select_configuration(data: Mapping[str, tuple], uncertainties: tuple[str, ...] = CANDIDATE_UNCERTAINTY,
                         feature_sets: tuple[str, ...] = ("probs", "full"), allowed: Any = None,
                         variant: str = "logreg", n_splits: int = 5, n_repeats: int = 3, seed: int = SEED,
                         target_coverage: float = 0.8, max_risk: float | None = None, one_se: bool = True):
    """Compare (Path B backbone, fusion feature set, uncertainty rule) by cross-validated AURC.

    ``data`` maps a backbone name to (pA, pB, labels, extra) of the SAME pairs of the decision split (so
    folds are paired across backbones). In every one of ``n_splits`` x ``n_repeats`` stratified folds the
    fusion and the abstention rule are fitted on the training part only (soft / learned rules with their
    own inner out-of-fold fusion) and the AURC is measured on the held-out part. ``allowed(backbone,
    features, uncertainty) -> bool`` restricts which rows may be selected (all rows are still reported).
    Returns (selected row as dict, table of all rows).

    With ``one_se`` (default) the one-standard-error rule is applied on the paired folds: among the allowed
    candidates whose mean AURC exceeds that of the lowest-AURC candidate by at most one standard error of
    the per-fold difference, the simplest one is selected (order of ``uncertainties``, then of
    ``feature_sets``; the lower AURC breaks ties). Without it the lowest mean AURC wins (ties -> simpler).
    """
    import pandas as pd
    from sklearn.model_selection import RepeatedStratifiedKFold

    prepared = {k: _labelled(*v) for k, v in data.items()}
    ys = [v[2] for v in prepared.values()]
    if not ys or any(y.shape != ys[0].shape or (y != ys[0]).any() for y in ys):
        raise ValueError("select_configuration needs the same labelled pairs for every backbone")
    y0 = ys[0]
    n_splits = max(2, min(n_splits, int(np.bincount(y0, minlength=2).min())))
    folds = list(RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
                 .split(y0.reshape(-1, 1), y0))
    rows, per_fold = [], {}
    for bk, (a, b, y, extra) in prepared.items():
        for fs in feature_sets:
            for spec in uncertainties:
                scores = []
                for tr, va in folds:
                    m = DecisionModel(variant=variant, features=fs, seed=seed, uncertainty=spec)
                    m.fit(a[tr], b[tr], y[tr]).calibrate(a[tr], b[tr], y[tr], extra_subset(extra, tr),
                                                         max_risk=max_risk, target_coverage=target_coverage)
                    scores.append(fold_scores(m, a[va], b[va], y[va], extra_subset(extra, va)))
                aurc = np.array([s["aurc"] for s in scores])
                per_fold[(bk, fs, spec)] = aurc
                rows.append({"backbone": bk, "features": fs, "uncertainty": spec,
                             "uncertainty_uk": UNCERTAINTY_UK.get(spec, spec),
                             "cv_aurc": float(aurc.mean()), "cv_aurc_se": float(aurc.std(ddof=1) / np.sqrt(aurc.size)),
                             "cv_coverage": float(np.mean([s["coverage"] for s in scores])),
                             "cv_risk": float(np.nanmean([s["risk"] for s in scores])),
                             "n_pairs": int(y.size), "n_folds": len(folds)})
    table = pd.DataFrame(rows)
    base = {(bk, fs): per_fold.get((bk, fs, "confidence")) for bk in prepared for fs in feature_sets}
    diffs = [per_fold[(r.backbone, r.features, r.uncertainty)] - base[(r.backbone, r.features)]
             if base[(r.backbone, r.features)] is not None else np.full(len(folds), np.nan) for r in table.itertuples()]
    table["diff_vs_confidence"] = [float(np.mean(d)) for d in diffs]
    table["diff_vs_confidence_se"] = [float(np.std(d, ddof=1) / np.sqrt(d.size)) for d in diffs]
    table["share_folds_better"] = [float(np.mean(d < 0)) for d in diffs]
    table["allowed"] = [bool(allowed(r.backbone, r.features, r.uncertainty)) if allowed else True
                        for r in table.itertuples()]
    table["simplicity"] = [uncertainties.index(r.uncertainty) * len(feature_sets) + feature_sets.index(r.features)
                           for r in table.itertuples()]
    cand = table[table["allowed"]]
    if cand.empty:
        raise ValueError("No allowed configuration to select from")
    lowest = cand.assign(key=cand["cv_aurc"].round(6)).sort_values(["key", "simplicity"]).index[0]
    ref = per_fold[tuple(table.loc[lowest, ["backbone", "features", "uncertainty"]])]
    gaps = [per_fold[(r.backbone, r.features, r.uncertainty)] - ref for r in table.itertuples()]
    table["diff_vs_lowest"] = [float(np.mean(g)) for g in gaps]
    table["diff_vs_lowest_se"] = [float(np.std(g, ddof=1) / np.sqrt(g.size)) for g in gaps]
    table["within_one_se"] = table["diff_vs_lowest"] <= table["diff_vs_lowest_se"] + 1e-12
    table["lowest_aurc"] = table.index == lowest
    best_idx = lowest
    if one_se:
        near = table[table["allowed"] & table["within_one_se"]]
        best_idx = near.sort_values(["simplicity", "cv_aurc"], kind="stable").index[0]
    table["selected"] = table.index == best_idx
    table["selection_rule"] = "one_se" if one_se else "min_aurc"
    table = table.drop(columns="simplicity")
    return table.loc[best_idx].to_dict(), table


def fit_decision_model(scored, variant: str = "logreg", split: str = "decision", a_col: str = "pA",
                       b_col: str = "pB", max_risk: float | None = None, target_coverage: float = 0.8,
                       save_path: str | Path | None = DECISION_PATH, features: str = "auto",
                       uncertainty: str = "veto", extra_cols: Mapping[str, str] | None = None,
                       path_b_backbone: str | None = None) -> DecisionModel:
    """Fit fusion + abstention rule on ``scored[scored.split == split]`` and optionally save it.

    ``scored`` is the pairs DataFrame with path probabilities in ``a_col`` / ``b_col``. ``features`` is a
    key of FEATURE_SETS or "auto" (chosen by cross-validated AURC on the same split, never on test data).
    ``uncertainty`` is a rule of the module docstring or "auto" (rule and feature set chosen together by
    :func:`select_configuration` on the same split). ``extra_cols`` maps extra feature names to columns
    (default: the columns named like the features, when present). ``path_b_backbone`` records which Path B
    produced ``b_col`` (checked by the web pipeline when it loads the model).
    """
    part = scored[(scored["split"] == split) & scored["label"].isin((LABEL_CONSISTENT, LABEL_INCONSISTENT))]
    part = part.dropna(subset=[a_col, b_col])
    if part.empty:
        raise ValueError(f"No labelled rows in split {split!r}")
    from semconsist.features import EXTRA_FEATURES

    extra_cols = dict(extra_cols) if extra_cols is not None else {n: n for n in EXTRA_FEATURES}
    extra = {name: part[col].to_numpy(float) for name, col in extra_cols.items() if col in part.columns}
    a, b, y = part[a_col], part[b_col], part["label"]
    feature_info: dict[str, Any] = {"selected": features, "criterion": "fixed"}
    selection: list[dict] = []
    if uncertainty == "auto":
        sets = tuple(FEATURE_SETS)[::-1] if features == "auto" else (features,)
        best, table = select_configuration({"B": (a, b, y, extra)}, feature_sets=sets, variant=variant,
                                           target_coverage=target_coverage, max_risk=max_risk)
        features, uncertainty = best["features"], best["uncertainty"]
        feature_info = {"selected": features, "criterion": "cv_aurc_with_uncertainty",
                        "cv_aurc": table[table["uncertainty"] == uncertainty].set_index("features")["cv_aurc"].to_dict()}
        selection = table.to_dict("records")
    elif features == "auto":
        features, feature_info = select_features(a, b, y, variant)
    model = DecisionModel(variant=variant, features=features, uncertainty=uncertainty).fit(a, b, y)
    model.feature_info, model.selection_info = feature_info, selection
    model.path_b_backbone = path_b_backbone
    model.calibrate(a, b, y, extra, max_risk=max_risk, target_coverage=target_coverage)
    if save_path is not None:
        model.save(save_path)
    log.info("Decision model: %r, %s", model, model.policy_info)
    return model
