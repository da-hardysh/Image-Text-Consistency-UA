"""Inputs of the decision module beyond the two path probabilities, and how to compute them.

The decision module always receives pA (Path A) and pB (Path B). Some abstention rules also use
*extra* features; :meth:`semconsist.decision.DecisionModel.required_extra` lists the ones a saved
model needs, and :func:`compute_extra` computes all of them for one description:

``dis_clause_max``
    The largest path disagreement over the clauses of the description: max_c |pA(c) - pB(c)|, where the
    clauses are those of ``semconsist.pipeline.split_clauses`` (only when there are at least two) and each
    clause is scored by both paths against the same image (Path B on the clause's own English
    translation). A description with a single clause gets |pA - pB| of the whole description.
``mt_logprob``
    Confidence of the translator NLLB-200 in its English translation: the mean log-probability of the
    tokens of its own output (``Translator.translate_with_scores``; <= 0, closer to 0 = more confident).
    A description translated sentence by sentence gets the minimum over its sentences.

Features derived from pA and pB alone need no extra input (see :func:`disagreement_features`):
``dis_prob`` = |pA - pB|, ``dis_logit`` = |logit pA - logit pB| and ``dis_signed`` = logit pA - logit pB,
with probabilities clipped to [1e-4, 1 - 1e-4].

A missing extra feature never breaks a decision: the model replaces ``dis_clause_max`` by ``dis_prob``
(the value of a one-clause description) and ``mt_logprob`` by its median on the calibration data.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

EXTRA_FEATURES = ("dis_clause_max", "mt_logprob")
EXTRA_FEATURES_UK = {
    "dis_clause_max": "найбільша розбіжність шляхів серед частин опису",
    "mt_logprob": "упевненість перекладача NLLB-200 (середній логарифм імовірності слів перекладу)",
}
LOGIT_EPS = 1e-4


def logit(p: Any) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), LOGIT_EPS, 1.0 - LOGIT_EPS)
    return np.log(p) - np.log1p(-p)


def disagreement_features(p_a: Any, p_b: Any) -> dict[str, np.ndarray]:
    """dis_prob, dis_logit and dis_signed of pairs of path probabilities."""
    a, b = np.asarray(p_a, dtype=float).reshape(-1), np.asarray(p_b, dtype=float).reshape(-1)
    signed = logit(a) - logit(b)
    return {"dis_prob": np.abs(a - b), "dis_logit": np.abs(signed), "dis_signed": signed}


def clause_disagreement(p_a: float, p_b: float, clause_p_a: Sequence[float] | None = None,
                        clause_p_b: Sequence[float] | None = None) -> float:
    """``dis_clause_max`` of one description (see the module docstring)."""
    ca = [] if clause_p_a is None else list(clause_p_a)
    cb = [] if clause_p_b is None else list(clause_p_b)
    if len(ca) != len(cb):
        raise ValueError("clause_p_a and clause_p_b differ in length")
    if len(ca) < 2:
        return float(abs(float(p_a) - float(p_b)))
    return float(np.max(np.abs(np.asarray(ca, dtype=float) - np.asarray(cb, dtype=float))))


def compute_extra(p_a: float, p_b: float, clause_p_a: Sequence[float] | None = None,
                  clause_p_b: Sequence[float] | None = None,
                  mt_logprobs: Iterable[float] | float | None = None) -> dict[str, float]:
    """All extra features of one description, ready for ``DecisionModel.decide(pA, pB, extra)``.

    p_a, p_b        the path probabilities the verdict uses (e.g. the minimum over sentences);
    clause_p_a/b    path probabilities of each clause of ``split_clauses`` (pass them only when the
                    description has two or more clauses; otherwise leave None);
    mt_logprobs     ``mt_logprob`` of the translated text, or of each sentence translated separately
                    (the minimum is used); None when unknown (then the model uses a typical value).
    """
    out = {"dis_clause_max": clause_disagreement(p_a, p_b, clause_p_a, clause_p_b)}
    if mt_logprobs is not None:
        values = np.atleast_1d(np.asarray(mt_logprobs, dtype=float))
        values = values[np.isfinite(values)]
        if values.size:
            out["mt_logprob"] = float(values.min())
    return out


def extra_from_frame(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Extra feature columns present in a scored pairs table (the names of EXTRA_FEATURES)."""
    return {name: df[name].to_numpy(float) for name in EXTRA_FEATURES if name in df.columns}


def extra_subset(extra: Mapping[str, Any] | None, index: Any) -> dict[str, np.ndarray]:
    """Rows ``index`` (mask or integer positions) of every array of an extra-feature dict."""
    if not extra:
        return {}
    return {k: np.asarray(v, dtype=float).reshape(-1)[index] for k, v in extra.items()}


# ---------------------------------------------------------------------------- experiment helpers
def clause_table(frame: pd.DataFrame, text_col: str = "text_uk") -> pd.DataFrame:
    """Clauses of every multi-clause description of ``frame``: columns ``row`` (position in frame) and
    ``clause_uk``, plus image_id / image_path of the row. Descriptions with one clause are left out."""
    from semconsist.pipeline import split_clauses

    texts = frame[text_col].astype(str).tolist()
    clauses_of = {t: split_clauses(t) for t in dict.fromkeys(texts)}
    rows = [(i, c) for i, t in enumerate(texts) if len(clauses_of[t]) > 1 for c in clauses_of[t]]
    out = pd.DataFrame(rows, columns=["row", "clause_uk"])
    out["row"] = out["row"].astype(int)
    for col in ("image_id", "image_path"):
        if col in frame.columns:
            out[col] = frame[col].to_numpy()[out["row"].to_numpy()] if len(out) else pd.Series(dtype=object)
    return out


def clause_disagreement_column(n_rows: int, clauses: pd.DataFrame, clause_p_a: Any, clause_p_b: Any,
                               p_a: Any, p_b: Any) -> np.ndarray:
    """``dis_clause_max`` for every row of a frame from the scores of its clause table.

    Rows without clauses (or whose clause scores are missing) get |pA - pB| of the whole description.
    """
    whole = np.abs(np.asarray(p_a, dtype=float) - np.asarray(p_b, dtype=float)).reshape(-1)
    if whole.size != n_rows:
        raise ValueError("p_a / p_b must have one value per row")
    out = whole.copy()
    if len(clauses):
        gap = pd.Series(np.abs(np.asarray(clause_p_a, dtype=float) - np.asarray(clause_p_b, dtype=float)))
        per_row = gap.groupby(clauses["row"].to_numpy()).max()
        per_row = per_row[np.isfinite(per_row.to_numpy())]
        out[per_row.index.to_numpy(int)] = per_row.to_numpy()
    return out
