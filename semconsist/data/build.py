"""Image-disjoint splits and construction of labelled (image, Ukrainian text) pairs.

Every caption yields one positive pair (label 1) and ``neg_per_pos`` negatives (label 0): either
a caption of another image from the same split ("other_image") or a controlled edit of the caption
produced by ``semconsist.data.negatives`` (colour, number, object, action, role swap). Outside the
training split each caption may also yield a translation trap (label -1, ambiguous) used only to
evaluate the "unsure" verdict. ``source_pair_id`` links every derived pair to the positive pair of
its caption; after translation, :func:`mark_collapsed_traps` keeps the trap type only for traps whose
English translation renders the replaced word like the translation of the source caption does.

CLI: python -m semconsist.data.build --limit-images 300 --xm3600-limit 200
"""
from __future__ import annotations

import argparse
import importlib
import logging
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from semconsist import config
from semconsist.config import SplitConfig
from semconsist.data.multi30k import DEFAULT_SPLITS, ensure_flickr_images, load_multi30k
from semconsist.data.xm3600 import load_xm3600_uk

log = logging.getLogger(__name__)

LABEL_AMBIGUOUS = -1
TRAIN_SOURCE = "train"
SPLIT_BY_SOURCE = {
    "test_2016_flickr": "test_multi30k",
    "test_2017_flickr": "test_multi30k_2017",
    "test_2018_flickr": "test_multi30k_2018",
    "xm3600": "test_xm3600",
}
NO_TRAP_SPLITS = frozenset({"train"})
# Caps used when a quick run has too few training images for the configured val/decision sizes.
MAX_VAL_FRACTION = 0.15
MAX_DECISION_FRACTION = 0.20
OTHER_IMAGE_ATTEMPTS = 20

PAIR_COLUMNS = [
    "pair_id", "image_id", "image_path", "text_uk", "label",
    "neg_type", "changed_from", "changed_to", "split", "source_pair_id",
]
TRAP_TYPE = "translation_trap"
# A trap whose translation renders the distinction with its own English word: it survives in English.
VISIBLE_TRAP_TYPE = "trap_visible"
_EN_ARTICLES = {"a", "an", "the"}

# Kinds of translation traps (the Ukrainian distinctions of negatives.TRAP_COLORS / TRAP_NOUNS).
TRAP_KINDS_UK = {"blue": "синій ↔ блакитний", "girl": "дівчина ↔ дівчинка", "hat": "капелюх ↔ шапка",
                 "gender": "чоловічий ↔ жіночий рід", "other": "інше"}
# English words that can carry each distinction. A trap whose translation differs from its source caption's
# translation only in OTHER words (NLLB often rephrases an unrelated part of the sentence) still loses the
# distinction; it is visible only when the two translations differ in one of these words.
_GENDER_WORDS = {
    "woman", "women", "female", "females", "her", "hers", "herself", "she", "lady", "ladies", "girl", "girls",
    "actress", "actresses", "waitress", "waitresses", "hostess", "stewardess", "policewoman", "businesswoman",
    "sportswoman", "sportswomen", "saleswoman", "chairwoman", "horsewoman", "cowgirl", "schoolgirl", "mrs", "ms",
    "miss", "man", "men", "male", "males", "his", "him", "himself", "he", "gentleman", "gentlemen", "boy", "boys",
    "guy", "guys", "actor", "actors", "waiter", "waiters", "steward", "policeman", "businessman", "sportsman",
    "sportsmen", "salesman", "chairman", "horseman", "cowboy", "schoolboy", "mr",
}
DISTINCTION_WORDS = {
    "blue": {"blue", "blues", "bluish", "light", "dark", "navy", "azure", "cyan", "turquoise", "teal", "aqua",
             "pale", "royal", "cobalt", "indigo", "lightblue", "skyblue", "baby"},
    "girl": {"girl", "girls", "little", "young", "small", "woman", "women", "lady", "ladies", "child", "children",
             "kid", "kids", "teen", "teens", "teenage", "teenager", "teenagers", "toddler", "baby", "daughter",
             "youth", "schoolgirl", "female", "adult"},
    "hat": {"hat", "hats", "cap", "caps", "beanie", "beanies", "helmet", "helmets", "bonnet", "beret", "toque",
            "headgear", "headdress", "headwear", "knit", "knitted", "woolen", "woollen", "woolly", "wool", "baseball",
            "cowboy", "straw", "fedora", "sombrero", "panama", "bowler"},
    "gender": _GENDER_WORDS,
}


def trap_kind(changed_from, changed_to) -> str:
    """Kind of a translation trap from the replaced word pair (see TRAP_KINDS_UK)."""
    words = f"{changed_from} {changed_to}".lower()
    if "блакит" in words or "син" in words:
        return "blue"
    if "дівч" in words:
        return "girl"
    if "капел" in words or "шап" in words:
        return "hat"
    return "gender" if changed_from and changed_to else "other"


def _english_tokens(text: str) -> list[str]:
    return [re.sub(r"'s$", "", w) for w in normalize_english(text).split()]


def distinction_visible(en_source: str, en_trap: str, changed_from, changed_to) -> bool:
    """True when the English translations keep the trap's distinction apart.

    The translations are compared word by word (articles and punctuation ignored): they keep the distinction
    when one of them has a word the other lacks among the words that can render it (DISTINCTION_WORDS of the
    trap kind: "little girl" vs "girl", "cap" vs "hat", "women" vs "players"). Differences elsewhere in the
    sentence are a rephrasing of an unrelated part and do not count. For an unknown kind the whole
    translations are compared.
    """
    kind = trap_kind(changed_from, changed_to)
    a, b = Counter(_english_tokens(en_source)), Counter(_english_tokens(en_trap))
    diff = set((a - b) + (b - a))
    words = DISTINCTION_WORDS.get(kind)
    if words is None:
        return bool(diff)
    return bool(diff & words)

NegativeFn = Callable[[str, random.Random], list[dict]]
TrapFn = Callable[[str], list[dict]]


def make_splits(df: pd.DataFrame, cfg: SplitConfig = SplitConfig()) -> pd.DataFrame:
    """Assign an image-disjoint ``split`` to every caption.

    Multi30K train images are shuffled (seeded) into train / val / decision; test sources map to
    fixed test splits (see SPLIT_BY_SOURCE). A training image that also occurs in a test source is
    dropped from training so that no image is shared between training and evaluation.
    """
    df = df.copy()
    is_train = df["source_split"] == TRAIN_SOURCE
    unknown = set(df.loc[~is_train, "source_split"]) - set(SPLIT_BY_SOURCE)
    if unknown:
        raise ValueError(f"Unknown source splits: {sorted(unknown)}")

    test_images = set(df.loc[~is_train, "image_id"])
    leaked = is_train & df["image_id"].isin(test_images)
    if leaked.any():
        log.warning("Dropping %d training captions whose images belong to a test split", int(leaked.sum()))
        df = df[~leaked].copy()
        is_train = df["source_split"] == TRAIN_SOURCE

    train_images = sorted(df.loc[is_train, "image_id"].unique())
    random.Random(cfg.seed).shuffle(train_images)
    n = len(train_images)
    n_val = min(cfg.val_images, int(n * MAX_VAL_FRACTION))
    n_decision = min(cfg.decision_images, int(n * MAX_DECISION_FRACTION))
    assignment = dict.fromkeys(train_images[:n_val], "val")
    assignment.update(dict.fromkeys(train_images[n_val:n_val + n_decision], "decision"))

    df["split"] = df["source_split"].map(SPLIT_BY_SOURCE)
    df.loc[is_train, "split"] = df.loc[is_train, "image_id"].map(assignment).fillna("train")
    return df.reset_index(drop=True)


def _load_negative_fns(neg_fn: NegativeFn | None, trap_fn: TrapFn | None) -> tuple[NegativeFn, TrapFn]:
    if neg_fn is None or trap_fn is None:
        negatives = importlib.import_module("semconsist.data.negatives")
        neg_fn = neg_fn or negatives.make_negatives
        trap_fn = trap_fn or negatives.make_translation_traps
    return neg_fn, trap_fn


class _GuardedGenerator:
    """Calls a heuristic generator, treating a crash on one caption as "no variants" (logged)."""

    def __init__(self, fn: Callable[..., list[dict]]):
        self.fn = fn
        self.failures = 0

    def __call__(self, caption: str, *args) -> list[dict]:
        try:
            return self.fn(caption, *args)
        except Exception as exc:  # one odd caption must not abort a 30k-caption build
            self.failures += 1
            if self.failures <= 3:
                log.warning("%s failed on %r: %r", getattr(self.fn, "__name__", self.fn), caption, exc)
            return []


def _other_image_negative(
    pool: list[tuple[str, str]], image_id: str, used_texts: set[str], rng: random.Random
) -> dict | None:
    """Pick a caption of a different image from the same split."""
    if len(pool) < 2:
        return None
    for _ in range(OTHER_IMAGE_ATTEMPTS):
        other_id, text = pool[rng.randrange(len(pool))]
        if other_id != image_id and text not in used_texts:
            return {"text_uk": text, "neg_type": "other_image", "changed_from": None, "changed_to": other_id}
    return None


def _textual_negative(
    candidates: list[dict], used_types: set[str], used_texts: set[str], rng: random.Random
) -> dict | None:
    """Pick an edited caption, choosing the negative type uniformly first to keep types balanced."""
    by_type: dict[str, list[dict]] = defaultdict(list)
    for cand in candidates:
        if cand["text"] not in used_texts:
            by_type[cand["neg_type"]].append(cand)
    if not by_type:
        return None
    types = sorted(by_type)
    neg_type = rng.choice([t for t in types if t not in used_types] or types)
    cand = rng.choice(by_type[neg_type])
    return {
        "text_uk": cand["text"],
        "neg_type": neg_type,
        "changed_from": cand.get("changed_from"),
        "changed_to": cand.get("changed_to"),
    }


def _caption_pairs(
    row,
    pool: list[tuple[str, str]],
    rng: random.Random,
    neg_per_pos: int,
    other_image_neg_prob: float,
    with_trap: bool,
    neg_fn: NegativeFn,
    trap_fn: TrapFn,
) -> list[dict]:
    """Positive, negatives and (optionally) a translation trap for one caption."""
    caption = row.caption_uk
    base = {"image_id": row.image_id, "image_path": row.image_path, "split": row.split}
    out = [{**base, "text_uk": caption, "label": config.LABEL_CONSISTENT,
            "neg_type": "none", "changed_from": None, "changed_to": None}]

    candidates: list[dict] | None = None
    used_texts, used_types = {caption}, set()
    for _ in range(neg_per_pos):
        neg = None
        if rng.random() < other_image_neg_prob:
            neg = _other_image_negative(pool, row.image_id, used_texts, rng)
        if neg is None:
            if candidates is None:
                candidates = [c for c in neg_fn(caption, rng) if c["text"].strip() and c["text"] != caption]
            neg = _textual_negative(candidates, used_types, used_texts, rng)
        if neg is None:
            neg = _other_image_negative(pool, row.image_id, used_texts, rng)
        if neg is None:
            continue
        used_texts.add(neg["text_uk"])
        used_types.add(neg["neg_type"])
        out.append({**base, **neg, "label": config.LABEL_INCONSISTENT})

    if with_trap:
        traps = [t for t in trap_fn(caption) if t["text"].strip() and t["text"] != caption]
        if traps:
            trap = rng.choice(traps)
            out.append({**base, "text_uk": trap["text"], "label": LABEL_AMBIGUOUS,
                        "neg_type": TRAP_TYPE, "changed_from": trap.get("changed_from"),
                        "changed_to": trap.get("changed_to")})
    return out


def build_pairs(
    df: pd.DataFrame,
    rng: random.Random,
    neg_per_pos: int = 1,
    other_image_neg_prob: float = 0.25,
    include_traps: bool = True,
    *,
    neg_fn: NegativeFn | None = None,
    trap_fn: TrapFn | None = None,
) -> pd.DataFrame:
    """Turn captions (columns image_id, image_path, caption_uk, split) into labelled pairs.

    Each negative is an other-image caption with probability ``other_image_neg_prob``, otherwise a
    textual edit; if no edit applies to a caption, an other-image caption is used instead.
    ``neg_fn`` / ``trap_fn`` default to ``semconsist.data.negatives`` and can be injected in tests;
    an exception raised by them for a caption is logged and treated as "no variants".
    """
    required = {"image_id", "image_path", "caption_uk", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"build_pairs: missing columns {sorted(missing)}")
    neg_fn, trap_fn = (_GuardedGenerator(fn) for fn in _load_negative_fns(neg_fn, trap_fn))

    base_seed = rng.getrandbits(64)
    records: list[dict] = []
    for split, group in df.groupby("split", sort=True):
        # A generator per split keeps e.g. the test pairs unchanged when the training subset changes.
        split_rng = random.Random(f"{base_seed}:{split}")
        pool = list(zip(group["image_id"], group["caption_uk"]))
        with_trap = include_traps and split not in NO_TRAP_SPLITS
        for row in group.itertuples(index=False):
            source = len(records)  # pair_id of this caption's positive pair
            records.extend({**rec, "source_pair_id": source} for rec in _caption_pairs(
                row, pool, split_rng, neg_per_pos, other_image_neg_prob, with_trap, neg_fn, trap_fn))

    for gen in (neg_fn, trap_fn):
        if gen.failures:
            log.warning("%s failed on %d captions; they got other-image negatives / no trap instead",
                        getattr(gen.fn, "__name__", gen.fn), gen.failures)

    pairs = pd.DataFrame.from_records(records, columns=PAIR_COLUMNS[1:])
    pairs.insert(0, "pair_id", range(len(pairs)))
    pairs["label"] = pairs["label"].astype("int64")
    pairs["source_pair_id"] = pairs["source_pair_id"].astype("int64")
    return pairs


def normalize_english(text: str) -> str:
    """Lowercased words without punctuation and articles ("A blue bike." == "the blue bike")."""
    return " ".join(w for w in re.findall(r"[a-z0-9']+", str(text).lower()) if w not in _EN_ARTICLES)


def mark_collapsed_traps(pairs: pd.DataFrame, text_en_col: str = "text_en") -> pd.DataFrame:
    """Keep ``translation_trap`` only where the translation loses the trap's distinction.

    A trap is meant to differ from its caption only in a distinction that English loses; when the
    translator keeps the two apart with its own word ("little girl" vs "girl", "women" vs "players",
    see :func:`distinction_visible`), both paths can see the change, so the trap is retyped
    ``trap_visible`` (still label -1) and reported separately. A rephrasing of an unrelated part of the
    sentence does not make a trap visible. Idempotent.
    """
    if text_en_col not in pairs.columns or "source_pair_id" not in pairs.columns:
        raise ValueError(f"mark_collapsed_traps needs columns {text_en_col!r} and 'source_pair_id'")
    out = pairs.copy()
    is_trap = out["neg_type"].isin([TRAP_TYPE, VISIBLE_TRAP_TYPE])
    if not is_trap.any():
        return out
    en_by_id = dict(zip(out["pair_id"], out[text_en_col].astype(str)))
    traps = out.loc[is_trap]
    visible = pd.Series([
        distinction_visible(en_by_id.get(src, ""), str(en), f, t)
        for src, en, f, t in zip(traps["source_pair_id"], traps[text_en_col], traps["changed_from"], traps["changed_to"])
    ], index=traps.index, dtype=bool)
    out.loc[is_trap, "neg_type"] = visible.map({False: TRAP_TYPE, True: VISIBLE_TRAP_TYPE})
    same = traps[text_en_col].map(normalize_english) == traps["source_pair_id"].map(en_by_id).map(normalize_english)
    log.info("Translation traps: %d collapse in English (%d of them with a rephrased other part), %d stay visible",
             int((~visible).sum()), int((~visible & ~same).sum()), int(visible.sum()))
    return out


def _limit_train_images(df: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    """Keep a seeded random subset of ``limit`` Multi30K training images (test splits untouched)."""
    is_train = df["source_split"] == TRAIN_SOURCE
    images = sorted(df.loc[is_train, "image_id"].unique())
    keep = set(random.Random(seed).sample(images, min(limit, len(images))))
    return df[~is_train | df["image_id"].isin(keep)].reset_index(drop=True)


def build_dataset(
    limit_images: int | None = None,
    include_xm3600: bool = True,
    seed: int = config.SEED,
    *,
    splits: tuple[str, ...] = DEFAULT_SPLITS,
    xm3600_limit: int | None = None,
    neg_per_pos: int = 1,
    other_image_neg_prob: float = 0.25,
    include_traps: bool = True,
    split_cfg: SplitConfig | None = None,
    out_path: Path | None = None,
    neg_fn: NegativeFn | None = None,
    trap_fn: TrapFn | None = None,
) -> pd.DataFrame:
    """Load Multi30K-uk (+ XM3600-uk), extract needed images, split, build pairs and save them.

    ``limit_images`` limits only the Multi30K training images; ``xm3600_limit`` limits XM3600 images.
    Captions whose image file is unavailable are dropped with a warning.
    """
    df = load_multi30k(splits)
    if limit_images is not None:
        df = _limit_train_images(df, limit_images, seed)

    paths = ensure_flickr_images(df["image_file"].tolist())
    df["image_path"] = df["image_file"].map(lambda f: str(paths[f]) if f in paths else None)
    no_image = df["image_path"].isna()
    if no_image.any():
        per_split = df.loc[no_image, "source_split"].value_counts().to_dict()
        log.warning("Dropping %d captions without image files: %s", int(no_image.sum()), per_split)
        df = df[~no_image]

    frames = [df[["image_id", "image_path", "caption_uk", "caption_en", "source_split"]]]
    if include_xm3600:
        xm = load_xm3600_uk(limit=xm3600_limit)
        xm["source_split"] = "xm3600"
        frames.append(xm)
    data = pd.concat(frames, ignore_index=True)

    data = make_splits(data, split_cfg or SplitConfig(seed=seed))
    pairs = build_pairs(
        data, random.Random(seed), neg_per_pos=neg_per_pos, other_image_neg_prob=other_image_neg_prob,
        include_traps=include_traps, neg_fn=neg_fn, trap_fn=trap_fn,
    )

    out_path = Path(out_path or config.PAIRS_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(out_path, index=False)
    log.info("Saved %d pairs to %s", len(pairs), out_path)
    return pairs


def summarize_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Pair counts per split and negative type (with totals)."""
    return pd.crosstab(pairs["split"], pairs["neg_type"], margins=True, margins_name="total")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build image-text pairs (pairs.parquet).")
    parser.add_argument("--limit-images", type=int, default=None, help="number of Multi30K training images")
    parser.add_argument("--xm3600-limit", type=int, default=None, help="number of XM3600 images")
    parser.add_argument("--no-xm3600", action="store_true")
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    parser.add_argument("--neg-per-pos", type=int, default=1)
    parser.add_argument("--other-image-prob", type=float, default=0.25)
    parser.add_argument("--no-traps", action="store_true")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    pairs = build_dataset(
        limit_images=args.limit_images, include_xm3600=not args.no_xm3600, seed=args.seed,
        splits=tuple(args.splits), xm3600_limit=args.xm3600_limit, neg_per_pos=args.neg_per_pos,
        other_image_neg_prob=args.other_image_prob, include_traps=not args.no_traps, out_path=args.out,
    )
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summarize_pairs(pairs))
        print(pairs.groupby("split")["image_id"].nunique().rename("images").to_string())


if __name__ == "__main__":
    main()
