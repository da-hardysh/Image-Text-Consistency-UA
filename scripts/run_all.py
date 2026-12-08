"""Run the whole experiment end to end.

Steps (each can be skipped with a --skip-* flag):
    download   fetch raw datasets that are missing (Multi30K-uk, split lists, Flickr30K, XM3600)
    data       build image-disjoint splits and labelled pairs (data/processed/pairs.parquet)
    translate  translate every Ukrainian text to English with NLLB-200 (cached)
    mt_eval    BLEU / chrF of NLLB against the human English captions of Multi30K tests
    extra      NLLB translation confidence of every evaluation text and the clauses of multi-clause texts
    zero_shot  score evaluation pairs with untrained SigLIP 2 (path A) and path B
    train_a    fine-tune path A on Ukrainian pairs
    train_b    fine-tune path B (each --path-b-backbones network) on the English translations of the same pairs
    score      score evaluation pairs (and clauses) with the fine-tuned paths
    decision   choose the path B backbone, fusion features and abstention rule by cross-validated AURC on the
               'decision' split (only among the allowed ones: --path-b-backbones / --fusion-features /
               --uncertainty), fit them on that split and publish the chosen path B as checkpoints/path_B
    evaluate   metrics, summary.md and figures in outputs/results (other backbones: outputs/results/path_b_<name>)

train_a ... evaluate run once per training seed (--train-seeds; data and pairs stay the same, set by
--seed). The first training seed writes to the usual places (outputs/checkpoints/path_*, outputs/results),
every other one to outputs/checkpoints/seed_<s>/ and outputs/results/seed_<s>/; with several seeds
outputs/results/metrics_seeds.csv and a section of summary.md report the mean and spread over seeds.
A path whose finished checkpoint was trained on the same data with the same settings is not retrained
(--retrain forces it), so an interrupted run resumes by repeating the same command.

The defaults (path B backbone, abstention rule, fusion features) are the configuration chosen on the decision
split by the comparison run (--compare); see the section «Чи допомагає розбіжність шляхів» of summary.md.

Examples:
    python scripts/run_all.py --quick                 # small run on a Mac (about 10 min, one seed)
    # the comparison of path B backbones and abstention rules (medium size, one seed):
    python scripts/run_all.py --limit-images 6000 --epochs 3 --train-seeds 42 --test-splits test_2016_flickr --compare
    python scripts/run_all.py --device cuda           # full run on a GPU (Google Colab), seeds 42 43 44
    python scripts/run_all.py --skip-train            # re-score and re-evaluate existing checkpoints
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import shutil
import sys
import time
import urllib.request
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from semconsist import config  # noqa: E402  (sets HF_HOME before any model is loaded)

log = logging.getLogger("run_all")

SCORED_PATH = config.RESULTS / "scored_pairs.parquet"
RUN_LOG_PATH = config.RESULTS / "run_all.json"
MT_QUALITY_PATH = config.RESULTS / "mt_quality.csv"
SUMMARY_PATH = config.RESULTS / "summary.md"

TEST_SPLITS = ("test_2016_flickr", "test_2017_flickr", "test_2018_flickr")
TRAIN_SEEDS = (42, 43, 44)
SEED_TABLES = ("metrics_seeds.csv", "metrics_seed_tests.csv")
TEXT_COLUMN = {"A": "text_uk", "B": "text_en"}

MULTI30K_UK_REPO = "turuta/Multi30k-uk"
XM3600_REPO = "floschne/xm3600"
FLICKR_REPO = "nlphuji/flickr30k"
SPLITS_URL = "https://raw.githubusercontent.com/multi30k/dataset/master/data/task1/image_splits/{name}.txt"

QUICK_DEFAULTS = {"limit_images": 1000, "xm3600_limit": 300, "test_splits": ["test_2016_flickr"], "epochs": 2,
                  "train_seeds": [config.SEED]}


# --------------------------------------------------------------------------- helpers
@contextmanager
def step(name: str, timings: dict[str, float]):
    log.info("========== %s ==========", name)
    t0 = time.perf_counter()
    yield
    timings[name] = round(time.perf_counter() - t0, 1)
    log.info("---------- %s done in %.1f s", name, timings[name])


def free_memory() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def write_run_log(run: dict) -> None:
    RUN_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    RUN_LOG_PATH.write_text(json.dumps(run, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


# --------------------------------------------------------------------------- download
def raw_data_targets(include_xm3600: bool = True) -> list[tuple[str | None, str, Path]]:
    """(hub dataset repo or None for a plain URL, file name, local target) of every raw file."""
    targets: list[tuple[str | None, str, Path]] = []
    for split in ("train", *TEST_SPLITS):
        targets.append((MULTI30K_UK_REPO, f"{split}.json", config.MULTI30K_UK_DIR / f"{split}.json"))
        targets.append((None, SPLITS_URL.format(name=split), config.MULTI30K_SPLITS_DIR / f"{split}.txt"))
    for name in ("flickr_annotations_30k.csv", "flickr30k-images.zip"):  # the zip is 4.4 GB
        targets.append((FLICKR_REPO, name, config.FLICKR_DIR / name))
    if include_xm3600:
        for lang in ("uk", "en"):
            name = f"data/{lang}-00000-of-00001.parquet"
            targets.append((XM3600_REPO, name, config.XM3600_DIR.parent / name))
    return targets


def missing_raw_data(include_xm3600: bool = True) -> list[tuple[str | None, str, Path]]:
    return [t for t in raw_data_targets(include_xm3600) if not (t[2].exists() and t[2].stat().st_size > 0)]


def download_raw_data(include_xm3600: bool = True) -> None:
    """Fetch every raw file that is not on disk yet (idempotent)."""
    missing = missing_raw_data(include_xm3600)
    if not missing:
        return
    from huggingface_hub import hf_hub_download

    for repo, name, target in missing:
        log.info("Downloading %s", name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if repo is None:
            urllib.request.urlretrieve(name, target)
        else:
            local_dir = target.parent if "/" not in name else target.parents[name.count("/")]
            hf_hub_download(repo, name, repo_type="dataset", local_dir=local_dir)


# --------------------------------------------------------------------------- data and translation
def build_pairs_file(args) -> pd.DataFrame:
    from semconsist.data.build import build_dataset

    return build_dataset(
        limit_images=args.limit_images,
        include_xm3600=not args.no_xm3600,
        seed=args.seed,
        splits=("train", *args.test_splits),
        xm3600_limit=args.xm3600_limit,
    )


def load_pairs() -> pd.DataFrame:
    if not config.PAIRS_PATH.exists():
        raise SystemExit(f"{config.PAIRS_PATH} not found: run without --skip-data first")
    return pd.read_parquet(config.PAIRS_PATH)


def log_pairs(pairs: pd.DataFrame) -> dict:
    stats = (
        pairs.groupby("split")
        .agg(images=("image_id", "nunique"), pairs=("pair_id", "size"),
             positives=("label", lambda s: int((s == 1).sum())),
             negatives=("label", lambda s: int((s == 0).sum())),
             traps=("label", lambda s: int((s == -1).sum())))
    )
    log.info("Pairs per split:\n%s", stats.to_string())
    return stats.to_dict(orient="index")


def translate_pairs(pairs: pd.DataFrame, translator) -> pd.DataFrame:
    from semconsist.translate import add_translations

    pairs = mark_traps(add_translations(pairs, translator))
    pairs.to_parquet(config.PAIRS_PATH, index=False)
    return pairs


def mark_traps(pairs: pd.DataFrame) -> pd.DataFrame:
    """Keep the trap type only for traps that translate like their source caption (see build.py)."""
    if not {"text_en", "source_pair_id"} <= set(pairs.columns):
        return pairs
    from semconsist.data.build import mark_collapsed_traps

    return mark_collapsed_traps(pairs)


def evaluate_translation(translator, test_splits: list[str]) -> pd.DataFrame:
    """Corpus BLEU / chrF of NLLB-200 against the parallel English captions of Multi30K."""
    import sacrebleu

    from semconsist.data.multi30k import load_multi30k

    rows = []
    for split in test_splits:
        df = load_multi30k(splits=(split,))
        hyps = translator.translate(df["caption_uk"].tolist())
        refs = [df["caption_en"].tolist()]
        rows.append({
            "split": split,
            "sentences": len(df),
            "bleu": round(sacrebleu.corpus_bleu(hyps, refs).score, 2),
            "chrf": round(sacrebleu.corpus_chrf(hyps, refs).score, 2),
        })
    result = pd.DataFrame(rows)
    result.to_csv(MT_QUALITY_PATH, index=False)
    log.info("Translation quality:\n%s", result.to_string(index=False))
    return result


# --------------------------------------------------------------------------- scoring
SCORE_PREFIXES = ("pA", "pB", "dis_clause_max", "mt_logprob")


def is_score_column(name: str) -> bool:
    """Columns computed by this script (path scores, clause disagreement, translation confidence)."""
    return any(name == p or name.startswith(p + "_") for p in SCORE_PREFIXES)


def eval_frame(pairs: pd.DataFrame, scored_path: Path = SCORED_PATH,
               columns: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Pairs outside the training split, with scores of an earlier run on the same pairs merged in.

    ``columns`` limits the merged columns (default: every score column of the earlier run).
    """
    frame = pairs.loc[pairs["split"] != "train"].reset_index(drop=True)
    if not scored_path.exists():
        return frame
    previous = pd.read_parquet(scored_path)
    key = ["pair_id", "text_uk"]
    if not previous[key].reset_index(drop=True).equals(frame[key]):
        log.info("Ignoring %s: it was computed for other pairs", scored_path)
        return frame
    wanted = columns if columns is not None else [c for c in previous.columns if is_score_column(c)]
    for col in wanted:
        if col in previous.columns:
            frame[col] = previous[col].to_numpy()
    return frame


def load_path_model(key: str, device: str, zero_shot: bool, checkpoint_dir: Path | None = None,
                    backbone: str | None = None):
    from semconsist.scoring import PathModel

    model = PathModel.load(key, checkpoint_dir, device=device, zero_shot=zero_shot, backbone=backbone)
    if not zero_shot and model.mode != "trained":
        log.warning("Path %s has no finished checkpoint: using zero-shot scores as 'trained'", key)
    if key == "B" and backbone and model.backbone != backbone:
        raise SystemExit(f"{checkpoint_dir} holds a {model.backbone} model, expected {backbone}")
    return model


def score_path(key: str, frame: pd.DataFrame, device: str, zero_shot: bool,
               checkpoint_dir: Path | None = None, backbone: str | None = None,
               clauses: pd.DataFrame | None = None) -> tuple:
    """(scores of frame, scores of the clause table or None, model mode) of one path."""
    model = load_path_model(key, device, zero_shot, checkpoint_dir, backbone)
    scores = model.score_pairs(frame, TEXT_COLUMN[key])
    clause_scores = None
    if clauses is not None and len(clauses):
        clause_scores = model.score_pairs(clauses, "clause_uk" if key == "A" else "clause_en")
    mode = model.mode
    del model
    free_memory()
    return scores, clause_scores, mode


def save_scored(frame: pd.DataFrame, path: Path = SCORED_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def seed_dirs(seed: int, primary: bool) -> tuple[Path, Path]:
    """(checkpoint root, results dir) of a training seed; the first seed uses the standard locations."""
    if primary:
        return config.CHECKPOINTS, config.RESULTS
    return config.CHECKPOINTS / f"seed_{seed}", config.RESULTS / f"seed_{seed}"


def insert_summary_section(lines: list[str], summary_path: Path = SUMMARY_PATH, before: str = "## Рисунки") -> None:
    """Insert a Markdown section into summary.md before ``before`` (or append it)."""
    text = summary_path.read_text(encoding="utf-8") if summary_path.exists() else ""
    block = "\n".join(lines).rstrip() + "\n\n"
    at = text.find(before)
    text = text[:at] + block + text[at:] if at >= 0 else text.rstrip() + "\n\n" + block
    summary_path.write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- extra features and backbones
def add_extra_features(frame: pd.DataFrame, translator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """NLLB confidence of every text and the clause table (with clause translations) of the frame."""
    from semconsist.features import clause_table

    frame = frame.copy()
    _, frame["mt_logprob"] = translator.translate_with_scores(frame["text_uk"].tolist(), show_progress=True)
    clauses = clause_table(frame)
    clauses["clause_en"] = translator.translate(clauses["clause_uk"].tolist(), show_progress=True)
    return frame, clauses


def backbone_frame(part: pd.DataFrame, backbone: str) -> pd.DataFrame:
    """Copy of a scored frame whose pB / pB_zs / dis_clause_max columns are those of one Path B backbone.

    A generic column without its ``<name>_<backbone>`` source is dropped: it may belong to another backbone.
    """
    out = part.copy()
    for col in ("pB", "pB_zs", "dis_clause_max"):
        src = f"{col}_{backbone}"
        if src in out.columns:
            out[col] = out[src]
        elif col in out.columns:
            out = out.drop(columns=col)
    return out


def decision_data(part: pd.DataFrame, backbone: str, split: str = "decision") -> tuple:
    """(pA, pB, labels, extra) of the decision split for one backbone."""
    from semconsist.features import extra_from_frame

    frame = backbone_frame(part, backbone)
    frame = frame[(frame["split"] == split) & frame["label"].isin((0, 1))].dropna(subset=["pA", "pB"])
    return frame["pA"].to_numpy(), frame["pB"].to_numpy(), frame["label"].to_numpy(), extra_from_frame(frame)


def publish_checkpoint(src: Path, dst: Path) -> None:
    """Replace ``dst`` by a copy of the finished checkpoint ``src`` (the web app reads ``dst``)."""
    if src.resolve() == dst.resolve():
        return
    staging = dst.with_name(dst.name + ".publish")
    shutil.rmtree(staging, ignore_errors=True)
    shutil.copytree(src, staging)
    old = dst.with_name(dst.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if dst.exists():
        os.replace(dst, old)
    os.replace(staging, dst)
    shutil.rmtree(old, ignore_errors=True)


def backbone_section(selection: pd.DataFrame, chosen: dict, evaluations: dict[str, dict],
                     decisions: dict) -> list[str]:
    """Markdown subsections about the configuration choice and the Path B backbones (summary.md)."""
    from semconsist.evaluate import FEATURE_SET_UK, SPLIT_UK, _ci, _num, _pct, _signed, selection_table_lines
    from semconsist.decision import UNCERTAINTY_UK

    bk_uk = config.PATH_B_BACKBONE_UK
    best = chosen["backbone"]
    lines = []
    sel = selection.copy()
    keep = pd.Series(False, index=sel.index)
    for bk, d in decisions.items():  # rows with the fusion feature set chosen for that backbone
        keep |= (sel["backbone"] == bk) & (sel["features"] == d.features)
    lowest = sel[sel["lowest_aurc"]].iloc[0] if "lowest_aurc" in sel and sel["lowest_aurc"].any() else None
    lines += selection_table_lines(
        sel[keep], "### Вибір конфігурації на калібрувальній вибірці", backbone_col=sel["backbone"].nunique() > 1)
    rule_text = ("Правило вибору — «одна стандартна похибка»: серед конфігурацій, чий AURC не більший за найнижчий "
                 "більш ніж на одну стандартну похибку різниці (за тими самими блоками), береться найпростіша "
                 "(спершу простіше правило відмови, потім менше ознак поєднання). Так складніша модель не перемагає "
                 "через випадковий виграш у п'ятому знаку після коми.")
    if lowest is not None and not bool(lowest["selected"]):
        rule_text += (f" Найнижчий AURC ({_num(lowest['cv_aurc'], 4)}) мала конфігурація «{bk_uk.get(lowest['backbone'], lowest['backbone'])}, "
                      f"ознаки {FEATURE_SET_UK.get(lowest['features'], lowest['features'])}, "
                      f"{UNCERTAINTY_UK.get(lowest['uncertainty'], lowest['uncertainty'])}», але вибрана простіша "
                      f"відстає від неї лише на {_num(chosen['diff_vs_lowest'], 5)} (стандартна похибка "
                      f"{_num(chosen['diff_vs_lowest_se'], 5)}); на тестових вибірках показано обидві.")
    lines[-1:-1] = ["",
                    f"Перехресна перевірка: {int(sel['n_folds'].iloc[0])} блоків (5 частин × 3 повтори) на "
                    f"{int(sel['n_pairs'].iloc[0])} парах калібрувальної вибірки; у кожному блоці поєднання шляхів і "
                    "правило відмови навчено лише на решті пар. Показано набір ознак поєднання, вибраний для кожного "
                    "шляху B; повна таблиця (обидва набори ознак) — у файлі selection_decision_split.csv. "
                    + rule_text + f" Вибрано: шлях B — **{bk_uk.get(best, best)}**, правило — "
                    f"**{UNCERTAINTY_UK.get(chosen['uncertainty'], chosen['uncertainty'])}**."]
    if len(evaluations) > 1:
        lines += ["### Шлях B: CLIP чи SigLIP 2", "",
                  "SigLIP 2 у шляху B — та сама мережа, що й у шляху A, тож розбіжність шляхів тоді залежить лише від "
                  "мови опису (українська проти англійського перекладу). Кожен варіант шляху B навчено однаково; "
                  "для кожного показано його найкращу конфігурацію з калібрувальної вибірки.", "",
                  "| Вибірка | Шлях B | ROC-AUC шляху B | ROC-AUC A + B | Точність A + B | Правило відмови "
                  "| AURC правила | AURC «лише впевненість» | Δ AURC [95 % ДІ] |",
                  "|---|---|---:|---:|---:|---|---:|---:|---:|"]
        f3, f4 = (lambda v: _num(v, 3)), (lambda v: _num(v, 4))
        splits = []
        for ev in evaluations.values():
            splits += [s for s in ev["main"]["split"].unique() if s not in splits]
        for split in splits:
            for bk, ev in evaluations.items():
                m = ev["main"][ev["main"]["split"] == split].set_index("variant")
                if m.empty:
                    continue
                u = ev["uncertainty"]
                u = u[(u["split"] == split) & (u["variant"] == "full") & (u["reference"] == "base_conf")] \
                    if not u.empty else u
                rb, rf = m.loc["path_B"], m.loc["fusion"]
                rule = UNCERTAINTY_UK.get(decisions[bk].uncertainty, decisions[bk].uncertainty).replace("|", "\\|")
                if len(u):
                    r = u.iloc[0]
                    aurc, base = f4(r["aurc"]), f4(r["aurc_ref"])
                    diff = f"{_signed(r['diff_aurc'], f4)} {_ci(r.get('diff_aurc_low', np.nan), r.get('diff_aurc_high', np.nan), f4)}"
                else:
                    aurc, base, diff = f4(m.loc["full", "aurc"]), f4(m.loc["base_conf", "aurc"]), "—"
                lines.append(f"| {SPLIT_UK.get(split, split)} | {bk_uk.get(bk, bk)}{' ✔' if bk == best else ''} | "
                             f"{f3(rb['roc_auc'])} {_ci(rb.get('roc_auc_low', np.nan), rb.get('roc_auc_high', np.nan), f3)} | "
                             f"{f3(rf['roc_auc'])} {_ci(rf.get('roc_auc_low', np.nan), rf.get('roc_auc_high', np.nan), f3)} | "
                             f"{_pct(rf['accuracy'])} | {rule} | {aurc} | {base} | {diff} |")
        lines.append("")
    return lines


def short_answer(chosen: dict, selection: pd.DataFrame, ev: dict, decision) -> list[str]:
    """«Коротка відповідь» to the question of the section, generated from the numbers (decision split + tests)."""
    from semconsist.decision import UNCERTAINTY_UK
    from semconsist.evaluate import SPLIT_UK, TRAP_TYPE, _num, _pct

    lines = ["### Коротка відповідь", ""]
    spec = chosen["uncertainty"]
    uses_dis = spec not in ("confidence", "learned:conf", "learned:conf+mt")
    conf_row = selection[(selection["backbone"] == chosen["backbone"]) & (selection["features"] == chosen["features"])
                         & (selection["uncertainty"] == "confidence")]
    if spec == "confidence" and not bool(selection["allowed"].all()):
        overall = selection.sort_values("cv_aurc", kind="stable").iloc[0]
        lines.append("- Правило задано параметром запуску (базова відмова за ймовірністю передбаченого класу), а не "
                     "вибрано" + (": воно ж має й найнижчий AURC на калібрувальній вибірці "
                                  f"({_num(overall['cv_aurc'], 4)})." if overall["uncertainty"] == "confidence" else
                                  ": найнижчий AURC на калібрувальній вибірці має «"
                                  f"{UNCERTAINTY_UK.get(overall['uncertainty'], overall['uncertainty'])}» "
                                  f"({_num(overall['cv_aurc'], 4)}; базове — "
                                  f"{_num(conf_row['cv_aurc'].iloc[0], 4) if len(conf_row) else '—'})."))
    elif spec == "confidence":
        lines.append("- На калібрувальній вибірці жодне інше правило (з розбіжністю шляхів чи навчений прогноз помилки) "
                     "не дало AURC, нижчого за відмову лише за сукупною впевненістю більш ніж на одну стандартну "
                     "похибку, тому за правилом «однієї стандартної похибки» вибрано базове правило.")
    else:
        overall = selection.sort_values("cv_aurc", kind="stable").iloc[0]
        is_best = bool(selection["allowed"].all())  # every candidate allowed: the rule was chosen, not fixed
        if not is_best:
            lines.append(f"- Правило задано параметром запуску, а не вибрано: найнижчий AURC на калібрувальній вибірці "
                         f"має «{UNCERTAINTY_UK.get(overall['uncertainty'], overall['uncertainty'])}» "
                         f"({_num(overall['cv_aurc'], 4)}).")
        lines.append(f"- На калібрувальній вибірці {'вибрано' if is_best else 'задане'} правило "
                     f"«{UNCERTAINTY_UK.get(spec, spec)}»: AURC "
                     f"{_num(chosen['cv_aurc'], 4)} проти {_num(conf_row['cv_aurc'].iloc[0], 4) if len(conf_row) else '—'} "
                     f"у відмови лише за впевненістю (різниця {_num(chosen['diff_vs_confidence'], 4)} ± "
                     f"{_num(chosen['diff_vs_confidence_se'], 4)}, краще в {_pct(chosen['share_folds_better'], 0)} блоків)."
                     + ("" if uses_dis else " Це правило **не використовує розбіжність шляхів**"
                        + (": його перевага над базовим — від навченої оцінки впевненості, а не від розбіжності."
                           if chosen["diff_vs_confidence"] + chosen["diff_vs_confidence_se"] < 0 else
                           ", і на калібрувальній вибірці воно не краще за базове більш ніж на одну стандартну похибку.")))
        same = selection[(selection["backbone"] == chosen["backbone"]) & (selection["features"] == chosen["features"])]
        same = same.set_index("uncertainty")["cv_aurc"]
        if {"learned:conf", "learned:conf+dis"} <= set(same.index):
            lines.append(f"- Додавання розбіжностей до навченого прогнозу помилки на калібрувальній вибірці: AURC "
                         f"{_num(same['learned:conf+dis'], 4)} з ними проти {_num(same['learned:conf'], 4)} без них.")
    unc = ev.get("uncertainty", pd.DataFrame())
    if not unc.empty:
        sel = unc[(unc["variant"] == "full") & (unc["reference"] == "base_conf")]
        for r in sel.itertuples(index=False):
            g = r._asdict()
            lo, hi = g.get("diff_aurc_low", np.nan), g.get("diff_aurc_high", np.nan)
            if spec == "confidence":
                lines.append(f"- {SPLIT_UK.get(r.split, r.split)}: вибране правило і є базовим — AURC {_num(r.aurc, 4)} "
                             f"[{_num(g.get('aurc_low', np.nan), 4)}; {_num(g.get('aurc_high', np.nan), 4)}], точність за "
                             f"покриття 80 % — {_pct(r.selacc_80)}, за 90 % — {_pct(r.selacc_90)}.")
                continue
            verdict = ("значуще краще за базовий" if hi < 0 else "значуще гірше за базовий" if lo > 0
                       else "різниця з базовим статистично не значуща")
            lines.append(f"- {SPLIT_UK.get(r.split, r.split)}: AURC {_num(r.aurc, 4)} проти {_num(r.aurc_ref, 4)} "
                         f"(Δ {_num(r.diff_aurc, 4)}, 95 % ДІ [{_num(lo, 4)}; {_num(hi, 4)}]) — {verdict}; точність за "
                         f"покриття 80 %: {_pct(r.selacc_80)} проти {_pct(r.selacc_80_ref)}, за 90 %: "
                         f"{_pct(r.selacc_90)} проти {_pct(r.selacc_90_ref)}.")
        dis_rules = unc[(unc["reference"] == "base_conf") & (unc["variant"] != "full") & unc["uncertainty"].isin(
            ["veto", "soft:dis_prob", "soft:dis_logit", "soft:dis_cal", "soft:dis_clause", "learned:conf+dis",
             "learned:conf+dis+mt"])]
        better = dis_rules[dis_rules["diff_aurc_high"] < 0] if "diff_aurc_high" in dis_rules else dis_rules.iloc[0:0]
        worse = dis_rules[dis_rules["diff_aurc_low"] > 0] if "diff_aurc_low" in dis_rules else dis_rules.iloc[0:0]
        lines.append(f"- Серед {dis_rules['uncertainty'].nunique()} правил, що використовують розбіжність шляхів, "
                     f"значуще кращий AURC за базовий (відмова за ймовірністю передбаченого класу) мають {len(better)} з "
                     f"{len(dis_rules)} порівнянь (усі тестові вибірки разом), значуще гірший — {len(worse)}.")
        conf_only = unc[(unc["reference"] == "base_conf") & (unc["variant"] == "unc_learned_conf")].set_index("split")
        for split, g in dis_rules.groupby("split", sort=False):
            b = g.sort_values("aurc").iloc[0]
            text = (f"  - {SPLIT_UK.get(split, split)}: найкраще з них — «{UNCERTAINTY_UK.get(b['uncertainty'], b['uncertainty'])}», "
                    f"AURC {_num(b['aurc'], 4)} проти {_num(b['aurc_ref'], 4)} у базового (Δ {_num(b['diff_aurc'], 4)} "
                    f"[{_num(b.get('diff_aurc_low', np.nan), 4)}; {_num(b.get('diff_aurc_high', np.nan), 4)}])")
            if split in conf_only.index:
                text += f"; навчений прогноз помилки лише за впевненістю — {_num(conf_only.loc[split, 'aurc'], 4)}"
            lines.append(text + ".")
        clean = unc[(unc["reference"] == "unc_learned_conf") & (unc["variant"] == "unc_learned_conf_dis")]
        for r in clean.itertuples(index=False):
            g = r._asdict()
            lo, hi = g.get("diff_aurc_low", np.nan), g.get("diff_aurc_high", np.nan)
            sig = ("розбіжності значуще покращують прогноз" if hi < 0 else
                   "з розбіжностями прогноз значуще гірший" if lo > 0 else "різниця статистично не значуща")
            lines.append(f"- Чистий внесок розбіжностей у навчений прогноз помилки ({SPLIT_UK.get(r.split, r.split)}): "
                         f"Δ AURC {_num(r.diff_aurc, 4)} [{_num(lo, 4)}; {_num(hi, 4)}] — {sig}.")
    sig_t = ev.get("signals", pd.DataFrame())
    if not sig_t.empty:
        for r in sig_t[sig_t["signal"].isin(["dis_prob", "dis_logit", "dis_cal"])].itertuples(index=False):
            info = ("додає інформацію понад впевненість" if r.cond_auroc_low > 0.5 else
                    "не додає інформації понад впевненість" if r.cond_auroc_high >= 0.5 else
                    "за однакової впевненості навіть частіше супроводжує правильні відповіді")
            lines.append(f"- {SPLIT_UK.get(r.split, r.split)}: сигнал «{r.signal_uk}» знаходить помилки з ROC-AUC "
                         f"{_num(r.auroc, 3)}, а за однакової впевненості — {_num(r.cond_auroc, 3)} "
                         f"[{_num(r.cond_auroc_low, 3)}; {_num(r.cond_auroc_high, 3)}]: {info}.")
    tr = ev.get("traps", pd.DataFrame())
    if not tr.empty:
        t = tr[(tr["split"] == "all_test") & (tr["group"] == TRAP_TYPE)].set_index("variant")
        none = tr[(tr["split"] == "all_test") & (tr["group"] == "none")].set_index("variant")
        if {"full", "base_conf"} <= set(t.index):
            lines.append(f"- Пастки перекладу ({int(t.loc['full', 'n'])}): «Не впевнений» — {_pct(t.loc['full', 'share_unsure'])} "
                         f"(базовий — {_pct(t.loc['base_conf', 'share_unsure'])}; на звичайних правильних описах — "
                         f"{_pct(none['share_unsure'].get('full', np.nan))}); через розбіжність шляхів — "
                         f"{_pct(t.loc['full'].get('unsure_by_disagreement', np.nan))} пасток.")
    lines += mechanism_lines(ev)
    if not unc.empty:
        lines += ["", conclusion_text(spec, ev, chosen_by_data=bool(selection["allowed"].all()))]
    return lines + [""]


DIS_RULES = ("veto", "soft:dis_prob", "soft:dis_logit", "soft:dis_cal", "soft:dis_clause", "learned:conf+dis",
             "learned:conf+dis+mt")


def conclusion_text(spec: str, ev: dict, chosen_by_data: bool = True) -> str:
    """«Висновок для роботи», assembled from the test comparisons (every clause states what the numbers show)."""
    from semconsist.decision import UNCERTAINTY_UK
    from semconsist.evaluate import NEG_TYPE_UK, SPLIT_UK, _num

    unc = ev.get("uncertainty", pd.DataFrame())
    base = unc[unc["reference"] == "base_conf"] if not unc.empty else unc
    dis = base[base["uncertainty"].isin(DIS_RULES)] if not base.empty else base
    better = dis[dis["diff_aurc_high"] < 0] if "diff_aurc_high" in dis else dis.iloc[0:0]
    worse = dis[dis["diff_aurc_low"] > 0] if "diff_aurc_low" in dis else dis.iloc[0:0]
    parts = ["(1) запропоновано й реалізовано двошляхову перевірку узгодженості для української мови (напряму і через "
             "переклад) з модулем відмови «Не впевнений»"]
    test = ("вето, м'яке правило, навчений прогноз помилки; вибір лише на калібрувальній вибірці, бутстреп на тестах; "
            "порівняння зі стандартною відмовою за ймовірністю передбаченого класу")
    if len(dis) and better.empty:
        text = (f"(2) розбіжність шляхів строго перевірено як сигнал невизначеності ({test}): жодне з {len(dis)} "
                "порівнянь правил з розбіжністю не дало значущо нижчого AURC")
        text += f", а {len(worse)} значуще гірші" if len(worse) else ""
        sig_t = ev.get("signals", pd.DataFrame())
        cond = sig_t[sig_t["signal"].isin(["dis_prob", "dis_logit", "dis_cal", "dis_clause"])] if not sig_t.empty else sig_t
        if len(cond):
            informative = cond[cond["cond_auroc_low"] > 0.5]
            if informative.empty:
                text += ("; за однакової впевненості розбіжність не відрізняє помилки від правильних відповідей (ROC-AUC "
                         f"від {_num(cond['cond_auroc'].min(), 2)} до {_num(cond['cond_auroc'].max(), 2)}, тобто близько "
                         "0,5): її інформація вже міститься в сукупній впевненості")
            else:
                r = informative.sort_values("cond_auroc").iloc[-1]
                text += (f"; лише сигнал «{r['signal_uk']}» ({SPLIT_UK.get(r['split'], r['split'])}) за однакової "
                         f"впевненості трохи відрізняє помилки (ROC-AUC {_num(r['cond_auroc'], 3)}), але цього не вистачає, "
                         "щоб покращити відмови")
        parts.append(text)
    elif len(dis):
        names = "; ".join(f"«{UNCERTAINTY_UK.get(r.uncertainty, r.uncertainty)}» ({SPLIT_UK.get(r.split, r.split)}, "
                          f"Δ AURC {_num(r.diff_aurc, 4)})" for r in better.itertuples(index=False))
        parts.append(f"(2) розбіжність шляхів перевірено як сигнал невизначеності ({test}): значуще кращими за базовий "
                     f"виявилися {len(better)} з {len(dis)} порівнянь — {names}"
                     + (f"; значуще гіршими — {len(worse)}" if len(worse) else ""))
    reasons = []
    ns = ev.get("negtype_signals", pd.DataFrame())
    if not ns.empty and "auroc_dis_logit" in ns:
        hard = ns[ns["neg_type"].isin(["color", "number", "object", "action"]) & (ns["n"] >= 30)]
        if len(hard) and (hard["auroc_dis_logit"] <= 0.55).all():
            reasons.append("на замінах кольору, кількості, об'єкта й дії обидва шляхи здебільшого помиляються разом "
                           f"(ROC-AUC розбіжності для цих помилок не вище {_num(hard['auroc_dis_logit'].max(), 2)})")
    tk = ev.get("trap_kinds", pd.DataFrame())
    if not tk.empty and (tk["kind"] == "all").any():
        r = tk[tk["kind"] == "all"].iloc[0]
        if r["mean_abs_dpa"] < 0.15:
            reasons.append("на пастках перекладу прямий шлях майже не реагує на тонке українське розрізнення (оцінка "
                           f"змінюється в середньому на {_num(r['mean_abs_dpa'], 3)})")
    if reasons:
        parts.append("(3) причина: " + "; ".join(reasons) + ", тож розбіжності просто нема звідки взятися")
    sel = base[base["variant"] == "full"] if not base.empty else base
    name = UNCERTAINTY_UK.get(spec, spec)
    if spec == "confidence" and chosen_by_data:
        parts.append("(4) за правилом однієї стандартної похибки на калібрувальній вибірці вибрано саме базову відмову за "
                     "ймовірністю передбаченого класу: складніші правила її не перевершили")
    elif spec == "confidence":
        parts.append("(4) у цьому запуску базову відмову задано параметром; складніші правила порівняно з нею вище")
    elif len(sel):
        if (sel["diff_aurc_high"] < 0).all():
            parts.append(f"(4) вибране правило «{name}» значуще краще за базовий на всіх тестових вибірках")
        else:
            worse_on = [SPLIT_UK.get(r.split, r.split) for r in sel.itertuples(index=False) if r.diff_aurc_low > 0]
            parts.append(f"(4) вибране на калібрувальній вибірці правило «{name}» на тесті не краще за стандартну відмову "
                         "за ймовірністю передбаченого класу"
                         + (f", а на {', '.join(worse_on)} навіть значуще гірше" if worse_on else
                            " (різниця статистично не значуща)"))
    parts.append("розбіжність шляхів сайт показує лише як пояснення (обидві оцінки і де вони розходяться), а не як "
                 "підставу для вердикту")
    lead = ("**Висновок для роботи.** На цих даних розбіжність шляхів не покращує рішення «Не впевнений» понад "
            "впевненість самої системи, і це результат, а не збій експерименту. " if len(dis) and better.empty else
            "**Висновок для роботи.** ")
    return lead + "Новизну варто подати так: " + "; ".join(parts) + "."


def mechanism_lines(ev: dict) -> list[str]:
    """Why disagreement does (not) help, from the per-type, trap-kind and coverage tables of an evaluation."""
    from semconsist.evaluate import NEG_TYPE_UK, SPLIT_UK, _num, _pct

    lines = []
    ns = ev.get("negtype_signals", pd.DataFrame())
    if not ns.empty and "auroc_dis_logit" in ns:
        for split, g in ns.groupby("split", sort=False):
            g = g.set_index("neg_type")
            hard = [t for t in ("color", "number", "object", "action") if t in g.index and g.loc[t, "n"] >= 30]
            if "none" not in g.index or not hard:
                continue
            vals = ", ".join(f"{NEG_TYPE_UK[t]} {_num(g.loc[t, 'auroc_dis_logit'], 2)}" for t in hard)
            lines.append(f"- Де розбіжність корисна ({SPLIT_UK.get(split, split)}): серед правильних описів помилки "
                         f"(хибне «не відповідає») частіше мають велику розбіжність — ROC-AUC {_num(g.loc['none', 'auroc_dis_logit'], 2)}; "
                         f"серед зіпсованих описів — ні ({vals}): на заміні кольору, кількості, об'єкта чи дії обидва "
                         "шляхи здебільшого помиляються разом, тож розбіжність саме там мала.")
    tk = ev.get("trap_kinds", pd.DataFrame())
    if not tk.empty and (tk["kind"] == "all").any():
        r = tk[tk["kind"] == "all"].iloc[0]
        lines.append(f"- Чому пастки не спрацьовують: після заміни слова прямий шлях змінює оцінку в середньому лише на "
                     f"{_num(r['mean_abs_dpa'], 3)} (шлях B — на {_num(r['mean_abs_dpb'], 3)}, бо бачить те саме англійське слово), "
                     f"і розбіжність на пастці ({_num(r['mean_dis_trap'], 3)}) майже така сама, як на вихідному описі "
                     f"({_num(r['mean_dis_source'], 3)}).")
    unc = ev.get("uncertainty", pd.DataFrame())
    if not unc.empty:
        for r in unc[(unc["reference"] == "base_conf") & (unc["variant"] == "full")].itertuples(index=False):
            g = r._asdict()
            if g["diff_aurc"] < 0 and (g.get("diff_selacc_80_high", 1) < 0 or g.get("diff_selacc_90_high", 1) < 0):
                lines.append(f"- Увага ({SPLIT_UK.get(r.split, r.split)}): вибране правило виграє AURC за рахунок найвпевненіших "
                             "пар (покриття до ~60 %), а за робочого покриття трохи поступається базовому: точність за "
                             f"покриття 80 % — {_pct(r.selacc_80)} проти {_pct(r.selacc_80_ref)} (Δ "
                             f"[{_pct(g.get('diff_selacc_80_low', np.nan))}; {_pct(g.get('diff_selacc_80_high', np.nan))}]), "
                             f"за 90 % — {_pct(r.selacc_90)} проти {_pct(r.selacc_90_ref)}. AURC усереднює ризик за всіма "
                             "покриттями, тому для робочої точки варто дивитися на точність за покриття 80–90 %.")
        soft = unc[(unc["reference"] == "base_conf") & unc["variant"].isin(["unc_soft_dis_prob", "unc_soft_dis_clause"])]
        for r in soft[soft["variant"] == "unc_soft_dis_prob"].itertuples(index=False):
            g = r._asdict()
            if g["diff_aurc"] < 0 and g.get("diff_selacc_80_high", 1) < 0:
                lines.append(f"- {SPLIT_UK.get(r.split, r.split)}: м'яке правило з |pA − pB| знижує AURC ({_num(r.aurc, 4)} проти "
                             f"{_num(r.aurc_ref, 4)}) лише за рахунок найвпевненіших пар (мале покриття), а за робочого "
                             f"покриття 80 % точність навіть падає: {_pct(r.selacc_80)} проти {_pct(r.selacc_80_ref)}.")
    return lines


# --------------------------------------------------------------------------- CLI
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Full experiment: data -> translation -> zero-shot -> training -> decision -> evaluation."
    )
    g = p.add_argument_group("data")
    g.add_argument("--quick", action="store_true",
                   help="small run for a laptop: " + ", ".join(f"{k}={v}" for k, v in QUICK_DEFAULTS.items()))
    g.add_argument("--limit-images", type=int, default=None,
                   help="number of Multi30K training images (default: all)")
    g.add_argument("--xm3600-limit", type=int, default=None, help="number of XM3600 test images (default: all)")
    g.add_argument("--test-splits", nargs="+", choices=TEST_SPLITS, default=None,
                   help="Multi30K test sets to use (default: all three)")
    g.add_argument("--no-xm3600", action="store_true", help="do not use the XM3600-uk test set")
    g.add_argument("--seed", "--data-seed", dest="seed", type=int, default=config.SEED,
                   help="seed of the data split and of the generated negatives (default: %(default)s)")

    g = p.add_argument_group("training")
    g.add_argument("--epochs", type=int, default=None, help=f"training epochs (default: {config.TrainConfig.epochs})")
    g.add_argument("--batch-size", type=int, default=config.TrainConfig.batch_size)
    g.add_argument("--unfreeze-layers", type=int, default=config.TrainConfig.unfreeze_last_n_text_layers,
                   help="how many last text-tower layers are trained (default: %(default)s)")
    g.add_argument("--train-seeds", type=int, nargs="+", default=None,
                   help=f"training seeds; each gives its own models and results "
                        f"(default: {' '.join(map(str, TRAIN_SEEDS))}; --quick: {config.SEED})")
    g.add_argument("--retrain", action="store_true",
                   help="train again even if a finished checkpoint with the same data and settings exists")
    g.add_argument("--device", default=None, help="cuda / mps / cpu (default: auto)")
    g.add_argument("--mt-batch-size", type=int, default=64, help="NLLB batch size (default: %(default)s)")
    g.add_argument("--path-b-backbones", nargs="+", choices=tuple(config.PATH_B_BACKBONES), default=None,
                   help="network(s) of path B; with two, both are trained and the better one on the decision split "
                        f"is used (default: {config.PATH_B_BACKBONE})")

    g = p.add_argument_group("decision module")
    g.add_argument("--decision-variant", choices=("logreg", "mlp"), default="logreg")
    g.add_argument("--uncertainty", default=config.DEFAULT_UNCERTAINTY,
                   help="abstention rule: confidence | veto | soft:<dis_prob|dis_logit|dis_clause> | "
                        "learned:<conf[+dis][+mt]> | auto (chosen on the decision split) (default: %(default)s)")
    g.add_argument("--fusion-features", choices=("auto", "full", "probs"), default=config.DEFAULT_FUSION_FEATURES,
                   help="fusion feature set (auto: chosen on the decision split; default: %(default)s)")
    g.add_argument("--compare", action="store_true",
                   help="the comparison of the thesis: both path B backbones, rule and features chosen on the "
                        "decision split (= --path-b-backbones clip siglip2 --uncertainty auto --fusion-features auto)")
    g.add_argument("--target-coverage", type=float, default=0.8,
                   help="share of answers that are not 'unsure' (default: %(default)s)")
    g.add_argument("--max-risk", type=float, default=None, help="maximal error on answered pairs (overrides coverage)")
    g.add_argument("--n-boot", type=int, default=1000, help="bootstrap repetitions in the evaluation (default: %(default)s)")

    g = p.add_argument_group("skip steps")
    for name in ("download", "data", "translate", "mt-eval", "extra", "zero-shot", "train", "train-a", "train-b",
                 "score", "decision", "eval"):
        g.add_argument(f"--skip-{name}", action="store_true")

    args = p.parse_args(argv)
    if args.quick:
        for key, value in QUICK_DEFAULTS.items():
            if getattr(args, key) is None:
                setattr(args, key, value)
    if args.compare:
        args.path_b_backbones = list(config.PATH_B_BACKBONES)
        args.uncertainty, args.fusion_features = "auto", "auto"
    if args.uncertainty != "auto":
        from semconsist.decision import parse_uncertainty

        try:
            parse_uncertainty(args.uncertainty)
        except ValueError as exc:
            p.error(str(exc))
    args.path_b_backbones = list(dict.fromkeys(args.path_b_backbones or [config.PATH_B_BACKBONE]))
    args.test_splits = list(args.test_splits or TEST_SPLITS)
    args.train_seeds = list(dict.fromkeys(args.train_seeds or TRAIN_SEEDS))
    if args.epochs is None:
        args.epochs = config.TrainConfig.epochs
    if args.skip_train:
        args.skip_train_a = args.skip_train_b = True
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    config.ensure_dirs()
    config.set_seed(args.seed)
    device = args.device or config.get_device()
    log.info("Device: %s | args: %s", device, vars(args))
    # Once models and data are local, forbid Hub calls (update checks, safetensors auto-conversion).
    data_local = args.skip_download or not missing_raw_data(not args.no_xm3600)
    if data_local and config.enable_offline_mode(args.path_b_backbones):
        log.info("All models are cached: Hugging Face Hub offline mode is on")

    backbones = args.path_b_backbones
    run: dict = {"started": datetime.now().isoformat(timespec="seconds"), "device": device,
                 "args": vars(args), "timings": {}, "train": {}, "modes": {}}
    timings = run["timings"]

    if not args.skip_download:
        with step("download", timings):
            download_raw_data(include_xm3600=not args.no_xm3600)

    if args.skip_data:
        pairs = load_pairs()
    else:
        with step("data", timings):
            pairs = build_pairs_file(args)
    run["pairs"] = log_pairs(pairs)

    translator = None

    def get_translator():
        nonlocal translator
        if translator is None:
            from semconsist.translate import Translator

            translator = Translator(device=device, batch_size=args.mt_batch_size)
        return translator

    if not args.skip_translate or "text_en" not in pairs.columns:
        with step("translate", timings):
            pairs = translate_pairs(pairs, get_translator())
    elif "translation_trap" in set(pairs["neg_type"]):
        pairs = mark_traps(pairs)
        pairs.to_parquet(config.PAIRS_PATH, index=False)
    if not args.skip_mt_eval:
        with step("mt_eval", timings):
            run["mt_quality"] = evaluate_translation(get_translator(), args.test_splits).to_dict("records")

    frame = eval_frame(pairs)
    clauses = None
    if not args.skip_extra or "mt_logprob" not in frame.columns:
        with step("extra_features", timings):
            frame, clauses = add_extra_features(frame, get_translator())
        log.info("Clause table: %d clauses of %d multi-clause descriptions", len(clauses), clauses["row"].nunique())
        run["clauses"] = {"clauses": len(clauses), "descriptions": int(clauses["row"].nunique())}
    if translator is not None:
        run["translation"] = translator.settings
    translator = None
    free_memory()
    write_run_log(run)

    if not args.skip_zero_shot:
        with step("zero_shot", timings):
            frame["pA_zs"], _, _ = score_path("A", frame, device, zero_shot=True)
            for bk in backbones:
                frame[f"pB_zs_{bk}"], _, _ = score_path("B", frame, device, zero_shot=True, backbone=bk)
        save_scored(frame)

    from semconsist.decision import (CANDIDATE_UNCERTAINTY, DECISION_ZERO_SHOT_PATH, DecisionModel,
                                     fit_decision_model, select_configuration)
    from semconsist.evaluate import RULE_TEST_HEADING, evaluate_all, summarize_seeds
    from semconsist.features import clause_disagreement_column
    from semconsist.train import backbone_checkpoint_dir

    if not args.skip_eval:
        for name in SEED_TABLES:  # tables of an earlier run with other seeds would be misleading
            (config.RESULTS / name).unlink(missing_ok=True)
    evaluations: dict[int, dict] = {}
    chosen: dict | None = None
    for n, seed in enumerate(args.train_seeds):
        primary = n == 0
        ckpt_root, results_dir = seed_dirs(seed, primary)
        results_dir.mkdir(parents=True, exist_ok=True)
        tag = f"seed {seed}"
        run["train"][tag], run["modes"][tag] = {}, {}
        cfg = config.TrainConfig(epochs=args.epochs, batch_size=args.batch_size, seed=seed,
                                 unfreeze_last_n_text_layers=args.unfreeze_layers)
        seed_backbones = backbones if primary or chosen is None else [chosen["backbone"]]
        from semconsist.train import train_path

        if not args.skip_train_a:
            with step(f"train_A ({tag})", timings):
                run["train"][tag]["A"] = train_path(
                    "A", pairs, cfg, device=device, checkpoint_dir=ckpt_root / "path_A",
                    log_path=results_dir / "train_log_A.csv", skip_if_trained=not args.retrain)
            free_memory()
            write_run_log(run)
        if not args.skip_train_b:
            for bk in seed_backbones:
                with step(f"train_B_{bk} ({tag})", timings):
                    run["train"][tag][f"B_{bk}"] = train_path(
                        "B", pairs, cfg, device=device, checkpoint_dir=backbone_checkpoint_dir(ckpt_root, bk),
                        log_path=results_dir / f"train_log_B_{bk}.csv", skip_if_trained=not args.retrain, backbone=bk)
                free_memory()
                write_run_log(run)

        scored_path = results_dir / SCORED_PATH.name
        part = frame if primary else eval_frame(pairs, scored_path)
        for col in [c for c in frame.columns if c.endswith("_zs") or "_zs_" in c or c == "mt_logprob"]:
            part[col] = frame[col].to_numpy()
        if not args.skip_score:
            with step(f"score ({tag})", timings):
                part["pA"], clause_a, run["modes"][tag]["A"] = score_path(
                    "A", part, device, zero_shot=False, checkpoint_dir=ckpt_root / "path_A", clauses=clauses)
                for bk in seed_backbones:
                    part[f"pB_{bk}"], clause_b, run["modes"][tag][f"B_{bk}"] = score_path(
                        "B", part, device, zero_shot=False, checkpoint_dir=backbone_checkpoint_dir(ckpt_root, bk),
                        backbone=bk, clauses=clauses)
                    if clauses is not None:
                        part[f"dis_clause_max_{bk}"] = clause_disagreement_column(
                            len(part), clauses, clause_a, clause_b, part["pA"], part[f"pB_{bk}"])
            save_scored(part, scored_path)

        missing = [c for c in ["pA", *(f"pB_{bk}" for bk in seed_backbones)] if c not in part.columns]
        if missing and not (args.skip_decision and args.skip_eval):
            raise SystemExit(f"Scores {missing} are missing for {tag}: run without --skip-score")

        # ---- decision: configuration chosen on the decision split only
        decisions: dict[str, DecisionModel] = {}
        if args.skip_decision:
            for bk in seed_backbones:
                path = ckpt_root / f"decision_{bk}.joblib"
                decisions[bk] = DecisionModel.load_or_default(path if path.exists() else ckpt_root / "decision.joblib")
            best_bk = chosen["backbone"] if chosen else seed_backbones[0]
        else:
            with step(f"decision ({tag})", timings):
                if primary or chosen is None:
                    def allowed(bk, fs, spec):
                        return ((args.fusion_features == "auto" or fs == args.fusion_features)
                                and (args.uncertainty == "auto" or spec == args.uncertainty))

                    specs = list(CANDIDATE_UNCERTAINTY)
                    if args.uncertainty != "auto" and args.uncertainty not in specs:
                        specs.append(args.uncertainty)
                    data = {bk: decision_data(part, bk) for bk in seed_backbones}
                    kwargs = dict(uncertainties=tuple(specs), allowed=allowed, variant=args.decision_variant,
                                  target_coverage=args.target_coverage, max_risk=args.max_risk, seed=args.seed)
                    chosen, selection = select_configuration(data, **kwargs)
                    selection.to_csv(results_dir / "selection_decision_split.csv", index=False)
                    # Every other backbone gets its own configuration, chosen by the same rule on the same split.
                    per_backbone = {bk: chosen if bk == chosen["backbone"] else
                                    select_configuration({bk: data[bk]}, **kwargs)[0] for bk in seed_backbones}
                    run["selection"] = {"chosen": chosen, "per_backbone": per_backbone}
                else:
                    per_backbone = {chosen["backbone"]: chosen}
                for bk in seed_backbones:
                    c = per_backbone[bk]
                    decisions[bk] = fit_decision_model(
                        backbone_frame(part, bk), variant=args.decision_variant, max_risk=args.max_risk,
                        target_coverage=args.target_coverage, features=c["features"], uncertainty=c["uncertainty"],
                        save_path=ckpt_root / f"decision_{bk}.joblib", path_b_backbone=bk)
                best_bk = chosen["backbone"]
                decisions[best_bk].save(ckpt_root / "decision.joblib")
                publish_checkpoint(backbone_checkpoint_dir(ckpt_root, best_bk), ckpt_root / "path_B")
                if (results_dir / f"train_log_B_{best_bk}.csv").exists():
                    shutil.copyfile(results_dir / f"train_log_B_{best_bk}.csv", results_dir / "train_log_B.csv")
        run.setdefault("decision", {})[tag] = {bk: d.describe() for bk, d in decisions.items()}
        # Backward-compatible columns: pB / pB_zs / dis_clause_max of the chosen backbone.
        save_scored(backbone_frame(part, best_bk), scored_path)

        if not args.skip_eval:
            by_backbone = {}
            for bk in [b for b in seed_backbones if b != best_bk] + [best_bk]:  # the chosen one writes last
                out_dir = results_dir if bk == best_bk else results_dir / f"path_b_{bk}"
                out_dir.mkdir(parents=True, exist_ok=True)
                if bk != best_bk:
                    for name, src in (("train_log_A.csv", "train_log_A.csv"), ("train_log_B.csv", f"train_log_B_{bk}.csv")):
                        if (results_dir / src).exists():
                            shutil.copyfile(results_dir / src, out_dir / name)
                with step(f"evaluate_{bk} ({tag})", timings):
                    by_backbone[bk] = evaluate_all(backbone_frame(part, bk), decisions[bk], results_dir=out_dir,
                                                   figures_dir=out_dir / config.FIGURES.name, train_logs_dir=out_dir,
                                                   n_boot=args.n_boot, path_b_backbone=bk)
            evaluations[seed] = by_backbone[best_bk]
            if primary and not args.skip_decision:
                selection = pd.read_csv(results_dir / "selection_decision_split.csv")
                insert_summary_section(short_answer(chosen, selection, by_backbone[best_bk], decisions[best_bk])
                                       + backbone_section(selection, chosen, by_backbone, decisions),
                                       results_dir / "summary.md", before=RULE_TEST_HEADING)
                if len(by_backbone) > 1:
                    rows = []
                    for bk, ev in by_backbone.items():
                        m = ev["main"][ev["main"]["variant"].isin(["path_A", "path_B", "fusion", "full", "base_conf"])]
                        rows.append(m.assign(backbone=bk, uncertainty=decisions[bk].uncertainty))
                    pd.concat(rows, ignore_index=True).to_csv(results_dir / "metrics_backbones.csv", index=False)
        write_run_log(run)

    if not args.skip_decision and chosen is not None and {"pA_zs", f"pB_zs_{chosen['backbone']}"} <= set(frame.columns):
        with step("decision_zero_shot", timings):
            # Fusion and rule on the zero-shot scores (the configuration chosen above): used by the web app when
            # no path is trained. Clause scores are not computed for zero-shot paths (|pA - pB| stands in).
            zs = fit_decision_model(frame, variant=args.decision_variant, a_col="pA_zs",
                                    b_col=f"pB_zs_{chosen['backbone']}", max_risk=args.max_risk,
                                    target_coverage=args.target_coverage, features=chosen["features"],
                                    uncertainty=chosen["uncertainty"], extra_cols={"mt_logprob": "mt_logprob"},
                                    save_path=DECISION_ZERO_SHOT_PATH, path_b_backbone=chosen["backbone"])
        run["decision_zero_shot"] = zs.describe()

    if len(evaluations) > 1:
        with step("seeds", timings):
            insert_summary_section(summarize_seeds(evaluations, config.RESULTS))

    run["finished"] = datetime.now().isoformat(timespec="seconds")
    write_run_log(run)
    log.info("Done in %.0f s. Results: %s", sum(timings.values()), config.RESULTS)


if __name__ == "__main__":
    main()
