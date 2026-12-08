"""Ukrainian -> English machine translation with NLLB-200 (Path B) and a persistent parquet cache.

Besides the translation, :meth:`Translator.translate_with_scores` gives the translation confidence of
NLLB: the mean log-probability of the tokens of its own output (teacher-forced, the language tag excluded).
It is cached next to the translation and used by the decision module as an uncertainty feature.

CLI:
    python -m semconsist.translate                 # add `text_en` to data/processed/pairs.parquet
    python -m semconsist.translate --text "Собака біжить по траві."
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from semconsist import config

log = logging.getLogger(__name__)


MAX_INPUT_TOKENS = 128


def setting_key(model_id: str, num_beams: int, half: bool, max_output_tokens: int) -> str:
    """Cache identity of a decoding setup: translations made with other settings are never reused."""
    return (f"{model_id}|beams={num_beams}|{'fp16' if half else 'fp32'}"
            f"|in={MAX_INPUT_TOKENS}|out={max_output_tokens}")


# Rows of caches written before the setting column existed were made with the defaults on MPS.
LEGACY_SETTING = setting_key(config.MT_MODEL, 1, True, 96)


class Translator:
    """Batched NLLB translator. Every translation is memoised in a parquet cache
    (text_uk, text_en, setting, mt_logprob); only rows made with the same decoding setup are reused."""

    def __init__(
        self,
        model_id: str = config.MT_MODEL,
        device: str | None = None,
        batch_size: int = 64,
        cache_path: Path | str | None = None,
        num_beams: int = 1,
        max_output_tokens: int = 96,
        save_every: int = 20,
        half: bool | None = None,
        score_batch_size: int = 16,
    ):
        # Greedy decoding in fp16 with batches of 64: on Multi30K test 2016 (300 sentences, Apple MPS) it gives
        # BLEU 36.1 at 2.6 s / 100 sentences, versus BLEU 36.9 at 12.2 s / 100 for beam search with 4 beams.
        self.model_id = model_id
        self.device = device or config.get_device()
        self.batch_size = batch_size
        self.cache_path = Path(cache_path) if cache_path is not None else config.TRANSLATIONS_CACHE
        self.num_beams = num_beams
        self.max_output_tokens = max_output_tokens
        self.half = self.device in ("cuda", "mps") if half is None else half
        self.save_every = save_every
        self.score_batch_size = score_batch_size  # logits over the 256k-token vocabulary are large
        self.setting = setting_key(model_id, num_beams, self.half, max_output_tokens)
        self._model = None
        self._tokenizer = None
        self._other_settings = pd.DataFrame(columns=["text_uk", "text_en", "setting", "mt_logprob"])
        self.scores: dict[str, float] = {}  # text_uk -> mean token log-prob of its cached translation
        self.cache: dict[str, str] = self._load_cache()
        self._dirty = False

    @property
    def settings(self) -> dict:
        """Decoding setup, as logged with experiment results."""
        return {"model_id": self.model_id, "num_beams": self.num_beams, "dtype": "fp16" if self.half else "fp32",
                "max_input_tokens": MAX_INPUT_TOKENS, "max_output_tokens": self.max_output_tokens}

    # ------------------------------------------------------------------ cache
    def _load_cache(self) -> dict[str, str]:
        if not self.cache_path.exists():
            return {}
        df = pd.read_parquet(self.cache_path)
        if "setting" not in df.columns:
            df["setting"] = LEGACY_SETTING
        if "mt_logprob" not in df.columns:
            df["mt_logprob"] = np.nan
        mine = df["setting"] == self.setting
        self._other_settings = df.loc[~mine, ["text_uk", "text_en", "setting", "mt_logprob"]]
        scored = mine & df["mt_logprob"].notna()
        self.scores = dict(zip(df.loc[scored, "text_uk"], df.loc[scored, "mt_logprob"].astype(float)))
        return dict(zip(df.loc[mine, "text_uk"], df.loc[mine, "text_en"]))

    def save_cache(self) -> None:
        if not self._dirty:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame({"text_uk": list(self.cache.keys()), "text_en": list(self.cache.values()),
                           "setting": self.setting})
        df["mt_logprob"] = df["text_uk"].map(self.scores).astype(float)
        if len(self._other_settings):
            df = pd.concat([self._other_settings, df], ignore_index=True)
        tmp = self.cache_path.with_suffix(".tmp.parquet")
        df.to_parquet(tmp, index=False)
        tmp.replace(self.cache_path)
        self._dirty = False

    # ------------------------------------------------------------------ model
    def _load_model(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        t0 = time.perf_counter()
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, src_lang=config.MT_SRC_LANG)
        dtype = torch.float16 if self.half else torch.float32
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id, dtype=dtype)
        self._model.to(self.device).eval()
        self._tgt_id = self._tokenizer.convert_tokens_to_ids(config.MT_TGT_LANG)
        log.info("Loaded %s on %s in %.1fs", self.model_id, self.device, time.perf_counter() - t0)

    def _generate(self, texts: list[str]) -> list[str]:
        """Translate one batch without touching the cache."""
        import torch

        self._load_model()
        enc = self._tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_INPUT_TOKENS)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.inference_mode():
            out = self._model.generate(
                **enc,
                forced_bos_token_id=self._tgt_id,
                num_beams=self.num_beams,
                max_length=self.max_output_tokens,  # decoder length for encoder-decoder models
            )
        return [s.strip() for s in self._tokenizer.batch_decode(out, skip_special_tokens=True)]

    # ------------------------------------------------------------------ public
    def translate(self, texts: Iterable[str], show_progress: bool = False) -> list[str]:
        texts = [str(t) for t in texts]
        todo = sorted({t for t in texts if t not in self.cache and t.strip()}, key=len)
        if todo:
            batches = [todo[i : i + self.batch_size] for i in range(0, len(todo), self.batch_size)]
            if show_progress:
                from tqdm.auto import tqdm

                batches = tqdm(batches, desc="NLLB uk->en", unit="batch")
            try:
                for i, batch in enumerate(batches, 1):
                    self.cache.update(zip(batch, self._generate(batch)))
                    self._dirty = True
                    if i % self.save_every == 0:
                        self.save_cache()
            finally:
                self.save_cache()
        return [self.cache.get(t, "") for t in texts]

    def __call__(self, texts: Iterable[str]) -> list[str]:
        return self.translate(texts)

    # ------------------------------------------------------------------ translation confidence
    def _logprobs(self, sources: list[str], targets: list[str]) -> list[float]:
        """Mean log-probability of each target's tokens given its source (one teacher-forced pass).

        The forced language tag is excluded and the end-of-sentence token included. For the greedy output
        of :meth:`_generate` this equals the mean of the log-probabilities NLLB assigned to its own tokens.
        """
        import torch

        self._load_model()
        tok = self._tokenizer
        tok.tgt_lang = config.MT_TGT_LANG
        enc = tok(sources, text_target=targets, return_tensors="pt", padding=True, truncation=True,
                  max_length=MAX_INPUT_TOKENS)
        labels = enc.pop("labels").to(self.device)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        start = torch.full((labels.shape[0], 1), self._model.config.decoder_start_token_id, device=self.device)
        with torch.inference_mode():
            logits = self._model(**enc, decoder_input_ids=torch.cat([start, labels[:, :-1]], 1)).logits.float()
            token_lp = logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, -1)
        mask = labels != tok.pad_token_id
        mask[:, 0] = False  # forced language tag
        mean = (token_lp * mask).sum(1) / mask.sum(1).clamp(min=1)
        return [float(v) for v in mean.cpu()]

    def translate_with_scores(self, texts: Iterable[str], show_progress: bool = False) -> tuple[list[str], np.ndarray]:
        """Translations and their NLLB confidence (mean token log-prob, <= 0; NaN for empty texts).

        Both are cached: a text is translated and scored at most once per decoding setup.
        """
        texts = [str(t) for t in texts]
        english = self.translate(texts, show_progress=show_progress)
        by_text = dict(zip(texts, english))
        todo = sorted({t for t in texts if t not in self.scores and t.strip() and by_text[t].strip()}, key=len)
        if todo:
            batches = [todo[i : i + self.score_batch_size] for i in range(0, len(todo), self.score_batch_size)]
            if show_progress:
                from tqdm.auto import tqdm

                batches = tqdm(batches, desc="NLLB confidence", unit="batch")
            try:
                for i, batch in enumerate(batches, 1):
                    self.scores.update(zip(batch, self._logprobs(batch, [by_text[t] for t in batch])))
                    self._dirty = True
                    if i % (self.save_every * 4) == 0:
                        self.save_cache()
            finally:
                self.save_cache()
        return english, np.array([self.scores.get(t, np.nan) for t in texts], dtype=float)


def add_translations(
    pairs_df: pd.DataFrame,
    translator: Translator | None = None,
    text_col: str = "text_uk",
    out_col: str = "text_en",
    show_progress: bool = True,
) -> pd.DataFrame:
    """Return a copy of `pairs_df` with an English translation column (cached, deduplicated)."""
    translator = translator or Translator()
    df = pairs_df.copy()
    df[out_col] = translator.translate(df[text_col].tolist(), show_progress=show_progress)
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Translate Ukrainian captions to English with NLLB-200.")
    parser.add_argument("--pairs", type=Path, default=config.PAIRS_PATH, help="pairs parquet to update in place")
    parser.add_argument("--text", action="append", help="translate the given text(s) and print the result")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    tr = Translator(device=args.device, batch_size=args.batch_size, num_beams=args.num_beams)
    log.info("Translation setting: %s", tr.setting)
    if args.text:
        for src, dst in zip(args.text, tr.translate(args.text)):
            print(f"{src}\n  -> {dst}")
        return

    pairs = pd.read_parquet(args.pairs)
    n_unique = pairs["text_uk"].nunique()
    t0 = time.perf_counter()
    pairs = add_translations(pairs, tr)
    if "source_pair_id" in pairs.columns:
        from semconsist.data.build import mark_collapsed_traps

        pairs = mark_collapsed_traps(pairs)
    pairs.to_parquet(args.pairs, index=False)
    log.info("Translated %d unique texts in %.1fs; wrote %s", n_unique, time.perf_counter() - t0, args.pairs)


if __name__ == "__main__":
    main()
