"""Corpus loading with a reproducible fit/eval split.

Prefers WikiText-103 (pretraining-like, the same corpus family the released
lenses were fitted on); falls back to paragraphs from the local article.html
when the Hub is unreachable. The first successful load is cached to
``exp0/data/*.json`` so every checkpoint in a run -- and every rerun -- uses
an identical corpus. Records are taken in streaming order (no shuffle), so
the split is deterministic given the same source.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

from experiment_config import (
    EVAL_PROMPTS_FILE,
    FIT_PROMPTS_FILE,
    MIN_CHARS,
)


def _wikitext_prompts(n: int) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset(
        "Salesforce/wikitext",
        "wikitext-103-raw-v1",
        split="train",
        streaming=True,
    )
    out: list[str] = []
    for record in ds:
        text = record["text"].strip()
        if len(text) >= MIN_CHARS:
            out.append(text)
            if len(out) >= n:
                break
    return out


def _local_prompts(n: int) -> list[str]:
    """Paragraph chunks from the local article.html (offline fallback)."""
    raw = (Path(__file__).resolve().parent / "article.html").read_text(
        encoding="utf-8", errors="replace"
    )
    raw = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
    out: list[str] = []
    for block in re.split(r"(?i)</(?:p|h[1-6]|li|blockquote|pre)>", raw):
        para = html.unescape(re.sub(r"(?s)<[^>]+>", " ", block))
        para = " ".join(para.split())
        if len(para) >= MIN_CHARS:
            out.append(para)
            if len(out) >= n:
                break
    return out


def load_corpus(
    n_fit: int, n_eval: int, *, force_refresh: bool = False
) -> tuple[list[str], list[str], str]:
    """Return ``(fit_prompts, eval_prompts, source)``, cached on disk."""
    if not force_refresh and FIT_PROMPTS_FILE.exists() and EVAL_PROMPTS_FILE.exists():
        fit = json.loads(FIT_PROMPTS_FILE.read_text(encoding="utf-8"))
        eval_ = json.loads(EVAL_PROMPTS_FILE.read_text(encoding="utf-8"))
        if len(fit) >= n_fit and len(eval_) >= n_eval:
            return fit[:n_fit], eval_[:n_eval], "cache"

    needed = n_fit + n_eval
    prompts: list[str] = []
    source = "wikitext"
    try:
        prompts = _wikitext_prompts(needed)
    except Exception:
        prompts = []
    if len(prompts) < needed:
        source = "local"
        prompts = _local_prompts(needed)
    if len(prompts) < needed:
        raise RuntimeError(
            f"only {len(prompts)} usable prompts available; need {needed}"
        )

    fit, eval_ = prompts[:n_fit], prompts[n_fit : n_fit + n_eval]
    FIT_PROMPTS_FILE.write_text(
        json.dumps(fit, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    EVAL_PROMPTS_FILE.write_text(
        json.dumps(eval_, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return fit, eval_, source
