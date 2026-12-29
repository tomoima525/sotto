"""Scoring. Normalization here is for scoring only and never touches output.

CER: Japanese characters. WER: English words. MER: mixed clips, where each
Japanese character and each Latin/number word is one token. The three are
different units and must not be averaged together.
"""

from __future__ import annotations

import math
import random
import re
import unicodedata
from typing import Sequence

_WORD = r"[a-z0-9]+(?:[.'][a-z0-9]+)*"
_WORD_RE = re.compile(_WORD)
_MIXED_RE = re.compile(_WORD + r"|[^\W_]")


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower().replace("\u2019", "'")


def cer_tokens(text: str) -> list[str]:
    """Letters, digits and the long-vowel mark; punctuation/space dropped."""
    return [c for c in _fold(text) if unicodedata.category(c)[0] in "LNM"]


def wer_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(_fold(text))


def mer_tokens(text: str) -> list[str]:
    return _MIXED_RE.findall(_fold(text))


def edits(ref: Sequence[str], hyp: Sequence[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def metric_for(clip: dict) -> str:
    if clip["code_switch"]:
        return "MER"
    return {"ja": "CER", "en": "WER"}[clip["language"]]


def score(metric: str, ref: str, hyp: str) -> tuple[int, int]:
    """(edits, reference length), so callers can micro-average."""
    tok = {"CER": cer_tokens, "WER": wer_tokens, "MER": mer_tokens}[metric]
    r = tok(ref)
    return edits(r, tok(hyp)), len(r)


def term_hits(terms: Sequence[str], text: str) -> int:
    """Case-sensitive exact matches after width normalization."""
    folded = unicodedata.normalize("NFKC", text)
    return sum(unicodedata.normalize("NFKC", t) in folded for t in terms)


def rewritten(shown: Sequence[str]) -> int:
    """Characters shown and later deleted or changed, over successive texts."""
    total = 0
    for a, b in zip(shown, shown[1:]):
        same = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        total += len(a) - same
    return total


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return math.nan
    s = sorted(values)
    k = (len(s) - 1) * q / 100
    lo = math.floor(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def bootstrap_delta(
    a: Sequence[tuple[int, int]], b: Sequence[tuple[int, int]],
    n: int = 2000, seed: int = 0,
) -> tuple[float, float]:
    """95% CI for error-rate(b) - error-rate(a), resampling paired clips."""
    if len(a) != len(b) or not a:
        raise ValueError("need equal, non-empty paired samples")
    rng = random.Random(seed)
    deltas = []
    for _ in range(n):
        idx = rng.choices(range(len(a)), k=len(a))
        total = sum(a[i][1] for i in idx)
        if total:
            deltas.append(sum(b[i][0] - a[i][0] for i in idx) / total)
    return percentile(deltas, 2.5), percentile(deltas, 97.5)
