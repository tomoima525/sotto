import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
import metrics as m  # noqa: E402


def test_edits_known_values():
    assert m.edits("kitten", "sitting") == 3
    assert m.edits("abc", "") == 3
    assert m.edits("", "abc") == 3


def test_cer_ignores_punctuation_but_keeps_long_vowel():
    assert m.score("CER", "ミーティング、です。", "ミーティングです") == (0, 8)
    assert m.score("CER", "ミーティング", "ミティング")[0] == 1


def test_empty_output_is_full_deletion():
    assert m.score("WER", "do not merge", "") == (3, 3)


def test_wer_keeps_contractions_decimals_and_negation():
    assert m.wer_tokens("Don\u2019t use 0.50!") == ["don't", "use", "0.50"]
    assert m.score("WER", "do not merge", "do merge") == (1, 3)


def test_mixed_tokens():
    assert m.mer_tokens("Next.jsのAPIを30秒に") == ["next.js", "の", "api", "を", "30", "秒", "に"]


def test_terms_are_case_sensitive():
    assert m.term_hits(["gRPC", "S3"], "grpc と S3") == 1


def test_percentile():
    assert m.percentile([1, 2, 3, 4], 50) == 2.5
    assert m.percentile([5], 95) == 5
    assert math.isnan(m.percentile([], 50))


def test_bootstrap():
    same = [(1, 10), (0, 10), (3, 10)]
    assert m.bootstrap_delta(same, same) == (0, 0)
    lo, hi = m.bootstrap_delta([(0, 10)] * 5, [(1, 10)] * 5)
    assert lo == hi == pytest.approx(0.1)
    with pytest.raises(ValueError):
        m.bootstrap_delta(same, same[:1])


def test_rewritten_counts_only_characters_taken_back():
    assert m.rewritten(["今日", "今日は"]) == 0
    assert m.rewritten(["今日は", "京都", ""]) == 5
