import pytest

from sotto.output import normalize_output


@pytest.mark.parametrize(
    "text",
    [
        "あの会社には、まだ連絡しないでください。",
        "確認しました。ありがとうございます。",
        "Please do not merge it yet.",
        "I like it as well.",
        "Um, set it to 0.50, not 5.0",
        "useEffect と S3 と gRPC、Next.js",
        "2026-12-28 10:30",
        "a  b\tc\nd",
        "👩‍💻",
    ],
)
def test_content_is_preserved(text):
    assert normalize_output(text) == text


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("  hi \n", "hi"),
        ("a\r\nb\rc", "a\nb\nc"),
        ("a\x00b\u200bc\ufeff", "abc"),
        ("\u3000はい\u3000", "はい"),
        (" \n\t", ""),
    ],
)
def test_structural_cleanup(raw, expected):
    assert normalize_output(raw) == expected


def test_idempotent():
    once = normalize_output(" \x00 a\r\n ")
    assert normalize_output(once) == once
