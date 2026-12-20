"""Unit tests for FTS5 query normalization and CJK tokenization."""

from __future__ import annotations

from hebb.retrieval.fts_query import build_fts_query, format_fts_term, tokenize_fts_text


def test_build_fts_query_empty_and_punctuation() -> None:
    assert build_fts_query("") == ""
    assert build_fts_query("?!...---") == ""


def test_build_fts_query_english_stopwords_and_numbers() -> None:
    q = build_fts_query("What is the Python 3.12 deployment?")
    assert "python" in q
    assert "deployment" in q
    assert "12" in q
    assert " OR " in q
    assert "the" not in q.split(" OR ")


def test_build_fts_query_cjk_bigrams_and_particles() -> None:
    q = build_fts_query("客户的数据库配置与部署")
    assert '"客 户"' in q
    assert '"数 据"' in q
    assert '"据 库"' in q
    assert '"配 置"' in q
    assert '"部 署"' in q
    # Particles must split segments so cross-particle noise bigrams are never emitted.
    assert '"户 的"' not in q
    assert '"的 数"' not in q
    assert '"置 与"' not in q
    assert '"与 部"' not in q


def test_build_fts_query_narrows_regex_against_fullwidth_punctuation_and_currency() -> None:
    """Full-width punctuation, currency symbols, and non-CJK scripts must not glue onto CJK tokens."""
    q = build_fts_query("报错（超时），价格￥100！测试")
    assert '"报 错"' in q
    assert '"超 时"' in q
    assert '"价 格"' in q
    assert '"测 试"' in q
    assert "100" in q
    # Full-width punctuation and currency symbols must never survive into FTS terms.
    for forbidden in ("（", "）", "，", "￥", "！"):
        assert forbidden not in q


def test_tokenize_fts_text_spaces_cjk_and_keeps_ascii() -> None:
    assert tokenize_fts_text("hello world") == "hello world"
    assert tokenize_fts_text("测试FTS5", tags=["标签"]) == "测 试 FTS5 标 签"


def test_format_fts_term_quotes_multi_cjk_and_keeps_plain_ascii() -> None:
    assert format_fts_term("python") == "python"
    assert format_fts_term("客户") == '"客 户"'
    assert format_fts_term("") == ""
    assert format_fts_term('""') == ""
