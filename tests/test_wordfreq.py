"""Unit and CLI tests for the wordfreq package."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from wordfreq.cli import count_words, format_table, main

REPO_ROOT = Path(__file__).resolve().parents[1]


def _feed_stdin(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(text))


def test_count_words_basic_ranking() -> None:
    text = "Apple banana apple, cherry! Banana apple."
    assert count_words(text) == [("apple", 3), ("banana", 2), ("cherry", 1)]


def test_count_words_tie_breaks_alphabetically() -> None:
    assert count_words("zeta alpha mid beta") == [
        ("alpha", 1),
        ("beta", 1),
        ("mid", 1),
        ("zeta", 1),
    ]


def test_count_words_tie_break_applies_after_count() -> None:
    assert count_words("b a b a c") == [("a", 2), ("b", 2), ("c", 1)]


def test_count_words_top_respects_tie_break() -> None:
    assert count_words("b a b a c", top=2) == [("a", 2), ("b", 2)]


def test_count_words_tokens_are_ascii_alphanumeric() -> None:
    # Apostrophes and hyphens split tokens; digits are word characters.
    assert count_words("don't co-op 42") == [
        ("42", 1),
        ("co", 1),
        ("don", 1),
        ("op", 1),
        ("t", 1),
    ]


def test_count_words_non_ascii_letters_split_tokens() -> None:
    assert count_words("café") == [("caf", 1)]


def test_count_words_lowercases_by_default() -> None:
    assert count_words("Word WORD word") == [("word", 3)]


def test_count_words_case_sensitive_keeps_case() -> None:
    assert count_words("Apple apple APPLE", ignore_case=False) == [
        ("APPLE", 1),
        ("Apple", 1),
        ("apple", 1),
    ]


def test_count_words_min_len_filters_short_words() -> None:
    assert count_words("a an the to be or", min_len=3) == [("the", 1)]


def test_count_words_top_zero_returns_no_rows() -> None:
    assert count_words("one two", top=0) == []


def test_count_words_empty_text() -> None:
    assert count_words("") == []


def test_count_words_rejects_min_len_below_one() -> None:
    with pytest.raises(ValueError, match="min_len must be >= 1"):
        count_words("hello", min_len=0)


def test_count_words_rejects_negative_top() -> None:
    with pytest.raises(ValueError, match="top must be >= 0"):
        count_words("hello", top=-1)


def test_format_table_tsv() -> None:
    assert format_table([("apple", 3), ("banana", 2)]) == "apple\t3\nbanana\t2"


def test_format_table_empty_returns_empty_string() -> None:
    assert format_table([]) == ""


def test_cli_top_and_min_len(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("to be or not to be that is the question", encoding="utf-8")
    rc = main([str(sample), "--min-len", "3", "--top", "2"])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.strip().splitlines() == ["not\t1", "question\t1"]


def test_cli_reads_stdin_by_default(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _feed_stdin(monkeypatch, "beta alpha beta\n")
    assert main([]) == 0
    assert capsys.readouterr().out == "beta\t2\nalpha\t1\n"


def test_cli_dash_path_reads_stdin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _feed_stdin(monkeypatch, "x y x\n")
    assert main(["-"]) == 0
    assert capsys.readouterr().out == "x\t2\ny\t1\n"


def test_cli_case_sensitive_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _feed_stdin(monkeypatch, "Apple apple\n")
    assert main(["--case-sensitive"]) == 0
    assert capsys.readouterr().out == "Apple\t1\napple\t1\n"


def test_cli_default_lowercases_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _feed_stdin(monkeypatch, "Apple apple\n")
    assert main([]) == 0
    assert capsys.readouterr().out == "apple\t2\n"


def test_cli_tsv_output_ends_with_single_newline(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _feed_stdin(monkeypatch, "b a b a c")
    assert main(["--top", "2"]) == 0
    out = capsys.readouterr().out
    assert out == "a\t2\nb\t2\n"
    assert out.endswith("\n")
    assert not out.endswith("\n\n")


def test_cli_empty_tsv_output_prints_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _feed_stdin(monkeypatch, "")
    assert main([]) == 0
    assert capsys.readouterr().out == ""


def test_cli_top_zero_succeeds_with_no_rows(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _feed_stdin(monkeypatch, "one two three\n")
    assert main(["--top", "0"]) == 0
    assert capsys.readouterr().out == ""


def test_cli_json_output_is_list_of_objects(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _feed_stdin(monkeypatch, "b a b a c")
    assert main(["--json"]) == 0
    out = capsys.readouterr().out
    assert json.loads(out) == [
        {"word": "a", "count": 2},
        {"word": "b", "count": 2},
        {"word": "c", "count": 1},
    ]


def test_cli_json_output_ends_with_single_newline(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _feed_stdin(monkeypatch, "hello\n")
    assert main(["--json"]) == 0
    out = capsys.readouterr().out
    assert out == '[{"word": "hello", "count": 1}]\n'


def test_cli_json_empty_input_prints_empty_list(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _feed_stdin(monkeypatch, "")
    assert main(["--json"]) == 0
    assert capsys.readouterr().out == "[]\n"


def test_cli_json_top_zero_prints_empty_list(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _feed_stdin(monkeypatch, "one two\n")
    assert main(["--json", "--top", "0"]) == 0
    assert capsys.readouterr().out == "[]\n"


def test_cli_json_respects_case_sensitive(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _feed_stdin(monkeypatch, "Hi hi\n")
    assert main(["--json", "--case-sensitive"]) == 0
    assert json.loads(capsys.readouterr().out) == [
        {"word": "Hi", "count": 1},
        {"word": "hi", "count": 1},
    ]


@pytest.mark.parametrize(
    "argv",
    [
        ["--top", "-1"],
        ["--top", "abc"],
        ["--min-len", "0"],
        ["--min-len", "x"],
    ],
)
def test_cli_invalid_arguments_exit_two(
    argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _feed_stdin(monkeypatch, "hello world\n")
    assert main(argv) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err != ""


def test_cli_missing_file_exits_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "does-not-exist.txt"
    assert main([str(missing)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "wordfreq: error" in captured.err


def test_python_m_wordfreq_reads_stdin() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "wordfreq", "--json"],
        input="Hello hello world\n",
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        check=False,
    )
    assert result.returncode == 0
    assert result.stderr == ""
    assert result.stdout == (
        '[{"word": "hello", "count": 2}, {"word": "world", "count": 1}]\n'
    )


def test_python_m_wordfreq_tsv_trailing_newline() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "wordfreq", "--top", "1"],
        input="alpha alpha beta\n",
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout == "alpha\t2\n"


def test_python_m_wordfreq_missing_file_exits_two(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.txt"
    result = subprocess.run(
        [sys.executable, "-m", "wordfreq", str(missing)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        check=False,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr != ""
