"""Tests for CLI ergonomics (`doctor`, `--provider`, `--model`)."""

from __future__ import annotations

from manga_agent.cli import main


def test_doctor_reports_environment_and_quickstart(capsys):
    rc = main(["doctor"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "i-want-to-read-manga-at-all-cost doctor" in out
    assert "Python:" in out
    assert "Local OCR:" in out
    assert "manga-agent serve" in out
