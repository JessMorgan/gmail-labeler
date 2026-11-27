"""Unit pins for the #62 Progress Bar adapter (the CLI-level pins live in
test_cli.py). Fake streams only — invariant #9 is structurally untouchable
here: this module never builds a client at all."""

from __future__ import annotations

import sys
from typing import Any

import pytest
from rich.console import Console

from gmail_labeler.progress_bar import StderrConsole, make_progress_renderer


class _Recorder:
    """Console file that logs every write and returns success."""

    def __init__(self) -> None:
        self.writes: list[str] = []

    def write(self, s: str) -> int:
        self.writes.append(s)
        return len(s)

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False


class _Boom:
    def __init__(self, exc: OSError) -> None:
        self.exc = exc
        self.attempts = 0

    def write(self, _s: str) -> int:
        self.attempts += 1
        raise self.exc

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False


def _console(file: Any) -> Console:
    # StderrConsole: the EPIPE re-raise the shipping seam uses, so the
    # unit guard sees BrokenPipeError (not rich's SystemExit) — same
    # subclass, capture stream instead of stderr
    return StderrConsole(file=file, force_terminal=True)


def _bar(file: Any, **kw: Any) -> Any:
    return make_progress_renderer(
        command="import-gmail", tty=True, console=_console(file), **kw
    )


def test_factory_suppression_gate_json_and_tty() -> None:
    # the gate's two halves, pinned directly: json_mode=True (anticipatory
    # — no acquisition command has a --json path today) and tty=False both
    # answer disabled; enabled only when the console is a TTY and no JSON
    # path is flagged
    rec = _Recorder()
    assert _bar(rec, json_mode=True).enabled is False
    disabled = make_progress_renderer(
        command="x", tty=False, console=_console(_Recorder())
    )
    assert disabled.enabled is False
    disabled.update(
        scanned=1, written=1, skipped_present=0, skipped_draft_chat=0, failed=0
    )
    disabled.close()  # no-ops, never raises
    assert _bar(rec).enabled is True


def test_first_fire_paints_throttled_fire_writes_nothing_forces_always(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # throttle contract: page/walk-edge fires (force=True) always repaint;
    # a between-edges fire inside the interval window writes NOTHING (not
    # even a field update — the next paint carries the cumulative snapshot)
    rec = _Recorder()
    bar = _bar(rec, refresh_per_second=4.0)
    bar.update(scanned=1, written=1, skipped_present=0, skipped_draft_chat=0, failed=0)
    assert rec.writes  # first fire paints
    n = len(rec.writes)
    bar.update(scanned=2, written=2, skipped_present=0, skipped_draft_chat=0, failed=0)
    assert len(rec.writes) == n  # throttled: zero bytes
    bar.update(
        scanned=3,
        written=3,
        skipped_present=0,
        skipped_draft_chat=0,
        failed=0,
        force=True,
    )
    assert len(rec.writes) > n  # forced edge repaints
    bar.close()


def test_bar_never_proxies_stdio(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # review MINOR: rich Live defaults replace sys.stdout/sys.stderr for
    # the bar's lifetime — the bar must run with redirections OFF so a
    # mid-run stdout write still reaches stdout (contract #2 holds
    # structurally) and no proxy can leak past a mid-run EPIPE
    rec = _Recorder()
    out_before, err_before = sys.stdout, sys.stderr
    bar = _bar(rec)
    bar.update(scanned=1, written=1, skipped_present=0, skipped_draft_chat=0, failed=0)
    assert sys.stdout is out_before
    assert sys.stderr is err_before
    bar.close()
    assert sys.stdout is out_before
    assert sys.stderr is err_before


def test_unit_guard_narrow_broken_pipe_quietens_enospc_propagates() -> None:
    # the guard's two directions at the unit level: EPIPE closes the
    # rendering permanently (later updates AND close write nothing more);
    # any other OSError is a defect and propagates fail-loud
    boom = _Boom(BrokenPipeError(32, "EPIPE"))
    bar = _bar(boom)
    bar.update(scanned=1, written=1, skipped_present=0, skipped_draft_chat=0, failed=0)
    assert boom.attempts == 1
    bar.update(scanned=2, written=2, skipped_present=0, skipped_draft_chat=0, failed=0)
    bar.close()
    assert boom.attempts == 1  # closed forever: no erase, no retry

    boom2 = _Boom(OSError(28, "ENOSPC"))
    bar2 = _bar(boom2)
    with pytest.raises(OSError) as excinfo:
        bar2.update(
            scanned=1, written=1, skipped_present=0, skipped_draft_chat=0, failed=0
        )
    assert excinfo.value.errno == 28


def test_close_without_a_paint_writes_nothing() -> None:
    # a bar enabled but never fired (e.g. the engine aborted before the
    # first snapshot) must not touch the stream — erase only what painted
    boom = _Boom(BrokenPipeError(32, "EPIPE"))
    bar = _bar(boom)
    bar.close()
    assert boom.attempts == 0
