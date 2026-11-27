"""#62 Progress Bar adapter unit tests: the suppression rule, the transient
rich rendering, the throttle, and the EPIPE closure — all driven through an
injected Console and clock, no TTY, no sleeps, no live anything."""

from __future__ import annotations

import io
from types import SimpleNamespace
from typing import Any

import pytest

from gmail_labeler.gmail_import import ProgressSnapshot
from gmail_labeler.gyb_import import GybProgressSnapshot
from gmail_labeler.progress_bar import (
    GuardedConsole,
    ImportBar,
    make_import_bar,
    make_stderr_console,
)


class _TtyString(io.StringIO):
    """StringIO that claims to be a terminal (the factory's TTY gate)."""

    def isatty(self) -> bool:
        return True


class _DeadPipe(io.StringIO):
    """Every write dies EPIPE (the #61 BoomEcho posture, stream-shaped):
    the count lets pins assert the guard stopped attempting writes."""

    def __init__(self) -> None:
        super().__init__()
        self.writes = 0

    def write(self, s: str) -> int:
        self.writes += 1
        raise BrokenPipeError(32, "EPIPE")

    def flush(self) -> None:
        pass


class _NoSpace(io.StringIO):
    """ENOSPC stand-in: a full disk is a defect, not operator blindness."""

    def write(self, s: str) -> int:
        raise OSError(28, "ENOSPC")


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _bar(
    stream: io.StringIO,
    *,
    label: str = "import-gmail",
    determinate: bool = False,
    show_retried: bool = False,
    clock: Any = None,
    refresh_interval: float = 0.0,
) -> ImportBar:
    console = make_stderr_console(stream, force_terminal=True, no_color=True, width=120)
    return ImportBar(
        label=label,
        console=console,
        determinate=determinate,
        show_retried=show_retried,
        clock=clock or _Clock(),
        refresh_interval=refresh_interval,
    )


def _gmail_snap(**kw: int) -> ProgressSnapshot:
    base = dict(
        scanned=0,
        written=0,
        skipped_present=0,
        skipped_draft_chat=0,
        retried=0,
        failed_count=0,
    )
    base.update(kw)
    return ProgressSnapshot(**base)  # type: ignore[arg-type]


def _gyb_snap(**kw: int) -> GybProgressSnapshot:
    base = dict(
        scanned=0,
        written=0,
        skipped_present=0,
        skipped_draft_chat=0,
        failed_count=0,
        total=0,
    )
    base.update(kw)
    return GybProgressSnapshot(**base)  # type: ignore[arg-type]


# ---- suppression (contract #62.3): the silent-downgrade matrix ----


def test_factory_returns_none_for_every_suppression_condition() -> None:
    tty = _TtyString()
    assert make_import_bar(flag=False, label="x", stream=tty) is None
    assert make_import_bar(flag=True, label="x", stream=tty, verbose=1) is None
    assert make_import_bar(flag=True, label="x", stream=tty, verbose=2) is None
    assert make_import_bar(flag=True, label="x", stream=tty, json_output=True) is None
    assert make_import_bar(flag=True, label="x", stream=io.StringIO()) is None

    class _NoIsatty:
        def isatty(self) -> bool:
            raise OSError(9, "bad fd")

    assert make_import_bar(flag=True, label="x", stream=_NoIsatty()) is None  # type: ignore[arg-type]


def test_factory_defaults_to_sys_stderr_and_honors_its_tty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the production path passes no stream: sys.stderr's own isatty decides,
    # and a stripped-stdio None downgrades silently too
    monkeypatch.setattr("sys.stderr", _TtyString())
    bar = make_import_bar(flag=True, label="import-gmail")
    assert isinstance(bar, ImportBar)
    monkeypatch.setattr("sys.stderr", io.StringIO())
    assert make_import_bar(flag=True, label="import-gmail") is None
    monkeypatch.setattr("sys.stderr", None)
    assert make_import_bar(flag=True, label="import-gmail") is None


def test_factory_passes_rendering_knobs_through() -> None:
    bar = make_import_bar(
        flag=True,
        label="import-gyb",
        stream=_TtyString(),
        determinate=True,
        show_retried=True,
    )
    assert isinstance(bar, ImportBar)
    assert not bar.closed


# ---- rendering: honest determinism, both twins ----


def test_gmail_bar_renders_snapshot_counters_indeterminate() -> None:
    # the seam carries no total: the bar must show a '?/' completion and NO
    # percentage — faking determinism off resultSizeEstimate is the lie
    buf = io.StringIO()
    bar = _bar(buf, show_retried=True)
    bar.start()
    bar.update_snapshot(
        _gmail_snap(
            scanned=1200,
            written=1100,
            skipped_present=80,
            skipped_draft_chat=15,
            failed_count=5,
        ),
        retried=7,
    )
    text = buf.getvalue()
    assert "import-gmail" in text
    # MofNCompleteColumn renders its own numbers WITHOUT separators (rich's
    # format, not ours); the counter columns carry our thousands separators
    assert "1200/?" in text
    assert "written=1,100" in text
    assert "present=80" in text
    assert "draft_chat=15" in text
    assert "failed=5" in text
    assert "retried=7" in text
    assert "%" not in text  # no fake percentage on an unknown total


def test_gmail_bar_hides_the_retry_column_when_not_configured() -> None:
    buf = io.StringIO()
    bar = _bar(buf)  # show_retried=False (the GYB posture)
    bar.start()
    bar.update_snapshot(_gmail_snap(scanned=1, written=1))
    assert "retried=" not in buf.getvalue()


def test_gyb_bar_is_determinate_with_the_exact_total() -> None:
    buf = io.StringIO()
    bar = _bar(buf, label="import-gyb", determinate=True)
    bar.start()
    bar.update_snapshot(_gyb_snap(scanned=500, written=400, total=1000))
    text = buf.getvalue()
    assert "import-gyb" in text
    assert "500/1000" in text
    assert "50%" in text


def test_snapshot_total_turns_a_started_bar_determinate_late() -> None:
    # the bar starts before the engine's first fire (total unknown); the
    # first GYB snapshot makes it determinate — never before
    buf = io.StringIO()
    bar = _bar(buf, label="import-gyb", determinate=True)
    bar.start()
    bar.tick()
    assert "/?" in buf.getvalue()  # still honest while the count is unknown
    bar.update_snapshot(_gyb_snap(scanned=1, total=10))
    assert "1/10" in buf.getvalue()


def test_tick_advances_scanned_only_and_snapshots_resync_authoritative() -> None:
    # row ticks move ONLY the scanned column; the next snapshot re-asserts
    # the engine's numbers (a tick can never drift the display)
    buf = io.StringIO()
    bar = _bar(buf, label="import-gyb", determinate=True)
    bar.start()
    bar.update_snapshot(_gyb_snap(scanned=2, written=1, total=10))
    assert "2/10" in buf.getvalue()
    bar.tick()
    assert "3/10" in buf.getvalue()
    # a duck-typed stand-in proves the seam protocol is structural
    bar.update_snapshot(
        SimpleNamespace(  # type: ignore[arg-type]
            scanned=9,
            written=7,
            skipped_present=1,
            skipped_draft_chat=1,
            failed_count=0,
            total=10,
        )
    )
    text = buf.getvalue()
    assert "9/10" in text and "written=7" in text


def test_beat_rerenders_current_values_without_changing_them() -> None:
    # gmail on_message liveness: same counters, a fresh elapsed frame
    clock = _Clock()
    buf = io.StringIO()
    bar = _bar(buf, clock=clock, refresh_interval=0.1)
    bar.start()
    bar.update_snapshot(_gmail_snap(scanned=5, written=4))
    before = buf.getvalue()
    clock.advance(0.2)
    bar.beat()
    after = buf.getvalue()
    assert len(after) > len(before)  # a new frame landed
    assert "5/?" in after and "written=4" in after  # values unchanged


# ---- throttle: 10 Hz ceiling on row-level renders, snapshots force ----


def test_row_renders_are_throttled_and_snapshots_force_through() -> None:
    clock = _Clock()
    buf = io.StringIO()
    bar = _bar(buf, clock=clock, refresh_interval=0.1)
    bar.start()
    frame = buf.getvalue()
    bar.tick()  # same instant as start: throttled, no new frame
    assert buf.getvalue() == frame
    clock.advance(0.05)
    bar.tick()  # still inside the interval
    assert buf.getvalue() == frame
    clock.advance(0.06)
    bar.tick()  # past it: renders
    assert buf.getvalue() != frame
    frame = buf.getvalue()
    bar.update_snapshot(_gyb_snap(scanned=1, total=2))  # forces, interval or not
    assert buf.getvalue() != frame


# ---- EPIPE closure (#61 precedent, same narrowness) ----


def test_guarded_console_reraises_instead_of_richs_stdout_hijack() -> None:
    # rich's DEFAULT on_broken_pipe dup2's /dev/null over STDOUT and exits 1
    # — a Textual posture that would kill the run AND its summary contract.
    # The subclass must instead re-raise so ImportBar._guarded can close.
    # Mutation pin: reverting to stock Console turns this red (stdout gone).
    dead = _DeadPipe()
    console = make_stderr_console(dead, force_terminal=True)
    assert isinstance(console, GuardedConsole)
    with pytest.raises(BrokenPipeError):
        console.print("anything")


def test_broken_pipe_closes_the_bar_permanently_without_raising() -> None:
    dead = _DeadPipe()
    bar = _bar(dead)
    bar.start()  # first write dies EPIPE: guarded, no raise
    assert bar.closed
    attempted = dead.writes
    bar.update_snapshot(_gmail_snap(scanned=1, written=1))
    bar.tick()
    bar.beat()
    bar.close()
    assert dead.writes == attempted  # closed forever: zero further attempts


def test_non_epipe_write_error_propagates_fail_loud() -> None:
    # the guard is BrokenPipeError ONLY (#61): ENOSPC is a real defect and
    # must surface, not be swallowed into operator blindness
    bar = _bar(_NoSpace())
    with pytest.raises(OSError, match="ENOSPC"):
        bar.start()


def test_close_is_idempotent_and_silent_before_start() -> None:
    buf = io.StringIO()
    bar = _bar(buf)
    bar.close()
    bar.close()
    assert bar.closed
    assert buf.getvalue() == ""  # never started: nothing to erase


def test_transient_line_is_erased_on_close() -> None:
    # the bar lived and is GONE: the stop sequence erases it, so the stdout
    # summary stays the single durable record
    buf = io.StringIO()
    bar = _bar(buf)
    bar.start()
    bar.update_snapshot(_gmail_snap(scanned=1, written=1))
    bar.close()
    assert "\x1b[2K" in buf.getvalue()  # erase-line control landed
    assert bar.closed


def test_determinate_snapshot_protocol_gates_the_total_read() -> None:
    # the public sub-protocol, pinned directly (it is the typed existence
    # test AND the never-fake-determinism gate): a gyb-shaped snapshot is
    # determinate-capable, a gmail-shaped one is not — and an
    # indeterminate-constructed bar ignores a total even when the snapshot
    # carries one (the flag gate: a Gmail snapshot that someday grows a
    # resultSizeEstimate field cannot flip the bar determinate by accident)
    from gmail_labeler.progress_bar import DeterminateSnapshot

    gyb = _gyb_snap(scanned=1, total=10)
    gmail = _gmail_snap(scanned=1)
    assert isinstance(gyb, DeterminateSnapshot)
    assert not isinstance(gmail, DeterminateSnapshot)
    # (CountSnapshot stays a static-typing-only protocol: pyright checks
    # both seam value objects against it; isinstance needs runtime_checkable,
    # which only the total-gate requires)

    buf = io.StringIO()
    bar = _bar(buf)  # determinate=False (the Gmail posture)
    bar.start()
    bar.update_snapshot(gyb)  # total-bearing snapshot, indeterminate bar
    assert "/?" in buf.getvalue() and "%" not in buf.getvalue()
