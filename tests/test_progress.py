"""Progress Bar adapter unit tests (#62) — the seam's rendering consumer.

Fake streams only (no live API anywhere, invariant #9): the renderer is
pure stderr I/O over injected consoles, so every pin here drives it with an
in-memory stream and an injected clock.
"""

from __future__ import annotations

import io
from typing import TextIO, cast

import pytest
from rich.console import Console

from gmail_labeler.progress import ProgressBar, _BarConsole, make_progress_bar


class _BoomStream(io.TextIOBase):
    """Every write dies with EPIPE (the `… 2>&1 | head` stand-in); the
    attempt census is what the closed-forever pins count."""

    def __init__(self) -> None:
        self.attempts = 0

    def write(self, s: str) -> int:
        self.attempts += 1
        raise BrokenPipeError(32, "EPIPE")

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return True


class _FlipStream(io.TextIOBase):
    """Healthy writes until armed, then every write dies with EPIPE — the
    `… 2>&1 | head` that closes AFTER the bar started (the guard's primary
    real-world scenario, distinct from death-at-start)."""

    def __init__(self) -> None:
        self.armed = False
        self.attempts = 0
        self.text = io.StringIO()

    def write(self, s: str) -> int:
        self.attempts += 1
        if self.armed:
            raise BrokenPipeError(32, "EPIPE")
        return self.text.write(s)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return True


def _tty_console(stream: TextIO) -> Console:
    # width pinned: the counter line must render whole for the substring
    # pins (rich would soft-wrap it at the 80-col fallback)
    return _BarConsole(file=stream, force_terminal=True, width=120)


def _bar(
    stream: TextIO,
    *,
    command: str = "import-gmail",
    determinate: bool = False,
    **kw: object,
) -> ProgressBar:
    return ProgressBar(
        command=command,
        console=_tty_console(stream),
        determinate=determinate,
        **kw,  # type: ignore[arg-type]
    )


def test_bar_renders_counters_to_its_stream() -> None:
    # the indeterminate (Gmail) layout: counters + ANSI, no faked
    # denominator — the #61 seam carries no total and the bar never invents
    # one
    buf = io.StringIO()
    bar = _bar(buf)
    bar.update(
        scanned=5,
        written=4,
        skipped_present=1,
        skipped_draft_chat=0,
        retried=2,
        failed=0,
    )
    bar.close()
    out = buf.getvalue()
    assert "import-gmail" in out
    assert "scanned=5 written=4 present=1 skip=0 retried=2 failed=0" in out
    assert "\x1b" in out  # live rendering: cursor/erase controls are present
    # no faked denominator anywhere in the frame (rich's add_task default
    # total=100 must stay explicitly refused)
    assert "100" not in out and "%" not in out


def test_determinate_bar_shows_the_exact_fraction() -> None:
    # the GYB layout: msg-db's exact count rides the snapshot, so the bar
    # may claim proportions — and no retried counter is rendered for the
    # offline path (omitted, never zero-faked)
    buf = io.StringIO()
    bar = _bar(buf, command="import-gyb", determinate=True)
    bar.update(
        scanned=3,
        written=3,
        skipped_present=0,
        skipped_draft_chat=0,
        failed=0,
        total=10,
    )
    bar.close()
    out = buf.getvalue()
    assert "3/10" in out
    assert "retried" not in out


def test_total_switches_the_bar_from_pulse_to_proportions() -> None:
    # before the engine supplies a total the determinate bar pulses like the
    # Gmail one (no denominator); the first snapshot carrying one flips it —
    # the flip is the honest moment, not a faked start
    buf = io.StringIO()
    bar = _bar(buf, command="import-gyb", determinate=True)
    bar.update(scanned=1, written=1, skipped_present=0, skipped_draft_chat=0, failed=0)
    mid = buf.getvalue()
    assert "/10" not in mid
    bar.update(
        scanned=2,
        written=2,
        skipped_present=0,
        skipped_draft_chat=0,
        failed=0,
        total=10,
    )
    bar.close()
    assert "2/10" in buf.getvalue()


def test_suppression_gate_downgrades_silently() -> None:
    # every suppressed path returns None (no bar, no error, no write):
    # flag off (the default), -v/-vv active, --json path, stderr not a TTY
    buf = io.StringIO()
    assert (
        make_progress_bar(command="x", enabled=False, determinate=False, stream=buf)
        is None
    )
    assert (
        make_progress_bar(
            command="x",
            enabled=True,
            determinate=False,
            verbose=1,
            stream=buf,
            force_terminal=True,
        )
        is None
    )
    assert (
        make_progress_bar(
            command="x",
            enabled=True,
            determinate=False,
            json_mode=True,
            stream=buf,
            force_terminal=True,
        )
        is None
    )
    assert (
        make_progress_bar(command="x", enabled=True, determinate=False, stream=buf)
        is None
    )  # StringIO: isatty False → no TTY, no bar
    assert buf.getvalue() == ""


def test_throttle_caps_a_callback_storm() -> None:
    # the adapter-side budget (#62): rich throttles only its thread
    # refreshes, so the bar keeps its own clock — within one period only
    # the first update renders; crossing the budget renders the NEWEST
    # counts (skipped frames lose nothing: the description mutates in place)
    now = [0.0]
    buf = io.StringIO()
    bar = _bar(buf, clock=lambda: now[0])
    bar.update(
        scanned=1,
        written=1,
        skipped_present=0,
        skipped_draft_chat=0,
        retried=0,
        failed=0,
    )  # renders (t=0)
    now[0] = 0.05
    bar.update(
        scanned=2,
        written=2,
        skipped_present=0,
        skipped_draft_chat=0,
        retried=0,
        failed=0,
    )  # throttled
    now[0] = 0.09
    bar.pulse()  # throttled
    now[0] = 0.11
    bar.update(
        scanned=4,
        written=4,
        skipped_present=0,
        skipped_draft_chat=0,
        retried=0,
        failed=0,
    )  # renders the newest counts
    bar.close()
    out = buf.getvalue()
    assert "scanned=1" in out and "scanned=4" in out
    assert "scanned=2" not in out  # the throttled frame never hit the stream


def test_broken_pipe_closes_the_bar_permanently() -> None:
    # #61's guard law, mirrored: the first EPIPE closes the rendering
    # forever — later updates/pulses/closes attempt nothing more, raise
    # nothing, and the run (the caller's loop) survives. The census starts
    # non-zero: start() itself dies on the dead pipe and _die's cleanup
    # gets one more attempt before the bar goes quiet for good
    boom = _BoomStream()
    bar = _bar(cast(TextIO, boom))
    first_census = boom.attempts
    assert first_census >= 1
    bar.update(
        scanned=1,
        written=1,
        skipped_present=0,
        skipped_draft_chat=0,
        retried=0,
        failed=0,
    )
    bar.pulse()
    bar.close()
    assert boom.attempts == first_census  # nothing attempted after the close


def _flip_update(bar: ProgressBar, n: int) -> None:
    bar.update(
        scanned=n,
        written=n,
        skipped_present=0,
        skipped_draft_chat=0,
        retried=0,
        failed=0,
    )


def test_broken_pipe_mid_run_closes_the_bar_permanently() -> None:
    # the guard's PRIMARY scenario: a pipe that dies after the bar started
    # (the `… 2>&1 | head` case). The mid-run except-path in update() must
    # eat the EPIPE, stop all further attempts, and raise nothing —
    # mutation pin: retargeting update()'s `except BrokenPipeError` reddens
    # this (death-at-start alone leaves that line unexecuted)
    flip = _FlipStream()
    now = [0.0]
    bar = _bar(cast(TextIO, flip), clock=lambda: now[0])
    _flip_update(bar, 1)  # renders healthy
    assert "scanned=1" in flip.text.getvalue()
    flip.armed = True
    now[0] = 0.11  # past the throttle window: this update MUST write
    _flip_update(bar, 2)  # dies mid-write, guard eats it and closes forever
    census = flip.attempts
    _flip_update(bar, 3)
    bar.pulse()
    bar.close()
    assert flip.attempts == census  # nothing attempted after the close
    assert "scanned=3" not in flip.text.getvalue()


def test_broken_pipe_mid_run_pulse_guard_closes_the_bar() -> None:
    # the twin except-path: pulse() is the other mid-run writer (the
    # per-row liveness tick), so a pipe dying under a pulse must close the
    # bar the same way — mutation pin: retargeting pulse()'s
    # `except BrokenPipeError` reddens this
    flip = _FlipStream()
    now = [0.0]
    bar = _bar(cast(TextIO, flip), clock=lambda: now[0])
    _flip_update(bar, 1)  # renders healthy
    flip.armed = True
    now[0] = 0.11  # past the throttle window: this pulse MUST write
    bar.pulse()  # dies mid-write, guard eats it and closes forever
    census = flip.attempts
    bar.pulse()
    _flip_update(bar, 2)
    bar.close()
    assert flip.attempts == census
    assert "scanned=2" not in flip.text.getvalue()


def test_bar_console_restores_the_pipe_error_rich_would_swallow() -> None:
    # the subclass's reason to exist: rich's default on_broken_pipe raises
    # SystemExit(1) — a BaseException an `except BrokenPipeError` guard
    # cannot see, which would kill the run exactly like the pre-#61 bug.
    # _BarConsole turns the pipe death back into the error the guard eats
    boom = _BoomStream()
    console = Console(file=cast(TextIO, boom), force_terminal=True, width=120)
    with pytest.raises(SystemExit):
        console.print("x")
    guarded = _tty_console(cast(TextIO, boom))
    with pytest.raises(BrokenPipeError):
        guarded.print("x")


def test_other_write_errors_propagate_fail_loud() -> None:
    # ENOSPC is a real defect, not a dead pipe: it must surface, never be
    # swallowed by the guard (the #61 carve-out is BrokenPipeError ONLY)
    class _NoSpace(io.TextIOBase):
        def write(self, s: str) -> int:
            raise OSError(28, "ENOSPC")

        def flush(self) -> None:
            pass

        def isatty(self) -> bool:
            return True

    with pytest.raises(OSError) as excinfo:
        make_progress_bar(
            command="x",
            enabled=True,
            determinate=False,
            stream=cast(TextIO, _NoSpace()),
            force_terminal=True,
        )
    assert excinfo.value.errno == 28


def test_close_is_idempotent() -> None:
    buf = io.StringIO()
    bar = _bar(buf)
    bar.close()
    after = len(buf.getvalue())
    bar.close()
    assert len(buf.getvalue()) == after  # second close renders nothing
