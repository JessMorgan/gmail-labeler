"""Unit tests for the #62 progress bar (gmail_labeler.progress.ImportProgress).

The bar is a pure display: it tallies the counters it is handed and renders
them to a raw stderr write (no newline added). The engine stays I/O-free and
hands frozen count-snapshots to callbacks; the bar is the seam's rendering
consumer. These tests pin the bar's rendering (indeterminate vs determinate),
its EPIPE permanent-close (the #61 guard semantics), its throttle, and its
finish (final frame + newline). No live API, no real stderr — the write is a
recorded stand-in and the clock is controllable (invariant #9).
"""

from __future__ import annotations

from collections.abc import Callable

from gmail_labeler.progress import ImportProgress


class _Clock:
    """A controllable monotonic clock for the throttle tests."""

    def __init__(self, start: float = 0.0) -> None:
        self._t = start

    def __call__(self) -> float:
        return self._t

    def advance(self, dt: float) -> None:
        self._t += dt


def _bar(
    total: int | None = None,
    *,
    write: Callable[[str], None] | None = None,
    now: Callable[[], float] | None = None,
    throttle: float = 0.1,
) -> tuple[ImportProgress, list[str]]:
    """Build a bar with a recorded write and (optionally) a controllable clock.

    Returns (bar, lines) where lines is the list of raw writes the bar made.
    """
    lines: list[str] = []

    def _write(s: str) -> None:
        lines.append(s)

    return (
        ImportProgress(
            write=write if write is not None else _write,
            now=now if now is not None else _Clock(),
            total=total,
            throttle=throttle,
        ),
        lines,
    )


def test_indeterminate_bar_renders_spinner_and_counters() -> None:
    # total=None: a spinner + the running counters, NO percentage (there is no
    # honest total to divide by — never fake determinism)
    bar, lines = _bar(total=None)
    bar.on_page(
        scanned=3,
        written=2,
        skipped_present=1,
        skipped_draft_chat=0,
        retried=1,
        failed=0,
    )
    assert len(lines) == 1
    line = lines[0]
    assert line.startswith("\rimport")
    # the spinner is one of the braille frames
    assert any(f in line for f in "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏")
    assert "scanned=3" in line
    assert "w=2" in line
    assert "p=1" in line
    assert "r=1" in line
    # NO percentage for an indeterminate bar
    assert "%" not in line


def test_determinate_bar_renders_track_and_percentage() -> None:
    # total=10, scanned=5: a 20-cell track, half filled, 50%
    bar, lines = _bar(total=10)
    bar.on_page(
        scanned=5,
        written=4,
        skipped_present=1,
        skipped_draft_chat=0,
        retried=0,
        failed=0,
    )
    assert len(lines) == 1
    line = lines[0]
    assert "50%" in line
    assert "5/10" in line
    # the track is 20 cells: 10 filled (█) + 10 empty (░)
    assert "█" * 10 in line
    assert "░" * 10 in line
    assert "scanned=5" not in line  # determinate shows scanned/total, not scanned=


def test_determinate_bar_full_at_total() -> None:
    # scanned == total: 100%, all 20 cells filled
    bar, lines = _bar(total=10)
    bar.on_page(
        scanned=10,
        written=10,
        skipped_present=0,
        skipped_draft_chat=0,
        retried=0,
        failed=0,
    )
    line = lines[0]
    assert "100%" in line
    assert "█" * 20 in line
    assert "░" not in line


def test_determinate_bar_zero_total_renders_zero_pct() -> None:
    # total=0: no division by zero, 0%
    bar, lines = _bar(total=0)
    bar.on_page(
        scanned=0,
        written=0,
        skipped_present=0,
        skipped_draft_chat=0,
        retried=0,
        failed=0,
    )
    line = lines[0]
    assert "0%" in line


def test_on_row_increments_counters() -> None:
    # live per-row increment: each outcome bumps the right counter
    bar, lines = _bar(total=None, throttle=0.0)  # throttle=0: render every fire
    bar.on_row("written")
    bar.on_row("present")
    bar.on_row("policy_skip")
    bar.on_row("failed")
    # 4 fires, throttle=0, so 4 renders (the first from _last=-1.0)
    assert len(lines) == 4
    # the last render shows all four counters
    last = lines[-1]
    assert "w=1" in last
    assert "p=1" in last
    assert "s=1" in last
    assert "f=1" in last
    assert "scanned=4" in last


def test_on_page_overwrites_live_tallies() -> None:
    # on_page overwrites the live tallies so the bar and the run's accounting
    # always agree: a page fire resets the counters to the authoritative value
    bar, lines = _bar(total=None, throttle=0.0)
    bar.on_row("written")  # live increment: _written=1
    bar.on_page(
        scanned=1,
        written=1,
        skipped_present=0,
        skipped_draft_chat=0,
        retried=0,
        failed=0,
    )
    # the page fire overwrites _written to 1 (the same value here); a
    # subsequent row increment builds on the authoritative value
    bar.on_row("written")
    last = lines[-1]
    assert "w=2" in last  # 1 (page) + 1 (row) = 2
    assert "scanned=2" in last


def test_epipe_closes_bar_permanently() -> None:
    # the #61 guard semantics: the first BrokenPipeError closes the bar
    # permanently — no repeated attempts, no spam, no traceback
    attempts: list[str] = []

    def _boom(s: str) -> None:
        attempts.append(s)
        raise BrokenPipeError(32, "EPIPE")

    bar, _ = _bar(total=None, write=_boom)
    bar.on_page(
        scanned=1,
        written=1,
        skipped_present=0,
        skipped_draft_chat=0,
        retried=0,
        failed=0,
    )
    # exactly ONE attempt: the first failure closes the bar, later fires
    # render nothing (no retrying a dead pipe)
    assert len(attempts) == 1
    # a subsequent fire renders nothing (the bar is closed)
    bar.on_row("written")
    assert len(attempts) == 1


def test_finish_renders_final_frame_and_newline() -> None:
    # finish() renders the final frame + a newline so the bar line does not
    # collide with the following stderr report
    bar, lines = _bar(total=None)
    bar.on_page(
        scanned=1,
        written=1,
        skipped_present=0,
        skipped_draft_chat=0,
        retried=0,
        failed=0,
    )
    bar.finish()
    # the last write is the newline
    assert lines[-1] == "\n"
    # the second-to-last is the final frame (a render)
    assert lines[-2].startswith("\rimport")


def test_finish_noop_when_closed() -> None:
    # if the channel is already closed (a dead pipe), finish() is a no-op —
    # the run keeps its typed outcome
    attempts: list[str] = []

    def _boom(s: str) -> None:
        attempts.append(s)
        raise BrokenPipeError(32, "EPIPE")

    bar, _ = _bar(total=None, write=_boom)
    bar.on_page(
        scanned=1,
        written=1,
        skipped_present=0,
        skipped_draft_chat=0,
        retried=0,
        failed=0,
    )
    # the bar is closed (the first EPIPE); finish() renders nothing
    bar.finish()
    # exactly ONE attempt (the on_page fire); finish() adds none
    assert len(attempts) == 1


def test_finish_newline_epipe_closes_bar() -> None:
    # the EPIPE can land on the NEWLINE write (the frame got through, the
    # newline did not): finish() must close the bar, not propagate — the
    # run keeps its typed outcome (review NIT: the only previously
    # uncovered branch in the module)
    attempts: list[str] = []

    def _boom_on_newline(s: str) -> None:
        attempts.append(s)
        if s == "\n":
            raise BrokenPipeError(32, "EPIPE")

    bar, _ = _bar(total=None, write=_boom_on_newline)
    bar.on_page(
        scanned=1,
        written=1,
        skipped_present=0,
        skipped_draft_chat=0,
        retried=0,
        failed=0,
    )
    bar.finish()  # must not raise
    # on_page frame + finish frame + newline attempt; the newline EPIPE
    # closed the bar
    assert len(attempts) == 3
    assert attempts[-1] == "\n"
    # a later fire renders nothing (the bar is closed)
    bar.on_row("written")
    assert len(attempts) == 3


def test_finish_is_idempotent() -> None:
    # the CLI finishes the bar in the except on an abort AND in the finally:
    # a second finish() must be a no-op — no duplicate frame, no second
    # newline (review MINOR: the abort path renders the final frame before
    # the failure report)
    bar, lines = _bar(total=None)
    bar.on_page(
        scanned=1,
        written=1,
        skipped_present=0,
        skipped_draft_chat=0,
        retried=0,
        failed=0,
    )
    bar.finish()
    first = list(lines)
    bar.finish()  # the finally's call: must add nothing
    assert lines == first


def test_throttle_limits_renders() -> None:
    # the bar renders at most once per throttle seconds per callback fire: a
    # fast run does not rewrite the line on every message
    clock = _Clock(start=0.0)
    bar, lines = _bar(total=None, now=clock, throttle=1.0)
    # the first fire renders (now - _last = 0.0 - (-1.0) = 1.0 >= 1.0)
    bar.on_row("written")
    assert len(lines) == 1
    # the next fire within the throttle window does NOT render
    clock.advance(0.5)
    bar.on_row("written")
    assert len(lines) == 1
    # a fire after the throttle window renders
    clock.advance(0.5)  # now = 1.0, now - _last = 1.0 - 0.0 = 1.0 >= 1.0
    bar.on_row("written")
    assert len(lines) == 2


def test_spinner_advances_only_on_successful_render() -> None:
    # the spinner frame advances only on a successful render: a closed bar
    # (a dead pipe) does not advance the frame
    attempts: list[str] = []

    def _boom(s: str) -> None:
        attempts.append(s)
        raise BrokenPipeError(32, "EPIPE")

    bar, _ = _bar(total=None, write=_boom, throttle=0.0)
    bar.on_row("written")  # first render: EPIPE, bar closes, frame does NOT advance
    assert len(attempts) == 1
    # a subsequent fire renders nothing (the bar is closed)
    bar.on_row("written")
    assert len(attempts) == 1
