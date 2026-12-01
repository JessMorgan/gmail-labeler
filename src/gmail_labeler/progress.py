"""Progress Bar — the live stderr rendering consumer of the Progress Seam
(GLOSSARY: Progress Bar, Progress Seam; ticket #62).

The engines stay I/O-free: they compute counts and hand frozen snapshots to
callbacks (the #61 seam); ALL rendering lives here, behind the CLI adapter.
This module owns the bar's design surface — the free axes the ticket left
to craft, decided as:

- **Transient line**: the bar erases itself on close. The command's stdout
  summary is the run's durable record; stderr keeps no residue (a permanent
  bar line would just duplicate the summary the run already prints).
- **Event-driven, adapter-throttled refresh**: updates come from the seam's
  callbacks, never a timer thread (``auto_refresh=False``). rich throttles
  only its thread-driven refreshes, so the adapter keeps its own
  ``_REFRESH_PER_SECOND`` budget: a per-row callback storm costs at most
  that many renders per second (``clock`` is injectable, repo style).
- **One task, one line**: command name, bar, counters, elapsed. A multi-task
  layout would split attention over numbers one summary line already carries.
- **Never fake determinism**: the Gmail import renders an indeterminate pulse
  (the #61 seam carries no total and Gmail's slop ``resultSizeEstimate``
  never crosses it); the GYB import renders determinate from the exact
  msg-db row count riding its snapshot's ``total`` field.
- **No stream interception**: rich's stdout/stderr redirects are OFF — the
  bar writes to its own stderr Console and nothing else; stdout stays
  byte-identical (ticket contract 2) even while the live region runs.
- **Suppression is a silent downgrade** (ticket contract): no bar, no error,
  command runs normally when the flag is off, when stderr is not a TTY, when
  ``-v``/``-vv`` progress lines are active (explicit lines win), or on a
  ``--json`` output path (neither import command has one today — the guard
  is the contract's, kept whole for the day one lands).
- **BrokenPipeError closes the rendering permanently** — #61's guard
  precedence mirrored exactly: the first failure decides, no repeated
  attempts against a dead pipe, no spam, no traceback; any OTHER write
  error (ENOSPC) is a real defect and propagates fail-loud. The engine's
  callbacks-must-not-raise contract is satisfied HERE, in the adapter —
  including over rich's own pipe handling, whose default ``on_broken_pipe``
  raises ``SystemExit(1)`` (invisible to a BrokenPipeError guard, fatal to
  the run); ``_BarConsole`` restores the real error so the guard law holds.
"""

from __future__ import annotations

import contextlib
import sys
import time
from collections.abc import Callable
from typing import TextIO

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

# render budget for the live region (#62): updates are event-driven from the
# seam's callbacks; this caps the write rate under a per-row flood (rich
# throttles only its auto-refresh thread, so the adapter enforces this one)
_REFRESH_PER_SECOND = 10


class _BarConsole(Console):
    """Console for the bar's stderr stream only.

    rich's default ``on_broken_pipe`` converts a dead pipe into
    ``SystemExit(1)`` — a BaseException no ``except BrokenPipeError`` guard
    can see, which would let a closed pipe kill the run (exactly the #61
    bug class). This subclass restores the real error so the adapter's
    guard — close permanently, run continues — is the one law on this
    channel. Any OTHER write error (ENOSPC) propagates untouched."""

    def on_broken_pipe(self) -> None:
        raise BrokenPipeError(32, "EPIPE")


class ProgressBar:
    """A live, transient, single-line bar over one import run's counters.

    Construct through :func:`make_progress_bar` (it applies the suppression
    gate). Every public method is safe to call at any time: after the first
    BrokenPipeError the bar is closed forever and renders nothing more."""

    def __init__(
        self,
        *,
        command: str,
        console: Console,
        determinate: bool,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._command = command
        self._clock = clock
        self._period = 1.0 / _REFRESH_PER_SECOND
        self._last_render = -1.0  # -1: the first update always renders
        self._closed = False
        self._total: int | None = None
        self._progress = Progress(
            *(
                (BarColumn(), MofNCompleteColumn())
                if determinate
                else (SpinnerColumn(), BarColumn())
            ),
            TextColumn("{task.description}"),
            TimeElapsedColumn(),
            console=console,
            auto_refresh=False,  # event-driven only: no timer thread (#62)
            transient=True,  # erase on close: the stdout summary is the record
            redirect_stdout=False,  # contract 2: stdout is never intercepted
            redirect_stderr=False,  # this bar writes stderr through its Console only
        )
        # completed rides `scanned` (the bar's proportion); total stays None
        # until a determinate engine supplies it — an indeterminate pulse
        # until then, never a faked denominator (rich's add_task DEFAULTS to
        # total=100: that fake is refused here explicitly)
        self._task = self._progress.add_task(
            self._text(0, 0, 0, 0, None, 0), total=None
        )
        try:
            self._progress.start()
        except BrokenPipeError:
            self._die()

    def update(
        self,
        *,
        scanned: int,
        written: int,
        skipped_present: int,
        skipped_draft_chat: int,
        failed: int,
        retried: int | None = None,
        total: int | None = None,
    ) -> None:
        """Re-render from a snapshot's counts (the CALLER maps its snapshot
        type to these fields — for the Gmail seam the displayable retry
        total must already be ``ProgressSnapshot.retried_total(...)``, the
        one home of that merge; #62 never hand-rolls the offset). A
        determinate bar switches from its opening pulse to real proportions
        the moment the engine supplies ``total``."""
        if self._closed:
            return
        try:
            if total is not None and self._total is None:
                self._total = total
                self._progress.update(self._task, total=total)
            self._progress.update(
                self._task,
                completed=scanned,
                description=self._text(
                    scanned,
                    written,
                    skipped_present,
                    skipped_draft_chat,
                    retried,
                    failed,
                ),
            )
            self._throttled_refresh()
        except BrokenPipeError:
            self._die()

    def pulse(self) -> None:
        """Liveness tick from a per-row event: no counter changes (the page
        snapshot is the single source of truth for numbers), the throttled
        refresh just proves the run is still moving between pages."""
        if self._closed:
            return
        try:
            self._throttled_refresh()
        except BrokenPipeError:
            self._die()

    def close(self) -> None:
        """Stop the live region and erase it (transient). Idempotent; after
        a pipe-death close this is a no-op."""
        if self._closed:
            return
        self._closed = True
        # already dying by the guard's own law — nothing left to do
        with contextlib.suppress(BrokenPipeError):
            self._progress.stop()

    def _throttled_refresh(self) -> None:
        # the adapter-side budget (#62): rich throttles only its thread
        # refreshes, so a per-row callback flood lands here and is capped
        now = self._clock()
        if now - self._last_render < self._period:
            return
        self._last_render = now
        self._progress.refresh()

    def _die(self) -> None:
        """First BrokenPipeError: close permanently (#61's precedence — the
        first failure decides; no repeated attempts against a dead pipe)."""
        self._closed = True
        with contextlib.suppress(BrokenPipeError):
            self._progress.stop()

    def _text(
        self,
        scanned: int,
        written: int,
        present: int,
        skip: int,
        retried: int | None,
        failed: int,
    ) -> str:
        # retried is None on paths with no retry source (GYB is offline):
        # the counter is omitted, not zero-faked
        retry_part = f" retried={retried}" if retried is not None else ""
        return (
            f"{self._command} scanned={scanned} written={written} "
            f"present={present} skip={skip}{retry_part} failed={failed}"
        )


def make_progress_bar(
    *,
    command: str,
    enabled: bool,
    determinate: bool,
    verbose: int = 0,
    json_mode: bool = False,
    stream: TextIO | None = None,
    force_terminal: bool | None = None,
) -> ProgressBar | None:
    """The suppression gate, then construction (None = silent downgrade:
    the command runs normally with no bar and no error).

    Suppressed when: the flag is off (default); ``-v``/``-vv`` progress is
    active (explicit progress lines win and keep rendering); a ``--json``
    output path (machine consumers share the channel — vacuous for today's
    import commands, load-bearing for the contract); or stderr is not a
    TTY (pipes and redirects get no ANSI). ``stream``/``force_terminal``
    are the test seam; production renders to ``sys.stderr``."""
    if not enabled or verbose > 0 or json_mode:
        return None
    console = _BarConsole(
        file=stream if stream is not None else sys.stderr,
        force_terminal=force_terminal,
    )
    if not console.is_terminal:
        return None
    return ProgressBar(command=command, console=console, determinate=determinate)
