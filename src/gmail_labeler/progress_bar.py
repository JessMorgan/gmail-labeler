"""Progress Bar (GLOSSARY): the rendering consumer of the Progress Seam.

Ticket #62. The engines (#61's Gmail pair, #62's GYB twin) stay I/O-free
and hand frozen count-snapshots to callbacks; ALL rendering lives here,
in the CLI adapter (CODING-STANDARDS: pure core, bounded adapters print).
This module imports nothing from the Gmail or store layers — it consumes
plain ints, so the snapshot types never cross into it and the displayable
retry merge stays the call site's single ``retried_total`` call.

Posture (free-axis decisions, recorded in the #62 commit):

- STDERR only, transient line: the bar erases itself when the run ends,
  leaving the stdout summary as the permanent record (and the failure
  list, which prints after the erase).
- Silent downgrade, never an error: off-TTY, on a --json output path, or
  whenever -v/-vv verbosity is active (explicit progress lines win) the
  factory returns a disabled renderer and the call site wires NO engine
  callback at all — the run is then byte-identical to the no-flag path.
- Throttle: one repaint per ``refresh_per_second`` at most, plus a forced
  repaint on every page/walk-edge fire; a throttled row fire paints nothing
  and formats nothing (the next repaint carries the latest cumulative
  snapshot). ``auto_refresh=False`` and ``redirect_*=False`` keep every
  write — and only the bar's writes — inside this object's guard: no Live
  refresh thread can raise outside it, and no stdio proxy ever exists.
- Never fake determinism: a bar with an exact total (GYB's msg-db count,
  same read snapshot as the stream) draws a real fraction; the Gmail
  import has no total across its seam (``resultSizeEstimate`` is a slop
  estimate and does not cross the seam at all), so its bar is
  indeterminate — spinner, elapsed time, and live counters.
- Callback discipline mirror of #61: the renderer must never raise. The
  first BrokenPipeError (``... --progress 2>pipe | head``) closes the
  rendering PERMANENTLY — no repeated attempts against a dead pipe, no
  spam, no traceback, the run continues to its typed outcome. Any OTHER
  write error is a real defect and propagates fail-loud (narrow guard,
  same as ``make_guarded_emit``); the command's ``finally`` close is the
  one guarded-everything path, because terminal cleanup must never mask
  the error that is already unwinding.
"""

from __future__ import annotations

import contextlib
import errno
import os
import time
from typing import Protocol

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
)


class StderrConsole(Console):
    """Console with rich's SystemExit-on-EPIPE replaced by a re-raise.
    Default rich swallows the writer's BrokenPipeError deep inside
    ``_check_buffer`` and exits the process (SystemExit(1)) — that would
    outrun the bar's guard and break the #61 contract the bar inherits
    (EPIPE costs the rendering, never the run or its typed exit). Raising
    here lets the adapter's BrokenPipe guard close the channel and the run
    continue. Any other write error was never rich's to catch and
    propagates untouched. Lives beside the guard it feeds; the CLI seam
    (``cli._progress_console``) builds this class over stderr, and tests
    build it over capture streams."""

    def on_broken_pipe(self) -> None:
        raise BrokenPipeError(errno.EPIPE, os.strerror(errno.EPIPE))


class ProgressRenderer(Protocol):
    """What the CLI call sites may assume of a bar: push plain-int counts
    (``total`` exact-or-None, ``retried`` optional, ``force`` = page-edge
    repaint), then ``close()`` exactly once. ``enabled`` False means the
    silent downgrade fired: every method is a no-op and the call site
    must wire no engine callback."""

    @property
    def enabled(self) -> bool: ...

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
        force: bool = False,
    ) -> None: ...

    def close(self) -> None: ...


class _DisabledRenderer:
    """The silent downgrade as a value: constructed when the bar must not
    render, so call sites keep one code path."""

    enabled = False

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
        force: bool = False,
    ) -> None:
        return None

    def close(self) -> None:
        return None


class _Bar:
    """One transient rich line on the injected console. Writes happen only
    inside update()/close(), both funneled through the BrokenPipe guard;
    with ``auto_refresh=False`` there is no background repaint."""

    enabled = True

    def __init__(
        self,
        command: str,
        console: Console,
        refresh_per_second: float,
    ) -> None:
        self._command = command
        self._interval = 1.0 / max(refresh_per_second, 0.1)
        self._last_render = 0.0
        self._closed = False
        self._painted = False  # a frame reached the pipe: close must erase it
        self._task: TaskID | None = None
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold]{task.fields[cmd]}[/bold]"),
            BarColumn(bar_width=None),
            TextColumn("{task.fields[done]}"),
            TextColumn("{task.fields[counts]}"),
            TimeElapsedColumn(),
            console=console,
            transient=True,
            auto_refresh=False,
            # review MINOR: rich's Live defaults proxy sys.stdout/sys.stderr
            # for the bar's lifetime — that would route any mid-run stdout
            # write to stderr (breaking contract #2 structurally, not just
            # by convention) and leak the proxies past a mid-run EPIPE.
            # The bar writes ONLY through its injected console.
            redirect_stdout=False,
            redirect_stderr=False,
            refresh_per_second=refresh_per_second,
        )

    # -- internals --------------------------------------------------------

    def _counts(
        self,
        written: int,
        skipped_present: int,
        skipped_draft_chat: int,
        failed: int,
        retried: int | None,
    ) -> str:
        parts = [
            f"written {written}",
            f"present {skipped_present}",
            f"draft/chat {skipped_draft_chat}",
            f"failed {failed}",
        ]
        if retried is not None:
            parts.append(f"retried {retried}")
        return " · ".join(parts)

    def _paint(
        self,
        *,
        scanned: int,
        counts: str,
        done: str,
        total: int | None,
    ) -> None:
        if self._task is None:
            self._progress.start()
            self._task = self._progress.add_task(
                self._command,
                total=total,
                cmd=self._command,
                done=done,
                counts=counts,
            )
        elif total is not None:
            # determinate: the fraction is real (exact total), and the
            # fill tracks scanned rows, not written ones — progress is
            # work done, not work kept
            self._progress.update(
                self._task,
                total=total,
                completed=scanned,
                cmd=self._command,
                done=done,
                counts=counts,
            )
        else:
            self._progress.update(
                self._task, cmd=self._command, done=done, counts=counts
            )
        # every _paint repaints: the throttle gate lives in update(), so
        # a non-forced fire that reaches here has already earned its slot
        # (review NIT: string work happens only on a real repaint)
        self._progress.refresh()
        self._last_render = time.monotonic()
        self._painted = True  # a frame reached the pipe: close must erase it

    def _die(self) -> None:
        """First EPIPE closes the rendering permanently (#61's guard
        semantics). NO further writes, not even the erase: against a dead
        pipe cleanup is pointless (the consumer is gone) and a retry is
        exactly the spam the #61 guard forbids. With ``auto_refresh=False``
        there is no refresh thread to stop."""
        self._closed = True
        self._task = None

    # -- ProgressRenderer surface ------------------------------------------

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
        force: bool = False,
    ) -> None:
        if self._closed:
            return
        if (
            self._task is not None
            and not force
            and time.monotonic() - self._last_render < self._interval
        ):
            # throttled fire: nothing is painted and nothing is formatted —
            # the next repaint carries the latest cumulative snapshot
            # anyway (review NIT: the hot row path costs one clock read)
            return
        counts = self._counts(
            written, skipped_present, skipped_draft_chat, failed, retried
        )
        done = f"{scanned}/{total}" if total is not None else str(scanned)
        try:
            self._paint(scanned=scanned, counts=counts, done=done, total=total)
        except BrokenPipeError:
            self._die()

    def close(self) -> None:
        if self._closed:
            return
        if self._painted:
            # erase only a line that actually reached the pipe; a paint that
            # died mid-write leaves nothing visible to clean up
            with contextlib.suppress(Exception):  # cleanup must not mask an
                self._progress.stop()  # unwinding error (fail-loud preserved)
        self._closed = True
        self._task = None


def make_progress_renderer(
    *,
    command: str,
    tty: bool,
    console: Console,
    json_mode: bool = False,
    refresh_per_second: float = 4.0,
) -> ProgressRenderer:
    """The suppression gate, in one home (contract #62): a non-TTY stderr
    or a --json output path yields the disabled renderer — the command
    runs normally, no bar, no error. Verbosity is the CALL SITE's half of
    the gate (only import-gmail has -v/-vv, and it wires no callback when
    verbose, so the explicit lines always win). ANTICIPATORY, stated
    plainly: neither acquisition command has a --json output path today
    (only analyze does, and it is not a long-running engine consumer), so
    the json_mode branch can only fire for a future JSON-capable command
    — it is unit-pinned directly (test_progress_bar_factory) rather than
    through a CLI path that does not exist."""
    if json_mode or not tty:
        return _DisabledRenderer()
    return _Bar(command, console, refresh_per_second)
