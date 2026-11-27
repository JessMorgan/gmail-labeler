"""Rich live progress bar — the Progress Seam's rendering consumer (#62).

The acquisition engines hand frozen snapshots to optional callbacks — the
seam is I/O-free and counts-only (#61); this module is the one home of the
rendering: a live, transient, single-task, stderr-only bar driven by the
same throttled elapsed-time cadence on every tick. ``--progress`` is
opt-in and stdout stays byte-identical to the default run (the summary
line remains the machine-parseable final record); the bar never writes
to stdout.

QUIET — callers that cannot show a bar leave the bar unconstructed
entirely (the CLI never builds one); the ``quiet`` flag exists for
embedders and tests. The engine is never told the bar exists; the bar
is a pure rendering of the same accounting, on the same scale.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TextIO

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
)


class _BarConsole(Console):
    """A console that never kills the process on a dead pipe.

    Rich's default on_broken_pipe redirects stdout to devnull and raises
    SystemExit(1) — the WRONG posture for a quiet rendering consumer: the
    bar must fail silently on stderr-death and let the import finish. The
    CLI adapter closes its channel permanently via its own closed flag
    (#61); this keeps rich from exiting out from under it."""

    def on_broken_pipe(self) -> None:
        self.quiet = True


class ProgressBar:
    """Transient live bar over one stderr stream.

    One task per run. Rendering is throttled by an elapsed-time gate
    (``min_interval``, default 0.1 s — comfortable for a row-per-millisecond
    stream like GYB's scan) rather than by a thread, so the bar is
    deterministic under tests and dependency-free of wall-clock jitter.
    ``total`` is None — deterministic for Gmail (the seam offers no total,
    and resultSizeEstimate is a known-slop estimate we never fake); the
    GYB snapshot's exact msg-db row count is handed to :meth:`update`
    instead and renders a determinate bar.

    Lifecycle: :meth:`start` enters the live display, :meth:`update`
    re-renders at most ``min_interval`` apart, :meth:`close` erases the
    display. A dead stderr channel closes the bar PERMANENTLY (the #61
    guarded-channel posture, mirroring make_guarded_emit: the first
    failure decides — no re-attempts against a dead pipe, no spam, never
    a crashed import). In production rich itself swallows the pipe error
    (``_BarConsole.on_broken_pipe`` flips the console quiet and progress
    stops rendering, never a raise); the ``except BrokenPipeError``
    handlers are defensive for console implementations that let the error
    propagate — the permanent-close posture holds either way. Any other
    write error propagates (real defect, fail-loud).
    """

    def __init__(
        self,
        *,
        quiet: bool = False,
        file: TextIO,
        title: str,
        now: Callable[[], float] | None = None,
        min_interval: float = 0.1,
        cols: int | None = None,
    ) -> None:
        self._quiet = quiet
        self._closed = False
        self._file = file
        self._title = title
        self._now = now or time.monotonic
        self._min_interval = min_interval
        self._console: Console | None = None
        self._progress: Progress | None = None
        self._task_id = None
        self._last_render: float | None = None
        if not quiet:
            self._console = _BarConsole(file=file, width=cols)

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        """Enter the live display (renders one initial frame)."""
        if self._quiet or self._closed:
            return
        self._progress = Progress(
            BarColumn(style="grey23", complete_style="bright_green"),
            MofNCompleteColumn(),
            TextColumn("{task.description}"),
            TimeElapsedColumn(),
            console=self._console,
            transient=True,
            auto_refresh=False,
            redirect_stdout=False,
            redirect_stderr=False,
        )
        try:
            self._progress.__enter__()
        except BrokenPipeError:  # defensive — _BarConsole swallows in prod
            # dead pipe before the first frame: the bar never opens; the
            # run continues silently (#61 discipline)
            self._progress = None
            self._closed = True
            return
        self._task_id = self._progress.add_task(self._title, total=None)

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
        """Re-render at most once per min_interval (the first tick renders)."""
        if (
            self._quiet
            or self._closed
            or self._progress is None
            or self._task_id is None
        ):
            return
        at = self._now()
        if (
            self._last_render is not None
            and at - self._last_render < self._min_interval
        ):
            return
        self._last_render = at
        description = (
            f"{self._title} scanned={scanned} written={written} "
            f"skipped_present={skipped_present} "
            f"skipped_draft_chat={skipped_draft_chat} failed={failed}"
        )
        if retried is not None:
            description += f" retried={retried}"
        try:
            self._progress.update(
                self._task_id,
                completed=scanned,
                total=total,
                description=description,
            )
            self._progress.refresh()
        except BrokenPipeError:  # defensive — _BarConsole swallows in prod
            self._closed = True

    def close(self) -> None:
        """Erase the display and detach the progress session."""
        if self._quiet or self._closed or self._progress is None:
            return
        try:
            self._progress.__exit__(None, None, None)
        except BrokenPipeError:  # defensive — _BarConsole swallows in prod
            self._closed = True
        finally:
            self._progress = None
            self._task_id = None

    def __repr__(self) -> str:  # never rendered into logs
        return f"ProgressBar(quiet={self._quiet}, closed={self._closed})"
