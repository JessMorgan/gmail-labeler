"""Rich live progress bar — ticket #62.

One rendering consumer of the Progress Seam (GLOSSARY: Progress Seam), kept
OUT of the engine: engines stay I/O-free and hand frozen count-snapshots to
callbacks; this module owns ALL rendering (stderr ONLY — stdout stays
byte-identical). Renders while the run is in flight, transiently: the bar
is gone before the post-run summary line prints, so a bar run is
indistinguishable from a non-bar run once the summary lands.

Contract inherited from the #61 seam: callbacks handed to the engine must
NEVER raise to the engine. Any BrokenPipeError (a dead stderr pipe, e.g.
``dataset import-gmail --progress | head``) permanently closes the
rendering channel — the first failure decides; nothing retries a dead pipe.
Any OTHER error is a real defect and propagates fail-loud.
"""

from __future__ import annotations

import contextlib
import sys
import time
from collections.abc import Callable
from typing import IO, cast

from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn

# Refresh throttle — the bar paints at most ~this often (the render is what
# costs); updates between paints only touch the task state, so the bar stays
# smooth without paying a repaint per row. 0.1 s ≈ 10 paints/s, below the
# 12.5/s auto-refresh cadence this class configures (itself inert — the bar
# refreshes only when the adapter asks, never on a thread).
_REFRESH_THROTTLE_S = 0.1


class _QuietConsole(Console):
    """Console whose broken-pipe handler never exits the process.

    Rich's default ``on_broken_pipe`` runs
    ``os.dup2(os.devnull, sys.stdout.fileno())`` and raises
    ``SystemExit(1)`` — a catastrophic failure mode for an opt-in,
    decorative stderr bar (a closed pipe would exit the process with a
    wrong exit code AND clobber stdout). Silent no-op instead:
    the bar simply stops painting. stdout is never touched.
    """

    def on_broken_pipe(self) -> None:
        self.quiet = True


class _GuardedStream:
    """A wrapper around the stderr channel that remembers the first failure.

    Every write/flush is attempted exactly once; on a BrokenPipeError the
    channel is marked dead and stays dead — subsequent calls no-op the same
    way (nothing retries a dead pipe). Any OTHER OSError propagates fail-
    loud, matching the #61 narrow-guard discipline: a real stderr fault is
    not safe to swallow behind a decorative feature.
    """

    def __init__(self, stream: IO[str]) -> None:
        self._stream = stream
        self.dead = False

    def write(self, s: str) -> int:
        if self.dead:
            return len(s)
        try:
            return self._stream.write(s)
        except BrokenPipeError:
            self.dead = True
            return len(s)

    def flush(self) -> None:
        if self.dead:
            return
        try:
            self._stream.flush()
        except BrokenPipeError:
            self.dead = True

    def isatty(self) -> bool:
        isatty = getattr(self._stream, "isatty", None)
        return bool(isatty()) if callable(isatty) else False

    def __getattr__(self, name: str):
        if name == "_stream":  # recursion guard (copy/pickle path)
            raise AttributeError(name)
        return getattr(self._stream, name)


class LiveProgressBar:
    """STDERR-only rich live bar; owns the ``Progress`` lifecycle.

    Rendering-only: it takes plain display values computed by the caller
    (the adapter), never engine stats or frozen snapshots — this is the
    "adapter owns rendering" seam with the bar as the renderer. ``total``
    starts unknown (empty at construction): the bar renders indeterminate
    and becomes determinate on the first update that carries a total — the
    Gmail seam never carries one (an estimate does not exist for it, and the
    seam hands counts only), so the bar keeps its indeterminate posture
    forever; the GYB seam's exact msg-db count arrives with each snapshot.
    """

    def __init__(
        self,
        *,
        title: str,
        total: int | None = None,
        stream: IO[str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._stream = stream if stream is not None else sys.stderr
        self._guarded = _GuardedStream(self._stream)
        self._title = title
        self._total = total
        self._clock = clock
        # the wrapper speaks the stream contract (write/flush/isatty +
        # delegated attribute access) — cast at the boundary, assert honest
        self._console = _QuietConsole(
            file=cast(IO[str], self._guarded), legacy_windows=False
        )
        self._progress = Progress(
            TextColumn("[b]{task.description}"),
            BarColumn(),
            TextColumn("{task.fields[summary]}"),
            transient=True,  # gone before the post-run summary
            console=self._console,
            auto_refresh=False,  # all refresh runs on the main thread
            redirect_stdout=False,  # stdout stays a machine-parseable contract
            redirect_stderr=False,  # nothing implicit on the err stream
            refresh_per_second=12.5,  # inert with auto_refresh=False
        )
        self._task_id = None
        self._closed = False
        self._last_refresh = 0.0

    def start(self) -> None:
        """Open the bar; a dead pipe closes it permanently (silent downgrade)."""
        if self._closed or self._guarded.dead:
            return
        self._progress.start()
        self._task_id = self._progress.add_task(
            self._title, total=self._total, completed=0, summary=""
        )
        if self._guarded.dead:
            # the channel died during the initial paint — decide now
            self._closed = True
            self._task_id = None
            return
        self._last_refresh = self._clock()

    def update(self, *, completed: int | None, total: int | None, summary: str) -> None:
        """Set the task's display values and paint, at most every ~0.1 s."""
        if self._closed or self._task_id is None:
            return
        if self._guarded.dead:
            self._closed = True
            self._task_id = None
            return
        self._progress.update(
            self._task_id,
            completed=completed,
            total=total,
            summary=summary,
        )
        now = self._clock()
        if now - self._last_refresh >= _REFRESH_THROTTLE_S:
            self._progress.refresh()
            self._last_refresh = now
        if self._guarded.dead:
            self._closed = True
            self._task_id = None

    def close(self) -> None:
        """Stop the bar permanently. NEVER propagates a BrokenPipeError
        (the first dead-pipe failure already decided the outcome); any
        OTHER error from the rendering path propagates fail-loud."""
        if self._closed:
            return
        self._closed = True
        self._task_id = None
        with contextlib.suppress(BrokenPipeError):
            self._progress.stop()
