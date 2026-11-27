"""The #62 live progress bar — the Progress Seam's rendering consumer
(GLOSSARY: Progress Bar).

The engine stays I/O-free (CODING-STANDARDS: pure core, bounded adapters
print); this module is the adapter that renders the engine's frozen
snapshots as a transient rich bar on STDERR. Opt-in (``--progress``), a
silent downgrade on suppression (not-a-TTY, ``-v``/``-vv`` active, or a
``--json`` path), and its stderr channel is guarded: the first
``BrokenPipeError`` closes it permanently (the #61 guard, applied to the
bar's write site). The bar is transient — cleared on ``finish`` — so the
stdout summary is the final word, and a dead pipe costs the bar, never
the run or its typed exit.

Throttle: the bar relies on rich's built-in ``refresh_per_second=10`` —
per-callback ``update`` calls are cheap state writes and the render loop
redraws at most 10x/second, so a decade-scale (millions-of-rows) run
never floods the terminal. Determinism is never faked: ``total`` is the
exact expected count (the GYB ``msg-db`` row count) or ``None``
(indeterminate — the Gmail ``resultSizeEstimate`` is known-slop and is
deliberately not used as a total).
"""

from __future__ import annotations

import sys
from typing import IO, Any, cast

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)


class _GuardedStream:
    """The bar's write site, guarded the #61 way: the first
    ``BrokenPipeError`` permanently closes the channel (no re-attempts, no
    spam, no traceback); any OTHER write error (an ENOSPC-ish ``OSError``
    on the fd) is a real defect and propagates fail-loud. Forwards the
    attributes rich's ``Console`` probes (``isatty``, ``encoding``,
    ``flush``). The ``closed`` flag is the single source of truth for "is
    the pipe dead" — the bar's ``update``/``finish`` consult it, and the
    background render thread's writes are no-ops once it is set."""

    def __init__(self, stream: Any) -> None:
        self._s = stream
        self.closed = False

    def write(self, s: str) -> int:
        if self.closed:
            return len(s)
        try:
            return self._s.write(s)
        except BrokenPipeError:
            self.closed = True
            return len(s)

    def flush(self) -> None:
        if self.closed:
            return
        try:
            self._s.flush()
        except BrokenPipeError:
            self.closed = True

    @property
    def encoding(self) -> str:
        return getattr(self._s, "encoding", "utf-8")

    def isatty(self) -> bool:
        # We only render when stderr is a TTY; tell rich it is one so the
        # ANSI bar renders even when pointed at a test double.
        return True

    def __getattr__(self, name: str) -> Any:
        return getattr(self._s, name)


class ImportBar:
    """A transient rich progress bar on stderr — the Progress Seam's
    rendering consumer. One task (the ``scanned`` bar) plus the run's
    counters in the task description. ``total`` is the exact expected row
    count or ``None`` (indeterminate). The bar is transient: ``finish``
    clears it, so the stdout summary is the final word. The stderr channel
    is guarded: the first ``BrokenPipeError`` closes it permanently (the
    #61 guard), and a dead pipe costs the bar, never the run."""

    def __init__(
        self,
        *,
        title: str,
        total: int | None,
        stream: Any | None = None,
    ) -> None:
        # Resolve the default at CALL time (not import time): the CLI's
        # suppression check reads sys.stderr.isatty() at call time, so the
        # bar must target the same object — an import-time default would
        # silently diverge from the check if stderr is ever swapped.
        self._guard = _GuardedStream(stream if stream is not None else sys.stderr)
        # The guard satisfies exactly what rich's Console probes of its
        # ``file`` (write/flush/encoding/isatty/closed) and forwards every
        # other attribute to the real stream via ``__getattr__`` — a
        # narrow, documented conformance, not a full ``IO[str]``
        # implementation (io.TextIOBase's closed-file machinery would
        # fight the "pipe dead → writes are no-ops" semantics).
        # The description TextColumn is the bar's only text channel — the
        # task title and the run's counters both ride it (rich drops the
        # default description column when custom columns are passed, so it
        # must be added explicitly). redirect_stdout/stderr are OFF: the
        # bar renders to its own guarded file and must never hijack the
        # CLI's stdout (the machine-parseable summary) or stderr (the -v
        # lines and the failure list) during the run.
        self._progress = Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=Console(file=cast(IO[str], self._guard), force_terminal=True),
            transient=True,
            redirect_stdout=False,
            redirect_stderr=False,
        )
        self._title = title
        self._progress.start()
        self._task = self._progress.add_task(title, total=total)

    @property
    def closed(self) -> bool:
        """True once the stderr pipe is dead (the guard has fired)."""
        return self._guard.closed

    def update(
        self,
        *,
        completed: int,
        written: int,
        skipped: int,
        failed: int,
        retried: int | None = None,
    ) -> None:
        """Advance the bar from one snapshot's counters. ``retried`` is
        ``None`` for runs with no retry loop (the GYB import) — a zero
        would be a fabricated counter, so the column is omitted."""
        if self._guard.closed:
            return
        # The description is the bar's only text channel: the title leads
        # (disambiguates a --also-sync-labels second pass), the counters
        # follow. ``retried`` is omitted when None (no retry loop).
        desc = f"{self._title}: written={written} skipped={skipped} failed={failed}"
        if retried is not None:
            desc += f" retried={retried}"
        self._progress.update(self._task, completed=completed, description=desc)

    def refresh(self) -> None:
        """Force an immediate render (bypassing the 10 fps throttle) — the
        test seam; a live run relies on the background render loop."""
        self._progress.refresh()

    def finish(self) -> None:
        """Stop the bar and clear its line (transient). ``finish`` is
        CLEANUP — the CLI calls it in a ``finally`` — so it must never
        mask the run's typed outcome: a dead pipe makes the final clear a
        no-op (the guard already swallowed the ``BrokenPipeError``), and a
        failing non-broken-pipe stderr (an ENOSPC-ish ``OSError``) swallows
        the final clear and marks the channel closed instead of raising over
        the run. A direct render (``refresh``) still fails loud — the
        fail-loud contract applies to the run's render path, not to cleanup."""
        try:
            self._progress.stop()
        except OSError:
            self._guard.closed = True
