"""Progress Bar (GLOSSARY: Progress Bar) — the rich live-rendering consumer
of the Progress Seam (ticket #62; the seam itself landed in #61).

The engines stay I/O-free (CODING-STANDARDS: pure counts out, adapters
print): everything this module writes goes to the caller's stderr, and
everything it displays arrives through a seam callback — never a re-read of
engine state, never a hand-rolled counter merge (the Gmail retry total is
merged by the call site through ``ProgressSnapshot.retried_total``, the ONE
merge home; this module only receives the merged number).

Posture (the #62 free axes, decided):

* TRANSIENT. The bar lives only while the run lives: ``close()`` erases it,
  so the command's own stdout summary stays the single durable record and a
  redirected stderr keeps only the failure report. A permanent bar line
  would be a second, worse copy of that summary.
* SUPPRESSED INTO A SILENT DOWNGRADE (the command runs normally, no bar, no
  error) whenever the flag is off, STDERR is not a TTY, ``-v``/``-vv``
  verbosity is active (explicit progress lines win), or a ``--json`` output
  path is taken. ``make_import_bar`` is the ONE home of that rule.
* THROTTLED. Row-level events re-render at most every ``refresh_interval``
  seconds (default 0.1 s = 10 Hz: a decade-scale mailbox streams 10^5+ rows
  and a stderr write per row would make the renderer the bottleneck);
  snapshot fires always render — they are the authoritative resync.
* NEVER FAKE DETERMINISM. The bar turns determinate (percent, time-remaining)
  only where an engine hands it an exact total: the GYB index count, read
  inside the same read transaction. The Gmail Import seam carries no total —
  and ``resultSizeEstimate`` is a documented rough estimate — so that bar
  pulses between its page snapshots with a ``?/`` total instead of lying.
* EPIPE-CLOSED, permanently, on the first BrokenPipeError (the #61
  ``make_guarded_emit`` precedent, same narrowness): a dead stderr pipe
  costs the bar, never the run or its typed exit; any other write error is a
  real defect and propagates fail-loud. The engine contract says callbacks
  must not raise — this class discharges that duty for its call sites.
"""

from __future__ import annotations

import sys
import time
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

# rich.CONSOLE stays a module-level import (GuardedConsole subclasses it,
# so it cannot defer further); rich.PROGRESS — the half this module adds on
# top of what a typer CLI already carries — is deferred into
# ImportBar.__init__ so no command pays for the bar it did not ask for
# (#62 review: the seam module must not tax the flag-off path; the cli
# module's own import of progress_bar is likewise lazy, in the two command
# bodies).
from rich.console import Console

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import TextIO

    from rich.progress import TaskID

# 10 Hz: above this the human eye sees blur, below it a stalled run looks
# dead. The value is the adapter's own pacing policy, not a seam contract.
DEFAULT_REFRESH_INTERVAL = 0.1


class GuardedConsole(Console):
    """stderr Console with the EPIPE posture this package needs.

    rich's default ``on_broken_pipe`` is a Textual app's posture: dup
    /dev/null over STDOUT and ``SystemExit(1)`` — wrong here twice over
    (the run must survive its stderr dying, and stdout is the
    machine-parseable contract). This subclass re-raises the original
    BrokenPipeError to the caller, which for ``ImportBar`` means straight
    into ``_guarded``: the bar closes permanently, the run continues to its
    typed outcome (#61 posture, rich-shaped channel)."""

    def on_broken_pipe(self) -> None:
        raise  # bare: re-raises the original BrokenPipeError in flight


def make_stderr_console(stream: TextIO, **kwargs: Any) -> Console:
    """The Console factory for bars: tests pass width/force_terminal/no_color
    through it; production passes only the stream."""
    return GuardedConsole(file=stream, **kwargs)


class CountSnapshot(Protocol):
    """The display fields every seam snapshot carries. Both seam value
    objects satisfy it structurally (``ProgressSnapshot`` from #61,
    ``GybProgressSnapshot`` from #62); an engine-side rename breaks pyright
    here, not a KeyError mid-render. Read-only properties: the snapshots are
    frozen dataclasses, and a writable protocol member would (correctly) be
    refused by pyright. ``total`` is deliberately NOT part of this protocol:
    it is the GYB snapshot's extra field, tested via the
    ``DeterminateSnapshot`` sub-protocol below, and the reason one bar may
    show a percentage while the other must not."""

    @property
    def scanned(self) -> int: ...

    @property
    def written(self) -> int: ...

    @property
    def skipped_present(self) -> int: ...

    @property
    def skipped_draft_chat(self) -> int: ...

    @property
    def failed_count(self) -> int: ...


@runtime_checkable
class DeterminateSnapshot(CountSnapshot, Protocol):
    """A CountSnapshot that also carries the exact ``total`` (the GYB twin
    only). A sub-protocol rather than an optional member of CountSnapshot:
    ``isinstance`` is the typed existence test, so renaming
    ``GybProgressSnapshot.total`` breaks pyright AND the runtime check —
    the bar degrades to indeterminate only for a snapshot that genuinely
    has no total, never for a renamed one."""

    @property
    def total(self) -> int: ...


class ImportBar:
    """One transient stderr bar for one import run.

    Construction has no I/O and takes no stderr (the deferred
    ``rich.progress`` import costs ~4 ms on first construction); the
    stderr line is taken at
    ``start()`` and given back at ``close()`` (idempotent, safe before
    start). ``console`` MUST come from ``make_stderr_console`` (or otherwise
    re-raise BrokenPipeError): rich's default Console swallows EPIPE into a
    stdout-hijacking SystemExit the bar's guard could never see.
    ``determinate`` selects the column set up front: True adds the
    percent and time-remaining columns the GYB seam can feed (its total is
    exact); False keeps the Gmail Import bar honestly indeterminate.
    ``show_retried`` adds the retry counter (the Gmail seam's — GYB retries
    nothing). ``clock`` is injectable so the throttle is testable without
    sleeping."""

    def __init__(
        self,
        *,
        label: str,
        console: Console,
        determinate: bool = False,
        show_retried: bool = False,
        clock: Callable[[], float] = time.monotonic,
        refresh_interval: float = DEFAULT_REFRESH_INTERVAL,
    ) -> None:
        from rich.progress import (
            BarColumn,
            MofNCompleteColumn,
            Progress,
            TaskProgressColumn,
            TextColumn,
            TimeElapsedColumn,
            TimeRemainingColumn,
        )

        self._label = label
        self._clock = clock
        self._interval = refresh_interval
        self._determinate = determinate
        self._closed = False
        self._started = False
        self._last_render = float("-inf")
        self._task: TaskID | None = None
        # Display state: the latest authoritative values (snapshot-fed), with
        # ONLY `scanned` ever advanced by row ticks — every other counter
        # waits for its snapshot, and each snapshot resets the tick so row
        # events can never drift the display.
        self._total: int | None = None
        self._scanned = 0
        self._written = 0
        self._present = 0
        self._draft_chat = 0
        self._failed = 0
        self._retried = 0
        counters = (
            "written={task.fields[written]} present={task.fields[present]} "
            "draft_chat={task.fields[draft_chat]} failed={task.fields[failed]}"
        )
        if show_retried:
            counters += " retried={task.fields[retried]}"
        columns = [
            TextColumn(label, markup=False),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn(counters, markup=False),
        ]
        if determinate:
            columns.append(TaskProgressColumn())
        columns.append(TimeElapsedColumn())
        if determinate:
            columns.append(TimeRemainingColumn())
        # auto_refresh=False is load-bearing, not cosmetic: all rendering
        # happens synchronously inside the callbacks, so the EPIPE guard
        # below actually sees the write failures (a rich-owned refresh
        # thread would die on the pipe off-thread, unguardable).
        self._progress = Progress(
            *columns, console=console, auto_refresh=False, transient=True
        )

    @property
    def closed(self) -> bool:
        return self._closed

    def start(self) -> None:
        """Take over the stderr line, rendering whatever state is already
        known. A pipe that is already dead closes the bar instead of raising
        (the run proceeds to its typed outcome)."""
        if self._closed:
            return
        # dict[str, Any] (not the str-typed _fields()): pyright flags an
        # unpacked dict[str, str] as a possible str for add_task's bool
        # params; Any kwargs are the honest shape for rich's **fields
        start_kwargs: dict[str, Any] = {
            "total": self._total,
            "completed": self._scanned,
            **self._fields(),
        }
        self._task = self._progress.add_task(self._label, **start_kwargs)
        # the start frame is the throttle baseline: a row event landing in
        # the same instant must not double-render
        self._last_render = self._clock()
        if self._guarded(self._progress.start):
            self._started = True

    def update_snapshot(
        self, snap: CountSnapshot, *, retried: int | None = None
    ) -> None:
        """Consume one fresh seam snapshot: the authoritative resync of
        every counter (``retried`` is the call site's merged value —
        ``ProgressSnapshot.retried_total`` output, never a raw loop field).
        A ``total`` field on the snapshot (GYB) turns the bar determinate
        from here on. Always renders."""
        if self._closed:
            return
        self._scanned = snap.scanned
        self._written = snap.written
        self._present = snap.skipped_present
        self._draft_chat = snap.skipped_draft_chat
        self._failed = snap.failed_count
        if retried is not None:
            self._retried = retried
        if self._determinate and isinstance(snap, DeterminateSnapshot):
            # BOTH gates: the constructor flag makes "never fake
            # determinism" structural — a Gmail snapshot that someday
            # grows a total field still cannot flip an indeterminate bar
            total = snap.total
            if total >= 0 and total != self._total:
                self._total = total
        self._render(force=True)

    def tick(self) -> None:
        """One scanned row happened (GYB ``on_row``): advance ONLY the
        scanned display by one — every other counter waits for its
        snapshot — and re-render within the throttle."""
        if self._closed:
            return
        self._scanned += 1
        self._render(force=False)

    def beat(self) -> None:
        """One Gmail stub finished (``on_message``): no new values (the
        Gmail seam's counters are page-scoped by #61), but re-render within
        the throttle so the elapsed column and the pulse keep proving the
        run is alive between page snapshots."""
        if self._closed:
            return
        self._render(force=False)

    def close(self) -> None:
        """Stop the live display (erasing the transient line) and seal the
        bar. Idempotent; safe before ``start()``; never raises on EPIPE."""
        if self._closed:
            return
        if self._started:
            self._guarded(self._progress.stop)
        self._closed = True

    def _guarded(self, action: Callable[[], None]) -> bool:
        """Run one rich action; the first BrokenPipeError closes the bar
        permanently and reports failure. Any other exception propagates
        fail-loud (#61's narrow-guard contract: a full disk is a defect,
        not operator blindness)."""
        try:
            action()
        except BrokenPipeError:
            self._closed = True
            return False
        return True

    def _fields(self) -> dict[str, str]:
        return {
            "written": f"{self._written:,}",
            "present": f"{self._present:,}",
            "draft_chat": f"{self._draft_chat:,}",
            "failed": f"{self._failed:,}",
            "retried": f"{self._retried:,}",
        }

    def _render(self, *, force: bool) -> None:
        task = self._task
        if self._closed or task is None:
            return
        now = self._clock()
        if not force and now - self._last_render < self._interval:
            return
        self._last_render = now
        fields: dict[str, Any] = {"completed": self._scanned, **self._fields()}
        if self._total is not None:
            fields["total"] = self._total

        def draw() -> None:
            self._progress.update(task, refresh=False, **fields)
            self._progress.refresh()

        self._guarded(draw)


def make_import_bar(
    *,
    flag: bool,
    label: str,
    stream: TextIO | None = None,
    verbose: int = 0,
    json_output: bool = False,
    determinate: bool = False,
    show_retried: bool = False,
    console: Console | None = None,
    clock: Callable[[], float] = time.monotonic,
    refresh_interval: float = DEFAULT_REFRESH_INTERVAL,
) -> ImportBar | None:
    """The ONE suppression home (ticket #62 contract): return a bar only
    when the operator opted in AND the surface can honestly carry one.
    Every rejection is a SILENT downgrade — the caller just receives None
    and the command runs byte-identically to the no-flag case:

    * ``flag`` off — opt-in, default off, CLI-only (no config key);
    * ``json_output`` — a machine-readable stdout path keeps STDERR clean
      (neither import has a ``--json`` flag today; the parameter keeps the
      rule in one home for the day one lands);
    * ``verbose > 0`` — explicit ``-v``/``-vv`` progress lines win over the
      bar and keep rendering;
    * STDERR is not a TTY — a live bar redraws by cursor movement; through
      a pipe or redirect that is ANSI spam, not progress.
    """
    if not flag or json_output or verbose > 0:
        return None
    if stream is None:
        stream = sys.stderr
    if stream is None:
        # stripped-stdio embedding (pythonw-class): nothing to render onto
        return None
    try:
        is_tty = stream.isatty()
    except (AttributeError, ValueError, OSError):  # closed/odd streams: not a TTY
        is_tty = False
    if not is_tty:
        return None
    return ImportBar(
        label=label,
        console=console if console is not None else make_stderr_console(stream),
        determinate=determinate,
        show_retried=show_retried,
        clock=clock,
        refresh_interval=refresh_interval,
    )
