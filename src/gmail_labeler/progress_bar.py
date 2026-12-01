"""The opt-in STDERR live progress bar (GLOSSARY: Progress Bar) — ticket #62.

The Progress Seam's rendering consumer: the Acquisition Engines stay
I/O-free and hand frozen count-snapshots to callbacks (ticket #61);
ALL rendering lives here, in this adapter, and flows through the
caller's guarded writer (the #61 dead-pipe semantics: the first
BrokenPipeError closes the channel permanently, any other write error
propagates fail-loud — the bar itself never swallows or retries).

Free-axis decisions (ticket #62; recorded in CHANGELOG):

- ONE transient line, overwritten in place (``\\r`` + space padding),
  a single-line layout per command — the bar is a glance, the stdout
  summary is the machine contract. No background refresh thread: the
  synchronous, callback-driven render is what makes the #61-style
  guard ("close permanently on the first BrokenPipeError") reproducible
  — a threaded renderer would raise on a dead pipe outside the
  adapter's guard and break the typed exit.
- Refresh throttled to >= 100 ms between redraws (the clock is
  injectable; the first tick renders immediately, finish() forces the
  last) so a per-row callback (GYB: one on_row per backup row) cannot
  make the TTY redraw per row.
- Determinate only when the total is EXACT: the GYB msg-db row count
  (one read-only COUNT(*), done by the caller so the engine stays
  I/O-free). The Gmail side is indeterminate on purpose —
  resultSizeEstimate is a slop estimate and never rides the bar (never
  fake determinism): no bar glyph, no percent, counters only.
- The final state is rendered once more at finish() and left as a
  permanent line (newline) on stderr; an aborted run shows its partial
  fraction, never a fake 100%.

Counts only (ints), message ids ride the callbacks' separate
arguments — invariant #5: no bodies or subjects cross the seam or the
bar.
"""

from __future__ import annotations

import time
from collections.abc import Callable

_BAR_WIDTH = 20


def _glyphs_for(encoding: str | None) -> tuple[str, str]:
    """The (fill, empty) glyph pair for the TARGET stream's encoding:
    the bar renders only on a TTY stderr, but a non-UTF-8 locale
    (e.g. C/POSIX → encoding "ascii", errors=backslashreplace) would
    render literal ``\\u2588`` escapes — an ASCII pair keeps the bar
    legible there. A None encoding (detached streams) is unknown, so
    the block pair is kept (the pre-fallback behavior)."""
    if encoding is not None:
        try:
            "█░".encode(encoding, errors="strict")
            return "█", "░"
        except (UnicodeEncodeError, LookupError):
            return "#", "-"
    return "█", "░"


class LiveBar:
    """A single-line live progress bar rendered through a guarded writer.

    The bar owns no I/O and no clock of the run: it counts what the
    caller's callbacks hand it (``tick(**counts)``) and formats one
    line; the ``writer`` (the CLI adapter's guarded stderr raw channel,
    #61 semantics) does the writing, and the ``clock`` (injectable;
    defaults to ``time.monotonic``) drives the refresh throttle. The
    ``encoding`` (the target stream's encoding; the CLI passes
    ``sys.stderr.encoding``) selects the glyph pair so the bar is never
    garbled on a non-UTF-8 TTY. A raising writer is NOT caught here
    (fail-loud — see module docstring).
    """

    def __init__(
        self,
        writer: Callable[[str], None],
        *,
        title: str,
        fields: tuple[str, ...],
        progress_field: str = "scanned",
        total: int | None = None,
        clock: Callable[[], float] | None = None,
        min_interval: float = 0.1,
        encoding: str | None = None,
    ) -> None:
        self._writer = writer
        self._title = title
        self._fields = fields
        self._progress_field = progress_field
        self._total = total if (total is not None and total > 0) else None
        self._clock = clock if clock is not None else time.monotonic
        self._min_interval = min_interval
        self._counts: dict[str, int] = {name: 0 for name in fields}
        self._last: float | None = None
        self._visible_width = 0
        self._fill, self._empty = _glyphs_for(encoding)

    def tick(self, **counts: int) -> None:
        """Merge fresh counts and redraw if the throttle allows.

        The first tick renders immediately (``_last`` is None); a tick
        within ``min_interval`` of the previous render is counted but
        not drawn (the next due tick or finish() carries it forward).
        """
        self._counts.update(counts)
        now = self._clock()
        if self._last is not None and now - self._last < self._min_interval:
            return
        self._write_line()
        self._last = now

    def finish(self) -> None:
        """The post-run summary: one forced final render (throttle
        bypassed) leaves the last state as a permanent line — an
        aborted run shows its partial fraction, never a fake 100%; the
        machine contract stays the stdout summary."""
        self._write_line()
        self._writer("\n")

    def _write_line(self) -> None:
        line = self._line()
        # pad up to the previous visible width so a shorter line never
        # leaves stale characters behind (the bar is overwritten in
        # place, no log trail)
        padding = " " * (self._visible_width - len(line))
        self._writer("\r" + line + padding)
        self._visible_width = max(self._visible_width, len(line))

    def _line(self) -> str:
        parts = [self._title]
        if self._total is not None:
            done = self._counts.get(self._progress_field, 0)
            # clamp: a backup writer racing the count query can make
            # scanned outpace the (lower) total — display caps at 100%
            filled = min(_BAR_WIDTH, _BAR_WIDTH * done // self._total)
            # the percent is derived FROM the glyph (one slot = 5%), so
            # the bar and the number can never disagree (round(100·d/t)
            # vs floor(20·d/t) could drift by ~1 slot)
            pct = min(100, filled * 5)
            glyph = f"[{self._fill * filled}{self._empty * (_BAR_WIDTH - filled)}]"
            parts.append(glyph)
            parts.append(f"{pct}%")
            parts.append(f"{done}/{self._total}")
        parts.extend(f"{name}={self._counts[name]}" for name in self._fields)
        return "  ".join(parts)
