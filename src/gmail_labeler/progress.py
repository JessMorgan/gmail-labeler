"""The #62 progress bar: the Progress Seam's rendering consumer (GLOSSARY).

The engine stays I/O-free (it hands frozen count-snapshots to callbacks);
this module owns ALL bar rendering — stderr only, never stdout (the stdout
summary is a machine-parseable contract at every level, #61). The CLI
adapter gates the bar (stderr-is-a-TTY, verbosity, --json) and the bar
closes its stderr channel permanently on the first BrokenPipeError — the
#61 guard semantics: a dead pipe costs the bar, never the run or its typed
exit. Counts only: message ids ride the row callback's separate argument,
never the bar (invariant #5).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Literal

# Per-row outcome vocabulary (shared): the bar speaks ONE vocabulary across
# both ingest layers — the Gmail import's ImportOutcome and the GYB import's
# GybRowOutcome are the same four values, so a typo in a callback becomes a
# type error instead of a silently skewed counter (review NIT).
# Keep in sync with ImportOutcome (gmail_import) and GybRowOutcome
# (gyb_import): the renderer deliberately does NOT import the engines (the
# engine->renderer direction is the one that must stay clean), so this is a
# deliberate third copy — a value added to one side must be added to all
# three (review NIT).
RowOutcome = Literal["written", "present", "failed", "policy_skip"]

# Spinner frames (braille) for the indeterminate bar (no total).
_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
# Fixed bar width: a determinate bar renders a 20-cell track.
_BAR_WIDTH = 20


def _default_now() -> float:
    # module-level indirection so a test can stand in the throttle clock
    # without monkeypatching stdlib time.monotonic process-wide (review NIT)
    return time.monotonic()


class ImportProgress:
    """A live stderr progress bar for one import run.

    ``total`` is the exact message count (a determinate bar with a
    percentage) or ``None`` (an indeterminate spinner — the Gmail total is a
    slop estimate the frozen #61 seam never carries, so the Gmail bar is
    honestly indeterminate; the GYB total is the exact row count, so that
    bar is determinate). ``write`` is a raw stderr write (NO newline added —
    the bar overwrites one line via carriage return); the first
    BrokenPipeError closes the bar permanently (no repeated attempts against
    a dead pipe). ``now`` is the throttle clock (default ``time.monotonic``).
    The bar renders at most once per ``throttle`` seconds per callback fire,
    so a fast run does not rewrite the line on every message.

    The bar is a pure display: it tallies the counters it is handed and
    renders them; it never writes to stdout and never touches the corpus.
    """

    def __init__(
        self,
        *,
        write: Callable[[str], None],
        now: Callable[[], float] | None = None,
        total: int | None = None,
        label: str = "import",
        throttle: float = 0.1,
    ) -> None:
        self._write = write
        self._now = now or _default_now
        self._total = total
        self._label = label
        self._throttle = throttle
        self._closed = False
        self._finished = False
        self._last = -1.0
        self._frame = 0
        # counters: authoritative from snapshots (on_page), live-incremented
        # per row (on_row); ints only, never message content (invariant #5)
        self._scanned = 0
        self._written = 0
        self._skipped_present = 0
        self._skipped_draft_chat = 0
        self._retried = 0
        self._failed = 0

    # -- callback handlers (the seam's rendering side) -------------------

    def on_page(
        self,
        *,
        scanned: int,
        written: int,
        skipped_present: int,
        skipped_draft_chat: int,
        retried: int,
        failed: int,
    ) -> None:
        """Authoritative counters from one snapshot fire.

        The caller resolves the displayable retry total (the Gmail page
        passes ``snapshot.retried_total(bootstrap_retried)`` — the ONE merge;
        the GYB page passes 0, there is no retry loop). This overwrites the
        live tallies so the bar and the run's accounting always agree."""
        self._scanned = scanned
        self._written = written
        self._skipped_present = skipped_present
        self._skipped_draft_chat = skipped_draft_chat
        self._retried = retried
        self._failed = failed
        self._maybe_refresh()

    def on_row(self, outcome: RowOutcome) -> None:
        """Live per-row increment. The message id rides the callback's
        separate argument and never reaches the bar (invariant #5)."""
        self._scanned += 1
        if outcome == "written":
            self._written += 1
        elif outcome == "present":
            self._skipped_present += 1
        elif outcome == "policy_skip":
            self._skipped_draft_chat += 1
        elif outcome == "failed":
            self._failed += 1
        self._maybe_refresh()

    # -- rendering ------------------------------------------------------

    def _maybe_refresh(self) -> None:
        if self._closed:
            return
        now = self._now()
        if now - self._last < self._throttle:
            return
        self._last = now
        self._render()

    def _render(self) -> None:
        if self._closed:
            return
        line = self._format()
        try:
            self._write(f"\r{line}")
        except BrokenPipeError:
            # the #61 guard semantics: the first EPIPE closes the channel
            # permanently — no repeated attempts, no spam, no traceback
            self._closed = True
            return
        self._frame += 1  # advance the spinner only on a successful render

    def _format(self) -> str:
        counters = (
            f"w={self._written} p={self._skipped_present} "
            f"s={self._skipped_draft_chat} f={self._failed} r={self._retried}"
        )
        if self._total is None:
            # indeterminate: a spinner + the running counters, NO percentage
            # (there is no honest total to divide by — never fake determinism)
            frame = _SPINNER[self._frame % len(_SPINNER)]
            return f"{self._label}  {frame}  scanned={self._scanned}  {counters}"
        pct = (self._scanned / self._total) if self._total else 0.0
        pct = min(1.0, max(0.0, pct))
        filled = round(pct * _BAR_WIDTH)  # round(float) is already an int
        track = "█" * filled + "░" * (_BAR_WIDTH - filled)
        return (
            f"{self._label}  {pct * 100:3.0f}% |{track}| "
            f"{self._scanned}/{self._total}  {counters}"
        )

    def finish(self) -> None:
        """The final frame, then a newline so the bar line does not collide
        with the following stderr report (the failure list). The stdout
        summary is a separate stream and is untouched. If the channel is
        already closed (a dead pipe), this is a no-op — the run keeps its
        typed outcome. Idempotent (review MINOR): the CLI finishes the bar
        inside the except on an abort AND in the finally — a second call
        must not re-render a duplicate frame after the failure report."""
        if self._finished:
            return
        self._finished = True
        self._render()
        if not self._closed:
            try:
                self._write("\n")
            except BrokenPipeError:
                self._closed = True
