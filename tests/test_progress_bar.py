"""Unit tests for the #62 live progress bar (src/gmail_labeler/progress_bar.py).

The bar is the Progress Seam's rendering consumer — these tests pin the
render-side discipline the CLI adapter relies on: the quiet path, the
throttled render cadence, the description shape (retried= only when the
caller supplies it), and the permanent-close posture on a dead pipe.
The bar never writes stdout; the caller's stream is a TTY-fake.
"""

from __future__ import annotations

import io

from gmail_labeler.progress_bar import ProgressBar


def _stream():
    class _FakeTty(io.StringIO):
        def isatty(self) -> bool:
            return True

    return _FakeTty()


def test_quiet_bar_is_a_pure_noop() -> None:
    stream = _stream()
    bar = ProgressBar(quiet=True, file=stream, title="t")
    bar.start()
    bar.update(scanned=1, written=1, skipped_present=0, skipped_draft_chat=0, failed=0)
    bar.close()
    assert stream.getvalue() == ""  # never rendered anything, no crash


def test_first_tick_renders_then_throttle_skips_until_interval_elapsed() -> None:
    clock = [1000.0]

    def now() -> float:
        return clock[0]

    stream = _stream()
    bar = ProgressBar(file=stream, title="t", now=now, min_interval=0.1)
    bar.start()  # renders the initial frame
    initial = stream.getvalue()
    assert initial != ""
    bar.update(scanned=1, written=1, skipped_present=0, skipped_draft_chat=0, failed=0)
    # the first tick renders immediately (no throttle on the first call)
    assert stream.getvalue() != initial
    before = stream.getvalue()
    bar.update(scanned=2, written=2, skipped_present=0, skipped_draft_chat=0, failed=0)
    # within min_interval: throttled — no new frame
    assert stream.getvalue() == before
    clock[0] += 0.2  # interval elapsed
    bar.update(scanned=3, written=3, skipped_present=0, skipped_draft_chat=0, failed=0)
    assert stream.getvalue() != before  # the elapsed update renders


def test_description_carries_one_scale_and_retried_only_when_given() -> None:
    clock = [0.0]

    def now() -> float:
        return clock[0]

    stream = _stream()
    bar = ProgressBar(file=stream, title="t", now=now)
    bar.start()
    bar.update(
        scanned=2,
        written=1,
        skipped_present=1,
        skipped_draft_chat=0,
        failed=0,
        retried=3,
    )
    output = stream.getvalue()
    assert (
        "scanned=2 written=1 skipped_present=1 skipped_draft_chat=0 failed=0" in output
    )
    assert "retried=3" in output

    # retried omitted (the zero-retry path) never appears at all
    stream2 = _stream()
    bar2 = ProgressBar(file=stream2, title="t", now=now)
    bar2.start()
    bar2.update(scanned=3, written=2, skipped_present=1, skipped_draft_chat=0, failed=0)
    assert "retried=" not in stream2.getvalue()


def test_dead_pipe_closes_the_bar_permanently() -> None:
    class _Broken(io.StringIO):
        def isatty(self) -> bool:
            return True

        def write(self, s):
            raise BrokenPipeError(32, "EPIPE")

    stream = _Broken()
    bar = ProgressBar(file=stream, title="t")
    bar.start()  # must swallow the dead pipe, not raise or exit
    bar.update(scanned=1, written=1, skipped_present=0, skipped_draft_chat=0, failed=0)
    bar.close()  # must swallow the dead pipe too
    # the bar stays closed: later updates are pure no-ops (no re-attempt,
    # no spam, no traceback)
    bar.update(scanned=2, written=2, skipped_present=0, skipped_draft_chat=0, failed=0)
    bar.close()
    # quiet flag: no exception escaped anywhere


def test_determinate_bar_renders_mofn_and_indeterminate_shows_question_mark() -> None:
    stream = _stream()
    bar = ProgressBar(file=stream, title="t", cols=200)
    bar.start()
    bar.update(
        scanned=1,
        written=1,
        skipped_present=0,
        skipped_draft_chat=0,
        failed=0,
        total=1,
    )
    assert "1/1" in stream.getvalue()  # determinate: completed/total
    bar.close()

    stream2 = _stream()
    bar2 = ProgressBar(file=stream2, title="t", cols=200)
    bar2.start()
    bar2.update(
        scanned=3,
        written=2,
        skipped_present=1,
        skipped_draft_chat=0,
        failed=0,
    )
    assert "3/?" in stream2.getvalue()  # indeterminate: the total is unknown
    bar2.close()
