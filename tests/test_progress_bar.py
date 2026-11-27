from __future__ import annotations

import sys

import pytest

from gmail_labeler.progress_bar import ImportBar, _GuardedStream


class _FakeStream:
    """A TTY-ish stderr double: records every write, and can be made to
    fail with BrokenPipeError (or another OSError) on demand. ``attempts``
    counts every call that reaches the underlying write, so a pin can prove
    the guard stopped re-attempting a dead pipe."""

    def __init__(self) -> None:
        self.chunks: list[str] = []
        self.attempts = 0
        self.fail_broken_pipe = False
        self.fail_other_oserror = False

    def isatty(self) -> bool:
        return True

    @property
    def encoding(self) -> str:
        return "utf-8"

    def write(self, s: str) -> int:
        self.attempts += 1
        if self.fail_broken_pipe:
            raise BrokenPipeError(32, "EPIPE")
        if self.fail_other_oserror:
            raise OSError(28, "ENOSPC")
        self.chunks.append(s)
        return len(s)

    def flush(self) -> None:
        if self.fail_broken_pipe:
            raise BrokenPipeError(32, "EPIPE")
        if self.fail_other_oserror:
            raise OSError(28, "ENOSPC")


def test_bar_renders_title_and_counters_on_stream() -> None:
    s = _FakeStream()
    bar = ImportBar(title="import-gmail", total=None, stream=s)
    bar.update(completed=1, written=1, skipped=0, failed=0, retried=2)
    bar.refresh()  # force a synchronous render (the test seam)
    text = "".join(s.chunks)
    assert "import-gmail" in text  # the task title is rendered
    assert "written=1" in text
    assert "skipped=0" in text
    assert "failed=0" in text
    assert "retried=2" in text
    bar.finish()


def test_bar_determinate_total_renders_the_count() -> None:
    s = _FakeStream()
    bar = ImportBar(title="import-gyb", total=3, stream=s)
    bar.update(completed=2, written=2, skipped=1, failed=0)
    bar.refresh()
    text = "".join(s.chunks)
    assert "import-gyb" in text
    # the determinate total is real: TaskProgressColumn renders a percentage
    # derived from completed/total (2/3 -> 67%), which an indeterminate
    # (total=None) bar would not show
    assert "67%" in text
    bar.finish()


def test_bar_retried_omitted_when_none() -> None:
    # the GYB run has no retry loop: retried=None omits the column rather
    # than printing a fabricated retried=0
    s = _FakeStream()
    bar = ImportBar(title="import-gyb", total=1, stream=s)
    bar.update(completed=1, written=1, skipped=0, failed=0)  # retried defaults None
    bar.refresh()
    text = "".join(s.chunks)
    assert "retried=" not in text
    bar.finish()


def test_guarded_stream_broken_pipe_closes_permanently() -> None:
    s = _FakeStream()
    g = _GuardedStream(s)
    s.fail_broken_pipe = True
    g.write("x")  # the first failure closes the channel
    assert g.closed
    s.chunks.clear()
    g.write("y")  # no re-attempt: a closed channel renders nothing
    assert s.chunks == []
    g.flush()  # flush is a no-op too


def test_guarded_stream_other_oserror_propagates_and_stays_open() -> None:
    # narrowness contract: the guard catches BrokenPipeError ONLY — any
    # other write error (an ENOSPC-ish OSError on the fd) is a real defect
    # and must propagate fail-loud, not be swallowed into a silent close.
    s = _FakeStream()
    g = _GuardedStream(s)
    s.fail_other_oserror = True
    with pytest.raises(OSError) as ei:
        g.write("x")
    assert ei.value.errno == 28
    assert not g.closed  # only a broken pipe closes the channel


def test_bar_survives_broken_pipe_and_finish_is_a_noop() -> None:
    # a dead pipe costs the bar, never the run: update/refresh/finish must
    # not raise once the channel is dead
    s = _FakeStream()
    bar = ImportBar(title="t", total=None, stream=s)
    s.fail_broken_pipe = True
    bar.update(completed=1, written=1, skipped=0, failed=0)
    bar.refresh()  # the first failure closes the channel (no raise)
    assert bar.closed
    bar.update(completed=2, written=2, skipped=0, failed=0)  # no raise
    bar.finish()  # the final clear is a no-op (no raise)


def test_bar_other_oserror_propagates_fail_loud() -> None:
    # the bar's write site inherits the guard's narrowness: an ENOSPC-ish
    # OSError is a real defect and must surface, not be swallowed
    s = _FakeStream()
    bar = ImportBar(title="t", total=None, stream=s)
    s.fail_other_oserror = True
    with pytest.raises(OSError) as ei:
        bar.refresh()
    assert ei.value.errno == 28
    bar.finish()


def test_bar_default_stream_resolves_sys_stderr_at_call_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the default stream must track the CURRENT sys.stderr (the CLI's
    # suppression check reads sys.stderr.isatty() at call time, so the bar
    # must target the same object) — an import-time default would diverge
    # if stderr is swapped
    s = _FakeStream()
    monkeypatch.setattr(sys, "stderr", s)
    bar = ImportBar(title="t", total=None)  # no stream: resolves sys.stderr now
    bar.update(completed=1, written=1, skipped=0, failed=0)
    bar.refresh()
    assert "".join(s.chunks)  # wrote to the swapped-in stderr
    bar.finish()
