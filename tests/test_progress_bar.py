from __future__ import annotations

import io

import pytest

from gmail_labeler.progress_bar import LiveProgressBar


class FakeTTYStream(io.StringIO):
    def isatty(self) -> bool:
        return True


class DeadStream(io.StringIO):
    """A dead stderr channel: every write dies with BrokenPipeError."""

    def write(self, s: str) -> int:
        raise BrokenPipeError(32, "EPIPE")

    def flush(self) -> None:
        raise BrokenPipeError(32, "EPIPE")

    def isatty(self) -> bool:
        return True


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def _rendered(stream: io.StringIO) -> str:
    return stream.getvalue()


def test_start_and_update_render_the_bar() -> None:
    stream = FakeTTYStream()
    bar = LiveProgressBar(title="import-gmail", stream=stream)
    bar.start()
    bar.update(completed=None, total=None, summary="scanned=2 written=1")
    bar.close()
    out = _rendered(stream)
    assert "import-gmail" in out  # description painted
    assert "scanned=2 written=1" in out  # summary field painted


def test_close_is_transient_and_idempotent() -> None:
    stream = FakeTTYStream()
    bar = LiveProgressBar(title="import-gyb", stream=stream)
    bar.start()
    bar.close()
    bar.close()  # safe: the channel is already closed
    out = _rendered(stream)
    assert "\x1b[?25h" in out  # restore-cursor on stop (transient)


def test_refresh_is_throttled_by_clock() -> None:
    stream = FakeTTYStream()
    clock = FakeClock()
    bar = LiveProgressBar(title="t", stream=stream, clock=clock)
    bar.start()
    initial = len(stream.getvalue())
    bar.update(completed=None, total=None, summary="scanned=1")  # too soon to repaint
    assert len(stream.getvalue()) == initial  # throttle holds
    clock.advance(0.2)  # throttle window passes
    bar.update(completed=None, total=None, summary="scanned=2")
    assert len(stream.getvalue()) > initial  # repaint happened
    bar.close()


def test_broken_pipe_permanently_closes_the_channel() -> None:
    stream = DeadStream()
    bar = LiveProgressBar(title="t", stream=stream)
    bar.start()  # dead pipe: start closes permanently, swallows EPIPE
    bar.update(completed=None, total=None, summary="scanned=1")  # no-op, no error
    bar.close()  # never raises


def test_broken_pipe_during_update_closes_permanently() -> None:
    clock = FakeClock()

    class DyingStream(FakeTTYStream):
        def __init__(self) -> None:
            super().__init__()
            self._dead = False

        def write(self, s: str) -> int:
            if self._dead:
                raise BrokenPipeError(32, "EPIPE")
            return super().write(s)

    stream = DyingStream()
    bar = LiveProgressBar(title="t", stream=stream, clock=clock)
    bar.start()
    stream._dead = True  # pipe dies before the first update paint
    clock.advance(0.2)  # throttle window passes — the update really repaints
    bar.update(completed=None, total=None, summary="scanned=1")
    assert bar._closed  # first failure decides; nothing retries a dead pipe
    bar.close()  # never raises — the channel is already closed


def test_update_after_close_is_a_noop() -> None:
    stream = FakeTTYStream()
    bar = LiveProgressBar(title="t", stream=stream)
    bar.start()
    bar.close()
    bar.update(completed=None, total=None, summary="scanned=1")  # no error, no paint
    assert "scanned=1" not in stream.getvalue()


def test_close_swallows_broken_pipe() -> None:
    stream = DeadStream()
    bar = LiveProgressBar(title="t", stream=stream)
    bar.start()  # closed in start()
    bar.close()  # no-op + swallowed stop


def test_start_swallows_broken_pipe_and_leaves_bar_closed() -> None:
    stream = DeadStream()
    bar = LiveProgressBar(title="t", stream=stream)
    bar.start()
    bar.update(completed=None, total=None, summary="scanned=1")
    bar.close()  # never raises


def test_determinate_bar_renders_the_exact_total() -> None:
    stream = FakeTTYStream()
    bar = LiveProgressBar(title="import-gyb", stream=stream, total=10)
    bar.start()
    bar.update(completed=3, total=10, summary="scanned=3/10")
    assert bar._task_id is not None
    task = bar._progress.tasks[bar._task_id]
    assert task.total == 10  # honest total
    assert task.completed == 3
    bar.close()
    out = stream.getvalue()
    assert "scanned=3/10" in out


def test_indeterminate_bar_keeps_total_none_and_never_fakes_determinism() -> None:
    # the Gmail seam hands no total — the bar must render indeterminate forever:
    # completed/total stay None, no fake denominator, no task total
    stream = FakeTTYStream()
    bar = LiveProgressBar(title="import-gmail", stream=stream)
    bar.start()
    bar.update(completed=None, total=None, summary="scanned=2 written=1")
    assert bar._task_id is not None
    task = bar._progress.tasks[bar._task_id]
    assert task.total is None  # honest posture
    assert task.completed == 0  # no fabricated count
    bar.close()
    out = stream.getvalue()
    assert "scanned=2 written=1" in out  # the summary rides the bar


def test_start_after_close_is_a_noop() -> None:
    stream = FakeTTYStream()
    bar = LiveProgressBar(title="t", stream=stream)
    bar.start()
    bar.close()
    before = len(stream.getvalue())
    bar.start()  # already closed — not re-opened: no paint, no new state
    assert len(stream.getvalue()) == before
    assert bar._closed
    assert bar._task_id is None


def test_guarded_flush_failure_marks_dead() -> None:
    class FlushFails(FakeTTYStream):
        def flush(self) -> None:
            raise BrokenPipeError(32, "EPIPE")

    from gmail_labeler.progress_bar import _GuardedStream

    stream = _GuardedStream(FlushFails())
    stream.flush()  # raises internally — swallows and marks dead
    assert stream.dead
    stream.flush()  # no-op — nothing retries a dead pipe


def test_update_early_exit_when_guarded_stream_is_dead() -> None:
    stream = FakeTTYStream()
    bar = LiveProgressBar(title="t", stream=stream)
    bar.start()
    bar._guarded.dead = True  # the channel died between start and update
    bar.update(completed=None, total=None, summary="scanned=1")
    assert bar._closed
    assert bar._task_id is None


def test_quiet_console_never_exits_on_broken_pipe() -> None:
    from gmail_labeler.progress_bar import _QuietConsole

    console = _QuietConsole(file=DeadStream())
    console.print("hello")  # swallowed — never SystemExit
    assert console.quiet


def test_delegated_attributes_pass_through() -> None:
    stream = FakeTTYStream()
    stream.name = "<stderr>"  # a non-write attribute the wrapper must forward
    import gmail_labeler.progress_bar as pb

    guarded = pb._GuardedStream(stream)
    assert guarded.name == "<stderr>"


def test_missing_isatty_is_a_safe_false_not_a_crash() -> None:
    class NoIsatty:
        def __init__(self) -> None:
            self.parts: list[str] = []

        def write(self, s: str) -> int:
            self.parts.append(s)
            return len(s)

        def flush(self) -> None:
            pass

    stream = NoIsatty()
    bar = LiveProgressBar(title="t", stream=stream)  # type: ignore[arg-type] -- deliberate: a stderr-like object with no isatty
    bar.start()  # never raises AttributeError from the engine path
    bar.update(completed=None, total=None, summary="scanned=1")
    bar.close()  # never raises


def _eio_stream():
    class EIOStream(io.StringIO):
        """Writes raise a generic OSError — NEVER a BrokenPipeError."""

        def write(self, s):
            raise OSError(5, "EIO")

        def flush(self):
            raise OSError(5, "EIO")

        def isatty(self):
            return True

    return EIOStream()


def test_non_broken_pipe_error_is_not_swallowed_by_start() -> None:
    # only BrokenPipeError kills the channel — a generic OSError is a real
    # defect and propagates fail-loud (#61 narrow-guard discipline)
    bar = LiveProgressBar(title="t", stream=_eio_stream())
    with pytest.raises(OSError, match="EIO"):
        bar.start()


def test_non_broken_pipe_error_is_not_swallowed_by_close() -> None:
    # same contract on the close path — once started, close() must raise
    # the generic fault, never swallow it behind a decorative feature
    class Toggleable(io.StringIO):
        def __init__(self) -> None:
            super().__init__()
            self.fail = False

        def write(self, s):
            if self.fail:
                raise OSError(5, "EIO")
            return super().write(s)

        def flush(self):
            if self.fail:
                raise OSError(5, "EIO")
            return super().flush()

        def isatty(self):
            return True

    stream = Toggleable()
    bar = LiveProgressBar(title="t", stream=stream)
    bar.start()  # initial paint succeeds
    stream.fail = True
    with pytest.raises(OSError, match="EIO"):
        bar.close()


def test_non_broken_pipe_error_is_not_swallowed_by_flush() -> None:
    # a flush-side generic OSError propagates too — the same narrow guard
    class FlushEIO(io.StringIO):
        def flush(self):
            raise OSError(5, "EIO")

        def isatty(self):
            return True

    bar = LiveProgressBar(title="t", stream=FlushEIO())
    with pytest.raises(OSError, match="EIO"):
        bar.start()


def test_delegated_attribute_on_uninitialized_wrapper_raises_cleanly() -> None:
    # a bare wrapper (copy/pickle/partial construction — no _stream yet):
    # delegating an attribute must surface a clean AttributeError, never
    # an unbounded recursion (#61 narrow-guard discipline)
    from gmail_labeler.progress_bar import _GuardedStream

    wrapper = _GuardedStream.__new__(_GuardedStream)
    with pytest.raises(AttributeError):
        _ = wrapper.fileno()
