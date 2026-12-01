"""#62 LiveBar unit tests — the Progress Seam's rendering consumer
(GLOSSARY: Progress Bar). The bar owns no I/O: a recording writer
stands in for the guarded stderr channel, an injectable clock drives
the refresh throttle (the codebase's clock-injection discipline)."""

from __future__ import annotations

from gmail_labeler.progress_bar import LiveBar


class _Writer:
    def __init__(self) -> None:
        self.chunks: list[str] = []

    def __call__(self, chunk: str) -> None:
        self.chunks.append(chunk)

    def frames(self) -> list[str]:
        """The \\r-in-place renders, unwrapped (a finish() newline chunk
        is not a frame)."""
        return [c[1:] for c in self.chunks if c.startswith("\r")]


class _Clock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _bar(
    writer: _Writer,
    clock: _Clock,
    *,
    total: int | None = None,
) -> LiveBar:
    return LiveBar(
        writer,
        title="import-x",
        fields=("scanned", "written", "failed"),
        total=total,
        clock=clock,
    )


def test_first_tick_renders_immediately_then_throttle_gates() -> None:
    w, c = _Writer(), _Clock()
    bar = _bar(w, c)
    bar.tick(scanned=1)
    assert len(w.chunks) == 1  # first tick renders immediately
    c.t += 0.05
    bar.tick(scanned=2)  # within 100 ms of the last render: counted, not drawn
    assert len(w.chunks) == 1
    c.t += 0.05  # 0.1 total since the last render: due
    bar.tick(scanned=3)
    assert len(w.chunks) == 2
    assert "scanned=3" in w.frames()[1]  # the gated tick's value rides forward


def test_indeterminate_line_has_no_bar_glyph_or_percent() -> None:
    w, c = _Writer(), _Clock()
    bar = _bar(w, c)
    bar.tick(scanned=5, written=4, failed=1)
    line = w.frames()[0]
    assert line == ("import-x  scanned=5  written=4  failed=1")
    assert "█" not in line and "░" not in line and "%" not in line


def _determinate_line(total: int, **counts: int) -> str:
    """The expected determinate frame, built from the glyph math (so the
    assertion cannot drift on a miscounted block string). The percent is
    derived FROM the glyph (one slot = 5%), so bar and number agree by
    construction."""
    done = counts.get("scanned", 0)
    filled = min(20, 20 * done // total)
    pct = min(100, filled * 5)
    glyph = "█" * filled + "░" * (20 - filled)
    parts = ["import-x", f"[{glyph}]", f"{pct}%", f"{done}/{total}"]
    parts += [
        f"{name}={counts.get(name, 0)}" for name in ("scanned", "written", "failed")
    ]
    return "  ".join(parts)


def test_determinate_line_layout_and_fill() -> None:
    w, c = _Writer(), _Clock()
    bar = _bar(w, c, total=4)
    bar.tick(scanned=1, written=1)
    assert w.frames()[0] == _determinate_line(4, scanned=1, written=1)
    assert "25%  1/4" in w.frames()[0]


def test_determinate_fill_is_proportional() -> None:
    w, c = _Writer(), _Clock()
    bar = _bar(w, c, total=10)
    bar.tick(scanned=3)
    line = w.frames()[0]
    assert "30%  3/10" in line
    inner = line[line.find("[") + 1 : line.find("]")]
    assert inner.count("█") == 6  # 20 * 3 // 10 — proportional, not a guess


def test_percent_clamps_at_100_when_done_outpaces_total() -> None:
    # a backup writer racing the adapter's count query can make scanned
    # outpace the (lower) total — the display caps, never overshoots
    w, c = _Writer(), _Clock()
    bar = _bar(w, c, total=2)
    bar.tick(scanned=5)
    line = w.frames()[0]
    assert line == _determinate_line(2, scanned=5)
    assert "  100%  5/2" in line


def test_zero_total_falls_back_to_counters_only() -> None:
    w, c = _Writer(), _Clock()
    bar = _bar(w, c, total=0)
    bar.tick(scanned=1)
    line = w.frames()[0]
    assert "█" not in line and "%" not in line


def test_shorter_line_pads_to_previous_visible_width() -> None:
    w, c = _Writer(), _Clock()
    bar = _bar(w, c, total=100)
    c.t += 0.1
    bar.tick(scanned=100, written=999, failed=12)  # long frame
    long_len = len(w.frames()[-1])
    c.t += 0.1
    bar.tick(scanned=1)  # shorter frame: padded, no stale characters
    short = w.frames()[-1]
    assert len(short) == long_len
    assert short.endswith(" ")


def test_finish_forces_render_bypassing_throttle() -> None:
    w, c = _Writer(), _Clock()
    bar = _bar(w, c)
    bar.tick(scanned=1)
    c.t += 0.05
    bar.tick(scanned=2)  # gated
    bar.finish()
    assert w.chunks[-1] == "\n"  # the permanent final line gets its newline
    assert "scanned=2" in w.frames()[-1]  # forced despite the throttle


def test_finish_without_any_tick_renders_the_zero_state() -> None:
    w, c = _Writer(), _Clock()
    bar = _bar(w, c, total=3)
    bar.finish()
    assert w.chunks[-1] == "\n"
    assert w.frames()[-1] == _determinate_line(3)


def test_glyphs_fall_back_to_ascii_on_non_utf8_encoding() -> None:
    # a non-UTF-8 TTY (C/POSIX, errors=backslashreplace) would render
    # literal \u2588 escapes; the glyph pair falls back to ASCII so the
    # bar stays legible
    w, c = _Writer(), _Clock()
    bar = LiveBar(
        w,
        title="import-x",
        fields=("scanned",),
        total=2,
        clock=c,
        encoding="ascii",
    )
    bar.tick(scanned=1)
    line = w.frames()[0]
    assert "[#" in line and "-" in line
    assert "█" not in line and "░" not in line
    # utf-8 and None (unknown encoding: trust the stream) keep blocks
    for enc in ("utf-8", None):
        w2, c2 = _Writer(), _Clock()
        LiveBar(
            w2,
            title="import-x",
            fields=("scanned",),
            total=2,
            clock=c2,
            encoding=enc,
        ).tick(scanned=1)
        assert "█" in w2.frames()[0]


def test_writes_are_raw_carriage_return_frames() -> None:
    w, c = _Writer(), _Clock()
    bar = _bar(w, c)
    bar.tick(scanned=1)
    assert w.chunks[0].startswith("\r")
    assert "\n" not in w.chunks[0]  # no log trail: the line is overwritten in place
