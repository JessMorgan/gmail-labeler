"""gmail_import import loop: resume gate, retry taxonomy, snapshot writers."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gmail_labeler.corpus_record import CorpusRecord, body_hash
from gmail_labeler.corpus_store import CorpusError, CorpusStore
from gmail_labeler.fake_gmail import FakeGmailClient, FakeMessage
from gmail_labeler.gmail_client import LabelInfo
from gmail_labeler.gmail_errors import GmailPermanentError, classify_status
from gmail_labeler.gmail_import import DEFAULT_QUERY, ProgressSnapshot, import_gmail
from gmail_labeler.gmail_import import EXCLUDED_CORPUS_LABEL_IDS as _GI_EXCLUDED
from gmail_labeler.gyb_import import EXCLUDED_CORPUS_LABEL_IDS as _GYB_EXCLUDED
from gmail_labeler.labels import EXCLUDED_CORPUS_LABEL_IDS, SYSTEM_LABEL_IDS
from gmail_labeler.sync_cursor import SIDECAR_CURSOR, SyncCursor


def _eml(
    subject: str = "Hi", date: str | None = "Sun, 30 Oct 2026 10:00:00 +0000"
) -> bytes:
    lines = [f"Subject: {subject}", "From: a@x.com", "To: me@x.com"]
    if date is not None:
        lines.append(f"Date: {date}")
    lines += ["Content-Type: text/plain", "", f"body of {subject}"]
    return "\r\n".join(lines).encode()


NAMES = {"L1": "Shipping", "L2": "Money/Bills"}


def store_at(tmp_path: Path) -> CorpusStore:
    return CorpusStore(tmp_path / "corpus")


def test_import_gmail_writes_records_with_normalized_fields(tmp_path: Path) -> None:
    fake = FakeGmailClient(
        messages=[
            FakeMessage(
                id="aaa",
                eml=_eml("One"),
                label_ids=("INBOX", "L1", "GONE"),
                thread_id="t1",
                internal_date_ms=1761818400000,  # authoritative
            ),
            FakeMessage(id="bbb", eml=_eml("Two"), label_ids=("L2",), thread_id="t2"),
        ],
        labels=[LabelInfo("L1", "Shipping", "user")],
    )
    store = store_at(tmp_path)
    stats = import_gmail(fake, store, id_to_name=NAMES)
    assert stats.written == 2 and not stats.failed
    records = {r.id: r for r in store.iter_records()}
    one = records["aaa"]
    assert one.labels == ("Shipping", "id:GONE")  # System Labels filtered,
    # deleted labels surfaced (invariant #6 posture)
    assert one.date.isoformat().startswith("2025-10-30")  # from internalDate
    two = records["bbb"]
    assert two.date.isoformat().startswith("2026-10-30")  # from MIME Date
    body = store.get_body("aaa")
    assert body == "body of One"  # stored body == hashed body


def test_date_provenance_stamps_fallback_distinctly_from_internal_date(
    tmp_path: Path,
) -> None:
    # mutation pin (invariant #7): the MIME-Date fallback path must stamp
    # DIFFERENTLY from the server-internalDate path, and split-boundary
    # consumers must be able to filter on the flag as round-tripped record
    # data — not derive it. A forged/future Date header can no longer
    # silently move a record across the temporal split.
    fake = FakeGmailClient(
        messages=[
            FakeMessage(
                id="aaa",
                eml=_eml("Server"),
                internal_date_ms=1761818400000,  # authoritative
            ),
            FakeMessage(id="bbb", eml=_eml("Header")),  # no internalDate
        ],
    )
    store = store_at(tmp_path)
    import_gmail(fake, store, id_to_name=NAMES)
    records = {r.id: r for r in store.iter_records()}
    assert records["aaa"].date_provenance == "internal_date"
    assert records["bbb"].date_provenance == "mime_date"
    fallback = [r.id for r in records.values() if r.date_provenance == "mime_date"]
    assert fallback == ["bbb"]  # the flag is filterable, per-record


def test_unconvertible_internal_date_falls_back_to_header_stamp(
    tmp_path: Path,
) -> None:
    # present-but-unconvertible internalDate (epoch overflow): the record
    # keeps the header date AND stamps mime_date — the stamp follows the
    # date actually used, not the field that was merely present (mutation
    # pin: _ms_to_utc's try/except — without it the OverflowError escapes)
    eml = _eml("Overflow", date="Sun, 30 Oct 2026 10:00:00 +0000")
    fake = FakeGmailClient(
        messages=[FakeMessage(id="aaa", eml=eml, internal_date_ms=10**30)]
    )
    store = store_at(tmp_path)
    import_gmail(fake, store, id_to_name=NAMES)
    rec = next(iter(store.iter_records()))
    assert rec.date.isoformat().startswith("2026-10-30")  # header date kept
    assert rec.date_provenance == "mime_date"  # stamped by the actual source


def test_forged_future_date_header_cannot_shift_provenance(tmp_path: Path) -> None:
    # internalDate present + a forged FUTURE Date header: the record keeps
    # the server date AND stamps internal_date — the header is not even
    # consulted, so it cannot move the record across the split
    eml = _eml("Forged", date="Sun, 30 Oct 2099 10:00:00 +0000")
    fake = FakeGmailClient(
        messages=[FakeMessage(id="aaa", eml=eml, internal_date_ms=1761818400000)]
    )
    store = store_at(tmp_path)
    import_gmail(fake, store, id_to_name=NAMES)
    rec = next(iter(store.iter_records()))
    assert rec.date.isoformat().startswith("2025-10-30")  # server date kept
    assert rec.date_provenance == "internal_date"


def test_import_gmail_scope_pins_both_layers(tmp_path: Path) -> None:
    # Two layers (maintainer decision 2026-11-01, ticket #17):
    # QUERY layer — documented tokens only: -in:draft is Google-
    # documented; NO documented chat token exists (is:chat retired;
    # -in:chat undocumented + word-degradation hazard), so chat is NOT in
    # the query. Pinned through the FakeGmailClient's recorded request
    # params as an EXACT token list (a -in:drafts/-in:chats plural
    # variant would silently word-degrade), with every page carrying the
    # same scope.
    # INGEST layer — raw-wire DRAFT/CHAT labelIds rejection, the
    # load-bearing layer (see test_ingest_rejects_draft_and_chat_label_ids).
    fake = FakeGmailClient(
        messages=[
            FakeMessage(id="aaa", eml=_eml("A")),
            FakeMessage(id="bbb", eml=_eml("B")),
        ],
        page_size=1,  # two pages: EVERY page must carry the same scope
    )
    import_gmail(fake, store_at(tmp_path), id_to_name=NAMES)
    list_calls = [c for c in fake.calls if c.startswith("list_messages")]
    assert len(list_calls) == 2  # the two-page claim is self-verifying
    queries = {c.removeprefix("list_messages:").rsplit(":", 1)[0] for c in list_calls}
    assert queries == {DEFAULT_QUERY}  # every page carries the same scope
    assert DEFAULT_QUERY.split() == [
        "in:anywhere",
        "-in:spam",
        "-in:trash",
        "-in:draft",
    ]
    # ONE policy, two layers (ticket #32 completion of #17): the exclusion
    # pair has a single shared home in labels.py that BOTH ingest layers
    # import — export and GYB import must not drift apart. The pair itself
    # is pinned by test_excluded_ids_are_exactly_draft_chat_and_real_system_ids.


def test_ingest_rejects_draft_and_chat_label_ids(tmp_path: Path) -> None:
    # ingest layer (load-bearing): RAW wire labelIds exact-id rejection,
    # BEFORE labels.py normalization strips System Labels from the record
    # vocabulary. Skipped messages are COUNTED (no silent vanish), never
    # stored, and are not failures.
    fake = FakeGmailClient(
        messages=[
            FakeMessage(id="aaa", eml=_eml("D"), label_ids=("INBOX", "DRAFT")),
            FakeMessage(id="bbb", eml=_eml("C"), label_ids=("CHAT",)),
            FakeMessage(id="ccc", eml=_eml("Ok"), label_ids=("INBOX",)),
        ]
    )
    store = store_at(tmp_path)
    stats = import_gmail(fake, store, id_to_name=NAMES)
    assert [r.id for r in store.iter_records()] == ["ccc"]
    assert stats.skipped_draft_chat == 2
    assert stats.written == 1
    assert not stats.failed  # a policy skip is a decision, not a defect


def test_ingest_rejection_is_id_exact_not_name_match(tmp_path: Path) -> None:
    # a USER label named "chat" (id "L3") and a path "Chat/Work" (id "L4")
    # must NOT be skipped: the check is exact on the raw wire id — never
    # name-matched, never path-matched
    fake = FakeGmailClient(
        messages=[
            FakeMessage(id="aaa", eml=_eml("U1"), label_ids=("L3",)),
            FakeMessage(id="bbb", eml=_eml("U2"), label_ids=("L4",)),
        ]
    )
    store = store_at(tmp_path)
    stats = import_gmail(fake, store, id_to_name={"L3": "chat", "L4": "Chat/Work"})
    assert stats.skipped_draft_chat == 0
    assert stats.written == 2
    records = {r.id: r for r in store.iter_records()}
    assert records["aaa"].labels == ("chat",)
    assert records["bbb"].labels == ("Chat/Work",)


def test_excluded_ids_are_exactly_draft_chat_and_real_system_ids() -> None:
    # the two sets are deliberately SEPARATE constants (corpus exclusion
    # vs vocabulary filtering — labels.py comments record why), but those
    # comments assert the ids are real system label ids; this pin keeps
    # the exclusion set from drifting out of that claim — and the equality
    # closes over-broadening: the contract is exactly these two. Since
    # ticket #32 the pair's single home is labels.EXCLUDED_CORPUS_LABEL_IDS,
    # imported by both ingest layers.
    assert frozenset({"DRAFT", "CHAT"}) == EXCLUDED_CORPUS_LABEL_IDS
    assert EXCLUDED_CORPUS_LABEL_IDS <= SYSTEM_LABEL_IDS
    # the shared home is load-bearing, not convention (mutant-tested on
    # PR #52: a hardcoded pair at either use site stayed green until
    # this pin): both ingest layers import THE SAME object
    assert _GI_EXCLUDED is EXCLUDED_CORPUS_LABEL_IDS
    assert _GYB_EXCLUDED is EXCLUDED_CORPUS_LABEL_IDS


def test_import_gmail_resume_skips_present(tmp_path: Path) -> None:
    fake = FakeGmailClient(messages=[FakeMessage(id="aaa", eml=_eml())])
    store = store_at(tmp_path)
    import_gmail(fake, store, id_to_name=NAMES)
    calls_before = len(fake.calls)
    stats = import_gmail(fake, store, id_to_name=NAMES)
    assert stats.written == 0 and stats.skipped_present == 1
    # skip happened without even fetching the message (id-set cursor)
    fetches = [c for c in fake.calls[calls_before:] if c.startswith("get_message")]
    assert fetches == []


def test_transient_retries_then_succeeds(tmp_path: Path) -> None:
    fake = FakeGmailClient(messages=[FakeMessage(id="aaa", eml=_eml())])
    fake.fail("get_message", classify_status(503))
    slept: list[float] = []
    stats = import_gmail(
        fake, store_at(tmp_path), id_to_name=NAMES, sleeper=slept.append
    )
    assert stats.written == 1 and stats.retried == 1 and len(slept) == 1


def test_rate_limit_backoff_honors_retry_after(tmp_path: Path) -> None:
    fake = FakeGmailClient(messages=[FakeMessage(id="aaa", eml=_eml())])
    fake.fail("get_message", classify_status(429, retry_after_s=7.0))
    slept: list[float] = []
    stats = import_gmail(
        fake, store_at(tmp_path), id_to_name=NAMES, sleeper=slept.append
    )
    assert stats.written == 1
    assert slept[0] == 7.0  # server-said delay, not the exponential guess


def test_permanent_failure_records_and_continues(tmp_path: Path) -> None:
    fake = FakeGmailClient(
        messages=[
            FakeMessage(id="aaa", eml=_eml()),
            FakeMessage(id="bbb", eml=_eml("B")),
        ]
    )
    fake.fail("get_message", classify_status(404))
    stats = import_gmail(
        fake, store_at(tmp_path), id_to_name=NAMES, sleeper=lambda s: None
    )
    # permanent = do NOT retry: get_message:aaa issued exactly once, aaa
    # failed, and the run continued to bbb
    assert stats.failed == [("aaa", "fetch failed (permanent/retries)")]
    assert fake.calls.count("get_message:aaa") == 1
    assert stats.written == 1


def test_unrecoverable_retries_exhaust(tmp_path: Path) -> None:
    class AlwaysDown(FakeGmailClient):
        def get_message(self, message_id: str):  # type: ignore[no-untyped-def]
            raise classify_status(503)

    down = AlwaysDown(messages=[FakeMessage(id="aaa", eml=_eml())])
    stats = import_gmail(
        down,
        store_at(tmp_path),
        id_to_name=NAMES,
        max_attempts=2,
        sleeper=lambda s: None,
    )
    assert stats.failed and stats.failed[0][0] == "aaa"


def test_corrupt_raw_and_missing_dates_are_failed_not_fabricated(
    tmp_path: Path,
) -> None:
    class BadRaw(FakeGmailClient):
        def get_message(self, message_id: str):  # type: ignore[no-untyped-def]
            from gmail_labeler.gmail_client import RawMessage

            if message_id == "ccc":
                # non-ASCII raw: the one input class non-strict base64
                # cannot silently swallow (ascii encode explodes)
                return RawMessage("ccc", "t", (), None, "\u20ac" * 8)
            return super().get_message(message_id)

    fake = BadRaw(
        messages=[
            FakeMessage(id="ccc", eml=_eml()),
            FakeMessage(id="ddd", eml=_eml("NoDate", date=None)),
            FakeMessage(id="not-hex!", eml=_eml("Z")),
        ]
    )
    stats = import_gmail(
        fake, store_at(tmp_path), id_to_name=NAMES, sleeper=lambda s: None
    )
    reasons = dict(stats.failed)
    assert reasons["ccc"].startswith("raw decode")  # loud decode, documented
    assert reasons["ddd"] == "no authoritative timestamp"  # never now()
    assert reasons["not-hex!"].startswith("record shape")  # wire lies -> fail 1
    assert stats.written == 0


def test_pagination_walks_all_pages(tmp_path: Path) -> None:
    fake = FakeGmailClient(
        messages=[FakeMessage(id=f"5{i:02x}", eml=_eml(f"M{i}")) for i in range(5)],
        page_size=2,
    )
    stats = import_gmail(fake, store_at(tmp_path), id_to_name=NAMES)
    assert stats.scanned == 5 and stats.written == 5


def test_page_level_failure_stops_run_loudly(tmp_path: Path) -> None:
    fake = FakeGmailClient(messages=[FakeMessage(id="aaa", eml=_eml())])
    fake.fail("list_messages", classify_status(503))
    stats = import_gmail(
        fake,
        store_at(tmp_path),
        id_to_name=NAMES,
        max_attempts=1,
        sleeper=lambda s: None,
    )
    assert stats.failed == [
        ("<page>", "list_messages stopped (permanent or exhausted)")
    ]


def test_max_messages_cap_and_case_insensitive_ids(tmp_path: Path) -> None:
    fake = FakeGmailClient(
        messages=[
            FakeMessage(id="19F6ABC", eml=_eml("Up")),
            FakeMessage(id="b2", eml=_eml("B")),
        ]
    )
    store = store_at(tmp_path)
    stats = import_gmail(
        fake, store, id_to_name=NAMES, max_messages=1, sleeper=lambda s: None
    )
    assert stats.scanned == 1
    ids = [r.id for r in store.iter_records()]
    assert ids == ["19f6abc"]  # ids normalized to lowercase
    # rerun: the UPPERCASE stub id still matches the stored lowercase id
    stats2 = import_gmail(fake, store, id_to_name=NAMES, sleeper=lambda s: None)
    assert stats2.skipped_present >= 1


def test_max_messages_bound_holds_on_warm_resume(tmp_path: Path) -> None:
    # M7 CLOSED: every row already present — the skip-present continue path
    # used to bypass the cap (deepseek engine pass)
    ids = ["aa", "bb", "cc", "dd"]
    store = store_at(tmp_path)
    for i, mid in enumerate(ids):
        store.put(
            CorpusRecord(
                id=mid,
                date=datetime(2026, 7, 15, tzinfo=UTC),
                subject="x",
                sender="a@b.c",
                recipients=("m@x.y",),
                labels=("Shipping",),
                body_hash=body_hash(f"b{i}"),
                source="api",
                date_provenance="internal_date",
            ),
            f"b{i}",
        )
    fake = FakeGmailClient(messages=[FakeMessage(id=mid, eml=_eml()) for mid in ids])
    fresh = CorpusStore(tmp_path / "corpus")
    stats = import_gmail(
        fake, fresh, id_to_name=NAMES, sleeper=lambda s: None, max_messages=2
    )
    assert stats.scanned == 2 and stats.skipped_present == 2
    assert sum(1 for c in fake.calls if c.startswith("list_messages")) == 1
    assert not [c for c in fake.calls if c.startswith("get_message")]


def test_store_corruption_stops_the_run(tmp_path: Path) -> None:
    from gmail_labeler.corpus_store import CorpusError

    fake = FakeGmailClient(
        messages=[
            FakeMessage(id="aaa", eml=_eml()),
            FakeMessage(id="bbb", eml=_eml("B")),
        ]
    )
    store = store_at(tmp_path)
    import_gmail(fake, store, id_to_name=NAMES)
    # corrupt the index (middle line) so the strict resume gate refuses
    rp = tmp_path / "corpus" / "records.jsonl"
    lines = rp.read_text(encoding="utf-8").splitlines()
    lines[0] = "{broken"
    rp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(CorpusError, match="corrupt record"):
        import_gmail(fake, store_at(tmp_path), id_to_name=NAMES)


def test_records_round_trip_through_the_store(tmp_path: Path) -> None:
    fake = FakeGmailClient(messages=[FakeMessage(id="aaa", eml=_eml("RT"))])
    store = store_at(tmp_path)
    import_gmail(fake, store, id_to_name=NAMES)
    reopened = CorpusStore(tmp_path / "corpus")
    rec = next(iter(reopened.iter_records()))
    assert isinstance(rec, CorpusRecord)
    assert reopened.get_body("aaa") == "body of RT"


def test_max_messages_zero_is_a_noop(tmp_path: Path) -> None:
    fake = FakeGmailClient(messages=[FakeMessage(id="aaa", eml=_eml())])
    stats = import_gmail(fake, store_at(tmp_path), id_to_name=NAMES, max_messages=0)
    assert stats.scanned == stats.written == stats.skipped_present == 0


def test_auth_errors_propagate_typed_not_swallowed(tmp_path: Path) -> None:
    from gmail_labeler.gmail_errors import GmailAuthError

    class Revoked(FakeGmailClient):
        def get_message(self, message_id: str):  # type: ignore[no-untyped-def]
            raise GmailAuthError("revoked", status=401)

    fake = Revoked(messages=[FakeMessage(id="aaa", eml=_eml())])
    with pytest.raises(GmailAuthError):
        import_gmail(fake, store_at(tmp_path), id_to_name=NAMES, sleeper=lambda s: None)


def test_settings_fetch_propagates_auth_too(tmp_path: Path) -> None:
    from gmail_labeler.gmail_errors import GmailAuthError
    from gmail_labeler.gmail_import import fetch_settings

    class DeadAuth(FakeGmailClient):
        def list_labels(self):  # type: ignore[no-untyped-def]
            raise GmailAuthError("consent withdrawn", status=403)

    with pytest.raises(GmailAuthError):
        fetch_settings(DeadAuth(), sleeper=lambda s: None)


def test_snapshot_death_leaves_secret_tight_root(tmp_path: Path) -> None:
    # deepseek MINOR: root created by the snapshot path must be 0700 even
    # when the run dies before the first put()
    from gmail_labeler.corpus_store import CorpusStore
    from gmail_labeler.gmail_import import write_filters_snapshot

    store = CorpusStore(tmp_path / "deep" / "corpus")
    write_filters_snapshot(store, [])
    assert (tmp_path / "deep" / "corpus").stat().st_mode & 0o777 == 0o700


def test_snapshot_fsyncs_directory_after_replace(tmp_path: Path, monkeypatch) -> None:
    # deepseek MINOR: the rename-durability dir fsync must stay pinned
    import os as _os

    from gmail_labeler.corpus_store import CorpusStore
    from gmail_labeler.gmail_import import write_filters_snapshot

    synced: list[str] = []
    real_fsync = _os.fsync

    def spy(fno: int) -> None:
        synced.append("fsync")
        real_fsync(fno)

    monkeypatch.setattr(_os, "fsync", spy)
    write_filters_snapshot(CorpusStore(tmp_path / "c"), [])
    assert synced.count("fsync") >= 2  # file + directory (tokens.py parity)


def test_snapshot_failure_leaves_no_tmp(tmp_path: Path, monkeypatch) -> None:
    # deepseek NIT: mid-write OSError must unlink the predictable-named tmp
    import os as _os

    from gmail_labeler.corpus_store import CorpusError, CorpusStore
    from gmail_labeler.gmail_import import write_filters_snapshot

    store = CorpusStore(tmp_path / "c")

    def boom(*a: object, **k: object) -> None:
        raise OSError("ENOSPC-ish")

    monkeypatch.setattr(_os, "fdopen", boom)
    import pytest as _pt

    with _pt.raises(CorpusError):
        write_filters_snapshot(store, [])
    assert not (store.root / "filters.json.tmp").exists()


def test_snapshot_fchmod_failure_cleans_up(tmp_path: Path, monkeypatch) -> None:
    # deepseek r3 NIT: the fd-ownership finally is probe-only otherwise
    import os as _os

    import pytest as _pt

    from gmail_labeler.corpus_store import CorpusError, CorpusStore
    from gmail_labeler.gmail_import import write_filters_snapshot

    store = CorpusStore(tmp_path / "c")
    monkeypatch.setattr(
        _os, "fchmod", lambda *a, **k: (_ for _ in ()).throw(OSError("EPERM"))
    )
    fd_cand = next(
        (c for c in ("/proc/self/fd", "/dev/fd") if _os.path.isdir(c)), None
    )  # linux + macos legs both mutation-pin the fd fold (deepseek r4 NIT)
    fd_before = len(_os.listdir(fd_cand)) if fd_cand else 0
    with _pt.raises(CorpusError):
        write_filters_snapshot(store, [])
    assert not (store.root / "filters.json.tmp").exists()
    if not fd_cand:
        pytest.skip("no fd table to count — fd-fold invisible on this host")
    assert len(_os.listdir(fd_cand)) == fd_before


def test_snapshot_replace_failure_leaves_healable_tmp(
    tmp_path: Path, monkeypatch
) -> None:
    # deepseek r3 NIT: the documented contract — failed replace keeps the
    # complete 0600 tmp; readers saw nothing; next run heals it
    import os as _os

    import pytest as _pt

    from gmail_labeler.attribution import SIDECAR_FILTERS
    from gmail_labeler.corpus_store import CorpusError, CorpusStore
    from gmail_labeler.gmail_import import write_filters_snapshot

    store = CorpusStore(tmp_path / "c")
    real_replace = _os.replace

    def boom(a: object, b: object, **k: object) -> None:
        raise OSError("EXDEV-ish")

    monkeypatch.setattr(_os, "replace", boom)
    with _pt.raises(CorpusError):
        write_filters_snapshot(store, [])
    tmp = store.root / (SIDECAR_FILTERS + ".tmp")
    assert tmp.is_file() and not (store.root / SIDECAR_FILTERS).exists()
    assert tmp.stat().st_mode & 0o777 == 0o600
    monkeypatch.setattr(_os, "replace", real_replace)
    write_filters_snapshot(store, [])  # the next run heals it
    assert (store.root / SIDECAR_FILTERS).is_file() and not tmp.exists()


# ---- deepseek independent-engine-pass pins ----


def test_resume_gate_is_case_insensitive(tmp_path: Path) -> None:
    # M1-resistant: dropping .lower() in the resume gate refetches every
    # present id on resume (hundreds of thousands of wasted fetches per
    # crash-retry, invisible to CI)

    from gmail_labeler.corpus_record import CorpusRecord

    fake = FakeGmailClient(messages=[FakeMessage(id="19F6ABC", eml=_eml())])
    store = store_at(tmp_path)
    store.put(
        CorpusRecord(
            id="19f6abc",
            date=datetime(2026, 7, 15, tzinfo=UTC),
            subject="x",
            sender="a@b.c",
            recipients=("m@x.y",),
            labels=("Shipping",),
            body_hash=body_hash("whatever"),
            source="api",
            date_provenance="internal_date",
        ),
        "whatever",
    )
    fresh = CorpusStore(tmp_path / "corpus")  # fresh resume cache
    stats = import_gmail(fake, fresh, id_to_name=NAMES, sleeper=lambda s: None)
    assert stats.skipped_present == 1
    assert not [c for c in fake.calls if c.startswith("get_message")]


def test_retry_after_hint_ceiling_pinned(tmp_path: Path) -> None:
    # the 60 s CEILING on server hints is a documented decision — pinned
    from gmail_labeler.gmail_errors import GmailRateLimitedError

    slept: list[float] = []
    fake = FakeGmailClient(messages=[FakeMessage(id="aaa", eml=_eml())])
    fake.fail("get_message", GmailRateLimitedError("slow down", retry_after_s=300.0))
    import_gmail(
        fake,
        store_at(tmp_path),
        id_to_name=NAMES,
        sleeper=slept.append,
        max_attempts=2,
    )
    assert slept and max(slept) <= 60.0 and 60.0 in slept


def test_max_attempts_below_one_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_attempts must be >= 1"):
        import_gmail(
            FakeGmailClient(),
            store_at(tmp_path),
            id_to_name=NAMES,
            max_attempts=0,
            sleeper=lambda s: None,
        )


def test_logs_never_contain_body_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # invariant #5 as a TEST: this loop is the first bulk log path
    import logging as _logging

    marker = "SECRET-BODY-MARKER-8831"
    eml = (
        b"Subject: x\r\nDate: Sun, 30 Oct 2026 10:00:00 +0000\r\n\r\n" + marker.encode()
    )
    fake = FakeGmailClient(messages=[FakeMessage(id="aaa", eml=eml)])
    with caplog.at_level(_logging.DEBUG):
        import_gmail(fake, store_at(tmp_path), id_to_name=NAMES, sleeper=lambda s: None)
    assert marker not in caplog.text


# ---- #61 progress callbacks (seam: engine on_page/on_message) ----
# The silence problem: a first-run import of a decade-scale mailbox runs
# minutes-to-hours with zero output. The fix is opt-in callbacks, not engine
# I/O (CODING-STANDARDS: pure counts out, adapters print). #62's rich bar
# consumes the SAME seam.


def test_import_gmail_progress_callbacks_default_to_none(tmp_path: Path) -> None:
    # #61: the seam is opt-in AT THE SIGNATURE — a non-None
    # default would wire a renderer into every caller without asking (and a
    # truthy sentinel would make the engine's `is not None` guards fire on
    # every page forever). Pinned on inspect.signature, not on prose.
    # Companion: a callback-free call behaves exactly as before the seam.
    import inspect

    sig = inspect.signature(import_gmail)
    assert sig.parameters["on_page"].default is None
    assert sig.parameters["on_message"].default is None

    fake = FakeGmailClient(messages=[FakeMessage(id="aaa", eml=_eml())])
    stats = import_gmail(fake, store_at(tmp_path), id_to_name=NAMES)
    assert stats.scanned == 1 and stats.written == 1
    assert stats.failed == []


def test_on_page_fires_once_per_completed_page_with_correct_counts(
    tmp_path: Path,
) -> None:
    fake = FakeGmailClient(
        messages=[FakeMessage(id=f"5{i:02x}", eml=_eml(f"M{i}")) for i in range(5)],
        page_size=2,
    )
    snaps: list[ProgressSnapshot] = []
    stats = import_gmail(
        fake, store_at(tmp_path), id_to_name=NAMES, on_page=snaps.append
    )
    # three pages of 2+2+1: exactly one snapshot per completed page,
    # counts monotonic and exact at each fire
    scanned = [s.scanned for s in snaps]
    assert scanned == [2, 4, 5]
    assert [s.written for s in snaps] == [2, 4, 5]
    final = snaps[-1]
    assert (
        final.scanned,
        final.written,
        final.skipped_present,
        final.skipped_draft_chat,
        final.retried,
        final.failed_count,
    ) == (
        stats.scanned,
        stats.written,
        stats.skipped_present,
        stats.skipped_draft_chat,
        stats.retried,
        len(stats.failed),
    )


def test_on_message_events_match_outcome_classes_exactly(
    tmp_path: Path,
) -> None:
    # outcome vocabulary mirrors the loop's branches (#61): 'written',
    # 'present' (skip-present), 'policy_skip' (DRAFT/CHAT ingest layer),
    # 'failed'. One fixture row per class, asserted EXACTLY (ids + order):
    # a silent class swap must not survive.
    from gmail_labeler.corpus_record import CorpusRecord, body_hash

    store = store_at(tmp_path)
    store.put(
        CorpusRecord(
            id="b0b",
            date=datetime(2026, 7, 15, tzinfo=UTC),
            subject="x",
            sender="a@b.c",
            recipients=("m@x.y",),
            labels=("Shipping",),
            body_hash=body_hash("seeded"),
            source="api",
            date_provenance="internal_date",
        ),
        "seeded",
    )

    class OneFailing(FakeGmailClient):
        def get_message(self, message_id: str):  # type: ignore[no-untyped-def]
            if message_id == "fee":
                raise classify_status(404)  # permanent: record-and-continue
            return super().get_message(message_id)

    fake = OneFailing(
        messages=[
            FakeMessage(id="AAA", eml=_eml("A")),  # uppercase stub: the
            # event must carry the normalized (store-key) id (#61)
            FakeMessage(id="b0b", eml=_eml("P")),  # already in the store
            FakeMessage(id="dad", eml=_eml("D"), label_ids=("INBOX", "DRAFT")),
            FakeMessage(id="fee", eml=_eml("F")),
        ]
    )
    events: list[tuple[str, str]] = []
    stats = import_gmail(
        fake,
        store,
        id_to_name=NAMES,
        sleeper=lambda s: None,
        on_message=lambda mid, outcome: events.append((mid, outcome)),
    )
    assert events == [
        ("aaa", "written"),
        ("b0b", "present"),  # has()-pre-check skip
        ("dad", "policy_skip"),
        ("fee", "failed"),
    ]
    assert stats.scanned == 4 and stats.written == 1
    assert stats.skipped_present == 1 and stats.skipped_draft_chat == 1
    assert [fid for fid, _ in stats.failed] == ["fee"]


def test_bound_hit_fires_exactly_one_final_page_snapshot(tmp_path: Path) -> None:
    # the bound return is NOT a completed page, but the operator must still
    # see final counts before the summary (#61): exactly one snapshot at the
    # bound, none after — a second fire would double-count under #62's bar
    fake = FakeGmailClient(
        messages=[FakeMessage(id=f"5{i:02x}", eml=_eml(f"M{i}")) for i in range(5)],
        page_size=2,
    )
    snaps: list[ProgressSnapshot] = []
    stats = import_gmail(
        fake,
        store_at(tmp_path),
        id_to_name=NAMES,
        max_messages=3,
        on_page=snaps.append,
    )
    assert [s.scanned for s in snaps] == [2, 3]  # page 1 done, then bound
    assert snaps[-1].written == stats.written == 3


def test_page_fetch_failure_return_fires_final_snapshot(tmp_path: Path) -> None:
    # the '<page>' sentinel return must carry the failed count to the
    # operator too (#61): the run stopped early, the last line says so
    fake = FakeGmailClient(messages=[FakeMessage(id="aaa", eml=_eml())])
    fake.fail("list_messages", classify_status(503))
    snaps: list[ProgressSnapshot] = []
    stats = import_gmail(
        fake,
        store_at(tmp_path),
        id_to_name=NAMES,
        max_attempts=1,
        sleeper=lambda s: None,
        on_page=snaps.append,
    )
    assert len(snaps) == 1
    assert snaps[0].scanned == 0
    assert snaps[0].failed_count == 1  # the <page> sentinel, counted
    assert len(stats.failed) == 1


def test_concurrent_present_fires_present_event_and_count(tmp_path: Path) -> None:
    # 'present' has TWO sources (#61 vocabulary): the has()-pre-check and a
    # record appearing between the check and put() (crash-retry race). The
    # fake store reproduces the race: has() says no, put() reports present.
    # Mutation pin: dropping the elif-present branch leaves the count at 0.
    from gmail_labeler.corpus_store import CorpusStore

    class RacyStore(CorpusStore):
        def has(self, message_id: str) -> bool:
            return False  # pre-check always misses

        def put(self, record: object, body: str) -> bool:
            return False  # ... but the row is there by write time

    fake = FakeGmailClient(messages=[FakeMessage(id="aaa", eml=_eml())])
    events: list[tuple[str, str]] = []
    stats = import_gmail(
        fake,
        RacyStore(tmp_path / "corpus"),
        id_to_name=NAMES,
        on_message=lambda mid, outcome: events.append((mid, outcome)),
    )
    assert events == [("aaa", "present")]
    assert stats.skipped_present == 1 and stats.written == 0


def test_noop_run_fires_nothing(tmp_path: Path) -> None:
    # max_messages<=0 is an explicit no-op: no page was scanned, no failure
    # happened — firing a zero snapshot would make #62's bar render a phantom
    # completed page (#61 design: the ONE path that stays silent)
    fake = FakeGmailClient(messages=[FakeMessage(id="aaa", eml=_eml())])
    fires: list[object] = []
    stats = import_gmail(
        fake,
        store_at(tmp_path),
        id_to_name=NAMES,
        max_messages=0,
        on_page=fires.append,
        on_message=lambda mid, outcome: fires.append((mid, outcome)),
    )
    assert fires == []
    assert stats.scanned == 0


def test_progress_snapshot_is_frozen() -> None:
    # callbacks cannot mutate the run's accounting (#61): the value object
    # refuses assignment, so a renderer bug corrupts its own printout only
    import dataclasses

    snap = ProgressSnapshot(
        scanned=1,
        written=1,
        skipped_present=0,
        skipped_draft_chat=0,
        retried=0,
        failed_count=0,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.scanned = 99  # type: ignore[misc]
    # slots=True is part of the contract too (removing
    # it is otherwise suite-green): no per-instance attribute dict
    assert hasattr(ProgressSnapshot, "__slots__")
    assert not hasattr(snap, "__dict__")


def test_raising_progress_callback_propagates(tmp_path: Path) -> None:
    # fail-loud posture, pinned (#61): the engine does NOT catch callback
    # exceptions. A broken progress renderer is a defect to surface — and
    # resume is structural, so the stopped run is simply re-run. Wrapping
    # either call in try/except would silently swallow operator blindness.
    fake = FakeGmailClient(messages=[FakeMessage(id="aaa", eml=_eml())])

    def boom_page(snap: ProgressSnapshot) -> None:
        raise RuntimeError("page renderer died")

    with pytest.raises(RuntimeError, match="page renderer died"):
        import_gmail(fake, store_at(tmp_path), id_to_name=NAMES, on_page=boom_page)

    def boom_message(message_id: str, outcome: str) -> None:
        raise RuntimeError("message renderer died")

    with pytest.raises(RuntimeError, match="message renderer died"):
        import_gmail(
            fake, store_at(tmp_path / "c2"), id_to_name=NAMES, on_message=boom_message
        )


def test_empty_body_is_a_deliberate_record(tmp_path: Path) -> None:
    # deepseek claimed a contradiction with _raw_nonempty; DISPOSED as a
    # false positive: empty BODY text is legitimate attachment-only mail
    # (the wire guard rejects empty RAW — a different thing). Pinned intent.
    eml = b"Subject: x\r\nDate: Sun, 30 Oct 2026 10:00:00 +0000\r\n\r\n"
    fake = FakeGmailClient(messages=[FakeMessage(id="aaa", eml=eml)])
    stats = import_gmail(
        fake, store_at(tmp_path), id_to_name=NAMES, sleeper=lambda s: None
    )
    assert stats.written == 1  # label signal survives a body-less mail


# ---- Sync Cursor birth-once (ADR-0008, ticket #72) --------------------------


def _cursor_path(store: CorpusStore) -> Path:
    return store.root / SIDECAR_CURSOR


def test_import_births_cursor_from_the_newest_first_stub(tmp_path: Path) -> None:
    # the sync-guide seed: the FIRST (newest) stub's historyId. Distinct
    # per-stub values make a last-stub read observable — the uniform default
    # would hide it (fake docstring).
    fake = FakeGmailClient(
        messages=[
            FakeMessage(id="aaa", eml=_eml("One"), history_id=900),
            FakeMessage(id="bbb", eml=_eml("Two"), history_id=100),
        ],
        current_history_id=900,
    )
    store = store_at(tmp_path)
    import_gmail(fake, store, id_to_name=NAMES, sleeper=lambda s: None)
    born = store.read_cursor()
    assert born is not None and born.history_id == 900  # the FIRST stub wins
    # the page seed saves the quota unit: no profile call at all
    assert "get_profile" not in fake.calls


def test_import_profile_fallback_precedes_first_ingestion(tmp_path: Path) -> None:
    # the CRITICAL ordering (ADR-0008): every seed — page OR profile — is
    # captured BEFORE any message is ingested. A profile fallback taken after
    # page processing would skip label changes made in between; this pins the
    # call sequence on the fake's log (stub_history_id=False is the
    # absent-tolerant quadrant that forces the fallback).
    fake = FakeGmailClient(
        messages=[FakeMessage(id="aaa", eml=_eml("One"))],
        current_history_id=777,
        stub_history_id=False,
    )
    store = store_at(tmp_path)
    import_gmail(fake, store, id_to_name=NAMES, sleeper=lambda s: None)
    profile_at = fake.calls.index("get_profile")
    first_ingest_at = next(
        i for i, c in enumerate(fake.calls) if c.startswith("get_message:")
    )
    assert profile_at < first_ingest_at
    assert fake.calls.count("get_profile") == 1  # ONE call, not a per-page leak
    born = store.read_cursor()
    assert born is not None and born.history_id == 777


def test_import_negative_wire_seed_falls_back_then_refuses(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # a negative historyId is a wire lie the ledger refuses: an unusable
    # PAGE seed takes the guide-ordered profile fallback, and only a profile
    # seed that is ALSO unusable degrades loudly (never an untyped
    # ValueError crash at the CLI). The import stays healthy; the corpus
    # stays birth-eligible.
    fake = FakeGmailClient(
        messages=[FakeMessage(id="aaa", eml=_eml("One"), history_id=-5)],
        current_history_id=-5,
    )
    store = store_at(tmp_path)
    with caplog.at_level(logging.WARNING, logger="gmail_labeler.gmail_import"):
        stats = import_gmail(fake, store, id_to_name=NAMES, sleeper=lambda s: None)
    assert stats.written == 1 and not stats.failed
    assert "get_profile" in fake.calls  # the fallback got its turn
    assert store.read_cursor() is None
    assert any(
        r.name == "gmail_labeler.gmail_import"
        and "no usable historyId seed" in r.getMessage()
        for r in caplog.records
    )

    # a healthy profile rescues an unusable page seed
    fake2 = FakeGmailClient(
        messages=[FakeMessage(id="bbb", eml=_eml("Two"), history_id=-5)],
        current_history_id=800,
    )
    store2 = CorpusStore(tmp_path / "corpus2")
    import_gmail(fake2, store2, id_to_name=NAMES, sleeper=lambda s: None)
    born = store2.read_cursor()
    assert born is not None and born.history_id == 800

    # 0 is as unusable as a negative: history ids count from 1, and a
    # startHistoryId=0 ledger would make the first sync die 400
    fake3 = FakeGmailClient(
        messages=[FakeMessage(id="ccc", eml=_eml("Three"), history_id=0)],
        current_history_id=0,
    )
    store3 = CorpusStore(tmp_path / "corpus3")
    import_gmail(fake3, store3, id_to_name=NAMES, sleeper=lambda s: None)
    assert store3.read_cursor() is None


def test_import_zero_wire_seed_falls_back_to_profile(tmp_path: Path) -> None:
    # history ids count from 1, so a page seed of 0 is a wire lie like any
    # negative: it must take the profile fallback rather than birth a
    # 0-cursor the first sync would 400 over — this pins the guard at
    # <= 0, not < 0
    fake = FakeGmailClient(
        messages=[FakeMessage(id="aaa", eml=_eml("One"), history_id=0)],
        current_history_id=800,
    )
    store = store_at(tmp_path)
    stats = import_gmail(fake, store, id_to_name=NAMES, sleeper=lambda s: None)
    assert stats.written == 1 and not stats.failed
    assert "get_profile" in fake.calls  # the fallback got its turn
    born = store.read_cursor()
    assert born is not None and born.history_id == 800


def test_import_seed_capture_attempted_once_across_pages(tmp_path: Path) -> None:
    # the "ONE call, not a per-page leak" claim, pinned: with the fallback
    # forced on EVERY page (stubs lack historyId) and the profile permanently
    # down, a per-page seed attempt would spend a quota unit per page — the
    # seeding_done latch must hold it to exactly one
    fake = FakeGmailClient(
        messages=[
            FakeMessage(id="aaa", eml=_eml("One")),
            FakeMessage(id="bbb", eml=_eml("Two")),
        ],
        current_history_id=777,
        stub_history_id=False,
        page_size=1,
    )
    fake.fail("get_profile", GmailPermanentError("profile down", status=400))
    store = store_at(tmp_path)
    stats = import_gmail(fake, store, id_to_name=NAMES, sleeper=lambda s: None)
    assert stats.written == 2  # both pages ingested
    assert fake.calls.count("get_profile") == 1
    assert store.read_cursor() is None  # no seed, no cursor


def test_import_empty_mailbox_still_births_from_profile(tmp_path: Path) -> None:
    fake = FakeGmailClient(messages=[], current_history_id=42)
    store = store_at(tmp_path)
    import_gmail(fake, store, id_to_name=NAMES, sleeper=lambda s: None)
    cur = store.read_cursor()
    assert cur is not None and cur.history_id == 42


def test_import_relabel_import_window_never_advances_the_cursor(
    tmp_path: Path,
) -> None:
    # THE ADR-0008 TRAP, executable (AC #3/#4): import → Backfill → import
    # with no sync between. Import #1 births the lower bound L; the mailbox
    # moves on (relabels + new mail); import #2 must leave the cursor
    # BYTE-IDENTICAL so the next sync's window still covers the Backfill.
    # The naive "refresh every run" version passes every other test — this
    # is the pin that kills it.
    fake = FakeGmailClient(
        messages=[FakeMessage(id="aaa", eml=_eml("One"), history_id=900)],
        current_history_id=900,
    )
    store = store_at(tmp_path)
    import_gmail(fake, store, id_to_name=NAMES, sleeper=lambda s: None)
    born = _cursor_path(store).read_bytes()
    assert b'"history_id": 900' in born  # the lower bound is really on disk

    # the Backfill window: mailbox activity between the two imports
    fake.messages["aaa"] = FakeMessage(
        id="aaa", eml=_eml("One"), label_ids=("L1",), history_id=900
    )
    fake.messages["ccc"] = FakeMessage(id="ccc", eml=_eml("Three"), history_id=950)
    fake.order.append("ccc")
    fake.current_history_id = 950

    stats = import_gmail(fake, store, id_to_name=NAMES, sleeper=lambda s: None)
    assert stats.written == 1  # the new mail still lands...
    assert _cursor_path(store).read_bytes() == born  # untouched, byte-for-byte


def test_import_with_live_cursor_skips_the_profile_call(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # birth-when-absent means the whole seed capture is skipped when a cursor
    # exists — even in the fallback quadrant, so a warm import spends zero
    # quota on cursor-adjacent state (it never advances, never re-reads) and
    # stays silent (no spurious birth warning over a healthy ledger)
    fake = FakeGmailClient(
        messages=[FakeMessage(id="aaa", eml=_eml("One"))],
        current_history_id=777,
        stub_history_id=False,
    )
    store = store_at(tmp_path)
    import_gmail(fake, store, id_to_name=NAMES, sleeper=lambda s: None)
    assert fake.calls.count("get_profile") == 1
    fake.messages["ccc"] = FakeMessage(id="ccc", eml=_eml("Three"))
    fake.order.append("ccc")
    fake.current_history_id = 999
    with caplog.at_level(logging.WARNING, logger="gmail_labeler.gmail_import"):
        import_gmail(fake, store, id_to_name=NAMES, sleeper=lambda s: None)
    assert fake.calls.count("get_profile") == 1  # no second seed capture
    assert not [
        r
        for r in caplog.records
        if r.name == "gmail_labeler.gmail_import"
        and "no usable historyId seed" in r.getMessage()
    ]  # a warm import has nothing to warn about at the cursor seam
    born = store.read_cursor()
    assert born is not None and born.history_id == 777  # never advanced


def test_import_invalid_cursor_fails_loud_never_rebirths(tmp_path: Path) -> None:
    # an existing cursor that does not parse is corruption, not absence: the
    # run dies typed (CorpusError → CLI exit 5) BEFORE ingesting, and the
    # garbage stays on disk for a human — never silently overwritten by a
    # fresh birth (the ADR's never-silent-re-birth rule at the import seam)
    fake = FakeGmailClient(
        messages=[FakeMessage(id="aaa", eml=_eml("One"), history_id=900)],
        current_history_id=900,
    )
    store = store_at(tmp_path)
    store.root.mkdir(parents=True)
    garbage = "{ not json"
    _cursor_path(store).write_text(garbage, encoding="utf-8")
    with pytest.raises(CorpusError, match="sync cursor"):
        import_gmail(fake, store, id_to_name=NAMES, sleeper=lambda s: None)
    assert _cursor_path(store).read_text(encoding="utf-8") == garbage
    # died BEFORE ingesting anything (the seed gate sits above the stub loop)
    assert list(store.iter_records()) == []
    assert not store.get_body("aaa")


def test_import_profile_failure_degrades_loudly_not_fatally(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # the cursor is ADDITIVE: a permanently failing profile fallback must not
    # kill an otherwise-healthy import (existing import behavior unchanged) —
    # it warns, leaves no cursor, and the corpus stays birth-eligible
    fake = FakeGmailClient(
        messages=[FakeMessage(id="aaa", eml=_eml("One"))],
        current_history_id=777,
        stub_history_id=False,
    )
    fake.fail("get_profile", GmailPermanentError("profile unavailable", status=400))
    store = store_at(tmp_path)
    with caplog.at_level(logging.WARNING, logger="gmail_labeler.gmail_import"):
        stats = import_gmail(fake, store, id_to_name=NAMES, sleeper=lambda s: None)
    assert stats.written == 1 and not stats.failed  # the import itself is fine
    assert store.read_cursor() is None  # no cursor, no fabricated seed
    assert any(
        r.name == "gmail_labeler.gmail_import"
        and "no usable historyId seed" in r.getMessage()
        for r in caplog.records
    )  # the birth-refused warning itself, not any cursor-shaped log line

    # and the NEXT import still gets its birth chance (birth-when-absent is
    # not consumed by a failed attempt)
    import_gmail(fake, store, id_to_name=NAMES, sleeper=lambda s: None)
    assert store.read_cursor() is not None


def test_import_cursor_write_fault_is_fatal_not_degraded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the ADR note's asymmetry, pinned: seed unavailability degrades (the
    # test above), a cursor WRITE fault stays fatal — this passes with the
    # write unguarded today and kills any future try/except downgrade
    fake = FakeGmailClient(
        messages=[FakeMessage(id="aaa", eml=_eml("One"), history_id=900)],
        current_history_id=900,
    )
    store = store_at(tmp_path)

    def boom(cursor: SyncCursor) -> None:
        raise CorpusError("simulated write fault")

    monkeypatch.setattr(store, "write_cursor", boom)
    with pytest.raises(CorpusError, match="simulated write fault"):
        import_gmail(fake, store, id_to_name=NAMES, sleeper=lambda s: None)
    assert store.read_cursor() is None  # no cursor file, no half-claim


def test_import_clock_stamps_the_born_cursor(tmp_path: Path) -> None:
    # last_sync is birth time, tz-aware UTC, from the injected clock (the
    # sleeper's sibling seam — no wall-clock reads in tests)
    born_at = datetime(2026, 11, 4, 9, 30, tzinfo=UTC)
    fake = FakeGmailClient(
        messages=[FakeMessage(id="aaa", eml=_eml("One"), history_id=50)],
        current_history_id=50,
    )
    store = store_at(tmp_path)
    import_gmail(
        fake,
        store,
        id_to_name=NAMES,
        sleeper=lambda s: None,
        clock=lambda: born_at,
    )
    assert store.read_cursor() == SyncCursor(history_id=50, last_sync=born_at)
