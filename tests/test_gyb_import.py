from __future__ import annotations

import sqlite3
from datetime import UTC
from pathlib import Path

import pytest

from gmail_labeler.corpus_store import CorpusStore
from gmail_labeler.gyb_import import (
    GybImportError,
    GybProgressSnapshot,
    GybRowOutcome,
    import_gyb,
    read_gyb_index,
)
from gmail_labeler.sync_cursor import SIDECAR_CURSOR


def make_gyb(root: Path, rows: list[tuple[str, str, list[str]]]) -> Path:
    """rows: (uid, 'YYYY-MM-DD HH:MM:SS', labels) -> msg-db + .eml files."""
    root.mkdir(parents=True, exist_ok=True)
    db = root / "msg-db.sqlite"
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE messages (
            message_num INTEGER PRIMARY KEY,
            message_filename TEXT,
            message_internaldate TEXT
        );
        CREATE TABLE labels (
            message_num INTEGER, label TEXT, UNIQUE(message_num, label)
        );
        CREATE TABLE uids (message_num INTEGER PRIMARY KEY, uid TEXT);
        """
    )
    for i, (uid, date, labels) in enumerate(rows, start=1):
        rel = f"2026/7/15/{uid}.eml"
        eml = root / rel
        eml.parent.mkdir(parents=True, exist_ok=True)
        eml.write_bytes(
            b"Subject: mail " + uid.encode() + b"\r\nFrom: s@x.com\r\n"
            b"To: me@x.com\r\nDate: Sun, 30 Oct 2026 10:00:00 +0000\r\n"
            b"Content-Type: text/plain\r\n\r\nbody " + uid.encode()
        )
        con.execute("INSERT INTO messages VALUES (?,?,?)", (i, rel, date))
        con.execute("INSERT INTO uids VALUES (?,?)", (i, uid))
        con.executemany("INSERT INTO labels VALUES (?,?)", [(i, lab) for lab in labels])
    con.commit()
    con.close()
    return db


@pytest.fixture
def gyb(tmp_path: Path) -> Path:
    make_gyb(
        tmp_path,
        [
            ("aaaa", "2026-07-15 23:48:51", ["INBOX", "UNREAD", "Work/Woodworking"]),
            ("bbbb", "2026-07-16 10:00:00", ["CATEGORY_PROMOTIONS", "Money/Bills"]),
            # localized system name (non-English GYB export) passes unless
            # declared — pinned below via system_labels_extra
            ("cccc", "2026-07-17 09:00:00", ["INKASSIE", "Friends"]),
        ],
    )
    return tmp_path


def test_index_reads_joined_rows_in_date_order(gyb: Path) -> None:
    rows = list(read_gyb_index(gyb / "msg-db.sqlite"))
    assert [r.id for r in rows] == ["aaaa", "bbbb", "cccc"]
    a = rows[0]
    assert a.labels == ("Work/Woodworking",)  # system tokens filtered in name
    # space (canonical uppercase equality verified against a real corpus)
    assert a.when.year == 2026 and a.when.tzinfo is UTC
    assert a.eml_relpath.endswith(".eml")


def test_index_flags_draft_chat_rows_exact_case(tmp_path: Path) -> None:
    # ticket #32: the raw-token exclusion flag is computed
    # BEFORE _keep_label filtering, exact-case on the canonical uppercase
    # ids — a lowercase user label "chat"/"draft" is user content, never
    # the system token (export's id-exact precedent, test_export.py)
    make_gyb(
        tmp_path,
        [
            ("aaaa", "2026-07-15 10:00:00", ["DRAFT", "Money/Purchases"]),
            ("bbbb", "2026-07-15 10:01:00", ["CHAT", "Friends"]),
            ("cccc", "2026-07-15 10:02:00", ["INBOX", "Work"]),
            ("dddd", "2026-07-15 10:03:00", ["Friends", "chat", "draft"]),
        ],
    )
    rows = {r.id: r for r in read_gyb_index(tmp_path / "msg-db.sqlite")}
    assert rows["aaaa"].excluded_draft_chat
    assert rows["bbbb"].excluded_draft_chat
    assert not rows["cccc"].excluded_draft_chat
    assert not rows["dddd"].excluded_draft_chat


def test_import_rejects_draft_chat_rows(tmp_path: Path) -> None:
    # THE repro from #17's review (ticket #32): a DRAFT/CHAT
    # row used to import with the system token silently stripped — the
    # contamination invisible. Now rejected at ingest: counted, never
    # stored, never a failure (a policy decision, not a defect)
    make_gyb(
        tmp_path,
        [
            ("aaaa", "2026-07-15 10:00:00", ["DRAFT", "Money/Purchases"]),
            ("bbbb", "2026-07-15 10:01:00", ["CHAT", "Friends"]),
            ("cccc", "2026-07-15 10:02:00", ["INBOX", "Work"]),
        ],
    )
    store = CorpusStore(tmp_path / "corpus")
    stats = import_gyb(tmp_path, store)
    assert {r.id for r in store.iter_records()} == {"cccc"}
    assert stats.scanned == 3 and stats.written == 1
    assert stats.skipped_draft_chat == 2
    assert not stats.failed


def test_import_keeps_lowercase_user_lookalikes(tmp_path: Path) -> None:
    # exact-case posture (ticket #32): "chat"/"draft" as USER
    # labels are content — the rows import with them kept verbatim
    make_gyb(
        tmp_path,
        [
            ("aaaa", "2026-07-15 10:00:00", ["Friends", "chat"]),
            ("bbbb", "2026-07-15 10:01:00", ["draft", "Work"]),
        ],
    )
    store = CorpusStore(tmp_path / "corpus")
    stats = import_gyb(tmp_path, store)
    assert stats.written == 2 and stats.skipped_draft_chat == 0
    recs = {r.id: r for r in store.iter_records()}
    assert recs["aaaa"].labels == ("Friends", "chat")  # sorted, byte-stable
    assert recs["bbbb"].labels == ("Work", "draft")


def test_skip_present_precedes_draft_chat(tmp_path: Path) -> None:
    # mirror of export's ordering (store.has BEFORE the policy skip,
    # ticket #32): a resume run over already-present DRAFT
    # mail counts present, not draft_chat — the id-set cursor answers first
    from datetime import datetime  # UTC is module-level

    from gmail_labeler.corpus_record import CorpusRecord, body_hash

    make_gyb(tmp_path, [("aaaa", "2026-07-15 10:00:00", ["DRAFT", "Work"])])
    store = CorpusStore(tmp_path / "corpus")
    store.put(
        CorpusRecord(
            id="aaaa",
            date=datetime(2026, 7, 15, 10, 0, tzinfo=UTC),
            subject="seed",
            sender="s@x.com",
            recipients=("me@x.com",),
            labels=("Work",),
            body_hash=body_hash("seed body"),
            source="api",
            date_provenance="internal_date",
            thread_id="",
        ),
        "seed body",
    )
    stats = import_gyb(tmp_path, store)
    assert stats.skipped_present == 1 and stats.skipped_draft_chat == 0


def test_max_messages_holds_on_rejected_rows(tmp_path: Path) -> None:
    # rejected rows consume scan budget (ticket #32): the
    # bound stops the stream AT max_messages, not past it — the same
    # per-path discipline export's bottom-of-loop bound enforces
    make_gyb(
        tmp_path,
        [(f"{n:04d}", f"2026-07-15 10:{n:02d}:00", ["DRAFT"]) for n in range(1, 6)],
    )
    store = CorpusStore(tmp_path / "corpus")
    stats = import_gyb(tmp_path, store, max_messages=3)
    assert stats.scanned == 3
    assert stats.skipped_draft_chat == 3
    assert stats.written == 0


def test_max_messages_holds_on_failed_rows(tmp_path: Path) -> None:
    # pre-existing hole (ticket #32 reviews): the bound was ABSENT on the
    # per-row failure paths, so an all-failing prefix scanned past
    # max_messages — ONE bottom-of-loop check covers every path
    rows = [
        (n, f"2026/7/15/{n:04x}.eml", f"2026-07-15 {n % 24:02d}:00:00")
        for n in range(1, 8)
    ]
    gyb = _mini_db(tmp_path, rows)
    # NO .eml files written: every read fails, nothing is ever stored
    stats = import_gyb(gyb, CorpusStore(tmp_path / "corpus"), max_messages=3)
    assert stats.scanned == 3
    assert len(stats.failed) == 3


def test_escape_stops_run_even_for_rejected_rows(tmp_path: Path) -> None:
    # fail-closed for DB-sourced paths is unconditional for every row NOT
    # already in the corpus (deepseek review): the containment guard runs
    # BEFORE the policy-rejection branch, so a DRAFT row with an escaping
    # message_filename aborts the whole run even though its .eml is never
    # read
    from gmail_labeler.gyb_import import GybImportError

    gyb = tmp_path / "gyb"
    gyb.mkdir()  # the escaping relpath references no folder
    con = sqlite3.connect(gyb / "msg-db.sqlite")
    con.executescript(
        "CREATE TABLE messages (message_num INTEGER PRIMARY KEY,"
        " message_filename TEXT, message_internaldate TEXT);"
        "CREATE TABLE labels (message_num INTEGER, label TEXT);"
        "CREATE TABLE uids (message_num INTEGER PRIMARY KEY, uid TEXT);"
        "INSERT INTO messages VALUES (1, '../../../secret.eml',"
        " '2026-07-15 10:00:00');"
        "INSERT INTO uids VALUES (1, 'aa');"
        "INSERT INTO labels VALUES (1, 'DRAFT');"
    )
    con.commit()
    con.close()
    store = CorpusStore(tmp_path / "corpus")
    with pytest.raises(GybImportError, match="escapes"):
        import_gyb(gyb, store)


def test_present_row_with_escape_skips_not_aborts(tmp_path: Path) -> None:
    # skip-present precedence over the guard (base behavior, pinned): a
    # row already in the corpus is answered from the id-set BEFORE any
    # path question is asked — resume never aborts on a stored id's row
    from datetime import datetime

    from gmail_labeler.corpus_record import CorpusRecord, body_hash

    gyb = tmp_path / "gyb"
    gyb.mkdir()
    con = sqlite3.connect(gyb / "msg-db.sqlite")
    con.executescript(
        "CREATE TABLE messages (message_num INTEGER PRIMARY KEY,"
        " message_filename TEXT, message_internaldate TEXT);"
        "CREATE TABLE labels (message_num INTEGER, label TEXT);"
        "CREATE TABLE uids (message_num INTEGER PRIMARY KEY, uid TEXT);"
        "INSERT INTO messages VALUES (1, '../../../secret.eml',"
        " '2026-07-15 10:00:00');"
        "INSERT INTO uids VALUES (1, 'aa');"
        "INSERT INTO labels VALUES (1, 'Work');"
    )
    con.commit()
    con.close()
    store = CorpusStore(tmp_path / "corpus")
    store.put(
        CorpusRecord(
            id="aa",
            date=datetime(2026, 7, 15, 10, 0, tzinfo=UTC),
            subject="seed",
            sender="s@x.com",
            recipients=("me@x.com",),
            labels=("Work",),
            body_hash=body_hash("b"),
            source="api",
            date_provenance="internal_date",
            thread_id="",
        ),
        "b",
    )
    stats = import_gyb(gyb, store)  # NO raise: skip-present answers first
    assert stats.skipped_present == 1


def test_import_writes_normalized_records(gyb: Path, tmp_path: Path) -> None:
    store = CorpusStore(tmp_path / "corpus")
    stats = import_gyb(gyb, store)
    assert stats.written == 3
    recs = {r.id: r for r in store.iter_records()}
    assert recs["bbbb"].labels == ("Money/Bills",)
    # group_concat order is SQL grouping order, not insertion order (see
    # read_gyb_index docstring) — compare as sets
    assert set(recs["cccc"].labels) == {"INKASSIE", "Friends"}  # undeclared:
    # localized system name passes through — documented leak posture, pinned
    assert store.get_body("aaaa") == "body aaaa"
    assert all(r.source == "gyb" for r in recs.values())
    assert all(r.thread_id == "" for r in recs.values())  # never guessed
    # GYB stamps its own source on the record contract (the folder-
    # corrected internal-date) — distinct from the two API provenances
    assert all(r.date_provenance == "gyb_internaldate" for r in recs.values())


def test_system_labels_extra_localizes_the_filter(gyb: Path, tmp_path: Path) -> None:
    store = CorpusStore(tmp_path / "corpus")
    import_gyb(gyb, store, system_labels_extra=frozenset({"INKASSIE"}))
    recs = {r.id: r for r in store.iter_records()}
    assert recs["cccc"].labels == ("Friends",)


def test_declared_localized_token_never_rejects_rows(tmp_path: Path) -> None:
    # pins the --system-labels help claim: a DECLARED localized equivalent
    # of DRAFT (ENTWURF = German) is stripped from the label SET but does
    # NOT trigger row rejection — rejection is canonical-tokens-only
    make_gyb(tmp_path, [("aaaa", "2026-07-15 10:00:00", ["ENTWURF", "Work"])])
    store = CorpusStore(tmp_path / "corpus")
    stats = import_gyb(tmp_path, store, system_labels_extra=frozenset({"ENTWURF"}))
    assert stats.written == 1 and stats.skipped_draft_chat == 0
    rec = next(iter(store.iter_records()))
    assert rec.labels == ("Work",)  # token stripped, row kept


def test_resume_skips_present_without_touching_disk(gyb: Path, tmp_path: Path) -> None:
    store = CorpusStore(tmp_path / "corpus")
    import_gyb(gyb, store, max_messages=2)
    stats = import_gyb(gyb, store)
    assert stats.written == 1  # the two already-imported were skip-present
    assert stats.skipped_present == 2


def test_missing_eml_fails_that_message_only(gyb: Path, tmp_path: Path) -> None:
    (gyb / "2026/7/15/bbbb.eml").unlink()
    store = CorpusStore(tmp_path / "corpus")
    stats = import_gyb(gyb, store)
    assert [i for i, _ in stats.failed] == ["bbbb"]
    assert stats.written == 2


def test_db_is_never_written(tmp_path: Path) -> None:
    db = make_gyb(tmp_path / "b", [("aaaa", "2026-07-15 00:00:00", ["INBOX"])])
    before = db.read_bytes()
    store = CorpusStore(tmp_path / "c")
    import_gyb(tmp_path / "b", store)
    assert db.read_bytes() == before  # mode=ro is not optional


def test_schema_drift_is_a_loud_abort(tmp_path: Path) -> None:
    db = tmp_path / "msg-db.sqlite"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE messages (message_num INTEGER, message_filename TEXT,"
        " message_internaldate INTEGER)"
    )
    con.execute("CREATE TABLE labels (message_num INTEGER, label TEXT)")
    con.execute("CREATE TABLE uids (message_num INTEGER, uid TEXT)")
    con.execute("INSERT INTO messages VALUES (1, 'x.eml', 1790000000)")
    con.execute("INSERT INTO uids VALUES (1, 'aa')")
    con.commit()
    con.close()
    from gmail_labeler.gyb_import import GybImportError

    with pytest.raises(GybImportError, match="message_internaldate"):
        list(read_gyb_index(db))


def test_bad_uid_fails_only_that_record(gyb: Path, tmp_path: Path) -> None:
    # corrupt one uid to a path-escaping non-hex value IN THE DB
    con = sqlite3.connect(gyb / "msg-db.sqlite")
    con.execute("UPDATE uids SET uid = '../escape' WHERE uid = 'cccc'")
    con.commit()
    con.close()
    store = CorpusStore(tmp_path / "corpus")
    stats = import_gyb(gyb, store)
    assert dict(stats.failed)["../escape"].startswith("record shape")
    assert stats.written == 2


def test_corrupt_db_is_typed_not_raw_traceback(tmp_path: Path) -> None:
    from gmail_labeler.gyb_import import GybImportError, read_gyb_index

    (tmp_path / "msg-db.sqlite").write_bytes(b"not a database at all")
    with pytest.raises(GybImportError, match="database"):
        list(read_gyb_index(tmp_path / "msg-db.sqlite"))


def test_foreign_schema_is_typed(tmp_path: Path) -> None:
    import sqlite3

    from gmail_labeler.gyb_import import GybImportError, read_gyb_index

    con = sqlite3.connect(tmp_path / "msg-db.sqlite")
    con.execute("CREATE TABLE something_else (x INTEGER)")
    con.commit()
    con.close()
    with pytest.raises(GybImportError, match="database read failed"):
        list(read_gyb_index(tmp_path / "msg-db.sqlite"))


def test_fractional_seconds_tolerated(tmp_path: Path) -> None:
    import sqlite3

    from gmail_labeler.gyb_import import read_gyb_index

    con = sqlite3.connect(tmp_path / "msg-db.sqlite")
    con.executescript(
        "CREATE TABLE messages (message_num INTEGER PRIMARY KEY,"
        " message_filename TEXT, message_internaldate TEXT);"
        "CREATE TABLE labels (message_num INTEGER, label TEXT);"
        "CREATE TABLE uids (message_num INTEGER PRIMARY KEY, uid TEXT);"
        "INSERT INTO messages VALUES (1, '2026/7/15/a.eml',"
        " '2026-07-15 23:48:51.123456');"
        "INSERT INTO uids VALUES (1, 'a');"
    )
    con.commit()
    con.close()
    rows = list(read_gyb_index(tmp_path / "msg-db.sqlite"))
    assert rows[0].when.microsecond == 123456 and not rows[0].date_corrected


def test_folder_date_authority_corrects_local_stamps(tmp_path: Path) -> None:
    # backup box at UTC+10: stamp says next-day 02:00, folder (UTC) rules
    import sqlite3

    from gmail_labeler.gyb_import import read_gyb_index

    con = sqlite3.connect(tmp_path / "msg-db.sqlite")
    con.executescript(
        "CREATE TABLE messages (message_num INTEGER PRIMARY KEY,"
        " message_filename TEXT, message_internaldate TEXT);"
        "CREATE TABLE labels (message_num INTEGER, label TEXT);"
        "CREATE TABLE uids (message_num INTEGER PRIMARY KEY, uid TEXT);"
        "INSERT INTO messages VALUES (1, '2026/7/15/a.eml',"
        " '2026-07-16 02:00:00');"
        "INSERT INTO uids VALUES (1, 'a');"
    )
    con.commit()
    con.close()
    rows = list(read_gyb_index(tmp_path / "msg-db.sqlite"))
    assert rows[0].when.day == 15 and rows[0].when.hour == 2
    assert rows[0].date_corrected


def test_uid_gap_stops_the_run(tmp_path: Path) -> None:
    import sqlite3

    import pytest

    from gmail_labeler.gyb_import import GybImportError, read_gyb_index

    con = sqlite3.connect(tmp_path / "msg-db.sqlite")
    con.executescript(
        "CREATE TABLE messages (message_num INTEGER PRIMARY KEY,"
        " message_filename TEXT, message_internaldate TEXT);"
        "CREATE TABLE labels (message_num INTEGER, label TEXT);"
        "CREATE TABLE uids (message_num INTEGER PRIMARY KEY, uid TEXT);"
        "INSERT INTO messages VALUES (1, '2026/7/15/a.eml',"
        " '2026-07-15 10:00:00');"
        "INSERT INTO uids VALUES (1, 'a');"
        "INSERT INTO messages VALUES (2, '2026/7/15/b.eml',"
        " '2026-07-15 11:00:00');"  # no uid row: corrupt index
    )
    con.commit()
    con.close()
    with pytest.raises(GybImportError, match="gap"):
        list(read_gyb_index(tmp_path / "msg-db.sqlite"))


def test_filename_escape_stops_the_run(tmp_path: Path) -> None:
    import sqlite3

    import pytest

    from gmail_labeler.corpus_store import CorpusStore
    from gmail_labeler.gyb_import import GybImportError, import_gyb

    gyb = tmp_path / "gyb"
    (gyb / "2026/7/15").mkdir(parents=True)
    (tmp_path / "secret.eml").write_bytes(b"Subject: s\r\n\r\nsteal me")
    con = sqlite3.connect(gyb / "msg-db.sqlite")
    con.executescript(
        "CREATE TABLE messages (message_num INTEGER PRIMARY KEY,"
        " message_filename TEXT, message_internaldate TEXT);"
        "CREATE TABLE labels (message_num INTEGER, label TEXT);"
        "CREATE TABLE uids (message_num INTEGER PRIMARY KEY, uid TEXT);"
        "INSERT INTO messages VALUES (1, '../../../secret.eml',"
        " '2026-07-15 10:00:00');"
        "INSERT INTO uids VALUES (1, 'aa');"
    )
    con.commit()
    con.close()
    store = CorpusStore(tmp_path / "corpus")
    with pytest.raises(GybImportError, match="escapes") as exc:
        import_gyb(gyb, store)
    assert exc.value.stats is not None  # deepseek NIT: partial state attached
    assert not (tmp_path / "corpus" / "records.jsonl").exists()  # nothing read in


def test_engine_max_messages_zero_is_noop(tmp_path: Path) -> None:
    from gmail_labeler.corpus_store import CorpusStore
    from gmail_labeler.gyb_import import import_gyb

    stats = import_gyb(tmp_path, CorpusStore(tmp_path / "c"), max_messages=0)
    assert stats.scanned == 0 and stats.written == 0


def test_corrected_rows_already_present_do_not_trigger_note(tmp_path: Path) -> None:
    # deepseek NIT: the count means "corrected INTO the corpus", not
    # "seen while scanning" — a pure-resume run must stay quiet
    import sqlite3

    from gmail_labeler.corpus_store import CorpusStore
    from gmail_labeler.gyb_import import import_gyb

    gyb = tmp_path / "gyb"
    (gyb / "2026/7/15").mkdir(parents=True)
    (gyb / "2026/7/15" / "a.eml").write_bytes(
        b"Subject: x\r\nDate: Wed, 15 Jul 2026 02:00:00 +0000\r\n\r\nhi"
    )
    con = sqlite3.connect(gyb / "msg-db.sqlite")
    con.executescript(
        "CREATE TABLE messages (message_num INTEGER PRIMARY KEY,"
        " message_filename TEXT, message_internaldate TEXT);"
        "CREATE TABLE labels (message_num INTEGER, label TEXT);"
        "CREATE TABLE uids (message_num INTEGER PRIMARY KEY, uid TEXT);"
        "INSERT INTO messages VALUES (1, '2026/7/15/a.eml',"
        " '2026-07-16 02:00:00');"  # disagrees with folder date
        "INSERT INTO uids VALUES (1, 'aa');"
        "INSERT INTO labels VALUES (1, 'Work');"
    )
    con.commit()
    con.close()
    store = CorpusStore(tmp_path / "corpus")
    first = import_gyb(gyb, store)
    assert first.written == 1 and first.date_corrected == 1
    store2 = CorpusStore(tmp_path / "corpus")  # fresh resume cache
    second = import_gyb(gyb, store2)
    assert second.skipped_present == 1 and second.date_corrected == 0


def test_store_abort_carries_partial_counts(tmp_path: Path) -> None:
    # deepseek NIT: a store-side abort (CorpusError under the hood) must
    # read like every other exit 5 — wrapped typed, counts attached
    import sqlite3

    import pytest

    from gmail_labeler.corpus_store import CorpusStore
    from gmail_labeler.gyb_import import GybImportError, import_gyb

    gyb = tmp_path / "gyb"
    (gyb / "2026/7/15").mkdir(parents=True)
    for name in ("a", "b"):
        (gyb / "2026/7/15" / f"{name}.eml").write_bytes(
            b"Subject: x\r\nDate: Wed, 15 Jul 2026 10:00:00 +0000\r\n\r\nhi"
        )
    con = sqlite3.connect(gyb / "msg-db.sqlite")
    con.executescript(
        "CREATE TABLE messages (message_num INTEGER PRIMARY KEY,"
        " message_filename TEXT, message_internaldate TEXT);"
        "CREATE TABLE labels (message_num INTEGER, label TEXT);"
        "CREATE TABLE uids (message_num INTEGER PRIMARY KEY, uid TEXT);"
        "INSERT INTO messages VALUES (1, '2026/7/15/a.eml',"
        " '2026-07-15 10:00:00');"
        "INSERT INTO messages VALUES (2, '2026/7/15/b.eml',"
        " '2026-07-15 11:00:00');"
        "INSERT INTO uids VALUES (1, 'aa'); INSERT INTO uids VALUES (2, 'bb');"
    )
    con.commit()
    con.close()
    store = CorpusStore(tmp_path / "corpus")
    store.root.mkdir(parents=True)  # enforce_modes chmods, it never creates
    store.enforce_modes()
    (store.root / "records.jsonl").write_text(
        '{"broken": true, "mid": 1}\n', encoding="utf-8"
    )
    with pytest.raises(GybImportError, match="corpus store aborted") as exc:
        import_gyb(gyb, store)
    assert exc.value.stats is not None


def _mini_db(tmp_path: Path, rows: list[tuple[int, str, str]], uid_fmt: str = "%04x"):
    """rows: (num, relpath, stamp) — labels omitted; uids present for all."""
    import sqlite3

    gyb = tmp_path / "gyb"
    gyb.mkdir(exist_ok=True)
    con = sqlite3.connect(gyb / "msg-db.sqlite")
    con.executescript(
        "CREATE TABLE messages (message_num INTEGER PRIMARY KEY,"
        " message_filename TEXT, message_internaldate TEXT);"
        "CREATE TABLE labels (message_num INTEGER, label TEXT);"
        "CREATE TABLE uids (message_num INTEGER PRIMARY KEY, uid TEXT);"
    )
    for num, rel, stamp in rows:
        con.execute("INSERT INTO messages VALUES (?, ?, ?)", (num, rel, stamp))
        con.execute("INSERT INTO uids VALUES (?, ?)", (num, uid_fmt % num))
    con.commit()
    con.close()
    return gyb


def test_utc_minus8_earlier_day_corrected(tmp_path: Path) -> None:
    # qwen: backup box at UTC-8 — previous-DAY 18:00 stamp, folder rules
    from gmail_labeler.gyb_import import read_gyb_index

    _mini_db(tmp_path, [(1, "2026/7/15/a.eml", "2026-07-14 18:00:00")])
    (tmp_path / "gyb" / "2026/7/15").mkdir(parents=True)
    (tmp_path / "gyb" / "2026/7/15" / "a.eml").write_bytes(b"Subject: x\r\n\r\nb")
    rows = list(read_gyb_index(tmp_path / "gyb" / "msg-db.sqlite"))
    assert rows[0].when.day == 15 and rows[0].when.hour == 18
    assert rows[0].date_corrected and not rows[0].folder_unparsed


def test_unparsed_folder_counted_not_silent(tmp_path: Path) -> None:
    # qwen MINOR: the no-UTC-anchor row must be VISIBLE, never silent
    from gmail_labeler.corpus_store import CorpusStore
    from gmail_labeler.gyb_import import import_gyb

    gyb = _mini_db(tmp_path, [(1, "a.eml", "2026-07-14 18:00:00")])
    (tmp_path / "gyb" / "a.eml").write_bytes(b"Subject: x\r\n\r\nb")
    stats = import_gyb(gyb, CorpusStore(tmp_path / "corpus"))
    assert stats.written == 1 and stats.folder_unparsed == 1
    assert stats.date_corrected == 0


def test_symlink_escape_rejected(tmp_path: Path) -> None:
    # qwen: resolve() follows links out of root -> must be refused
    import pytest

    from gmail_labeler.corpus_store import CorpusStore
    from gmail_labeler.gyb_import import GybImportError, import_gyb

    outside = tmp_path / "out.eml"
    outside.write_bytes(b"Subject: x\r\n\r\nlink me")
    gyb = _mini_db(tmp_path, [(1, "2026/7/15/a.eml", "2026-07-15 10:00:00")])
    day = gyb / "2026/7/15"
    day.mkdir(parents=True)
    (day / "a.eml").symlink_to(outside)
    with pytest.raises(GybImportError, match="escapes"):
        import_gyb(gyb, CorpusStore(tmp_path / "corpus"))


# ---- deepseek independent-engine-pass pins ----


def test_correction_bounded_to_one_day(tmp_path: Path) -> None:
    # THE MAJOR: a 1999 folder must never move 2026 mail across years
    from gmail_labeler.gyb_import import read_gyb_index

    gyb = _mini_db(tmp_path, [(1, "1999/01/01/a.eml", "2026-07-15 10:00:00")])
    rows = list(read_gyb_index(gyb / "msg-db.sqlite"))
    r = rows[0]
    assert r.when.year == 2026 and not r.date_corrected and r.date_conflict


def test_short_year_folder_is_unparsed_not_corrected(tmp_path: Path) -> None:
    # '1/1/1/x.eml' is corruption, not a target date
    from gmail_labeler.gyb_import import read_gyb_index

    gyb = _mini_db(tmp_path, [(1, "1/1/1/a.eml", "2026-07-15 10:00:00")])
    r = next(iter(read_gyb_index(gyb / "msg-db.sqlite")))
    assert r.folder_unparsed and not r.date_corrected and r.when.year == 2026


def test_duplicate_uid_rows_stop_the_run(tmp_path: Path) -> None:
    import sqlite3

    import pytest

    from gmail_labeler.gyb_import import GybImportError, read_gyb_index

    # the stock schema's PK makes this unrepresentable; a hand-edited or
    # rebuilt msg-db (PK dropped) is exactly the corruption the check guards
    gyb = tmp_path / "gyb"
    gyb.mkdir()
    con = sqlite3.connect(gyb / "msg-db.sqlite")
    con.executescript(
        "CREATE TABLE messages (message_num INTEGER PRIMARY KEY,"
        " message_filename TEXT, message_internaldate TEXT);"
        "CREATE TABLE labels (message_num INTEGER, label TEXT);"
        "CREATE TABLE uids (message_num INTEGER, uid TEXT);"  # no PK: damaged
        "INSERT INTO messages VALUES (1, '2026/7/15/a.eml',"
        " '2026-07-15 10:00:00');"
        "INSERT INTO uids VALUES (1, 'aa'); INSERT INTO uids VALUES (1, 'cc');"
    )
    con.commit()
    con.close()
    with pytest.raises(GybImportError, match="duplicate message_num"):
        list(read_gyb_index(gyb / "msg-db.sqlite"))


def test_missing_db_is_typed_gyberror(tmp_path: Path) -> None:
    import pytest

    from gmail_labeler.gyb_import import GybImportError, read_gyb_index

    (tmp_path / "msg-db.sqlite").mkdir()  # a DIRECTORY named like the db
    with pytest.raises(GybImportError, match="not a file"):
        list(read_gyb_index(tmp_path / "msg-db.sqlite"))


def test_query_string_in_backup_path_opens_the_right_file(tmp_path: Path) -> None:
    # URI interpolation used to let '?' reroute the open (deepseek MINOR)
    from gmail_labeler.gyb_import import read_gyb_index

    (tmp_path / "q?x").mkdir()
    gyb = _mini_db(tmp_path / "q?x", [(1, "2026/7/15/a.eml", "2026-07-15 10:00:00")])
    (gyb / "2026/7/15").mkdir(parents=True)
    rows = list(read_gyb_index(gyb / "msg-db.sqlite"))
    assert len(rows) == 1


def test_labels_are_a_sorted_deduped_set(tmp_path: Path) -> None:
    import sqlite3

    from gmail_labeler.gyb_import import read_gyb_index

    gyb = _mini_db(tmp_path, [(1, "2026/7/15/a.eml", "2026-07-15 10:00:00")])
    con = sqlite3.connect(gyb / "msg-db.sqlite")
    con.executescript(
        "INSERT INTO labels VALUES (1, 'Work');"
        "INSERT INTO labels VALUES (1, 'Billing');"
        "INSERT INTO labels VALUES (1, 'Work');"  # duplicate row
    )
    con.commit()
    con.close()
    r = next(iter(read_gyb_index(gyb / "msg-db.sqlite")))
    assert r.labels == ("Billing", "Work")  # sorted + deduped, byte-stable


def test_max_messages_holds_on_skipped_rows(tmp_path: Path) -> None:
    # every row present: the skip-present continue used to bypass the bound
    from gmail_labeler.corpus_store import CorpusStore
    from gmail_labeler.gyb_import import import_gyb

    rows = [
        (n, f"2026/7/15/{n:04x}.eml", f"2026-07-15 {n % 24:02d}:00:00")
        for n in range(1, 11)
    ]
    gyb = _mini_db(tmp_path, rows)
    for _n, rel, _ in rows:
        f = gyb / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"Subject: x\r\n\r\nbody")
    store = CorpusStore(tmp_path / "corpus")
    import_gyb(gyb, store)  # first pass populates
    fresh = CorpusStore(tmp_path / "corpus")
    stats = import_gyb(gyb, fresh, max_messages=3)
    assert stats.scanned == 3 and stats.skipped_present == 3


def test_import_gyb_never_births_a_cursor(tmp_path: Path) -> None:
    # ADR-0008 AC #5, at the GYB seam: a backup snapshots messages, not the
    # event stream — import_gyb takes no client at all (structurally
    # birth-free), and this pins the absence of the ledger after a real run
    # (a stray birth would hand the next sync a fake consumed-baseline over
    # months of unseen drift)
    make_gyb(
        tmp_path / "gyb",
        [("aaaa", "2026-07-15 23:48:51", ["INBOX", "Work"])],
    )
    store = CorpusStore(tmp_path / "corpus")
    stats = import_gyb(tmp_path / "gyb", store, max_messages=None)
    assert stats.written == 1  # the import itself happened
    assert not (store.root / SIDECAR_CURSOR).exists()
    assert store.read_cursor() is None


# ---- #62 progress callbacks (the GYB twin of #61's Gmail seam) ----


def _store(tmp_path: Path) -> CorpusStore:
    return CorpusStore(tmp_path / "corpus")


def test_import_gyb_progress_callbacks_default_to_none() -> None:
    # the seam is opt-in AT THE SIGNATURE (mirror of the #61 pin): a
    # non-None default would wire a renderer into every caller unasked
    import inspect

    sig = inspect.signature(import_gyb)
    assert sig.parameters["on_page"].default is None
    assert sig.parameters["on_row"].default is None


def test_on_row_fires_per_scanned_row_with_store_key_ids_and_verdicts(
    tmp_path: Path,
) -> None:
    # uppercase DB id → normalized (store-key) in the callback, like #61's
    # on_message; all four verdicts exercised in date order
    make_gyb(
        tmp_path,
        [
            ("AAAA", "2026-07-15 10:00:00", ["INBOX"]),  # written
            ("bbbb", "2026-07-15 11:00:00", ["DRAFT"]),  # policy_skip
            ("cccc", "2026-07-15 12:00:00", ["INBOX"]),  # failed (no .eml)
        ],
    )
    (tmp_path / "2026/7/15/cccc.eml").unlink()
    fires: list[tuple[str, str]] = []
    stats = import_gyb(
        tmp_path, _store(tmp_path), on_row=lambda i, o: fires.append((i, o))
    )
    assert stats.written == 1 and stats.skipped_draft_chat == 1 and stats.failed
    assert fires == [("aaaa", "written"), ("bbbb", "policy_skip"), ("cccc", "failed")]

    # resume run: the written row answers 'present' from the id-set
    # (invariant #2's corpus twin); the DRAFT row was NEVER stored, so the
    # policy rejections repeat (skip-present only outranks policy for rows
    # actually resident), and the failed row retries its unreadable .eml
    fires2: list[tuple[str, str]] = []
    import_gyb(tmp_path, _store(tmp_path), on_row=lambda i, o: fires2.append((i, o)))
    assert fires2 == [("aaaa", "present"), ("bbbb", "policy_skip"), ("cccc", "failed")]


def test_on_page_cadence_fires_per_page_and_once_on_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gmail_labeler.gyb_import as gyb_import

    monkeypatch.setattr(gyb_import, "GYB_PROGRESS_PAGE", 2)
    make_gyb(
        tmp_path,
        [(f"a{i:x}", f"2026-07-15 {10 + i:02d}:00:00", ["INBOX"]) for i in range(5)],
    )
    snaps: list[GybProgressSnapshot] = []
    import_gyb(tmp_path, _store(tmp_path), on_page=snaps.append)
    # LEADING fire (total known before row one) + cadence + completion
    assert [s.scanned for s in snaps] == [0, 2, 4, 5]
    assert [s.total for s in snaps] == [5, 5, 5, 5]  # exact, every fire
    assert snaps[-1].written == 5 and snaps[-1].failed_count == 0


def test_leading_snapshot_makes_a_short_run_determinate(tmp_path: Path) -> None:
    # the #62 review MINOR, pinned: a run SHORTER than one cadence page
    # still gets the exact total on its very first snapshot — 'determinate'
    # from row zero, not from the first 500-row fire
    make_gyb(tmp_path, [("aaaa", "2026-07-15 10:00:00", ["INBOX"])])
    snaps: list[GybProgressSnapshot] = []
    import_gyb(tmp_path, _store(tmp_path), on_page=snaps.append)
    assert snaps[0].scanned == 0 and snaps[0].total == 1


def test_on_page_bound_return_fires_final_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the max_messages return is a durable completion (#61's twin posture):
    # the last snapshot carries the bounded counts and the FULL exact total
    import gmail_labeler.gyb_import as gyb_import

    monkeypatch.setattr(gyb_import, "GYB_PROGRESS_PAGE", 999)
    make_gyb(
        tmp_path,
        [(f"a{i:x}", f"2026-07-15 {10 + i:02d}:00:00", ["INBOX"]) for i in range(5)],
    )
    snaps: list[GybProgressSnapshot] = []
    stats = import_gyb(tmp_path, _store(tmp_path), max_messages=3, on_page=snaps.append)
    assert stats.scanned == 3
    assert [s.scanned for s in snaps] == [0, 3]  # leading + bound return
    assert all(s.total == 5 for s in snaps)  # the FULL exact total, both fires


def test_on_page_noop_max_messages_fires_nothing(tmp_path: Path) -> None:
    make_gyb(tmp_path, [("aaaa", "2026-07-15 10:00:00", ["INBOX"])])
    snaps: list[GybProgressSnapshot] = []
    rows: list[tuple[str, str]] = []
    stats = import_gyb(
        tmp_path,
        _store(tmp_path),
        max_messages=0,
        on_page=snaps.append,
        on_row=lambda i, o: rows.append((i, o)),
    )
    assert stats.scanned == 0 and snaps == [] and rows == []


def test_empty_backup_fires_one_final_snapshot(tmp_path: Path) -> None:
    # zero-row backup: leading AND completion fires land, total exact at 0
    make_gyb(tmp_path, [])
    snaps: list[GybProgressSnapshot] = []
    import_gyb(tmp_path, _store(tmp_path), on_page=snaps.append)
    assert [(s.scanned, s.total) for s in snaps] == [(0, 0), (0, 0)]


def test_aborted_run_fires_only_the_leading_snapshot(tmp_path: Path) -> None:
    # an escaping filename aborts the whole run: the ONLY snapshot is the
    # leading one (truthful: scanned=0, integrity-verified total) — no
    # completion fire, the CLI's abort echo carries the durable counts
    gyb = tmp_path / "gyb"
    (gyb / "2026/7/15").mkdir(parents=True)
    (tmp_path / "secret.eml").write_bytes(b"Subject: s\r\n\r\nx")
    con = sqlite3.connect(gyb / "msg-db.sqlite")
    con.executescript(
        "CREATE TABLE messages (message_num INTEGER PRIMARY KEY,"
        " message_filename TEXT, message_internaldate TEXT);"
        "CREATE TABLE labels (message_num INTEGER, label TEXT);"
        "CREATE TABLE uids (message_num INTEGER PRIMARY KEY, uid TEXT);"
        "INSERT INTO messages VALUES (1, '../../../secret.eml',"
        " '2026-07-15 10:00:00');"
        "INSERT INTO uids VALUES (1, 'aa');"
    )
    con.commit()
    con.close()
    snaps: list[GybProgressSnapshot] = []
    with pytest.raises(GybImportError, match="escapes"):
        import_gyb(gyb, _store(tmp_path), on_page=snaps.append)
    assert [(s.scanned, s.total) for s in snaps] == [(0, 1)]  # leading only


def test_gyb_progress_snapshot_is_frozen_slots_ints_only() -> None:
    # the #61 discipline, twin-pinned: frozen, slots, ints-only (a renderer
    # can neither mutate the run nor hold a live window into it, and no
    # body or subject CAN ride a field that only accepts int)
    import dataclasses

    snap = GybProgressSnapshot(
        scanned=1,
        written=1,
        skipped_present=0,
        skipped_draft_chat=0,
        failed_count=0,
        total=9,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.scanned = 99  # type: ignore[misc]
    assert hasattr(GybProgressSnapshot, "__slots__")
    assert not hasattr(snap, "__dict__")
    assert all(f.type == "int" for f in dataclasses.fields(snap))


def test_gyb_row_outcome_vocabulary_matches_import_outcome() -> None:
    # one verdict vocabulary, two engines: the duplicated Literal cannot
    # drift (the #32 one-policy posture, type-level)
    from typing import get_args

    from gmail_labeler.gmail_import import ImportOutcome

    assert set(get_args(GybRowOutcome)) == set(get_args(ImportOutcome))


def test_raising_progress_callbacks_propagate(tmp_path: Path) -> None:
    # fail-loud, twin-pinned (#61): the engine does NOT catch callback
    # exceptions — resume is structural, a stopped run re-runs
    make_gyb(
        tmp_path,
        [(f"a{i:x}", f"2026-07-15 {10 + i:02d}:00:00", ["INBOX"]) for i in range(3)],
    )

    def boom_page(snap: GybProgressSnapshot) -> None:
        raise RuntimeError("page boom")

    with pytest.raises(RuntimeError, match="page boom"):
        import_gyb(tmp_path, _store(tmp_path), on_page=boom_page)

    def boom_row(message_id: str, outcome: str) -> None:
        raise RuntimeError("row boom")

    with pytest.raises(RuntimeError, match="row boom"):
        import_gyb(tmp_path, _store(tmp_path), on_row=boom_row)


def test_on_total_fires_once_with_exact_count_before_first_row(tmp_path: Path) -> None:
    # read_gyb_index seam: the total is known (and exact for this read
    # transaction) BEFORE the first row yields — never mid-stream
    make_gyb(
        tmp_path,
        [(f"a{i:x}", f"2026-07-15 {10 + i:02d}:00:00", ["INBOX"]) for i in range(4)],
    )
    totals: list[int] = []
    rows = read_gyb_index(tmp_path / "msg-db.sqlite", on_total=totals.append)
    assert totals == []  # not fired until iteration begins
    first = next(rows)
    assert totals == [4]  # exact count, before the first row
    assert first.id == "a0"
    assert list(rows)  # drain


def test_on_total_not_fired_on_corrupt_index(tmp_path: Path) -> None:
    # the integrity gap aborts BEFORE on_total: a renderer never gets a
    # total it cannot trust
    make_gyb(tmp_path, [("aaaa", "2026-07-15 10:00:00", ["INBOX"])])
    con = sqlite3.connect(tmp_path / "msg-db.sqlite")
    con.execute("DELETE FROM uids")  # open the join gap
    con.commit()
    con.close()
    totals: list[int] = []
    with pytest.raises(GybImportError, match="gap"):
        list(read_gyb_index(tmp_path / "msg-db.sqlite", on_total=totals.append))
    assert totals == []
