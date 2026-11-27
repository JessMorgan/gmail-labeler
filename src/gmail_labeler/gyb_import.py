"""GYB backup import (GLOSSARY: GYB Import; corpus source ``gyb``).

Reads a Got Your Back backup — msg-db.sqlite (READ-ONLY URI: a misconfigured
import can never mutate someone's only backup) joined as
``uids.uid`` = Gmail message id (verified against a real corpus),
``messages.message_filename`` = the ``.eml`` path relative to the
backup root, ``messages.message_internaldate`` = Gmail timestamp AS WRITTEN BY GYB:
a naive 'YYYY-MM-DD HH:MM:SS' string in the backup machine's LOCAL time
(GYB's folder tree, by contrast, is UTC). This module therefore treats the
FOLDER DATE (year/month/day in message_filename) as authoritative and
corrects the stamp's date to it — the day is what temporal splits
(invariant #7) depend on; the H:M:S may be off by the backup machine's
zone. Bodies go through the SAME shared MIME path as the Gmail import
(invariant #4: one parser, no per-source drift).

Label names arrive in Gmail's NAME space; verified corpus shows system
labels exactly as the canonical uppercase tokens (the id==name equality
documented in labels.py holds for this data path — GYB's backup path
stores system labels by id; its 73-locale labellang affects RESTORE, not
the backup DB). ``system_labels_extra`` exists for hand-edited or derived
exports where localized tokens CAN appear; a token list you maintain is
safer than this module guessing.

Corpus-wide exclusion (ticket #32, mirrors export's ingest layer): rows
whose RAW label tokens carry DRAFT or CHAT (labels.EXCLUDED_CORPUS_LABEL_IDS)
are rejected at import, never stored. Localized equivalents declared via
``system_labels_extra`` (e.g. INKASSIE) do NOT trigger row rejection —
there is no way to know which localized token means DRAFT — the same
"token list you maintain is safer than guessing" posture as the label-SET
filter above, and the verified corpus stores the canonical tokens anyway.
A user label literally named "DRAFT" in the NAME space is already treated
as the system token by ``_keep_label`` (labels.py's over-inclusion
trade-off), but the delta must be said plainly: ``_keep_label`` dropped
only the TOKEN from an imported row; this policy drops the WHOLE MESSAGE.

Backups are read as POSIX trees (Windows-made backslash filenames
are out of scope; split('/') finds no date shape and read_bytes finds no file).
A full-run read transaction (BEGIN) keeps counts and stream on ONE
snapshot; the price is a SHARED LOCK held for the whole import: run it
after GYB has finished, or GYB's own writes will hit 'database is locked'
(release comes when the read stream closes, not per row).

Resume is structural (store id-set skip-present), crash-retry harmless,
and a corrupt index STOPS the run — identical posture to the Gmail import.

Progress (#62): like the Gmail engine this one computes counts and hands
frozen snapshots to optional callbacks (on_page/on_row, GLOSSARY: Progress
Seam); ALL rendering is the CLI adapter's duty (CODING-STANDARDS: pure
counts out, adapters print). The snapshot's ``total`` is the exact index
count of the run's own read transaction — the one determinate total in the
acquisition pair.
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

from .corpus_record import CorpusRecord, body_hash
from .corpus_store import CorpusError, CorpusStore
from .labels import EXCLUDED_CORPUS_LABEL_IDS, is_system_label_id
from .mime_extract import parse_mime

log = logging.getLogger("gmail_labeler.gyb")

DB_FILENAME = "msg-db.sqlite"
_LABEL_SEP = "\x1f"

_QUERY = (
    "SELECT u.uid, m.message_filename, m.message_internaldate,"
    " group_concat(l.label, ?)"
    " FROM messages m"
    " JOIN uids u ON u.message_num = m.message_num"
    " LEFT JOIN labels l ON l.message_num = m.message_num"
    " GROUP BY m.message_num, u.uid, m.message_filename, m.message_internaldate"
    " ORDER BY m.message_internaldate, u.uid"
)


@dataclass(frozen=True, slots=True)
class GybRow:
    id: str
    eml_relpath: str
    when: datetime  # tz-aware UTC (folder-date-corrected; see module docstring)
    labels: tuple[str, ...]  # content labels only (system/extra filtered)
    excluded_draft_chat: bool  # RAW label tokens carry DRAFT/CHAT (ticket #32):
    # row-level corpus rejection, computed before _keep_label (module docstring)
    date_corrected: bool  # stamp's date fixed to the folder (zone skew <= 1 day)
    folder_unparsed: bool  # filename lacks the year/month/day shape:
    # NO UTC anchor exists for this row; the machine-local day is kept
    date_conflict: bool  # folder/stamp disagree by MORE than a day:
    # provenance broken (corruption, not time zones) — stamp kept, loud


@dataclass
class GybImportStats:
    scanned: int = 0
    written: int = 0
    skipped_present: int = 0
    skipped_draft_chat: int = 0  # ingest-layer policy rejections (ticket #32:
    # mirrors GmailImportStats — a decision counted, never a defect)
    date_corrected: int = 0  # rows whose stamp was fixed to the folder (<= 1 day)
    folder_unparsed: int = 0  # rows imported with NO UTC anchor (odd filename)
    date_conflict: int = 0  # folder/stamp disagree > 1 day: provenance broken
    failed: list[tuple[str, str]] = field(default_factory=list)

    @property
    def failed_ids(self) -> list[str]:
        return [i for i, _ in self.failed]


# GYB row verdicts — the SAME four tokens as gmail_import.ImportOutcome: one
# verdict vocabulary, two engines (ticket #32's "two ingest layers, one
# policy" posture). The alias is duplicated rather than imported so the
# offline GYB path never pulls the API-client import stack; equality is
# pinned by test_gyb_row_outcome_vocabulary_matches_import_outcome, so the
# duplication cannot drift.
GybRowOutcome = Literal["written", "present", "policy_skip", "failed"]

# on_page cadence: mirrors the Gmail import's 500-stub API pages
# (gmail_client maxResults=500) so both twins' coarse fires cover roughly
# the same amount of work. Tests shrink it via monkeypatch, not a parameter:
# the cadence is the engine's own rhythm, not caller policy.
GYB_PROGRESS_PAGE = 500


@dataclass(frozen=True, slots=True)
class GybProgressSnapshot:
    """Immutable count view handed to the #62 GYB progress callbacks — the
    twin of gmail_import.ProgressSnapshot under the same discipline: frozen,
    slots, ints-only, constructed fresh at every fire (a callback can
    neither mutate the run's accounting nor hold a live reference into it).
    Counts ONLY — message ids ride on_row, never here — and both are
    metadata, never content (invariant #5), so the engine stays I/O-free.

    ``total`` is the EXACT message count of the backup's read snapshot:
    COUNT(*) taken inside the same read transaction, pinned equal to the
    joined set by the index-integrity check. It is the one honest
    determinate total in the acquisition pair — the reason the GYB bar may
    show a percentage while the Gmail bar must not (resultSizeEstimate is a
    documented rough estimate and never crosses any seam)."""

    scanned: int
    written: int
    skipped_present: int
    skipped_draft_chat: int
    failed_count: int
    total: int


class GybImportError(Exception):
    """The backup is unreadable or its schema drifted — a loud whole-run
    stop (exit 5), never a silent partial import. Separate posture: rows
    whose UTC anchor is UNCONFIRMED are imported anyway, loudly (stats +
    CLI NOTE): 'folder_unparsed' has no folder anchor at all, while
    'date_conflict' has two anchors (the gmtime folder and the local-clock
    stamp) pointing at different days — a hand-moved file makes the folder
    the liar, a corrupt clock makes the stamp the liar, and neither side
    can be trusted blindly, so the raw stamp is kept and flagged.
    Distinct from incidental
    ValueErrors (real defects) which must NOT be laundered into it.

    ``stats`` is attached when a run aborts mid-loop, so the CLI can report
    what was durably imported before the stop (deepseek partial-state NIT).
    """

    stats: GybImportStats | None = None


def _parse_internaldate(raw: object) -> datetime:
    """GYB writes message_internaldate as 'YYYY-MM-DD HH:MM:SS'; some GYB
    versions/tools leave a microsecond tail ('.ffffff') whenever epoch-ms
    are non-zero (0 occurrences in the verified corpus — tolerated as
    version drift, not observed behavior). The string is the BACKUP
    MACHINE'S LOCAL time; callers must reconcile it against the UTC folder
    date. Anything unparseable is schema drift -> raise."""
    if not isinstance(raw, str):
        raise GybImportError(f"unexpected message_internaldate {type(raw).__name__}")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    raise GybImportError(f"unparseable message_internaldate {raw!r}")


def _folder_utc_date(relpath: str) -> date | None:
    """The GYB tree is '<year>/<month>/<day>/<hexid>.eml' in UTC (gmtime).
    A 4-digit, plausible (>= 1900) year is REQUIRED: '1/1/1/x.eml' is
    corruption or hand-editing, not a folder to correct a stamp toward."""
    parts = relpath.split("/")
    if len(parts) < 4 or len(parts[0]) != 4:
        return None
    try:
        parsed = date(int(parts[0]), int(parts[1]), int(parts[2]))
    except ValueError:
        return None
    return parsed if parsed.year >= 1900 else None


def _keep_label(name: str, system_labels_extra: frozenset[str]) -> bool:
    return (
        bool(name) and name not in system_labels_extra and not is_system_label_id(name)
    )


def read_gyb_index(
    db_path: Path,
    *,
    system_labels_extra: frozenset[str] = frozenset(),
    on_total: Callable[[int], None] | None = None,
) -> Iterator[GybRow]:
    """Stream the backup index ordered by the RAW stamp (on non-UTC backup
    machines that ordering is the machine's local clock, and rows can
    cross corrected-day boundaries out of order — harmless: resume is
    id-set based and corpus order is not a training feature). The DB is
    opened read-only; a malformed schema is
    a loud abort, not a silent partial read. Labels are returned as a
    SORTED, DEDUPED set (byte-stable records; GYB's own storage carries no
    meaningful label ordering, and SQLite aggregate order is arbitrary).

    ``on_total`` (#62, opt-in) fires EXACTLY ONCE, after the integrity
    checks and before the first row yields, with the exact COUNT(*) taken
    inside the same read transaction — the seam's one determinate total.
    An unreadable or corrupt index raises before it fires: a renderer never
    gets a total it cannot trust."""
    if not db_path.is_file():
        # typed like every other unreadable backup (a DIRECTORY named
        # msg-db.sqlite says 'not a file' honestly; the CLI pre-check stays)
        raise GybImportError(f"backup database missing or not a file: {db_path}")
    try:
        # as_uri(): exact percent-encoding — raw interpolation let a '?' or
        # '#' in the backup path silently open a DIFFERENT file (deepseek)
        con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error as e:
        # honest observation only: a -wal file can coexist with a fine
        # read (deepseek retracted the 'live WAL breaks reads' claim — it
        # was their fixture's missing column); do NOT diagnose with it
        hint = (
            " [note: a -wal file exists beside the backup]"
            if (db_path.parent / (db_path.name + "-wal")).exists()
            else ""
        )
        raise GybImportError(
            f"database unreadable ({type(e).__name__}){hint}"
        ) from None
    try:
        # ONE read snapshot: counts and stream must see the same database
        # (a mid-run writer commit used to fake a 'corrupt index' abort)
        con.isolation_level = None  # autocommit; we drive the transaction
        con.execute("BEGIN")
        total = con.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        joined = con.execute(
            "SELECT COUNT(DISTINCT m.message_num) FROM messages m"
            " JOIN uids u ON u.message_num = m.message_num"
        ).fetchone()[0]
        dup_uids = con.execute(
            "SELECT COUNT(*) - COUNT(DISTINCT message_num) FROM uids"
        ).fetchone()[0]
        if dup_uids:
            # duplicate uid rows pass the gap check yet import one .eml
            # under two ids
            raise GybImportError(
                f"uids table has {dup_uids} duplicate message_num rows"
            )
        # integrity is checked one direction only: ORPHAN uid rows
        # (message_num absent from messages) are silently invisible to the
        # INNER JOIN — harmless (nothing to import), deliberately not an
        # abort (deepseek NIT)
        if joined != total:
            # index integrity: silent INNER-JOIN drops would undercount the
            # corpus with no signal — this posture STOPS on a corrupt index
            raise GybImportError(
                f"uids/messages gap: {total - joined} of {total} messages"
                " have no uid row (corrupt backup index)"
            )
        if on_total is not None:
            # after BOTH integrity checks, before the first yield: the
            # number is exact for THIS read transaction or the run never
            # renders a total (#62)
            on_total(total)
        cur = con.execute(_QUERY, (_LABEL_SEP,))
        for uid, fname, idate, labels_raw in cur:
            if not isinstance(uid, str) or not isinstance(fname, str):
                raise GybImportError("schema drift: uid/filename must be TEXT")
            when = _parse_internaldate(idate)
            corrected = False
            conflict = False
            folder = _folder_utc_date(fname)
            unparsed = folder is None
            if folder is not None and when.date() != folder:
                # Zone skew between a machine-local stamp and the UTC
                # folder is AT MOST ±1 day (|offset| < 24 h). Wider
                # disagreement is broken provenance: correcting across it
                # could move a record YEARS (deepseek engine pass: a 1999
                # folder vs 2026 mail crossing the temporal split with a
                # 'zone skew' label). Keep the stamp; make it loud below.
                if abs((when.date() - folder).days) <= 1:
                    when = when.replace(
                        year=folder.year, month=folder.month, day=folder.day
                    )
                    corrected = True
                else:
                    conflict = True
            raw_labels = (
                labels_raw.split(_LABEL_SEP) if isinstance(labels_raw, str) else []
            )
            # corpus-wide exclusion (ticket #32, mirrors export's ingest
            # layer): exact-case intersection on the RAW split tokens,
            # BEFORE _keep_label — the row still yields; rejection happens
            # in the import loop so scanned/skipped counts stay honest
            excluded = bool(EXCLUDED_CORPUS_LABEL_IDS.intersection(raw_labels))
            # label SET semantics made explicit: sorted + deduped, so the
            # stored line is byte-stable despite SQLite's arbitrary
            # aggregate order and any duplicate rows (deepseek MINOR)
            labels = tuple(
                sorted({n for n in raw_labels if _keep_label(n, system_labels_extra)})
            )
            yield GybRow(
                id=uid,
                eml_relpath=fname,
                when=when,
                labels=labels,
                excluded_draft_chat=excluded,
                date_corrected=corrected,
                folder_unparsed=unparsed,
                date_conflict=conflict,
            )
    except sqlite3.Error as e:
        # corrupt file / foreign schema / locked: typed, not a raw traceback
        raise GybImportError(f"database read failed ({type(e).__name__})") from None
    finally:
        with contextlib.suppress(sqlite3.Error):  # release the read snapshot
            con.execute("COMMIT")
        con.close()


def import_gyb(
    gyb_root: Path,
    store: CorpusStore,
    *,
    max_messages: int | None = None,
    system_labels_extra: frozenset[str] = frozenset(),
    on_page: Callable[[GybProgressSnapshot], None] | None = None,
    on_row: Callable[[str, GybRowOutcome], None] | None = None,
) -> GybImportStats:
    """Import the backup into the corpus store. Returns counts + failures.

    Progress callbacks (#62, opt-in; the twin of #61's Gmail seam):
    ``on_page`` receives a fresh GybProgressSnapshot ONCE BEFORE the first
    row (the leading fire, carrying the exact total so even a short run is
    determinate from row zero), then every
    GYB_PROGRESS_PAGE scanned rows AND on every early-return path
    (max_messages bound hit; the generator exhausting normally), EXCEPT the
    ``max_messages <= 0`` no-op, which fires nothing. An aborted run (a
    raised GybImportError/CorpusError) fires nothing beyond the leading
    snapshot — the CLI's abort echo
    carries the durable counts, so a renderer never sees a completion that
    never happened. ``on_row`` receives (normalized id, verdict) per scanned
    row once the verdict is decided, from the GybRowOutcome vocabulary
    mirroring the loop's branches: 'written', 'present' (skip-present, both
    the has()-pre-check and a concurrent put=False), 'policy_skip'
    (DRAFT/CHAT ingest layer), 'failed'. The snapshot's ``total`` is the
    exact index count read inside the same transaction — the seam's one
    determinate total.

    Callbacks MUST NOT RAISE — the engine deliberately does NOT catch their
    exceptions (fail-loud, same posture as #61): a broken progress renderer
    is a defect to surface, and resume is structural (the id-set cursor) so
    a stopped run is simply re-run. Satisfying that contract is the
    CALLER's duty: the CLI bar closes its stderr rendering permanently on
    the first BrokenPipeError so its renderers never raise."""
    stats = GybImportStats()
    if max_messages is not None and max_messages <= 0:
        return stats  # explicit no-op, same boundary as the Gmail import
    db_path = gyb_root / DB_FILENAME
    root_resolved = gyb_root.resolve()
    # The exact total is captured once, inside read_gyb_index's read
    # transaction, and rides EVERY snapshot — never re-read, never estimated.
    total_rows = 0

    def _fire_page() -> None:
        # fresh value object per fire — no mutable-state leak to callbacks
        if on_page is not None:
            on_page(
                GybProgressSnapshot(
                    scanned=stats.scanned,
                    written=stats.written,
                    skipped_present=stats.skipped_present,
                    skipped_draft_chat=stats.skipped_draft_chat,
                    failed_count=len(stats.failed),
                    total=total_rows,
                )
            )

    def _capture_total(n: int) -> None:
        nonlocal total_rows
        total_rows = n
        # LEADING snapshot: the total is exact the moment the integrity
        # checks pass, so a short run (under one cadence page) still shows
        # its percentage from row zero — 'determinate' means from the
        # start, not from the first 500-row fire (#62 review)
        _fire_page()

    try:
        for row in read_gyb_index(
            db_path,
            system_labels_extra=system_labels_extra,
            on_total=_capture_total if on_page is not None else None,
        ):
            stats.scanned += 1
            mid = row.id.lower()  # ids normalize to lowercase (import-gmail too)
            if store.has(mid):
                # skip-present FIRST (invariant #2's corpus twin): a resume
                # run answers from the id-set before any policy or path
                # question is asked — pinned by two precedence tests
                stats.skipped_present += 1
                outcome: GybRowOutcome = "present"
            else:
                # containment guard BEFORE the policy branch (ticket #32
                # reviews): fail-closed for DB-sourced paths is
                # unconditional for every row NOT already in the corpus
                # (skip-present wins, invariant #2) — an escaping
                # message_filename aborts the whole run even on a row the
                # policy would reject (the corrupt index itself is the
                # defect; pinned by
                # test_escape_stops_run_even_for_rejected_rows)
                eml = (gyb_root / row.eml_relpath).resolve()
                if not eml.is_relative_to(root_resolved):
                    # FAIL-CLOSED whole-run (vs per-row failed for unreadable
                    # .eml): the DB's paths are untrusted input, the file
                    # contents are the user's own — deliberate asymmetry
                    # ('../' or absolute filenames must not read arbitrary
                    # files into the corpus; precedent:
                    # CorpusStore._body_path containment)
                    raise GybImportError(
                        f"message_filename escapes the backup root: {row.eml_relpath!r}"
                    )
                if row.excluded_draft_chat:
                    # ingest-layer rejection (ticket #32, mirrors export's
                    # policy_skip): labels came from the index, so the
                    # .eml is NEVER read — counted, never stored, never a
                    # failure (a decision, not a defect)
                    stats.skipped_draft_chat += 1
                    outcome = "policy_skip"
                else:
                    try:
                        data = eml.read_bytes()
                    except OSError as e:
                        stats.failed.append(
                            (mid, f"eml unreadable ({type(e).__name__})")
                        )
                        outcome = "failed"
                    else:
                        parsed = parse_mime(data)  # never raises; one parser
                        try:
                            record = CorpusRecord(
                                id=mid,
                                date=row.when,
                                subject=parsed.subject,
                                sender=parsed.sender,
                                recipients=parsed.recipients,
                                labels=row.labels,
                                body_hash=body_hash(parsed.body_text),
                                source="gyb",
                                # the folder-corrected message_internaldate —
                                # GYB's own source, distinct from the two
                                # API provenances
                                date_provenance="gyb_internaldate",
                                thread_id="",  # no thread map; never guessed
                            )
                        except ValueError as e:
                            stats.failed.append((mid, f"record shape: {e}"))
                            outcome = "failed"
                        else:
                            # CorpusError (corrupt index etc.) PROPAGATES
                            # and stops the run.
                            added = store.put(record, parsed.body_text)
                            if added:
                                stats.written += 1
                                if row.folder_unparsed:
                                    stats.folder_unparsed += 1
                                if row.date_corrected:
                                    # count rows THIS run corrected into
                                    # the corpus, not scans of already-
                                    # present mail (deepseek NIT)
                                    stats.date_corrected += 1
                                if row.date_conflict:
                                    stats.date_conflict += 1
                                outcome = "written"
                            else:
                                stats.skipped_present += 1
                                outcome = "present"
            # per-row event AFTER the verdict is decided (#62); the id is
            # normalized like the store key so a bar tick and the corpus
            # index always agree (uppercase DB ids would otherwise render
            # two spellings of one message); metadata, never content
            # (invariant #5)
            if on_row is not None:
                on_row(mid, outcome)
            if max_messages is not None and stats.scanned >= max_messages:
                # ONE bottom-of-loop bound covers EVERY path — present,
                # rejected, failed, written (export.py's shape; the old
                # per-path checks missed the two failure paths and let an
                # all-failing prefix scan past the bound — deepseek engine
                # pass lineage: skipped rows once bypassed it too)
                _fire_page()  # bound return still reports final counts (#62)
                return stats
            if stats.scanned % GYB_PROGRESS_PAGE == 0:
                _fire_page()  # cadence: one snapshot per page of work (#62)
    except CorpusError as e:
        # store-side abort: re-surface as the typed gyb exit-5 class with
        # counts attached, so both abort paths print alike (deepseek NIT);
        # CorpusError itself stays untouched — it's shared with the Gmail import
        wrapped = GybImportError(f"corpus store aborted: {e}")
        wrapped.stats = stats
        raise wrapped from e
    except GybImportError as e:
        if e.stats is None:
            e.stats = stats  # partial state becomes visible to the CLI
        raise
    _fire_page()  # normal completion: final counts before the summary (#62)
    return stats
