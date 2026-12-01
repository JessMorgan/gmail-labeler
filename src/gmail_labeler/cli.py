"""gmail-labeler command-line interface.

Command surface is frozen by the Phase 0 design (AGENTS.md "Layout");
later phases add train/eval/shadow/apply/daemon/status (absent until wired,
which surfaces as a usage error). Phase 0 subcommands are wired as they are
implemented; unimplemented ones exit 3 with a clear "not implemented" marker
— distinct from typer's usage-error code 2, so scripts can tell "not built
yet" from "typo" — and never silently succeed.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import typer

from .attribution import SIDECAR_FILTERS, SIDECAR_LABELS, parse_attribution
from .gmail_import import DEFAULT_QUERY

if TYPE_CHECKING:
    from collections.abc import Callable

    from .config import Config
    from .corpus_store import CorpusStore
    from .gmail_client import FilterInfo, GmailClient
    from .gmail_import import (  # the progress pair is annotations only
        GmailImportStats,
        ImportOutcome,
        ProgressSnapshot,
    )
    from .gyb_import import GybProgressSnapshot  # annotation only
    from .label_sync import FullResyncStats, SyncStats

app = typer.Typer(
    help="Strictly-local Gmail auto-labeling, trained on your own inbox.",
    epilog=(
        "Exit codes: 0 ok · 2 usage error · 3 not implemented · "
        "4 auth/config unusable · 5 operation failed or incomplete"
    ),
    no_args_is_help=True,
)
dataset_app = typer.Typer(help="Corpus acquisition and analysis.", no_args_is_help=True)
app.add_typer(dataset_app, name="dataset")

_NOT_IMPLEMENTED = "not implemented yet (Phase 0 lands this command)"


_NOT_IMPLEMENTED_EXIT = 3


def _stub(name: str) -> None:
    typer.echo(f"{name}: {_NOT_IMPLEMENTED}", err=True)
    raise typer.Exit(code=_NOT_IMPLEMENTED_EXIT)


auth_app = typer.Typer(help="Gmail OAuth credential (ADR-0004).", no_args_is_help=False)
app.add_typer(auth_app, name="auth")

_AUTH_ERROR_EXIT = 4  # 2 = usage, 3 = not implemented, 4 = auth/config unusable
# (typer requires concrete annotations: str | None, not Any)
_USAGE_ERROR_EXIT = 2  # typer's own usage-error code, reused for a
# contradictory flag combination refused before any config read or quota
# spend (ticket #75: --dry-run + --also-import-gmail)


@auth_app.callback(invoke_without_command=True)
def auth_status(
    ctx: typer.Context,
    config: str | None = typer.Option(None, "--config", help="Path to config.toml"),
) -> None:
    """Report credential status; `auth login` runs the consent flow."""
    if ctx.invoked_subcommand is not None:
        return
    from .auth import status as _status

    cfg = _load_config(config)
    st = _status(cfg)
    state = "SIGNED IN" if st.signed_in else "NOT SIGNED IN"
    typer.echo(f"auth: {state} ({st.backend}) — {st.detail}")
    if not st.signed_in:
        raise typer.Exit(code=_AUTH_ERROR_EXIT)


@auth_app.command("login")
def auth_login(
    config: str | None = typer.Option(None, "--config", help="Path to config.toml"),
) -> None:
    """Run the one-time desktop OAuth consent flow."""
    from .auth import AuthError
    from .auth import login as _login
    from .tokens import TokenStoreError

    cfg = _load_config(config)
    try:
        _login(cfg)
    except (AuthError, TokenStoreError) as e:
        # Exit-code contract: login failures are 4 (auth-config unusable),
        # never raw tracebacks that could echo third-party exception text.
        typer.echo(f"auth: {e}", err=True)
        raise typer.Exit(code=_AUTH_ERROR_EXIT) from None
    typer.echo("auth: signed in, refresh token stored")


def _load_config(config: str | None):
    from .config import ConfigError, load_config

    try:
        return load_config(config)
    except ConfigError as e:  # load_config raises nothing else (store errors
        # belong to auth status/login, which catch them where they arise)
        typer.echo(f"config error: {e}", err=True)
        raise typer.Exit(code=_AUTH_ERROR_EXIT) from e


_OPERATION_ERROR_EXIT = 5  # operation failure (transport/corpus) or incomplete
# run — shared by all dataset commands (import-gmail, import-gyb,
# sync-labels, analyze)

# ADR-0008's FINAL recovery wording — the swap site ticket #73 documented
# and ticket #74 consumed: --full-resync is real, so the 404 guidance
# prints the exact recovery command and the birth NOTE recommends it. The
# CLI test pins PRESENCE of `dataset sync-labels --full-resync` (the #73
# vaporware-absence pin flipped alongside these constants).
_RESYNC_GUIDANCE = (
    "guidance: the Sync Cursor is outside Gmail's retained history \u2014 "
    "recovery is never automatic (ADR-0008). Run "
    "`dataset sync-labels --full-resync`: it reconciles the corpus's label "
    "state against the mailbox directly (no history needed), prints a cost "
    "estimate before any enumeration spend, and reseeds the cursor only "
    "after the reconciliation's revisions are durable."
)
_RESYNC_GUIDANCE_NOTE = (
    "Run `dataset sync-labels --full-resync` to reconcile label drift older "
    "than the retained history (cost-estimated up front)."
)

# The closing pointer and the unseen NOTE are shared between the
# standalone sync report and the composite second pass (ticket #75): one
# tail, pinned once. Ticket #77 (fix-round deferral): the pointer
# claimed "the updated candidate gates" after a --dry-run plan-only run —
# the same honesty class as the WOULD-birth split (9a6da1c), mirrored the
# same way: a dry-run twin sharing one tail constant with the real pointer
# so the modes cannot drift, selected at the command's own echo site
# (--dry-run refuses composition, so the composite pointer at the
# import-gmail pass is always a real-behavior close).
_ANALYZE_POINTER_TAIL = (
    " for the updated candidate gates (ADR-0005 keeps retraining and "
    "applying human-gated)"
)
_ANALYZE_POINTER = "\nNext: run `dataset analyze`" + _ANALYZE_POINTER_TAIL
_ANALYZE_POINTER_DRY = (
    "\nNext: this dry run wrote nothing \u2014 re-run the same command "
    "without --dry-run to apply the plan, then `dataset analyze`"
    + _ANALYZE_POINTER_TAIL
)
_UNSEEN_NOTE = (
    "NOTE: {n} mailbox id(s) are not in the corpus \u2014 "
    "history events and label inventories cannot establish that "
    "these are new mail or that they match the import query; ingest "
    "stays the acquisition paths' alone (dataset "
    "import-gmail/import-gyb), never sync's (spec #64)"
)
# ADR-0008 consequence 1 provenance disclosure, shared by the standalone
# event walk and the composite sync pass (ticket #75): one rendering.
# The dry-run twin mirrors the --full-resync branch's WOULD-birth split
# (fix-round review): under --dry-run nothing is written, so the NOTE must
# say WOULD birth — stats.birthed keeps its core semantics (set from the
# ledger READ, not the write) and only the rendering branches per mode.
# One shared tail (deepseek review NIT): the two modes differ in the verb
# clause only, so the wording cannot drift apart.
_BIRTH_NOTE_TAIL = (
    " (no consumed baseline to diff against yet; the corpus's label state "
    "may predate the cursor). " + _RESYNC_GUIDANCE_NOTE
)
_BIRTH_NOTE = (
    "NOTE: this corpus had no Sync Cursor \u2014 it was birthed "
    "from the mailbox profile and applies NOTHING" + _BIRTH_NOTE_TAIL
)
_BIRTH_NOTE_DRY = (
    "NOTE: this corpus had no Sync Cursor \u2014 sync WOULD birth "
    "it from the mailbox profile and apply NOTHING" + _BIRTH_NOTE_TAIL
)


def _echo_stderr(line: str) -> None:
    """Plain err-stream echo — the default emit for ``_render_failures``."""
    typer.echo(line, err=True)


def _write_stderr(chunk: str) -> None:
    """The #62 bar's raw write seam — module-level so a test can stand
    in exactly like #61's typer.echo stand-in. Raw on purpose (no
    newline, ``\\r`` in-place) with a flush: a live bar updates one TTY
    line without a log trail."""
    sys.stderr.write(chunk)
    sys.stderr.flush()


class _GuardedErrStream:
    """One closed flag per run-owned stderr surface — the #61
    make_guarded_emit semantics, extended with the #62 bar's raw writes.
    Everything ROUTED THROUGH one instance agrees on whether the pipe is
    dead: the progress lines (or the #62 bar's raw writes), and — when
    the bar is ACTIVE — the run's error echoes and NOTE lines, all share
    ONE instance (the standalone command and the composite gmail pass
    each own their own; import-gmail's failure list is always routed
    through it — the #61 posture). When the bar is inactive, those
    echoes keep the base #61 plain posture (byte-identical). The FIRST
    BrokenPipeError from ANY write routed through the stream (echo or
    raw) — e.g. `dataset import-gmail --progress 2>&1 | head` —
    permanently closes the channel (#52's guard-precedence style: the
    first failure decides; no repeated attempts against a dead pipe, no
    spam, no traceback) and the run continues to its typed outcome.
    Callback safety is the ADAPTER's duty (engine contract: callbacks
    must not raise); any OTHER write error (ENOSPC) is a real defect
    and propagates fail-loud.
    """

    def __init__(self) -> None:
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def echo(self, line: str) -> None:
        if self._closed:
            return
        try:
            typer.echo(line, err=True)
        except BrokenPipeError:
            self._closed = True

    def raw(self, chunk: str) -> None:
        if self._closed:
            return
        try:
            _write_stderr(chunk)
        except BrokenPipeError:
            self._closed = True


def make_guarded_emit() -> Callable[[str], None]:
    """The #61 factory, unchanged in contract: one bound echo of a fresh
    guarded stream — see _GuardedErrStream for the guard semantics."""
    return _GuardedErrStream().echo


def _stderr_is_tty() -> bool:
    """The #62 bar's gate: the bar renders only when stderr is a TTY —
    a silent no-op (the command runs normally, no bar, no error)
    otherwise (ticket #62 contract 3)."""
    return sys.stderr.isatty()


def _gyb_row_total(db_path: Path) -> int | None:
    """The exact backup row count — the #62 bar's determinate total for
    import-gyb. Read by the ADAPTER (I/O-allowed) so the engine stays
    I/O-free (CODING-STANDARDS: pure core, bounded adapters print).
    Read-only URI, like the engine's open (a misconfigured import can
    never mutate the backup). Unreadable or foreign schema → None: the
    bar falls back to counters-only (never fake determinism); the
    engine's own read still aborts the run with the typed
    GybImportError, so no error path changes."""
    try:
        con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error:
        return None
    try:
        return con.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    except sqlite3.Error:
        return None
    finally:
        with contextlib.suppress(sqlite3.Error):
            con.close()


def _render_failures(
    failed: list[tuple[str, str]],
    *,
    emit: Callable[[str], None] | None = None,
    normalize: bool = False,
) -> None:
    """Failure detail for the dataset reports (20-line cap, stderr).

    Two postures, one renderer: the import-gyb and sync-labels reports
    (standalone and the ``_sync_labels_pass`` twin) keep the default —
    plain err-stream echo, ids raw as stored. The Gmail Import reports
    (standalone and the ``_import_gmail_pass`` composite) pass a guarded
    `emit` plus ``normalize=True``: ids print in store-key
    (lowercase) form and a dead stderr pipe costs the listing, never the
    run or its typed exit (#61)."""
    emit_line = emit if emit is not None else _echo_stderr
    for message_id, reason in failed[:20]:
        emit_line(
            f"  failed {message_id.lower() if normalize else message_id}: {reason}"
        )
    if len(failed) > 20:
        emit_line(f"  ... and {len(failed) - 20} more")


def _import_gmail_client(config: Config) -> GmailClient:
    """Client factory seam: tests inject FakeGmailClient here."""
    from .auth import credentials as build_credentials
    from .gmail_client import GmailRestClient

    return GmailRestClient(build_credentials(config))


def _dataset_auth_bootstrap(
    cfg: Config, *, failure_prefix: str
) -> tuple[GmailClient, dict[str, str], list[FilterInfo], GmailImportStats]:
    """Shared dataset auth gate: build the client and run the settings
    bootstrap behind the pinned exit-code contract — auth failures print
    ``auth: …`` and exit 4; a transport failure prints
    ``{failure_prefix}: …`` and exits 5. The gate runs FIRST: a
    not-signed-in run must not touch the corpus tree (the dataset commands
    must not create or re-mode it — a typo'd corpus.dir especially).
    Raises typer.Exit; on success returns
    (client, id_to_name, filters, bootstrap-stats)."""
    from .auth import AuthError
    from .gmail_errors import GmailAuthError, GmailError
    from .gmail_import import fetch_settings
    from .tokens import TokenStoreError

    try:
        client = _import_gmail_client(cfg)
        id_to_name, filters, bootstrap = fetch_settings(client)
    except (AuthError, TokenStoreError) as e:
        typer.echo(f"auth: {e}", err=True)
        raise typer.Exit(code=_AUTH_ERROR_EXIT) from None
    except GmailAuthError as e:
        typer.echo(f"auth: {e}", err=True)
        raise typer.Exit(code=_AUTH_ERROR_EXIT) from None
    except GmailError as e:
        typer.echo(f"{failure_prefix}: {e}", err=True)
        raise typer.Exit(code=_OPERATION_ERROR_EXIT) from None
    return client, id_to_name, filters, bootstrap


def _dataset_store_modes(store: CorpusStore, *, enforce: bool = True) -> None:
    """Shared store mode handling for the dataset import and sync
    commands: tighten the tree, then WARNING-loop over anything still
    group/world-readable.
    Pass ``enforce=False`` for read-only runs (``--dry-run``): per
    corpus_store.enforce_modes' own contract ("Call from WRITE-side
    commands… not from read-only tools", corpus_store.py ~431), a run
    that writes nothing must not re-mode anything either. The
    non-destructive verify_modes WARNING runs either way — it names the
    structural paths the later write run would tighten (verify_modes is
    a structural scan; the full-tree tightening is enforce_modes' job)."""
    if enforce:
        store.enforce_modes()
    for offender in store.verify_modes():
        typer.echo(f"WARNING: {offender} is group/world-readable", err=True)


@dataset_app.command("import-gmail")
def dataset_import_gmail(
    config: str | None = typer.Option(None, "--config", help="Path to config.toml"),
    query: str = typer.Option(
        DEFAULT_QUERY,
        "--query",
        help=(
            "Gmail search query (single-sourced); replaces the default; "
            "DRAFT/CHAT ingest rejection still applies"
        ),
    ),
    max_messages: int | None = typer.Option(
        None,
        "--max-messages",
        min=1,
        help="Stop after scanning N messages (smoke runs)",
    ),
    also_sync_labels: bool = typer.Option(
        False,
        "--also-sync-labels",
        help=(
            "After the import completes durably, run the Label Sync "
            "delta from the Sync Cursor — one report carries both "
            "passes' stats; a sync-pass failure exits non-zero but "
            "never invalidates the import (spec #64). Opt-in by "
            "design: without it import-gmail keeps its crisp "
            "append-new-messages contract"
        ),
    ),
    verbose: int = typer.Option(
        0,
        "--verbose",
        "-v",
        count=True,
        metavar="",  # count option: the inferred <int> metavar would
        # advertise a value the flag never takes
        help=(
            "Repeat for more progress on STDERR (no value): -v one page "
            "summary per completed page, plus one final line when the loop "
            "returns early (max-messages bound or page-fetch failure); -vv "
            "adds per-message outcome lines; stdout and exit codes are "
            "unchanged at every level (ticket #61)"
        ),
    ),
    progress: bool = typer.Option(
        False,
        "--progress",
        help=(
            "Live progress bar on STDERR (opt-in, ticket #62): a "
            "single-line bar refreshed from the engine's progress seam "
            "(the displayable retry total is the snapshot's derived "
            "retried_total — bootstrap blips included). Indeterminate by "
            "design: Gmail's resultSizeEstimate is a slop estimate and "
            "never rides the bar. Renders only when stderr is a TTY and "
            "-v/-vv are inactive (the explicit progress lines win); a "
            "silent no-op otherwise — stdout and exit codes are "
            "unchanged either way"
        ),
    ),
) -> None:
    """Import labeled mail from the Gmail API into the corpus.

    --progress (ticket #62, opt-in): a live single-line progress bar on
    STDERR fed by the engine's progress seam — indeterminate by design
    (Gmail's resultSizeEstimate is a slop estimate and never rides the
    bar), refreshed at most every 100 ms; renders only when stderr is a
    TTY and -v/-vv are inactive (the explicit progress lines win), a
    silent no-op otherwise. The bar's final state stays a permanent line
    on stderr; the stdout summary and exit codes are unchanged either
    way. The --also-sync-labels pass runs after the bar finishes (the
    bar is the import pass's).

    --also-sync-labels (ticket #75, opt-in by design): once the import has
    completed durably, run the Label Sync delta too — one report, both
    passes. A --max-messages-bounded run completes durably too, so the
    sync pass still walks from the ledger's seed (birthed or pre-existing).
    Without the flag the command keeps its crisp "append new messages,
    never touch existing records" meaning (spec #64).
    """
    from .corpus_store import CorpusError, CorpusStore
    from .gmail_errors import GmailAuthError, GmailError
    from .gmail_import import (
        import_gmail,
        write_filters_snapshot,
        write_labels_snapshot,
    )

    cfg = _load_config(config)
    # Auth gate FIRST via the shared bootstrap (_dataset_auth_bootstrap)
    client, id_to_name, filters, bootstrap = _dataset_auth_bootstrap(
        cfg, failure_prefix="import failed"
    )
    store = CorpusStore(cfg.corpus.dir)
    _dataset_store_modes(store)
    # Opt-in progress (#61 + #62): the engine stays I/O-free and hands
    # frozen ProgressSnapshots here; ALL printing lives in this adapter.
    # STDERR on purpose — the stdout summary is a machine-parseable
    # contract at every level. Level 0 without --progress wires nothing
    # (byte-identical default run, pinned), with two blessed carve-outs
    # on this channel: the failure list prints store-key (lowercase)
    # ids, and a dead stderr pipe costs the echoes, never the run or its
    # typed exit.
    #
    # Callback safety is the ADAPTER's duty (engine contract: callbacks
    # must not raise): ONE _GuardedErrStream instance guards this run's
    # routed stderr surface — the progress lines (or the #62 bar's raw
    # writes), the post-run failure list (always — the #61 posture), and
    # the error echoes when the bar is active share its closed flag;
    # with the bar inactive the error echoes keep the plain #61 posture
    # (guard semantics in the class's docstring).
    from .progress_bar import LiveBar

    _stream = _GuardedErrStream()
    _emit = _stream.echo
    # The #62 bar is this seam's rendering consumer (GLOSSARY: Progress
    # Bar): ONE transient line on stderr, the engine's frozen snapshots
    # drive it, and the displayable retry total comes ONLY from
    # ProgressSnapshot.retried_total() with THIS run's bootstrap retries
    # (the #61 contract — never a hand-rolled offset). Indeterminate by
    # design (resultSizeEstimate is a slop estimate; never fake
    # determinism). Suppression is a SILENT DOWNGRADE (contract 3): the
    # command runs normally, no bar, no error. -v/-vv win: the explicit
    # progress lines render and the bar stays off.
    _bar = (
        LiveBar(
            _stream.raw,
            title="import-gmail",
            fields=(
                "scanned",
                "written",
                "skipped_present",
                "skipped_draft_chat",
                "retried",
                "failed",
            ),
            encoding=sys.stderr.encoding,  # glyph pair for the target stream
        )
        if progress and verbose == 0 and _stderr_is_tty()
        else None
    )
    _err = _stream.echo if _bar is not None else _echo_stderr

    def _page_line(snap: ProgressSnapshot) -> None:
        _emit(
            f"import-gmail: page scanned={snap.scanned} written={snap.written} "
            f"skipped_present={snap.skipped_present} "
            f"skipped_draft_chat={snap.skipped_draft_chat} "
            # bootstrap blips happened BEFORE the loop, so the engine's
            # retried= excludes them while the stdout summary merges them:
            # the snapshot's derived retried_total is the ONE merge, so
            # every -v line and the summary share one scale — the bar
            # below calls the same, never a hand-rolled offset (both
            # retry sources pinned in test_cli)
            f"retried={snap.retried_total(bootstrap.retried)} "
            f"failed={snap.failed_count}"
        )

    def _message_line(message_id: str, outcome: ImportOutcome) -> None:
        _emit(f"import-gmail: {message_id} {outcome}")

    def _bar_page(snap: ProgressSnapshot) -> None:
        if _bar is None:
            return
        _bar.tick(
            scanned=snap.scanned,
            written=snap.written,
            skipped_present=snap.skipped_present,
            skipped_draft_chat=snap.skipped_draft_chat,
            retried=snap.retried_total(bootstrap.retried),
            failed=snap.failed_count,
        )

    if _bar is not None:
        on_page: Callable[[ProgressSnapshot], None] | None = _bar_page
    elif verbose >= 1:
        on_page = _page_line
    else:
        on_page = None
    on_message = _message_line if verbose >= 2 else None
    try:
        write_filters_snapshot(store, filters)
        write_labels_snapshot(store, id_to_name)
        stats = import_gmail(
            client,
            store,
            id_to_name=id_to_name,
            query=query,
            max_messages=max_messages,
            on_page=on_page,
            on_message=on_message,
        )
    except GmailAuthError as e:  # revoked token mid-run: the fix is human
        if _bar is not None:
            _bar.finish()  # the bar's last state stays visible before the error
        _err(f"auth: {e}")
        raise typer.Exit(code=_AUTH_ERROR_EXIT) from None
    except (GmailError, CorpusError) as e:
        if _bar is not None:
            _bar.finish()
        _err(f"import failed: {e}")
        raise typer.Exit(code=_OPERATION_ERROR_EXIT) from None
    if _bar is not None:
        _bar.finish()  # post-run summary: the final state stays a permanent line
    stats.retried += bootstrap.retried  # settings blips count too
    typer.echo(
        f"import-gmail: scanned={stats.scanned} written={stats.written} "
        f"skipped_present={stats.skipped_present} "
        f"skipped_draft_chat={stats.skipped_draft_chat} "
        f"retried={stats.retried} failed={len(stats.failed)}"
    )
    if stats.failed:
        # the failure list shares the guarded stderr channel and the
        # store-key (lowercase) id form of the -vv events (#61:
        # one _render_failures for every dataset report — same 20-line cap
        # and overflow line; this call site only picks the posture)
        _render_failures(stats.failed, emit=_emit, normalize=True)
        raise typer.Exit(code=_OPERATION_ERROR_EXIT)  # never silently partial
    if also_sync_labels:
        _sync_labels_pass(client, store, id_to_name=id_to_name)
        # the pointer closes the WHOLE report and has ONE owner — the
        # command, after its pass chain — in both composite directions
        # (review round 1: pointer-inside-the-pass was a double-print trap)
        typer.echo(_ANALYZE_POINTER)


@dataset_app.command("import-gyb")
def dataset_import_gyb(
    config: str | None = typer.Option(None, "--config", help="Path to config.toml"),
    path: str | None = typer.Option(
        None, "--path", help="GYB backup root (default: [gyb] path from config)"
    ),
    max_messages: int | None = typer.Option(
        None,
        "--max-messages",
        min=1,
        help="Stop after scanning N messages (smoke runs)",
    ),
    system_labels: str = typer.Option(
        "",
        "--system-labels",
        help=(
            "Comma-separated extra label names to treat as System Labels "
            "(e.g. 'INKASSIE'); the delimiter is a comma, so label names "
            "containing commas cannot be expressed via this flag. Extra "
            "tokens are stripped from label sets only — they do NOT "
            "trigger DRAFT/CHAT row rejection, which matches canonical "
            "tokens alone"
        ),
    ),
    progress: bool = typer.Option(
        False,
        "--progress",
        help=(
            "Live progress bar on STDERR (opt-in, ticket #62): a "
            "single-line DETERMINATE bar — the backup's msg-db row "
            "count is the exact total — refreshed from the engine's "
            "on_row/on_page seam at most every 100 ms; renders only when "
            "stderr is a TTY, a silent no-op otherwise. The bar's final "
            "state stays a permanent line on stderr (an aborted run "
            "shows its partial fraction, never a fake 100%); stdout and "
            "exit codes are unchanged either way"
        ),
    ),
) -> None:
    """Import a Got Your Back backup directory into the corpus.

    Holds a shared read lock on msg-db.sqlite for the whole run — finish
    an in-flight GYB backup first, or its writes will block.

    Fully offline — msg-db.sqlite is opened read-only (your backup is
    never mutated) and bodies go through the same MIME parser as import-gmail.
    DRAFT/CHAT rows are rejected at ingest exactly like the API import's
    policy layer (ticket #32's completion of #17: one corpus-wide policy,
    two ingest layers).

    --progress (ticket #62, opt-in): a live single-line DETERMINATE
    progress bar on STDERR — the backup's msg-db row count is the exact
    total (unlike import-gmail, whose resultSizeEstimate is a slop
    estimate and never rides its indeterminate bar); the total is read
    by this adapter (one read-only COUNT(*)) so the engine stays
    I/O-free. Renders only when stderr is a TTY, a silent no-op
    otherwise; an aborted run shows its partial fraction, never a fake
    100%. Stdout and exit codes are unchanged either way.
    """
    from .corpus_store import CorpusError, CorpusStore
    from .gyb_import import DB_FILENAME, GybImportError, import_gyb
    from .progress_bar import LiveBar

    cfg = _load_config(config)
    if path is not None and not path.strip():
        typer.echo("import-gyb: --path is empty (not falling back silently)", err=True)
        raise typer.Exit(code=_OPERATION_ERROR_EXIT) from None
    root = Path(path).expanduser() if path else cfg.gyb.path
    if root is None:
        typer.echo(
            "import-gyb: no backup path — set [gyb] path in config or pass --path",
            err=True,
        )
        raise typer.Exit(code=_OPERATION_ERROR_EXIT) from None
    if not (root / DB_FILENAME).is_file():
        typer.echo(f"import-gyb: {DB_FILENAME} not found under {root}", err=True)
        raise typer.Exit(code=_OPERATION_ERROR_EXIT) from None
    store = CorpusStore(cfg.corpus.dir)
    _dataset_store_modes(store)
    # The #62 bar is this run's rendering consumer (GLOSSARY: Progress
    # Bar): ONE transient line on stderr, the engine's frozen
    # GybProgressSnapshots drive it, refreshed at most every 100 ms
    # (on_row fires PER ROW — the throttle is what keeps a decade-scale
    # backup from redrawing the TTY per row). Determinate: the total is
    # the backup's exact msg-db row count, read by this adapter (so the
    # engine stays I/O-free); if that read is unavailable the bar falls
    # back to counters-only (never fake determinism). Suppression is a
    # SILENT DOWNGRADE (contract 3): the command runs normally, no bar,
    # no error. When the bar is active, one _GuardedErrStream guards
    # this run's routed stderr surface — bar writes, error echoes, NOTEs
    # and the failure list share its closed flag (a dead pipe costs the
    # echoes, never the run or its typed exit); with the bar inactive
    # those echoes keep the plain #61 posture (byte-identical).
    _stream = _GuardedErrStream()
    # The bar's total: the backup's exact msg-db row count, capped at
    # the --max-messages bound when set (min of two exact counts —
    # still never a fake) so a bounded smoke run reads 1/1, not
    # 1/50000. Computed ONLY when the bar is active (opt-in, default
    # off): a default run does zero progress-related I/O (no second
    # SQLite connection, no COUNT(*) — a locked backup's ~5 s busy-
    # timeout belongs to the engine's own read, not the bar's).
    _bar = None
    if progress and _stderr_is_tty():
        _total = _gyb_row_total(root / DB_FILENAME)
        if _total is not None and max_messages is not None:
            _total = min(_total, max_messages)
        _bar = LiveBar(
            _stream.raw,
            title="import-gyb",
            fields=(
                "scanned",
                "written",
                "skipped_present",
                "skipped_draft_chat",
                "failed",
            ),
            total=_total,
            encoding=sys.stderr.encoding,  # glyph pair for the target stream
        )
    _err = _stream.echo if _bar is not None else _echo_stderr

    def _bar_tick(snap: GybProgressSnapshot) -> None:
        if _bar is None:
            return
        _bar.tick(
            scanned=snap.scanned,
            written=snap.written,
            skipped_present=snap.skipped_present,
            skipped_draft_chat=snap.skipped_draft_chat,
            failed=snap.failed_count,
        )

    def _bar_row(_mid: str, snap: GybProgressSnapshot) -> None:
        _bar_tick(snap)

    on_row = _bar_row if _bar is not None else None
    on_page = _bar_tick if _bar is not None else None
    try:
        stats = import_gyb(
            root,
            store,
            max_messages=max_messages,
            system_labels_extra=frozenset(
                part.strip() for part in system_labels.split(",") if part.strip()
            ),
            on_page=on_page,
            on_row=on_row,
        )
    except (CorpusError, GybImportError) as e:
        # GybImportError: corrupt DB, foreign schema, locked file, index
        # gap, escaping filename, date drift — a loud whole-run stop,
        # never a silent partial import. Anything else (plain ValueError
        # etc.) is a REAL defect and must surface as one, not be laundered
        # into an operator message.
        if _bar is not None:
            _bar.finish()  # partial fraction stays visible before the error
        partial = getattr(e, "stats", None)
        state = (
            # the rejection count rides the aborted-run echo too (ticket
            # #32): rows rejected BEFORE the stop must not vanish from the
            # operator's accounting
            f" — {partial.written} record(s) durably imported so far are "
            f"kept (skipped_draft_chat={partial.skipped_draft_chat}); "
            "re-running resumes"
            if partial is not None
            else " — records durably imported so far are kept; re-running resumes"
        )
        _err(f"import failed: {e}{state}")
        raise typer.Exit(code=_OPERATION_ERROR_EXIT) from None
    if _bar is not None:
        _bar.finish()  # post-run summary: the final state stays a permanent line
    typer.echo(
        f"import-gyb: scanned={stats.scanned} written={stats.written} "
        f"skipped_present={stats.skipped_present} "
        f"skipped_draft_chat={stats.skipped_draft_chat} "
        f"failed={len(stats.failed)}"
    )
    if stats.date_conflict:
        _err(
            f"WARNING: {stats.date_conflict} imported row(s) whose folder "
            "date and stamp disagree by MORE than a day — the folder was "
            "NOT trusted and the raw stamp was kept; the backup index is "
            "inconsistent (investigate before trusting temporal splits)"
        )
    if stats.folder_unparsed:
        _err(
            f"NOTE: {stats.folder_unparsed} row(s) had no year/month/day "
            "folder path — imported with the raw stamp and NO UTC anchor "
            "(their dates may be machine-local)"
        )
    if stats.date_corrected:
        _err(
            f"NOTE: {stats.date_corrected} imported stamp(s) disagreed with "
            "the UTC folder date and were corrected to it (times may remain "
            "zone-skewed; a non-UTC backup machine is one possible cause)"
        )
    if stats.failed:
        # shares the run's guarded stderr surface when the bar is active
        # (a dead pipe costs the listing, never the typed exit — the
        # #61 import-gmail posture); the default run keeps the plain
        # posture byte-identically
        _render_failures(stats.failed, emit=_err if _bar is not None else None)
        raise typer.Exit(code=_OPERATION_ERROR_EXIT)  # never silently partial


@dataset_app.command("sync-labels")
def dataset_sync_labels(
    config: str | None = typer.Option(None, "--config", help="Path to config.toml"),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Show the change plan: identical report, no records or cursor written",
    ),
    full_resync: bool = typer.Option(
        False,
        "--full-resync",
        help=(
            "Ground-truth reconciliation for an expired Sync Cursor or a "
            "cursorless (GYB-shaped) corpus: estimates both strategies from "
            "one labels.list, prints the choice, runs the cheaper one (ties "
            "and unpriceable scans go to the exact-cost walk) — no history "
            "needed"
        ),
    ),
    also_import_gmail: bool = typer.Option(
        False,
        "--also-import-gmail",
        help=(
            "After the sync delta is durable (Sync Cursor advanced), run "
            "the full Gmail Import pass (default query) — one report "
            "carries both passes' stats; an import-pass failure exits "
            "non-zero but never invalidates the sync (spec #64)"
        ),
    ),
) -> None:
    """Refresh the corpus's label state from mailbox changes (Label Sync).

    Default path: walks the Gmail history from the corpus's Sync Cursor and
    appends a label Revision for every touched message — metadata only,
    bodies never (invariant #5). Event ids the corpus has never held are
    counted as Unseen Ids and reported, never ingested here; deleted mail
    keeps its record.

    --full-resync (recovery path, ticket #74): reconciles the corpus's
    label state against the mailbox directly when the history window is
    gone or was never consumed — cost-estimated up front from one
    labels.list plus local resolved-view counts, cheaper of the
    label-inventory scan and the corpus-metadata walk picked with a printed
    rationale, the cursor reseeded to the seed captured BEFORE the scan
    (step-down-permitted: a rolled-back mailbox's higher stored cursor
    yields to the seed — replay from the lower seed is harmless under
    ADR-0007) only after the reconciliation's revisions are durable
    (ADR-0008).

    --also-import-gmail (ticket #75): once this command's own delta is
    durable, run the full Gmail Import pass too — content and label
    freshness refreshed in one sitting, each pass's durability its own.
    """
    if dry_run and also_import_gmail:
        # --dry-run promises ZERO writes; the import pass writes records —
        # the combination is contradictory, not silently degraded (exit 2
        # before any config read or quota spend)
        typer.echo(
            "sync-labels: --dry-run writes nothing, so the "
            "--also-import-gmail pass has no durability point to follow "
            "— refusing the combination",
            err=True,
        )
        raise typer.Exit(code=_USAGE_ERROR_EXIT)
    from .corpus_store import CorpusError, CorpusStore
    from .gmail_errors import GmailAuthError, GmailError, GmailResyncError
    from .label_sync import FullResyncStats, sync_labels
    from .label_sync import full_resync as run_full_resync

    cfg = _load_config(config)
    # Auth gate FIRST via the shared bootstrap (import-gmail on the same
    # spine). Deliberate reuse of the landed bootstrap (spec #64 seam 3):
    # the filters fetch is unused on the standalone path — a filters-only
    # outage therefore blocks sync too (loudly, exit 5). Accepted: one
    # cheap shared call keeps every dataset command on the SAME
    # auth/retry spine; a labels-only bootstrap is a refactor for the
    # daemon phase. --also-import-gmail puts the filters to their real
    # use: the import pass's attribution snapshot (ticket #75).
    client, id_to_name, filters, bootstrap = _dataset_auth_bootstrap(
        cfg, failure_prefix="sync-labels failed"
    )
    store = CorpusStore(cfg.corpus.dir)
    if not store.root.is_dir():
        # analyze's gate, same reasoning: a config typo is an operation
        # failure, NOT an "empty mailbox" — and never a birth target
        typer.echo(
            f"sync-labels failed: corpus dir {store.root} is missing or not a "
            "directory \u2014 run dataset import-gmail/import-gyb first or fix "
            "[corpus] dir",
            err=True,
        )
        raise typer.Exit(code=_OPERATION_ERROR_EXIT) from None
    _dataset_store_modes(store, enforce=not dry_run)
    try:
        if full_resync:
            # progress lines (estimate + strategy BEFORE any enumeration
            # spend; the scan's flag-rate BEFORE the metadata pass) print
            # as they happen — the flood guard is only a guard if it
            # lands early
            stats: SyncStats | FullResyncStats = run_full_resync(
                client,
                store,
                id_to_name=id_to_name,
                dry_run=dry_run,
                progress=typer.echo,
            )
        else:
            stats = sync_labels(client, store, id_to_name=id_to_name, dry_run=dry_run)
    except GmailResyncError as e:
        # the ledger is untouched (advancement is sync's act and this run
        # never reached it); recovery is never automatic (ADR-0008)
        typer.echo(f"sync-labels: {e}", err=True)
        typer.echo(_RESYNC_GUIDANCE, err=True)
        raise typer.Exit(code=_OPERATION_ERROR_EXIT) from None
    except GmailAuthError as e:  # revoked token mid-run: the fix is human
        typer.echo(f"auth: {e}", err=True)
        raise typer.Exit(code=_AUTH_ERROR_EXIT) from None
    except (GmailError, CorpusError, OSError, UnicodeDecodeError) as e:
        # analyze's tuple: an undecodable/unreadable records index is exit
        # 5, never a raw traceback (a `1` would mean an unhandled crash)
        typer.echo(f"sync-labels failed: {e}", err=True)
        raise typer.Exit(code=_OPERATION_ERROR_EXIT) from None
    stats.retried += bootstrap.retried  # settings blips count too
    if isinstance(stats, FullResyncStats):
        # structural narrowing (PR #86 review): the concrete type IS the
        # discriminator — only the --full-resync call above can have
        # produced a FullResyncStats. Structural honesty, not a bug fix:
        # the replaced asserts never fired (output was already
        # byte-identical under -O), but a stripped assert is a narrowing
        # that silently disappears, while this type test stays visible
        # to every reader and to pyright
        _report_full_resync(stats, dry_run=dry_run)
        _render_gains_losses(stats.gains, stats.losses)
        if stats.unseen:
            typer.echo(_UNSEEN_NOTE.format(n=stats.unseen), err=True)
    else:
        _report_sync(stats, dry_run=dry_run)
    if stats.failed:
        # an incomplete run gets NO second pass: the composite's precondition
        # is the first pass's final durability point (cursor advanced), which
        # a failed sync never reached (ticket #75)
        _render_failures(stats.failed)
        raise typer.Exit(code=_OPERATION_ERROR_EXIT)  # never silently partial
    if also_import_gmail:
        _import_gmail_pass(client, store, id_to_name=id_to_name, filters=filters)
    # reaching this line means every pass that ran was complete — an
    # incomplete run does not recommend analyzing a half-synced corpus.
    # Under --dry-run the gates did NOT move (ticket #77): the plan-only
    # twin closes instead; composition is refused under the flag, so no
    # real second pass can hide behind the dry wording here.
    typer.echo(_ANALYZE_POINTER_DRY if dry_run else _ANALYZE_POINTER)


def _import_gmail_pass(
    client: GmailClient,
    store: CorpusStore,
    *,
    id_to_name: dict[str, str],
    filters: list[FilterInfo],
) -> None:
    """The second pass of ``dataset sync-labels --also-import-gmail``
    (ticket #75): the FULL Gmail Import — the same snapshot writes +
    ``import_gmail`` call the standalone command makes, delegated, never
    re-implemented (spec #64: ingest stays single-sourced in the import
    path). Reached only after the sync pass cleared its own durability gate,
    so the Sync Cursor is already advanced and import's birth-when-absent
    leaves it byte-identical (ADR-0008). ``bootstrap.retried`` is NOT added
    again here — the sync report already carries it, and one composite
    report must not double-count the shared settings blips. One bootstrap
    serves both passes: the snapshots this pass writes reflect the settings
    read BEFORE the sync walk, not a refetch at import start — label or
    filter churn during the sync window surfaces in the next standalone
    import or sync, a deliberate one-call quota trade (spec #64 keeps the
    dataset commands on one shared bootstrap spine)."""
    from .corpus_store import CorpusError
    from .gmail_errors import GmailAuthError, GmailError
    from .gmail_import import (
        import_gmail,
        write_filters_snapshot,
        write_labels_snapshot,
    )

    try:
        write_filters_snapshot(store, filters)
        write_labels_snapshot(store, id_to_name)
        stats = import_gmail(client, store, id_to_name=id_to_name, query=DEFAULT_QUERY)
    except GmailAuthError as e:  # revoked token mid-pass: the fix is human
        typer.echo(f"auth: {e}", err=True)
        raise typer.Exit(code=_AUTH_ERROR_EXIT) from None
    except (GmailError, CorpusError) as e:
        # the standalone import's mapping, unchanged — snapshot writes
        # convert their OSError to CorpusError; the record-append block's
        # write/fsync is the residual pre-existing gap, identical here and
        # standalone. The sync pass's durable work is never rolled back by
        # a second-pass fault
        typer.echo(f"import failed: {e}", err=True)
        raise typer.Exit(code=_OPERATION_ERROR_EXIT) from None
    typer.echo(
        f"import-gmail (also): scanned={stats.scanned} written={stats.written} "
        f"skipped_present={stats.skipped_present} retried={stats.retried} "
        f"failed={len(stats.failed)}"
    )
    # gmail-origin failures get the standalone import's posture (#61):
    # store-key (lowercase) ids on a guarded channel — a fresh
    # emit, this pass owns its own stderr closure; sync's OWN failures
    # (_sync_labels_pass) stay raw and plain
    _render_failures(stats.failed, emit=make_guarded_emit(), normalize=True)
    if stats.failed:
        raise typer.Exit(code=_OPERATION_ERROR_EXIT)  # never silently partial


def _sync_labels_pass(
    client: GmailClient,
    store: CorpusStore,
    *,
    id_to_name: dict[str, str],
) -> None:
    """The second pass of ``dataset import-gmail --also-sync-labels``
    (ticket #75): the Label Sync event walk — the same ``sync_labels`` call
    the standalone command makes, delegated, never re-implemented. Reached
    only after the import completed durably, so the walk starts from the
    ledger the import birthed (or found) — seeded BEFORE its paging
    (ADR-0008): relabels made during the import land in this window, and
    freshly imported ids touched by events are re-verified (self-healing
    appends the fold absorbs). ``bootstrap.retried`` already rode the
    import report — not added again here. The event WALK only:
    ``--full-resync`` is an explicit recovery decision, never an implicit
    second pass."""
    from .corpus_store import CorpusError
    from .gmail_errors import GmailAuthError, GmailError, GmailResyncError
    from .label_sync import sync_labels

    try:
        stats = sync_labels(client, store, id_to_name=id_to_name)
    except GmailResyncError as e:
        # the standalone sync's 404 contract, kept whole under composition:
        # exact recovery command printed, ledger untouched, never automatic
        typer.echo(f"sync-labels: {e}", err=True)
        typer.echo(_RESYNC_GUIDANCE, err=True)
        raise typer.Exit(code=_OPERATION_ERROR_EXIT) from None
    except GmailAuthError as e:  # revoked token mid-pass: the fix is human
        typer.echo(f"auth: {e}", err=True)
        raise typer.Exit(code=_AUTH_ERROR_EXIT) from None
    except (GmailError, CorpusError, OSError, UnicodeDecodeError) as e:
        # the import pass's durable work is never rolled back by a
        # second-pass fault (spec #64)
        typer.echo(f"sync-labels failed: {e}", err=True)
        raise typer.Exit(code=_OPERATION_ERROR_EXIT) from None
    _render_sync_report(stats, "sync-labels (also):", dry_run=False)
    _render_failures(stats.failed)
    if stats.failed:
        raise typer.Exit(code=_OPERATION_ERROR_EXIT)  # never silently partial


def _report_full_resync(stats: FullResyncStats, *, dry_run: bool) -> None:
    """The --full-resync report: mode-named summary line + the birth NOTE
    + the step-down NOTE (#95).
    Takes the CONCRETE stats type (PR #86 review) — the caller dispatches
    on isinstance, so no runtime assert narrows here: the replaced assert
    never fired (it is structural honesty, not a bug fix), but a stripped
    assert disappears under ``python -O`` while this signature stays
    visible to every reader and to pyright."""
    prefix = (
        "sync-labels --full-resync (dry-run):"
        if dry_run
        else "sync-labels --full-resync:"
    )
    # the flag-rate is the scan's drift signal; on the walk every id
    # is fetched by construction, so quoting a 100% "flag-rate" there
    # would read as drift that never happened (deepseek review). Runs
    # that never finished ENUMERATING (sentinel failures: "<cursor>",
    # "<labels>", "<label:ID>") stay silent too — a 0% rate from a scan
    # that never ran reads as measured absence of drift (PR #88
    # review). A completed scan with per-message failures KEEPS its
    # rate: it was really measured, and it is the diagnostic a human
    # reads after a failed run.
    rate = (
        f" (flag-rate {stats.flag_rate:.0%})"
        if stats.strategy == "scan"
        and not any(key.startswith("<") for key, _reason in stats.failed)
        else ""
    )
    typer.echo(
        f"{prefix} strategy={stats.strategy} "
        f"corpus={stats.corpus_messages} "
        f"flagged={stats.flagged}{rate} "
        f"revised={stats.revised} unchanged={stats.unchanged} "
        f"deleted_kept={stats.deleted_kept} unseen={stats.unseen} "
        f"retried={stats.retried} failed={len(stats.failed)}"
    )
    if stats.birthed:
        # honesty under dry_run: the plan says WOULD birth — nothing was
        # written (the core sets birthed from the read, not the write)
        typer.echo(
            "NOTE: this corpus had no Sync Cursor \u2014 full-resync "
            + (
                "WOULD birth it from the profile seed captured BEFORE the scan"
                if dry_run
                else "birthed it from the profile seed captured BEFORE the scan"
            )
            + " (ADR-0008: changes made during the scan carry higher "
            "ids and land in the next sync's window)"
        )
    if stats.stepped_down_from is not None:
        # the step-down disclosure (#95): data rides the core's stats, the
        # NOTE renders here (the birth-provenance precedent) — one line,
        # honest about plan-vs-completed under --dry-run
        if dry_run:
            typer.echo(
                f"NOTE: plan includes stepping the Sync Cursor down from "
                f"{stats.stepped_down_from} to {stats.seed_history_id} "
                f"(ADR-0008 \u2014 the kept-high cursor would be "
                f"unreachable; ground truth written on completion)."
            )
        else:
            typer.echo(
                f"NOTE: Sync Cursor stepped down from "
                f"{stats.stepped_down_from} to {stats.seed_history_id} \u2014 "
                f"the mailbox reported below the stored ledger; the kept-high "
                f"Sync Cursor was unreachable and the reconciliation just "
                f"wrote ground truth (ADR-0008)."
            )


def _report_sync(stats: SyncStats, *, dry_run: bool) -> None:
    """The event-walk report: summary line + the birth NOTE (ADR-0008
    consequence 1's provenance disclosure) + the per-label counts and the
    unseen NOTE. The concrete-stats twin of ``_report_full_resync`` — same
    isinstance-dispatch rationale; the body itself renders through the
    one shared source the composite pass also uses (ticket #75)."""
    _render_sync_report(
        stats,
        "sync-labels (dry-run):" if dry_run else "sync-labels:",
        dry_run=dry_run,
    )


def _render_gains_losses(gains: dict[str, int], losses: dict[str, int]) -> None:
    """Per-label gain/loss table, shared by the event-walk and full-resync
    reports (the sync report closes with these counts, spec #64)."""
    if not (gains or losses):
        return
    labels = sorted(set(gains) | set(losses))
    width = min(max((len(name) for name in labels), default=5) + 1, 64)
    typer.echo(f"\n{'label':<{width}} {'gains':>6} {'losses':>6}")
    for name in labels:
        # NO truncation: slash-nested label paths must stay readable
        typer.echo(f"{name:<{width}} {gains.get(name, 0):>6} {losses.get(name, 0):>6}")


def _render_sync_report(stats: SyncStats, prefix: str, *, dry_run: bool) -> None:
    """The event-walk sync report body (summary, birth provenance NOTE,
    per-label counts, unseen NOTE) — shared by the standalone
    ``sync-labels`` command and the ``import-gmail --also-sync-labels``
    composite pass (ticket #75): one rendering, pinned once. ``dry_run`` is
    a required keyword (deepseek review): a future dry-run-capable call site
    cannot silently render the actual-birth NOTE by omission — the composite
    pass states ``dry_run=False`` explicitly (``import-gmail`` offers no
    ``--dry-run`` flag today, so the composite always writes; were one ever
    added, the mode must be threaded through rather than defaulting to an
    actual-birth render). The analyze pointer
    is the COMMAND's — it closes the whole report after any second pass; the
    failure detail is printed by each command's own gate."""
    typer.echo(
        f"{prefix} events={stats.events} stale={stats.stale} "
        f"revised={stats.revised} deleted_kept={stats.deleted_kept} "
        f"unseen={stats.unseen} retried={stats.retried} "
        f"failed={len(stats.failed)}"
    )
    if stats.birthed:
        typer.echo(_BIRTH_NOTE_DRY if dry_run else _BIRTH_NOTE)
    _render_gains_losses(stats.gains, stats.losses)
    if stats.unseen:
        typer.echo(_UNSEEN_NOTE.format(n=stats.unseen), err=True)


@dataset_app.command("analyze")
def dataset_analyze(
    config_file: str | None = typer.Option(
        None, "--config", help="Path to config.toml"
    ),
    recent_months: int = typer.Option(
        24, "--recent-months", min=1, help="Recency window for candidate gates"
    ),
    min_total: int = typer.Option(
        50, "--min-total", min=1, help="Minimum label volume"
    ),
    min_recent: int = typer.Option(
        10, "--min-recent", min=1, help="Minimum recent-window volume"
    ),
    assume_no_filters: bool = typer.Option(
        False,
        "--assume-no-filters",
        help="Attest the mailbox has no labeling filters (GYB-only users)",
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Machine-readable output (graduation workflows)"
    ),
) -> None:
    """Per-label report: counts, recency, dup rate, filter attribution."""
    import dataclasses
    from datetime import UTC, datetime

    from .analyze import analyze_corpus
    from .corpus_store import CorpusError, CorpusStore

    cfg = _load_config(config_file)
    store = CorpusStore(cfg.corpus.dir)
    if not store.root.is_dir():
        # a config typo is an operation failure, NOT an "empty mailbox"
        typer.echo(
            f"analyze failed: corpus dir {store.root} is missing or not a "
            "directory \u2014 run dataset import-gmail/import-gyb first or fix "
            "[corpus] dir",
            err=True,
        )
        raise typer.Exit(code=_OPERATION_ERROR_EXIT) from None
    for offender in store.verify_modes():
        typer.echo(f"WARNING: {offender} is group/world-readable", err=True)
    try:
        # The resolved view, not the raw log (ADR-0007): a revised message
        # counts once, under its newest label set — duplicate-id inflation
        # is eliminated by the fold, not guarded against here.
        records = list(store.iter_resolved())
    except (CorpusError, OSError, UnicodeDecodeError) as e:
        # unreadable/undecodable records are exit 5, never a traceback
        typer.echo(f"analyze failed: records unreadable ({type(e).__name__})", err=True)
        raise typer.Exit(code=_OPERATION_ERROR_EXIT) from None
    try:
        filters_text = store.read_snapshot(SIDECAR_FILTERS)
        # Short-circuit preserved verbatim from the pre-extraction reader:
        # with no filters snapshot, labels.json is never read, so a corrupt
        # bridge file cannot turn the honest 'missing' posture into a failure
        # (and parse_attribution decides before ever looking at it).
        labels_text = (
            store.read_snapshot(SIDECAR_LABELS) if filters_text is not None else None
        )
        posture, filters, id_to_name = parse_attribution(
            filters_text, labels_text, assume_no_filters=assume_no_filters
        )
    except (ValueError, OSError, UnicodeDecodeError) as e:
        # JSONDecodeError is a ValueError; wrong-shape payloads raise here
        typer.echo(
            f"analyze failed: snapshot unreadable ({type(e).__name__}: {e})",
            err=True,
        )
        raise typer.Exit(code=_OPERATION_ERROR_EXIT) from None
    if assume_no_filters and filters_text is not None:
        # an attestation contradicting on-disk evidence is ignored, loudly;
        # the None-vs-not read of the snapshot is the existence check
        typer.echo(
            "WARNING: --assume-no-filters ignored: a filters.json snapshot "
            "exists (evidence beats attestation)",
            err=True,
        )

    summary, metrics = analyze_corpus(
        records,
        filters=filters,
        id_to_name=id_to_name,
        now=datetime.now(UTC),  # the CLI may read the clock; the core may not
        recent_months=recent_months,
        min_total=min_total,
        min_recent=min_recent,
    )
    # The posture NOTEs below matter only when there is mail to report on.
    # For an empty corpus the human path already ends with the
    # "corpus is empty — run dataset import-gmail/import-gyb first" line, and the
    # --json path prints no human report on stdout — its payload carries the
    # posture in filters_posture; NOTEs here would just bury the advice.
    if summary.messages:
        if posture == "bridge-incomplete":
            typer.echo(
                "NOTE: filters.json label ids are not all present in "
                "labels.json (missing or stale bridge) \u2014 attribution "
                "impossible, candidates withheld (invariant #6). Re-run "
                "`dataset import-gmail` to refresh both.",
                err=True,
            )
        elif filters is None:
            typer.echo(
                "NOTE: no filters.json snapshot \u2014 filter attribution "
                "unknown, candidates withheld (invariant #6). Run `dataset "
                "import-gmail` to capture it, or `--assume-no-filters` to attest "
                "a filterless mailbox.",
                err=True,
            )

    if as_json:
        # NOTE(intentional): labels[].reasons stay the ENGINE's vocabulary
        # here ('no-filter-snapshot' = what the core was told), while
        # summary.filters_posture names the real cause ('bridge-incomplete').
        # The table remaps for human eyes; JSON consumers read the posture
        # field — pinned by test_analyze_json_keeps_engine_reasons.
        payload = {
            "summary": dataclasses.asdict(summary) | {"filters_posture": posture},
            "labels": [dataclasses.asdict(m) for m in metrics],
        }

        def _default(o: object) -> str:
            if isinstance(o, datetime):  # ISO-8601, not str()'s space form
                return o.isoformat()
            return str(o)

        typer.echo(json.dumps(payload, default=_default, sort_keys=True))
        return

    if summary.messages == 0:
        typer.echo(
            "analyze: corpus is empty \u2014 run dataset import-gmail/import-gyb first"
        )
        return
    typer.echo(
        f"corpus: {summary.messages} messages, {summary.distinct_labels} labels, "
        f"{summary.duplicate_bodies} duplicated bodies, span "
        f"{summary.first_date.date() if summary.first_date else '-'} .. "
        f"{summary.last_date.date() if summary.last_date else '-'}"
    )
    typer.echo(f"filters: {posture}")
    width = min(max((len(m.label) for m in metrics), default=5) + 1, 64)
    typer.echo(
        f"{'label':<{width}} {'total':>6} {'recent':>6} {'dup%':>5} {'filt%':>5}  flags"
    )
    for m in metrics:
        reasons = m.reasons
        if posture == "bridge-incomplete":
            # the engine only sees filters=None; the CAUSE (broken id->name
            # bridge, not a missing snapshot) is display-side truth
            reasons = tuple(
                "bridge-incomplete" if r == "no-filter-snapshot" else r for r in reasons
            )
        flags = "CANDIDATE" if m.candidate else ",".join(reasons)
        # NO truncation: distinct >32-char labels must not collide on screen
        typer.echo(
            f"{m.label:<{width}} {m.total:>6} {m.recent:>6} "
            f"{m.dup_rate * 100:>4.0f}% {m.attribution_ratio * 100:>4.0f}%  {flags}"
        )
    candidates = [m.label for m in metrics if m.candidate]
    if candidates:
        typer.echo(f"\nManaged-Label candidates: {', '.join(candidates)}")
        typer.echo(
            "(candidates are a SHORTLIST for eval/graduation, never a config "
            "change \u2014 ADR-0005 keeps retraining and applying human-gated)"
        )


if __name__ == "__main__":
    app()
