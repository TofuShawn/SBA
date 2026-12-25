# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""Structured JSONL event logger for SBA (shared by QtUI, engines, and inference).

Writes one compact JSON object per line to ``logs/sba.jsonl`` (with automatic
size-based rotation, 10 MiB × 5 backups). The native Rust TUI (`sba-tui`)
writes the exact same schema to the same file so diagnostics, game histories,
sub-board win events, and MCTS/Vulkan latencies can be analyzed together.

Configuration:
- ``[session].event_log`` in ``config.toml`` (default ``true``).
- ``$SBA_EVENT_LOG`` overrides the target: ``0``/``false``/``off`` disables
  logging; any other value is used as the output path (subject to the
  ``config.writable_path`` guard).
- Under ``pytest`` (``$PYTEST_CURRENT_TEST`` set without ``$SBA_EVENT_LOG`` or
  an explicit ``_OVERRIDE_PATH``), file writes are suppressed so test suites
  do not pollute ``logs/sba.jsonl``.
"""

from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import json
import os
import threading
from typing import Any

from config import ROOT, cfg_session, writable_path

MACRO_POS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9")

MAX_BYTES = 10 * 1024 * 1024  # 10 MiB per file before rotation
BACKUP_COUNT = 5

_DISABLED_VALUES = frozenset({"0", "false", "off", "no", "none"})
_LOCK = threading.Lock()
_OVERRIDE_PATH: str | None = None


def set_override_path(path: str | None) -> None:
    """Explicitly redirect (or clear) the event log path (primarily for tests)."""
    global _OVERRIDE_PATH
    _OVERRIDE_PATH = None if path is None else writable_path(path)


def _default_path() -> str:
    return os.path.join(ROOT, "logs", "sba.jsonl")


def resolve_log_path() -> str | None:
    """Return the active JSONL log file path, or None when logging is disabled."""
    if _OVERRIDE_PATH is not None:
        return _OVERRIDE_PATH
    env = os.environ.get("SBA_EVENT_LOG")
    if env is not None:
        trimmed = env.strip()
        if not trimmed or trimmed.lower() in _DISABLED_VALUES:
            return None
        try:
            return writable_path(trimmed)
        except ValueError:
            return None
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    if not bool(cfg_session("event_log", True)):
        return None
    return _default_path()


def _utc_now_iso() -> str:
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"


def _rotate_if_needed(path: str, max_bytes: int | None = None, backups: int | None = None) -> None:
    limit = MAX_BYTES if max_bytes is None else max_bytes
    keep = BACKUP_COUNT if backups is None else backups
    try:
        if not os.path.isfile(path) or os.path.getsize(path) < limit:
            return
    except OSError:
        return
    if keep <= 0:
        with contextlib.suppress(OSError):
            os.remove(path)
        return
    for idx in range(keep - 1, 0, -1):
        src = f"{path}.{idx}"
        dst = f"{path}.{idx + 1}"
        if os.path.exists(src):
            with contextlib.suppress(OSError):
                os.replace(src, dst)
    with contextlib.suppress(OSError):
        os.replace(path, f"{path}.1")


def _encode_move(move: Any) -> Any:
    if move is None:
        return None
    if isinstance(move, tuple):
        return list(move)
    return move


def emit(event: str, *, source: str = "app", **fields: Any) -> bool:
    """Append one structured JSONL event. Best-effort: never raises."""
    path = resolve_log_path()
    if path is None:
        return False
    record: dict[str, Any] = {
        "ts": _utc_now_iso(),
        "event": event,
        "source": source,
        "pid": os.getpid(),
        **{key: val for key, val in fields.items() if val is not None},
    }
    # Prefer the shared Rust eventlog sink in sba_engine when available so QtUI
    # and sba-tui share one canonical writer and rotation policy. Skip delegation
    # when Python overrides the path or MAX_BYTES (e.g. in tests), because the
    # Rust sink only reads $SBA_EVENT_LOG / logs/sba.jsonl.
    if _OVERRIDE_PATH is None and MAX_BYTES == 10 * 1024 * 1024:
        try:
            from engines import native as _native

            if _native.available() and _native.eventlog_append(record, enabled=True):
                return True
        except Exception:  # noqa: BLE001 - best-effort delegation, fall back to Python
            pass
    try:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    except (TypeError, ValueError):
        return False
    try:
        with _LOCK:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            _rotate_if_needed(path)
            with open(path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(line)
        return True
    except OSError:
        return False


def macro_counts(macro_board: Any) -> dict[str, int]:
    """Count claimed/drawn sub-boards on a 9-cell Ultimate macro board."""
    counts = {"X": 0, "O": 0, "D": 0}
    if not macro_board:
        return counts
    for cell in macro_board:
        if cell in counts:
            counts[cell] += 1
    return counts


def log_game_start(
    source: str,
    *,
    game_id: int,
    game_type: str,
    mode: str,
    x_player: str,
    o_player: str,
    mcts_budget: int,
    minimax_depth: int,
    az_backend: str | None = None,
    az_model: str | None = None,
) -> bool:
    return emit(
        "game_start",
        source=source,
        game_id=int(game_id),
        game_type=game_type,
        mode=mode,
        x_player=x_player,
        o_player=o_player,
        mcts_budget=int(mcts_budget),
        minimax_depth=int(minimax_depth),
        az_backend=az_backend,
        az_model=az_model,
    )


def log_move(
    source: str,
    *,
    game_id: int,
    ply: int,
    side: str,
    game_type: str,
    move: Any,
    move_text: str,
    replay: bool = False,
    active_macro: int | None = None,
) -> bool:
    return emit(
        "move",
        source=source,
        game_id=int(game_id),
        ply=int(ply),
        side=side,
        game_type=game_type,
        move=_encode_move(move),
        move_text=move_text,
        replay=bool(replay),
        active_macro=active_macro,
    )


def log_macro_events(
    source: str,
    *,
    game_id: int,
    ply: int,
    before_macro: Any,
    after_macro: Any,
    trigger_move: Any,
    trigger_move_text: str,
    replay: bool = False,
) -> list[dict[str, Any]]:
    """Detect newly won or drawn sub-boards and emit ``macro_win`` / ``macro_draw``.

    Returns the list of detected event payload dicts (whether or not the log
    file is currently enabled).
    """
    if not before_macro or not after_macro or len(before_macro) != 9 or len(after_macro) != 9:
        return []
    counts = macro_counts(after_macro)
    emitted: list[dict[str, Any]] = []
    for idx in range(9):
        prev_val = before_macro[idx]
        curr_val = after_macro[idx]
        if prev_val == curr_val or curr_val not in ("X", "O", "D"):
            continue
        event_name = "macro_draw" if curr_val == "D" else "macro_win"
        payload: dict[str, Any] = {
            "event": event_name,
            "game_id": int(game_id),
            "ply": int(ply),
            "macro": idx,
            "macro_pos": MACRO_POS[idx],
            "winner": curr_val,
            "trigger_move": _encode_move(trigger_move),
            "trigger_move_text": trigger_move_text,
            "macro_counts": counts,
            "replay": bool(replay),
        }
        emit(
            event_name,
            source=source,
            game_id=payload["game_id"],
            ply=payload["ply"],
            macro=payload["macro"],
            macro_pos=payload["macro_pos"],
            winner=payload["winner"],
            trigger_move=payload["trigger_move"],
            trigger_move_text=payload["trigger_move_text"],
            macro_counts=counts,
            replay=payload["replay"],
        )
        emitted.append(payload)
    return emitted


def log_ai_search(
    source: str,
    *,
    engine: str,
    game_type: str,
    side: str,
    budget: int,
    depth: int,
    elapsed_ms: float,
    move: Any = None,
    move_text: str = "",
    note: str | None = None,
    backend: str | None = None,
    error: str | None = None,
) -> bool:
    return emit(
        "ai_search",
        source=source,
        engine=engine,
        game_type=game_type,
        side=side,
        budget=int(budget),
        depth=int(depth),
        elapsed_ms=round(float(elapsed_ms), 3),
        move=_encode_move(move),
        move_text=move_text,
        note=note,
        backend=backend,
        error=error,
    )


def log_infer(
    source: str,
    *,
    op: str,
    backend: str,
    elapsed_ms: float,
    ok: bool = True,
    device: str | None = None,
    coopmat: bool | None = None,
    sims: int | None = None,
    tree_reuse: bool | None = None,
    error: str | None = None,
) -> bool:
    return emit(
        "infer",
        source=source,
        op=op,
        backend=backend,
        elapsed_ms=round(float(elapsed_ms), 3),
        ok=bool(ok),
        device=device,
        coopmat=coopmat,
        sims=sims,
        tree_reuse=tree_reuse,
        error=error,
    )


def log_game_end(
    source: str,
    *,
    game_id: int,
    game_type: str,
    mode: str,
    result: str,
    winner: str | None,
    plies: int,
    duration_ms: float | None = None,
    macro_counts: dict[str, int] | None = None,
    reason: str | None = None,
) -> bool:
    return emit(
        "game_end",
        source=source,
        game_id=int(game_id),
        game_type=game_type,
        mode=mode,
        result=result,
        winner=winner,
        plies=int(plies),
        duration_ms=round(float(duration_ms), 3) if duration_ms is not None else None,
        macro_counts=macro_counts,
        reason=reason,
    )


def log_error(
    source: str,
    *,
    category: str,
    message: str,
    level: str = "error",
    detail: str | None = None,
) -> bool:
    return emit(
        "error" if level == "error" else "diagnostic",
        source=source,
        level=level,
        category=category,
        message=message,
        detail=detail,
    )
