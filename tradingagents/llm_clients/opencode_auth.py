"""The OpenCode Go subscription as the model provider.

OpenCode Go serves models on an OpenAI-compatible endpoint, so the client
registry only needs a base URL and a key. The key comes from
``OPENCODE_API_KEY`` when the person sets it, and otherwise from the sign-in
OpenCode already stores on this machine — the same token its own harness uses,
read straight from its database, read-only.

Nothing here writes to that store: when the token has expired, the message
says to sign in again with OpenCode (``opencode auth login``).
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from pathlib import Path

BASE_URL = "https://opencode.ai/inference/go/v1"
CLIENT_NAME = "tradingagents/0.7.1"
KEY_ENV = "OPENCODE_API_KEY"
LOGIN_HINT = (
    "No OpenCode Go credential found. Set OPENCODE_API_KEY, or sign in once with "
    "`opencode auth login` so its stored token can be reused."
)


class OpenCodeAuthError(RuntimeError):
    """The credential is missing or expired; the message says what to do."""


def headers() -> dict[str, str]:
    """The headers OpenCode Go asks every client to send.

    A stable session id per client instance lets the gateway route and cache;
    the user agent replaces the SDK's generic one, as the terms request.
    """
    return {
        "x-opencode-session": f"tradingagents-{uuid.uuid4().hex}",
        "User-Agent": CLIENT_NAME,
    }


def token() -> str:
    """The API key for the ``opencode`` provider.

    Raises when no usable credential exists, so a run stops before it starts
    rather than at its first model call.
    """
    value, expires = _resolve()
    if expires is not None and expires * 1000 <= _now_ms():
        raise OpenCodeAuthError(
            "The stored OpenCode Go token has expired. Sign in again with "
            "`opencode auth login`, or set OPENCODE_API_KEY."
        )
    return value


def _resolve() -> tuple[str, int | None]:
    """(token, expiry in seconds or None): the env var wins over the store."""
    token = os.environ.get(KEY_ENV, "").strip()
    if token:
        return token, None

    store = _store_path()
    if store is None:
        raise OpenCodeAuthError(LOGIN_HINT)
    try:
        connection = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
        try:
            row = connection.execute(
                "select value from credential where integration_id = 'opencode' "
                "order by active desc, time_updated desc limit 1"
            ).fetchone()
        finally:
            connection.close()
    except sqlite3.Error as exc:
        raise OpenCodeAuthError(f"Could not read the OpenCode credential store {store}: {exc}") from exc

    if not row:
        raise OpenCodeAuthError(LOGIN_HINT)
    try:
        payload = json.loads(row[0])
    except (TypeError, json.JSONDecodeError) as exc:
        raise OpenCodeAuthError("The OpenCode credential entry is not readable JSON.") from exc

    token = str(payload.get("access") or payload.get("key") or "").strip()
    if not token:
        raise OpenCodeAuthError(LOGIN_HINT)
    expires = payload.get("expires")
    return token, int(expires / 1000) if isinstance(expires, (int, float)) else None


def _store_path() -> Path | None:
    override = os.environ.get("OPENCODE_DATA_HOME")
    candidates = []
    if override:
        candidates.append(Path(override).expanduser() / "opencode.db")
    data_home = os.environ.get("XDG_DATA_HOME")
    if data_home:
        candidates.append(Path(data_home) / "opencode" / "opencode.db")
    candidates.append(Path.home() / ".local" / "share" / "opencode" / "opencode.db")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _now_ms() -> int:
    import time

    return int(time.time() * 1000)
