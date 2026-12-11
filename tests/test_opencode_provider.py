"""The OpenCode Go provider: credential resolution and the headers Go requires."""

from __future__ import annotations

import json
import sqlite3
import time

import pytest

from tradingagents.llm_clients import opencode_auth
from tradingagents.llm_clients.api_key_env import get_api_key_env
from tradingagents.llm_clients.openai_client import OPENAI_COMPATIBLE_PROVIDERS, is_openai_compatible


def _store(tmp_path, monkeypatch, payload: dict) -> str:
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    database = tmp_path / "opencode.db"
    connection = sqlite3.connect(database)
    connection.execute(
        "create table credential (id text, integration_id text, label text, value text, "
        "connector_id text, method_id text, active integer, time_created integer, time_updated integer)"
    )
    connection.execute(
        "insert into credential values ('c1', 'opencode', 'Default', ?, null, null, 1, 0, 0)",
        (json.dumps(payload),),
    )
    connection.commit()
    connection.close()
    monkeypatch.setenv("OPENCODE_DATA_HOME", str(tmp_path))
    return str(database)


def test_the_provider_is_registered_against_the_go_endpoint():
    assert is_openai_compatible("opencode")
    spec = OPENAI_COMPATIBLE_PROVIDERS["opencode"]
    assert spec.base_url == "https://opencode.ai/inference/go/v1"
    assert spec.pinned_base_url is True
    assert spec.key_loader is not None
    assert get_api_key_env("opencode") == "OPENCODE_API_KEY"


def test_an_environment_key_wins_over_the_stored_sign_in(tmp_path, monkeypatch):
    _store(tmp_path, monkeypatch, {"access": "stored", "expires": int(time.time() * 1000) + 3_600_000})
    monkeypatch.setenv("OPENCODE_API_KEY", "from-env")
    assert opencode_auth.token() == "from-env"


def test_the_stored_sign_in_is_used_when_no_key_is_set(tmp_path, monkeypatch):
    _store(tmp_path, monkeypatch, {"access": "stored-token", "expires": int(time.time() * 1000) + 3_600_000})
    assert opencode_auth.token() == "stored-token"


def test_an_expired_sign_in_says_to_sign_in_again(tmp_path, monkeypatch):
    _store(tmp_path, monkeypatch, {"access": "stale", "expires": int(time.time() * 1000) - 1_000})
    with pytest.raises(opencode_auth.OpenCodeAuthError, match="opencode auth login"):
        opencode_auth.token()


def test_no_credential_anywhere_names_both_ways_to_supply_one(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.setenv("OPENCODE_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(opencode_auth.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    with pytest.raises(opencode_auth.OpenCodeAuthError, match="OPENCODE_API_KEY"):
        opencode_auth.token()


def test_headers_carry_a_session_id_and_our_own_user_agent():
    headers = opencode_auth.headers()
    assert headers["x-opencode-session"].startswith("tradingagents-")
    assert headers["User-Agent"].startswith("tradingagents/")
    assert headers["x-opencode-session"] != opencode_auth.headers()["x-opencode-session"]


def test_a_stalled_stream_cannot_hang_the_caller():
    """Eight hours on one socket froze a whole sweep; the client must time out."""
    from tradingagents.llm_clients import openai_client

    client = openai_client.OpenAIClient("deepseek-v4.1-flash", provider="opencode")
    assert client.get_llm().request_timeout == openai_client.DEFAULT_REQUEST_TIMEOUT


def test_an_explicit_timeout_still_wins():
    from tradingagents.llm_clients import openai_client

    client = openai_client.OpenAIClient(
        "deepseek-v4.1-flash", provider="opencode", timeout=42.0
    )
    assert client.get_llm().request_timeout == 42.0
