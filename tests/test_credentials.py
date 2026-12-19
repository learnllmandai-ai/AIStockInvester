"""Tests for encrypted per-browser credential persistence."""

from __future__ import annotations

from pathlib import Path

from cryptography.fernet import Fernet

from app_credentials import CredentialStore, get_or_create_user_id


def test_app_shared_app_name_imports() -> None:
    from app_shared import APP_NAME

    assert APP_NAME == "Nova Agent"


def test_credentials_are_encrypted_and_isolated_by_browser(tmp_path: Path) -> None:
    database_path = tmp_path / "credentials.sqlite3"
    encryption_key = Fernet.generate_key()
    store = CredentialStore(database_path, encryption_key)
    user_one, _ = get_or_create_user_id(None)
    user_two, _ = get_or_create_user_id(None)

    store.save(user_one, "gemini_api_key", "gemini-secret")
    store.save(user_one, "alpaca_secret_key", "alpaca-secret")

    reloaded = CredentialStore(database_path, encryption_key)
    assert reloaded.load(user_one, "gemini_api_key") == "gemini-secret"
    assert reloaded.load(user_one, "alpaca_secret_key") == "alpaca-secret"
    assert reloaded.load(user_two, "gemini_api_key") is None
    assert b"gemini-secret" not in database_path.read_bytes()
    assert b"alpaca-secret" not in database_path.read_bytes()

    reloaded.save(user_one, "gemini_api_key", "")
    assert reloaded.load(user_one, "gemini_api_key") is None


def test_invalid_cookie_identity_is_replaced() -> None:
    token, should_set_cookie = get_or_create_user_id("invalid")
    assert len(token) == 43
    assert should_set_cookie is True

    existing_token, should_set_cookie = get_or_create_user_id(token)
    assert existing_token == token
    assert should_set_cookie is False
