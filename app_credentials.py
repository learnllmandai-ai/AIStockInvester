"""Encrypted per-browser credential persistence."""

from __future__ import annotations

import hashlib
from contextlib import closing
from pathlib import Path
import re
import secrets
import sqlite3
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

_COOKIE_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9_-]{43}$")
_CREDENTIAL_NAMES = {"gemini_api_key", "alpaca_api_key", "alpaca_secret_key"}


def get_or_create_user_id(cookie_value: Any) -> tuple[str, bool]:
    """Return a valid opaque browser identity and whether it must be written."""
    if isinstance(cookie_value, str) and _COOKIE_TOKEN_PATTERN.fullmatch(cookie_value):
        return cookie_value, False
    return secrets.token_urlsafe(32), True


class CredentialStore:
    """Store API credentials encrypted at rest and partitioned by browser identity."""

    def __init__(self, database_path: Path, encryption_key: str | bytes | None = None) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._fernet = Fernet(self._resolve_key(encryption_key))
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS credentials (
                    user_id_hash TEXT NOT NULL,
                    credential_name TEXT NOT NULL,
                    encrypted_value BLOB NOT NULL,
                    PRIMARY KEY (user_id_hash, credential_name)
                )
                """
            )

    def _resolve_key(self, configured_key: str | bytes | None) -> bytes:
        if configured_key:
            return configured_key.encode("ascii") if isinstance(configured_key, str) else configured_key

        key_path = self.database_path.with_name(".credential_store.key")
        try:
            return key_path.read_bytes()
        except FileNotFoundError:
            generated_key = Fernet.generate_key()
            try:
                with key_path.open("xb") as key_file:
                    key_file.write(generated_key)
            except FileExistsError:
                return key_path.read_bytes()
            key_path.chmod(0o600)
            return generated_key

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database_path, timeout=10)

    @staticmethod
    def _user_hash(user_id: str) -> str:
        if not isinstance(user_id, str) or not _COOKIE_TOKEN_PATTERN.fullmatch(user_id):
            raise ValueError("A valid browser identity is required.")
        return hashlib.sha256(user_id.encode("ascii")).hexdigest()

    @staticmethod
    def _validate_name(credential_name: str) -> None:
        if credential_name not in _CREDENTIAL_NAMES:
            raise ValueError(f"Unsupported credential name: {credential_name}")

    def load(self, user_id: str, credential_name: str) -> str | None:
        """Return one decrypted credential, if it has been saved."""
        self._validate_name(credential_name)
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT encrypted_value FROM credentials
                WHERE user_id_hash = ? AND credential_name = ?
                """,
                (self._user_hash(user_id), credential_name),
            ).fetchone()
        if row is None:
            return None
        try:
            return self._fernet.decrypt(row[0]).decode("utf-8")
        except (InvalidToken, UnicodeDecodeError) as exc:
            raise RuntimeError(
                "Saved credentials could not be decrypted. Restore the original "
                "CREDENTIAL_STORE_KEY before continuing."
            ) from exc

    def save(self, user_id: str, credential_name: str, value: str) -> None:
        """Encrypt and persist one credential; blank values remove it."""
        self._validate_name(credential_name)
        user_hash = self._user_hash(user_id)
        with closing(self._connect()) as connection:
            with connection:
                if not value.strip():
                    connection.execute(
                        "DELETE FROM credentials WHERE user_id_hash = ? AND credential_name = ?",
                        (user_hash, credential_name),
                    )
                    return
                encrypted_value = self._fernet.encrypt(value.strip().encode("utf-8"))
                connection.execute(
                    """
                    INSERT INTO credentials (user_id_hash, credential_name, encrypted_value)
                    VALUES (?, ?, ?)
                    ON CONFLICT(user_id_hash, credential_name)
                    DO UPDATE SET encrypted_value = excluded.encrypted_value
                    """,
                    (user_hash, credential_name, encrypted_value),
                )
