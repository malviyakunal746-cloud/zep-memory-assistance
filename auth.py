"""Local accounts: SQLite + scrypt password hashing + brute-force lockout.

This gives every person a private identity (and so a private Zep memory) protected
by a password. Passwords are never stored, only a salted scrypt hash.
"""

import contextlib
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import time
from dataclasses import dataclass
from typing import Optional

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD_LEN = 8
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_SECONDS = 300

_SCRYPT = dict(n=2**14, r=8, p=1, dklen=32)
_DUMMY_SALT = b"\x00" * 16  # used so unknown usernames take as long as real ones


class AuthError(Exception):
    """Raised with a message that is safe to show to the user."""


@dataclass(frozen=True)
class Account:
    username: str
    first_name: str
    last_name: str

    @property
    def user_id(self) -> str:
        """Zep user id. The prefix keeps it apart from v1/v2 name-based ids."""
        return f"user_{self.username.lower()}"

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}".strip()


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, **_SCRYPT)


class AuthStore:
    def __init__(self, path: str):
        self.path = path
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        with contextlib.closing(self._conn()) as c, c:
            c.execute(
                """CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY COLLATE NOCASE,
                    first_name TEXT NOT NULL,
                    last_name TEXT NOT NULL,
                    salt BLOB NOT NULL,
                    pw_hash BLOB NOT NULL,
                    failed INTEGER NOT NULL DEFAULT 0,
                    locked_until REAL NOT NULL DEFAULT 0,
                    created REAL NOT NULL
                )"""
            )

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    # ---------------------------------------------------------------- register
    def register(
        self, username: str, password: str, first_name: str, last_name: str
    ) -> Account:
        username = (username or "").strip()
        first_name = (first_name or "").strip()
        last_name = (last_name or "").strip()
        if not USERNAME_RE.match(username):
            raise AuthError("Username must be 3-32 characters: letters, digits, _ . -")
        if not first_name or not last_name:
            raise AuthError("Please enter both first and last name.")
        if len(password or "") < MIN_PASSWORD_LEN:
            raise AuthError(f"Password must be at least {MIN_PASSWORD_LEN} characters.")

        salt = secrets.token_bytes(16)
        try:
            with contextlib.closing(self._conn()) as c, c:
                c.execute(
                    "INSERT INTO users (username, first_name, last_name, salt, pw_hash, created)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (username, first_name, last_name, salt, _hash(password, salt), time.time()),
                )
        except sqlite3.IntegrityError:
            raise AuthError("That username is already taken.") from None
        return Account(username, first_name, last_name)

    # ------------------------------------------------------------------- login
    def login(self, username: str, password: str, now: Optional[float] = None) -> Account:
        """Check credentials. Failed attempts are COMMITTED before the error is raised
        (raising inside the `with` block would roll the counter back and disable the
        lockout)."""
        now = time.time() if now is None else now
        username = (username or "").strip()
        error: Optional[AuthError] = None
        account: Optional[Account] = None

        with contextlib.closing(self._conn()) as c, c:
            row = c.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()

            if row is None:
                _hash(password or "", _DUMMY_SALT)  # constant-ish time
                error = AuthError("Invalid username or password.")
            elif row["locked_until"] > now:
                minutes = int((row["locked_until"] - now) // 60) + 1
                error = AuthError(f"Too many failed attempts. Try again in about {minutes} min.")
            elif hmac.compare_digest(_hash(password or "", row["salt"]), row["pw_hash"]):
                c.execute(
                    "UPDATE users SET failed = 0, locked_until = 0 WHERE username = ?",
                    (row["username"],),
                )
                account = Account(row["username"], row["first_name"], row["last_name"])
            else:
                failed = row["failed"] + 1
                locked_until = now + LOCKOUT_SECONDS if failed >= MAX_FAILED_ATTEMPTS else 0
                c.execute(
                    "UPDATE users SET failed = ?, locked_until = ? WHERE username = ?",
                    (0 if locked_until else failed, locked_until, row["username"]),
                )
                error = AuthError("Invalid username or password.")

        if error is not None:
            raise error
        return account

    # ------------------------------------------------------------------ delete
    def delete(self, username: str) -> None:
        with contextlib.closing(self._conn()) as c, c:
            c.execute("DELETE FROM users WHERE username = ?", (username,))
