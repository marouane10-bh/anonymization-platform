"""Encrypted storage of files, with AES-256-GCM in independently authenticated chunks.

Chunks keep memory use constant for videos. The nonce holds the chunk number and a final-chunk
flag, so removing, reordering or truncating chunks is detected. The file's identity is
authenticated as well: a file cannot be swapped for another one.
"""

import base64
import os
import secrets
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.core.exceptions import AnonymizationError, ConfigurationError

_MAGIC = b"ANON1"
_CHUNK = 1 << 20
_TAG = 16
_PREFIX = 7


class StorageError(AnonymizationError):
    """A stored file is missing, modified, or was encrypted with another key."""


def generate_key() -> str:
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode()


def _nonce(prefix: bytes, index: int, last: bool) -> bytes:
    return prefix + index.to_bytes(4, "big") + bytes([last])


class EncryptedStorage:
    def __init__(self, root: Path, key: str) -> None:
        try:
            raw = base64.urlsafe_b64decode(key)
            self._aead = AESGCM(raw)
        except ValueError as exc:
            raise ConfigurationError("The storage key must be 32 bytes in base64") from exc
        if len(raw) != 32:
            raise ConfigurationError("The storage key must be 32 bytes in base64")
        self._root = root
        root.mkdir(parents=True, exist_ok=True, mode=0o700)

    def _path(self, name: str) -> Path:
        # Names are built by the application ("<uuid>.output"); this is a second barrier.
        if not name.replace("-", "").replace(".", "").isalnum() or ".." in name:
            raise StorageError("Invalid storage name")
        return self._root / name

    def write(self, name: str, source: BinaryIO) -> None:
        target = self._path(name)
        partial = target.with_name(target.name + ".part")
        prefix = os.urandom(_PREFIX)
        descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(descriptor, "wb") as out:
                out.write(_MAGIC + prefix)
                index, chunk = 0, source.read(_CHUNK)
                while True:
                    following = source.read(_CHUNK)
                    nonce = _nonce(prefix, index, not following)
                    out.write(self._aead.encrypt(nonce, chunk, name.encode()))
                    if not following:
                        break
                    index, chunk = index + 1, following
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)

    def read(self, name: str) -> Iterator[bytes]:
        """Yield decrypted chunks; each one is authenticated before it is returned."""
        try:
            stream = self._path(name).open("rb")
        except OSError as exc:
            raise StorageError("The file is not available") from exc
        with stream:
            header = stream.read(len(_MAGIC) + _PREFIX)
            if not header.startswith(_MAGIC):
                raise StorageError("The stored file is corrupted")
            prefix = header[len(_MAGIC) :]
            index, chunk = 0, stream.read(_CHUNK + _TAG)
            while True:
                following = stream.read(_CHUNK + _TAG)
                try:
                    yield self._aead.decrypt(
                        _nonce(prefix, index, not following), chunk, name.encode()
                    )
                except InvalidTag as exc:
                    raise StorageError("The stored file is corrupted") from exc
                if not following:
                    return
                index, chunk = index + 1, following

    def read_all(self, name: str) -> bytes:
        return b"".join(self.read(name))

    def exists(self, name: str) -> bool:
        return self._path(name).is_file()

    def delete(self, name: str) -> None:
        self._path(name).unlink(missing_ok=True)

    def names(self) -> list[str]:
        return [p.name for p in self._root.iterdir() if p.is_file()]
