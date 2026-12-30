"""
Encrypted Secret Storage for Caltra Studio API keys.

Supports three backends with zero native third-party dependencies:
1. `electron-keychain`: Authenticated AES-style CTR + HMAC-SHA256 encryption using
   the master key passed in `CALTRA_SECRET_KEY` (unsealed by Electron `safeStorage`
   via macOS Keychain / Windows DPAPI / Linux libsecret).
2. `windows-dpapi`: Native Windows `CryptProtectData` / `CryptUnprotectData`
   scoped to the current Windows user account (`CRYPTPROTECT_UI_FORBIDDEN`).
3. `plaintext`: Passthrough fallback for headless Linux CI environments without DBus/Keyring.
"""

from __future__ import annotations

import base64
import ctypes
import hashlib
import hmac
import os

ENV_MASTER_KEY = "CALTRA_SECRET_KEY"
PREFIX_ENC = "enc:v1:"
PREFIX_DPAPI = "dpapi:v1:"
CRYPTPROTECT_UI_FORBIDDEN = 0x1


def active_secret_backend() -> str:
    """Return the active secret protection backend identifier."""
    if os.getenv(ENV_MASTER_KEY, "").strip():
        return "electron-keychain"
    if os.name == "nt":
        return "windows-dpapi"
    return "plaintext"


def is_encrypted_secret(value: str) -> bool:
    return value.startswith((PREFIX_ENC, PREFIX_DPAPI))


def _derive_keys(master_secret: str) -> tuple[bytes, bytes]:
    raw = master_secret.encode("utf-8")
    enc_key = hashlib.sha256(b"caltra-secret-enc-v1:" + raw).digest()
    mac_key = hashlib.sha256(b"caltra-secret-mac-v1:" + raw).digest()
    return enc_key, mac_key


def _xor_keystream(enc_key: bytes, nonce: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    offset = 0
    counter = 0
    while offset < len(data):
        block = hashlib.sha256(enc_key + nonce + counter.to_bytes(4, "big")).digest()
        take = min(len(block), len(data) - offset)
        for i in range(take):
            out[offset + i] = data[offset + i] ^ block[i]
        offset += take
        counter += 1
    return bytes(out)


def _encrypt_with_master(plaintext: str, master_secret: str) -> str:
    enc_key, mac_key = _derive_keys(master_secret)
    nonce = os.urandom(16)
    ct = _xor_keystream(enc_key, nonce, plaintext.encode("utf-8"))
    tag = hmac.new(mac_key, b"v1" + nonce + ct, hashlib.sha256).digest()
    return PREFIX_ENC + base64.b64encode(nonce + ct + tag).decode("ascii")


def _decrypt_with_master(token: str, master_secret: str) -> str:
    raw = base64.b64decode(token[len(PREFIX_ENC) :].encode("ascii"))
    if len(raw) < 48:
        raise ValueError("Corrupted encrypted secret payload.")
    nonce = raw[:16]
    tag = raw[-32:]
    ct = raw[16:-32]
    enc_key, mac_key = _derive_keys(master_secret)
    expected = hmac.new(mac_key, b"v1" + nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise ValueError("Secret integrity check failed (wrong key or tampered data).")
    return _xor_keystream(enc_key, nonce, ct).decode("utf-8")


if os.name == "nt":
    from ctypes import wintypes

    class _DATA_BLOB(ctypes.Structure):
        _fields_ = [
            ("cbData", wintypes.DWORD),
            ("pbData", ctypes.POINTER(ctypes.c_ubyte)),
        ]

    _crypt32 = ctypes.windll.crypt32  # type: ignore[attr-defined]
    _kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    _crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        wintypes.LPCWSTR,
        ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    _crypt32.CryptProtectData.restype = wintypes.BOOL
    _crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        ctypes.POINTER(wintypes.LPWSTR),
        ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    _crypt32.CryptUnprotectData.restype = wintypes.BOOL
    _kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    _kernel32.LocalFree.restype = ctypes.c_void_p

    def _dpapi_protect(plaintext: str) -> str:
        raw = plaintext.encode("utf-8")
        if not raw:
            return ""
        buf = (ctypes.c_ubyte * len(raw))(*raw)
        blob_in = _DATA_BLOB(len(raw), buf)
        blob_out = _DATA_BLOB()
        ok = _crypt32.CryptProtectData(
            ctypes.byref(blob_in),
            "CaltraSecret",
            None,
            None,
            None,
            CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(blob_out),
        )
        if not ok:
            raise OSError(f"CryptProtectData failed: {ctypes.GetLastError()}")
        try:
            protected = ctypes.string_at(blob_out.pbData, blob_out.cbData)
            return PREFIX_DPAPI + base64.b64encode(protected).decode("ascii")
        finally:
            if blob_out.pbData:
                _kernel32.LocalFree(blob_out.pbData)

    def _dpapi_unprotect(token: str) -> str:
        raw = base64.b64decode(token[len(PREFIX_DPAPI) :].encode("ascii"))
        if not raw:
            return ""
        buf = (ctypes.c_ubyte * len(raw))(*raw)
        blob_in = _DATA_BLOB(len(raw), buf)
        blob_out = _DATA_BLOB()
        ok = _crypt32.CryptUnprotectData(
            ctypes.byref(blob_in),
            None,
            None,
            None,
            None,
            CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(blob_out),
        )
        if not ok:
            raise OSError(f"CryptUnprotectData failed: {ctypes.GetLastError()}")
        try:
            return ctypes.string_at(blob_out.pbData, blob_out.cbData).decode("utf-8")
        finally:
            if blob_out.pbData:
                _kernel32.LocalFree(blob_out.pbData)


def encrypt_secret(plaintext: str) -> str:
    """Encrypt a secret string using the strongest available local backend."""
    if not plaintext:
        return ""
    master = os.getenv(ENV_MASTER_KEY, "").strip()
    if master:
        return _encrypt_with_master(plaintext, master)
    if os.name == "nt":
        return _dpapi_protect(plaintext)
    return plaintext


def decrypt_secret(stored: str) -> str:
    """Decrypt a stored secret, accepting legacy plaintext transparently."""
    if not stored:
        return ""
    if stored.startswith(PREFIX_ENC):
        master = os.getenv(ENV_MASTER_KEY, "").strip()
        if not master:
            raise ValueError(f"Cannot decrypt {PREFIX_ENC} secret without {ENV_MASTER_KEY}.")
        return _decrypt_with_master(stored, master)
    if stored.startswith(PREFIX_DPAPI):
        if os.name != "nt":
            raise ValueError("DPAPI secrets can only be decrypted on Windows.")
        return _dpapi_unprotect(stored)
    return stored
