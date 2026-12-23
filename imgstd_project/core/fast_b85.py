"""
IMGSTD Fast Vectorized Base85 Module.
Vectorized implementation of RFC 1924 Base85 encoding/decoding using NumPy.
Provides ~10x speedup over pure-Python standard library base64.b85encode/b85decode.
100% bit-compatible with standard base64.b85.
"""

import base64
import numpy as np

# Master Base85 alphabet table from standard library
_TABLE = np.frombuffer(base64._b85alphabet, dtype=np.uint8)

# Reverse lookup table for decoding (255 sentinel rejects any byte outside RFC-1924 alphabet)
_REV_TABLE = np.full(256, 255, dtype=np.uint64)
for _i, _b in enumerate(base64._b85alphabet):
    _REV_TABLE[_b] = _i

# Powers of 85 for 5-character big-endian accumulation (computed in uint64 to detect >u32::MAX overflow)
_P4 = np.uint64(52200625)  # 85^4
_P3 = np.uint64(614125)    # 85^3
_P2 = np.uint64(7225)      # 85^2
_P1 = np.uint64(85)        # 85^1
_U32_MAX = np.uint64(0xFFFFFFFF)


from imgstd_project.core._rust_bridge import RUST_ACCEL


def _b85encode_py(raw: bytes) -> str:
    """
    Vectorized Base85 encoder (Python/NumPy fallback).
    Falls back to base64.b85encode for tiny payloads (< 64 bytes) to avoid array setup overhead.
    """
    n = len(raw)
    if n < 64:
        return base64.b85encode(raw).decode("ascii")

    padding = (-n) % 4
    if padding:
        raw_padded = raw + b"\x00" * padding
    else:
        raw_padded = raw

    u32 = np.frombuffer(raw_padded, dtype=">u4").copy()
    c4 = (u32 % 85).astype(np.uint8); u32 //= 85
    c3 = (u32 % 85).astype(np.uint8); u32 //= 85
    c2 = (u32 % 85).astype(np.uint8); u32 //= 85
    c1 = (u32 % 85).astype(np.uint8); u32 //= 85
    c0 = (u32 % 85).astype(np.uint8)

    out = np.column_stack([_TABLE[c0], _TABLE[c1], _TABLE[c2], _TABLE[c3], _TABLE[c4]]).ravel()
    if padding:
        out = out[:-padding]
    return out.tobytes().decode("ascii")


def b85encode(raw: bytes) -> str:
    if RUST_ACCEL is not None:
        return RUST_ACCEL.b85encode_rs(raw)
    return _b85encode_py(raw)


def _b85decode_py(s: str) -> bytes:
    """
    Strict RFC-1924 vectorized Base85 decoder (Python/NumPy fallback).
    Matches Rust `b85_decode` and stdlib `base64.b85decode`: rejects invalid length (mod 5 == 1),
    non-ASCII / out-of-alphabet characters, and 5-char chunks overflowing u32::MAX.
    """
    if not isinstance(s, str):
        raise ValueError("Base85 input must be an ASCII string.")
    n = len(s)
    if n == 0:
        return b""
    if n % 5 == 1:
        raise ValueError(f"Invalid Base85 length {n}: cannot have remainder 1 mod 5.")
    try:
        raw_ascii = s.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError("Invalid non-ASCII character in Base85 payload.") from exc

    if n < 64:
        return base64.b85decode(raw_ascii)

    enc_bytes = np.frombuffer(raw_ascii, dtype=np.uint8)
    padding = (-n) % 5
    if padding:
        enc_bytes = np.r_[enc_bytes, np.full(padding, _TABLE[-1], dtype=np.uint8)]

    chars = enc_bytes.reshape(-1, 5)
    vals = _REV_TABLE[chars]
    if np.any(vals >= 85):
        bad_idx = int(np.flatnonzero(vals.ravel() >= 85)[0])
        bad_byte = int(enc_bytes[bad_idx])
        raise ValueError(f"Invalid Base85 byte 0x{bad_byte:02x} at position {bad_idx}.")

    acc = (vals[:, 0] * _P4 +
           vals[:, 1] * _P3 +
           vals[:, 2] * _P2 +
           vals[:, 3] * _P1 +
           vals[:, 4])
    if np.any(acc > _U32_MAX):
        bad_chunk = int(np.flatnonzero(acc > _U32_MAX)[0])
        raise ValueError(f"Base85 chunk overflow (> 0xFFFFFFFF) at chunk {bad_chunk}.")

    out = acc.astype(">u4").tobytes()
    if padding:
        out = out[:-padding]
    return out


def b85decode(s: str) -> bytes:
    if RUST_ACCEL is not None:
        return RUST_ACCEL.b85decode_rs(s)
    return _b85decode_py(s)
