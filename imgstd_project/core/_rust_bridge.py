"""Optional native Rust acceleration bridge (`imgstd_project._imgstd_rs`).

Exports ``RUST_ACCEL`` (`_imgstd_rs` module or ``None``) plus typed wrappers so
all pure-Python / NumPy fallback paths stay intact on platforms without Rust.
"""

from __future__ import annotations

import logging

_logger = logging.getLogger("imgstd.rust")

try:
    from imgstd_project import _imgstd_rs as RUST_ACCEL
except ImportError:  # pragma: no cover - pure-Python fallback
    try:
        import _imgstd_rs as RUST_ACCEL  # type: ignore
    except ImportError:
        RUST_ACCEL = None

if RUST_ACCEL is not None:
    _logger.debug("IMGSTD Rust acceleration (_imgstd_rs) active.")


def is_rust_enabled() -> bool:
    """Return True if the compiled PyO3 Rust acceleration module is loaded."""
    return RUST_ACCEL is not None
