"""
IMGSTD Decoder Module — V01 through V04.
Reconstructs 100% bit-exact 8-bit image from an IMGSTD::V01..V04 stream with strict bounds checks.
"""

import os
import time
import base64
from typing import Union, Optional, Tuple, Dict, Any
import numpy as np
import cv2
import zstandard as zstd

from .extractor import RLECodec
from .verifier import IntegrityVerifier
from .fast_b85 import b85decode

MAX_WIDTH = 16384
MAX_HEIGHT = 16384
MAX_CHANNELS = 4
MAX_PIXELS = 64_000_000  # 64 MP ceiling (256 MB max RGBA frame)
MAX_STREAM_BYTES = 512 * 1024 * 1024


class IntegrityError(Exception):
    """Raised when cryptographic or pixel integrity verification fails."""
    pass


def _validate_dimensions(w: int, h: int, c: int) -> None:
    if w <= 0 or h <= 0 or w > MAX_WIDTH or h > MAX_HEIGHT:
        raise ValueError(f"Unsafe or invalid image dimensions: {w}x{h} (max {MAX_WIDTH}x{MAX_HEIGHT}).")
    if c not in (1, 3, 4):
        raise ValueError(f"Unsupported channel count: {c} (expected 1, 3, or 4).")
    if (w * h) > MAX_PIXELS:
        raise ValueError(f"Image pixel count {w * h} exceeds safety limit ({MAX_PIXELS} pixels).")


class IMGSTDDecoder:
    """
    Semantic-Lossless Image Decoder supporting V01 through V04 streams.
    Enforces strict decompression size ceilings and array index validation.
    """

    def __init__(self):
        self._dctx = zstd.ZstdDecompressor()

    def _read_stream(self, input_source: str) -> str:
        """Reads stream from string or file path safely."""
        if not isinstance(input_source, str) or "\x00" in input_source:
            raise ValueError("Invalid IMGSTD input source.")
        if input_source.startswith("IMGSTD::"):
            if len(input_source.encode("utf-8", errors="ignore")) > MAX_STREAM_BYTES:
                raise ValueError(f"Stream exceeds maximum allowed size ({MAX_STREAM_BYTES} bytes).")
            return input_source
        if len(input_source) < 4096 and os.path.isfile(input_source):
            if os.path.getsize(input_source) > MAX_STREAM_BYTES:
                raise ValueError(f"Stream file exceeds maximum allowed size ({MAX_STREAM_BYTES} bytes).")
            with open(input_source, "r", encoding="utf-8") as f:
                return f.read()
        return input_source

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def decode(
        self,
        input_source: str,
        output_image_path: Optional[str] = None,
        verify_sha: bool = True
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reconstructs the 100% bit-exact image from an IMGSTD stream (V01 or V02).

        Returns:
            image (np.ndarray): The restored uint8 image matrix (H, W, C).
            metrics (dict): Performance, verification status, and audit report.
        """
        t_start = time.perf_counter()
        stream = self._read_stream(input_source)

        if not stream.startswith("IMGSTD::"):
            raise ValueError("Invalid stream: missing IMGSTD magic prefix.")

        if stream.startswith("IMGSTD::V04") or stream.startswith("IMGSTD::V03") or stream.startswith("IMGSTD::V02"):
            reconstructed, metrics = self._decode_v02(stream, t_start, verify_sha=verify_sha)
        else:
            # V01 or any older format
            reconstructed, metrics = self._decode_v01(stream, t_start, verify_sha=verify_sha)

        # Save image if output path specified
        if output_image_path:
            c = reconstructed.shape[2] if len(reconstructed.shape) > 2 else 1
            save_img = reconstructed
            if c == 3:
                save_img = cv2.cvtColor(reconstructed, cv2.COLOR_RGB2BGR)
            elif c == 4:
                save_img = cv2.cvtColor(reconstructed, cv2.COLOR_RGBA2BGRA)
            if not cv2.imwrite(output_image_path, save_img, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Failed to write decoded image to '{output_image_path}'.")
            metrics["output_path"] = output_image_path

        return reconstructed, metrics

    # ------------------------------------------------------------------
    # V02 decoder
    # ------------------------------------------------------------------

    def _decode_v02(self, stream: str, t_start: float, verify_sha: bool = True) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Decodes an IMGSTD::V02 stream."""

        # 1. Parse [HDR]
        hdr_map = self._parse_hdr(stream)
        w = int(hdr_map["W"])
        h = int(hdr_map["H"])
        c = int(hdr_map["C"])
        _validate_dimensions(w, h, c)
        expected_sha = hdr_map["SHA256"]
        if expected_sha == "SEMANTIC_REF":
            raise ValueError(
                "Cannot decode pixels from a SEMANTIC_REF IMGSTD stream (no lossless residuals stored; use inspect_imgstd)."
            )

        # 2. Extract [SEM] block
        sem_block = self._extract_block(stream, hdr_map, "SEM", "[SEM]", "[/SEM]")

        # 3. Parse label map from LABEL_MAP_Z85 line in [SEM]
        t_base_start = time.perf_counter()
        label_map_b85 = None
        color_lut = np.zeros((256, c), dtype=np.uint8)
        region_count = 0

        for line in sem_block.strip().split("\n"):
            line = line.strip()
            if line.startswith("LABEL_MAP_Z85:"):
                label_map_b85 = line[len("LABEL_MAP_Z85:"):]
            elif line.startswith("REG:"):
                region_count += 1
                parts = line.split("|")
                fd = {}
                for p in parts:
                    if ":" in p:
                        fk, fv = p.split(":", 1)
                        fd[fk] = fv
                label_id = int(fd["REG"])
                if not (0 <= label_id <= 255):
                    raise ValueError(f"Out-of-range label_id in [SEM]: {label_id}")
                rgb = [int(v) for v in fd["RGB"].split(",")]
                if len(rgb) < c or any(not (0 <= v <= 255) for v in rgb[:c]):
                    raise ValueError(f"Invalid RGB channel values in REG:{label_id}")
                color_lut[label_id] = rgb[:c]

        if label_map_b85 is None:
            raise ValueError("Malformed V02+ stream: missing LABEL_MAP_Z85 in [SEM].")

        res_block = self._extract_block(stream, hdr_map, "RES", "[RES]", "[/RES]")
        res_content = res_block.replace("[RES]", "").replace("[/RES]", "").strip()

        from imgstd_project.core._rust_bridge import RUST_ACCEL
        if RUST_ACCEL is not None:
            encoding_tag = "ZSTD+YCOCG_HDELTA+BASE85" if "YCOCG_HDELTA" in hdr_map.get("PRED", "YCOCG_HDELTA") else "ZSTD+BASE85"
            reconstructed, recon_sha = RUST_ACCEL.decode_v02_reconstruct_rs(
                label_map_b85,
                res_content,
                np.ascontiguousarray(color_lut, dtype=np.uint8),
                w,
                h,
                c,
                encoding_tag,
            )
            t_base_ms = 0.0
            t_res_ms = (time.perf_counter() - t_base_start) * 1000.0
            sha_match = (recon_sha == expected_sha)
            if verify_sha and not sha_match:
                raise IntegrityError(
                    f"V02 integrity failed! Expected SHA: {expected_sha}, Reconstructed SHA: {recon_sha}"
                )
        else:
            # Decompress label map with exact bounded output ceiling
            expected_label_bytes = h * w
            label_map_bytes = self._dctx.decompress(b85decode(label_map_b85), max_output_size=expected_label_bytes)
            if len(label_map_bytes) != expected_label_bytes:
                raise ValueError(f"Corrupted LABEL_MAP payload: expected {expected_label_bytes} bytes, got {len(label_map_bytes)}.")
            label_map = np.frombuffer(label_map_bytes, dtype=np.uint8).reshape(h, w)

            # Build base canvas via LUT
            base_canvas = color_lut[label_map]  # (H, W, c)
            t_base_ms = (time.perf_counter() - t_base_start) * 1000.0

            # 4. Extract and decompress [RES] with exact bounded output ceiling
            t_res_start = time.perf_counter()
            compressed_bytes = b85decode(res_content)
            expected_res_bytes = h * w * c
            delta_raw = self._dctx.decompress(compressed_bytes, max_output_size=expected_res_bytes)
            if len(delta_raw) != expected_res_bytes:
                raise ValueError(f"Corrupted [RES] payload: expected {expected_res_bytes} bytes, got {len(delta_raw)}.")
            delta = np.frombuffer(delta_raw, dtype=np.uint8).reshape(h, w, c)
            t_res_ms = (time.perf_counter() - t_res_start) * 1000.0

            # 5. Reverse horizontal delta (ultra-fast in-place uint8 accumulator)
            pred = np.add.accumulate(delta, axis=1, dtype=np.uint8)

            # 6. Reverse YCoCg-R (3-channel only, fully vectorized in uint8)
            if c == 3:
                G = pred[:, :, 0]
                Co = pred[:, :, 1]
                Cg = pred[:, :, 2]
                residual = np.empty_like(pred)
                residual[:, :, 0] = G + Co
                residual[:, :, 1] = G
                residual[:, :, 2] = G + Cg
            else:
                residual = pred

            # 7. Reconstruct image
            reconstructed = base_canvas + residual  # uint8 wrap

            # 8. Cryptographic verification
            recon_sha = IntegrityVerifier.compute_sha256(reconstructed)
            sha_match = (recon_sha == expected_sha)
            if verify_sha and not sha_match:
                raise IntegrityError(
                    f"V02 integrity failed! Expected SHA: {expected_sha}, Reconstructed SHA: {recon_sha}"
                )

        if stream.startswith("IMGSTD::V04"):
            protocol = "IMGSTD::V04"
        elif stream.startswith("IMGSTD::V03"):
            protocol = "IMGSTD::V03"
        else:
            protocol = "IMGSTD::V02"
        total_time_ms = (time.perf_counter() - t_start) * 1000.0
        metrics = {
            "verified": sha_match,
            "protocol": protocol,
            "sha256": recon_sha,
            "expected_sha256": expected_sha,
            "sha256_match": sha_match,
            "mse": 0.0 if sha_match else None,
            "psnr_db": float("inf") if sha_match else None,
            "diff_pixel_count": 0 if sha_match else None,
            "fidelity_percentage": 100.0 if sha_match else None,
            "edited": not sha_match,
            "dimensions": {"width": w, "height": h, "channels": c},
            "region_count": region_count,
            "total_decode_time_ms": round(total_time_ms, 2),
            "base_reconstruct_time_ms": round(t_base_ms, 2),
            "residual_decompress_time_ms": round(t_res_ms, 2),
        }
        return reconstructed, metrics

    # ------------------------------------------------------------------
    # V01 decoder (fallback)
    # ------------------------------------------------------------------

    def _decode_v01(self, stream: str, t_start: float, verify_sha: bool = True) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Decodes an IMGSTD::V01 stream."""

        hdr_map = self._parse_hdr(stream)
        w = int(hdr_map["W"])
        h = int(hdr_map["H"])
        c = int(hdr_map["C"])
        _validate_dimensions(w, h, c)
        expected_sha = hdr_map["SHA256"]
        if expected_sha == "SEMANTIC_REF":
            raise ValueError(
                "Cannot decode pixels from a SEMANTIC_REF IMGSTD stream (no lossless residuals stored; use inspect_imgstd)."
            )

        sem_block = self._extract_block(stream, hdr_map, "SEM", "[SEM]", "[/SEM]")
        res_block = self._extract_block(stream, hdr_map, "RES", "[RES]", "[/RES]")

        # Reconstruct base canvas (V01: RLE masks)
        t_base_start = time.perf_counter()
        base_canvas = np.zeros((h, w, c), dtype=np.uint8)
        region_count = 0

        for line in sem_block.strip().split("\n"):
            line = line.strip()
            if not line.startswith("REG:"):
                continue
            region_count += 1
            parts = line.split("|")
            fd = {}
            for p in parts:
                if ":" in p:
                    fk, fv = p.split(":", 1)
                    fd[fk] = fv
            bx, by, bw, bh = [int(v) for v in fd["BOX"].split(",")]
            if bx < 0 or by < 0 or bw <= 0 or bh <= 0 or (bx + bw) > w or (by + bh) > h:
                raise ValueError(f"Out-of-bounds V01 region box: {(bx, by, bw, bh)} for {w}x{h}")
            rgb = [int(v) for v in fd["RGB"].split(",")]
            if len(rgb) < c or any(not (0 <= v <= 255) for v in rgb[:c]):
                raise ValueError(f"Invalid V01 RGB values: {rgb}")
            rle_str = fd.get("RLE", "")
            mask = RLECodec.decode(rle_str, (bh, bw))
            base_canvas[by:by + bh, bx:bx + bw][mask] = rgb[:c]

        t_base_ms = (time.perf_counter() - t_base_start) * 1000.0

        # Decompress residual with strict output bound
        t_res_start = time.perf_counter()
        res_content = res_block.replace("[RES]", "").replace("[/RES]", "").strip()
        compressed_bytes = base64.b85decode(res_content.encode("ascii"))
        expected_res_bytes = h * w * c
        residual_raw = self._dctx.decompress(compressed_bytes, max_output_size=expected_res_bytes)
        if len(residual_raw) != expected_res_bytes:
            raise ValueError(f"Corrupted V01 [RES] payload: expected {expected_res_bytes} bytes, got {len(residual_raw)}.")
        residual = np.frombuffer(residual_raw, dtype=np.uint8).reshape((h, w, c))
        t_res_ms = (time.perf_counter() - t_res_start) * 1000.0

        reconstructed = base_canvas + residual

        recon_sha = IntegrityVerifier.compute_sha256(reconstructed)
        sha_match = (recon_sha == expected_sha)
        if verify_sha and not sha_match:
            raise IntegrityError(
                f"V01 integrity failed! Expected SHA: {expected_sha}, Reconstructed SHA: {recon_sha}"
            )

        total_time_ms = (time.perf_counter() - t_start) * 1000.0
        metrics = {
            "verified": sha_match,
            "protocol": "IMGSTD::V01",
            "sha256": recon_sha,
            "expected_sha256": expected_sha,
            "sha256_match": sha_match,
            "mse": 0.0 if sha_match else None,
            "psnr_db": float("inf") if sha_match else None,
            "diff_pixel_count": 0 if sha_match else None,
            "fidelity_percentage": 100.0 if sha_match else None,
            "edited": not sha_match,
            "dimensions": {"width": w, "height": h, "channels": c},
            "region_count": region_count,
            "total_decode_time_ms": round(total_time_ms, 2),
            "base_reconstruct_time_ms": round(t_base_ms, 2),
            "residual_decompress_time_ms": round(t_res_ms, 2),
        }
        return reconstructed, metrics

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _parse_hdr(self, stream: str) -> Dict[str, str]:
        """Parses [HDR] block into a key-value dict."""
        hdr_start = stream.find("[HDR]")
        hdr_end = stream.find("[/HDR]")
        if hdr_start == -1 or hdr_end == -1:
            raise ValueError("Malformed stream: missing [HDR] block.")
        hdr_lines = stream[hdr_start + 5:hdr_end].strip().split("\n")
        hdr_map: Dict[str, str] = {}
        for line in hdr_lines:
            if ":" in line:
                k, v = line.split(":", 1)
                hdr_map[k.strip()] = v.strip()
        return hdr_map

    def _extract_block(
        self, stream: str, hdr_map: Dict[str, str],
        block_name: str, open_tag: str, close_tag: str
    ) -> str:
        """Extracts a named block using exact UTF-8 byte offsets (fast path) or search fallback."""
        offset_key = f"{block_name}_OFFSET"
        len_key = f"{block_name}_LEN"
        if offset_key in hdr_map and len_key in hdr_map:
            off = int(hdr_map[offset_key])
            ln = int(hdr_map[len_key])
            stream_bytes = stream.encode("utf-8")
            if 0 <= off and off + ln <= len(stream_bytes):
                candidate = stream_bytes[off:off + ln].decode("utf-8", errors="replace")
                if candidate.startswith(open_tag):
                    return candidate

        # Fallback: line-anchored search so literal tags inside quotes cannot truncate blocks
        import re
        m_open = re.search(rf"(?m)^{re.escape(open_tag)}\r?$", stream)
        if m_open:
            m_close = re.search(rf"(?m)^{re.escape(close_tag)}\r?$", stream[m_open.end():])
            if m_close:
                return stream[m_open.start():m_open.end() + m_close.end()]
        raise ValueError(f"Malformed stream: missing {open_tag} block.")


def decode_imgstd(
    input_source: str,
    output_image_path: Optional[str] = None,
    verify_sha: bool = True
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Helper function to decode an IMGSTD stream (V01 or V02) and optionally save to disk."""
    decoder = IMGSTDDecoder()
    return decoder.decode(input_source, output_image_path=output_image_path, verify_sha=verify_sha)
