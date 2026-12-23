"""
IMGSTD & VIDSTD Reference Model Context Protocol (MCP) Server.
Exposes sandboxed resources and tools for Zero-Vision AI comprehension and bit-exact decoding.
"""

import os
import re
import math
import json
import logging
from typing import Optional, Dict, Any, Tuple
import numpy as np

logger = logging.getLogger("imgstd.mcp")
_WARNED_DEFAULT_SANDBOX = False
MAX_MCP_INLINE_STREAM_BYTES = 32 * 1024 * 1024
MAX_MCP_VIDEO_FRAMES = int(os.environ.get("IMGSTD_MCP_MAX_FRAMES", "18000"))

_ALLOWED_IMAGE_OUT_EXTS = frozenset({".png", ".bmp", ".tiff", ".tif", ".webp", ".jpg", ".jpeg"})
_ALLOWED_IMGSTD_OUT_EXTS = frozenset({".imgstd"})
_ALLOWED_VIDSTD_OUT_EXTS = frozenset({".vidstd"})

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

from imgstd_project.core.inspector import inspect_imgstd
from imgstd_project.core.decoder import decode_imgstd, MAX_PIXELS, MAX_WIDTH, MAX_HEIGHT
from imgstd_project.core.encoder import encode_image
from imgstd_project.core.video_codec import (
    encode_video_to_vidstd,
    decode_vidstd_to_video,
    extract_vidstd_frame,
    inspect_vidstd,
    get_vidstd_overview,
    search_vidstd_timeline,
    inspect_vidstd_timeframe,
)

# Initialize the MCP Server
mcp = MCPServer(
    name="IMGSTD-Reference-Server"
)

SPEC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "spec"))
VOCAB_PATH = os.path.join(SPEC_DIR, "vocabulary.json")
SPEC_PATH = os.path.join(SPEC_DIR, "protocol_spec.md")


def get_sandbox_root() -> str:
    """
    Returns canonical filesystem sandbox root (IMGSTD_SANDBOX_ROOT or current working directory).
    Set IMGSTD_STRICT_SANDBOX=1 to require explicit IMGSTD_SANDBOX_ROOT, and never allows
    broad OS/drive roots implicitly when IMGSTD_SANDBOX_ROOT is unset.
    """
    global _WARNED_DEFAULT_SANDBOX
    env_root = os.environ.get("IMGSTD_SANDBOX_ROOT")
    if env_root:
        return os.path.realpath(env_root)

    if os.environ.get("IMGSTD_STRICT_SANDBOX", "").strip().lower() in ("1", "true", "yes"):
        raise PermissionError("IMGSTD_SANDBOX_ROOT is required when IMGSTD_STRICT_SANDBOX is enabled.")

    cwd = os.path.realpath(os.getcwd())
    drive, tail = os.path.splitdrive(cwd)
    if tail in ("", "/", "\\") or cwd.lower() in ("/etc", "/usr", "/bin", "/system", "c:\\windows", "c:\\windows\\system32"):
        raise PermissionError(
            f"Refusing broad system/root CWD '{cwd}' as implicit MCP sandbox. Set IMGSTD_SANDBOX_ROOT explicitly."
        )
    if not _WARNED_DEFAULT_SANDBOX:
        logger.warning("IMGSTD_SANDBOX_ROOT not set; using CWD '%s' as MCP sandbox.", cwd)
        _WARNED_DEFAULT_SANDBOX = True
    return cwd


def _ensure_safe_output_path(raw_path: str, allowed_exts: frozenset, overwrite: bool = False) -> str:
    """Resolves output path inside sandbox, enforces safe media extension, and guards overwrites."""
    safe_out = resolve_sandbox_path(raw_path, must_exist=False)
    ext = os.path.splitext(safe_out)[1].lower()
    if ext not in allowed_exts:
        raise ValueError(
            f"Unsupported output extension '{ext or '<none>'}' for '{os.path.basename(safe_out)}'. Allowed: {sorted(allowed_exts)}"
        )
    if not overwrite and os.path.exists(safe_out):
        raise FileExistsError(
            f"Refusing to overwrite existing file '{raw_path}' inside sandbox (pass overwrite=True to replace it)."
        )
    return safe_out


def _validate_inline_stream_size(stream_str: str) -> None:
    if len(stream_str.encode("utf-8", errors="ignore")) > MAX_MCP_INLINE_STREAM_BYTES:
        raise ValueError(
            f"Inline stream exceeds MCP size limit ({MAX_MCP_INLINE_STREAM_BYTES} bytes); pass a sandboxed file path instead."
        )


def _resolve_vidstd_source(vidstd_source: str) -> str:
    """Resolves a VIDSTD stream string or sandboxed .vidstd file path safely."""
    if isinstance(vidstd_source, str) and vidstd_source.startswith("VIDSTD::"):
        _validate_inline_stream_size(vidstd_source)
        return vidstd_source
    return resolve_sandbox_path(vidstd_source, must_exist=True)


def resolve_sandbox_path(raw_path: str, must_exist: bool = False) -> str:
    """
    Validates that raw_path resolves strictly inside get_sandbox_root().
    Blocks path traversal ('..'), out-of-sandbox absolute paths, and symlink escapes.
    """
    if not raw_path or not isinstance(raw_path, str):
        raise ValueError("Path must be a non-empty string.")
    if "\x00" in raw_path:
        raise ValueError("Invalid null byte in path.")

    sandbox = get_sandbox_root()
    candidate = raw_path if os.path.isabs(raw_path) else os.path.join(sandbox, raw_path)
    resolved = os.path.realpath(candidate)

    try:
        common = os.path.commonpath([sandbox, resolved])
    except ValueError as exc:
        raise PermissionError(f"Access denied: path '{raw_path}' is outside sandbox '{sandbox}'.") from exc

    if common != sandbox:
        raise PermissionError(f"Access denied: path '{raw_path}' resolves outside sandbox '{sandbox}'.")

    if must_exist and not os.path.isfile(resolved):
        raise FileNotFoundError(f"File not found inside sandbox: {raw_path}")

    return resolved


@mcp.resource("imgstd://spec/v01")
def get_protocol_specification() -> str:
    """
    Exposes the master vocabulary mapping and protocol specification for IMGSTD V01.
    Allows any connected AI model to look up standard 4-digit class IDs and layout rules.
    """
    vocab_data = {}
    if os.path.exists(VOCAB_PATH):
        with open(VOCAB_PATH, "r", encoding="utf-8") as f:
            vocab_data = json.load(f)

    spec_doc = ""
    if os.path.exists(SPEC_PATH):
        with open(SPEC_PATH, "r", encoding="utf-8") as f:
            spec_doc = f.read()

    combined = {
        "version": "IMGSTD::V01",
        "description": "IMGSTD Master Vocabulary & Protocol Specification",
        "vocabulary": vocab_data,
        "protocol_documentation": spec_doc
    }
    return json.dumps(combined, indent=2, ensure_ascii=False)


@mcp.tool()
def inspect_imgstd_code(imgstd_code: str) -> Dict[str, Any]:
    """
    Ultra-fast O(1) Zero-Vision AI inspection tool.
    Parses ONLY [HDR], [SEM], and [TXT] layers without Computer Vision or pixel decompression.

    Args:
        imgstd_code: Raw IMGSTD:: stream string or sandbox-relative/contained .imgstd file path.
    """
    if isinstance(imgstd_code, str) and imgstd_code.startswith("IMGSTD::"):
        _validate_inline_stream_size(imgstd_code)
        source = imgstd_code
    else:
        source = resolve_sandbox_path(imgstd_code, must_exist=True)
    return inspect_imgstd(source)


@mcp.tool()
def decode_imgstd_to_image(
    imgstd_code: str,
    output_image_path: str,
    verify_sha: bool = True,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Restores an exact 8-bit original image from an IMGSTD stream inside the sandbox.

    Args:
        imgstd_code: Raw IMGSTD:: stream string or sandbox-contained .imgstd file path.
        output_image_path: Target path inside sandbox to write the restored image (e.g. 'restored.png').
        verify_sha: Set to False if decoding intentionally recolored/edited streams.
        overwrite: Must be True to replace an existing file at output_image_path (default False).
    """
    if isinstance(imgstd_code, str) and imgstd_code.startswith("IMGSTD::"):
        _validate_inline_stream_size(imgstd_code)
        source = imgstd_code
    else:
        source = resolve_sandbox_path(imgstd_code, must_exist=True)
    safe_out = _ensure_safe_output_path(output_image_path, _ALLOWED_IMAGE_OUT_EXTS, overwrite=overwrite)
    _, metrics = decode_imgstd(source, output_image_path=safe_out, verify_sha=verify_sha)
    return metrics


@mcp.tool()
def encode_image_to_imgstd(
    input_image_path: str,
    output_code_path: Optional[str] = None,
    scene_model: Optional[str] = None,
    enable_smolvlm2: Optional[bool] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Encodes a sandbox-contained 8-bit image into a Semantic-Lossless IMGSTD::V04 stream.

    Args:
        input_image_path: Sandbox path to source 8-bit image (PNG, JPG, BMP, etc.).
        output_code_path: Optional sandbox path to save the .imgstd file (default: <name>.imgstd).
        scene_model: Optional MobileCLIP2 model override (e.g. "mobileclip2-s0", "mobileclip2-s2", "mobileclip2-l-14").
        enable_smolvlm2: Optional override to run SmolVLM2 generative VLM captioning (true/false).
        overwrite: Must be True to replace an existing file at output_code_path (default False).
    """
    safe_in = resolve_sandbox_path(input_image_path, must_exist=True)
    if not output_code_path:
        base = os.path.splitext(os.path.basename(safe_in))[0]
        output_code_path = f"{base}.imgstd"
    safe_out = _ensure_safe_output_path(output_code_path, _ALLOWED_IMGSTD_OUT_EXTS, overwrite=overwrite)

    code, metrics = encode_image(
        safe_in,
        output_path=safe_out,
        scene_model=scene_model,
        enable_smolvlm2=enable_smolvlm2,
    )
    return {
        "metrics": metrics,
        "output_path": safe_out,
        "imgstd_code": code if len(code) < 32768 else safe_out
    }


@mcp.tool()
def list_available_models() -> Dict[str, Any]:
    """
    Lists all available MobileCLIP2 variants and the optional SmolVLM2 generative VLM,
    including each model's hardware tier (LIGHTWEIGHT, BALANCED, HEAVY, GENERATIVE VLM),
    RAM/speed footprint, local download status, active state, and practical tips.
    """
    from imgstd_project.core.config import get_model_catalog
    return get_model_catalog()


@mcp.tool()
def get_settings() -> Dict[str, Any]:
    """
    Returns the current persistent IMGSTD/VIDSTD settings (scene_model, enable_smolvlm2,
    sample_fps, yolo_conf) along with tailored hardware recommendations and tips.
    """
    from imgstd_project.core.config import load_settings, get_hardware_tips, get_settings_path, detect_hardware_profile
    cfg = load_settings()
    return {
        "settings_path": get_settings_path(),
        "settings": cfg,
        "hardware": detect_hardware_profile(),
        "tips": get_hardware_tips(cfg),
    }


@mcp.tool()
def update_settings(
    scene_model: Optional[str] = None,
    enable_smolvlm2: Optional[bool] = None,
    sample_fps: Optional[float] = None,
    yolo_conf: Optional[float] = None,
    reset: bool = False,
    download_on_select: bool = False
) -> Dict[str, Any]:
    """
    Updates persistent model and performance settings for CLI and MCP runs.
    Model auto-download from MCP is disabled by default (pass download_on_select=True to opt in).

    Args:
        scene_model: MobileCLIP2 variant ID ("mobileclip2-s0", "mobileclip2-s2", "mobileclip2-b", "mobileclip2-s3", "mobileclip2-s4", "mobileclip2-l-14").
        enable_smolvlm2: Enable (true) or disable (false) SmolVLM2 generative VLM by default.
        sample_fps: Default sampling FPS for semantic_only video references (> 0 and <= 60).
        yolo_conf: Default YOLO detection confidence threshold (0.05 to 0.95).
        reset: Set true to restore lightweight CPU defaults.
        download_on_select: Opt-in flag to download newly selected models (default False).
    """
    from imgstd_project.core.config import (
        save_settings,
        reset_settings,
        get_hardware_tips,
        get_settings_path,
        download_model_weights,
    )
    if reset:
        cfg = reset_settings()
        return {
            "updated": True,
            "settings_path": get_settings_path(),
            "settings": cfg,
            "downloaded_models": [],
            "tips": get_hardware_tips(cfg),
        }

    cfg = save_settings({
        "scene_model": scene_model,
        "enable_smolvlm2": enable_smolvlm2,
        "sample_fps": sample_fps,
        "yolo_conf": yolo_conf,
    })
    allow_dl = os.environ.get("IMGSTD_MCP_ALLOW_DOWNLOADS", "1").strip().lower() not in ("0", "false", "no")
    downloaded_models = []
    if download_on_select and allow_dl:
        if scene_model is not None:
            downloaded_models.append(download_model_weights(cfg["scene_model"], quiet=True))
        if enable_smolvlm2 is True:
            downloaded_models.append(download_model_weights("smolvlm2", quiet=True))
    return {
        "updated": True,
        "settings_path": get_settings_path(),
        "settings": cfg,
        "downloaded_models": downloaded_models,
        "tips": get_hardware_tips(cfg),
    }


def _load_stream_or_path(imgstd_code: str) -> str:
    """
    Safely loads a bounded raw IMGSTD stream or reads a strictly sandbox-contained UTF-8 file.
    Uses a single descriptor (`O_NOFOLLOW` where supported + `fstat` regular-file & size checks)
    to narrow filesystem TOCTOU symlink-swap windows.
    """
    import stat as _stat

    if not isinstance(imgstd_code, str) or not imgstd_code:
        raise ValueError("imgstd_code must be a non-empty stream or sandbox file path.")
    if imgstd_code.startswith("IMGSTD::"):
        _validate_inline_stream_size(imgstd_code)
        return imgstd_code
    safe_path = resolve_sandbox_path(imgstd_code, must_exist=True)
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(safe_path, open_flags)
    except OSError as exc:
        raise PermissionError(f"Refused unsafe file open inside sandbox: '{imgstd_code}' ({exc}).") from exc
    try:
        st = os.fstat(fd)
        if not _stat.S_ISREG(st.st_mode):
            raise PermissionError(f"Access denied: '{imgstd_code}' is not a regular file.")
        if st.st_size > MAX_MCP_INLINE_STREAM_BYTES:
            raise ValueError(
                f"IMGSTD file exceeds inspect/recolor memory limit ({MAX_MCP_INLINE_STREAM_BYTES} bytes)."
            )
    except Exception:
        os.close(fd)
        raise
    with os.fdopen(fd, "r", encoding="utf-8") as f:
        return f.read()


def _find_section_span(text: str, open_tag: str, close_tag: str) -> Optional[Tuple[int, int]]:
    m_open = re.search(rf"(?m)^{re.escape(open_tag)}\r?$", text)
    if not m_open:
        return None
    m_close = re.search(rf"(?m)^{re.escape(close_tag)}\r?$", text[m_open.end():])
    if not m_close:
        return None
    return m_open.start(), m_open.end() + m_close.end()


def _recompute_imgstd_headers_and_crc(code: str) -> str:
    """Recomputes UTF-8 byte offsets in [HDR] and CRC32/TOTAL_BYTES in [END] after mutating [SEM]."""
    import zlib

    m_end = re.search(r"(?m)^\[END\]\r?$", code)
    partial = code[:m_end.start()].rstrip("\r\n") if m_end else code.rstrip("\n")

    sem_span = _find_section_span(partial, "[SEM]", "[/SEM]")
    hdr_span = _find_section_span(partial, "[HDR]", "[/HDR]")
    if sem_span is None or hdr_span is None:
        return code

    sem_start, sem_end_full = sem_span
    hdr_end_full = hdr_span[1]
    sem_block = partial[sem_start:sem_end_full]
    sem_bytes = sem_block.encode("utf-8")
    sem_len = len(sem_bytes)
    hdr_part = partial[:hdr_end_full]

    sem_off = len((hdr_part + "\n").encode("utf-8"))

    txt_span = _find_section_span(partial, "[TXT]", "[/TXT]")
    if txt_span is not None:
        txt_block = partial[txt_span[0]:txt_span[1]]
        txt_len = len(txt_block.encode("utf-8"))
        txt_off = sem_off + sem_len + 1
        res_off = txt_off + txt_len + 1
    else:
        txt_off = 0
        txt_len = 0
        res_off = sem_off + sem_len + 1

    res_span = _find_section_span(partial, "[RES]", "[/RES]")
    res_len = len(partial[res_span[0]:res_span[1]].encode("utf-8")) if res_span is not None else 0

    lm_rel = sem_bytes.find(b"LABEL_MAP_Z85:")
    if lm_rel != -1:
        lm_line_end = sem_bytes.find(b"\n", lm_rel)
        lm_len = (lm_line_end - lm_rel) if lm_line_end != -1 else (len(sem_bytes) - lm_rel)
        lm_off = sem_off + lm_rel
    else:
        lm_off = 0
        lm_len = 0

    replacements = {
        "SEM_OFFSET": f"{sem_off:010d}",
        "SEM_LEN": f"{sem_len:010d}",
        "TXT_OFFSET": f"{txt_off:010d}",
        "TXT_LEN": f"{txt_len:010d}",
        "RES_OFFSET": f"{res_off:010d}",
        "RES_LEN": f"{res_len:010d}",
        "LABELMAP_OFFSET": f"{lm_off:010d}",
        "LABELMAP_LEN": f"{lm_len:010d}",
    }
    new_hdr = hdr_part
    for key, val in replacements.items():
        new_hdr = re.sub(rf"({key}:)\d+", rf"\g<1>{val}", new_hdr)

    new_partial = new_hdr + partial[hdr_end_full:]
    partial_bytes = new_partial.encode("utf-8")
    crc32_val = f"{zlib.crc32(partial_bytes) & 0xFFFFFFFF:08x}"
    return f"{new_partial}\n[END]\nCRC32:{crc32_val}\nTOTAL_BYTES:{len(partial_bytes):010d}\n[/END]\n"


@mcp.tool()
def recolor_imgstd_region(imgstd_code: str, region_id: str, new_rgb: list) -> dict:
    """
    Surgical non-destructive region recoloring.
    Modifies ONLY the RGB base color of a specific region in [SEM] while preserving
    the exact [RES] lighting/texture layer, and updates [HDR] byte offsets + [END] CRC32.

    Args:
        imgstd_code: The IMGSTD code string or file path.
        region_id: The region ID to recolor (e.g. "001", "002").
        new_rgb: New [R, G, B] color values (0-255 each).
    """
    import re
    code = _load_stream_or_path(imgstd_code)

    if not isinstance(new_rgb, (list, tuple)) or len(new_rgb) != 3:
        raise ValueError("new_rgb must be a 3-element [R, G, B] list with integers in 0..255.")
    validated_rgb = []
    for ch in new_rgb:
        if isinstance(ch, bool) or not isinstance(ch, (int, np.integer)) or not (0 <= int(ch) <= 255):
            raise ValueError(f"Invalid RGB channel value '{ch}': expected integer in 0..255.")
        validated_rgb.append(int(ch))
    r_val, g_val, b_val = validated_rgb

    # Match line starting with REG:{region_id}| and replace its RGB field
    pattern = rf"(REG:{re.escape(region_id)}\|(?:[^|]*\|)*?RGB:)\d+,\d+,\d+"
    new_code = re.sub(pattern, rf"\g<1>{r_val},{g_val},{b_val}", code)

    if new_code == code:
        return {"success": False, "error": f"Region {region_id} not found in [SEM] block"}

    new_code = _recompute_imgstd_headers_and_crc(new_code)

    return {
        "success": True,
        "region_id": region_id,
        "new_rgb": [r_val, g_val, b_val],
        "modified_code": new_code
    }


@mcp.tool()
def query_region_at_point(imgstd_code: str, x: int, y: int) -> dict:
    """
    Spatial Query API: Returns what semantic object occupies pixel coordinate (X, Y).
    Reads the LABEL_MAP from [SEM] for V02 streams, or bounding-box intersection for V01.

    Args:
        imgstd_code: The IMGSTD code string or file path.
        x: Pixel X coordinate (column).
        y: Pixel Y coordinate (row).
    """
    import base64
    from imgstd_project.core.inspector import inspect_imgstd

    code = _load_stream_or_path(imgstd_code)

    inspection = inspect_imgstd(code)

    # For V02, V03 & V04: check LABEL_MAP if present
    if any(ver in code for ver in ("IMGSTD::V04", "IMGSTD::V03", "IMGSTD::V02")):
        label_map_line = None
        for line in code.split('\n'):
            if line.startswith('LABEL_MAP_Z85:'):
                label_map_line = line[len('LABEL_MAP_Z85:'):]
                break

        if label_map_line:
            import zstandard as zstd
            H = int(inspection['dimensions']['height'])
            W = int(inspection['dimensions']['width'])
            if H <= 0 or W <= 0 or H > MAX_HEIGHT or W > MAX_WIDTH or (H * W) > MAX_PIXELS:
                raise ValueError(f"Unsafe or invalid image dimensions: {W}x{H}")
            compressed = base64.b85decode(label_map_line.encode('ascii'))
            expected_len = H * W
            label_raw = zstd.ZstdDecompressor().decompress(compressed, max_output_size=expected_len)
            if len(label_raw) != expected_len:
                raise ValueError("Corrupted LABEL_MAP payload length.")
            label_map = np.frombuffer(label_raw, dtype=np.uint8).reshape(H, W)

            if 0 <= y < H and 0 <= x < W:
                label_id = int(label_map[y, x])
                if label_id > 0 and label_id - 1 < len(inspection['regions']):
                    reg = inspection['regions'][label_id - 1]
                    res_dict = {
                        "x": x, "y": y,
                        "label_id": label_id,
                        "region_id": reg['region_id'],
                        "kind": reg.get('kind', 'OBJ'),
                        "confidence": reg.get('confidence', 1.00),
                        "role": reg.get('role', reg.get('prominence', 'SECONDARY')),
                        "prominence": reg.get('prominence', 'SECONDARY'),
                        "class_id": reg['class_id'],
                        "class_name": reg['class_name'],
                        "dominant_color_rgb": reg['dominant_color_rgb'],
                        "coverage_percentage": reg['coverage_percentage']
                    }
                    if reg.get('is_reflection') or reg.get('likely_reflection_or_inset'):
                        res_dict["is_reflection"] = True
                        res_dict["likely_reflection_or_inset"] = True
                        res_dict["parent_structure"] = reg.get("parent_structure")
                        res_dict["contained_in"] = reg.get("contained_in")
                    return res_dict

    # Fallback: bounding box intersection for V01
    matches = []
    for reg in inspection['regions']:
        bb = reg['bounding_box']
        if bb['x'] <= x < bb['x'] + bb['width'] and bb['y'] <= y < bb['y'] + bb['height']:
            matches.append(reg)

    if not matches:
        return {"x": x, "y": y, "kind": "BG", "confidence": 1.00, "class_name": "Unclassified Background / Surface", "class_id": "0900"}

    # Return smallest bounding box (most specific region)
    best = min(matches, key=lambda r: r['bounding_box']['width'] * r['bounding_box']['height'])
    return {
        "x": x, "y": y,
        "region_id": best['region_id'],
        "kind": best.get('kind', 'OBJ'),
        "confidence": best.get('confidence', 1.00),
        "class_id": best['class_id'],
        "class_name": best['class_name'],
        "dominant_color_rgb": best['dominant_color_rgb'],
    }


# =====================================================================
# VIDSTD Video Standard MCP Tools (V01)
# =====================================================================

@mcp.tool()
def encode_video_to_vidstd_tool(
    video_path: str,
    output_vidstd_path: Optional[str] = None,
    gop_size: int = 24,
    semantic_only: bool = False,
    sample_fps: Optional[float] = None,
    max_frames: Optional[int] = None,
    scene_model: Optional[str] = None,
    enable_smolvlm2: Optional[bool] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    High-Throughput Lossless Video Encoder & Lightweight AI Reference Builder.
    Compresses any video (.mp4, .avi, etc.) into a VIDSTD::V01 container, or generates a tiny
    SEMANTIC_REF index when semantic_only=True.

    Args:
        video_path: Path to source video file.
        output_vidstd_path: Destination .vidstd path (default: <name>.vidstd).
        gop_size: Group of Pictures size (default: 24 frames = 1 second @ 24fps).
        semantic_only: If True, builds an ultra-fast lightweight AI reference (<1 MB, no pixel payload).
        sample_fps: Optional sampling FPS when semantic_only=True (default: from settings / 2.0).
        max_frames: Optional cap on processed frames.
        scene_model: Optional MobileCLIP2 model override (e.g. "mobileclip2-s0", "mobileclip2-s2", "mobileclip2-l-14").
        enable_smolvlm2: Optional override to run SmolVLM2 generative VLM (true/false).
        overwrite: Must be True to replace an existing file at output_vidstd_path (default False).
    """
    safe_in = resolve_sandbox_path(video_path, must_exist=True)
    if not output_vidstd_path:
        base = os.path.splitext(os.path.basename(safe_in))[0]
        output_vidstd_path = f"{base}.vidstd"
    safe_out = _ensure_safe_output_path(output_vidstd_path, _ALLOWED_VIDSTD_OUT_EXTS, overwrite=overwrite)

    if gop_size <= 0 or gop_size > 300:
        raise ValueError("gop_size must be between 1 and 300.")
    if sample_fps is not None and (not math.isfinite(sample_fps) or sample_fps <= 0 or sample_fps > 60.0):
        raise ValueError("sample_fps must be between 0 (exclusive) and 60.0.")
    max_cap = MAX_MCP_VIDEO_FRAMES
    if max_frames is not None:
        if max_frames <= 0 or max_frames > max_cap:
            raise ValueError(f"max_frames must be between 1 and {max_cap}.")
        eff_max_frames = max_frames
    else:
        eff_max_frames = max_cap

    _, metrics = encode_video_to_vidstd(
        safe_in,
        output_path=safe_out,
        gop_size=gop_size,
        max_frames=eff_max_frames,
        semantic_only=semantic_only,
        sample_fps=sample_fps,
        scene_model=scene_model,
        enable_smolvlm2=enable_smolvlm2,
    )
    metrics["output_path"] = safe_out
    return metrics


@mcp.tool()
def inspect_vidstd_timeline(vidstd_path: str) -> Dict[str, Any]:
    """
    Sub-millisecond Zero-Vision Full-Video AI Comprehension (< 1 ms).
    Reads ONLY [VID_HDR] and [TIMELINE_INDEX] without decoding pixels,
    returning structured scenes, object trajectories, text events, and duration.

    Args:
        vidstd_path: Sandbox-contained path to .vidstd file.
    """
    return inspect_vidstd(_resolve_vidstd_source(vidstd_path))


def _parse_frame_num(raw: object) -> Optional[int]:
    try:
        s = str(raw or "").strip()
        if "(" in s:
            s = s.split("(", 1)[0].strip()
        return int(s) if s else None
    except (TypeError, ValueError):
        return None


def _parse_frame_span(raw: object) -> Optional[Tuple[int, int]]:
    try:
        parts = str(raw or "").strip().split("-")
        if len(parts) != 2:
            return None
        return int(parts[0].strip()), int(parts[1].strip())
    except (TypeError, ValueError):
        return None


@mcp.tool()
def query_vidstd_at_timestamp(vidstd_path: str, timestamp_sec: float) -> Dict[str, Any]:
    """
    Spatial & Temporal Query API: Returns all active objects, bounding boxes,
    visible texts, and current scene at second T in the video.

    Args:
        vidstd_path: Sandbox-contained path to .vidstd file.
        timestamp_sec: Video timestamp in seconds (e.g. 5.5).
    """
    if not math.isfinite(timestamp_sec) or timestamp_sec < 0:
        raise ValueError("timestamp_sec must be a finite number >= 0.")

    inspection = inspect_vidstd(_resolve_vidstd_source(vidstd_path))
    try:
        fps = float(inspection.get("video_metadata", {}).get("fps", 24.0))
    except (TypeError, ValueError):
        fps = 24.0
    if not math.isfinite(fps) or fps <= 0:
        fps = 24.0
    target_frame = int(round(timestamp_sec * fps))

    # Find active scene
    active_scene = None
    for sc in inspection.get("scenes", []):
        span = _parse_frame_span(sc.get("frames", ""))
        if span is not None and span[0] <= target_frame <= span[1]:
            active_scene = sc
            break

    # Find active objects
    active_objects = []
    for trk in inspection.get("tracked_objects", []):
        ff = _parse_frame_num(trk.get("first_frame"))
        lf = _parse_frame_num(trk.get("last_frame"))
        if ff is None or lf is None:
            continue

        if ff <= target_frame <= lf:
            active_objects.append({
                "track_id": trk["track_id"],
                "class": trk["class"],
                "role": trk.get("role", "SECONDARY"),
                "path": trk.get("path"),
                "dominant_rgb": trk.get("dominant_rgb"),
                "is_reflection": bool(trk.get("inside_of")),
                "inside_of": trk.get("inside_of")
            })

    # Find active texts
    active_texts = []
    for tt in inspection.get("text_events", []):
        ff = _parse_frame_num(tt.get("first_frame"))
        lf = _parse_frame_num(tt.get("last_frame"))
        if ff is None or lf is None:
            continue

        if ff <= target_frame <= lf:
            active_texts.append({
                "text": tt["text"],
                "box": tt.get("box")
            })

    return {
        "timestamp_sec": timestamp_sec,
        "frame_index": target_frame,
        "active_scene": active_scene,
        "active_objects_count": len(active_objects),
        "active_objects": active_objects,
        "active_texts": active_texts
    }


@mcp.tool()
def extract_lossless_video_frame(
    vidstd_path: str,
    frame_index: int,
    output_image_path: Optional[str] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    O(1) Random-Access Bit-Exact Frame Extraction (< 35 ms).
    Seeks directly to the target GOP via GOP_OFFSET_TABLE, decodes the frame,
    verifies the SHA-256 seal, and optionally saves the frame to disk.

    Args:
        vidstd_path: Path to .vidstd file.
        frame_index: 0-indexed integer frame number to extract.
        output_image_path: Optional path to save extracted frame (e.g. 'frame_45.png').
        overwrite: Must be True to replace an existing file at output_image_path (default False).
    """
    safe_vid = _resolve_vidstd_source(vidstd_path)
    safe_out = (
        _ensure_safe_output_path(output_image_path, _ALLOWED_IMAGE_OUT_EXTS, overwrite=overwrite)
        if output_image_path else None
    )
    _, metrics = extract_vidstd_frame(safe_vid, frame_index, output_image_path=safe_out)
    if safe_out:
        metrics["output_path"] = safe_out
    return metrics


@mcp.tool()
def get_vidstd_overview_tool(vidstd_path: str) -> Dict[str, Any]:
    """
    Hierarchical Level 1 Video Query: Instant (<5ms), low-token (<500 tokens) overview
    of video scenes, primary subjects, detected object classes, and signage texts.
    Ideal for Zero-Vision LLM orientation before diving into specific scenes.

    Args:
        vidstd_path: Sandbox-contained path to .vidstd file.
    """
    return get_vidstd_overview(_resolve_vidstd_source(vidstd_path))


@mcp.tool()
def search_vidstd_timeline_tool(
    vidstd_path: str,
    query: Optional[str] = None,
    class_filter: Optional[str] = None,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None
) -> Dict[str, Any]:
    """
    Hierarchical Level 2 Video Query: Targeted search across scenes, entities, and OCR text
    with optional keyword, class name, and time-range filtering.

    Args:
        vidstd_path: Sandbox-contained path to .vidstd file.
        query: Substring to match in object class, motion, or text events.
        class_filter: Filter for specific class (e.g. '0201', 'Planet Earth', 'Car').
        start_sec: Optional start time in seconds.
        end_sec: Optional end time in seconds.
    """
    return search_vidstd_timeline(
        _resolve_vidstd_source(vidstd_path),
        query=query,
        class_filter=class_filter,
        start_sec=start_sec,
        end_sec=end_sec
    )


@mcp.tool()
def inspect_vidstd_timeframe_tool(
    vidstd_path: str,
    start_sec: float,
    end_sec: float
) -> Dict[str, Any]:
    """
    Hierarchical Level 3 Video Query: Deep inspection of a specific temporal interval [start_sec, end_sec].
    Returns active scenes, active objects, on-screen text, and the nearest I-Frame keyframe index
    for instant O(1) single-frame extraction.

    Args:
        vidstd_path: Sandbox-contained path to .vidstd file.
        start_sec: Start time in seconds.
        end_sec: End time in seconds.
    """
    return inspect_vidstd_timeframe(_resolve_vidstd_source(vidstd_path), start_sec=start_sec, end_sec=end_sec)


@mcp.tool()
def index_media_library_tool(folder_path: str, recursive: bool = True) -> Dict[str, Any]:
    """
    Indexes all `.vidstd` and `.imgstd` files inside a sandbox-contained folder
    into a sandboxed SQLite FTS5 database (`<sandbox>/.imgstd_library_fts.db`).

    Args:
        folder_path: Sandbox-contained directory containing .vidstd / .imgstd files.
        recursive: Whether to scan subdirectories recursively.
    """
    from imgstd_project.core.library_index import index_media_directory

    safe_dir = resolve_sandbox_path(folder_path, must_exist=False)
    if not os.path.isdir(safe_dir):
        raise FileNotFoundError(f"Directory not found inside sandbox: {folder_path}")
    db_path = os.path.join(get_sandbox_root(), ".imgstd_library_fts.db")
    return index_media_directory(safe_dir, db_path=db_path, recursive=recursive)


@mcp.tool()
def search_media_library_tool(
    query: str,
    folder_path: Optional[str] = None,
    limit: int = 20,
    layer: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Fast BM25-ranked SQLite FTS5 search across indexed `.vidstd` and `.imgstd` files
    strictly contained inside IMGSTD_SANDBOX_ROOT.

    Args:
        query: Search query string (English or Arabic).
        folder_path: Optional sandbox folder to refresh the index from before searching.
        limit: Max number of matches to return (1..200).
        layer: Optional layer filter ('SCENE', 'TXT', 'AUD_EVT', 'TRK', 'OBJ', 'TRANSCRIPT').
    """
    from imgstd_project.core.library_index import index_media_directory, search_media_library

    sandbox = get_sandbox_root()
    db_path = os.path.join(sandbox, ".imgstd_library_fts.db")
    if folder_path:
        safe_dir = resolve_sandbox_path(folder_path, must_exist=False)
        if not os.path.isdir(safe_dir):
            raise FileNotFoundError(f"Directory not found inside sandbox: {folder_path}")
        index_media_directory(safe_dir, db_path=db_path, recursive=True)

    res = search_media_library(query, db_path=db_path, limit=limit, layer=layer)
    filtered = []
    for hit in res.get("results", []):
        real_hit = os.path.realpath(hit["file_path"])
        try:
            if os.path.commonpath([sandbox, real_hit]) == sandbox:
                filtered.append(hit)
        except ValueError:
            continue
    res["results"] = filtered
    res["total_hits"] = len(filtered)
    return res


def main():
    """CLI entry point for the IMGSTD/VIDSTD MCP server."""
    mcp.run()


if __name__ == "__main__":
    main()
