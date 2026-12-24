"""IMGSTD / VIDSTD Verified ONNX Weight Downloads, Manifests & Native Rust Asset Installers."""

import os
import sys
import json
from typing import Dict, Any, Optional, List

from .catalog import (
    MODEL_CATALOG, SMOLVLM2_INFO, VISION_EXTRA_PACKAGES, NEURAL_EXTRA_PACKAGES,
    MAX_ONNX_ARCHIVE_BYTES, MAX_ONNX_ENTRY_BYTES, MAX_ONNX_TOTAL_EXTRACTED_BYTES,
    MAX_OPTIONAL_ONNX_ARCHIVE_BYTES, MAX_OPTIONAL_ONNX_ENTRY_BYTES, MAX_OPTIONAL_ONNX_TOTAL_EXTRACTED_BYTES,
    VIDSTD_FAST_RELEASE_ASSETS, IMGSTD_RS_WHEEL_RELEASE_ASSETS,
    normalize_scene_model_name,
)

def _pkg():
    return sys.modules[__package__]

def _auto_install_python_deps(packages: List[str], quiet: bool = False, no_deps: bool = False) -> None:
    """Installs missing optional Python packages into the active interpreter (prefers `uv pip` for uv-tool venvs)."""
    import importlib
    import shutil
    import subprocess
    import sys

    uv_exe = shutil.which("uv")
    if uv_exe:
        cmd = [uv_exe, "pip", "install", "--python", sys.executable]
        if no_deps:
            cmd.append("--no-deps")
        cmd.extend(packages)
    else:
        cmd = [sys.executable, "-m", "pip", "install"]
        if no_deps:
            cmd.append("--no-deps")
        cmd.extend(packages)

    if not quiet:
        print(f"[*] Installing missing optional dependencies ({', '.join(packages)})...")
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"Automatic dependency installation failed (exit {res.returncode}). "
            f"Try running manually: {' '.join(cmd)}"
        )
    importlib.invalidate_caches()


def _strip_rel_prefix(raw_name: str) -> str:
    norm = raw_name.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    while norm.startswith("/"):
        norm = norm[1:]
    return norm


def _default_onnx_release_url() -> str:
    manifest_file = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "spec", "onnx_manifest.json")
    tag = "v1.0.0"
    if os.path.isfile(manifest_file):
        with open(manifest_file, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and data.get("release_tag"):
            tag = str(data["release_tag"])
    return f"https://github.com/ADEL-MAHMOUD10/VIDSTD/releases/download/{tag}/vidstd-onnx-weights-bundle.zip"


ONNX_RELEASE_BUNDLE_URL = os.environ.get("IMGSTD_ONNX_RELEASE_URL") or _default_onnx_release_url()


def _compute_file_sha256(file_path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pinned_onnx_manifest(manifest_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Loads the repo-shipped SHA-256 ONNX release manifest if present."""
    target = manifest_path or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "spec", "onnx_manifest.json"
    )
    if target and os.path.isfile(target):
        with open(target, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("files"), dict):
            return data
    return None


def load_optional_onnx_manifest(manifest_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Loads the repo-shipped SHA-256 manifest for optional Pure-ONNX MobileCLIP2 variants."""
    target = manifest_path or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "spec", "optional_onnx_manifest.json"
    )
    if target and os.path.isfile(target):
        with open(target, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("models"), dict):
            return data
    return None


def load_smolvlm2_onnx_manifest(manifest_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Loads the repo-shipped SHA-256 manifest for Pure-ONNX SmolVLM2-500M weights."""
    target = manifest_path or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "spec", "smolvlm2_onnx_manifest.json"
    )
    if target and os.path.isfile(target):
        with open(target, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("files"), dict):
            return data
    return None


def download_smolvlm2_onnx_weights(
    weights_dir: Optional[str] = None,
    manifest: Optional[Dict[str, Any]] = None,
    base_url: Optional[str] = None,
    quiet: bool = False,
    timeout_sec: int = 300,
) -> Dict[str, Any]:
    """
    Downloads SmolVLM2-500M official quantized Pure-ONNX files (`q4`/`int8`, ~347 MB total)
    from HuggingFace at the pinned commit revision and verifies every file's SHA-256 digest
    before committing atomically into `weights/SmolVLM2-500M-Video-Instruct/`.
    """
    import urllib.request

    smol_manifest = manifest if manifest is not None else _pkg().load_smolvlm2_onnx_manifest()
    if not smol_manifest or not isinstance(smol_manifest.get("files"), dict):
        raise RuntimeError("SmolVLM2 Pure-ONNX manifest is missing or invalid.")

    repo_id = str(smol_manifest.get("repo_id", SMOLVLM2_INFO["model_id"])).strip()
    revision = str(smol_manifest.get("revision", SMOLVLM2_INFO["revision"])).strip()
    subdir = str(smol_manifest.get("local_subdir", "SmolVLM2-500M-Video-Instruct")).strip()
    target_root = os.path.abspath(os.path.join(weights_dir or _pkg().get_weights_root(), subdir))
    os.makedirs(target_root, exist_ok=True)

    url_prefix = (base_url or f"https://huggingface.co/{repo_id}/resolve/{revision}").rstrip("/")
    verified_files: List[str] = []

    for rel_key, fmeta in smol_manifest["files"].items():
        norm_rel = _pkg()._strip_rel_prefix(rel_key)
        if not norm_rel or ".." in norm_rel.split("/"):
            raise RuntimeError(f"Blocked unsafe SmolVLM2 manifest path: '{rel_key}'")
        exp_sha = str(fmeta.get("sha256", "")).lower()
        exp_size = int(fmeta.get("size_bytes", 0))
        if len(exp_sha) != 64:
            raise RuntimeError(f"Invalid SHA-256 entry in SmolVLM2 manifest for '{norm_rel}'.")

        dest = os.path.abspath(os.path.join(target_root, norm_rel.replace("/", os.sep)))
        if os.path.commonpath([target_root, dest]) != target_root:
            raise RuntimeError(f"Blocked path escape in SmolVLM2 manifest: '{rel_key}'")
        os.makedirs(os.path.dirname(dest), exist_ok=True)

        if os.path.isfile(dest) and _pkg()._compute_file_sha256(dest).lower() == exp_sha:
            verified_files.append(norm_rel)
            continue

        file_url = f"{url_prefix}/{norm_rel}"
        if file_url.startswith("http://"):
            raise RuntimeError(f"Refusing insecure HTTP SmolVLM2 weight URL: {file_url}")

        tmp_dest = f"{dest}.tmp.{os.getpid()}"
        max_bytes = max(exp_size, 1) if exp_size > 0 else MAX_ONNX_ARCHIVE_BYTES
        try:
            if not quiet:
                mb = exp_size / 1e6
                print(f"[*] Downloading verified SmolVLM2 ONNX asset '{norm_rel}' ({mb:.1f} MB)...", flush=True)
            req = urllib.request.Request(file_url, headers={"User-Agent": "vidstd-setup/1.1"})
            total_dl = 0
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp, open(tmp_dest, "wb") as out_f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    total_dl += len(chunk)
                    if total_dl > max_bytes:
                        raise RuntimeError(
                            f"Downloaded SmolVLM2 asset '{norm_rel}' exceeded expected size ({max_bytes} bytes)."
                        )
                    out_f.write(chunk)

            actual_sha = _pkg()._compute_file_sha256(tmp_dest).lower()
            if actual_sha != exp_sha:
                raise RuntimeError(
                    f"SHA-256 verification failed for SmolVLM2 asset '{norm_rel}': "
                    f"expected {exp_sha}, got {actual_sha}"
                )
            os.replace(tmp_dest, dest)
            verified_files.append(norm_rel)
        finally:
            if os.path.exists(tmp_dest):
                try:
                    os.remove(tmp_dest)
                except OSError:
                    pass

    return {"verified": True, "path": target_root, "files": verified_files}


def install_verified_onnx_bundle(
    archive_path: str,
    weights_dir: Optional[str] = None,
    manifest: Optional[Dict[str, Any]] = None,
    quiet: bool = False,
    max_archive_bytes: Optional[int] = None,
    max_entry_bytes: Optional[int] = None,
    max_total_extracted_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Safely extracts a Pure-ONNX release zip into a temporary staging directory, verifies
    the archive digest (when specified) and every `.onnx` / `.npz` / `.csv` / `.json` file
    against expected SHA-256 checksums, rejects any tampered or mismatched file, and commits
    verified files into `weights_dir` only after 100% validation succeeds.
    """
    import shutil
    import tempfile
    import zipfile

    arch_limit = int(max_archive_bytes or MAX_ONNX_ARCHIVE_BYTES)
    entry_limit = int(max_entry_bytes or MAX_ONNX_ENTRY_BYTES)
    total_limit = int(max_total_extracted_bytes or MAX_ONNX_TOTAL_EXTRACTED_BYTES)

    target_weights = os.path.abspath(weights_dir or _pkg().get_weights_root())
    os.makedirs(target_weights, exist_ok=True)
    expected_manifest = manifest if manifest is not None else _pkg().load_pinned_onnx_manifest()

    if expected_manifest and expected_manifest.get("archive_sha256"):
        actual_arch = _pkg()._compute_file_sha256(archive_path)
        exp_arch = str(expected_manifest["archive_sha256"]).lower()
        if actual_arch.lower() != exp_arch:
            raise RuntimeError(
                f"SHA-256 verification failed for ONNX release bundle '{os.path.basename(archive_path)}': "
                f"expected {exp_arch}, got {actual_arch}"
            )

    stage_dir = tempfile.mkdtemp(prefix="onnx_stage_", dir=target_weights)
    verified_files: List[str] = []
    total_extracted = 0
    try:
        if os.path.getsize(archive_path) > arch_limit:
            raise RuntimeError(f"ONNX release bundle exceeds maximum allowed archive size ({arch_limit} bytes).")

        with zipfile.ZipFile(archive_path, "r") as zf:
            if expected_manifest is None:
                if "onnx_manifest.json" not in zf.namelist():
                    raise RuntimeError("ONNX release bundle is missing 'onnx_manifest.json' for SHA-256 verification.")
                manifest_info = zf.getinfo("onnx_manifest.json")
                if manifest_info.file_size > 2 * 1024 * 1024:
                    raise RuntimeError("Embedded onnx_manifest.json exceeds safety size limit.")
                expected_manifest = json.loads(zf.read("onnx_manifest.json").decode("utf-8"))

            files_map = expected_manifest.get("files") if isinstance(expected_manifest, dict) else None
            if not isinstance(files_map, dict) or not files_map:
                raise RuntimeError("ONNX manifest contains no verified file entries.")

            norm_expected = {_pkg()._strip_rel_prefix(k): v for k, v in files_map.items()}
            archive_entries: Dict[str, zipfile.ZipInfo] = {}

            for info in zf.infolist():
                if info.is_dir():
                    continue
                norm_name = _pkg()._strip_rel_prefix(info.filename)
                if not norm_name or ".." in norm_name.split("/"):
                    raise RuntimeError(f"Blocked unsafe zip path traversal entry: '{info.filename}'")
                if norm_name == "onnx_manifest.json":
                    continue
                if info.file_size > entry_limit:
                    raise RuntimeError(f"ONNX archive entry '{norm_name}' exceeds max entry size limit ({entry_limit} bytes).")
                dest = os.path.abspath(os.path.join(stage_dir, norm_name))
                if os.path.commonpath([stage_dir, dest]) != stage_dir:
                    raise RuntimeError(f"Blocked unsafe zip path traversal entry: '{info.filename}'")
                archive_entries[norm_name] = info

            for rel_key, meta in norm_expected.items():
                if rel_key not in archive_entries:
                    raise RuntimeError(f"ONNX release bundle is missing manifest-required file: '{rel_key}'")
                info = archive_entries[rel_key]
                declared_size = meta.get("size_bytes")
                max_read = min(
                    entry_limit,
                    int(declared_size) if isinstance(declared_size, (int, float)) and int(declared_size) > 0 else entry_limit,
                )
                dest = os.path.abspath(os.path.join(stage_dir, rel_key))
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                written = 0
                with zf.open(info, "r") as src, open(dest, "wb") as dst:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > max_read:
                            raise RuntimeError(
                                f"Decompressed ONNX entry '{rel_key}' exceeded allowed/declared size ({max_read} bytes)."
                            )
                        total_extracted += len(chunk)
                        if total_extracted > total_limit:
                            raise RuntimeError(
                                f"Total extracted ONNX bundle size exceeded safety ceiling ({total_limit} bytes)."
                            )
                        dst.write(chunk)

                expected_sha = str(meta.get("sha256", "")).lower()
                if len(expected_sha) != 64:
                    raise RuntimeError(f"Invalid SHA-256 entry in manifest for '{rel_key}'.")
                actual_sha = _pkg()._compute_file_sha256(dest).lower()
                if actual_sha != expected_sha:
                    raise RuntimeError(
                        f"SHA-256 checksum mismatch for '{rel_key}': expected {expected_sha}, got {actual_sha}"
                    )
                verified_files.append(rel_key)

            # Reject unexpected executable/weight payloads inside bundle not covered by manifest
            extra_weights = [
                n for n in archive_entries
                if n not in norm_expected and n.lower().endswith((".onnx", ".npz", ".pt", ".pth", ".safetensors"))
            ]
            if extra_weights:
                raise RuntimeError(f"Unverified weight files in ONNX bundle: {extra_weights}")

        for rel_key in verified_files:
            src_f = os.path.join(stage_dir, rel_key)
            dst_f = os.path.join(target_weights, rel_key)
            os.makedirs(os.path.dirname(dst_f), exist_ok=True)
            os.replace(src_f, dst_f)

        if not quiet:
            print(f"[+] Verified SHA-256 & installed {len(verified_files)} ONNX assets into {target_weights}")
        return {"verified": True, "files": verified_files, "weights_dir": target_weights}
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def download_onnx_release_bundle(
    weights_dir: Optional[str] = None,
    release_url: Optional[str] = None,
    manifest: Optional[Dict[str, Any]] = None,
    quiet: bool = False,
    timeout_sec: int = 120,
) -> Dict[str, Any]:
    """Downloads the Pure-ONNX weights bundle from GitHub Release and verifies every file's SHA-256."""
    import tempfile
    import urllib.request

    target_weights = os.path.abspath(weights_dir or _pkg().get_weights_root())
    os.makedirs(target_weights, exist_ok=True)
    url = release_url or os.environ.get("IMGSTD_ONNX_RELEASE_URL", ONNX_RELEASE_BUNDLE_URL)

    fd, tmp_zip = tempfile.mkstemp(prefix="vidstd_onnx_", suffix=".zip", dir=target_weights)
    os.close(fd)
    try:
        if not quiet:
            print(f"[*] Downloading verified Pure-ONNX release bundle from {url}...")
        req = urllib.request.Request(url, headers={"User-Agent": "vidstd-setup/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp, open(tmp_zip, "wb") as out_f:
            total_dl = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                total_dl += len(chunk)
                if total_dl > MAX_ONNX_ARCHIVE_BYTES:
                    raise RuntimeError(
                        f"Downloaded ONNX archive exceeded safety ceiling ({MAX_ONNX_ARCHIVE_BYTES} bytes)."
                    )
                out_f.write(chunk)
        return _pkg().install_verified_onnx_bundle(tmp_zip, weights_dir=target_weights, manifest=manifest, quiet=quiet)
    finally:
        if os.path.exists(tmp_zip):
            try:
                os.remove(tmp_zip)
            except OSError:
                pass


def download_optional_onnx_model(
    open_clip_name: str,
    weights_dir: Optional[str] = None,
    manifest: Optional[Dict[str, Any]] = None,
    release_url: Optional[str] = None,
    quiet: bool = False,
    timeout_sec: int = 300,
) -> Dict[str, Any]:
    """
    Downloads an optional MobileCLIP2 Pure-ONNX zip (e.g. `MobileCLIP2-S2-onnx.zip`) from
    GitHub Releases and verifies archive + per-file SHA-256 digests against `optional_onnx_manifest.json`.
    """
    import tempfile
    import urllib.request

    opt_manifest = manifest if manifest is not None else _pkg().load_optional_onnx_manifest()
    if not opt_manifest or not isinstance(opt_manifest.get("models"), dict):
        raise RuntimeError("Optional ONNX manifest is missing or invalid.")
    entry = opt_manifest["models"].get(open_clip_name)
    if not isinstance(entry, dict):
        raise RuntimeError(f"No optional Pure-ONNX manifest entry for '{open_clip_name}'.")

    zip_name = str(entry.get("zip", "")).strip()
    release_tag = str(opt_manifest.get("release_tag", "v1.0.0")).strip() or "v1.0.0"
    if not zip_name:
        raise RuntimeError(f"Optional ONNX manifest entry for '{open_clip_name}' is missing 'zip'.")

    url = release_url or f"https://github.com/ADEL-MAHMOUD10/VIDSTD/releases/download/{release_tag}/{zip_name}"
    target_weights = os.path.abspath(weights_dir or _pkg().get_weights_root())
    os.makedirs(target_weights, exist_ok=True)

    size_mb = float(entry.get("zip_size_bytes", 0)) / 1e6
    fd, tmp_zip = tempfile.mkstemp(prefix="vidstd_opt_onnx_", suffix=".zip", dir=target_weights)
    os.close(fd)
    try:
        if not quiet:
            label = f" (~{size_mb:.1f} MB)" if size_mb > 0 else ""
            print(f"[*] Downloading verified Pure-ONNX '{open_clip_name}'{label} from {url}...")
        req = urllib.request.Request(url, headers={"User-Agent": "vidstd-setup/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp, open(tmp_zip, "wb") as out_f:
            total_dl = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                total_dl += len(chunk)
                if total_dl > MAX_OPTIONAL_ONNX_ARCHIVE_BYTES:
                    raise RuntimeError(
                        f"Downloaded optional ONNX archive exceeded safety ceiling ({MAX_OPTIONAL_ONNX_ARCHIVE_BYTES} bytes)."
                    )
                out_f.write(chunk)

        bundle_manifest = {
            "archive": zip_name,
            "archive_sha256": entry.get("zip_sha256", ""),
            "archive_size_bytes": entry.get("zip_size_bytes", 0),
            "files": entry.get("files", {}),
        }
        return _pkg().install_verified_onnx_bundle(
            tmp_zip,
            weights_dir=target_weights,
            manifest=bundle_manifest,
            quiet=quiet,
            max_archive_bytes=MAX_OPTIONAL_ONNX_ARCHIVE_BYTES,
            max_entry_bytes=MAX_OPTIONAL_ONNX_ENTRY_BYTES,
            max_total_extracted_bytes=MAX_OPTIONAL_ONNX_TOTAL_EXTRACTED_BYTES,
        )
    finally:
        if os.path.exists(tmp_zip):
            try:
                os.remove(tmp_zip)
            except OSError:
                pass


def download_base_vision_models(quiet: bool = False) -> Dict[str, Any]:
    """
    Ensures core object/segmentation/OCR models (YOLO11n-seg, YOLO-World, RapidOCR)
    are present in the active weights directory. Prefers cached Pure-ONNX weights or
    a SHA-256-verified GitHub Release ONNX bundle before falling back to local `.pt` export.
    """
    import hashlib
    import time
    t0 = time.perf_counter()
    results: Dict[str, Any] = {}
    w_root = _pkg().get_weights_root()
    if not quiet:
        print(f"[*] Initializing core vision models in: {w_root}")

    from ..extractor import (
        _STRUCTURAL_WORLD_CLASSES,
        _has_optional_vision_deps,
        get_yolo_model,
        get_hybrid_yolo_world_ort,
        get_yolo_world_model,
        _set_world_classes_cached,
        YoloWorldSemanticExtractor,
    )
    from ..ocr import get_ocr_engine

    hybrid_sig = hashlib.sha256("\n".join(YoloWorldSemanticExtractor.HYBRID_OPEN_CLASSES).encode("utf-8")).hexdigest()[:16]
    yolo_onnx = os.path.join(w_root, "yolo11n-seg.onnx")
    world_onnx = os.path.join(w_root, f"yolov8s-worldv2_hybrid_{hybrid_sig}.onnx")

    if not (os.path.exists(yolo_onnx) and os.path.exists(world_onnx)):
        release_url = os.environ.get("IMGSTD_ONNX_RELEASE_URL", ONNX_RELEASE_BUNDLE_URL)
        if release_url:
            try:
                bundle_res = _pkg().download_onnx_release_bundle(weights_dir=w_root, release_url=release_url, quiet=quiet)
                results["onnx_bundle_sha256"] = f"verified ({len(bundle_res['files'])} files)"
            except Exception as exc:
                if "SHA-256" in str(exc) or "checksum" in str(exc).lower() or "traversal" in str(exc).lower() or "Unverified" in str(exc):
                    raise
                if not quiet:
                    print(f"[!] Release ONNX bundle unavailable ({exc}); checking local export fallback.")
                results["onnx_bundle_sha256"] = "skipped"

    yolo = get_yolo_model("yolo11n-seg.pt")
    results["yolo11n-seg"] = "ready (onnx)" if os.path.exists(yolo_onnx) else ("ready" if yolo is not None else "unavailable")
    world_ort = get_hybrid_yolo_world_ort(YoloWorldSemanticExtractor.HYBRID_OPEN_CLASSES, "yolov8s-worldv2.pt")
    if world_ort is not None:
        if _has_optional_vision_deps():
            # Keep structural ONNX warmed too when export toolchain is present
            get_hybrid_yolo_world_ort(_STRUCTURAL_WORLD_CLASSES, "yolov8s-worldv2.pt")
        results["yolov8s-worldv2"] = "ready (onnx)"
    else:
        world = get_yolo_world_model("yolov8s-worldv2.pt")
        if world is not None:
            try:
                _set_world_classes_cached(world, YoloWorldSemanticExtractor.HYBRID_OPEN_CLASSES)
            except Exception:
                pass
        results["yolov8s-worldv2"] = "ready" if world is not None else "unavailable"
    ocr = get_ocr_engine()
    results["rapidocr"] = "ready" if ocr is not None else "unavailable"

    results["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    results["weights_root"] = w_root
    return results


def download_model_weights(model_id: str, quiet: bool = False, auto_install_deps: bool = False) -> Dict[str, Any]:
    """
    Downloads and caches weights for a selected model ('mobileclip2-*' or 'smolvlm2')
    so switching models in settings automatically makes them ready on any cloned machine.
    """
    import time

    t0 = time.perf_counter()
    if model_id == "smolvlm2":
        if _pkg().is_model_downloaded_locally("smolvlm2"):
            return {"model_id": "smolvlm2", "status": "already_ready", "downloaded": False, "elapsed_ms": 0.0}

        # 1. Prefer Pure-ONNX (q4/int8, ~347 MB, SHA-256 verified, zero PyTorch / transformers)
        smol_manifest = _pkg().load_smolvlm2_onnx_manifest()
        if smol_manifest:
            try:
                try:
                    import tokenizers  # noqa: F401
                except ImportError:
                    if auto_install_deps:
                        _pkg()._auto_install_python_deps(["tokenizers>=0.19.0"], quiet=quiet)
                    else:
                        raise RuntimeError(
                            "Pure-ONNX SmolVLM2 requires the lightweight 'tokenizers' package (~4 MB). "
                            "Install with: pip install tokenizers"
                        )
                onnx_res = _pkg().download_smolvlm2_onnx_weights(
                    weights_dir=_pkg().get_weights_root(),
                    manifest=smol_manifest,
                    quiet=quiet,
                )
                elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
                if not quiet:
                    print(f"[+] SmolVLM2 Pure-ONNX weights ready ({elapsed} ms).")
                return {
                    "model_id": "smolvlm2",
                    "status": "downloaded_onnx",
                    "downloaded": True,
                    "format": "onnx",
                    "path": onnx_res["path"],
                    "files": onnx_res.get("files", []),
                    "elapsed_ms": elapsed,
                }
            except Exception as exc:
                if not quiet:
                    print(f"[!] SmolVLM2 Pure-ONNX download skipped ({exc}); falling back to legacy HuggingFace PyTorch.")

        # 2. Legacy PyTorch + transformers fallback
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            if auto_install_deps:
                _pkg()._auto_install_python_deps(NEURAL_EXTRA_PACKAGES, quiet=quiet)
                from huggingface_hub import snapshot_download
            else:
                raise RuntimeError(
                    "SmolVLM2 legacy fallback requires 'huggingface_hub', 'transformers', and 'accelerate'. "
                    "Install with: pip install -e \".[neural]\" (or install 'tokenizers' for Pure-ONNX)."
                ) from exc

        target_dir = os.path.join(_pkg().get_weights_root(), "SmolVLM2-500M-Video-Instruct")
        os.makedirs(target_dir, exist_ok=True)
        if not quiet:
            print(f"[*] Downloading SmolVLM2 ({SMOLVLM2_INFO['model_id']}) to {target_dir}...")
        snapshot_download(
            repo_id=SMOLVLM2_INFO["model_id"],
            revision=SMOLVLM2_INFO.get("revision", "main"),
            local_dir=target_dir,
            ignore_patterns=["*.onnx", "onnx/*", "*.bin"],
        )
        elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
        if not quiet:
            print(f"[+] SmolVLM2 downloaded and ready ({elapsed} ms).")
        return {"model_id": "smolvlm2", "status": "downloaded", "downloaded": True, "path": target_dir, "elapsed_ms": elapsed}

    canon_id = normalize_scene_model_name(model_id)
    meta = MODEL_CATALOG[canon_id]
    was_cached = _pkg().is_model_downloaded_locally(canon_id)
    cache_dir = os.path.join(_pkg().get_weights_root(), meta["open_clip_name"])
    cache_file = os.path.join(cache_dir, "prompt_bank_v1.npz")
    ts_file = os.path.join(cache_dir, "visual_model.ts")
    onnx_file = os.path.join(cache_dir, "visual_model.onnx")

    from ..scene_clip import get_mobileclip_analyzer
    analyzer = get_mobileclip_analyzer(canon_id)
    if was_cached and analyzer._load_prompt_bank_only(cache_file) and (os.path.exists(onnx_file) or os.path.exists(ts_file)):
        return {"model_id": canon_id, "status": "already_ready", "downloaded": False, "path": cache_file, "elapsed_ms": 0.0}

    # Prefer SHA-256-verified Pure-ONNX optional model bundle (zero PyTorch / open_clip required)
    if not (os.path.exists(onnx_file) and os.path.exists(cache_file)):
        opt_manifest = _pkg().load_optional_onnx_manifest()
        if opt_manifest and meta["open_clip_name"] in (opt_manifest.get("models") or {}):
            try:
                opt_res = _pkg().download_optional_onnx_model(
                    meta["open_clip_name"],
                    weights_dir=_pkg().get_weights_root(),
                    manifest=opt_manifest,
                    quiet=quiet,
                )
                analyzer._load_attempted = False
                elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
                if not quiet:
                    print(f"[+] '{canon_id}' Pure-ONNX bundle is ready ({elapsed} ms).")
                return {
                    "model_id": canon_id,
                    "status": "downloaded_onnx",
                    "downloaded": True,
                    "format": "onnx",
                    "path": os.path.join(_pkg().get_weights_root(), meta["open_clip_name"]),
                    "files": opt_res.get("files", []),
                    "elapsed_ms": elapsed,
                }
            except Exception as exc:
                if not quiet:
                    print(f"[!] Optional Pure-ONNX download skipped for '{canon_id}' ({exc}); falling back to OpenCLIP.")

    if not quiet:
        msg = "Building prompt bank cache" if was_cached else f"Downloading {meta['open_clip_name']} ({meta['weights_size']})"
        print(f"[*] {msg} for '{canon_id}'...")

    ok = analyzer._ensure_loaded()
    if not ok:
        missing_vision = False
        try:
            import open_clip  # noqa: F401
        except ImportError:
            missing_vision = True

        if missing_vision and auto_install_deps:
            _pkg()._auto_install_python_deps(VISION_EXTRA_PACKAGES, quiet=quiet)
            ok = analyzer._ensure_loaded()
            if not ok:
                # Fresh Python process ensures newly installed torch/open_clip .pth & DLL paths are loaded cleanly on Windows
                import subprocess
                import sys

                sub_code = (
                    "from imgstd_project.core.config import download_model_weights; "
                    f"download_model_weights({canon_id!r}, quiet={bool(quiet)!r}, auto_install_deps=False)"
                )
                sub_res = subprocess.run([sys.executable, "-c", sub_code], check=False)
                if sub_res.returncode == 0:
                    ok = True

        if not ok:
            detail = getattr(analyzer, "_last_error", None)
            if missing_vision and not auto_install_deps:
                raise RuntimeError(
                    f"'{canon_id}' is not bundled in the core Pure-ONNX release and requires the optional [vision] stack "
                    f"(torch + open_clip_torch) to download & export. Install with `[full]` or keep using 'mobileclip2-s0'."
                )
            extra = f" Details: {detail}" if detail else ""
            raise RuntimeError(
                f"Failed to download/initialize '{canon_id}'. Check internet connection and open_clip_torch installation.{extra}"
            )
    elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
    if not quiet:
        print(f"[+] '{canon_id}' is ready ({elapsed} ms).")
    return {
        "model_id": canon_id,
        "status": "cached" if was_cached else "downloaded",
        "downloaded": not was_cached,
        "path": analyzer._get_cache_dir(),
        "elapsed_ms": elapsed,
    }


def install_imgstd_rs_wheel(
    quiet: bool = False,
    release_tag: str = "v1.0.0",
    download_url: Optional[str] = None,
    expected_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Downloads, SHA-256 verifies, and installs the matching PyO3 `cp310-abi3` native wheel
    (`_imgstd_rs`) from GitHub Releases into the active Python environment.
    """
    import importlib
    import platform
    import shutil
    import subprocess
    import sys
    import tempfile
    import urllib.request

    if not download_url:
        try:
            importlib.import_module("_imgstd_rs")
            return {"status": "already_installed"}
        except ImportError:
            pass

    arch_raw = platform.machine().lower()
    if arch_raw in ("x86_64", "amd64", "x64"):
        norm_arch = "amd64" if sys.platform == "win32" else "x86_64"
    elif arch_raw in ("aarch64", "arm64"):
        norm_arch = "arm64"
    else:
        norm_arch = arch_raw

    spec = IMGSTD_RS_WHEEL_RELEASE_ASSETS.get((sys.platform, norm_arch))
    if not download_url and spec is None:
        return {"status": "unsupported_platform", "platform": f"{sys.platform}/{norm_arch}"}

    asset_name = spec["asset"] if spec else os.path.basename(download_url or "imgstd_rs-1.0.0-cp310-abi3.whl")
    exp_sha = (expected_sha256 or (spec["sha256"] if spec else "")).lower()
    url = download_url or f"https://github.com/ADEL-MAHMOUD10/VIDSTD/releases/download/{release_tag}/{asset_name}"
    if url.startswith("http://"):
        raise RuntimeError(f"Refusing insecure HTTP download for imgstd-rs wheel: {url}")

    if not quiet:
        print(f"[*] Downloading native Rust Python wheel ({asset_name})...")

    tmp_dir = tempfile.mkdtemp(prefix="imgstd_rs_whl_")
    tmp_whl = os.path.join(tmp_dir, asset_name)
    try:
        if os.path.isfile(url):
            shutil.copyfile(url, tmp_whl)
        else:
            req = urllib.request.Request(url, headers={"User-Agent": "IMGSTD-VIDSTD/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_whl, "wb") as out_f:
                max_bytes = 32 * 1024 * 1024
                written = 0
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise RuntimeError("imgstd-rs wheel exceeds safety size limit (32 MB).")
                    out_f.write(chunk)

        if exp_sha:
            actual_sha = _pkg()._compute_file_sha256(tmp_whl).lower()
            if actual_sha != exp_sha:
                raise RuntimeError(
                    f"SHA-256 verification failed for imgstd-rs wheel '{asset_name}': expected {exp_sha}, got {actual_sha}"
                )

        uv_exe = shutil.which("uv")
        if uv_exe:
            cmd = [uv_exe, "pip", "install", "--python", sys.executable, "--force-reinstall", "--no-deps", tmp_whl]
        else:
            cmd = [sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", tmp_whl]

        res = subprocess.run(cmd, check=False, capture_output=quiet)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to install verified imgstd-rs wheel (exit {res.returncode}).")

        importlib.invalidate_caches()
        if not quiet:
            print(f"[+] Verified SHA-256 & installed native Rust extension: {asset_name}")
        return {"status": "installed", "asset": asset_name, "sha256": exp_sha}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def download_vidstd_fast_binary(
    weights_dir: Optional[str] = None,
    quiet: bool = False,
    release_tag: str = "v1.0.0",
    download_url: Optional[str] = None,
    expected_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Downloads and SHA-256 verifies the native Rust `vidstd-fast` CLI binary into `weights_dir`.
    Skips download if already available on PATH or cached locally with matching SHA-256.
    """
    import platform
    import shutil
    import sys
    import tempfile
    import urllib.request

    target_dir = os.path.abspath(weights_dir or _pkg().get_weights_root())
    os.makedirs(target_dir, exist_ok=True)

    arch_raw = platform.machine().lower()
    if arch_raw in ("x86_64", "amd64", "x64"):
        norm_arch = "amd64" if sys.platform == "win32" else "x86_64"
    elif arch_raw in ("aarch64", "arm64"):
        norm_arch = "arm64"
    else:
        norm_arch = arch_raw

    spec = VIDSTD_FAST_RELEASE_ASSETS.get((sys.platform, norm_arch))
    if not download_url and spec is None:
        return {"status": "unsupported_platform", "platform": f"{sys.platform}/{norm_arch}"}

    local_name = spec["local_name"] if spec else ("vidstd-fast.exe" if sys.platform == "win32" else "vidstd-fast")
    dest_path = os.path.join(target_dir, local_name)
    exp_sha = (expected_sha256 or (spec["sha256"] if spec else "")).lower()

    if not download_url:
        on_path = shutil.which(local_name)
        if on_path and os.path.isfile(on_path):
            return {"status": "already_on_path", "path": on_path}

    if os.path.isfile(dest_path) and exp_sha:
        try:
            if _pkg()._compute_file_sha256(dest_path).lower() == exp_sha:
                return {"status": "already_cached", "path": dest_path}
        except OSError:
            pass

    url = download_url or f"https://github.com/ADEL-MAHMOUD10/VIDSTD/releases/download/{release_tag}/{spec['asset']}"
    if url.startswith("http://"):
        raise RuntimeError(f"Refusing insecure HTTP download for vidstd-fast: {url}")

    if not quiet:
        print(f"[*] Downloading native Rust binary ({os.path.basename(url)})...")

    fd, tmp_path = tempfile.mkstemp(prefix="vidstd_fast_", dir=target_dir)
    os.close(fd)
    try:
        if os.path.isfile(url):
            shutil.copyfile(url, tmp_path)
        else:
            req = urllib.request.Request(url, headers={"User-Agent": "IMGSTD-VIDSTD/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out_f:
                max_bytes = 64 * 1024 * 1024
                written = 0
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise RuntimeError("vidstd-fast binary exceeds safety size limit (64 MB).")
                    out_f.write(chunk)

        if exp_sha:
            actual_sha = _pkg()._compute_file_sha256(tmp_path).lower()
            if actual_sha != exp_sha:
                raise RuntimeError(
                    f"SHA-256 verification failed for vidstd-fast: expected {exp_sha}, got {actual_sha}"
                )

        os.replace(tmp_path, dest_path)
        if sys.platform != "win32":
            os.chmod(dest_path, 0o755)
        if not quiet:
            print(f"[+] Verified SHA-256 & installed native Rust CLI: {dest_path}")
        return {"status": "downloaded", "path": dest_path, "sha256": exp_sha}
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def ensure_ffmpeg_installed(quiet: bool = False, allow_system_pkg_mgr: bool = True) -> Dict[str, Any]:
    """
    Ensures an `ffmpeg` binary is available for VIDSTD audio/video/subtitle pipelines:
      1. If `ffmpeg` is already resolvable (PATH or `imageio_ffmpeg`), returns immediately.
      2. Best-effort system package manager install (`winget` Gyan.FFmpeg on Windows,
         `brew` on macOS, or `apt-get`/`dnf`/`pacman` on Linux when root) for full GPU hwaccel builds.
      3. Zero-admin fallback: installs `imageio-ffmpeg>=0.5.1` into the active Python environment
         so `resolve_ffmpeg_exe()` works immediately on every OS without admin privileges.
    """
    import shutil
    import subprocess
    from ..audio_panns import resolve_ffmpeg_exe

    existing = resolve_ffmpeg_exe()
    if existing:
        src = "system" if shutil.which("ffmpeg") else "imageio-ffmpeg"
        return {"model_id": "ffmpeg", "status": "already_ready", "source": src, "path": existing}

    if allow_system_pkg_mgr:
        try:
            if sys.platform == "win32":
                winget = shutil.which("winget")
                if winget:
                    if not quiet:
                        print("[*] `ffmpeg` not found — installing Gyan.FFmpeg via winget...", flush=True)
                    subprocess.run(
                        [
                            winget, "install", "-e", "--id", "Gyan.FFmpeg",
                            "--accept-source-agreements", "--accept-package-agreements",
                        ],
                        stdout=subprocess.DEVNULL if quiet else None,
                        stderr=subprocess.DEVNULL if quiet else None,
                        timeout=240,
                        check=False,
                    )
                    # Refresh PATH from WinGet Links, WinGet Packages, and Windows Registry so
                    # the newly installed Gyan.FFmpeg is detected immediately (no redundant imageio-ffmpeg download).
                    extra_dirs: List[str] = []
                    local_app = os.environ.get("LOCALAPPDATA", "")
                    if local_app:
                        wg_links = os.path.join(local_app, "Microsoft", "WinGet", "Links")
                        if os.path.isdir(wg_links):
                            extra_dirs.append(wg_links)
                        wg_pkgs = os.path.join(local_app, "Microsoft", "WinGet", "Packages")
                        if os.path.isdir(wg_pkgs):
                            for entry in os.listdir(wg_pkgs):
                                if entry.lower().startswith("gyan.ffmpeg"):
                                    pkg_root = os.path.join(wg_pkgs, entry)
                                    for r_dir, _, files in os.walk(pkg_root):
                                        if "ffmpeg.exe" in (fn.lower() for fn in files):
                                            extra_dirs.append(r_dir)
                                            break
                    try:
                        import winreg
                        for hive, subkey in (
                            (winreg.HKEY_CURRENT_USER, r"Environment"),
                            (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
                        ):
                            try:
                                with winreg.OpenKey(hive, subkey) as key:
                                    reg_path, _ = winreg.QueryValueEx(key, "Path")
                                    for part in str(reg_path).split(os.pathsep):
                                        part = os.path.expandvars(part.strip())
                                        if part and os.path.isdir(part):
                                            extra_dirs.append(part)
                            except OSError:
                                pass
                    except Exception:
                        pass

                    cur_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
                    seen_lower = {os.path.normcase(os.path.abspath(p)) for p in cur_parts}
                    for d in extra_dirs:
                        nd = os.path.normcase(os.path.abspath(d))
                        if nd not in seen_lower:
                            cur_parts.insert(0, d)
                            seen_lower.add(nd)
                    os.environ["PATH"] = os.pathsep.join(cur_parts)
                    found = resolve_ffmpeg_exe()
                    if found:
                        return {"model_id": "ffmpeg", "status": "installed (winget)", "source": "system", "path": found}
            elif sys.platform == "darwin":
                brew = shutil.which("brew")
                if brew:
                    if not quiet:
                        print("[*] `ffmpeg` not found — installing via Homebrew...", flush=True)
                    subprocess.run(
                        [brew, "install", "ffmpeg"],
                        stdout=subprocess.DEVNULL if quiet else None,
                        stderr=subprocess.DEVNULL if quiet else None,
                        timeout=240,
                        check=False,
                    )
                    found = resolve_ffmpeg_exe()
                    if found:
                        return {"model_id": "ffmpeg", "status": "installed (brew)", "source": "system", "path": found}
            elif sys.platform.startswith("linux") and hasattr(os, "geteuid") and os.geteuid() == 0:
                for mgr, args in (
                    ("apt-get", ["apt-get", "install", "-y", "ffmpeg"]),
                    ("dnf", ["dnf", "install", "-y", "ffmpeg"]),
                    ("pacman", ["pacman", "-S", "--noconfirm", "ffmpeg"]),
                ):
                    if shutil.which(mgr):
                        if not quiet:
                            print(f"[*] `ffmpeg` not found — installing via {mgr}...", flush=True)
                        subprocess.run(
                            args,
                            stdout=subprocess.DEVNULL if quiet else None,
                            stderr=subprocess.DEVNULL if quiet else None,
                            timeout=240,
                            check=False,
                        )
                        found = resolve_ffmpeg_exe()
                        if found:
                            return {"model_id": "ffmpeg", "status": f"installed ({mgr})", "source": "system", "path": found}
                        break
        except Exception:
            pass

    # Universal zero-admin fallback: bundled static ffmpeg via imageio-ffmpeg
    try:
        _pkg()._auto_install_python_deps(["imageio-ffmpeg>=0.5.1"], quiet=quiet)
        found = resolve_ffmpeg_exe()
        if found:
            return {"model_id": "ffmpeg", "status": "installed (imageio-ffmpeg)", "source": "imageio-ffmpeg", "path": found}
    except Exception as exc:
        return {"model_id": "ffmpeg", "status": f"failed ({exc})", "source": None, "path": None}

    return {"model_id": "ffmpeg", "status": "missing", "source": None, "path": None}
