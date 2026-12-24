"""IMGSTD / VIDSTD Hardware Detection, Model Catalog View & Environment Doctor."""

import os
import sys
import shutil
from typing import Dict, Any, Optional, List

from .catalog import MODEL_CATALOG, SMOLVLM2_INFO

def _pkg():
    return sys.modules[__package__]

def detect_gpu_info(refresh: bool = False) -> Dict[str, Any]:
    """
    Detects real local GPU hardware (`detected`, `vendor`, `name`) without importing PyTorch.
    Cached per process so repeated CLI/encoder calls incur zero subprocess overhead.
    """
    _p = _pkg()
    if _p._GPU_INFO_CACHE is not None and not refresh:
        return dict(_p._GPU_INFO_CACHE)

    import shutil
    import subprocess
    import sys

    info: Dict[str, Any] = {"detected": False, "vendor": None, "name": None}

    if shutil.which("nvidia-smi"):
        gpu_name = "NVIDIA GPU"
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
            if lines:
                gpu_name = lines[0]
        except Exception:
            pass
        info = {"detected": True, "vendor": "nvidia", "name": gpu_name}
        _p._GPU_INFO_CACHE = info
        return dict(info)

    if sys.platform == "win32":
        try:
            res = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '`n'",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            adapters = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
            skip_terms = ("microsoft basic display", "remote display", "virtual", "parsec", "citrix")
            real_adapters = [a for a in adapters if not any(t in a.lower() for t in skip_terms)]
            for a in real_adapters:
                if "nvidia" in a.lower():
                    info = {"detected": True, "vendor": "nvidia", "name": a}
                    break
            if not info["detected"]:
                for a in real_adapters:
                    if "amd" in a.lower() or "radeon" in a.lower():
                        info = {"detected": True, "vendor": "amd", "name": a}
                        break
            if not info["detected"]:
                for a in real_adapters:
                    if "intel" in a.lower() and "arc" in a.lower():
                        info = {"detected": True, "vendor": "intel", "name": a}
                        break
        except Exception:
            pass
    elif shutil.which("rocm-smi") or os.path.exists("/dev/kfd"):
        info = {"detected": True, "vendor": "amd", "name": "AMD ROCm GPU"}

    _p._GPU_INFO_CACHE = info
    return dict(info)


def detect_gpu_vendor() -> Optional[str]:
    """Detects local GPU vendor ('nvidia', 'amd', or None) without importing PyTorch."""
    v = _pkg().detect_gpu_info().get("vendor")
    return v if v in ("nvidia", "amd") else None


def detect_hardware_profile() -> Dict[str, Any]:
    """Detects PyTorch CUDA vs CPU-only runtime accurately without paying a multi-second PyTorch import penalty."""
    import sys
    import shutil
    import importlib.util
    import re

    has_cuda = False
    gpu_name = None
    torch_build = "unknown"
    torch_cuda_build = False

    if "torch" in sys.modules:
        try:
            t_mod = sys.modules["torch"]
            torch_build = str(getattr(t_mod, "__version__", "unknown"))
            torch_cuda_build = bool(getattr(getattr(t_mod, "version", None), "cuda", None))
            has_cuda = bool(t_mod.cuda.is_available())
            if has_cuda:
                gpu_name = t_mod.cuda.get_device_name(0)
        except Exception:
            pass
    else:
        # Read ~1 KB torch/version.py (< 2 ms) so +cpu builds never report false CUDA availability
        try:
            spec = importlib.util.find_spec("torch")
            if spec and spec.origin:
                vpath = os.path.join(os.path.dirname(spec.origin), "version.py")
                if os.path.exists(vpath):
                    with open(vpath, "r", encoding="utf-8") as vf:
                        vtxt = vf.read()
                    m_ver = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", vtxt)
                    m_cuda = re.search(r"cuda[^=]*=\s*(None|['\"][^'\"]+['\"])", vtxt)
                    if m_ver:
                        torch_build = m_ver.group(1)
                    if m_cuda and m_cuda.group(1) != "None":
                        torch_cuda_build = True
        except Exception:
            pass

        if torch_cuda_build:
            try:
                import ctypes
                if os.name == "nt":
                    ctypes.WinDLL("nvcuda.dll")
                    if shutil.which("nvidia-smi"):
                        has_cuda = True
                        gpu_name = f"NVIDIA CUDA ({torch_build})"
                elif os.path.exists("/dev/nvidia0") or shutil.which("nvidia-smi"):
                    has_cuda = True
                    gpu_name = f"NVIDIA CUDA ({torch_build})"
            except Exception:
                has_cuda = False

    cpu_count = os.cpu_count() or 1
    return {
        "device": "cuda" if has_cuda else "cpu",
        "has_cuda": has_cuda,
        "torch_build": torch_build,
        "gpu_name": gpu_name,
        "cpu_cores": cpu_count,
    }


def get_hardware_tips(settings: Optional[Dict[str, Any]] = None) -> List[str]:
    """Generates practical, actionable tips tailored to the user's current settings & hardware."""
    cfg = settings or _pkg().load_settings()
    hw = _pkg().detect_hardware_profile()
    tips: List[str] = []

    scene_m = cfg.get("scene_model", "mobileclip2-s0")
    info = MODEL_CATALOG.get(scene_m, MODEL_CATALOG["mobileclip2-s0"])

    if not hw["has_cuda"]:
        if info.get("gpu_recommended"):
            tips.append(
                f"Warning: '{scene_m}' ({info['tier']}) requires high CPU/RAM ({info['ram_estimate']}); "
                "for faster CPU runs use 'mobileclip2-s0' or 'mobileclip2-s2'."
            )
        else:
            tips.append(
                f"CPU-Only environment ({hw['cpu_cores']} cores): '{scene_m}' ({info['tier']}) fits well ({info['cpu_speed']})."
            )
        if cfg.get("enable_smolvlm2"):
            tips.append(
                "Note: SmolVLM2 (GENERATIVE VLM / HEAVY) is ON in CPU mode (~10-35s per keyframe). "
                "Best for single images or short clips; turn it off with `vidstd config set --smolvlm2 off` for long videos."
            )
    else:
        tips.append(
            f"GPU detected ({hw['gpu_name']}): heavy variants like 'mobileclip2-l-14' or '--smolvlm2' will run quickly."
        )

    tips.append("Quick override per command without changing saved settings: pass `--model <name>` or `--smolvlm2`.")
    return tips


def get_model_catalog() -> Dict[str, Any]:
    """Returns full model catalog with live availability status, active flags, and hardware tips."""
    cfg = _pkg().load_settings()
    hw = _pkg().detect_hardware_profile()
    models_out: List[Dict[str, Any]] = []

    for m_id, info in MODEL_CATALOG.items():
        entry = dict(info)
        entry["active"] = (cfg["scene_model"] == m_id)
        entry["downloaded_locally"] = _pkg().is_model_downloaded_locally(m_id)
        models_out.append(entry)

    vlm_entry = dict(SMOLVLM2_INFO)
    vlm_entry["active"] = bool(cfg.get("enable_smolvlm2", False))
    vlm_entry["downloaded_locally"] = _pkg().is_model_downloaded_locally("smolvlm2")

    return {
        "settings_path": _pkg().get_settings_path(),
        "current_settings": cfg,
        "hardware": hw,
        "scene_models": models_out,
        "generative_vlm": vlm_entry,
        "tips": _pkg().get_hardware_tips(cfg),
    }


def collect_doctor_report() -> Dict[str, Any]:
    """
    Inspects runtime readiness: Python, ffmpeg, ONNX Runtime providers,
    native Rust acceleration (_imgstd_rs & vidstd-fast), and cached weights.
    """
    import importlib
    import platform
    import shutil
    import sys

    weights_root = _pkg().get_weights_root()
    from ..audio_panns import resolve_ffmpeg_exe
    ffmpeg_path = resolve_ffmpeg_exe()
    if sys.platform == "win32":
        ffmpeg_hint = "winget install Gyan.FFmpeg"
    elif sys.platform == "darwin":
        ffmpeg_hint = "brew install ffmpeg"
    else:
        ffmpeg_hint = "sudo apt-get install -y ffmpeg"

    # Check ONNX Runtime providers without importing PyTorch
    ort_providers: List[str] = []
    ort_version: Optional[str] = None
    try:
        import onnxruntime as ort
        ort_version = getattr(ort, "__version__", None)
        ort_providers = list(ort.get_available_providers())
    except Exception:
        pass

    # Check native Rust PyO3 extension (_imgstd_rs) and vidstd-fast CLI binary
    rust_ext_ok = False
    try:
        importlib.import_module("_imgstd_rs")
        rust_ext_ok = True
    except Exception:
        rust_ext_ok = False

    bin_name = "vidstd-fast.exe" if sys.platform == "win32" else "vidstd-fast"
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    candidate_bins = [
        shutil.which(bin_name),
        os.path.join(repo_root, "rust", "target", "release", bin_name),
        os.path.join(weights_root, bin_name),
    ]
    vidstd_fast_path = next((p for p in candidate_bins if p and os.path.isfile(p)), None)

    manifest = _pkg().load_pinned_onnx_manifest() or {}
    manifest_files = list((manifest.get("files") or {}).keys())
    cached_manifest_files = [
        rel for rel in manifest_files if os.path.isfile(os.path.join(weights_root, rel))
    ]
    missing_manifest_files = [
        rel for rel in manifest_files if rel not in cached_manifest_files
    ]

    cfg = _pkg().load_settings()
    hw = _pkg().detect_hardware_profile()
    gpu_vendor = detect_gpu_vendor()
    gpu_ort_hint = None
    has_gpu_ep = any(p in ort_providers for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "ROCMExecutionProvider"))
    if (hw["has_cuda"] or gpu_vendor is not None) and not has_gpu_ep:
        gpu_ort_hint = f"{(gpu_vendor or 'GPU').upper()} GPU detected, but ONNX Runtime is CPU-only -> run `vidstd setup --gpu`"

    return {
        "python_version": platform.python_version(),
        "platform": sys.platform,
        "weights_root": weights_root,
        "ffmpeg": {
            "available": bool(ffmpeg_path),
            "path": ffmpeg_path,
            "install_hint": None if ffmpeg_path else ffmpeg_hint,
        },
        "onnxruntime": {
            "available": bool(ort_version),
            "version": ort_version,
            "providers": ort_providers,
            "cuda_enabled": "CUDAExecutionProvider" in ort_providers,
            "gpu_enabled": has_gpu_ep,
            "gpu_vendor": gpu_vendor,
            "gpu_ort_hint": gpu_ort_hint,
        },
        "rust_acceleration": {
            "pyo3_extension": rust_ext_ok,
            "vidstd_fast_cli": vidstd_fast_path,
        },
        "weights_cache": {
            "pinned_manifest_total": len(manifest_files),
            "cached_count": len(cached_manifest_files),
            "missing_files": missing_manifest_files,
            "active_scene_model": cfg.get("scene_model", "mobileclip2-s0"),
            "active_scene_cached": _pkg().is_model_downloaded_locally(cfg.get("scene_model", "mobileclip2-s0")),
        },
        "hardware": hw,
    }
