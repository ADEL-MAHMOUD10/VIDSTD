"""IMGSTD / VIDSTD ONNX Runtime GPU/CPU Execution Provider & CUDA 12 Runtime Management."""

import os
import sys
from typing import Dict, Any, Optional, List

from .catalog import CUDA12_RUNTIME_PACKAGES

def _pkg():
    return sys.modules[__package__]

def preload_cuda_dlls() -> List[str]:
    """
    Registers PyPI-installed `nvidia/*/bin` (Windows) and `nvidia/*/lib` (Linux) directories
    for DLL/SO resolution and calls `onnxruntime.preload_dlls()` when available.
    Powers BOTH `onnxruntime-gpu` (CUDAExecutionProvider) and `ctranslate2` (`faster-whisper` CUDA)
    without requiring a system-wide NVIDIA CUDA Toolkit installation.
    """
    import site
    import sys

    added_dirs: List[str] = []
    if _pkg()._CUDA_DLL_PRELOADED:
        return added_dirs
    _pkg()._CUDA_DLL_PRELOADED = True

    site_roots: List[str] = []
    try:
        site_roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        u_site = site.getusersitepackages()
        if u_site:
            site_roots.append(u_site)
    except Exception:
        pass
    site_roots.append(os.path.join(sys.prefix, "Lib", "site-packages"))

    seen_roots = set()
    sub_leaf = "bin" if sys.platform == "win32" else "lib"
    cur_path = os.environ.get("PATH", "")
    path_parts = [p for p in cur_path.split(os.pathsep) if p] if cur_path else []
    path_set = {os.path.normcase(os.path.abspath(p)) for p in path_parts}

    for root in site_roots:
        if not root:
            continue
        nv_root = os.path.abspath(os.path.join(root, "nvidia"))
        norm_nv = os.path.normcase(nv_root)
        if norm_nv in seen_roots or not os.path.isdir(nv_root):
            continue
        seen_roots.add(norm_nv)
        try:
            for pkg_name in sorted(os.listdir(nv_root)):
                dll_dir = os.path.join(nv_root, pkg_name, sub_leaf)
                if not os.path.isdir(dll_dir):
                    continue
                added_dirs.append(dll_dir)
                if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
                    try:
                        _pkg()._CUDA_DLL_DIR_HANDLES.append(os.add_dll_directory(dll_dir))
                    except OSError:
                        pass
                norm_d = os.path.normcase(os.path.abspath(dll_dir))
                if norm_d not in path_set:
                    path_parts.insert(0, dll_dir)
                    path_set.add(norm_d)
        except OSError:
            pass

    if added_dirs and sys.platform == "win32":
        os.environ["PATH"] = os.pathsep.join(path_parts)

    try:
        if "onnxruntime" in sys.modules:
            ort = sys.modules["onnxruntime"]
        else:
            import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
    except Exception:
        pass

    return added_dirs


def get_ort_providers() -> List[str]:
    """
    Returns preferred ONNXRuntime execution providers (`CUDAExecutionProvider` on NVIDIA CUDA hosts,
    `ROCMExecutionProvider` on Linux AMD ROCm hosts, `DmlExecutionProvider` on Windows DirectML hosts
    such as AMD Radeon / Intel Arc, falling back to `CPUExecutionProvider`).
    """
    if _pkg()._ORT_GPU_DISABLED or os.environ.get("IMGSTD_ORT_CPU_ONLY", "").strip().lower() in ("1", "true", "yes"):
        return ["CPUExecutionProvider"]
    try:
        import onnxruntime as ort
        avail = set(ort.get_available_providers())
        if "CUDAExecutionProvider" in avail:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "ROCMExecutionProvider" in avail:
            return ["ROCMExecutionProvider", "CPUExecutionProvider"]
        if "DmlExecutionProvider" in avail:
            return ["DmlExecutionProvider", "CPUExecutionProvider"]
    except Exception:
        pass
    return ["CPUExecutionProvider"]


def format_startup_compute_banner() -> str:
    """Returns a truthful startup status line reporting detected GPU hardware and preferred ORT provider."""
    ginfo = _pkg().detect_gpu_info()
    provs = _pkg().get_ort_providers()
    top_prov = provs[0] if provs else "CPUExecutionProvider"
    if ginfo.get("detected"):
        gname = ginfo.get("name") or "GPU"
        if top_prov in _pkg()._GPU_ORT_PROVIDERS:
            return f"[*] GPU detected: {gname} (ONNX Runtime: {top_prov})"
        return f"[*] GPU detected: {gname} (ONNX Runtime: {top_prov} — run `vidstd setup --gpu` to enable GPU)"
    return f"[*] Compute Device: CPU (ONNX Runtime: {top_prov})"


def get_ort_execution_summary() -> Dict[str, Any]:
    """
    Reports the REAL compute device actually used by ONNX Runtime sessions during execution
    (never fakes GPU usage when sessions fell back to CPUExecutionProvider).
    """
    ginfo = _pkg().detect_gpu_info()
    bound_unique: List[str] = []
    for p in _pkg()._BOUND_ORT_PROVIDERS:
        if p and p not in bound_unique:
            bound_unique.append(p)
    if not bound_unique and _pkg()._LAST_ACTIVE_ORT_PROVIDER:
        bound_unique.append(_pkg()._LAST_ACTIVE_ORT_PROVIDER)

    gpu_bound = [p for p in bound_unique if p in _pkg()._GPU_ORT_PROVIDERS]
    used_gpu = bool(gpu_bound)
    active_prov = gpu_bound[0] if used_gpu else (bound_unique[0] if bound_unique else "CPUExecutionProvider")
    gname = ginfo.get("name")

    if used_gpu:
        display = f"GPU ({gname} via {active_prov})" if gname else f"GPU ({active_prov})"
    else:
        if ginfo.get("detected"):
            display = f"CPU ({active_prov} — GPU detected but not used)"
        else:
            display = f"CPU ({active_prov})"

    return {
        "device": "GPU" if used_gpu else "CPU",
        "used_gpu": used_gpu,
        "provider": active_prov,
        "bound_providers": bound_unique,
        "gpu_detected": bool(ginfo.get("detected")),
        "gpu_name": gname,
        "display": display,
    }


def _build_tiny_probe_onnx() -> bytes:
    """
    Constructs a minimal 69-byte valid ONNX (IRv7 / opset 11) Identity graph in memory
    so `_pkg()._cuda_provider_loads_cleanly()` can probe CUDA/cuDNN DLLs even on a fresh PC
    before any model weights exist in `weights/`.
    """
    def _varint(n: int) -> bytes:
        out = bytearray()
        while True:
            b = n & 0x7F
            n >>= 7
            if n:
                out.append(b | 0x80)
            else:
                out.append(b)
                break
        return bytes(out)

    def _fv(fnum: int, val: int) -> bytes:
        return _varint((fnum << 3) | 0) + _varint(val)

    def _fb(fnum: int, data: bytes) -> bytes:
        return _varint((fnum << 3) | 2) + _varint(len(data)) + data

    shape = _fb(1, _fv(1, 1))
    type_proto = _fb(1, _fv(1, 1) + _fb(2, shape))
    vi_x = _fb(1, b"x") + _fb(2, type_proto)
    vi_y = _fb(1, b"y") + _fb(2, type_proto)
    node = _fb(1, b"x") + _fb(2, b"y") + _fb(4, b"Identity")
    graph = _fb(1, node) + _fb(2, b"probe") + _fb(11, vi_x) + _fb(12, vi_y)
    opset = _fb(1, b"") + _fv(2, 11)
    return _fv(1, 7) + _fb(7, graph) + _fb(8, opset)


def _cuda_provider_loads_cleanly() -> bool:
    """Checks if ONNXRuntime CUDAExecutionProvider actually loads without missing CUDA/cuDNN DLLs."""
    try:
        _pkg().preload_cuda_dlls()
        import onnxruntime as ort
        if hasattr(ort, "set_default_logger_severity"):
            try:
                ort.set_default_logger_severity(4)
            except Exception:
                pass
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        if "CUDAExecutionProvider" not in set(ort.get_available_providers()):
            return False
        so = ort.SessionOptions()
        so.log_severity_level = 4
        sess = ort.InferenceSession(
            _pkg()._build_tiny_probe_onnx(),
            sess_options=so,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        return "CUDAExecutionProvider" in sess.get_providers()
    except Exception:
        return False


def install_gpu_ort_runtime(quiet: bool = False, vendor: Optional[str] = None) -> Dict[str, Any]:
    """
    Configures GPU acceleration for ONNX Runtime AND `ctranslate2` (`faster-whisper`):
    - **NVIDIA (Windows & Linux):** Installs CUDA-12-compatible `onnxruntime-gpu` (`1.23.x` for
      Python 3.10–3.13) and, if system CUDA 12 / cuDNN 9 DLLs are missing, installs the PyPI
      `nvidia-*-cu12` runtime wheels so ALL models (`YOLO`, `YOLO-World`, `MobileCLIP2`, `PANNs`,
      `SmolVLM2`, AND `faster-whisper`) run natively on CUDA without a manual CUDA Toolkit install.
      Falls back to `onnxruntime-directml` on Windows only if CUDA still cannot initialize.
    - **AMD (Windows):** Installs `onnxruntime-directml` cleanly (removing any conflicting CPU `onnxruntime`).
    Uses `importlib.metadata` (no DLL import) so Windows never locks `.dll` files before uninstall.
    """
    import importlib
    import importlib.metadata as md
    import shutil
    import subprocess
    import sys

    target_vendor = vendor or _pkg().detect_gpu_vendor() or "nvidia"

    def _has_dist(dist_name: str) -> bool:
        try:
            md.distribution(dist_name)
            return True
        except md.PackageNotFoundError:
            return False

    def _probe_cuda_child() -> bool:
        probe_res = subprocess.run(
            [
                sys.executable,
                "-c",
                "from imgstd_project.core.config import _cuda_provider_loads_cleanly; import sys; sys.exit(0 if _pkg()._cuda_provider_loads_cleanly() else 1)",
            ],
            check=False,
            capture_output=True,
        )
        return probe_res.returncode == 0

    if "onnxruntime" in sys.modules:
        try:
            ort = sys.modules["onnxruntime"]
            avail = set(ort.get_available_providers())
            if target_vendor == "nvidia" and "CUDAExecutionProvider" in avail:
                return {"status": "already_enabled", "provider": "CUDAExecutionProvider"}
            if target_vendor != "nvidia" and ("DmlExecutionProvider" in avail or "ROCMExecutionProvider" in avail):
                prov = "ROCMExecutionProvider" if "ROCMExecutionProvider" in avail else "DmlExecutionProvider"
                return {"status": "already_enabled", "provider": prov}
        except Exception:
            pass
        if sys.platform == "win32":
            pkg_hint = "onnxruntime-directml" if target_vendor == "amd" else "onnxruntime-gpu<1.24"
            return {
                "status": "deferred_dll_locked",
                "error": (
                    f"onnxruntime DLL is already loaded in this Python process. "
                    f"Switch cleanly in a fresh shell: vidstd setup --gpu (installs {pkg_hint})"
                ),
            }
    else:
        has_cpu_ort = _has_dist("onnxruntime")
        if target_vendor == "nvidia" and _has_dist("onnxruntime-gpu") and not has_cpu_ort:
            if _probe_cuda_child():
                return {"status": "already_enabled", "provider": "CUDAExecutionProvider"}
        elif target_vendor == "amd" and _has_dist("onnxruntime-directml") and not has_cpu_ort:
            return {"status": "already_enabled", "provider": "DmlExecutionProvider"}
        elif target_vendor == "amd" and _has_dist("onnxruntime-rocm") and not has_cpu_ort:
            return {"status": "already_enabled", "provider": "ROCMExecutionProvider"}

    uv_exe = shutil.which("uv")

    def _run_pip_uninstall(pkgs: List[str]) -> subprocess.CompletedProcess:
        if uv_exe:
            return subprocess.run([uv_exe, "pip", "uninstall", "--python", sys.executable, *pkgs], check=False, capture_output=quiet)
        return subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", *pkgs], check=False, capture_output=quiet)

    def _run_pip_install(pkgs: List[str]) -> subprocess.CompletedProcess:
        if uv_exe:
            return subprocess.run([uv_exe, "pip", "install", "--python", sys.executable, *pkgs], check=False, capture_output=quiet)
        return subprocess.run([sys.executable, "-m", "pip", "install", *pkgs], check=False, capture_output=quiet)

    if target_vendor == "amd":
        if sys.platform != "win32":
            return {
                "status": "manual_required",
                "error": "AMD GPU on Linux requires ROCm ONNX Runtime (`onnxruntime-rocm` for your ROCm version).",
            }
        pkg = "onnxruntime-directml>=1.18.0"
        if not quiet:
            print(f"[*] AMD GPU (DirectML) detected — switching ONNX Runtime to `{pkg}`...")
        _run_pip_uninstall(["onnxruntime", "onnxruntime-gpu", "onnxruntime-directml"])
        res = _run_pip_install([pkg])
        if res.returncode != 0:
            return {"status": "failed", "error": f"{pkg} install exited with {res.returncode}"}
        importlib.invalidate_caches()
        return {"status": "installed", "package": pkg, "vendor": target_vendor, "provider": "DmlExecutionProvider"}

    # NVIDIA CUDA 12 unified path (powers ORT + SmolVLM2 + faster-whisper/ctranslate2)
    ort_cuda_pkg = "onnxruntime-gpu>=1.20.0,<1.24.0" if sys.version_info < (3, 14) else "onnxruntime-gpu>=1.24.0,<1.27.0"
    if not quiet:
        print(f"[*] NVIDIA GPU detected — installing CUDA 12 ONNX Runtime (`{ort_cuda_pkg}`)...")
    _run_pip_uninstall(["onnxruntime", "onnxruntime-gpu", "onnxruntime-directml"])
    res = _run_pip_install([ort_cuda_pkg])
    if res.returncode != 0:
        return {"status": "failed", "error": f"{ort_cuda_pkg} install exited with {res.returncode}"}
    importlib.invalidate_caches()

    # 1. Check if system CUDA 12 + cuDNN 9 already works
    if _probe_cuda_child():
        return {"status": "installed", "package": ort_cuda_pkg, "vendor": target_vendor, "provider": "CUDAExecutionProvider"}

    # 2. Auto-install PyPI CUDA 12 + cuDNN 9 runtime wheels (zero manual NVIDIA Toolkit needed!)
    if not quiet:
        print("[*] Installing PyPI CUDA 12 + cuDNN 9 runtime wheels (shared by ORT, SmolVLM2 & faster-whisper)...")
    cu_res = _run_pip_install(CUDA12_RUNTIME_PACKAGES)
    if cu_res.returncode == 0:
        importlib.invalidate_caches()
        if _probe_cuda_child():
            return {
                "status": "installed",
                "package": ort_cuda_pkg,
                "vendor": target_vendor,
                "cuda_runtime": "pip_cu12",
                "provider": "CUDAExecutionProvider",
            }

    # 3. Last-resort Windows fallback to DirectML only if CUDA still cannot initialize
    if sys.platform == "win32":
        if not quiet:
            print("[*] CUDA 12 initialization failed on this driver — falling back to `onnxruntime-directml`...")
        dml_pkg = "onnxruntime-directml>=1.18.0"
        _run_pip_uninstall(["onnxruntime-gpu", "onnxruntime"])
        dml_res = _run_pip_install([dml_pkg])
        if dml_res.returncode == 0:
            importlib.invalidate_caches()
            return {
                "status": "installed",
                "package": dml_pkg,
                "vendor": target_vendor,
                "fallback": "directml",
                "provider": "DmlExecutionProvider",
            }

    return {"status": "installed", "package": ort_cuda_pkg, "vendor": target_vendor, "provider": "CPUExecutionProvider"}


def get_active_ort_provider() -> str:
    """Returns the last actually bound ONNXRuntime provider (or best available without forcing model load)."""
    if _pkg()._LAST_ACTIVE_ORT_PROVIDER:
        return _pkg()._LAST_ACTIVE_ORT_PROVIDER
    provs = _pkg().get_ort_providers()
    return provs[0] if provs else "CPUExecutionProvider"


def create_ort_session(model_path: str, sess_options: Any = None):
    """Creates an ONNXRuntime InferenceSession preferring GPU when available with visible CPU fallback."""
    import logging
    _pkg().preload_cuda_dlls()
    import onnxruntime as ort

    logger = logging.getLogger("imgstd.config")

    providers = _pkg().get_ort_providers()
    if sess_options is None:
        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3
    kwargs: Dict[str, Any] = {"providers": providers, "sess_options": sess_options}
    try:
        sess = ort.InferenceSession(model_path, **kwargs)
        bound = sess.get_providers()
        active = bound[0] if bound else "CPUExecutionProvider"
        _pkg()._LAST_ACTIVE_ORT_PROVIDER = active
        _pkg()._BOUND_ORT_PROVIDERS.append(active)
        if providers[0] != "CPUExecutionProvider" and active == "CPUExecutionProvider":
            _pkg()._ORT_GPU_DISABLED = True
            if not _pkg()._ORT_FALLBACK_WARNED:
                _pkg()._ORT_FALLBACK_WARNED = True
                logger.warning(
                    "Requested GPU provider '%s' but ONNXRuntime fell back to CPUExecutionProvider. "
                    "Run `vidstd setup --gpu` to switch automatically to DirectML or verify CUDA/cuDNN.",
                    providers[0],
                )
        return sess
    except Exception as exc:
        if providers != ["CPUExecutionProvider"]:
            _pkg()._ORT_GPU_DISABLED = True
            if not _pkg()._ORT_FALLBACK_WARNED:
                _pkg()._ORT_FALLBACK_WARNED = True
                logger.warning(
                    "GPU ONNXRuntime provider '%s' failed (%s); falling back to CPUExecutionProvider. "
                    "Run `vidstd setup --gpu` to switch automatically to DirectML or verify CUDA/cuDNN.",
                    providers[0],
                    exc,
                )
            kwargs["providers"] = ["CPUExecutionProvider"]
            sess = ort.InferenceSession(model_path, **kwargs)
            _pkg()._LAST_ACTIVE_ORT_PROVIDER = "CPUExecutionProvider"
            _pkg()._BOUND_ORT_PROVIDERS.append("CPUExecutionProvider")
            return sess
        raise
