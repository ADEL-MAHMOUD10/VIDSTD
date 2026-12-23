"""
IMGSTD / VIDSTD Persistent Configuration & Model Catalog Registry.
Manages user & AI preferences (active MobileCLIP2 variant, SmolVLM2 generative toggle,
sampling FPS, YOLO confidence) along with hardware-aware recommendations and practical tips.
"""

import os
import json
from typing import Dict, Any, Optional, List, Tuple


DEFAULT_SETTINGS: Dict[str, Any] = {
    "scene_model": "mobileclip2-s0",
    "enable_smolvlm2": False,
    "sample_fps": 2.0,
    "yolo_conf": 0.40,
}


# Ordered from lightest/fastest (default CPU) to heaviest/flagship
MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    "mobileclip2-s0": {
        "id": "mobileclip2-s0",
        "open_clip_name": "MobileCLIP2-S0",
        "pretrained_tag": "dfndr2b",
        "kind": "scene_clip",
        "tier": "LIGHTWEIGHT",
        "tier_label": "خفيف جداً (موصى به للأجهزة الضعيفة والـ CPU)",
        "backbone": "FastViT-MCi0 (256px)",
        "weights_size": "~44 MB visual",
        "ram_estimate": "~93 MB",
        "cpu_speed": "~75 ms / frame",
        "gpu_recommended": False,
        "tip": "الافتراضي والأسرع: يعطي دقة مشهد ممتازة مع أقل استهلاك للرامات، ومناسب جداً للفيديوهات الطويلة على CPU.",
        "tip_en": "Default & fastest: low RAM (~93 MB), bundled locally, ideal for CPU-only devices and long videos.",
    },
    "mobileclip2-s2": {
        "id": "mobileclip2-s2",
        "open_clip_name": "MobileCLIP2-S2",
        "pretrained_tag": "dfndr2b",
        "kind": "scene_clip",
        "tier": "BALANCED",
        "tier_label": "متوازن (دقة أعلى على المعالج)",
        "backbone": "FastViT-MCi2 (256px)",
        "weights_size": "~140 MB",
        "ram_estimate": "~220 MB",
        "cpu_speed": "~120 ms / frame",
        "gpu_recommended": False,
        "tip": "ترقية متوازنة للـ CPU تعطي فهماً أدق للتفاصيل مع سرعة قريبة من S0.",
        "tip_en": "Balanced CPU upgrade: sharper semantic accuracy while remaining fast on CPUs.",
    },
    "mobileclip2-b": {
        "id": "mobileclip2-b",
        "open_clip_name": "MobileCLIP2-B",
        "pretrained_tag": "dfndr2b",
        "kind": "scene_clip",
        "tier": "BALANCED-VIT",
        "tier_label": "متوازن-متوسط (Vision Transformer)",
        "backbone": "ViT-Base-MCi (224px)",
        "weights_size": "~340 MB",
        "ram_estimate": "~450 MB",
        "cpu_speed": "~200 ms / frame",
        "gpu_recommended": False,
        "tip": "مبني على ViT-Base؛ ممتاز في تمييز الأشياء الدقيقة والمشاهد المعقدة.",
        "tip_en": "ViT-Base architecture; strong fine-grained scene and object context.",
    },
    "mobileclip2-s3": {
        "id": "mobileclip2-s3",
        "open_clip_name": "MobileCLIP2-S3",
        "pretrained_tag": "dfndr2b",
        "kind": "scene_clip",
        "tier": "HIGH-ACCURACY",
        "tier_label": "عالي الدقة (أثقل على CPU)",
        "backbone": "FastViT-MCi3 (256px, 768-d)",
        "weights_size": "~490 MB",
        "ram_estimate": "~650 MB",
        "cpu_speed": "~280 ms / frame",
        "gpu_recommended": True,
        "tip": "مناسب إذا كان لديك 8GB+ RAM أو GPU وتريد دقة تصنيف أعلى للمشاهد المتشابهة.",
        "tip_en": "Rich 768-d embeddings for subtle scenes; best with 8+ GB RAM or GPU.",
    },
    "mobileclip2-s4": {
        "id": "mobileclip2-s4",
        "open_clip_name": "MobileCLIP2-S4",
        "pretrained_tag": "dfndr2b",
        "kind": "scene_clip",
        "tier": "HEAVY",
        "tier_label": "ثقيل (أعلى سعة FastViT)",
        "backbone": "FastViT-MCi4 (256px, 768-d)",
        "weights_size": "~900 MB",
        "ram_estimate": "~1.2 GB",
        "cpu_speed": "~450 ms / frame",
        "gpu_recommended": True,
        "tip": "ثقيل نسبياً على المعالج الضعيف؛ يُنصح به في تحليل الصور أو عند توفر GPU.",
        "tip_en": "Heavyweight FastViT; best for single images or GPU-accelerated video runs.",
    },
    "mobileclip2-l-14": {
        "id": "mobileclip2-l-14",
        "open_clip_name": "MobileCLIP2-L-14",
        "pretrained_tag": "dfndr2b",
        "kind": "scene_clip",
        "tier": "FLAGSHIP / HEAVY",
        "tier_label": "ثقيل جداً / الرائد (أقصى دقة CLIP)",
        "backbone": "ViT-Large-14 (224px, 768-d)",
        "weights_size": "~1.2 GB",
        "ram_estimate": "~1.8 GB",
        "cpu_speed": "~800+ ms / frame",
        "gpu_recommended": True,
        "tip": "أعلى دقة بين جميع نسخ MobileCLIP2، لكنه بطيء على CPU — يفضّل GPU أو عدد إطارات محدود.",
        "tip_en": "Highest accuracy CLIP variant, slow on CPU — strongly recommended with GPU.",
    },
}


SMOLVLM2_INFO: Dict[str, Any] = {
    "id": "smolvlm2",
    "model_id": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    "revision": "4cde9d208e19519c36917aa170fffc7e381aa0ad",
    "kind": "generative_vlm",
    "tier": "GENERATIVE VLM / ONNX",
    "tier_label": "نموذج رؤية ولغة توليدي Pure-ONNX (اختياري)",
    "backbone": "SmolVLM2-500M-Video-Instruct (q4/int8 ONNX)",
    "weights_size": "~347 MB (Pure-ONNX)",
    "ram_estimate": "~1.0 - 1.5 GB",
    "cpu_speed": "~3 sec / keyframe (CPU) | ~0.5 sec (GPU)",
    "gpu_recommended": False,
    "tip": "يولّد وصفاً نصياً حراً للمشاهد والأحداث الزمنية بـ Pure-ONNX بدون PyTorch (~347 MB، ~3 ثوانٍ/إطار على CPU).",
    "tip_en": "Generates rich open-ended scene & temporal clip descriptions in Pure-ONNX (~347 MB, ~3s/keyframe on CPU, zero PyTorch).",
}


def get_settings_path() -> str:
    """Returns persistent settings JSON path (~/.imgstd/settings.json or IMGSTD_CONFIG_PATH)."""
    env_path = os.environ.get("IMGSTD_CONFIG_PATH")
    if env_path:
        return os.path.abspath(env_path)
    return os.path.join(os.path.expanduser("~"), ".imgstd", "settings.json")


def normalize_scene_model_name(name: Optional[str]) -> str:
    """Normalizes user-supplied MobileCLIP2 alias into canonical catalog ID."""
    if not name:
        return DEFAULT_SETTINGS["scene_model"]
    raw = str(name).strip().lower().replace("_", "-")
    aliases = {
        "s0": "mobileclip2-s0",
        "s2": "mobileclip2-s2",
        "s3": "mobileclip2-s3",
        "s4": "mobileclip2-s4",
        "b": "mobileclip2-b",
        "l14": "mobileclip2-l-14",
        "l-14": "mobileclip2-l-14",
        "mobileclip2-l14": "mobileclip2-l-14",
    }
    canon = aliases.get(raw, raw)
    if canon not in MODEL_CATALOG:
        valid = ", ".join(MODEL_CATALOG.keys())
        raise ValueError(f"Unknown scene model '{name}'. Valid options: {valid}")
    return canon


def _package_weights_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "weights"))


def get_weights_root() -> str:
    """
    Resolves a writable cross-platform weights directory for downloaded models:
    1. IMGSTD_WEIGHTS_DIR environment variable if set.
    2. Repo-local `<project_root>/weights` if running from a writable source checkout.
    3. User home fallback `~/.imgstd/weights` (when installed into read-only site-packages).
    """
    env_dir = os.environ.get("IMGSTD_WEIGHTS_DIR")
    if env_dir:
        target = os.path.abspath(env_dir)
        os.makedirs(target, exist_ok=True)
        return target

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    pkg_w = os.path.join(repo_root, "weights")
    if os.path.isdir(pkg_w) or os.path.exists(os.path.join(repo_root, "pyproject.toml")):
        try:
            os.makedirs(pkg_w, exist_ok=True)
            return pkg_w
        except OSError:
            pass

    home_w = os.path.join(os.path.expanduser("~"), ".imgstd", "weights")
    os.makedirs(home_w, exist_ok=True)
    return home_w


def _unique_weight_bases() -> List[str]:
    candidates = [
        os.path.join(os.getcwd(), "weights"),
        _package_weights_root(),
        get_weights_root(),
        os.path.join(os.path.expanduser("~"), ".imgstd", "weights"),
    ]
    seen = set()
    out: List[str] = []
    for c in candidates:
        ab = os.path.abspath(c)
        if ab not in seen:
            seen.add(ab)
            out.append(ab)
    return out


def is_smolvlm2_onnx_ready(weights_dir: Optional[str] = None) -> bool:
    """Returns True if all SHA-256-tracked SmolVLM2 Pure-ONNX files exist locally."""
    manifest = load_smolvlm2_onnx_manifest()
    if not manifest:
        return False
    subdir = str(manifest.get("local_subdir", "SmolVLM2-500M-Video-Instruct"))
    req_files = list((manifest.get("files") or {}).keys())
    if not req_files:
        return False
    bases = [os.path.abspath(weights_dir)] if weights_dir else _unique_weight_bases()
    for base in bases:
        root = os.path.join(base, subdir)
        if all(os.path.isfile(os.path.join(root, rel.replace("/", os.sep))) for rel in req_files):
            return True
    return False


def is_model_downloaded_locally(model_id: str) -> bool:
    """Checks if model weights are already present in local weights/ folder or HF/OpenCLIP cache."""
    if model_id == "smolvlm2":
        if is_smolvlm2_onnx_ready():
            return True
        for base in _unique_weight_bases():
            if os.path.exists(os.path.join(base, "SmolVLM2-500M-Video-Instruct", "model.safetensors")):
                return True
        hf_hub = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
        if os.path.isdir(hf_hub):
            for entry in os.listdir(hf_hub):
                if entry.lower() == "models--huggingfacetb--smolvlm2-500m-video-instruct":
                    return True
        return False

    canon = MODEL_CATALOG[model_id]["open_clip_name"]
    for base in _unique_weight_bases():
        c_dir = os.path.join(base, canon)
        if os.path.exists(os.path.join(c_dir, "open_clip_model.safetensors")):
            return True
        if (
            os.path.exists(os.path.join(c_dir, "visual_model.onnx"))
            and os.path.exists(os.path.join(c_dir, "prompt_bank_v1.npz"))
        ):
            return True
    hf_hub = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    if os.path.isdir(hf_hub):
        prefix = f"models--timm--{canon}-OpenCLIP".lower()
        for entry in os.listdir(hf_hub):
            if entry.lower() == prefix:
                return True
    return False


VISION_EXTRA_PACKAGES = [
    "torch>=2.2.0",
    "open_clip_torch>=2.24.0",
    "timm>=1.0.0",
    "safetensors>=0.4.0",
    "huggingface_hub>=0.25.0",
    "onnx>=1.16.0,<1.19.0",
]

NEURAL_EXTRA_PACKAGES = [
    "transformers>=4.45.0",
    "accelerate>=0.30.0",
    "huggingface_hub>=0.25.0",
]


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


def download_model_weights(model_id: str, quiet: bool = False, auto_install_deps: bool = False) -> Dict[str, Any]:
    """
    Downloads and caches weights for a selected model ('mobileclip2-*' or 'smolvlm2')
    so switching models in settings automatically makes them ready on any cloned machine.
    """
    import time

    t0 = time.perf_counter()
    if model_id == "smolvlm2":
        if is_model_downloaded_locally("smolvlm2"):
            return {"model_id": "smolvlm2", "status": "already_ready", "downloaded": False, "elapsed_ms": 0.0}

        # 1. Prefer Pure-ONNX (q4/int8, ~347 MB, SHA-256 verified, zero PyTorch / transformers)
        smol_manifest = load_smolvlm2_onnx_manifest()
        if smol_manifest:
            try:
                try:
                    import tokenizers  # noqa: F401
                except ImportError:
                    if auto_install_deps:
                        _auto_install_python_deps(["tokenizers>=0.19.0"], quiet=quiet)
                    else:
                        raise RuntimeError(
                            "Pure-ONNX SmolVLM2 requires the lightweight 'tokenizers' package (~4 MB). "
                            "Install with: pip install tokenizers"
                        )
                onnx_res = download_smolvlm2_onnx_weights(
                    weights_dir=get_weights_root(),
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
                _auto_install_python_deps(NEURAL_EXTRA_PACKAGES, quiet=quiet)
                from huggingface_hub import snapshot_download
            else:
                raise RuntimeError(
                    "SmolVLM2 legacy fallback requires 'huggingface_hub', 'transformers', and 'accelerate'. "
                    "Install with: pip install -e \".[neural]\" (or install 'tokenizers' for Pure-ONNX)."
                ) from exc

        target_dir = os.path.join(get_weights_root(), "SmolVLM2-500M-Video-Instruct")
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
    was_cached = is_model_downloaded_locally(canon_id)
    cache_dir = os.path.join(get_weights_root(), meta["open_clip_name"])
    cache_file = os.path.join(cache_dir, "prompt_bank_v1.npz")
    ts_file = os.path.join(cache_dir, "visual_model.ts")
    onnx_file = os.path.join(cache_dir, "visual_model.onnx")

    from .scene_clip import get_mobileclip_analyzer
    analyzer = get_mobileclip_analyzer(canon_id)
    if was_cached and analyzer._load_prompt_bank_only(cache_file) and (os.path.exists(onnx_file) or os.path.exists(ts_file)):
        return {"model_id": canon_id, "status": "already_ready", "downloaded": False, "path": cache_file, "elapsed_ms": 0.0}

    # Prefer SHA-256-verified Pure-ONNX optional model bundle (zero PyTorch / open_clip required)
    if not (os.path.exists(onnx_file) and os.path.exists(cache_file)):
        opt_manifest = load_optional_onnx_manifest()
        if opt_manifest and meta["open_clip_name"] in (opt_manifest.get("models") or {}):
            try:
                opt_res = download_optional_onnx_model(
                    meta["open_clip_name"],
                    weights_dir=get_weights_root(),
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
                    "path": os.path.join(get_weights_root(), meta["open_clip_name"]),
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
            _auto_install_python_deps(VISION_EXTRA_PACKAGES, quiet=quiet)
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


MAX_ONNX_ARCHIVE_BYTES = 512 * 1024 * 1024
MAX_ONNX_ENTRY_BYTES = 256 * 1024 * 1024
MAX_ONNX_TOTAL_EXTRACTED_BYTES = 1024 * 1024 * 1024
MAX_OPTIONAL_ONNX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024
MAX_OPTIONAL_ONNX_ENTRY_BYTES = 2 * 1024 * 1024 * 1024
MAX_OPTIONAL_ONNX_TOTAL_EXTRACTED_BYTES = 2500 * 1024 * 1024


def _strip_rel_prefix(raw_name: str) -> str:
    norm = raw_name.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    while norm.startswith("/"):
        norm = norm[1:]
    return norm


def _default_onnx_release_url() -> str:
    manifest_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "spec", "onnx_manifest.json")
    tag = "v1.0.0"
    if os.path.isfile(manifest_file):
        with open(manifest_file, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and data.get("release_tag"):
            tag = str(data["release_tag"])
    return f"https://github.com/ADEL-MAHMOUD10/VIDSTD/releases/download/{tag}/vidstd-onnx-weights-bundle.zip"


ONNX_RELEASE_BUNDLE_URL = os.environ.get("IMGSTD_ONNX_RELEASE_URL") or _default_onnx_release_url()


_ORT_GPU_DISABLED = False
_GPU_INFO_CACHE: Optional[Dict[str, Any]] = None
_BOUND_ORT_PROVIDERS: List[str] = []
_CUDA_DLL_PRELOADED = False
_CUDA_DLL_DIR_HANDLES: List[Any] = []
_GPU_ORT_PROVIDERS = {
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "ROCMExecutionProvider",
    "CoreMLExecutionProvider",
    "TensorrtExecutionProvider",
}

# Unified CUDA 12 + cuDNN 9 PyPI runtime wheels shared by BOTH `onnxruntime-gpu<1.24`
# AND `ctranslate2` (`faster-whisper`) so NVIDIA hosts need zero manual CUDA Toolkit install.
CUDA12_RUNTIME_PACKAGES = [
    "nvidia-cuda-runtime-cu12>=12.4,<13",
    "nvidia-cublas-cu12>=12.4,<=12.9.2.10",
    "nvidia-cudnn-cu12>=9.1,<10",
    "nvidia-cufft-cu12>=11.2,<12",
    "nvidia-curand-cu12>=10.3,<11",
    "nvidia-nvjitlink-cu12>=12.4,<13",
]


def preload_cuda_dlls() -> List[str]:
    """
    Registers PyPI-installed `nvidia/*/bin` (Windows) and `nvidia/*/lib` (Linux) directories
    for DLL/SO resolution and calls `onnxruntime.preload_dlls()` when available.
    Powers BOTH `onnxruntime-gpu` (CUDAExecutionProvider) and `ctranslate2` (`faster-whisper` CUDA)
    without requiring a system-wide NVIDIA CUDA Toolkit installation.
    """
    global _CUDA_DLL_PRELOADED
    import site
    import sys

    added_dirs: List[str] = []
    if _CUDA_DLL_PRELOADED:
        return added_dirs
    _CUDA_DLL_PRELOADED = True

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
                        _CUDA_DLL_DIR_HANDLES.append(os.add_dll_directory(dll_dir))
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
    if _ORT_GPU_DISABLED or os.environ.get("IMGSTD_ORT_CPU_ONLY", "").strip().lower() in ("1", "true", "yes"):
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


def detect_gpu_info(refresh: bool = False) -> Dict[str, Any]:
    """
    Detects real local GPU hardware (`detected`, `vendor`, `name`) without importing PyTorch.
    Cached per process so repeated CLI/encoder calls incur zero subprocess overhead.
    """
    global _GPU_INFO_CACHE
    if _GPU_INFO_CACHE is not None and not refresh:
        return dict(_GPU_INFO_CACHE)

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
        _GPU_INFO_CACHE = info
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

    _GPU_INFO_CACHE = info
    return dict(info)


def detect_gpu_vendor() -> Optional[str]:
    """Detects local GPU vendor ('nvidia', 'amd', or None) without importing PyTorch."""
    v = detect_gpu_info().get("vendor")
    return v if v in ("nvidia", "amd") else None


def format_startup_compute_banner() -> str:
    """Returns a truthful startup status line reporting detected GPU hardware and preferred ORT provider."""
    ginfo = detect_gpu_info()
    provs = get_ort_providers()
    top_prov = provs[0] if provs else "CPUExecutionProvider"
    if ginfo.get("detected"):
        gname = ginfo.get("name") or "GPU"
        if top_prov in _GPU_ORT_PROVIDERS:
            return f"[*] GPU detected: {gname} (ONNX Runtime: {top_prov})"
        return f"[*] GPU detected: {gname} (ONNX Runtime: {top_prov} — run `vidstd setup --gpu` to enable GPU)"
    return f"[*] Compute Device: CPU (ONNX Runtime: {top_prov})"


def get_ort_execution_summary() -> Dict[str, Any]:
    """
    Reports the REAL compute device actually used by ONNX Runtime sessions during execution
    (never fakes GPU usage when sessions fell back to CPUExecutionProvider).
    """
    ginfo = detect_gpu_info()
    bound_unique: List[str] = []
    for p in _BOUND_ORT_PROVIDERS:
        if p and p not in bound_unique:
            bound_unique.append(p)
    if not bound_unique and _LAST_ACTIVE_ORT_PROVIDER:
        bound_unique.append(_LAST_ACTIVE_ORT_PROVIDER)

    gpu_bound = [p for p in bound_unique if p in _GPU_ORT_PROVIDERS]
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
    so `_cuda_provider_loads_cleanly()` can probe CUDA/cuDNN DLLs even on a fresh PC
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
        preload_cuda_dlls()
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
            _build_tiny_probe_onnx(),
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

    target_vendor = vendor or detect_gpu_vendor() or "nvidia"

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
                "from imgstd_project.core.config import _cuda_provider_loads_cleanly; import sys; sys.exit(0 if _cuda_provider_loads_cleanly() else 1)",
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


_ORT_FALLBACK_WARNED = False
_LAST_ACTIVE_ORT_PROVIDER: Optional[str] = None


def get_active_ort_provider() -> str:
    """Returns the last actually bound ONNXRuntime provider (or best available without forcing model load)."""
    if _LAST_ACTIVE_ORT_PROVIDER:
        return _LAST_ACTIVE_ORT_PROVIDER
    provs = get_ort_providers()
    return provs[0] if provs else "CPUExecutionProvider"


def create_ort_session(model_path: str, sess_options: Any = None):
    """Creates an ONNXRuntime InferenceSession preferring GPU when available with visible CPU fallback."""
    import logging
    preload_cuda_dlls()
    import onnxruntime as ort

    global _ORT_FALLBACK_WARNED, _LAST_ACTIVE_ORT_PROVIDER, _ORT_GPU_DISABLED
    logger = logging.getLogger("imgstd.config")

    providers = get_ort_providers()
    if sess_options is None:
        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3
    kwargs: Dict[str, Any] = {"providers": providers, "sess_options": sess_options}
    try:
        sess = ort.InferenceSession(model_path, **kwargs)
        bound = sess.get_providers()
        active = bound[0] if bound else "CPUExecutionProvider"
        _LAST_ACTIVE_ORT_PROVIDER = active
        _BOUND_ORT_PROVIDERS.append(active)
        if providers[0] != "CPUExecutionProvider" and active == "CPUExecutionProvider":
            _ORT_GPU_DISABLED = True
            if not _ORT_FALLBACK_WARNED:
                _ORT_FALLBACK_WARNED = True
                logger.warning(
                    "Requested GPU provider '%s' but ONNXRuntime fell back to CPUExecutionProvider. "
                    "Run `vidstd setup --gpu` to switch automatically to DirectML or verify CUDA/cuDNN.",
                    providers[0],
                )
        return sess
    except Exception as exc:
        if providers != ["CPUExecutionProvider"]:
            _ORT_GPU_DISABLED = True
            if not _ORT_FALLBACK_WARNED:
                _ORT_FALLBACK_WARNED = True
                logger.warning(
                    "GPU ONNXRuntime provider '%s' failed (%s); falling back to CPUExecutionProvider. "
                    "Run `vidstd setup --gpu` to switch automatically to DirectML or verify CUDA/cuDNN.",
                    providers[0],
                    exc,
                )
            kwargs["providers"] = ["CPUExecutionProvider"]
            sess = ort.InferenceSession(model_path, **kwargs)
            _LAST_ACTIVE_ORT_PROVIDER = "CPUExecutionProvider"
            _BOUND_ORT_PROVIDERS.append("CPUExecutionProvider")
            return sess
        raise


VIDSTD_FAST_RELEASE_ASSETS: Dict[Tuple[str, str], Dict[str, str]] = {
    ("win32", "amd64"): {
        "asset": "vidstd-fast.exe",
        "sha256": "4418d7182402a9e7ffe81f5fa815e93059cd44da6a79a1fd01aa6cb6dd87bb72",
        "local_name": "vidstd-fast.exe",
    },
    ("linux", "x86_64"): {
        "asset": "vidstd-fast-linux-x86_64",
        "sha256": "e3ddf79f371dcbf8118bcb560920660063721db049e03085f521abe1002843e4",
        "local_name": "vidstd-fast",
    },
    ("darwin", "arm64"): {
        "asset": "vidstd-fast-macos-arm64",
        "sha256": "aea095f316e742889dc0d0868329f5b5243cf771b219210b35e192bb735a0a73",
        "local_name": "vidstd-fast",
    },
    ("darwin", "x86_64"): {
        "asset": "vidstd-fast-macos-x86_64",
        "sha256": "85c0a3dc267ee4d537c179762d071f58a60063ab046fcde674f7aed60b62711a",
        "local_name": "vidstd-fast",
    },
}

IMGSTD_RS_WHEEL_RELEASE_ASSETS: Dict[Tuple[str, str], Dict[str, str]] = {
    ("win32", "amd64"): {
        "asset": "imgstd_rs-1.0.0-cp310-abi3-win_amd64.whl",
        "sha256": "59eb92911c4f7d7aabd62ddd929b6c98fc12276cfe0003131fc9436b9faeebd8",
    },
    ("linux", "x86_64"): {
        "asset": "imgstd_rs-1.0.0-cp310-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        "sha256": "553ae0d7fa0d66c247bc7be2e530d6759909ef0f2d7d913d967d63438c8182ea",
    },
    ("darwin", "arm64"): {
        "asset": "imgstd_rs-1.0.0-cp310-abi3-macosx_11_0_arm64.whl",
        "sha256": "d82e817ef1ba87eeef5cacbd61aece305a34401965617004dc0c4be4402a345b",
    },
    ("darwin", "x86_64"): {
        "asset": "imgstd_rs-1.0.0-cp310-abi3-macosx_10_12_x86_64.whl",
        "sha256": "aae6e638b7484d59d2018c9fb04d9643966dea6794f71ab39fb1289e4482c526",
    },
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
            actual_sha = _compute_file_sha256(tmp_whl).lower()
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

    target_dir = os.path.abspath(weights_dir or get_weights_root())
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
            if _compute_file_sha256(dest_path).lower() == exp_sha:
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
            actual_sha = _compute_file_sha256(tmp_path).lower()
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
        os.path.dirname(os.path.dirname(__file__)), "spec", "onnx_manifest.json"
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
        os.path.dirname(os.path.dirname(__file__)), "spec", "optional_onnx_manifest.json"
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
        os.path.dirname(os.path.dirname(__file__)), "spec", "smolvlm2_onnx_manifest.json"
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

    smol_manifest = manifest if manifest is not None else load_smolvlm2_onnx_manifest()
    if not smol_manifest or not isinstance(smol_manifest.get("files"), dict):
        raise RuntimeError("SmolVLM2 Pure-ONNX manifest is missing or invalid.")

    repo_id = str(smol_manifest.get("repo_id", SMOLVLM2_INFO["model_id"])).strip()
    revision = str(smol_manifest.get("revision", SMOLVLM2_INFO["revision"])).strip()
    subdir = str(smol_manifest.get("local_subdir", "SmolVLM2-500M-Video-Instruct")).strip()
    target_root = os.path.abspath(os.path.join(weights_dir or get_weights_root(), subdir))
    os.makedirs(target_root, exist_ok=True)

    url_prefix = (base_url or f"https://huggingface.co/{repo_id}/resolve/{revision}").rstrip("/")
    verified_files: List[str] = []

    for rel_key, fmeta in smol_manifest["files"].items():
        norm_rel = _strip_rel_prefix(rel_key)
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

        if os.path.isfile(dest) and _compute_file_sha256(dest).lower() == exp_sha:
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

            actual_sha = _compute_file_sha256(tmp_dest).lower()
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

    target_weights = os.path.abspath(weights_dir or get_weights_root())
    os.makedirs(target_weights, exist_ok=True)
    expected_manifest = manifest if manifest is not None else load_pinned_onnx_manifest()

    if expected_manifest and expected_manifest.get("archive_sha256"):
        actual_arch = _compute_file_sha256(archive_path)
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

            norm_expected = {_strip_rel_prefix(k): v for k, v in files_map.items()}
            archive_entries: Dict[str, zipfile.ZipInfo] = {}

            for info in zf.infolist():
                if info.is_dir():
                    continue
                norm_name = _strip_rel_prefix(info.filename)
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
                actual_sha = _compute_file_sha256(dest).lower()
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

    target_weights = os.path.abspath(weights_dir or get_weights_root())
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
        return install_verified_onnx_bundle(tmp_zip, weights_dir=target_weights, manifest=manifest, quiet=quiet)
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

    opt_manifest = manifest if manifest is not None else load_optional_onnx_manifest()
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
    target_weights = os.path.abspath(weights_dir or get_weights_root())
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
        return install_verified_onnx_bundle(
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
    w_root = get_weights_root()
    if not quiet:
        print(f"[*] Initializing core vision models in: {w_root}")

    from .extractor import (
        _STRUCTURAL_WORLD_CLASSES,
        _has_optional_vision_deps,
        get_yolo_model,
        get_hybrid_yolo_world_ort,
        get_yolo_world_model,
        _set_world_classes_cached,
        YoloWorldSemanticExtractor,
    )
    from .ocr import get_ocr_engine

    hybrid_sig = hashlib.sha256("\n".join(YoloWorldSemanticExtractor.HYBRID_OPEN_CLASSES).encode("utf-8")).hexdigest()[:16]
    yolo_onnx = os.path.join(w_root, "yolo11n-seg.onnx")
    world_onnx = os.path.join(w_root, f"yolov8s-worldv2_hybrid_{hybrid_sig}.onnx")

    if not (os.path.exists(yolo_onnx) and os.path.exists(world_onnx)):
        release_url = os.environ.get("IMGSTD_ONNX_RELEASE_URL", ONNX_RELEASE_BUNDLE_URL)
        if release_url:
            try:
                bundle_res = download_onnx_release_bundle(weights_dir=w_root, release_url=release_url, quiet=quiet)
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


def load_settings() -> Dict[str, Any]:
    """Loads settings cleanly, falling back to safe lightweight defaults."""
    cfg = dict(DEFAULT_SETTINGS)
    path = get_settings_path()
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                if "scene_model" in data:
                    try:
                        cfg["scene_model"] = normalize_scene_model_name(data["scene_model"])
                    except ValueError:
                        pass
                if "enable_smolvlm2" in data:
                    cfg["enable_smolvlm2"] = bool(data["enable_smolvlm2"])
                if "sample_fps" in data:
                    try:
                        val = float(data["sample_fps"])
                        if val > 0:
                            cfg["sample_fps"] = val
                    except (TypeError, ValueError):
                        pass
                if "yolo_conf" in data:
                    try:
                        val = float(data["yolo_conf"])
                        if 0.05 <= val <= 0.95:
                            cfg["yolo_conf"] = val
                    except (TypeError, ValueError):
                        pass
        except Exception:
            pass
    return cfg


def save_settings(updates: Dict[str, Any]) -> Dict[str, Any]:
    """Validates, merges, and persists settings to ~/.imgstd/settings.json."""
    cfg = load_settings()
    if "scene_model" in updates and updates["scene_model"] is not None:
        cfg["scene_model"] = normalize_scene_model_name(updates["scene_model"])
    if "enable_smolvlm2" in updates and updates["enable_smolvlm2"] is not None:
        cfg["enable_smolvlm2"] = bool(updates["enable_smolvlm2"])
    if "sample_fps" in updates and updates["sample_fps"] is not None:
        val = float(updates["sample_fps"])
        if val <= 0 or val > 60.0:
            raise ValueError("sample_fps must be between 0 (exclusive) and 60.0.")
        cfg["sample_fps"] = val
    if "yolo_conf" in updates and updates["yolo_conf"] is not None:
        val = float(updates["yolo_conf"])
        if not (0.05 <= val <= 0.95):
            raise ValueError("yolo_conf must be between 0.05 and 0.95.")
        cfg["yolo_conf"] = val

    path = get_settings_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    return cfg


def reset_settings() -> Dict[str, Any]:
    """Resets configuration back to lightweight CPU defaults."""
    return save_settings(dict(DEFAULT_SETTINGS))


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
    cfg = settings or load_settings()
    hw = detect_hardware_profile()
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
    cfg = load_settings()
    hw = detect_hardware_profile()
    models_out: List[Dict[str, Any]] = []

    for m_id, info in MODEL_CATALOG.items():
        entry = dict(info)
        entry["active"] = (cfg["scene_model"] == m_id)
        entry["downloaded_locally"] = is_model_downloaded_locally(m_id)
        models_out.append(entry)

    vlm_entry = dict(SMOLVLM2_INFO)
    vlm_entry["active"] = bool(cfg.get("enable_smolvlm2", False))
    vlm_entry["downloaded_locally"] = is_model_downloaded_locally("smolvlm2")

    return {
        "settings_path": get_settings_path(),
        "current_settings": cfg,
        "hardware": hw,
        "scene_models": models_out,
        "generative_vlm": vlm_entry,
        "tips": get_hardware_tips(cfg),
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

    weights_root = get_weights_root()
    ffmpeg_path = shutil.which("ffmpeg")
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
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    candidate_bins = [
        shutil.which(bin_name),
        os.path.join(repo_root, "rust", "target", "release", bin_name),
        os.path.join(weights_root, bin_name),
    ]
    vidstd_fast_path = next((p for p in candidate_bins if p and os.path.isfile(p)), None)

    manifest = load_pinned_onnx_manifest() or {}
    manifest_files = list((manifest.get("files") or {}).keys())
    cached_manifest_files = [
        rel for rel in manifest_files if os.path.isfile(os.path.join(weights_root, rel))
    ]
    missing_manifest_files = [
        rel for rel in manifest_files if rel not in cached_manifest_files
    ]

    cfg = load_settings()
    hw = detect_hardware_profile()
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
            "active_scene_cached": is_model_downloaded_locally(cfg.get("scene_model", "mobileclip2-s0")),
        },
        "hardware": hw,
    }
