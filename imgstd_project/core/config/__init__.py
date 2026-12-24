"""
IMGSTD / VIDSTD Modular Configuration, Hardware, Runtime & Verified Model Management Package.
Re-exports all symbols for 100% backward compatibility with `from imgstd_project.core.config import ...`.
"""

from typing import Any, Dict, List, Optional

# Shared mutable runtime state (kept on the facade package for clean monkeypatch compatibility)
_ORT_GPU_DISABLED = False
_GPU_INFO_CACHE: Optional[Dict[str, Any]] = None
_BOUND_ORT_PROVIDERS: List[str] = []
_CUDA_DLL_PRELOADED = False
_CUDA_DLL_DIR_HANDLES: List[Any] = []
_ORT_FALLBACK_WARNED = False
_LAST_ACTIVE_ORT_PROVIDER: Optional[str] = None
_GPU_ORT_PROVIDERS = {
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "ROCMExecutionProvider",
    "CoreMLExecutionProvider",
    "TensorrtExecutionProvider",
}

from .catalog import (  # noqa: E402, F401
    DEFAULT_SETTINGS,
    MODEL_CATALOG,
    SMOLVLM2_INFO,
    VISION_EXTRA_PACKAGES,
    NEURAL_EXTRA_PACKAGES,
    CUDA12_RUNTIME_PACKAGES,
    MAX_ONNX_ARCHIVE_BYTES,
    MAX_ONNX_ENTRY_BYTES,
    MAX_ONNX_TOTAL_EXTRACTED_BYTES,
    MAX_OPTIONAL_ONNX_ARCHIVE_BYTES,
    MAX_OPTIONAL_ONNX_ENTRY_BYTES,
    MAX_OPTIONAL_ONNX_TOTAL_EXTRACTED_BYTES,
    VIDSTD_FAST_RELEASE_ASSETS,
    IMGSTD_RS_WHEEL_RELEASE_ASSETS,
    normalize_scene_model_name,
)
from .settings import (  # noqa: E402, F401
    get_settings_path,
    _package_weights_root,
    get_weights_root,
    _unique_weight_bases,
    is_smolvlm2_onnx_ready,
    is_model_downloaded_locally,
    load_settings,
    save_settings,
    reset_settings,
)
from .hardware import (  # noqa: E402, F401
    detect_gpu_info,
    detect_gpu_vendor,
    detect_hardware_profile,
    get_hardware_tips,
    get_model_catalog,
    collect_doctor_report,
)
from .runtime import (  # noqa: E402, F401
    preload_cuda_dlls,
    get_ort_providers,
    format_startup_compute_banner,
    get_ort_execution_summary,
    _build_tiny_probe_onnx,
    _cuda_provider_loads_cleanly,
    install_gpu_ort_runtime,
    get_active_ort_provider,
    create_ort_session,
)
from .downloads import (  # noqa: E402, F401
    _auto_install_python_deps,
    _strip_rel_prefix,
    _default_onnx_release_url,
    ONNX_RELEASE_BUNDLE_URL,
    _compute_file_sha256,
    load_pinned_onnx_manifest,
    load_optional_onnx_manifest,
    load_smolvlm2_onnx_manifest,
    download_smolvlm2_onnx_weights,
    install_verified_onnx_bundle,
    download_onnx_release_bundle,
    download_optional_onnx_model,
    download_base_vision_models,
    download_model_weights,
    install_imgstd_rs_wheel,
    download_vidstd_fast_binary,
    ensure_ffmpeg_installed,
)
