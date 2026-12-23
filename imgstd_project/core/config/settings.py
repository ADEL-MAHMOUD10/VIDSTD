"""IMGSTD / VIDSTD User Settings & Local Weights Path Management."""

import os
import sys
import json
from typing import Dict, Any, Optional, List

from .catalog import DEFAULT_SETTINGS, MODEL_CATALOG, normalize_scene_model_name

def _pkg():
    return sys.modules[__package__]

def get_settings_path() -> str:
    """Returns persistent settings JSON path (~/.imgstd/settings.json or IMGSTD_CONFIG_PATH)."""
    env_path = os.environ.get("IMGSTD_CONFIG_PATH")
    if env_path:
        return os.path.abspath(env_path)
    return os.path.join(os.path.expanduser("~"), ".imgstd", "settings.json")


def _package_weights_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "weights"))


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

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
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
    manifest = _pkg().load_smolvlm2_onnx_manifest()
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
