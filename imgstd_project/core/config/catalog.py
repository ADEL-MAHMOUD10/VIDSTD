"""IMGSTD / VIDSTD Model Catalog, Dependency Specs & Safety Constants."""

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


MAX_ONNX_ARCHIVE_BYTES = 512 * 1024 * 1024


MAX_ONNX_ENTRY_BYTES = 256 * 1024 * 1024


MAX_ONNX_TOTAL_EXTRACTED_BYTES = 1024 * 1024 * 1024


MAX_OPTIONAL_ONNX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024


MAX_OPTIONAL_ONNX_ENTRY_BYTES = 2 * 1024 * 1024 * 1024


MAX_OPTIONAL_ONNX_TOTAL_EXTRACTED_BYTES = 2500 * 1024 * 1024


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
