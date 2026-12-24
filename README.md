<div align="center">

![IMGSTD & VIDSTD — Let Any Non-Vision Model See Images & Video](assets/hero-banner.jpg)

# IMGSTD & VIDSTD (v1.2)

**Semantic-Lossless 8-bit Media Index & Non-Vision AI Reference CLI / MCP Toolkit**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ADEL-MAHMOUD10/VIDSTD/blob/main/notebooks/VIDSTD_Google_Colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

`IMGSTD` & `VIDSTD` index 8-bit images and videos into self-describing UTF-8 **semantic containers** (`[HDR]`, `[SEM]`, `[TXT]`, `[TIMELINE_INDEX]`) readable by any text-only LLM in milliseconds via $\mathcal{O}(1)$ byte-offset seeking — while optionally storing a bit-exact `YCoCg-R + Delta + Zstd + Base85` residual (`MSE = 0.0`, embedded `SHA-256` corruption check) or emitting ultra-compact **Semantic Reference** files (`vid-ref`).

> **Best Quality (Richest Output):** Combines objects, OCR, camera/entity tracking, **Pure-ONNX `SmolVLM2` generative captions**, **PANNs audio events**, and **speech transcripts (`--stt`)** — *takes longer to run than the default fast `vid-ref` mode (especially on videos with many scenes or on CPU)*:
> ```bash
> vidstd vid-ref "video.mp4" --smolvlm2 --stt -o "video_ref.vidstd"
> ```
> **Recommended Fast Mode (Best Speed-to-Quality — add `--stt`!):** `--stt` makes a **huge difference** for any video with dialogue/narration, runs **in parallel with `0.00s` extra wait time** on GPUs and multi-core CPUs, and **auto-skips** whenever subtitles exist or PANNs detects no speech:
> ```bash
> vidstd vid-ref "video.mp4" --stt -o "video_ref.vidstd"
> ```
> For minimum disk/model footprint (visual + OCR + PANNs audio + subtitles only), omit `--stt`:
> ```bash
> vidstd vid-ref "video.mp4" -o "video_ref.vidstd"
> ```

---

## Architecture Overview

![IMGSTD / VIDSTD Architecture — Giving Text-Only AI Ground-Truth Vision](assets/architecture-overview.jpg)

### System Pipeline & Protocol Diagram

![IMGSTD & VIDSTD Technical Pipeline Diagram](assets/system-architecture-diagram.png)

---

## Key Capabilities & Guarantees

- **Hybrid Instance Segmentation + Open-Vocabulary Architecture**:
  - `YOLO11n-seg` (`yolo11n-seg.pt`) for pixel segmentation masks and class-agnostic deduplication (`agnostic_nms=True`).
  - Targeted `YOLO-World` (`yolov8s-worldv2.pt`) non-overlapping supplement (`heavy machinery`, `spaceship`, `soldier`, `rodent`, `chart`, `diagram`).
  - Perceptual HSV color naming from non-occluded masks (`vis_mask`), upper/lower clothing split, and glowing traffic signal detection.
- **Strict 8-Bit Bit-Exact Lossless Integrity (`MSE = 0.0`)**:
  - Validates 8-bit (`uint8`) RGB/Gray/RGBA inputs cleanly (explicitly rejects 16-bit/float inputs rather than truncating silently).
  - Decoder enforces strict dimension limits (`<= 16384x16384`, `<= 64 MP`), exact `zstd` `max_output_size` decompression ceilings, and `label_id` range validation.
  - Note on integrity scope: embedded `SHA-256` and `CRC32` inside containers detect accidental storage/transfer corruption (against adversarial tampering, pin the expected `SHA-256` externally or verify downloads against `imgstd_project/spec/onnx_manifest.json`).
- **Sandboxed MCP Server (`imgstd-mcp`)**:
  - All file read/write tools enforce canonical containment under `IMGSTD_SANDBOX_ROOT` (defaulting to the launch working directory), blocking `../` path traversal and arbitrary file reads.
  - `SmolVLM2` loads strictly with `trust_remote_code=False` and never imports unverified code from `os.getcwd()`.
- **Configurable Scene & Generative Models (`MobileCLIP2` & `SmolVLM2`)**:
  - Choose from 6 `MobileCLIP2` tiers (`s0`, `s2`, `b`, `s3`, `s4`, `l-14`) plus optional `SmolVLM2-500M-Video-Instruct`.
  - **Auto-download on configure**: selecting models via `vidstd config set` or MCP `update_settings` caches weights cleanly on demand.
- **Cross-Modal Audio Event Tagging (`PANNs MobileNetV2 ONNX` + `ffmpeg` + Rust Log-Mel)**:
  - Extracts audio streams via `ffmpeg` (without `PyAV`), computes 64-bin Log-Mel spectrograms natively in Rust (`rustfft`, with NumPy fallback), and tags 527 AudioSet classes using `PANNs MobileNetV2` ONNX without importing PyTorch.
  - Emits `[AUD_EVT]` spans in `.vidstd` timelines, captures frames around foreground audio peaks, resolves indoor/studio visual misclassifications against strong outdoor/action acoustics, and annotates unconfirmed visual hazards with `[visual-only; no crash/explosion audio]`.

---

## Recommended Specs & Fastest Commands

`VIDSTD` runs **Pure-ONNX** (zero PyTorch required) with **~199 MB** core weights (`~546 MB` with optional `SmolVLM2` + `faster-whisper tiny`):

| Tier | Typical Hardware | Recommended Command | Why It's Best |
|---|---|---|---|
| **Recommended (Best & Fastest)** | NVIDIA GPU (`6–8 GB+ VRAM`, e.g. RTX 3060 / 3070 / 4060+), `16 GB RAM`, `vidstd setup --gpu` | `vidstd vid-ref "video.mp4" --smolvlm2 --stt -o "video_ref.vidstd"` | Runs **all 7 models natively on CUDA 12** (`NVDEC` decode + `YOLO11n-seg` + `YOLO-World` + `RapidOCR` + `MobileCLIP2` + `SmolVLM2` + parallel `faster-whisper`). |
| **Balanced Laptop (AMD / Intel iGPU)** | 8–12 core CPU + Radeon / Iris Xe iGPU, `8–16 GB RAM` | `vidstd vid-ref "video.mp4" --stt -o "video_ref.vidstd"` | Fast `~5–6x` realtime speed; `YOLO11n-seg` auto-benchmarks DML vs CPU, and `--stt` runs in parallel with virtually zero overhead. *(Add `--smolvlm2` only when you want generative captions and don't mind waiting.)* |
| **Minimum (CPU-Only / Low-End PC)** | 4-core CPU, `4–8 GB RAM`, no dedicated GPU | `vidstd vid-ref "video.mp4" --stt -o "video_ref.vidstd"` | Uses default `mobileclip2-s0` (~93 MB RAM), `ffmpeg-cpu (noref)` + `640px` proxy scan, and `faster-whisper tiny (int8)`. Skip `--smolvlm2` on weak CPUs. |

> **Why we strongly recommend `--stt`:** Speech transcript adds massive semantic context for non-vision LLMs — even a `tiny` `faster-whisper` pass captures dialogue, names, numbers, and plot details that visuals alone cannot show. If your video already has `.srt`/`.vtt` or embedded subtitles (or has no speech per `PANNs`), **`--stt` skips Whisper automatically** in `<50 ms`.

---

## Measured Benchmarks (Verified Raw Logs)

All runs below are backed by verbatim CLI output logs in [`benchmarks/logs/`](benchmarks/logs/) — see [`benchmarks/README.md`](benchmarks/README.md) for clip specs, exact commands, and reproduction steps.

### Video Semantic Reference (`vidstd vid-ref`, 5-minute 1080p clips)

| Hardware | Clip (5 min, `1920x1080 @ 23.976 FPS`) | Mode / Flags | Scenes / I-Frames / P-Frames | Output Size | Total Time | Speed vs Realtime | Notes / Breakdown |
|---|---|---|---|---|---|---|---|
| **Google Colab Tesla T4** (`Linux` / `CUDA 12 pip_cu12`) | *Interstellar* (`7,224` frames, `v1.2.1`) | `--stt` (`mobileclip2-s0`) | `3` / `13` / `609` (`92` STT segs) | **`24.4 KB`** | **`37.2 s`** | **`8.1x` faster** | `Decode=1.1s \| KF=6.7s \| Vision=11.3s \| Track=2.9s \| Audio=3.4s \| STT=3.8s` ([log](benchmarks/logs/colab_t4_cuda_v1.2.1.txt)) |
| **Google Colab Tesla T4** (`Linux` / `CUDA 12 pip_cu12`) | *Interstellar* (`7,224` frames, `v1.2.1`) | `--smolvlm2 --stt` (`mobileclip2-s0`) | `3` / `13` / `609` (`92` STT segs) | **`24.9 KB`** | **`40.7 s`** | **`7.4x` faster** | `Decode=1.2s \| KF=6.3s \| Vision=13.0s \| Track=3.0s \| Audio=2.9s \| SmolVLM2=8.7s \| STT=4.0s` ([log](benchmarks/logs/colab_t4_cuda_v1.2.1.txt)) |
| **RTX 3070** (`CUDA 12` / `NVDEC`) | *Interstellar* (`7,224` frames, `v1.2.0`) | `--smolvlm2 --stt` (`mobileclip2-s2`) | `7` / `16` / `628` (`92` STT segs) | **`25.4 KB`** | **`65.5 s`** | **`4.6x` faster** | `Decode=15.8s \| KF=1.7s \| Vision=20.8s \| Track=1.1s \| Audio=1.3s \| SmolVLM2=21.9s \| STT=9.9s (wait 0.00s)` ([log](benchmarks/logs/rtx3070_cuda_v1.2.0.txt)) |
| **RTX 3070** (`CUDA 12` / `NVDEC`) | *Interstellar* (`7,224` frames) | `--smolvlm2 --stt` (5 cuts, pre-refresh) | `5` / `5` / `639` (`92` STT segs) | **`21.8 KB`** | **`42.5 s`** | **`7.1x` faster** | `Decode=14.6s \| KF=0.5s \| Vision=11.5s \| Track=0.9s \| Audio=1.3s \| SmolVLM2=11.6s \| STT=7.8s (wait 0.00s)` |
| **RTX 3070** (`DirectML` before CUDA 12) | *Interstellar* (`7,224` frames) | `--smolvlm2 --stt` (baseline) | `5` / `5` / `639` | `21.0 KB` | `234.1 s` | `1.3x` faster | Legacy DirectML baseline (**`5.5x` slower** than CUDA 12) |
| **RTX 3070** (`DirectML`) | *Interstellar* (`7,224` frames) | default fast (`mobileclip2-s2`) | `5` / `5` / `639` | **`12.0 KB`** | **`27.3 s`** | **`11.0x` faster** | `258.3 FPS` peak timeline speed |
| **AMD Radeon iGPU Laptop** (`DML` + `ffmpeg-cpu noref`) | *Dune* action montage (`7,252` frames, `v1.2.0`) | default fast (`mobileclip2-s0`) | **`53`** / **`56`** / `651` (`165` audio evts) | **`61.8 KB`** | **`48.7 s`** | **`6.2x` faster** | `Decode=0.16s \| KF=4.5s \| Vision=31.7s \| Track=2.6s \| Audio=1.5s` ([log](benchmarks/logs/amd_igpu_laptop_v1.2.0.txt)) |
| **AMD Radeon iGPU Laptop** (`DML` + `CPU`) | *Dune* action montage (`7,252` frames, `v1.2.0`) | `--smolvlm2 --stt` (`v1.2.0`) | **`53`** / **`56`** / `651` (`29` STT segs) | **`71.7 KB`** | **`606.0 s`** (`10.1m`) | `0.5x` realtime | Down from **`1,085.1 s` (`18.1m`)** pre-`v1.2.0` ([log](benchmarks/logs/amd_igpu_laptop_v1.2.0.txt)) |

*(Both `RTX 3070` and `AMD iGPU Laptop` also pass `faster-whisper` in parallel when compatible — `wait 0.00s` on CUDA and when `--smolvlm2` is off.)*

### Image Lossless & CPU Reference Benchmarks

Measured on Windows 11, 12-core x86_64 CPU-only, comparing standard uncompressed raw buffer, PNG (`cv2.imwrite`), and full lossless `IMGSTD::V04` output:

| Workload | Resolution | Raw Size | PNG Size | IMGSTD Size | vs PNG | vs Raw | Encode Time | Inspect (`O(1)`) | Decode Time | MSE |
|---|---|---|---|---|---|---|---|---|---|---|
| Synthetic UI (`FastColorSegmenter`) | `256x256` | `196,608 B` | `1,156 B` | `962 B` | `0.83x` | `204.37x` | `6.81 s` (incl. cold CLIP load) | `11.38 ms` | `3.2 ms` | `0.0` |
| Street Photo (`Hybrid YOLO+CLIP+OCR`) | `1024x576` | `1,769,472 B` | `930,733 B` | `938,897 B` | `1.01x` | `1.885x` | `1.74–1.88 s` (cold ONNX CLI) | `0.40–1.20 ms` | `26.73 ms` | `0.0` |
| Noisy Gradient (`FastColorSegmenter`) | `1920x1080` | `6,220,800 B` | `3,708,949 B` | `5,111,602 B` | `1.38x` | `1.22x` | `352.1 ms` | `15.83 ms` | `139.2 ms` | `0.0` |
| Video Semantic Ref (`vid-ref`, 805f / 2.0 FPS) | `1920x1080` | — | — | `1.4 KB` | — | — | `5.34 s` (cold ONNX CLI, 2 I-frames + 73 P) | `~1 ms` | — | — |

> **Honest Storage Note**: Full pixel-lossless `.imgstd` embeds residuals as ASCII `Base85` (+25% text expansion) over Zstandard, so on high-entropy photos `.imgstd` is roughly `1.0x–1.38x` the size of a binary PNG. For videos you already keep locally, use **`vidstd vid-ref`** (`MODE:SEMANTIC_REF`), which strips pixel residuals and produces **`~1.4–20 KB`** AI reference timelines (`1.4 KB` observed for 805 frames @ 1080p).

---

## Quick Start (One-Line Install, Zero Prerequisites)

**Recommended (Windows / Linux / macOS — no Python or Git required):**  
Automatically installs `uv` + Python 3.12, installs the Pure-ONNX `vidstd` CLI & MCP server, downloads & SHA-256 verifies all core weights, and runs `vidstd doctor`:

```powershell
# Windows PowerShell (Recommended):
irm https://raw.githubusercontent.com/ADEL-MAHMOUD10/VIDSTD/main/scripts/install.ps1 | iex
```

```bash
# Linux / macOS:
curl -fsSL https://raw.githubusercontent.com/ADEL-MAHMOUD10/VIDSTD/main/scripts/install.sh | bash
```

**Alternative (`uv` / `pip` if you already have Python & Git):**

```bash
# Option A — Fast global CLI install:
uv tool install "git+https://github.com/ADEL-MAHMOUD10/VIDSTD.git"

# Option B — Standard pip inside your environment:
pip install "git+https://github.com/ADEL-MAHMOUD10/VIDSTD.git"

# Download & SHA-256 verify Pure-ONNX core vision + audio models, then check environment:
vidstd setup
vidstd doctor

# Update to the latest version anytime without re-downloading weights or heavy packages:
vidstd update
```

**Docker (with `ffmpeg` preinstalled for CLI or MCP):**

```bash
docker build -t vidstd .
docker run --rm -v "$PWD:/workspace" vidstd vid-ref /workspace/video.mp4 -o /workspace/video_ref.vidstd
```

<details>
<summary>Optional extras (SmolVLM2 / custom YOLO-World vocabs) &amp; Contributor Local Clone</summary>

```bash
# Install optional heavy PyTorch/VLM extras:
pip install "imgstd[full] @ git+https://github.com/ADEL-MAHMOUD10/VIDSTD.git"

# Or clone locally for development / editable install:
git clone https://github.com/ADEL-MAHMOUD10/VIDSTD.git
cd VIDSTD
python -m venv .venv
# Linux/macOS: source .venv/bin/activate  |  Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

</details>

### Optional: Select Extra Models During Setup

Model weights are excluded from Git (`weights/` is gitignored) and stored cleanly inside `./weights` (or `~/.imgstd/weights` when installed outside a repo). Running `vidstd setup` fetches the Pure-ONNX weights bundle from GitHub Releases and verifies every `.onnx` / `.npz` checksum via **SHA-256** (`imgstd_project/spec/onnx_manifest.json`):

```bash
# Optional: also select & download a specific MobileCLIP2 variant (Pure-ONNX), SmolVLM2 (Pure-ONNX ~347 MB), or fast STT (faster-whisper tiny):
vidstd setup --model mobileclip2-s2 --smolvlm2
vidstd setup --stt
```

Even without `vidstd setup`, weights are **automatically downloaded** when you select a model in settings or run your first encode command.

### 3. Google Colab (One-Click Notebook, Zero-PyTorch)

Open [`notebooks/VIDSTD_Google_Colab.ipynb`](notebooks/VIDSTD_Google_Colab.ipynb) directly via [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ADEL-MAHMOUD10/VIDSTD/blob/main/notebooks/VIDSTD_Google_Colab.ipynb) or run in any Colab cell:

```python
!pip install -q --no-build-isolation "git+https://github.com/ADEL-MAHMOUD10/VIDSTD.git"
!vidstd setup
!vidstd vid-ref "your_video.mp4" -o "video_ref.vidstd"
!vidstd vid-inspect "video_ref.vidstd" --llm
```

*(If a Colab T4/L4/A100 GPU is attached with `onnxruntime-gpu`, `vidstd` automatically selects `CUDAExecutionProvider` with safe `CPUExecutionProvider` fallback.)*

---

## Choosing & Switching Models (Auto-Download on Configure)

```bash
# View all MobileCLIP2 tiers, SmolVLM2, local cache status, RAM/speed metrics & hardware tips:
vidstd models

# Switch active model (automatically downloads & builds prompt cache for that model):
vidstd config set --scene-model mobileclip2-s2

# Enable & automatically download SmolVLM2-500M-Video-Instruct (Pure-ONNX ~347 MB, zero PyTorch):
vidstd config set --smolvlm2 on

# Save setting without downloading immediately:
vidstd config set --scene-model mobileclip2-b --no-download

# View current configuration or reset to lightweight CPU defaults:
vidstd config show
vidstd config reset
```

---

## Everyday CLI Usage

### Videos (`vid-ref`, `vid-inspect`, `vid-encode`, `vid-decode`)

```bash
# Build lightweight AI semantic reference (<1 MB, fast on CPU) from an existing video:
# (Automatically extracts embedded or sidecar .srt/.vtt subtitles at zero AI cost)
vidstd vid-ref "video.mp4" -o "video_ref.vidstd"
# Optional generative scene/video captioning via Pure-ONNX SmolVLM2 (~347 MB, zero PyTorch; auto-downloads):
vidstd vid-ref "video.mp4" --smolvlm2 -o "video_ref.vidstd"
# Optional ultra-fast Speech-to-Text via faster-whisper (tiny int8, beam=1, PANNs-guided; skipped if no speech):
vidstd vid-ref "video.mp4" --stt -o "video_ref.vidstd"
# Combine both generative captions and speech transcript:
vidstd vid-ref "video.mp4" --smolvlm2 --stt -o "video_ref.vidstd"
# Or skip audio event tagging (PANNs MobileNetV2 + ffmpeg):
vidstd vid-ref "video.mp4" --no-audio -o "video_ref.vidstd"

# Sub-millisecond context extraction for any text-only LLM:
vidstd vid-inspect "video_ref.vidstd" --llm
vidstd vid-inspect "video_ref.vidstd" --json

# Full bit-exact lossless compression & frame/video recovery:
vidstd vid-encode "clip.mp4" -o "clip.vidstd"
vidstd vid-decode "clip.vidstd" -o "clip_restored.mkv"
vidstd vid-frame "clip.vidstd" --frame 45 -o "frame45.png"
vidstd vid-roundtrip "clip.mp4"
```

### Images (`encode`, `inspect`, `decode`, `roundtrip`)

```bash
vidstd encode "photo.jpg" -o "photo.imgstd"
vidstd inspect "photo.imgstd" --llm
vidstd decode "photo.imgstd" -o "restored.png"
vidstd roundtrip "photo.jpg"
```

### Multi-Video / Media Library Search (SQLite FTS5) & Updates

```bash
# Index a folder of .vidstd/.imgstd files incrementally and search in < 10 ms:
vidstd index "./media_refs"
vidstd search "explosion" --layer AUD_EVT --llm

# Check environment & GPU status, or update code without re-downloading weights:
vidstd doctor
vidstd update
```

*(Note: `vidstd` and `imgstd` are identical aliases.)*

---

## MCP Server Integration (Sandboxed)

Start the sandboxed MCP server (restricts file read/write tools to `IMGSTD_SANDBOX_ROOT` or current directory):

```bash
# Linux / macOS:
IMGSTD_SANDBOX_ROOT="/path/to/allowed/media" imgstd-mcp
# Windows PowerShell:
$env:IMGSTD_SANDBOX_ROOT="D:\media_workspace"; imgstd-mcp
```

Example MCP client config (`claude_desktop_config.json` / `.mcp.json`):

```json
{
  "mcpServers": {
    "imgstd-vidstd": {
      "command": "imgstd-mcp",
      "env": {
        "IMGSTD_SANDBOX_ROOT": "/path/to/allowed/media"
      }
    }
  }
}
```

Key MCP tools exposed:
- `list_available_models`, `get_settings`, `update_settings` (downloads disabled by default in MCP; pass `download_on_select=True` to opt in)
- `encode_image_to_imgstd`, `inspect_imgstd_code`, `query_region_at_point`, `recolor_imgstd_region`, `decode_imgstd_to_image`
- `encode_video_to_vidstd_tool`, `inspect_vidstd_timeline`, `query_vidstd_at_timestamp`, `extract_lossless_video_frame`, `get_vidstd_overview_tool`, `search_vidstd_timeline_tool`, `inspect_vidstd_timeframe_tool`

---

## Native Rust Acceleration (`_imgstd_rs` & `vidstd-fast`)

An optional 3-crate Cargo workspace lives under [`rust/`](rust/Cargo.toml):
- **`imgstd-core`**: Fused single-pass `YCoCg-R + H-Delta + Zstd + RFC-1924 Base85 + SHA-256`, bounded Zstd decompression (bomb defense), P-frame temporal delta codecs, Rayon YOLO-seg mask decoding, `rustfft` Log-Mel spectrogram extraction (`audio`), and `O(1)` container inspection (including `AUD_EVT` audio timeline spans).
- **`imgstd-py` (`_imgstd_rs`)**: PyO3 + NumPy native extension automatically loaded by `imgstd_project` with seamless Python/NumPy fallback when uncompiled.
- **`vidstd-cli` (`vidstd-fast`)**: Zero-Python native executable for sub-millisecond `inspect`, `vid-inspect` (with full `AUD_EVT` audio spans), `verify`, and `decode`.

```bash
# Build native CLI & run Rust unit tests
cd rust
cargo test --workspace --exclude imgstd-py
cargo build --release -p vidstd-cli

# Build PyO3 extension module (_imgstd_rs)
maturin build --release -m crates/imgstd-py/Cargo.toml --out target/wheels
```

Measured Rust vs Python Speedups (same machine):
- `1080p` Codec Encode (`YCoCg-R + H-Delta + Zstd + Base85 + SHA-256`): `694.8 ms` -> **`21.9 ms`** (**31.71x**)
- `1080p` Codec Decode + SHA-256 Verify: `920.4 ms` -> **`18.6 ms`** (**49.39x**)
- `1080p` VIDSTD P-frame Decode: `65.5 ms` -> **`5.0 ms`** (**13.07x**)
- Cold `inspect` Process (`vidstd` vs `vidstd-fast.exe`): `521.0 ms` -> **`13.8 ms`** (**37.7x**, `0.297 ms` in-process)
- Cold `vid-inspect` Process (7,252-frame `.vidstd`): `505.5 ms` -> **`14.1 ms`** (**35.7x**, `9.682 ms` in-process)

---

## Running Tests

```bash
pip install -e ".[dev]" --no-build-isolation
pytest tests/test_codec_and_security.py -v
```

---

## Additional Documentation & License

- [CLI & API Reference (English)](imgstd_project/COMMANDS_EN.md)
- [دليل الأوامر (العربية)](imgstd_project/COMMANDS.md)
- [Protocol Specification](imgstd_project/spec/protocol_spec.md)
- [AI Agent System Prompt](imgstd_project/server/AI_SYSTEM_PROMPT.md)
- [MIT License](LICENSE)
