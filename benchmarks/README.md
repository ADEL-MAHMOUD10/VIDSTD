# VIDSTD Verified Benchmarks

All numbers reported in the root [README.md](../README.md) are backed by verbatim CLI output logs stored in [`logs/`](logs/).

## Summary Table

| Platform | VIDSTD | Input Clip (`1920x1080 @ 23.976 FPS`) | Flags / Model | Scenes / I / P | Output | Total Time | Speed vs Realtime | Raw Log |
|---|---|---|---|---|---|---|---|---|
| **Google Colab Tesla T4** (Linux, `CUDA 12 pip_cu12`, 2 vCPU) | `v1.2.1` | *Interstellar* excerpt (`7,224` f, `301.3s`, H.264 `~1.9 Mbps`) | `--stt` (`mobileclip2-s0`) | `3` / `13` / `609` | `24.4 KB` | **`37.2 s`** | **`8.1x`** | [colab_t4_cuda_v1.2.1.txt](logs/colab_t4_cuda_v1.2.1.txt) |
| **Google Colab Tesla T4** (Linux, `CUDA 12 pip_cu12`, 2 vCPU) | `v1.2.1` | *Interstellar* excerpt (`7,224` f, `301.3s`, H.264 `~1.9 Mbps`) | `--smolvlm2 --stt` (`mobileclip2-s0`) | `3` / `13` / `609` | `24.9 KB` | **`40.7 s`** | **`7.4x`** | [colab_t4_cuda_v1.2.1.txt](logs/colab_t4_cuda_v1.2.1.txt) |
| **NVIDIA RTX 3070** (Windows, `CUDA 12 pip_cu12`, 12 cores) | `v1.2.0` | *Interstellar* excerpt (`7,224` f, `301.3s`, H.264 `~1.9 Mbps`) | `--smolvlm2 --stt` (`mobileclip2-s2`) | `7` / `16` / `628` | `25.4 KB` | **`65.5 s`** | **`4.6x`** | [rtx3070_cuda_v1.2.0.txt](logs/rtx3070_cuda_v1.2.0.txt) |
| **AMD Radeon iGPU Laptop** (Windows, `DirectML` + `ffmpeg-cpu noref`) | `v1.2.0` | *Dune* action montage (`7,252` f, `302.5s`, 53 cuts, 47 peaks) | default (`mobileclip2-s0`) | `53` / `56` / `651` | `61.8 KB` | **`48.7 s`** | **`6.2x`** | [amd_igpu_laptop_v1.2.0.txt](logs/amd_igpu_laptop_v1.2.0.txt) |
| **AMD Radeon iGPU Laptop** (Windows, `DirectML` + `CPU`) | `v1.2.0` | *Dune* action montage (`7,252` f, `302.5s`, 53 cuts, 47 peaks) | `--smolvlm2 --stt` (`mobileclip2-s0`) | `53` / `56` / `651` | `71.7 KB` | **`606.0 s`** | `0.5x` | [amd_igpu_laptop_v1.2.0.txt](logs/amd_igpu_laptop_v1.2.0.txt) |

## Methodology & Reproducing

- All timings above are **warm runs** (after initial weight download) measured with the built-in `vidstd vid-ref` per-stage `Timing Breakdown` timer.
- `Decode` measures main-thread wait time on the bounded `24 MB` prefetch queue (`frame_q.get()`), so slower AI passes (like CPU `SmolVLM2` on an integrated GPU) hide `ffmpeg` decode completely (`0.16s`).
- `Transcript/STT` runs concurrently in a background thread when `cpu_cores >= 4` and CUDA/ROCm is active (or when `--smolvlm2` is OFF), yielding `wait 0.00s`.
- **Reproduce on any machine:**
  ```bash
  vidstd doctor
  vidstd vid-ref "your_1080p_clip.mp4" --smolvlm2 --stt -o "ref.vidstd"
  ```
