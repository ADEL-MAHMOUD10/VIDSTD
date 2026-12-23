"""
VIDSTD Production-Grade Media I/O Module.
Implements Fast Frame Ingestion via OpenCV + `ffmpeg` subprocesses
and Lossless Audio Stream Extraction & Remuxing strictly via `ffmpeg` (zero PyAV required).
"""

import os
import sys
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from typing import List, Dict, Any, Tuple, Optional, Union
import numpy as np
import cv2

from .audio_panns import extract_encoded_audio_ffmpeg, resolve_ffmpeg_exe


DEFAULT_PROXY_MAX_DIM = 640
_HEAVY_DECODE_FOURCCS = frozenset({"hevc", "hvc1", "hev1", "av01", "vp09", "vp90"})


def compute_proxy_dimensions(width: int, height: int, max_dim: Optional[int] = DEFAULT_PROXY_MAX_DIM) -> Tuple[int, int, bool]:
    """
    Computes aspect-preserving even proxy dimensions bounded by `max_dim`.
    Returns `(proxy_w, proxy_h, is_scaled)`.
    """
    if not max_dim or max_dim <= 0 or width <= 0 or height <= 0:
        return width, height, False
    longest = max(width, height)
    if longest <= max_dim:
        return width, height, False
    scale = float(max_dim) / float(longest)
    pw = max(64, int(round(width * scale)) & ~1)
    ph = max(64, int(round(height * scale)) & ~1)
    return pw, ph, (pw != width or ph != height)


def _fourcc_to_str(fourcc_val: float) -> str:
    try:
        iv = int(fourcc_val)
        chars = [chr((iv >> (8 * i)) & 0xFF) for i in range(4)]
        return "".join(c for c in chars if c.isprintable()).strip().lower()
    except Exception:
        return ""


def _build_vf_chain(
    probe_step: int,
    proxy_w: int,
    proxy_h: int,
    need_scale: bool,
    hw_mode: Optional[str] = None,
    probe_fps: Optional[float] = None,
) -> Optional[str]:
    parts: List[str] = []
    drop_filter: Optional[str] = None
    if probe_step > 1:
        if probe_fps is not None and probe_fps > 0:
            drop_filter = f"fps={probe_fps:.6f}"
        else:
            drop_filter = f"select=not(mod(n\\,{probe_step}))"

    if hw_mode == "cuda+scale_cuda":
        # Verified fast path: scale on GPU -> hwdownload -> format=nv12 -> frame drop
        # (placing fps/select before scale_cuda adds ~5s of CUDA-frame sync overhead!)
        parts.append(f"scale_cuda=w={proxy_w}:h={proxy_h}:interp_algo=bilinear:format=nv12")
        parts.append("hwdownload")
        parts.append("format=nv12")
        if drop_filter:
            parts.append(drop_filter)
    elif hw_mode == "vaapi+scale_vaapi":
        parts.append(f"scale_vaapi=w={proxy_w}:h={proxy_h}:format=nv12")
        parts.append("hwdownload")
        parts.append("format=nv12")
        if drop_filter:
            parts.append(drop_filter)
    elif hw_mode == "d3d11va-hw":
        parts.append("hwdownload")
        parts.append("format=nv12")
        if drop_filter:
            parts.append(drop_filter)
        if need_scale:
            parts.append(f"scale={proxy_w}:{proxy_h}:flags=fast_bilinear")
    else:
        if drop_filter:
            parts.append(drop_filter)
        if need_scale:
            parts.append(f"scale={proxy_w}:{proxy_h}:flags=fast_bilinear")

    return ",".join(parts) if parts else None


def build_ffmpeg_hwaccel_candidates(
    platform_name: Optional[str] = None,
    gpu_info: Optional[Dict[str, Any]] = None,
    orig_w: int = 0,
    orig_h: int = 0,
    proxy_w: int = 0,
    proxy_h: int = 0,
    probe_step: int = 1,
    codec_fourcc: str = "",
    cpu_cores: Optional[int] = None,
    override: Optional[str] = None,
    vaapi_device_exists: Optional[bool] = None,
    src_fps: Optional[float] = None,
    skip_noref: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """
    Builds a hardware- and OS-aware ordered list of `ffmpeg` decode pipelines:
      - NVIDIA (Windows/Linux): NVDEC `cuda+scale_cuda` -> `cuda` -> CPU
      - macOS (Apple Silicon / Intel): `videotoolbox` -> CPU
      - Linux AMD/Intel (discrete or iGPU): `vaapi+scale_vaapi` -> `vaapi` -> `qsv` -> CPU
      - Windows AMD/Intel (discrete or iGPU):
          * 4K / >1080p, HEVC/AV1/VP9, or <=4-core CPU: `d3d11va` -> `dxva2` -> CPU
          * <=1080p H.264 on >4-core CPU: multi-threaded CPU (`-threads 0`) first (avoids D3D11 readback overhead)
      - CPU-only / headless / override=none: multi-threaded CPU (`-threads 0`) directly
    When `probe_step > 1` and `src_fps` is provided (default for `vid-ref`), injects `-skip_frame noref`
    with PTS-accurate `fps=<src_fps/probe_step>` so non-reference B-frames (50-70% of typical movies)
    are skipped before decoding on every GPU and CPU.
    """
    plat = (platform_name or sys.platform).lower()
    ginfo = gpu_info if gpu_info is not None else {}
    vendor = str(ginfo.get("vendor") or "").lower()
    gpu_detected = bool(ginfo.get("detected"))
    cores = int(cpu_cores if cpu_cores is not None else (os.cpu_count() or 4))
    fourcc = (codec_fourcc or "").strip().lower()
    need_scale = (proxy_w > 0 and proxy_h > 0 and (proxy_w != orig_w or proxy_h != orig_h))

    if probe_step > 1 and src_fps and src_fps > 0:
        if skip_noref is not None:
            use_noref_cpu = bool(skip_noref)
        else:
            use_noref_cpu = os.environ.get("IMGSTD_FFMPEG_SKIP_NOREF", "1").strip().lower() not in (
                "0", "false", "no", "off"
            )
        probe_fps: Optional[float] = float(src_fps) / float(probe_step)
    else:
        use_noref_cpu = False
        probe_fps = None

    if override is None:
        env_ovr = os.environ.get("IMGSTD_FFMPEG_HWACCEL", "").strip().lower()
        if env_ovr:
            override = env_ovr
        elif os.environ.get("IMGSTD_ORT_CPU_ONLY", "").strip().lower() in ("1", "true", "yes"):
            override = "none"
        else:
            override = "auto"
    else:
        override = str(override).strip().lower()

    def _mk(name: str, label: str, input_args: List[str], vf_mode: Optional[str], is_gpu: bool) -> Dict[str, Any]:
        in_args = list(input_args)
        lbl = label
        # Apply -skip_frame noref on CPU decode where it measurably skips B-frames;
        # keep GPU hardware decoders (e.g. NVDEC) clean for max sustained throughput.
        if use_noref_cpu and not is_gpu:
            in_args = ["-skip_frame", "noref"] + in_args
            lbl = f"{lbl} (noref)"
        return {
            "name": name,
            "label": lbl,
            "input_args": in_args,
            "vf": _build_vf_chain(probe_step, proxy_w, proxy_h, need_scale, hw_mode=vf_mode, probe_fps=probe_fps),
            "is_gpu": is_gpu,
        }

    cpu_cand = _mk("cpu", "ffmpeg-cpu", ["-threads", "0"], None, False)

    if override in ("none", "cpu", "off", "0", "false"):
        return [cpu_cand]

    has_vaapi_dev = (
        vaapi_device_exists
        if vaapi_device_exists is not None
        else (plat.startswith("linux") and os.path.exists("/dev/dri/renderD128"))
    )

    # Explicit user override (still safely appends cpu fallback at the end)
    if override and override != "auto":
        explicit: List[Dict[str, Any]] = []
        if override in ("cuda", "nvdec"):
            if need_scale:
                explicit.append(_mk(
                    "cuda+scale_cuda",
                    "ffmpeg-cuda (GPU NVDEC + scale_cuda)",
                    ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"],
                    "cuda+scale_cuda",
                    True,
                ))
            explicit.append(_mk("cuda", "ffmpeg-cuda (GPU NVDEC)", ["-hwaccel", "cuda"], None, True))
        elif override == "cuda-plain":
            explicit.append(_mk("cuda", "ffmpeg-cuda (GPU NVDEC)", ["-hwaccel", "cuda"], None, True))
        elif override == "d3d11va":
            explicit.append(_mk(
                "d3d11va",
                "ffmpeg-d3d11va (GPU D3D11VA)",
                ["-hwaccel", "d3d11va", "-hwaccel_output_format", "d3d11"],
                "d3d11va-hw",
                True,
            ))
            explicit.append(_mk("d3d11va-plain", "ffmpeg-d3d11va (GPU D3D11VA)", ["-hwaccel", "d3d11va"], None, True))
        elif override == "dxva2":
            explicit.append(_mk("dxva2", "ffmpeg-dxva2 (GPU DXVA2)", ["-hwaccel", "dxva2"], None, True))
        elif override == "videotoolbox":
            explicit.append(_mk("videotoolbox", "ffmpeg-videotoolbox (Apple GPU)", ["-hwaccel", "videotoolbox"], None, True))
        elif override == "vaapi":
            dev_args = ["-hwaccel", "vaapi", "-hwaccel_device", "/dev/dri/renderD128"]
            if need_scale:
                explicit.append(_mk(
                    "vaapi+scale_vaapi",
                    "ffmpeg-vaapi (GPU VAAPI + scale_vaapi)",
                    dev_args + ["-hwaccel_output_format", "vaapi"],
                    "vaapi+scale_vaapi",
                    True,
                ))
            explicit.append(_mk("vaapi", "ffmpeg-vaapi (GPU VAAPI)", dev_args, None, True))
        elif override == "qsv":
            explicit.append(_mk("qsv", "ffmpeg-qsv (Intel QuickSync)", ["-hwaccel", "qsv"], None, True))
        else:
            explicit.append(_mk(override, f"ffmpeg-{override}", ["-hwaccel", override], None, True))
        explicit.append(cpu_cand)
        return explicit

    cands: List[Dict[str, Any]] = []
    heavy_stream = (max(orig_w, orig_h) > 1920) or (fourcc in _HEAVY_DECODE_FOURCCS) or (cores <= 4)

    if plat == "darwin":
        cands.append(_mk("videotoolbox", "ffmpeg-videotoolbox (Apple GPU)", ["-hwaccel", "videotoolbox"], None, True))
        cands.append(cpu_cand)
        return cands

    if vendor == "nvidia":
        if need_scale:
            cands.append(_mk(
                "cuda+scale_cuda",
                "ffmpeg-cuda (GPU NVDEC + scale_cuda)",
                ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"],
                "cuda+scale_cuda",
                True,
            ))
        cands.append(_mk("cuda", "ffmpeg-cuda (GPU NVDEC)", ["-hwaccel", "cuda"], None, True))
        if plat == "win32" and heavy_stream:
            cands.append(_mk(
                "d3d11va",
                "ffmpeg-d3d11va (GPU D3D11VA)",
                ["-hwaccel", "d3d11va", "-hwaccel_output_format", "d3d11"],
                "d3d11va-hw",
                True,
            ))
        cands.append(cpu_cand)
        return cands

    if plat.startswith("linux"):
        if has_vaapi_dev:
            dev_args = ["-hwaccel", "vaapi", "-hwaccel_device", "/dev/dri/renderD128"]
            if need_scale:
                cands.append(_mk(
                    "vaapi+scale_vaapi",
                    "ffmpeg-vaapi (GPU VAAPI + scale_vaapi)",
                    dev_args + ["-hwaccel_output_format", "vaapi"],
                    "vaapi+scale_vaapi",
                    True,
                ))
            cands.append(_mk("vaapi", "ffmpeg-vaapi (GPU VAAPI)", dev_args, None, True))
        if vendor == "intel" or gpu_detected:
            cands.append(_mk("qsv", "ffmpeg-qsv (Intel QuickSync)", ["-hwaccel", "qsv"], None, True))
        cands.append(cpu_cand)
        return cands

    if plat == "win32":
        # On Windows AMD/Intel (discrete or iGPU), D3D11VA readback can be slower than
        # multi-threaded CPU AVX2 on <=1080p H.264, but wins on 4K/HEVC/AV1 or low-core CPUs.
        if heavy_stream:
            cands.append(_mk(
                "d3d11va",
                "ffmpeg-d3d11va (GPU D3D11VA)",
                ["-hwaccel", "d3d11va", "-hwaccel_output_format", "d3d11"],
                "d3d11va-hw",
                True,
            ))
            cands.append(_mk("d3d11va-plain", "ffmpeg-d3d11va (GPU D3D11VA)", ["-hwaccel", "d3d11va"], None, True))
            cands.append(_mk("dxva2", "ffmpeg-dxva2 (GPU DXVA2)", ["-hwaccel", "dxva2"], None, True))
        cands.append(cpu_cand)
        return cands

    cands.append(cpu_cand)
    return cands


def _probe_ffmpeg_candidate(ffmpeg_exe: str, video_path: str, cand: Dict[str, Any], timeout_sec: float = 8.0) -> bool:
    """Validates an ffmpeg hardware-decode candidate with a single 1-frame null decode."""
    cmd = [ffmpeg_exe, "-nostdin", "-v", "error"]
    cmd.extend(cand["input_args"])
    cmd.extend(["-i", video_path])
    if cand.get("vf"):
        cmd.extend(["-vf", cand["vf"]])
    cmd.extend(["-frames:v", "1", "-f", "null", "-"])
    try:
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout_sec, check=False)
        return res.returncode == 0
    except Exception:
        return False


def select_ffmpeg_decode_strategy(
    ffmpeg_exe: str,
    video_path: str,
    orig_w: int,
    orig_h: int,
    proxy_w: int,
    proxy_h: int,
    probe_step: int,
    codec_fourcc: str = "",
    src_fps: Optional[float] = None,
) -> Dict[str, Any]:
    """Selects the fastest verified `ffmpeg` decode pipeline for this host & video."""
    try:
        from .config import detect_gpu_info
        ginfo = detect_gpu_info()
    except Exception:
        ginfo = {}

    cands = build_ffmpeg_hwaccel_candidates(
        gpu_info=ginfo,
        orig_w=orig_w,
        orig_h=orig_h,
        proxy_w=proxy_w,
        proxy_h=proxy_h,
        probe_step=probe_step,
        codec_fourcc=codec_fourcc,
        src_fps=src_fps,
    )
    for cand in cands:
        if not cand.get("is_gpu"):
            return cand
        if _probe_ffmpeg_candidate(ffmpeg_exe, video_path, cand):
            return cand
    # If every hardware + noref candidate failed, try non-noref GPU/CPU candidates before giving up
    if src_fps and probe_step > 1:
        fallback_cands = build_ffmpeg_hwaccel_candidates(
            gpu_info=ginfo,
            orig_w=orig_w,
            orig_h=orig_h,
            proxy_w=proxy_w,
            proxy_h=proxy_h,
            probe_step=probe_step,
            codec_fourcc=codec_fourcc,
            src_fps=src_fps,
            skip_noref=False,
        )
        for cand in fallback_cands:
            if not cand.get("is_gpu"):
                return cand
            if _probe_ffmpeg_candidate(ffmpeg_exe, video_path, cand):
                return cand
        return fallback_cands[-1]
    return cands[-1]


class KeyframeFetcher:
    """
    Lazy full-resolution keyframe fetcher used during proxy-accelerated `vid-ref` encoding.
    Keeps one persistent `cv2.VideoCapture` handle open so fetching 5-50 scene keyframes at
    original 1080p/4K resolution takes milliseconds while P-frames stream at fast proxy size.
    """

    def __init__(self, video_path: str, fps: float, orig_w: int, orig_h: int):
        self.video_path = video_path
        self.fps = max(1.0, float(fps or 24.0))
        self.orig_w = int(orig_w)
        self.orig_h = int(orig_h)
        self._cap: Optional[cv2.VideoCapture] = None
        self._ffmpeg_exe: Optional[str] = resolve_ffmpeg_exe()

    def _ensure_cap(self) -> Optional[cv2.VideoCapture]:
        if self._cap is None and self.video_path and os.path.exists(self.video_path):
            cap = cv2.VideoCapture(self.video_path)
            if cap.isOpened():
                self._cap = cap
            else:
                cap.release()
        return self._cap

    def fetch(self, frame_idx: int, fallback: Optional[np.ndarray] = None) -> np.ndarray:
        """Returns the full-resolution RGB uint8 frame at `frame_idx`."""
        cap = self._ensure_cap()
        if cap is not None:
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(max(0, frame_idx)))
                ret, bgr = cap.read()
                if ret and bgr is not None and bgr.shape[1] == self.orig_w and bgr.shape[0] == self.orig_h:
                    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            except Exception:
                pass

        # Fallback: single-frame fast timestamp seek via ffmpeg
        if self._ffmpeg_exe and self.orig_w > 0 and self.orig_h > 0:
            ts = max(0.0, float(frame_idx) / self.fps)
            cmd = [
                self._ffmpeg_exe, "-nostdin", "-v", "error",
                "-ss", f"{ts:.4f}", "-i", self.video_path,
                "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ]
            try:
                res = subprocess.run(cmd, capture_output=True, timeout=10, check=False)
                expected = self.orig_w * self.orig_h * 3
                if res.returncode == 0 and len(res.stdout) >= expected:
                    return np.frombuffer(res.stdout[:expected], dtype=np.uint8).reshape((self.orig_h, self.orig_w, 3)).copy()
            except Exception:
                pass

        if fallback is not None:
            if self.orig_w > 0 and self.orig_h > 0 and (fallback.shape[1] != self.orig_w or fallback.shape[0] != self.orig_h):
                return cv2.resize(fallback, (self.orig_w, self.orig_h), interpolation=cv2.INTER_LINEAR)
            return fallback
        raise RuntimeError(f"Failed to fetch full-resolution keyframe {frame_idx} from {self.video_path}")

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None


class FastMediaReader:
    """
    High-throughput media reader using PyAV (FFmpeg C-API) multi-threaded decoding
    with automatic fallback to cv2.VideoCapture.
    """

    @classmethod
    def stream_video(
        cls,
        video_input: Union[str, List[np.ndarray], np.ndarray],
        target_fps: Optional[float] = None,
        max_frames: Optional[int] = None,
        extract_audio: bool = True,
        adaptive_sampling: bool = False,
        proxy_max_dim: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Streams video frames one-by-one with O(1) constant memory consumption.
        Never accumulates raw uncompressed video frames into a giant list.
        """
        if isinstance(video_input, (list, np.ndarray)):
            if isinstance(video_input, np.ndarray):
                if video_input.ndim == 4:
                    frames_list = [f for f in video_input]
                else:
                    frames_list = [video_input]
            else:
                frames_list = list(video_input)
            fps = float(target_fps) if target_fps else 24.0
            w = frames_list[0].shape[1] if frames_list else 0
            h = frames_list[0].shape[0] if frames_list else 0
            c = frames_list[0].shape[2] if frames_list and frames_list[0].ndim == 3 else 1

            def in_memory_gen():
                for idx, f in enumerate(frames_list):
                    if max_frames and idx >= max_frames:
                        break
                    yield idx, f, (idx == 0)

            return {
                "fps": fps,
                "width": w,
                "height": h,
                "channels": c,
                "estimated_frames": len(frames_list),
                "has_audio": False,
                "audio_bytes": None,
                "audio_format": None,
                "generator": in_memory_gen,
                "backend": "in_memory",
                "is_proxy_stream": False,
                "proxy_width": w,
                "proxy_height": h,
            }

        if not isinstance(video_input, str) or not os.path.exists(video_input):
            raise FileNotFoundError(f"Video file not found: {video_input}")

        return cls._stream_with_cv2_and_ffmpeg(
            video_input,
            target_fps=target_fps,
            max_frames=max_frames,
            extract_audio=extract_audio,
            adaptive_sampling=adaptive_sampling,
            proxy_max_dim=proxy_max_dim,
        )

    @classmethod
    def read_video(
        cls,
        video_input: Union[str, List[np.ndarray], np.ndarray],
        target_fps: Optional[float] = None,
        max_frames: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Reads video frames into RGB uint8 NumPy arrays, extracting hardware keyframe
        hints and lossless audio packets when available.
        """
        stream_info = cls.stream_video(video_input, target_fps=target_fps, max_frames=max_frames)
        frames: List[np.ndarray] = []
        keyframe_hints: List[bool] = []
        for idx, f, is_key in stream_info["generator"]():
            frames.append(f)
            keyframe_hints.append(is_key)

        return {
            "frames": frames,
            "fps": stream_info["fps"],
            "width": stream_info["width"],
            "height": stream_info["height"],
            "channels": stream_info["channels"],
            "keyframe_hints": keyframe_hints,
            "has_audio": stream_info["has_audio"],
            "audio_bytes": stream_info["audio_bytes"],
            "audio_format": stream_info["audio_format"],
            "backend": stream_info["backend"]
        }

    @classmethod
    def _stream_with_cv2_and_ffmpeg(
        cls,
        video_path: str,
        target_fps: Optional[float] = None,
        max_frames: Optional[int] = None,
        extract_audio: bool = True,
        adaptive_sampling: bool = False,
        proxy_max_dim: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Streams video frames with hardware-accelerated `ffmpeg` decoding (NVDEC CUDA,
        VideoToolbox, VAAPI, QSV, D3D11VA/DXVA2, or multi-threaded CPU) for sampled
        `vid-ref` runs, with automatic seamless fallback to `cv2.VideoCapture`.
        Lossless (`sample_step == 1`) stays bit-exact full-resolution.
        """
        cap = cv2.VideoCapture(video_path)
        fps_val = cap.get(cv2.CAP_PROP_FPS)
        fps = float(fps_val) if fps_val and fps_val > 0 else (target_fps or 24.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        codec_fourcc = _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))
        opened = cap.isOpened() and w > 0 and h > 0
        cap.release()
        sample_step = max(1, int(round(fps / target_fps))) if (target_fps and 0 < target_fps < fps) else 1
        use_adaptive = bool(adaptive_sampling) and sample_step > 1
        probe_step = max(1, sample_step // 3) if use_adaptive else sample_step

        has_audio = False
        audio_bytes = None
        audio_format = None
        if extract_audio:
            has_audio, audio_bytes, audio_format = extract_encoded_audio_ffmpeg(video_path)

        def _make_cv2_generator(target_w: int, target_h: int, do_resize: bool):
            def cv2_generator():
                vcap = cv2.VideoCapture(video_path)
                raw_idx = 0
                yielded = 0
                max_static_gap = max(sample_step * 2, int(round(fps * 2.0)))
                last_emit_idx = -1
                last_emit_thumb: Optional[np.ndarray] = None
                try:
                    while vcap.isOpened():
                        is_tick = (raw_idx == 0) or (raw_idx % sample_step == 0)
                        is_probe = use_adaptive and (raw_idx % probe_step == 0)
                        if not is_tick and not is_probe:
                            if not vcap.grab():
                                break
                            raw_idx += 1
                            continue
                        ret, bgr = vcap.read()
                        if not ret:
                            break
                        if use_adaptive and raw_idx != 0 and last_emit_thumb is not None:
                            gray_thumb = cv2.resize(bgr, (64, 36), interpolation=cv2.INTER_NEAREST)
                            if gray_thumb.ndim == 3:
                                gray_thumb = cv2.cvtColor(gray_thumb, cv2.COLOR_BGR2GRAY)
                            diff = float(np.mean(np.abs(gray_thumb.astype(np.int16) - last_emit_thumb.astype(np.int16))))
                            if is_tick:
                                if diff < 1.5 and (raw_idx - last_emit_idx) < max_static_gap:
                                    raw_idx += 1
                                    continue
                            else:
                                # Intermediate probe: only emit immediately on sharp cut / flash / slide change
                                if diff < 28.0:
                                    raw_idx += 1
                                    continue
                            last_emit_thumb = gray_thumb
                        elif use_adaptive:
                            gray_thumb = cv2.resize(bgr, (64, 36), interpolation=cv2.INTER_NEAREST)
                            if gray_thumb.ndim == 3:
                                gray_thumb = cv2.cvtColor(gray_thumb, cv2.COLOR_BGR2GRAY)
                            last_emit_thumb = gray_thumb

                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        if do_resize and (rgb.shape[1] != target_w or rgb.shape[0] != target_h):
                            rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                        last_emit_idx = raw_idx
                        yield raw_idx, rgb, (raw_idx == 0)
                        raw_idx += 1
                        yielded += 1
                        if max_frames and yielded >= max_frames:
                            break
                finally:
                    vcap.release()
            return cv2_generator

        ffmpeg_exe = resolve_ffmpeg_exe()
        use_ffmpeg_fast_path = bool(
            ffmpeg_exe and w > 0 and h > 0 and (sample_step > 1 or not opened)
        )

        if use_ffmpeg_fast_path:
            proxy_w, proxy_h, is_proxy = (
                compute_proxy_dimensions(w, h, proxy_max_dim)
                if (sample_step > 1 and proxy_max_dim)
                else (w, h, False)
            )
            strategy = select_ffmpeg_decode_strategy(
                ffmpeg_exe=ffmpeg_exe,
                video_path=video_path,
                orig_w=w,
                orig_h=h,
                proxy_w=proxy_w,
                proxy_h=proxy_h,
                probe_step=probe_step,
                codec_fourcc=codec_fourcc,
                src_fps=fps,
            )
            backend_label = strategy["label"]
            if is_proxy:
                backend_label = f"{backend_label} [{proxy_w}x{proxy_h} proxy + {w}x{h} keyframes]"

            cv2_fallback = _make_cv2_generator(proxy_w, proxy_h, is_proxy) if opened else None

            def ffmpeg_hw_generator():
                use_nv12 = (
                    (proxy_w % 2 == 0)
                    and (proxy_h % 2 == 0)
                    and hasattr(cv2, "COLOR_YUV2RGB_NV12")
                )
                pix_fmt = "nv12" if use_nv12 else "rgb24"
                cmd = [ffmpeg_exe, "-nostdin", "-v", "error", "-an", "-sn", "-dn"]
                cmd.extend(strategy["input_args"])
                cmd.extend(["-i", video_path])
                if strategy.get("vf"):
                    cmd.extend(["-vf", strategy["vf"]])
                cmd.extend(["-vsync", "0", "-f", "rawvideo", "-pix_fmt", pix_fmt, "pipe:1"])

                frame_bytes = (proxy_w * proxy_h * 3) // 2 if use_nv12 else (proxy_w * proxy_h * 3)
                buf_sz = max(frame_bytes * 4, 2 * 1024 * 1024)
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=buf_sz)
                max_static_gap = max(sample_step * 2, int(round(fps * 2.0)))

                def _decode_raw_to_kept(raw_buf: bytes, raw_idx: int, state: Dict[str, Any]) -> Optional[np.ndarray]:
                    is_tick = (raw_idx == 0) or ((raw_idx - state["last_tick_idx"]) >= sample_step)
                    if is_tick:
                        state["last_tick_idx"] = raw_idx

                    if use_nv12:
                        nv12 = np.frombuffer(raw_buf, dtype=np.uint8).reshape((proxy_h * 3 // 2, proxy_w))
                        if use_adaptive:
                            # Y luma plane is already grayscale — zero NV12->RGB conversion on skipped frames!
                            gray_thumb = cv2.resize(nv12[:proxy_h, :], (64, 36), interpolation=cv2.INTER_NEAREST)
                            last_th = state["last_emit_thumb"]
                            if raw_idx != 0 and last_th is not None:
                                diff = float(np.mean(np.abs(gray_thumb.astype(np.int16) - last_th.astype(np.int16))))
                                if is_tick:
                                    if diff < 1.5 and (raw_idx - state["last_emit_idx"]) < max_static_gap:
                                        return None
                                else:
                                    if diff < 28.0:
                                        return None
                            state["last_emit_thumb"] = gray_thumb
                        rgb = cv2.cvtColor(nv12, cv2.COLOR_YUV2RGB_NV12)
                    else:
                        rgb_view = np.frombuffer(raw_buf, dtype=np.uint8).reshape((proxy_h, proxy_w, 3))
                        if use_adaptive:
                            gray_thumb = cv2.resize(rgb_view, (64, 36), interpolation=cv2.INTER_NEAREST)
                            if gray_thumb.ndim == 3:
                                gray_thumb = cv2.cvtColor(gray_thumb, cv2.COLOR_RGB2GRAY)
                            last_th = state["last_emit_thumb"]
                            if raw_idx != 0 and last_th is not None:
                                diff = float(np.mean(np.abs(gray_thumb.astype(np.int16) - last_th.astype(np.int16))))
                                if is_tick:
                                    if diff < 1.5 and (raw_idx - state["last_emit_idx"]) < max_static_gap:
                                        return None
                                else:
                                    if diff < 28.0:
                                        return None
                            state["last_emit_thumb"] = gray_thumb
                        rgb = rgb_view.copy()

                    state["last_emit_idx"] = raw_idx
                    return rgb

                use_prefetch = os.environ.get("IMGSTD_NO_PARALLEL", "").strip().lower() not in ("1", "true", "yes")
                yielded = 0

                if not use_prefetch:
                    state: Dict[str, Any] = {
                        "last_tick_idx": -sample_step,
                        "last_emit_idx": -1,
                        "last_emit_thumb": None,
                    }
                    frame_pos = 0
                    try:
                        while proc.stdout is not None:
                            buf = proc.stdout.read(frame_bytes)
                            if len(buf) < frame_bytes:
                                break
                            raw_idx = frame_pos * probe_step
                            frame_pos += 1
                            rgb = _decode_raw_to_kept(buf, raw_idx, state)
                            if rgb is None:
                                continue
                            yield raw_idx, rgb, (raw_idx == 0)
                            yielded += 1
                            if max_frames and yielded >= max_frames:
                                break
                    finally:
                        if proc.stdout:
                            try:
                                proc.stdout.close()
                            except Exception:
                                pass
                        if proc.poll() is None:
                            try:
                                proc.terminate()
                                proc.wait(timeout=5)
                            except Exception:
                                try:
                                    proc.kill()
                                except Exception:
                                    pass
                else:
                    # Bounded RAM prefetch queue (~24 MB cap): keeps ffmpeg decoding in parallel
                    # while Python runs Vision(I) / SmolVLM2 on keyframes & scenes without stalling on OS pipes.
                    max_queue_bytes = 24 * 1024 * 1024
                    est_rgb_bytes = max(1, proxy_w * proxy_h * 3)
                    prefetch_slots = max(4, min(32, max_queue_bytes // est_rgb_bytes))
                    frame_q: "queue.Queue[Optional[Tuple[int, np.ndarray]]]" = queue.Queue(maxsize=prefetch_slots)
                    stop_ev = threading.Event()

                    def _reader_worker():
                        state: Dict[str, Any] = {
                            "last_tick_idx": -sample_step,
                            "last_emit_idx": -1,
                            "last_emit_thumb": None,
                        }
                        frame_pos = 0
                        try:
                            while not stop_ev.is_set() and proc.stdout is not None:
                                buf = proc.stdout.read(frame_bytes)
                                if len(buf) < frame_bytes:
                                    break
                                raw_idx = frame_pos * probe_step
                                frame_pos += 1
                                rgb = _decode_raw_to_kept(buf, raw_idx, state)
                                if rgb is None:
                                    continue
                                while not stop_ev.is_set():
                                    try:
                                        frame_q.put((raw_idx, rgb), timeout=0.1)
                                        break
                                    except queue.Full:
                                        continue
                        except Exception:
                            pass
                        finally:
                            try:
                                frame_q.put(None, timeout=0.5)
                            except Exception:
                                pass

                    reader_thread = threading.Thread(
                        target=_reader_worker, name="vidstd-ffmpeg-prefetch", daemon=True
                    )
                    reader_thread.start()
                    try:
                        while True:
                            item = frame_q.get()
                            if item is None:
                                break
                            raw_idx, rgb = item
                            yield raw_idx, rgb, (raw_idx == 0)
                            yielded += 1
                            if max_frames and yielded >= max_frames:
                                break
                    finally:
                        stop_ev.set()
                        if proc.poll() is None:
                            try:
                                proc.terminate()
                            except Exception:
                                pass
                        # Drain queue so reader thread cannot block on put()
                        while reader_thread.is_alive():
                            try:
                                frame_q.get_nowait()
                            except queue.Empty:
                                reader_thread.join(timeout=0.05)
                        if proc.stdout:
                            try:
                                proc.stdout.close()
                            except Exception:
                                pass
                        if proc.poll() is None:
                            try:
                                proc.wait(timeout=3)
                            except Exception:
                                try:
                                    proc.kill()
                                except Exception:
                                    pass

                if yielded == 0 and cv2_fallback is not None:
                    yield from cv2_fallback()

            return {
                "fps": fps,
                "width": w,
                "height": h,
                "channels": 3,
                "estimated_frames": total_est,
                "sample_step": sample_step,
                "adaptive_sampling": use_adaptive,
                "has_audio": has_audio,
                "audio_bytes": audio_bytes,
                "audio_format": audio_format,
                "generator": ffmpeg_hw_generator,
                "backend": backend_label,
                "is_proxy_stream": is_proxy,
                "proxy_width": proxy_w,
                "proxy_height": proxy_h,
            }

        if opened:
            return {
                "fps": fps,
                "width": w,
                "height": h,
                "channels": 3,
                "estimated_frames": total_est,
                "sample_step": sample_step,
                "adaptive_sampling": use_adaptive,
                "has_audio": has_audio,
                "audio_bytes": audio_bytes,
                "audio_format": audio_format,
                "generator": _make_cv2_generator(w, h, False),
                "backend": "cv2+ffmpeg",
                "is_proxy_stream": False,
                "proxy_width": w,
                "proxy_height": h,
            }

        raise RuntimeError(f"Could not open video {video_path} with OpenCV and ffmpeg was not found.")


class FastMediaStreamWriter:
    """
    O(1) constant-memory streaming video writer.
    Encodes and writes frames incrementally via PyAV (with lossless audio remux)
    or OpenCV VideoWriter without buffering the full video in RAM.
    """

    def __init__(
        self,
        output_path: str,
        width: int,
        height: int,
        channels: int,
        fps: float,
        audio_bytes: Optional[bytes] = None,
        audio_format: Optional[str] = None
    ):
        self.output_path = output_path
        self.width = width
        self.height = height
        self.channels = channels
        self.fps = fps
        self.audio_bytes = audio_bytes
        self.audio_format = audio_format
        self._cv_writer = None
        self.is_container_lossless = False

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self._cv_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    def write_frame(self, arr: np.ndarray):
        """Encodes and writes a single RGB/Grayscale uint8 frame."""
        if self._cv_writer is not None:
            if self.channels == 3:
                self._cv_writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
            elif self.channels == 4:
                self._cv_writer.write(cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR))
            else:
                self._cv_writer.write(arr)

    def close(self):
        """Flushes video writer and remuxes audio via `ffmpeg` if audio bytes are present."""
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None

        if self.audio_bytes and self.audio_format and os.path.exists(self.output_path):
            ffmpeg_exe = resolve_ffmpeg_exe()
            if ffmpeg_exe:
                tmp_aud = None
                tmp_out = f"{self.output_path}.mux.mp4"
                try:
                    fd, tmp_aud = tempfile.mkstemp(suffix=f".{self.audio_format}")
                    os.close(fd)
                    with open(tmp_aud, "wb") as af:
                        af.write(self.audio_bytes)
                    cmd = [
                        ffmpeg_exe, "-nostdin", "-v", "error", "-y",
                        "-i", self.output_path, "-i", tmp_aud,
                        "-c:v", "copy", "-c:a", "aac", "-shortest", tmp_out,
                    ]
                    res = subprocess.run(cmd, capture_output=True, check=False)
                    if res.returncode == 0 and os.path.exists(tmp_out) and os.path.getsize(tmp_out) > 0:
                        os.replace(tmp_out, self.output_path)
                except Exception:
                    pass
                finally:
                    for p in (tmp_aud, tmp_out):
                        if p and os.path.exists(p):
                            try:
                                os.remove(p)
                            except Exception:
                                pass


class FastMediaWriter:
    """
    High-throughput media writer with lossless audio remuxing support via PyAV,
    with fallback to OpenCV VideoWriter.
    """

    @classmethod
    def write_video(
        cls,
        output_path: str,
        frames: List[np.ndarray],
        fps: float,
        audio_bytes: Optional[bytes] = None,
        audio_format: Optional[str] = None
    ):
        """
        Writes video frames to disk. If audio_bytes is provided and PyAV is available,
        remuxes the audio stream losslessly.
        """
        if not frames:
            return

        h, w = frames[0].shape[:2]
        c = frames[0].shape[2] if frames[0].ndim == 3 else 1
        stream_writer = FastMediaStreamWriter(
            output_path=output_path,
            width=w,
            height=h,
            channels=c,
            fps=fps,
            audio_bytes=audio_bytes,
            audio_format=audio_format
        )
        try:
            for arr in frames:
                stream_writer.write_frame(arr)
        finally:
            stream_writer.close()
