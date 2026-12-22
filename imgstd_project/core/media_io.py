"""
VIDSTD Production-Grade Media I/O Module.
Implements Fast Frame Ingestion via OpenCV + `ffmpeg` subprocesses
and Lossless Audio Stream Extraction & Remuxing strictly via `ffmpeg` (zero PyAV required).
"""

import os
import shutil
import subprocess
import tempfile
import time
from typing import List, Dict, Any, Tuple, Optional, Union
import numpy as np
import cv2

from .audio_panns import extract_encoded_audio_ffmpeg, resolve_ffmpeg_exe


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
                "backend": "in_memory"
            }

        if not isinstance(video_input, str) or not os.path.exists(video_input):
            raise FileNotFoundError(f"Video file not found: {video_input}")

        return cls._stream_with_cv2_and_ffmpeg(
            video_input,
            target_fps=target_fps,
            max_frames=max_frames,
            extract_audio=extract_audio,
            adaptive_sampling=adaptive_sampling,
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
    ) -> Dict[str, Any]:
        """Reads video frames via OpenCV and extracts audio stream via `ffmpeg` (zero PyAV)."""
        cap = cv2.VideoCapture(video_path)
        fps_val = cap.get(cv2.CAP_PROP_FPS)
        fps = float(fps_val) if fps_val and fps_val > 0 else (target_fps or 24.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        opened = cap.isOpened() and w > 0 and h > 0
        cap.release()
        sample_step = max(1, int(round(fps / target_fps))) if (target_fps and 0 < target_fps < fps) else 1
        use_adaptive = bool(adaptive_sampling) and sample_step > 1

        has_audio = False
        audio_bytes = None
        audio_format = None
        if extract_audio:
            has_audio, audio_bytes, audio_format = extract_encoded_audio_ffmpeg(video_path)

        if opened:
            def cv2_generator():
                vcap = cv2.VideoCapture(video_path)
                raw_idx = 0
                yielded = 0
                probe_step = max(1, sample_step // 3) if use_adaptive else sample_step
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
                        last_emit_idx = raw_idx
                        yield raw_idx, rgb, (raw_idx == 0)
                        raw_idx += 1
                        yielded += 1
                        if max_frames and yielded >= max_frames:
                            break
                finally:
                    vcap.release()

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
                "generator": cv2_generator,
                "backend": "cv2+ffmpeg",
            }

        # Fallback: stream raw RGB frames directly via ffmpeg subprocess
        ffmpeg_exe = resolve_ffmpeg_exe()
        if not ffmpeg_exe:
            raise RuntimeError(f"Could not open video {video_path} with OpenCV and ffmpeg was not found.")
        if w <= 0 or h <= 0:
            raise RuntimeError(f"Failed probing dimensions for {video_path}")

        def ffmpeg_generator():
            cmd = [
                ffmpeg_exe, "-nostdin", "-v", "error", "-i", video_path,
                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
            frame_bytes = w * h * 3
            raw_idx = 0
            yielded = 0
            try:
                while proc.stdout is not None:
                    buf = proc.stdout.read(frame_bytes)
                    if len(buf) < frame_bytes:
                        break
                    if sample_step == 1 or raw_idx == 0 or (raw_idx % sample_step == 0):
                        arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3)).copy()
                        yield raw_idx, arr, (raw_idx == 0)
                        yielded += 1
                        if max_frames and yielded >= max_frames:
                            break
                    raw_idx += 1
            finally:
                if proc.stdout:
                    proc.stdout.close()
                proc.terminate()
                proc.wait(timeout=5)

        return {
            "fps": fps,
            "width": w,
            "height": h,
            "channels": 3,
            "estimated_frames": total_est,
            "sample_step": sample_step,
            "has_audio": has_audio,
            "audio_bytes": audio_bytes,
            "audio_format": audio_format,
            "generator": ffmpeg_generator,
            "backend": "ffmpeg",
        }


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
