"""
VIDSTD Lossless AI-Native Video Codec — V01.
Implements Temporal GOP Deltas, Scene-Cut Detection, Random-Access Frame Seeking (O(1)),
and 100.000% Bit-Exact Video Reconstruction (MSE = 0.0, SHA-256 verified).
"""

import os
import sys
import math
import time
import shutil
import hashlib
import logging
from typing import List, Dict, Any, Tuple, Optional, Union
import numpy as np
import cv2
import zstandard as zstd

from .encoder import encode_image, IMGSTDEncoder
from .decoder import decode_imgstd, _validate_dimensions
from .inspector import inspect_imgstd

logger = logging.getLogger("imgstd.video")
from .verifier import IntegrityVerifier
from .fast_b85 import b85encode, b85decode
from .video_tracker import SceneCutDetector, TemporalObjectTracker
from .media_io import (
    FastMediaReader,
    FastMediaWriter,
    FastMediaStreamWriter,
    KeyframeFetcher,
    DEFAULT_PROXY_MAX_DIM,
)
from .ego_motion import CameraEgoMotionTracker
from .vlm_captioner import get_vlm_captioner, SmolVLM2Captioner
from .scene_clip import get_mobileclip_analyzer


MAX_TIMELINE_BYTES = 64 * 1024 * 1024     # 64 MB ceiling for [TIMELINE_INDEX]
MAX_GOP_TABLE_BYTES = 64 * 1024 * 1024    # 64 MB ceiling for [GOP_OFFSET_TABLE]
MAX_GOP_BLOCK_BYTES = 256 * 1024 * 1024   # 256 MB ceiling for any single [GOP:...] block
MAX_AUD_BYTES = 512 * 1024 * 1024         # 512 MB ceiling for embedded [AUD] block


def validate_vidstd_header(hdr: Dict[str, Any], stream_size: Optional[int] = None) -> None:
    """
    Centralized strict validator for parsed `[VID_HDR]` metadata before any seek/read/decode.
    Prevents negative seeks, OOB slicing, memory-exhaustion lengths, invalid FPS/dimensions,
    and overlapping container sections on untrusted `.vidstd` inputs.
    """
    _validate_dimensions(int(hdr.get("W", 0)), int(hdr.get("H", 0)), int(hdr.get("C", 0)))

    fps = float(hdr.get("FPS", 0.0))
    if not math.isfinite(fps) or fps <= 0.0 or fps > 1000.0:
        raise ValueError(f"Invalid VIDSTD FPS in [VID_HDR]: {fps}")

    total_frames = int(hdr.get("TOTAL_FRAMES", -1))
    gop_size = int(hdr.get("GOP_SIZE", 0))
    total_gops = int(hdr.get("TOTAL_GOPS", -1))
    scene_count = int(hdr.get("SCENE_COUNT", -1))
    if total_frames < 0:
        raise ValueError(f"Invalid VIDSTD TOTAL_FRAMES: {total_frames}")
    if gop_size < 1:
        raise ValueError(f"Invalid VIDSTD GOP_SIZE: {gop_size}")
    if total_gops < 0 or scene_count < 0:
        raise ValueError(f"Invalid VIDSTD counts: TOTAL_GOPS={total_gops}, SCENE_COUNT={scene_count}")

    sections = [
        ("TIMELINE", int(hdr.get("TIMELINE_OFFSET", -1)), int(hdr.get("TIMELINE_LEN", -1)), MAX_TIMELINE_BYTES),
        ("GOP_TABLE", int(hdr.get("GOP_TABLE_OFFSET", -1)), int(hdr.get("GOP_TABLE_LEN", -1)), MAX_GOP_TABLE_BYTES),
        ("AUD", int(hdr.get("AUD_OFFSET", 0)), int(hdr.get("AUD_LEN", 0)), MAX_AUD_BYTES),
    ]
    active_spans: List[Tuple[int, int, str]] = []
    for name, off, ln, max_ln in sections:
        if off < 0 or ln < 0:
            raise ValueError(f"Invalid negative section bounds for {name}: offset={off}, len={ln}.")
        if ln > max_ln:
            raise ValueError(f"VIDSTD {name} section length {ln} exceeds safety ceiling ({max_ln} bytes).")
        if ln == 0 and off == 0:
            continue
        if stream_size is not None:
            if off > stream_size or ln > (stream_size - off):
                raise ValueError(
                    f"VIDSTD {name} section (offset={off}, len={ln}) exceeds stream size ({stream_size} bytes)."
                )
        if ln > 0:
            active_spans.append((off, off + ln, name))

    active_spans.sort(key=lambda item: item[0])
    for i in range(1, len(active_spans)):
        prev_start, prev_end, prev_name = active_spans[i - 1]
        cur_start, _, cur_name = active_spans[i]
        if cur_start < prev_end:
            raise ValueError(
                f"Overlapping VIDSTD sections: {prev_name} [{prev_start},{prev_end}) overlaps {cur_name} at {cur_start}."
            )


class VideoEncoder:
    """
    VIDSTD::V01 High-Throughput Video Encoder.
    Compresses video streams into GOPs with I-Frames (IMGSTD::V04),
    S-Frames (Skip / Zero-byte identicals), and P-Frames (temporal modulo-256 deltas).
    """

    MAGIC_PREFIX = "VIDSTD::V01"

    def __init__(
        self,
        gop_size: int = 24,
        cut_threshold: float = 38.0,
        max_frames: Optional[int] = None,
        semantic_only: bool = False,
        sample_fps: Optional[float] = None,
        scene_model: Optional[str] = None,
        enable_smolvlm2: Optional[bool] = None,
        enable_audio: bool = True,
        adaptive_sampling: bool = True,
        enable_stt: bool = False,
        stt_model: str = "tiny",
        stt_lang: Optional[str] = None,
        extract_subtitles: bool = True,
        auto_install_stt: bool = False,
    ):
        from .config import load_settings, normalize_scene_model_name
        cfg = load_settings()
        self.gop_size = max(1, gop_size)
        self.cut_threshold = cut_threshold
        self.semantic_only = semantic_only
        self.enable_audio = bool(enable_audio)
        self.adaptive_sampling = bool(adaptive_sampling)
        self.enable_stt = bool(enable_stt)
        self.stt_model = str(stt_model or "tiny").strip().lower()
        self.stt_lang = stt_lang
        self.extract_subtitles = bool(extract_subtitles)
        self.auto_install_stt = bool(auto_install_stt)
        default_fps = float(cfg.get("sample_fps", 2.0))
        self.sample_fps = (sample_fps if sample_fps is not None else default_fps) if semantic_only else sample_fps
        min_sc = max(2, int(round(self.sample_fps))) if (semantic_only and self.sample_fps) else 24
        self.cut_detector = SceneCutDetector(cut_threshold=cut_threshold, min_scene_len=min_sc)
        self.max_frames = max_frames
        self.scene_model = normalize_scene_model_name(scene_model or cfg.get("scene_model", "mobileclip2-s0"))
        self.enable_smolvlm2 = bool(enable_smolvlm2) if enable_smolvlm2 is not None else bool(cfg.get("enable_smolvlm2", False))
        self._cctx = zstd.ZstdCompressor(level=1, threads=-1)
        self._v04_encoder = IMGSTDEncoder(
            version="V04", compression_level=1,
            scene_model=self.scene_model, enable_smolvlm2=False
        )
        self._v02_encoder = IMGSTDEncoder(version="V02", compression_level=1)

    def _prepare_frame_stream(self, video_input: Union[str, List[np.ndarray], np.ndarray]) -> Dict[str, Any]:
        """Loads video stream via hardware-accelerated ffmpeg / OpenCV with O(1) constant memory."""
        proxy_dim: Optional[int] = None
        if self.semantic_only:
            env_proxy = os.environ.get("IMGSTD_PROXY_MAX_DIM", "").strip()
            if env_proxy:
                try:
                    val = int(env_proxy)
                    proxy_dim = val if val > 0 else None
                except ValueError:
                    proxy_dim = DEFAULT_PROXY_MAX_DIM
            else:
                proxy_dim = DEFAULT_PROXY_MAX_DIM
        return FastMediaReader.stream_video(
            video_input,
            target_fps=self.sample_fps if self.semantic_only else None,
            max_frames=self.max_frames,
            extract_audio=not self.semantic_only,
            adaptive_sampling=(self.semantic_only and self.adaptive_sampling),
            proxy_max_dim=proxy_dim,
        )

    def _close_gop(
        self,
        gop_records: List[Dict[str, Any]],
        gop_idx: int,
        start_f: int,
        end_f: int,
        scene_num: int,
        frame_lines: List[str],
        tmp_gop_file: Optional[Any]
    ):
        """Closes a GOP block, hashing it and either streaming it to disk or keeping it in memory."""
        gop_text = self._format_gop_block(gop_idx, frame_lines)
        gop_bytes = gop_text.encode("utf-8")
        gop_sha = hashlib.sha256(gop_bytes).hexdigest()
        record: Dict[str, Any] = {
            "gop_idx": gop_idx,
            "start_f": start_f,
            "end_f": end_f,
            "scene_num": scene_num,
            "sha256": gop_sha,
            "byte_len": len(gop_bytes),
        }
        if tmp_gop_file is not None:
            tmp_gop_file.write(gop_bytes)
            tmp_gop_file.write(b"\n")
        else:
            record["block_text"] = gop_text
        gop_records.append(record)

    def encode(
        self,
        video_input: Union[str, List[np.ndarray], np.ndarray],
        output_path: Optional[str] = None
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Encodes an entire video sequence into a VIDSTD::V01 stream with O(1) memory consumption
        for both input frame reading and output GOP disk streaming.
        """
        t_start = time.perf_counter()
        media_info = self._prepare_frame_stream(video_input)
        fps = media_info["fps"]
        has_audio = media_info.get("has_audio", False)
        audio_bytes = media_info.get("audio_bytes")
        audio_format = media_info.get("audio_format", "adts")

        w = media_info.get("width", 0)
        h = media_info.get("height", 0)
        c = media_info.get("channels", 3)

        tracker = TemporalObjectTracker(fps=fps)
        tracker.start_new_scene(0, context="Opening scene")
        cam_tracker = CameraEgoMotionTracker(fps=fps)

        gop_records: List[Dict[str, Any]] = []

        curr_gop_idx = 0
        curr_gop_start_f = 0
        curr_gop_frames: List[str] = []

        prev_frame: Optional[np.ndarray] = None
        pred_buf: Optional[np.ndarray] = None
        prev_hash = ""
        frames_in_curr_gop = 0
        current_scene_num = 1

        i_frame_count = 0
        p_frame_count = 0
        s_frame_count = 0
        total_frames = 0
        sampled_count = 0
        last_f_idx = -1

        stream_hasher = hashlib.sha256()
        total_est = media_info.get("estimated_frames", 0)
        est_str = f" / {total_est}" if total_est > 0 else ""
        mode_tag = f" | Mode: SEMANTIC_REF (~{self.sample_fps} FPS)" if self.semantic_only else ""

        t_audio_ms = 0.0
        t_smolvlm2_ms = 0.0
        t_transcript_ms = 0.0
        t_transcript_wait_ms = 0.0
        t_transcript_parallel = False
        t_decode_ms = 0.0
        t_kf_fetch_ms = 0.0
        t_vision_ms = 0.0
        t_track_ms = 0.0
        pre_audio: Optional[Dict[str, Any]] = None
        audio_peak_times: List[float] = []
        audio_peak_ptr = 0
        if self.enable_audio and isinstance(video_input, str) and os.path.exists(video_input):
            try:
                from .audio_panns import analyze_audio_track
                _ta0 = time.perf_counter()
                pre_audio = analyze_audio_track(video_input)
                t_audio_ms += (time.perf_counter() - _ta0) * 1000.0
                if pre_audio.get("has_audio"):
                    audio_peak_times = list(pre_audio.get("peak_times", []))
                    audio_display = f"True (PANNs-ONNX, {len(audio_peak_times)} peaks)"
                else:
                    audio_display = "False (No Audio Track)"
            except Exception as exc:
                logger.warning("Pre-pass PANNs audio analysis failed (%s).", exc)
                audio_display = str(has_audio)
        elif not self.enable_audio:
            audio_display = "OFF (--no-audio)"
        else:
            audio_display = str(has_audio)

        from .config import get_active_ort_provider
        ort_ep = get_active_ort_provider()
        decode_backend = str(media_info.get("backend") or "cv2+ffmpeg")
        print(
            f"[*] Stream initialized: {w}x{h} @ {fps:.3f} FPS | Audio: {audio_display} "
            f"| Decode: {decode_backend} | ORT: {ort_ep}{mode_tag}",
            flush=True,
        )

        keyframe_fetcher: Optional[KeyframeFetcher] = None
        if (
            self.semantic_only
            and media_info.get("is_proxy_stream")
            and isinstance(video_input, str)
            and os.path.exists(video_input)
        ):
            keyframe_fetcher = KeyframeFetcher(video_input, fps=fps, orig_w=w, orig_h=h)

        # Launch subtitle / STT extraction in a background worker thread once `pre_audio` is ready
        # so it overlaps completely with video Decode / Vision / SmolVLM2 (safe across all devices).
        stt_executor = None
        stt_future = None
        want_transcript = bool(
            isinstance(video_input, str)
            and os.path.exists(video_input)
            and (self.extract_subtitles or self.enable_stt)
        )
        has_fast_discrete_gpu = ort_ep in ("CUDAExecutionProvider", "ROCMExecutionProvider")
        if want_transcript:
            no_par = os.environ.get("IMGSTD_NO_PARALLEL", "").strip().lower() in ("1", "true", "yes")
            par_stt_env = os.environ.get("IMGSTD_PARALLEL_STT", "").strip().lower()
            allow_par_stt = (not no_par) and (par_stt_env not in ("0", "false", "no"))
            # Avoid CPU thread-thrashing when BOTH SmolVLM2 and faster-whisper run on CPU cores.
            # On CUDA/ROCm GPUs, or when SmolVLM2 is OFF (or subtitles-only), keep full parallel overlap.
            if self.enable_stt and self.enable_smolvlm2 and not has_fast_discrete_gpu:
                allow_par_stt = False
            cpu_cores = os.cpu_count() or 2
            stt_pkg_ready = True
            if self.enable_stt:
                import importlib.util
                stt_pkg_ready = importlib.util.find_spec("faster_whisper") is not None
            if allow_par_stt and cpu_cores >= 4 and stt_pkg_ready:
                from concurrent.futures import ThreadPoolExecutor

                def _run_transcript_bg():
                    from .transcript import extract_video_transcript
                    _tb0 = time.perf_counter()
                    res = extract_video_transcript(
                        video_input,
                        enable_stt=self.enable_stt,
                        stt_model=self.stt_model,
                        stt_lang=self.stt_lang,
                        allow_subtitles=self.extract_subtitles,
                        pre_audio=pre_audio,
                        auto_install_deps=False,
                    )
                    return res, (time.perf_counter() - _tb0) * 1000.0

                stt_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vidstd-stt")
                stt_future = stt_executor.submit(_run_transcript_bg)
                t_transcript_parallel = True

        tmp_gop_path: Optional[str] = f"{output_path}.gop.tmp" if (output_path and not self.semantic_only) else None
        tmp_gop_file = open(tmp_gop_path, "wb") if tmp_gop_path else None
        scene_burst_frames: List[np.ndarray] = []
        scene_start_f = 0
        scene_open_conf = 0.0
        scene_peak_mad = 0.0
        scene_motion_peak_candidates: List[Tuple[float, int, np.ndarray]] = []
        scene_audio_peak_frame: Optional[np.ndarray] = None
        scene_audio_peak_candidates: List[Tuple[float, int, np.ndarray]] = []
        peak_min_gap_frames = max(1, int(round(fps * 0.45)))
        sample_step_est = int(media_info.get("sample_step", 1) or 1)
        last_kf_f = -1
        last_kf_thumb: Optional[np.ndarray] = None
        kf_drift_min_frames = max(sample_step_est * 4, int(round(fps * 25.0)))
        kf_max_interval_frames = max(kf_drift_min_frames, int(round(fps * 45.0)))

        def _push_peak_candidate(
            candidates: List[Tuple[float, int, np.ndarray]],
            score: float,
            cand_idx: int,
            cand_frame: np.ndarray,
            max_count: int = 3,
        ) -> None:
            for i, (ex_score, ex_idx, _) in enumerate(candidates):
                if abs(ex_idx - cand_idx) < peak_min_gap_frames:
                    if score > ex_score:
                        candidates[i] = (score, cand_idx, cand_frame)
                    return
            candidates.append((score, cand_idx, cand_frame))
            if len(candidates) > max_count:
                candidates.sort(key=lambda item: item[0], reverse=True)
                del candidates[max_count:]

        def _finalize_scene_vlm_caption(scene_end_f: int):
            nonlocal scene_audio_peak_frame, t_smolvlm2_ms
            if not tracker.scenes:
                return

            clip_analyzer = get_mobileclip_analyzer(model_name=self.scene_model)
            existing_ctx = tracker.scenes[-1].context.lower()
            checked_indices: set[int] = set()
            collected_peaks: List[Tuple[float, int, np.ndarray, str, float]] = []

            def _eval_peak_candidates(cands: List[Tuple[float, int, np.ndarray]], label: str) -> None:
                for _, pk_idx, pk_frm in sorted(cands, key=lambda item: item[0], reverse=True)[:3]:
                    if pk_idx <= scene_start_f or pk_idx in checked_indices:
                        continue
                    checked_indices.add(pk_idx)
                    try:
                        pk_clip = clip_analyzer.analyze(pk_frm)
                        if pk_clip:
                            pk_evt = SmolVLM2Captioner.format_event_tag(pk_clip)
                            if pk_evt:
                                margin = float(pk_clip.get("event_sim", 0.0)) - float(pk_clip.get("event_calm_sim", 0.0))
                                collected_peaks.append((margin, pk_idx, pk_frm, pk_evt, pk_idx / max(1.0, fps)))
                    except Exception as exc:
                        logger.debug("%s peak CLIP check failed (%s).", label, exc)

            if scene_peak_mad >= 14.0 and scene_motion_peak_candidates:
                _eval_peak_candidates(scene_motion_peak_candidates, "Intra-scene motion")
            if scene_audio_peak_candidates:
                _eval_peak_candidates(scene_audio_peak_candidates, "Audio-guided")

            if collected_peaks:
                collected_peaks.sort(key=lambda item: item[0], reverse=True)
                scene_audio_peak_frame = collected_peaks[0][2]
            elif scene_audio_peak_frame is None and scene_audio_peak_candidates:
                scene_audio_peak_frame = scene_audio_peak_candidates[0][2]

            # Keep up to 3 distinct chronological peak notes per scene
            scene_start_t = scene_start_f / max(1.0, fps)
            selected_notes: List[Tuple[float, str]] = []
            for margin, pk_idx, _, pk_evt, pk_t in collected_peaks:
                if pk_evt.lower() in existing_ctx and abs(pk_t - scene_start_t) < 1.0:
                    continue
                if any(ev.lower() == pk_evt.lower() and abs(t_prev - pk_t) < 0.90 for t_prev, ev in selected_notes):
                    continue
                selected_notes.append((pk_t, pk_evt))
                if len(selected_notes) >= 3:
                    break
            selected_notes.sort(key=lambda item: item[0])
            peak_notes = [f"[Peak @ {t_s:.2f}s: {ev}]" for t_s, ev in selected_notes]

            sc_dur = max(0, scene_end_f - scene_start_f) / max(1.0, fps)
            # On CUDA/ROCm GPUs run SmolVLM2 on all qualifying scenes (even < 2s action flashes);
            # on CPU/DirectML skip micro-cuts (< 2.0s) which still keep full YOLO + OCR + CLIP + PANNs.
            min_vlm_dur = 0.0 if has_fast_discrete_gpu else 2.0
            should_run_vlm = (
                self.enable_smolvlm2
                and len(scene_burst_frames) >= 2
                and sc_dur >= min_vlm_dur
                and (scene_open_conf < 0.22 or scene_peak_mad >= 20.0 or sc_dur >= 3.0)
            )
            if should_run_vlm:
                try:
                    _tv0 = time.perf_counter()
                    vlm = get_vlm_captioner(enable_neural=True, scene_model=self.scene_model)
                    burst = list(scene_burst_frames)
                    peak_frames_for_vlm = [item[2] for item in sorted(collected_peaks[:3], key=lambda item: item[1])]
                    if not peak_frames_for_vlm and scene_audio_peak_frame is not None:
                        peak_frames_for_vlm = [scene_audio_peak_frame]
                    elif not peak_frames_for_vlm and scene_motion_peak_candidates:
                        peak_frames_for_vlm = [item[2] for item in scene_motion_peak_candidates[:3]]
                    if peak_frames_for_vlm and len(burst) >= 2:
                        mid_pos = len(burst) // 2
                        for offset_i, p_frm in enumerate(peak_frames_for_vlm[:3]):
                            burst.insert(mid_pos + offset_i, p_frm)
                    clip_caption = vlm.caption_video_clip(burst[:6], fps=fps)
                    t_smolvlm2_ms += (time.perf_counter() - _tv0) * 1000.0
                    if clip_caption and "Empty video sequence" not in clip_caption:
                        tracker.scenes[-1].context = clip_caption
                except Exception as exc:
                    logger.warning("SmolVLM2 clip captioning failed (%s); keeping MobileCLIP2/heuristic context.", exc)

            for pn in peak_notes:
                if pn not in tracker.scenes[-1].context:
                    tracker.scenes[-1].context = f"{tracker.scenes[-1].context} {pn}"

        def _record_scene_burst_frame(frm: np.ndarray):
            if not self.enable_smolvlm2:
                return
            if len(scene_burst_frames) < 4:
                scene_burst_frames.append(frm)
            elif sampled_count % 3 == 0:
                scene_burst_frames.pop(1)
                scene_burst_frames.append(frm)

        if "generator" in media_info:
            frame_iter = media_info["generator"]()
        else:
            raw_frames = media_info.get("frames", [])
            hints = media_info.get("keyframe_hints") or [False] * len(raw_frames)
            frame_iter = ((idx, frm, hints[idx]) for idx, frm in enumerate(raw_frames))

        try:
            frame_iter_obj = iter(frame_iter)
            while True:
                _td0 = time.perf_counter()
                try:
                    f_idx, frame, is_key_hint = next(frame_iter_obj)
                except StopIteration:
                    t_decode_ms += (time.perf_counter() - _td0) * 1000.0
                    break
                t_decode_ms += (time.perf_counter() - _td0) * 1000.0

                sampled_count += 1
                last_f_idx = f_idx
                if not self.semantic_only:
                    total_frames += 1
                if w == 0:
                    h, w = frame.shape[:2]
                    c = frame.shape[2] if frame.ndim == 3 else 1

                if f_idx == 0:
                    print(f"[*] Running semantic keyframe comprehension & OCR (Frame 0000)...", flush=True)
                elif sampled_count == 2:
                    msg = "Analyzing sampled timeline & scene transitions..." if self.semantic_only else "Streaming temporal GOP deltas..."
                    print(f"[+] Opening keyframe complete. {msg}", flush=True)
                elif (self.semantic_only and sampled_count % 50 == 0) or (not self.semantic_only and f_idx % 240 == 0):
                    el = time.perf_counter() - t_start
                    cur_speed = (f_idx if self.semantic_only else f_idx) / el if el > 0 else 0
                    pct = f"({(f_idx / total_est) * 100:.1f}%)" if total_est > 0 else ""
                    print(f"[*] Processed frame {f_idx}{est_str} {pct} | Scenes: {current_scene_num} | Timeline Speed: {cur_speed:.1f} FPS", flush=True)

                _tk0 = time.perf_counter()
                cam_tracker.process_frame(f_idx, frame, prev_frame)
                decision, mad = self.cut_detector.evaluate(frame, prev_frame)
                t_track_ms += (time.perf_counter() - _tk0) * 1000.0
                is_scene_cut = (decision == "CUT" and f_idx > 0)

                if is_scene_cut:
                    _finalize_scene_vlm_caption(f_idx - 1)
                    scene_burst_frames.clear()
                    scene_start_f = f_idx
                    scene_open_conf = 0.0
                    scene_peak_mad = 0.0
                    scene_motion_peak_candidates.clear()
                    scene_audio_peak_frame = None
                    scene_audio_peak_candidates.clear()
                    current_scene_num += 1
                    print(f"[*] Scene cut detected at frame {f_idx} ({f_idx / fps:.2f}s) -> Scene {current_scene_num:03d}", flush=True)
                    tracker.start_new_scene(f_idx, context=f"Scene cut {current_scene_num:03d}")
                elif f_idx > scene_start_f and mad >= 14.0:
                    if mad > scene_peak_mad:
                        scene_peak_mad = mad
                    _push_peak_candidate(scene_motion_peak_candidates, float(mad), f_idx, frame, max_count=3)

                if audio_peak_times and f_idx > scene_start_f:
                    curr_t_sec = f_idx / max(1.0, fps)
                    while audio_peak_ptr < len(audio_peak_times) and audio_peak_times[audio_peak_ptr] < curr_t_sec - 0.65:
                        audio_peak_ptr += 1
                    near_peak = False
                    scan_p = audio_peak_ptr
                    while scan_p < len(audio_peak_times) and audio_peak_times[scan_p] <= curr_t_sec + 1.05:
                        delta_pt = audio_peak_times[scan_p] - curr_t_sec
                        if -0.65 <= delta_pt <= 1.05:
                            near_peak = True
                            break
                        scan_p += 1
                    if near_peak:
                        _push_peak_candidate(scene_audio_peak_candidates, float(mad), f_idx, frame, max_count=3)
                        if scene_audio_peak_frame is None:
                            scene_audio_peak_frame = frame

                _record_scene_burst_frame(frame)

                if self.semantic_only:
                    is_refresh_kf = False
                    curr_kf_thumb: Optional[np.ndarray] = None
                    if not (f_idx == 0 or is_scene_cut) and last_kf_f >= 0 and last_kf_thumb is not None:
                        gap_kf = f_idx - last_kf_f
                        if gap_kf >= kf_drift_min_frames:
                            curr_kf_thumb = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_NEAREST)
                            if curr_kf_thumb.ndim == 3:
                                curr_kf_thumb = cv2.cvtColor(curr_kf_thumb, cv2.COLOR_RGB2GRAY)
                            kf_diff = float(np.mean(np.abs(curr_kf_thumb.astype(np.int16) - last_kf_thumb.astype(np.int16))))
                            if (kf_diff >= 22.0) or (gap_kf >= kf_max_interval_frames and kf_diff >= 8.0):
                                is_refresh_kf = True

                    if f_idx == 0 or is_scene_cut or is_refresh_kf:
                        i_frame_count += 1
                        if keyframe_fetcher is not None:
                            _tkf0 = time.perf_counter()
                            kf_frame = keyframe_fetcher.fetch(f_idx, fallback=frame)
                            t_kf_fetch_ms += (time.perf_counter() - _tkf0) * 1000.0
                        else:
                            kf_frame = frame
                        _tvs0 = time.perf_counter()
                        v_code, enc_metrics = self._v04_encoder.encode(
                            kf_frame,
                            include_residuals=False,
                            skip_scene_caption=is_refresh_kf,
                        )
                        if not is_refresh_kf:
                            scene_open_conf = float(enc_metrics.get("scene_confidence", 0.0))
                        insp = inspect_imgstd(v_code)
                        tracker.register_keyframe(
                            frame_idx=f_idx,
                            regions=insp.get("regions", []),
                            texts=insp.get("texts", []),
                            scene_summary="" if is_refresh_kf else (insp.get("scene_description") or insp.get("scene_summary", "")),
                            frame_width=w
                        )
                        t_vision_ms += (time.perf_counter() - _tvs0) * 1000.0
                        last_kf_f = f_idx
                        if curr_kf_thumb is None:
                            curr_kf_thumb = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_NEAREST)
                            if curr_kf_thumb.ndim == 3:
                                curr_kf_thumb = cv2.cvtColor(curr_kf_thumb, cv2.COLOR_RGB2GRAY)
                        last_kf_thumb = curr_kf_thumb
                    else:
                        p_frame_count += 1
                        _tk0 = time.perf_counter()
                        tracker.propagate_pframe(f_idx, frame, prev_frame, mad=mad, orig_size=(w, h))
                        t_track_ms += (time.perf_counter() - _tk0) * 1000.0

                    prev_frame = frame
                    continue

                frame_view = memoryview(frame) if frame.flags["C_CONTIGUOUS"] else frame.tobytes()
                stream_hasher.update(frame_view)

                # Determine if we must trigger an I-Frame
                force_iframe = (
                    f_idx == 0 or
                    decision == "CUT" or
                    frames_in_curr_gop >= self.gop_size
                )

                from imgstd_project.core._rust_bridge import RUST_ACCEL
                if force_iframe or RUST_ACCEL is None:
                    frame_sha = hashlib.sha256(frame_view).hexdigest()
                else:
                    frame_sha = ""

                if force_iframe and f_idx > 0:
                    self._close_gop(
                        gop_records, curr_gop_idx, curr_gop_start_f, f_idx - 1,
                        current_scene_num, curr_gop_frames, tmp_gop_file
                    )
                    curr_gop_idx += 1
                    curr_gop_start_f = f_idx
                    curr_gop_frames = []
                    frames_in_curr_gop = 0

                if force_iframe:
                    # -----------------------------------------------------
                    # I-Frame: Full IMGSTD::V04 on scene cut/opening; fast V02 on intra-scene GOP
                    # -----------------------------------------------------
                    i_frame_count += 1
                    if f_idx == 0 or is_scene_cut:
                        v_code, enc_metrics = self._v04_encoder.encode(frame)
                        scene_open_conf = float(enc_metrics.get("scene_confidence", 0.0))
                        insp = inspect_imgstd(v_code)
                        tracker.register_keyframe(
                            frame_idx=f_idx,
                            regions=insp.get("regions", []),
                            texts=insp.get("texts", []),
                            scene_summary=insp.get("scene_description") or insp.get("scene_summary", ""),
                            frame_width=w
                        )
                    else:
                        v_code, _ = self._v02_encoder.encode(frame)

                    payload_b85 = b85encode(v_code.encode("utf-8"))
                    f_line = f"F:{f_idx}|TYPE:I|SHA256:{frame_sha}|IMGSTD_V04_PAYLOAD:{payload_b85}"
                    curr_gop_frames.append(f_line)
                    frames_in_curr_gop += 1

                elif decision == "S":
                    # -----------------------------------------------------
                    # S-Frame: Skip / Identical frame (< 0.15 ms)
                    # -----------------------------------------------------
                    s_frame_count += 1
                    f_line = f"F:{f_idx}|TYPE:S|SHA256:{prev_hash}"
                    curr_gop_frames.append(f_line)
                    frames_in_curr_gop += 1

                else:
                    # -----------------------------------------------------
                    # P-Frame: Fast temporal difference + optical tracking
                    # -----------------------------------------------------
                    p_frame_count += 1
                    sem_delta = tracker.propagate_pframe(f_idx, frame, prev_frame, mad=mad)

                    if RUST_ACCEL is not None:
                        delta_b85, frame_sha = RUST_ACCEL.encode_pframe_delta_rs(
                            np.ascontiguousarray(frame, dtype=np.uint8),
                            np.ascontiguousarray(prev_frame, dtype=np.uint8),
                            1,
                        )
                    else:
                        # Zero-allocation modulo-256 temporal pixel difference + YCoCg-R decorrelation
                        if pred_buf is None or pred_buf.shape != frame.shape:
                            pred_buf = np.empty(frame.shape, dtype=np.uint8)
                        np.subtract(frame, prev_frame, out=pred_buf, dtype=np.uint8)

                        if c == 3:
                            pred_buf[:, :, 0] -= pred_buf[:, :, 1]
                            pred_buf[:, :, 2] -= pred_buf[:, :, 1]

                        compressed_delta = self._cctx.compress(memoryview(pred_buf))
                        delta_b85 = b85encode(compressed_delta)

                    f_line = f"F:{f_idx}|TYPE:P|SHA256:{frame_sha}|SEM_DELTA:{sem_delta}|RES_DELTA_Z85:{delta_b85}"
                    curr_gop_frames.append(f_line)
                    frames_in_curr_gop += 1

                prev_frame = frame
                prev_hash = frame_sha

            if self.semantic_only:
                total_frames = max(total_est, last_f_idx + 1) if not self.max_frames else max(0, last_f_idx + 1)
            elif curr_gop_frames:
                # Close the final GOP
                self._close_gop(
                    gop_records, curr_gop_idx, curr_gop_start_f, total_frames - 1,
                    current_scene_num, curr_gop_frames, tmp_gop_file
                )
                curr_gop_frames = []

            if tmp_gop_file is not None:
                tmp_gop_file.close()
                tmp_gop_file = None

            duration_sec = round(total_frames / fps, 2) if total_frames > 0 else 0.0
            _finalize_scene_vlm_caption(max(0, last_f_idx))
            scene_burst_frames.clear()
            scene_motion_peak_candidates.clear()
            tracker.finalize(total_frames)
            sample_step = media_info.get("sample_step", 1)
            cam_events = cam_tracker.compile_timeline_events(sample_step=sample_step)
            tracker.set_camera_events(cam_events)

            audio_events_count = 0
            if pre_audio is not None and pre_audio.get("has_audio"):
                try:
                    from .audio_panns import aggregate_audio_for_scenes, fuse_visual_and_audio_scene
                    aud_res = aggregate_audio_for_scenes(pre_audio, tracker.scenes, fps=fps)
                    if aud_res.get("has_audio"):
                        scene_audio = aud_res.get("scene_audio", {})
                        for sc in tracker.scenes:
                            sc_info = scene_audio.get(sc.scene_num)
                            if sc_info is not None:
                                sc.context = fuse_visual_and_audio_scene(sc.context, sc_info)
                                pk = sc_info.get("peak_event")
                                if pk is not None and pk[2] >= 0.35:
                                    pk_t, pk_tag, pk_sc = pk
                                    note = f"[Audio Peak @ {pk_t:.2f}s: {pk_tag} ({pk_sc:.2f})]"
                                    if note not in sc.context:
                                        sc.context = f"{sc.context} {note}"
                        tracker.set_audio_events(aud_res.get("audio_events", []))
                        audio_events_count = len(tracker.audio_events)
                        print(f"[+] Audio-visual fusion complete: {audio_events_count} foreground audio events aligned to scenes.", flush=True)
                except Exception as exc:
                    logger.warning("PANNs scene alignment failed (%s); continuing with visual-only timeline.", exc)

            transcript_segments_count = 0
            transcript_source = "disabled"
            if want_transcript:
                try:
                    trn_res = None
                    if stt_future is not None:
                        _tw0 = time.perf_counter()
                        try:
                            trn_res, bg_ms = stt_future.result()
                            t_transcript_wait_ms = (time.perf_counter() - _tw0) * 1000.0
                            t_transcript_ms = bg_ms
                        except Exception as bg_exc:
                            # Safe fallback for low-VRAM / constrained devices: retry sequentially now that Vision/VLM finished.
                            logger.warning("Background transcript/STT failed (%s); retrying sequentially.", bg_exc)
                            t_transcript_parallel = False
                            trn_res = None
                    if trn_res is None:
                        from .transcript import extract_video_transcript
                        _tt0 = time.perf_counter()
                        trn_res = extract_video_transcript(
                            video_input,
                            enable_stt=self.enable_stt,
                            stt_model=self.stt_model,
                            stt_lang=self.stt_lang,
                            allow_subtitles=self.extract_subtitles,
                            pre_audio=pre_audio,
                            auto_install_deps=self.auto_install_stt,
                        )
                        _dt_seq = (time.perf_counter() - _tt0) * 1000.0
                        t_transcript_ms += _dt_seq
                        t_transcript_wait_ms = _dt_seq
                    transcript_source = str(trn_res.get("source", "disabled"))
                    if trn_res.get("has_transcript") and trn_res.get("segments"):
                        tracker.set_transcript_segments(trn_res["segments"])
                        transcript_segments_count = len(trn_res["segments"])
                        print(
                            f"[+] Transcript extracted ({transcript_source}): {transcript_segments_count} segments.",
                            flush=True,
                        )
                    elif transcript_source == "skipped_no_speech" and self.enable_stt:
                        print("[*] STT skipped: PANNs detected no speech in audio track.", flush=True)
                except Exception as exc:
                    if self.enable_stt:
                        raise
                    logger.warning("Subtitle/transcript extraction skipped (%s).", exc)

            # -------------------------------------------------------------
            # Container Assembly & Exact Byte Offsets
            # -------------------------------------------------------------
            timeline_block = tracker.compile_timeline_index()
            total_gops = len(gop_records)
            scene_count = len(tracker.scenes)
            stream_sha = "SEMANTIC_REF" if self.semantic_only else stream_hasher.hexdigest()

            # Build dummy GOP offset table to determine layout length
            gop_table_lines = ["[GOP_OFFSET_TABLE]"]
            for r in gop_records:
                gop_table_lines.append(
                    f"GOP:{r['gop_idx']:03d}|START_F:{r['start_f']}|END_F:{r['end_f']}|"
                    f"SCENE:{r['scene_num']:03d}|BYTE_OFFSET:0000000000|BYTE_LEN:0000000000|"
                    f"GOP_SHA256:{r['sha256']}"
                )
            gop_table_lines.append("[/GOP_OFFSET_TABLE]")
            gop_table_dummy = "\n".join(gop_table_lines)

            # Prepare [AUD] block if audio is present
            aud_block = ""
            aud_bytes_len = 0
            if not self.semantic_only and has_audio and audio_bytes:
                aud_b85 = b85encode(audio_bytes)
                aud_block = f"[AUD]\nFMT:{audio_format}|PAYLOAD_B85:{aud_b85}\n[/AUD]"
                aud_bytes_len = len(aud_block.encode("utf-8"))

            mode_line = f"|MODE:SEMANTIC_REF" if self.semantic_only else ""
            # Header template with 10-digit fixed format
            hdr_template = (
                "[VID_HDR]\n"
                f"W:{w}|H:{h}|C:{c}|FPS:{fps:.3f}|TOTAL_FRAMES:{total_frames}|DURATION:{duration_sec:.2f}s\n"
                f"GOP_SIZE:{self.gop_size}|TOTAL_GOPS:{total_gops}|SCENE_COUNT:{scene_count}{mode_line}\n"
                "TIMELINE_OFFSET:{timeline_offset:010d}|TIMELINE_LEN:{timeline_len:010d}\n"
                "GOP_TABLE_OFFSET:{gop_table_offset:010d}|GOP_TABLE_LEN:{gop_table_len:010d}\n"
                "AUD_OFFSET:{aud_offset:010d}|AUD_LEN:{aud_len:010d}\n"
                f"STREAM_SHA256:{stream_sha}\n"
                "[/VID_HDR]"
            )

            dummy_hdr = hdr_template.format(
                timeline_offset=0, timeline_len=0,
                gop_table_offset=0, gop_table_len=0,
                aud_offset=0, aud_len=0
            )
            magic_with_nl = f"{self.MAGIC_PREFIX}\n"
            magic_bytes_len = len(magic_with_nl.encode("utf-8"))
            hdr_bytes_len = len(dummy_hdr.encode("utf-8"))
            timeline_bytes = timeline_block.encode("utf-8")
            gop_table_dummy_bytes = gop_table_dummy.encode("utf-8")

            timeline_offset = magic_bytes_len + hdr_bytes_len + 1
            timeline_len = len(timeline_bytes)
            gop_table_offset = timeline_offset + timeline_len + 1
            gop_table_len = len(gop_table_dummy_bytes)

            if aud_bytes_len > 0:
                aud_offset = gop_table_offset + gop_table_len + 1
                aud_len = aud_bytes_len
                after_aud_offset = aud_offset + aud_len + 1
            else:
                aud_offset = 0
                aud_len = 0
                after_aud_offset = gop_table_offset + gop_table_len + 1

            final_hdr = hdr_template.format(
                timeline_offset=timeline_offset, timeline_len=timeline_len,
                gop_table_offset=gop_table_offset, gop_table_len=gop_table_len,
                aud_offset=aud_offset, aud_len=aud_len
            )

            # Now compute accurate GOP stream byte offsets
            gop_stream_header = "[GOP_STREAM]\n"
            curr_gop_stream_offset = after_aud_offset + len(gop_stream_header.encode("utf-8"))

            final_gop_table_lines = ["[GOP_OFFSET_TABLE]"]
            for r in gop_records:
                blk_len = r["byte_len"]
                final_gop_table_lines.append(
                    f"GOP:{r['gop_idx']:03d}|START_F:{r['start_f']}|END_F:{r['end_f']}|"
                    f"SCENE:{r['scene_num']:03d}|BYTE_OFFSET:{curr_gop_stream_offset:010d}|BYTE_LEN:{blk_len:010d}|"
                    f"GOP_SHA256:{r['sha256']}"
                )
                curr_gop_stream_offset += blk_len + 1  # newline separated

            final_gop_table_lines.append("[/GOP_OFFSET_TABLE]")
            final_gop_table = "\n".join(final_gop_table_lines)

            if output_path:
                with open(output_path, "wb") as out_f:
                    out_f.write(magic_with_nl.encode("utf-8"))
                    out_f.write(f"{final_hdr}\n".encode("utf-8"))
                    out_f.write(timeline_bytes)
                    out_f.write(b"\n")
                    out_f.write(f"{final_gop_table}\n".encode("utf-8"))
                    if aud_block:
                        out_f.write(f"{aud_block}\n".encode("utf-8"))
                    out_f.write(gop_stream_header.encode("utf-8"))
                    if tmp_gop_path:
                        with open(tmp_gop_path, "rb") as tmp_in:
                            shutil.copyfileobj(tmp_in, out_f, length=8 * 1024 * 1024)
                    out_f.write(b"[/GOP_STREAM]\n")

                full_vidstd_stream = ""
                output_size_bytes = os.path.getsize(output_path)
            else:
                gop_stream_body = "\n".join([r["block_text"] for r in gop_records])
                gop_stream_block = f"[GOP_STREAM]\n{gop_stream_body}\n[/GOP_STREAM]"

                parts = [
                    magic_with_nl,
                    f"{final_hdr}\n",
                    f"{timeline_block}\n",
                    f"{final_gop_table}\n"
                ]
                if aud_block:
                    parts.append(f"{aud_block}\n")
                parts.append(f"{gop_stream_block}\n")

                full_vidstd_stream = "".join(parts)
                output_size_bytes = len(full_vidstd_stream.encode("utf-8"))
        finally:
            if stt_executor is not None:
                try:
                    stt_executor.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
            if keyframe_fetcher is not None:
                try:
                    keyframe_fetcher.close()
                except Exception:
                    pass
            if tmp_gop_file is not None:
                try:
                    tmp_gop_file.close()
                except Exception as exc:
                    logger.warning("SmolVLM2 clip captioning failed (%s); keeping MobileCLIP2/heuristic context.", exc)
            if tmp_gop_path and os.path.exists(tmp_gop_path):
                try:
                    os.remove(tmp_gop_path)
                except Exception as exc:
                    logger.warning("Failed to remove temporary GOP file '%s' (%s).", tmp_gop_path, exc)

        t_elapsed = (time.perf_counter() - t_start) * 1000.0
        t_decode_vision_ms = max(0.0, t_elapsed - t_audio_ms - t_smolvlm2_ms - t_transcript_wait_ms)

        from .config import get_ort_execution_summary
        exec_info = get_ort_execution_summary()

        metrics = {
            "total_frames": total_frames,
            "duration_sec": duration_sec,
            "fps": fps,
            "gop_size": self.gop_size,
            "total_gops": total_gops,
            "scene_count": scene_count,
            "i_frames": i_frame_count,
            "p_frames": p_frame_count,
            "s_frames": s_frame_count,
            "encode_time_ms": round(t_elapsed, 2),
            "timing_breakdown_ms": {
                "decode_vision_ms": round(t_decode_vision_ms, 1),
                "decode_ms": round(t_decode_ms, 1),
                "kf_fetch_ms": round(t_kf_fetch_ms, 1),
                "vision_ms": round(t_vision_ms, 1),
                "track_ms": round(t_track_ms, 1),
                "audio_panns_ms": round(t_audio_ms, 1),
                "smolvlm2_ms": round(t_smolvlm2_ms, 1),
                "transcript_stt_ms": round(t_transcript_ms, 1),
                "transcript_stt_wait_ms": round(t_transcript_wait_ms, 1),
                "transcript_parallel": bool(t_transcript_parallel),
            },
            "stream_sha256": stream_sha,
            "output_size_bytes": output_size_bytes,
            "audio_events_count": audio_events_count,
            "transcript_segments_count": transcript_segments_count,
            "transcript_source": transcript_source,
            "scene_model": self.scene_model,
            "smolvlm2_enabled": self.enable_smolvlm2,
            "execution_device": exec_info["device"],
            "execution_summary": exec_info["display"],
            "decode_backend": decode_backend,
            "ort_provider": exec_info["provider"],
            "gpu_detected": exec_info["gpu_detected"],
            "gpu_name": exec_info["gpu_name"],
            "timeline_summary": tracker.to_json_summary()
        }

        return full_vidstd_stream, metrics

    def _format_gop_block(self, gop_idx: int, frame_lines: List[str]) -> str:
        body = "\n".join(frame_lines)
        return f"[GOP:{gop_idx:03d}]\n{body}\n[/GOP:{gop_idx:03d}]"


class VideoDecoder:
    """
    VIDSTD::V01 High-Speed Lossless Video Decoder.
    Supports O(1) random-access single frame seeking (extract_vidstd_frame)
    and full video sequence reconstruction with 100.000% Bit-Exact verification.
    """

    def __init__(self):
        self._dctx = zstd.ZstdDecompressor()

    @staticmethod
    def _parse_frame_line(line: str) -> Dict[str, Any]:
        """Safely parses frame record lines without splitting Base85 payloads on '|'."""
        res = {}
        if "|IMGSTD_V04_PAYLOAD:" in line:
            meta_part, payload = line.split("|IMGSTD_V04_PAYLOAD:", 1)
            res["IMGSTD_V04_PAYLOAD"] = payload
        elif "|RES_DELTA_Z85:" in line:
            meta_part, payload = line.split("|RES_DELTA_Z85:", 1)
            res["RES_DELTA_Z85"] = payload
        else:
            meta_part = line

        for token in meta_part.split("|"):
            if ":" in token:
                k, v = token.split(":", 1)
                res[k.strip()] = v.strip()
        return res

    def _read_stream(self, input_source: str) -> str:
        if input_source.startswith("VIDSTD::"):
            return input_source
        if len(input_source) < 4096 and os.path.exists(input_source):
            with open(input_source, "r", encoding="utf-8") as f:
                return f.read()
        return input_source

    def extract_frame(
        self,
        vidstd_source: str,
        frame_index: int,
        output_image_path: Optional[str] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        O(1) Random-Access Bit-Exact Frame Extraction (< 35 ms).
        Seeks directly to the target GOP via GOP_OFFSET_TABLE, decodes its I-Frame,
        and applies sequential P-Frame deltas up to frame_index.
        """
        t_start = time.perf_counter()

        # Handle file seek directly if source is a file path (guard length against raw stream strings on Windows)
        if (not vidstd_source.startswith("VIDSTD::")) and len(vidstd_source) < 4096 and os.path.exists(vidstd_source):
            file_size = os.path.getsize(vidstd_source)
            with open(vidstd_source, "rb") as f:
                stream_head = f.read(16384).decode("utf-8", errors="replace")
                hdr = self._parse_vid_hdr(stream_head)
                validate_vidstd_header(hdr, stream_size=file_size)
                if hdr.get("MODE") == "SEMANTIC_REF":
                    raise ValueError("Cannot extract pixels from a MODE:SEMANTIC_REF reference file (no pixel residuals stored). Use vid-inspect for AI analysis.")
                gop_table_offset = hdr["GOP_TABLE_OFFSET"]
                gop_table_len = hdr["GOP_TABLE_LEN"]

                f.seek(gop_table_offset)
                gop_table_str = f.read(gop_table_len).decode("utf-8")
                gop_rows = self._parse_gop_table(
                    gop_table_str,
                    stream_size=file_size,
                    total_frames=hdr["TOTAL_FRAMES"],
                    expected_total_gops=hdr["TOTAL_GOPS"],
                )

                # Locate target GOP row containing frame_index
                target_gop = None
                for row in gop_rows:
                    if row["start_f"] <= frame_index <= row["end_f"]:
                        target_gop = row
                        break

                if target_gop is None:
                    raise IndexError(f"Frame index {frame_index} out of range in video stream.")

                f.seek(target_gop["byte_offset"])
                gop_block_str = f.read(target_gop["byte_len"]).decode("utf-8")
        else:
            stream = self._read_stream(vidstd_source)
            stream_bytes = stream.encode("utf-8")
            hdr = self._parse_vid_hdr(stream)
            validate_vidstd_header(hdr, stream_size=len(stream_bytes))
            if hdr.get("MODE") == "SEMANTIC_REF":
                raise ValueError("Cannot extract pixels from a MODE:SEMANTIC_REF reference file (no pixel residuals stored). Use vid-inspect for AI analysis.")
            gop_table_str = self._extract_block(stream, hdr, "GOP_TABLE")
            gop_rows = self._parse_gop_table(
                gop_table_str,
                stream_size=len(stream_bytes),
                total_frames=hdr["TOTAL_FRAMES"],
                expected_total_gops=hdr["TOTAL_GOPS"],
            )

            target_gop = None
            for row in gop_rows:
                if row["start_f"] <= frame_index <= row["end_f"]:
                    target_gop = row
                    break
            if target_gop is None:
                raise IndexError(f"Frame index {frame_index} out of range in video stream.")

            off = target_gop["byte_offset"]
            ln = target_gop["byte_len"]
            gop_block_str = stream_bytes[off:off + ln].decode("utf-8")

        w, h, c = hdr["W"], hdr["H"], hdr["C"]
        _validate_dimensions(w, h, c)
        expected_delta_bytes = h * w * c

        # Parse GOP block frames
        lines = [line.strip() for line in gop_block_str.split("\n") if line.strip().startswith("F:")]
        current_frame: Optional[np.ndarray] = None
        target_frame: Optional[np.ndarray] = None
        expected_sha = ""

        for line in lines:
            f_map = self._parse_frame_line(line)
            idx = int(f_map["F"])
            f_type = f_map["TYPE"]
            f_sha = f_map["SHA256"]

            if f_type == "I":
                payload_b85 = f_map["IMGSTD_V04_PAYLOAD"]
                v04_code = b85decode(payload_b85).decode("utf-8")
                current_frame, _ = decode_imgstd(v04_code, verify_sha=True)

            elif f_type == "S":
                # Duplicate of previous frame
                if current_frame is None:
                    raise ValueError("Malformed GOP: S-frame precedes keyframe I.")
                current_frame = current_frame.copy()

            elif f_type == "P":
                if current_frame is None:
                    raise ValueError("Malformed GOP: P-frame precedes keyframe I.")
                delta_b85 = f_map["RES_DELTA_Z85"]
                from imgstd_project.core._rust_bridge import RUST_ACCEL
                if RUST_ACCEL is not None:
                    current_frame = RUST_ACCEL.decode_pframe_delta_rs(
                        delta_b85,
                        np.ascontiguousarray(current_frame, dtype=np.uint8),
                    )
                else:
                    delta_raw = self._dctx.decompress(b85decode(delta_b85), max_output_size=expected_delta_bytes)
                    if len(delta_raw) != expected_delta_bytes:
                        raise ValueError(f"Corrupted P-frame delta payload on frame {idx}: expected {expected_delta_bytes} bytes, got {len(delta_raw)}.")
                    pred = np.frombuffer(delta_raw, dtype=np.uint8).reshape(h, w, c)

                    if c == 3:
                        Co = pred[:, :, 0]
                        G = pred[:, :, 1]
                        Cg = pred[:, :, 2]
                        D_t = np.empty_like(pred)
                        D_t[:, :, 0] = np.add(G, Co, dtype=np.uint8)
                        D_t[:, :, 1] = G
                        D_t[:, :, 2] = np.add(G, Cg, dtype=np.uint8)
                    else:
                        D_t = pred

                    current_frame = np.add(current_frame, D_t, dtype=np.uint8)

            if idx == frame_index:
                target_frame = current_frame
                expected_sha = f_sha
                break

        if target_frame is None:
            raise RuntimeError(f"Failed to reconstruct frame {frame_index}.")

        recon_sha = IntegrityVerifier.compute_sha256(target_frame)
        verified = (recon_sha == expected_sha)
        if not verified:
            raise ValueError(f"Frame {frame_index} integrity failed! Expected: {expected_sha}, Got: {recon_sha}")

        t_elapsed = (time.perf_counter() - t_start) * 1000.0

        if output_image_path:
            if c == 3:
                save_img = cv2.cvtColor(target_frame, cv2.COLOR_RGB2BGR)
            elif c == 4:
                save_img = cv2.cvtColor(target_frame, cv2.COLOR_RGBA2BGRA)
            else:
                save_img = target_frame
            if not cv2.imwrite(output_image_path, save_img):
                raise OSError(f"Failed to write extracted frame to '{output_image_path}'.")

        metrics = {
            "frame_index": frame_index,
            "verified": verified,
            "sha256": recon_sha,
            "expected_sha256": expected_sha,
            "mse": 0.0 if verified else None,
            "seek_and_decode_time_ms": round(t_elapsed, 2)
        }
        return target_frame, metrics

    def decode_video(
        self,
        vidstd_source: str,
        output_video_path: Optional[str] = None,
        verify_only: bool = False
    ) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        """
        Decodes all frames in the video sequence, verifying 100% bit-exact parity across every frame.
        Streams both input GOP reads and output video writes in O(1) memory when file paths are given.
        When output_video_path is provided or verify_only=True, frames are verified on the fly without accumulating in RAM.
        """
        t_start = time.perf_counter()
        is_file = (not vidstd_source.startswith("VIDSTD::")) and len(vidstd_source) < 4096 and os.path.exists(vidstd_source)

        src_file = None
        stream_bytes = b""
        stream_size = 0
        try:
            if is_file:
                stream_size = os.path.getsize(vidstd_source)
                src_file = open(vidstd_source, "rb")
                stream_head = src_file.read(16384).decode("utf-8", errors="replace")
                hdr = self._parse_vid_hdr(stream_head)
                validate_vidstd_header(hdr, stream_size=stream_size)
                src_file.seek(hdr["GOP_TABLE_OFFSET"])
                gop_table_str = src_file.read(hdr["GOP_TABLE_LEN"]).decode("utf-8")
                aud_str = ""
                if hdr.get("AUD_LEN", 0) > 0:
                    src_file.seek(hdr["AUD_OFFSET"])
                    aud_str = src_file.read(hdr["AUD_LEN"]).decode("utf-8")
            else:
                stream = self._read_stream(vidstd_source)
                stream_bytes = stream.encode("utf-8")
                stream_size = len(stream_bytes)
                hdr = self._parse_vid_hdr(stream)
                validate_vidstd_header(hdr, stream_size=stream_size)
                gop_table_str = self._extract_block(stream, hdr, "GOP_TABLE")
                aud_str = self._extract_block(stream, hdr, "AUD") if hdr.get("AUD_LEN", 0) > 0 else ""

            w, h, c = hdr["W"], hdr["H"], hdr["C"]
            _validate_dimensions(w, h, c)
            expected_delta_bytes = h * w * c
            fps = hdr["FPS"]
            total_frames = hdr["TOTAL_FRAMES"]
            if hdr.get("MODE") == "SEMANTIC_REF":
                raise ValueError("Cannot decode pixels from a MODE:SEMANTIC_REF reference file (no pixel residuals stored). Use the original source video or vid-inspect for AI analysis.")
            gop_rows = self._parse_gop_table(
                gop_table_str,
                stream_size=stream_size,
                total_frames=total_frames,
                expected_total_gops=hdr["TOTAL_GOPS"],
            )

            audio_bytes = None
            audio_format = None
            if aud_str:
                for line in aud_str.split("\n"):
                    line = line.strip()
                    if "|PAYLOAD_B85:" in line:
                        parts = line.split("|")
                        for p in parts:
                            if p.startswith("FMT:"):
                                audio_format = p.split(":", 1)[1]
                            elif p.startswith("PAYLOAD_B85:"):
                                audio_bytes = b85decode(p.split(":", 1)[1])

            stream_writer: Optional[FastMediaStreamWriter] = None
            if output_video_path and total_frames > 0:
                stream_writer = FastMediaStreamWriter(
                    output_path=output_video_path,
                    width=w,
                    height=h,
                    channels=c,
                    fps=fps,
                    audio_bytes=audio_bytes,
                    audio_format=audio_format
                )

            all_frames: List[np.ndarray] = []
            decoded_count = 0
            verified_count = 0
            current_frame: Optional[np.ndarray] = None

            try:
                for row in gop_rows:
                    off = row["byte_offset"]
                    ln = row["byte_len"]
                    if src_file is not None:
                        src_file.seek(off)
                        gop_block_str = src_file.read(ln).decode("utf-8")
                    else:
                        gop_block_str = stream_bytes[off:off + ln].decode("utf-8")

                    lines = [line.strip() for line in gop_block_str.split("\n") if line.strip().startswith("F:")]
                    for line in lines:
                        f_map = self._parse_frame_line(line)

                        idx = int(f_map["F"])
                        f_type = f_map["TYPE"]
                        f_sha = f_map["SHA256"]

                        if f_type == "I":
                            payload_b85 = f_map["IMGSTD_V04_PAYLOAD"]
                            v04_code = b85decode(payload_b85).decode("utf-8")
                            current_frame, _ = decode_imgstd(v04_code, verify_sha=True)

                        elif f_type == "S":
                            if current_frame is None:
                                raise ValueError("Malformed GOP: S-frame precedes keyframe I.")
                            current_frame = current_frame.copy()

                        elif f_type == "P":
                            if current_frame is None:
                                raise ValueError("Malformed GOP: P-frame precedes keyframe I.")
                            delta_b85 = f_map["RES_DELTA_Z85"]
                            from imgstd_project.core._rust_bridge import RUST_ACCEL
                            if RUST_ACCEL is not None:
                                current_frame = RUST_ACCEL.decode_pframe_delta_rs(
                                    delta_b85,
                                    np.ascontiguousarray(current_frame, dtype=np.uint8),
                                )
                            else:
                                delta_raw = self._dctx.decompress(b85decode(delta_b85), max_output_size=expected_delta_bytes)
                                if len(delta_raw) != expected_delta_bytes:
                                    raise ValueError(f"Corrupted P-frame delta payload on frame {idx}.")
                                pred = np.frombuffer(delta_raw, dtype=np.uint8).reshape(h, w, c)

                                if c == 3:
                                    Co = pred[:, :, 0]
                                    G = pred[:, :, 1]
                                    Cg = pred[:, :, 2]
                                    D_t = np.empty_like(pred)
                                    D_t[:, :, 0] = np.add(G, Co, dtype=np.uint8)
                                    D_t[:, :, 1] = G
                                    D_t[:, :, 2] = np.add(G, Cg, dtype=np.uint8)
                                else:
                                    D_t = pred

                                current_frame = np.add(current_frame, D_t, dtype=np.uint8)

                        recon_sha = IntegrityVerifier.compute_sha256(current_frame)
                        if recon_sha == f_sha:
                            verified_count += 1
                        else:
                            raise ValueError(f"Bit-exact mismatch on frame {idx}! Expected: {f_sha}, Got: {recon_sha}")

                        decoded_count += 1
                        if stream_writer is not None:
                            stream_writer.write_frame(current_frame)
                        elif not verify_only:
                            all_frames.append(current_frame)
            finally:
                if stream_writer is not None:
                    stream_writer.close()
        finally:
            if src_file is not None:
                src_file.close()

        t_elapsed = (time.perf_counter() - t_start) * 1000.0

        metrics = {
            "total_frames_decoded": decoded_count,
            "expected_frames": total_frames,
            "all_frames_verified": (verified_count == total_frames),
            "verified_frames": verified_count,
            "mse": 0.0 if verified_count == total_frames else None,
            "container_lossless": stream_writer.is_container_lossless if stream_writer is not None else True,
            "total_decode_time_ms": round(t_elapsed, 2),
            "average_frame_decode_ms": round(t_elapsed / max(1, decoded_count), 3)
        }
        return all_frames, metrics

    def _parse_vid_hdr(self, stream_segment: str) -> Dict[str, Any]:
        """Parses [VID_HDR] block."""
        start = stream_segment.find("[VID_HDR]")
        end = stream_segment.find("[/VID_HDR]")
        if start == -1 or end == -1:
            raise ValueError("Malformed stream: missing [VID_HDR] block.")
        hdr_lines = stream_segment[start + 9:end].strip().split("\n")
        f_map = {}
        for line in hdr_lines:
            parts = line.strip().split("|")
            for p in parts:
                if ":" in p:
                    k, v = p.split(":", 1)
                    f_map[k.strip()] = v.strip()

        return {
            "W": int(f_map.get("W", 0)),
            "H": int(f_map.get("H", 0)),
            "C": int(f_map.get("C", 3)),
            "FPS": float(f_map.get("FPS", 24.0)),
            "TOTAL_FRAMES": int(f_map.get("TOTAL_FRAMES", 0)),
            "DURATION": float(f_map.get("DURATION", "0.00").rstrip("s")),
            "GOP_SIZE": int(f_map.get("GOP_SIZE", 24)),
            "TOTAL_GOPS": int(f_map.get("TOTAL_GOPS", 1)),
            "SCENE_COUNT": int(f_map.get("SCENE_COUNT", 1)),
            "TIMELINE_OFFSET": int(f_map.get("TIMELINE_OFFSET", 0)),
            "TIMELINE_LEN": int(f_map.get("TIMELINE_LEN", 0)),
            "GOP_TABLE_OFFSET": int(f_map.get("GOP_TABLE_OFFSET", 0)),
            "GOP_TABLE_LEN": int(f_map.get("GOP_TABLE_LEN", 0)),
            "AUD_OFFSET": int(f_map.get("AUD_OFFSET", 0)),
            "AUD_LEN": int(f_map.get("AUD_LEN", 0)),
            "STREAM_SHA256": f_map.get("STREAM_SHA256", ""),
            "MODE": f_map.get("MODE", "LOSSLESS")
        }

    def _extract_block(self, stream: str, hdr: Dict[str, Any], block_name: str) -> str:
        offset_k = f"{block_name}_OFFSET"
        len_k = f"{block_name}_LEN"
        if offset_k in hdr and len_k in hdr:
            off = int(hdr[offset_k])
            ln = int(hdr[len_k])
            stream_bytes = stream.encode("utf-8")
            if off < 0 or ln < 0 or off > len(stream_bytes) or ln > (len(stream_bytes) - off):
                raise ValueError(
                    f"Malformed VIDSTD {block_name} bounds: offset={off}, len={ln}, stream_size={len(stream_bytes)}."
                )
            return stream_bytes[off:off + ln].decode("utf-8")
        # Fallback
        tag_open = f"[{block_name}]"
        tag_close = f"[/{block_name}]"
        s = stream.find(tag_open)
        e = stream.find(tag_close)
        if s != -1 and e != -1:
            return stream[s:e + len(tag_close)]
        return ""

    def _parse_gop_table(
        self,
        table_str: str,
        stream_size: Optional[int] = None,
        total_frames: Optional[int] = None,
        expected_total_gops: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        seen_gop_ids: set[int] = set()
        for line in table_str.strip().split("\n"):
            line = line.strip()
            if not line.startswith("GOP:"):
                continue
            parts = line.split("|")
            p_map = {}
            for p in parts:
                if ":" in p:
                    k, v = p.split(":", 1)
                    p_map[k] = v
            row = {
                "gop_idx": int(p_map["GOP"]),
                "start_f": int(p_map["START_F"]),
                "end_f": int(p_map["END_F"]),
                "scene_num": int(p_map.get("SCENE", 1)),
                "byte_offset": int(p_map["BYTE_OFFSET"]),
                "byte_len": int(p_map["BYTE_LEN"]),
                "sha256": p_map.get("GOP_SHA256", "")
            }
            if row["gop_idx"] < 0 or row["start_f"] < 0 or row["end_f"] < row["start_f"]:
                raise ValueError(f"Malformed GOP entry frame range: {row}")
            if row["gop_idx"] in seen_gop_ids:
                raise ValueError(f"Duplicate GOP index detected in [GOP_OFFSET_TABLE]: GOP:{row['gop_idx']}")
            seen_gop_ids.add(row["gop_idx"])
            if row["byte_offset"] < 0 or row["byte_len"] <= 0 or row["byte_len"] > MAX_GOP_BLOCK_BYTES:
                raise ValueError(
                    f"Malformed GOP byte bounds: offset={row['byte_offset']}, len={row['byte_len']}."
                )
            if stream_size is not None and (
                row["byte_offset"] > stream_size or row["byte_len"] > (stream_size - row["byte_offset"])
            ):
                raise ValueError(
                    f"GOP byte range [{row['byte_offset']}, {row['byte_offset'] + row['byte_len']}) exceeds stream size ({stream_size})."
                )
            rows.append(row)

        # Table-wide integrity checks across all parsed GOP rows
        if expected_total_gops is not None and len(rows) != int(expected_total_gops):
            raise ValueError(
                f"GOP table row count mismatch: found {len(rows)}, expected TOTAL_GOPS={expected_total_gops}."
            )

        # 1. Check non-overlapping byte ranges across all GOP blocks
        byte_spans = sorted(
            ((r["byte_offset"], r["byte_offset"] + r["byte_len"], r["gop_idx"]) for r in rows),
            key=lambda item: item[0],
        )
        for i in range(1, len(byte_spans)):
            prev_s, prev_e, prev_id = byte_spans[i - 1]
            cur_s, _, cur_id = byte_spans[i]
            if cur_s < prev_e:
                raise ValueError(
                    f"Overlapping GOP byte ranges: GOP:{prev_id} [{prev_s},{prev_e}) overlaps GOP:{cur_id} at {cur_s}."
                )

        # 2. Check contiguous, gap-free frame coverage
        if rows:
            prev_end_f = -1
            for r in rows:
                if prev_end_f == -1:
                    if total_frames is not None and total_frames > 0 and r["start_f"] != 0:
                        raise ValueError(
                            f"GOP table frame coverage gap at start: first GOP starts at frame {r['start_f']} (expected 0)."
                        )
                else:
                    if r["start_f"] <= prev_end_f:
                        raise ValueError(
                            f"Non-monotonic or overlapping GOP frame range: start_f={r['start_f']} <= prev_end_f={prev_end_f}."
                        )
                    if r["start_f"] != prev_end_f + 1:
                        raise ValueError(
                            f"Frame coverage gap in GOP table: previous GOP ended at {prev_end_f}, next starts at {r['start_f']}."
                        )
                if total_frames is not None and total_frames > 0 and r["end_f"] >= total_frames:
                    raise ValueError(
                        f"GOP end_f={r['end_f']} exceeds TOTAL_FRAMES={total_frames}."
                    )
                prev_end_f = r["end_f"]
            if total_frames is not None and total_frames > 0 and prev_end_f != total_frames - 1:
                raise ValueError(
                    f"Incomplete GOP frame coverage: last GOP ends at {prev_end_f}, expected {total_frames - 1}."
                )
        elif total_frames is not None and total_frames > 0:
            raise ValueError(
                f"Empty GOP table for stream declaring TOTAL_FRAMES={total_frames}."
            )

        return rows


class VideoInspector:
    """
    Sub-millisecond Zero-Vision AI Video Inspector (< 1 ms).
    Reads ONLY [VID_HDR] and [TIMELINE_INDEX] without decoding pixels.
    """

    @staticmethod
    def _split_unescaped_pipes(line: str) -> List[str]:
        """Splits a timeline record line on unescaped '|' outside double quotes."""
        parts: List[str] = []
        buf: List[str] = []
        in_quotes = False
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if ch == '\\' and i + 1 < n:
                buf.append(ch)
                buf.append(line[i + 1])
                i += 2
                continue
            if ch == '"':
                in_quotes = not in_quotes
                buf.append(ch)
            elif ch == '|' and not in_quotes:
                parts.append("".join(buf))
                buf = []
            else:
                buf.append(ch)
            i += 1
        parts.append("".join(buf))
        return parts

    @staticmethod
    def _unescape_quoted(val: str) -> str:
        import re
        s = val.strip()
        if len(s) >= 2 and s.startswith('"') and s.endswith('"'):
            s = s[1:-1]
        esc_map = {"|": "|", '"': '"', "n": "\n", "\\": "\\"}
        return re.sub(r"\\(.)", lambda m: esc_map.get(m.group(1), "\\" + m.group(1)), s)

    def inspect(self, vidstd_source: str) -> Dict[str, Any]:
        t_start = time.perf_counter()

        is_file = (not vidstd_source.startswith("VIDSTD::")) and len(vidstd_source) < 4096 and os.path.exists(vidstd_source)
        if is_file:
            file_size = os.path.getsize(vidstd_source)
            with open(vidstd_source, "rb") as f:
                stream_head = f.read(16384).decode("utf-8", errors="replace")
                decoder = VideoDecoder()
                hdr = decoder._parse_vid_hdr(stream_head)
                validate_vidstd_header(hdr, stream_size=file_size)
                timeline_offset = hdr["TIMELINE_OFFSET"]
                timeline_len = hdr["TIMELINE_LEN"]

                f.seek(timeline_offset)
                timeline_str = f.read(timeline_len).decode("utf-8")
        else:
            stream = vidstd_source
            stream_bytes = stream.encode("utf-8")
            decoder = VideoDecoder()
            hdr = decoder._parse_vid_hdr(stream)
            validate_vidstd_header(hdr, stream_size=len(stream_bytes))
            off = hdr["TIMELINE_OFFSET"]
            ln = hdr["TIMELINE_LEN"]
            timeline_str = stream_bytes[off:off + ln].decode("utf-8")

        # Parse timeline block into scenes, tracked objects, texts, audio events, and camera motion
        scenes = []
        tracked_objects = []
        text_events = []
        camera_motion_events = []
        audio_events = []
        transcript_segments = []

        for line in timeline_str.strip().split("\n"):
            line = line.strip()
            if line.startswith("SCENE:"):
                parts = self._split_unescaped_pipes(line)
                sm = {}
                for p in parts:
                    if ":" in p:
                        k, v = p.split(":", 1)
                        sm[k] = v
                scenes.append({
                    "scene_id": sm.get("SCENE", "001"),
                    "frames": sm.get("FRAMES", ""),
                    "time": sm.get("TIME", ""),
                    "context": self._unescape_quoted(sm.get("CONTEXT", ""))
                })
            elif line.startswith("CAM_MOTION:") or line.startswith("CAM:"):
                parts = self._split_unescaped_pipes(line)
                cm = {}
                for p in parts:
                    if ":" in p:
                        k, v = p.split(":", 1)
                        cm[k] = v
                m_id = parts[0].replace("CAM_MOTION:", "").strip()
                camera_motion_events.append({
                    "motion_id": m_id,
                    "type": cm.get("TYPE", "Static"),
                    "time": cm.get("TIME", ""),
                    "frames": cm.get("FRAMES", "")
                })
            elif line.startswith("AUD_EVT:"):
                parts = self._split_unescaped_pipes(line)
                am = {}
                for p in parts:
                    if ":" in p:
                        k, v = p.split(":", 1)
                        am[k] = v
                a_id = parts[0].replace("AUD_EVT:", "").strip()
                audio_events.append({
                    "audio_id": a_id,
                    "frames": am.get("FRAMES", ""),
                    "time": am.get("TIME", ""),
                    "dominant": am.get("DOMINANT", ""),
                    "tags": self._unescape_quoted(am.get("TAGS", ""))
                })
            elif line.startswith("TRN:"):
                parts = self._split_unescaped_pipes(line)
                trm = {}
                for p in parts:
                    if ":" in p:
                        k, v = p.split(":", 1)
                        trm[k] = v
                transcript_segments.append({
                    "transcript_id": parts[0],
                    "time": trm.get("TIME", ""),
                    "lang": trm.get("LANG", "sub"),
                    "source": trm.get("SRC", "subtitle"),
                    "text": self._unescape_quoted(trm.get("TXT", "")),
                })
            elif line.startswith("TRK:"):
                parts = self._split_unescaped_pipes(line)
                tm = {}
                for p in parts:
                    if ":" in p:
                        k, v = p.split(":", 1)
                        tm[k] = v
                tracked_objects.append({
                    "track_id": parts[0],
                    "kind": tm.get("KIND", "OBJ"),
                    "class": tm.get("CLS", ""),
                    "confidence": float(tm.get("CONF", 1.0)),
                    "first_frame": tm.get("FIRST_F", ""),
                    "last_frame": tm.get("LAST_F", ""),
                    "time": tm.get("TIME", ""),
                    "frames": tm.get("FRAMES", ""),
                    "motion": tm.get("MOTION", ""),
                    "path": tm.get("PATH", ""),
                    "coverage": tm.get("COV", ""),
                    "dominant_rgb": [int(x) for x in tm.get("RGB", "0,0,0").split(",") if x.isdigit()],
                    "role": tm.get("ROLE", "SECONDARY"),
                    "inside_of": tm.get("INSIDE_OF"),
                    "action": tm.get("ACTION")
                })
            elif line.startswith("TXT_TRK:"):
                parts = self._split_unescaped_pipes(line)
                txm = {}
                for p in parts:
                    if ":" in p:
                        k, v = p.split(":", 1)
                        txm[k] = v
                text_events.append({
                    "text_track_id": parts[0],
                    "text": self._unescape_quoted(txm.get("STR", "")),
                    "confidence": float(txm.get("CONF", 1.0)),
                    "first_frame": txm.get("FIRST_F", ""),
                    "last_frame": txm.get("LAST_F", ""),
                    "time": txm.get("TIME", ""),
                    "frames": txm.get("FRAMES", ""),
                    "box": txm.get("BOX", "")
                })

        t_elapsed = (time.perf_counter() - t_start) * 1000.0

        return {
            "protocol": "VIDSTD::V01",
            "video_metadata": {
                "width": hdr["W"],
                "height": hdr["H"],
                "channels": hdr["C"],
                "fps": hdr["FPS"],
                "total_frames": hdr["TOTAL_FRAMES"],
                "duration_seconds": hdr["DURATION"],
                "gop_size": hdr["GOP_SIZE"],
                "total_gops": hdr["TOTAL_GOPS"],
                "scene_count": hdr["SCENE_COUNT"],
                "stream_sha256": hdr["STREAM_SHA256"],
                "mode": hdr.get("MODE", "LOSSLESS")
            },
            "inspection_time_ms": round(t_elapsed, 3),
            "scenes": scenes,
            "tracked_objects": tracked_objects,
            "text_events": text_events,
            "camera_motion_events": camera_motion_events,
            "audio_events": audio_events,
            "transcript_segments": transcript_segments,
        }

    def get_overview(self, vidstd_source: str) -> Dict[str, Any]:
        """
        Level 1 Hierarchical Inspection: Ultra-compact (<500 tokens) overview of video content.
        Designed for instant Non-Vision LLM orientation without context bloating.
        """
        t_start = time.perf_counter()
        full = self.inspect(vidstd_source)
        meta = full["video_metadata"]

        scenes_summary = [
            {
                "scene_id": s["scene_id"],
                "time": s["time"],
                "context": s["context"]
            }
            for s in full.get("scenes", [])
        ]

        primary_subjects = [
            {
                "track_id": trk["track_id"],
                "class": trk["class"],
                "motion": trk.get("motion"),
                "time": trk.get("time"),
                "coverage": trk.get("coverage")
            }
            for trk in full.get("tracked_objects", [])
            if trk.get("role") == "PRIMARY"
        ]

        detected_classes = list(dict.fromkeys(trk["class"] for trk in full.get("tracked_objects", [])))
        unique_texts = list(dict.fromkeys(tx["text"] for tx in full.get("text_events", [])))

        t_elapsed = (time.perf_counter() - t_start) * 1000.0

        return {
            "protocol": "VIDSTD::V01",
            "video_metadata": {
                "duration_seconds": meta["duration_seconds"],
                "fps": meta["fps"],
                "resolution": f"{meta['width']}x{meta['height']}",
                "total_frames": meta["total_frames"],
                "scene_count": meta["scene_count"],
                "stream_sha256": meta["stream_sha256"]
            },
            "scenes": scenes_summary,
            "primary_subjects": primary_subjects,
            "all_detected_classes": detected_classes,
            "on_screen_text": unique_texts[:10],
            "camera_motion": full.get("camera_motion_events", []),
            "audio_events": full.get("audio_events", []),
            "overview_time_ms": round(t_elapsed, 3)
        }

    def search_timeline(
        self,
        vidstd_source: str,
        query: Optional[str] = None,
        class_filter: Optional[str] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Level 2 Hierarchical Inspection: Target-filtered search across scenes, entities and text events.
        """
        t_start = time.perf_counter()
        full = self.inspect(vidstd_source)
        q = query.lower() if query else None
        cf = class_filter.lower() if class_filter else None

        def time_overlap(t_str: str) -> bool:
            if start_sec is None and end_sec is None:
                return True
            if "->" in t_str:
                parts = t_str.split("->")
                t0 = float(parts[0].rstrip("s"))
                t1 = float(parts[1].rstrip("s"))
            elif "-" in t_str:
                parts = t_str.split("-")
                t0 = float(parts[0].rstrip("s"))
                t1 = float(parts[1].rstrip("s"))
            else:
                return True

            s = start_sec if start_sec is not None else 0.0
            e = end_sec if end_sec is not None else float("inf")
            return max(t0, s) <= min(t1, e)

        matched_tracks = []
        for trk in full.get("tracked_objects", []):
            if not time_overlap(trk.get("time", "")):
                continue
            if cf and cf not in trk.get("class", "").lower():
                continue
            if q:
                c_str = trk.get("class", "").lower()
                m_str = trk.get("motion", "").lower()
                p_str = trk.get("path", "").lower()
                act_str = (trk.get("action") or "").lower()
                if q not in c_str and q not in m_str and q not in p_str and q not in act_str:
                    continue
            matched_tracks.append(trk)

        matched_texts = []
        for tx in full.get("text_events", []):
            if not time_overlap(tx.get("time", "")):
                continue
            if q and q not in tx.get("text", "").lower():
                continue
            matched_texts.append(tx)

        matched_scenes = [
            sc for sc in full.get("scenes", [])
            if time_overlap(sc.get("time", ""))
        ]

        matched_camera_motions = [
            cm for cm in full.get("camera_motion_events", [])
            if time_overlap(cm.get("time", ""))
        ]

        t_elapsed = (time.perf_counter() - t_start) * 1000.0

        return {
            "query": query,
            "class_filter": class_filter,
            "time_window": f"{start_sec or 0.0:.2f}s - {end_sec or full['video_metadata']['duration_seconds']:.2f}s",
            "matched_scenes_count": len(matched_scenes),
            "matched_tracks_count": len(matched_tracks),
            "matched_texts_count": len(matched_texts),
            "matched_camera_motions_count": len(matched_camera_motions),
            "matched_scenes": matched_scenes,
            "matched_tracks": matched_tracks,
            "matched_texts": matched_texts,
            "matched_camera_motions": matched_camera_motions,
            "search_time_ms": round(t_elapsed, 3)
        }

    def inspect_timeframe(
        self,
        vidstd_source: str,
        start_sec: float,
        end_sec: float
    ) -> Dict[str, Any]:
        """
        Level 3 Hierarchical Inspection: In-depth micro-inspection of a specific temporal interval.
        Includes closest Keyframe (I-Frame) index for instant O(1) single-frame extraction.
        """
        t_start = time.perf_counter()
        full = self.inspect(vidstd_source)
        fps = full["video_metadata"]["fps"]
        gop_size = full["video_metadata"]["gop_size"]

        mid_sec = (start_sec + end_sec) / 2.0
        target_frame = int(round(mid_sec * fps))
        mode = full["video_metadata"].get("mode", "LOSSLESS")
        nearest_keyframe: Optional[int] = None
        if mode != "SEMANTIC_REF":
            # Read true GOP_OFFSET_TABLE (handles scene cuts that reset GOP boundaries)
            try:
                decoder = VideoDecoder()
                is_file = (not vidstd_source.startswith("VIDSTD::")) and len(vidstd_source) < 4096 and os.path.exists(vidstd_source)
                if is_file:
                    file_size = os.path.getsize(vidstd_source)
                    with open(vidstd_source, "rb") as f:
                        hdr = decoder._parse_vid_hdr(f.read(16384).decode("utf-8", errors="replace"))
                        validate_vidstd_header(hdr, stream_size=file_size)
                        f.seek(hdr["GOP_TABLE_OFFSET"])
                        gop_table_str = f.read(hdr["GOP_TABLE_LEN"]).decode("utf-8")
                    s_size = file_size
                else:
                    s_size = len(vidstd_source.encode("utf-8"))
                    hdr = decoder._parse_vid_hdr(vidstd_source)
                    validate_vidstd_header(hdr, stream_size=s_size)
                    gop_table_str = decoder._extract_block(vidstd_source, hdr, "GOP_TABLE")
                gop_rows = decoder._parse_gop_table(
                    gop_table_str,
                    stream_size=s_size,
                    total_frames=hdr["TOTAL_FRAMES"],
                    expected_total_gops=hdr["TOTAL_GOPS"],
                )
                for row in gop_rows:
                    if row["start_f"] <= target_frame <= row["end_f"]:
                        nearest_keyframe = row["start_f"]
                        break
                if nearest_keyframe is None and gop_rows:
                    nearest_keyframe = min(gop_rows, key=lambda r: abs(r["start_f"] - target_frame))["start_f"]
            except Exception:
                nearest_keyframe = (target_frame // max(1, gop_size)) * gop_size

        search_res = self.search_timeline(
            vidstd_source,
            start_sec=start_sec,
            end_sec=end_sec
        )

        t_elapsed = (time.perf_counter() - t_start) * 1000.0

        return {
            "time_window": {
                "start_sec": start_sec,
                "end_sec": end_sec,
                "duration_sec": round(end_sec - start_sec, 2),
                "frame_range": f"{int(round(start_sec * fps))} - {int(round(end_sec * fps))}",
                "nearest_keyframe_index": nearest_keyframe
            },
            "active_scenes": search_res["matched_scenes"],
            "active_objects": search_res["matched_tracks"],
            "active_texts": search_res["matched_texts"],
            "camera_motion": search_res.get("matched_camera_motions", []),
            "inspection_time_ms": round(t_elapsed, 3)
        }


# Public helper APIs
def encode_video_to_vidstd(
    video_input: Union[str, List[np.ndarray], np.ndarray],
    output_path: Optional[str] = None,
    gop_size: int = 24,
    max_frames: Optional[int] = None,
    semantic_only: bool = False,
    sample_fps: Optional[float] = None,
    scene_model: Optional[str] = None,
    enable_smolvlm2: Optional[bool] = None,
    enable_audio: bool = True,
    adaptive_sampling: bool = True,
    enable_stt: bool = False,
    stt_model: str = "tiny",
    stt_lang: Optional[str] = None,
    extract_subtitles: bool = True,
    auto_install_stt: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    encoder = VideoEncoder(
        gop_size=gop_size,
        max_frames=max_frames,
        semantic_only=semantic_only,
        sample_fps=sample_fps,
        scene_model=scene_model,
        enable_smolvlm2=enable_smolvlm2,
        enable_audio=enable_audio,
        adaptive_sampling=adaptive_sampling,
        enable_stt=enable_stt,
        stt_model=stt_model,
        stt_lang=stt_lang,
        extract_subtitles=extract_subtitles,
        auto_install_stt=auto_install_stt,
    )
    return encoder.encode(video_input, output_path=output_path)


def decode_vidstd_to_video(
    vidstd_source: str,
    output_path: Optional[str] = None,
    verify_only: bool = False
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    decoder = VideoDecoder()
    return decoder.decode_video(vidstd_source, output_video_path=output_path, verify_only=verify_only)


def extract_vidstd_frame(
    vidstd_source: str,
    frame_index: int,
    output_image_path: Optional[str] = None
) -> Tuple[np.ndarray, Dict[str, Any]]:
    decoder = VideoDecoder()
    return decoder.extract_frame(vidstd_source, frame_index, output_image_path=output_image_path)


def inspect_vidstd(vidstd_source: str) -> Dict[str, Any]:
    inspector = VideoInspector()
    return inspector.inspect(vidstd_source)


def get_vidstd_overview(vidstd_source: str) -> Dict[str, Any]:
    inspector = VideoInspector()
    return inspector.get_overview(vidstd_source)


def search_vidstd_timeline(
    vidstd_source: str,
    query: Optional[str] = None,
    class_filter: Optional[str] = None,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None
) -> Dict[str, Any]:
    inspector = VideoInspector()
    return inspector.search_timeline(
        vidstd_source,
        query=query,
        class_filter=class_filter,
        start_sec=start_sec,
        end_sec=end_sec
    )


def inspect_vidstd_timeframe(
    vidstd_source: str,
    start_sec: float,
    end_sec: float
) -> Dict[str, Any]:
    inspector = VideoInspector()
    return inspector.inspect_timeframe(vidstd_source, start_sec=start_sec, end_sec=end_sec)
