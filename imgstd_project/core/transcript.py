"""
VIDSTD Fast Two-Tier Speech Transcript Engine (`[TRANSCRIPT]` / `TRN:` Layer).
1. Zero-cost Subtitle Extraction first (sidecar `.srt`/`.vtt` or embedded subtitles via `ffmpeg`, ~0-50 ms).
2. Strictly Opt-in ultra-fast Speech-to-Text via `faster-whisper` (`tiny` default, `int8` CPU /
   `float16` CUDA, `beam_size=1`, `vad_filter=True`), automatically skipped when PANNs confirms
   there is no speech in the audio track.
"""

import logging
import os
import re
import subprocess
from typing import Any, Dict, List, Optional, Tuple

from .audio_panns import resolve_ffmpeg_exe

logger = logging.getLogger("imgstd.transcript")

_WHISPER_MODEL_CACHE: Dict[Tuple[str, str, str], Any] = {}

_SPEECH_TAGS = {
    "Speech",
    "Conversation",
    "Narration, monologue",
    "Male speech, man speaking",
    "Female speech, woman speaking",
    "Child speech, kid speaking",
    "Singing",
}

_TIME_RE = re.compile(
    r"(?:(?P<h>\d{1,2}):)?(?P<m>\d{1,2}):(?P<s>\d{1,2})(?:[,.](?P<ms>\d{1,3}))?"
)
_TAG_STRIP_RE = re.compile(r"<[^>]+>|\{\\[^}]+\}")


def _parse_timestamp_sec(raw: str) -> Optional[float]:
    m = _TIME_RE.match(raw.strip())
    if not m:
        return None
    h = int(m.group("h") or 0)
    mi = int(m.group("m") or 0)
    s = int(m.group("s") or 0)
    ms_str = (m.group("ms") or "0").ljust(3, "0")[:3]
    ms = int(ms_str)
    return round(h * 3600.0 + mi * 60.0 + s + ms / 1000.0, 2)


def parse_srt_vtt(
    raw_text: str,
    lang: str = "sub",
    source: str = "subtitle",
) -> List[Dict[str, Any]]:
    """Parses SRT or WebVTT subtitle text into normalized `TRN:001..N` transcript segments."""
    if not raw_text or not raw_text.strip():
        return []

    clean_raw = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n{2,}", clean_raw.strip())
    segments: List[Dict[str, Any]] = []

    for blk in blocks:
        lines = [ln.strip() for ln in blk.split("\n") if ln.strip()]
        if not lines:
            continue
        if lines[0].upper().startswith("WEBVTT") or lines[0].upper().startswith("NOTE"):
            continue

        time_line_idx = -1
        for i, ln in enumerate(lines):
            if "-->" in ln:
                time_line_idx = i
                break
        if time_line_idx < 0:
            continue

        t_parts = lines[time_line_idx].split("-->", 1)
        st = _parse_timestamp_sec(t_parts[0].strip().split()[0])
        en = _parse_timestamp_sec(t_parts[1].strip().split()[0])
        if st is None or en is None:
            continue

        text_lines = lines[time_line_idx + 1:]
        joined = " ".join(text_lines)
        joined = _TAG_STRIP_RE.sub("", joined)
        joined = re.sub(r"\s+", " ", joined).strip()
        if not joined:
            continue

        idx = len(segments) + 1
        segments.append(
            {
                "transcript_id": f"TRN:{idx:03d}",
                "start_time_sec": st,
                "end_time_sec": max(st, en),
                "lang": lang,
                "source": source,
                "text": joined,
            }
        )

    return segments


def extract_subtitles(video_path: str) -> Optional[Dict[str, Any]]:
    """
    Zero-AI-cost subtitle extraction (< 50 ms):
    1. Checks sidecar `.srt` / `.vtt` files next to `video_path`.
    2. Falls back to extracting an embedded subtitle track via `ffmpeg`.
    """
    if not isinstance(video_path, str) or not os.path.isfile(video_path):
        return None

    stem, _ = os.path.splitext(video_path)
    sidecar_candidates = [
        (f"{stem}.srt", "sub"),
        (f"{stem}.vtt", "sub"),
        (f"{stem}.en.srt", "en"),
        (f"{stem}.ar.srt", "ar"),
        (f"{stem}.en.vtt", "en"),
        (f"{stem}.ar.vtt", "ar"),
    ]
    for path_cand, lang_hint in sidecar_candidates:
        if os.path.isfile(path_cand):
            try:
                raw = open(path_cand, "r", encoding="utf-8-sig", errors="replace").read()
                segs = parse_srt_vtt(raw, lang=lang_hint, source="subtitle_sidecar")
                if segs:
                    return {
                        "has_transcript": True,
                        "source": "subtitle_sidecar",
                        "language": lang_hint,
                        "segments": segs,
                    }
            except OSError:
                continue

    ffmpeg = resolve_ffmpeg_exe()
    if not ffmpeg:
        return None

    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-i",
        video_path,
        "-map",
        "0:s:0",
        "-f",
        "srt",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False, timeout=15)
        if proc.returncode == 0 and proc.stdout:
            raw = proc.stdout.decode("utf-8", errors="replace")
            segs = parse_srt_vtt(raw, lang="sub", source="subtitle_embedded")
            if segs:
                return {
                    "has_transcript": True,
                    "source": "subtitle_embedded",
                    "language": "sub",
                    "segments": segs,
                }
    except Exception as exc:
        logger.debug("Embedded subtitle probe skipped (%s).", exc)

    return None


def _panns_detected_speech(pre_audio: Optional[Dict[str, Any]]) -> bool:
    """Returns False only when PANNs ran cleanly and confirmed zero speech across all audio windows."""
    if not pre_audio or not pre_audio.get("has_audio"):
        return True
    windows = pre_audio.get("decoded_windows") or []
    if not windows:
        return True
    for w in windows:
        if w.get("is_silent"):
            continue
        groups = w.get("groups") or {}
        if float(groups.get("speech", 0.0)) >= 0.12:
            return True
        for tag_name, score in w.get("tags") or []:
            if tag_name in _SPEECH_TAGS and float(score) >= 0.12:
                return True
    return False


def _detect_stt_compute_device() -> Tuple[str, str]:
    """
    Detects native NVIDIA CUDA support for `faster-whisper` (`CTranslate2`) WITHOUT PyTorch.
    Preloads PyPI CUDA 12 DLLs first so `cublas64_12.dll` / `cudnn64_9.dll` are resolved cleanly.
    """
    from .config import detect_hardware_profile, preload_cuda_dlls

    if os.environ.get("IMGSTD_ORT_CPU_ONLY", "").strip().lower() in ("1", "true", "yes"):
        return "cpu", "int8"

    preload_cuda_dlls()
    try:
        import ctranslate2
        if int(ctranslate2.get_cuda_device_count()) > 0:
            return "cuda", "float16"
    except Exception:
        pass

    hw = detect_hardware_profile()
    if hw.get("has_cuda"):
        return "cuda", "float16"
    return "cpu", "int8"


def ensure_stt_model_ready(
    model_size: str = "tiny",
    auto_install_deps: bool = True,
    quiet: bool = False,
) -> Dict[str, Any]:
    """
    Ensures `faster-whisper` is installed and pre-downloads/caches the chosen STT model
    (default: `tiny`, ~75 MB) inside `weights/faster_whisper` for instant offline `--stt` runs.
    """
    from .config import _auto_install_python_deps, detect_hardware_profile, get_weights_root

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        if auto_install_deps:
            import importlib.metadata as md

            had_gpu_ort = False
            for dist_name in ("onnxruntime-directml", "onnxruntime-gpu", "onnxruntime-rocm"):
                try:
                    md.distribution(dist_name)
                    had_gpu_ort = True
                    break
                except md.PackageNotFoundError:
                    pass

            if had_gpu_ort:
                # Never let faster-whisper pull CPU `onnxruntime` over an installed GPU ORT runtime
                # (works even when onnxruntime DLLs are already loaded in sys.modules on Windows).
                _auto_install_python_deps(
                    ["ctranslate2>=4.0,<5", "huggingface-hub>=0.21", "tokenizers>=0.19,<1", "av>=11", "tqdm"],
                    quiet=quiet,
                )
                _auto_install_python_deps(["faster-whisper>=1.2.0"], quiet=quiet, no_deps=True)
            else:
                _auto_install_python_deps(["faster-whisper>=1.2.0"], quiet=quiet)

            from faster_whisper import WhisperModel
        else:
            raise RuntimeError(
                "Optional STT requires 'faster-whisper'. Install with: pip install \"imgstd[stt]\" "
                "(or pip install faster-whisper)."
            ) from exc

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    device, compute_type = _detect_stt_compute_device()
    dl_root = os.path.join(get_weights_root(), "faster_whisper")
    os.makedirs(dl_root, exist_ok=True)
    cache_key = (model_size, device, compute_type)

    if cache_key not in _WHISPER_MODEL_CACHE:
        if not quiet:
            print(f"[*] Downloading & caching faster-whisper '{model_size}' ({device}/{compute_type})...", flush=True)
        try:
            model = WhisperModel(model_size, device=device, compute_type=compute_type, download_root=dl_root)
        except Exception:
            if device == "cuda":
                device, compute_type = "cpu", "int8"
                cache_key = (model_size, device, compute_type)
                model = WhisperModel(model_size, device=device, compute_type=compute_type, download_root=dl_root)
            else:
                raise
        _WHISPER_MODEL_CACHE[cache_key] = model

    return {
        "model_id": f"faster-whisper-{model_size}",
        "status": f"ready ({device}/{compute_type})",
        "device": device,
        "compute_type": compute_type,
        "path": dl_root,
    }


def _extract_panns_speech_windows(
    pre_audio: Optional[Dict[str, Any]],
    min_score: float = 0.22,
    pad_sec: float = 0.5,
    merge_gap_sec: float = 1.5,
) -> Optional[List[Tuple[float, float]]]:
    """
    Extracts merged `(start_sec, end_sec)` speech candidate windows from PANNs `decoded_windows`.
    Returns `None` if no PANNs window metadata is available (so caller falls back to Silero VAD).
    """
    if not pre_audio or not pre_audio.get("has_audio"):
        return None
    windows = pre_audio.get("decoded_windows") or []
    if not windows:
        return None

    raw_spans: List[Tuple[float, float]] = []
    for w in windows:
        if w.get("is_silent"):
            continue
        groups = w.get("groups") or {}
        has_speech = float(groups.get("speech", 0.0)) >= min_score
        if not has_speech:
            for tag_name, score in w.get("tags") or []:
                if tag_name in _SPEECH_TAGS and float(score) >= min_score:
                    has_speech = True
                    break
        if has_speech:
            st = max(0.0, float(w.get("start_sec", 0.0)) - pad_sec)
            en = max(st, float(w.get("end_sec", st)) + pad_sec)
            raw_spans.append((st, en))

    if not raw_spans:
        return None

    raw_spans.sort(key=lambda x: x[0])
    merged: List[Tuple[float, float]] = [raw_spans[0]]
    for st, en in raw_spans[1:]:
        prev_st, prev_en = merged[-1]
        if st <= prev_en + merge_gap_sec:
            merged[-1] = (prev_st, max(prev_en, en))
        else:
            merged.append((st, en))
    return merged


def transcribe_audio_faster_whisper(
    video_path: str,
    model_size: str = "tiny",
    language: Optional[str] = None,
    auto_install_deps: bool = False,
    quiet: bool = False,
    speech_windows: Optional[List[Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """
    Opt-in ultra-fast STT via `faster-whisper` (`CTranslate2`, zero PyTorch):
    Uses `int8` on CPU / `float16` on CUDA, greedy `beam_size=1`.
    When `speech_windows` from PANNs are supplied, transcribes each candidate speech
    window directly with `vad_filter=False` so loud music/action audio cannot drop
    dialogue or cause cross-gap timestamp collapse.
    """
    ready = ensure_stt_model_ready(model_size=model_size, auto_install_deps=auto_install_deps, quiet=quiet)
    device = ready.get("device", "cpu")
    compute_type = ready.get("compute_type", "int8")
    model = _WHISPER_MODEL_CACHE.get((model_size, device, compute_type)) or _WHISPER_MODEL_CACHE[(model_size, "cpu", "int8")]

    from .audio_panns import extract_audio_pcm_ffmpeg

    # Decode 16kHz mono float32 PCM via ffmpeg so faster-whisper never calls PyAV (av.open)
    audio_input: Any = video_path
    pcm_16k = extract_audio_pcm_ffmpeg(video_path, sample_rate=16000)
    if pcm_16k is not None and len(pcm_16k) > 0:
        audio_input = pcm_16k

    det_lang: str = language or "auto"
    segments: List[Dict[str, Any]] = []

    def _is_hallucination(seg: Any) -> bool:
        no_sp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        avg_lp = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
        return no_sp > 0.75 and avg_lp < -1.0

    if speech_windows and pcm_16k is not None and len(pcm_16k) > 0:
        sr = 16000
        total_len = len(pcm_16k)
        total_dur = total_len / float(sr)
        for w_st, w_en in speech_windows:
            c_st = max(0.0, min(total_dur, float(w_st)))
            c_en = max(c_st, min(total_dur, float(w_en)))
            s0 = int(round(c_st * sr))
            s1 = int(round(c_en * sr))
            if s1 - s0 < int(0.15 * sr):
                continue
            chunk = pcm_16k[s0:s1]
            raw_segments, info = model.transcribe(
                chunk,
                beam_size=1,
                vad_filter=False,
                language=language,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
            )
            if det_lang == "auto":
                info_lang = getattr(info, "language", None)
                if info_lang:
                    det_lang = str(info_lang)
            for seg in raw_segments:
                if _is_hallucination(seg):
                    continue
                txt = re.sub(r"\s+", " ", str(getattr(seg, "text", "") or "")).strip()
                if not txt:
                    continue
                idx = len(segments) + 1
                st = round(max(c_st, min(c_en, c_st + float(getattr(seg, "start", 0.0)))), 2)
                en = round(max(st, min(c_en, c_st + float(getattr(seg, "end", 0.0)))), 2)
                segments.append(
                    {
                        "transcript_id": f"TRN:{idx:03d}",
                        "start_time_sec": st,
                        "end_time_sec": en,
                        "lang": str(det_lang),
                        "source": f"faster-whisper:{model_size}",
                        "text": txt,
                    }
                )
    else:
        raw_segments, info = model.transcribe(
            audio_input,
            beam_size=1,
            vad_filter=True,
            vad_parameters={"threshold": 0.25, "min_silence_duration_ms": 350, "speech_pad_ms": 250},
            language=language,
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
        )
        det_lang = str(getattr(info, "language", None) or language or "auto")
        for seg in raw_segments:
            if _is_hallucination(seg):
                continue
            txt = re.sub(r"\s+", " ", str(getattr(seg, "text", "") or "")).strip()
            if not txt:
                continue
            idx = len(segments) + 1
            st = round(float(getattr(seg, "start", 0.0)), 2)
            en = round(max(st, float(getattr(seg, "end", st))), 2)
            segments.append(
                {
                    "transcript_id": f"TRN:{idx:03d}",
                    "start_time_sec": st,
                    "end_time_sec": en,
                    "lang": str(det_lang),
                    "source": f"faster-whisper:{model_size}",
                    "text": txt,
                }
            )

    return {
        "has_transcript": bool(segments),
        "source": f"faster-whisper:{model_size}",
        "language": str(det_lang),
        "segments": segments,
    }


def extract_video_transcript(
    video_path: str,
    enable_stt: bool = False,
    stt_model: str = "tiny",
    stt_lang: Optional[str] = None,
    allow_subtitles: bool = True,
    pre_audio: Optional[Dict[str, Any]] = None,
    auto_install_deps: bool = False,
    quiet: bool = False,
) -> Dict[str, Any]:
    """
    Two-tier transcript extractor:
    1. Always extracts sidecar/embedded subtitles first (zero AI cost) when `allow_subtitles=True`.
    2. Runs opt-in `faster-whisper` only when `enable_stt=True` and PANNs did not rule out speech.
    """
    if allow_subtitles:
        sub_res = extract_subtitles(video_path)
        if sub_res and sub_res.get("has_transcript"):
            return sub_res

    if not enable_stt:
        return {"has_transcript": False, "source": "disabled", "language": "", "segments": []}

    if not _panns_detected_speech(pre_audio):
        return {"has_transcript": False, "source": "skipped_no_speech", "language": "", "segments": []}

    speech_windows = _extract_panns_speech_windows(pre_audio)
    return transcribe_audio_faster_whisper(
        video_path,
        model_size=stt_model,
        language=stt_lang,
        auto_install_deps=auto_install_deps,
        quiet=quiet,
        speech_windows=speech_windows,
    )
