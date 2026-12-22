"""
VIDSTD Audio Analysis & Multimodal Fusion Engine (`PANNs MobileNetV2` ONNX + `ffmpeg` + Rust).

Zero-PyTorch runtime after first ONNX export:
  1. Streams audio strictly via `ffmpeg` (`32 kHz`, mono, `f32le`) — no PyAV dependency.
  2. Computes Log-Mel Spectrogram (`64` Slaney Mel bins) in Rust (`_imgstd_rs.compute_log_mel_rs`).
  3. Runs `PANNs MobileNetV2` (527 AudioSet classes) via `onnxruntime` on CPU.
  4. Maps noisy raw AudioSet predictions into clean foreground events (`AUD_EVT`) and fuses
     audio + visual scene context to eliminate smoky/dark visual hallucinations.
"""

from __future__ import annotations

import csv
import logging
import os
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ._rust_bridge import RUST_ACCEL
from .config import get_weights_root

logger = logging.getLogger("imgstd.audio")

PANNS_SAMPLE_RATE = 32000
PANNS_N_FFT = 1024
PANNS_HOP_SIZE = 320
PANNS_N_MELS = 64
PANNS_FMIN = 50.0
PANNS_FMAX = 14000.0

PANNS_WEIGHTS_URL = (
    "https://zenodo.org/records/3987831/files/MobileNetV2_mAP%3D0.383.pth?download=1"
)
PANNS_PTH_SHA256 = "22437af9eb5ed1854b5ad285b4a17d5fc566f1a3b23df40db5541f5705ca340f"
AUDIOSET_CSV_URL = (
    "https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv"
)
AUDIOSET_CSV_SHA256 = "cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429"
MAX_PANNS_DOWNLOAD_BYTES = 100 * 1024 * 1024

# High-value foreground semantic groups mapped across all major AudioSet 527 domains
_AUDIO_SEMANTIC_GROUPS: Dict[str, Tuple[str, ...]] = {
    "explosion": ("Explosion", "Boom", "Fireworks"),
    "gunfire": ("Gunshot, gunfire", "Machine gun", "Artillery fire", "Fusillade"),
    "helicopter": ("Helicopter",),
    "aircraft": (
        "Aircraft",
        "Fixed-wing aircraft, airplane",
        "Jet engine",
        "Propeller, airscrew",
        "Aircraft engine",
    ),
    "fire": ("Fire", "Crackling"),
    "siren": (
        "Siren",
        "Civil defense siren",
        "Police car (siren)",
        "Ambulance (siren)",
        "Fire engine, fire truck (siren)",
        "Alarm",
        "Buzzer",
        "Emergency vehicle",
    ),
    "crash": ("Crash", "Smash, crash", "Breaking", "Shatter"),
    "speech": (
        "Speech",
        "Conversation",
        "Narration, monologue",
        "Male speech, man speaking",
        "Female speech, woman speaking",
        "Child speech, kid speaking",
        "Laughter",
        "Whispering",
    ),
    "scream_shout": ("Screaming", "Shout", "Yell", "Battle cry", "Groan", "Crying, sobbing"),
    "crowd_sports": ("Crowd", "Cheering", "Applause", "Chatter", "Whistle", "Referee whistle"),
    "traffic_street": (
        "Vehicle",
        "Motor vehicle (road)",
        "Car",
        "Truck",
        "Bus",
        "Motorcycle",
        "Engine",
        "Horn",
        "Car alarm",
        "Accelerating, revving, vroom",
        "Tire squeal",
        "Skidding",
        "Traffic noise, roadway noise",
        "Train",
        "Railroad car, train wagon",
    ),
    "music": (
        "Music",
        "Musical instrument",
        "Orchestra",
        "Drum",
        "Guitar",
        "Piano",
        "Singing",
        "Choir",
        "Soundtrack music",
        "Electronic music",
    ),
    "nature_weather": ("Rain", "Thunder", "Thunderstorm", "Wind", "Water", "Ocean", "Waves, surf", "Stream", "Waterfall"),
    "animal": (
        "Dog",
        "Bark",
        "Cat",
        "Meow",
        "Bird",
        "Bird vocalization, bird call, bird song",
        "Horse",
        "Livestock, farm animals, working animals",
    ),
    "work_home": (
        "Typing",
        "Computer keyboard",
        "Tools",
        "Power tool",
        "Sawing",
        "Hammer",
        "Frying (food)",
        "Sizzle",
        "Boiling",
        "Water tap, faucet",
        "Dishes, pots, and pans",
        "Cutlery, silverware",
    ),
}

_SUPPRESSED_GENERIC_TAGS = {
    "Inside, small room",
    "Inside, large room or hall",
    "Outside, urban or manmade",
    "Outside, rural or natural",
    "Noise",
    "Static",
    "White noise",
    "Pink noise",
    "Sound effect",
    "Silence",
}


def resolve_ffmpeg_exe() -> Optional[str]:
    """Locate `ffmpeg` executable from PATH or `imageio_ffmpeg` fallback."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        cand = imageio_ffmpeg.get_ffmpeg_exe()
        if cand and os.path.exists(cand):
            return cand
    except Exception:
        pass
    return None


def extract_audio_pcm_ffmpeg(
    video_path: str,
    sample_rate: int = PANNS_SAMPLE_RATE,
) -> Optional[np.ndarray]:
    """
    Decode the primary audio stream of `video_path` strictly using `ffmpeg`
    into a 1D `float32` mono PCM NumPy array in `[-1.0, 1.0]`.
    Returns `None` if `ffmpeg` is missing or the file has no audio stream.
    """
    if not isinstance(video_path, str) or not os.path.exists(video_path):
        return None
    ffmpeg = resolve_ffmpeg_exe()
    if not ffmpeg:
        logger.warning("ffmpeg executable not found; skipping audio extraction.")
        return None

    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-i",
        video_path,
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(int(sample_rate)),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False, timeout=300)
        if proc.returncode != 0 or not proc.stdout:
            return None
        n_bytes = len(proc.stdout) - (len(proc.stdout) % 4)
        if n_bytes < 4:
            return None
        pcm = np.frombuffer(proc.stdout[:n_bytes], dtype="<f4").copy()
        return pcm
    except Exception as exc:
        logger.warning("ffmpeg PCM audio extraction failed (%s).", exc)
        return None


def iter_audio_pcm_chunks_ffmpeg(
    video_path: str,
    sample_rate: int = PANNS_SAMPLE_RATE,
    chunk_sec: float = 20.0,
    overlap_sec: float = 2.0,
):
    """
    Streams decoded mono float32 PCM from `ffmpeg` in constant O(1) memory chunks.
    Yields `(chunk_start_sec, pcm_chunk)` so multi-hour videos never load full PCM into RAM.
    """
    if not isinstance(video_path, str) or not os.path.exists(video_path):
        return
    ffmpeg = resolve_ffmpeg_exe()
    if not ffmpeg:
        return

    sr = int(sample_rate)
    step_samples = max(sr, int(round(max(2.0, chunk_sec) * sr)))
    overlap_samples = max(0, int(round(max(0.0, overlap_sec) * sr)))
    read_bytes = step_samples * 4

    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-i",
        video_path,
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    proc = None
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if proc.stdout is None:
            return

        tail = np.empty(0, dtype=np.float32)
        emitted_samples = 0
        carry_raw = b""
        while True:
            raw = proc.stdout.read(read_bytes)
            if not raw:
                break
            if carry_raw:
                raw = carry_raw + raw
                carry_raw = b""
            rem = len(raw) % 4
            if rem:
                carry_raw = raw[-rem:]
                raw = raw[:-rem]
            if not raw:
                continue
            new_pcm = np.frombuffer(raw, dtype="<f4").copy()
            if len(tail) > 0:
                chunk_pcm = np.concatenate([tail, new_pcm])
                chunk_start_sec = (emitted_samples - len(tail)) / float(sr)
            else:
                chunk_pcm = new_pcm
                chunk_start_sec = emitted_samples / float(sr)
            emitted_samples += len(new_pcm)
            yield chunk_start_sec, chunk_pcm
            if overlap_samples > 0:
                tail = chunk_pcm[-overlap_samples:].copy() if len(chunk_pcm) > overlap_samples else chunk_pcm.copy()
            else:
                tail = np.empty(0, dtype=np.float32)
    except Exception as exc:
        logger.warning("Streaming ffmpeg PCM audio extraction failed (%s).", exc)
    finally:
        if proc is not None:
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
                proc.wait(timeout=10)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def extract_encoded_audio_ffmpeg(video_path: str) -> Tuple[bool, Optional[bytes], Optional[str]]:
    """
    Extract AAC ADTS audio container bytes from `video_path` using `ffmpeg`
    (zero PyAV dependency) for optional `[AUD]` embedding in lossless VIDSTD streams.
    """
    if not isinstance(video_path, str) or not os.path.exists(video_path):
        return False, None, None
    ffmpeg = resolve_ffmpeg_exe()
    if not ffmpeg:
        return False, None, None

    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-i",
        video_path,
        "-vn",
        "-sn",
        "-dn",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-f",
        "adts",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False, timeout=300)
        if proc.returncode != 0 or not proc.stdout:
            return False, None, None
        return True, proc.stdout, "adts"
    except Exception:
        return False, None, None


def has_audio_stream_ffmpeg(video_path: str) -> bool:
    """Fast probe checking whether `video_path` contains at least one decodable audio stream."""
    if not isinstance(video_path, str) or not os.path.exists(video_path):
        return False
    ffmpeg = resolve_ffmpeg_exe()
    if not ffmpeg:
        return False
    cmd = [
        ffmpeg, "-nostdin", "-hide_banner", "-v", "error",
        "-i", video_path, "-map", "0:a:0", "-t", "0.05", "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False, timeout=5)
        return proc.returncode == 0
    except Exception:
        return False


def compute_log_mel_spectrogram(
    pcm: np.ndarray,
    sample_rate: int = PANNS_SAMPLE_RATE,
) -> np.ndarray:
    """Compute PANNs-compatible `(T, 64)` `float32` Log-Mel Spectrogram via Rust (or NumPy fallback)."""
    pcm_f32 = np.ascontiguousarray(pcm, dtype=np.float32).ravel()
    if RUST_ACCEL is not None and hasattr(RUST_ACCEL, "compute_log_mel_rs"):
        return RUST_ACCEL.compute_log_mel_rs(
            pcm_f32, None, sample_rate, PANNS_N_FFT, PANNS_HOP_SIZE, PANNS_N_MELS, PANNS_FMIN, PANNS_FMAX
        )

    # Pure-NumPy fallback
    n_fft = PANNS_N_FFT
    hop = PANNS_HOP_SIZE
    pad = n_fft // 2
    padded = np.pad(pcm_f32, pad, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop]
    window = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft))).astype(np.float32)
    spec = np.fft.rfft(frames * window[None, :], axis=1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    mel_w = _build_slaney_mel_np(sample_rate, n_fft, PANNS_N_MELS, PANNS_FMIN, PANNS_FMAX)
    mel = np.maximum(power @ mel_w, 1e-10)
    return (10.0 * np.log10(mel)).astype(np.float32)


def _build_slaney_mel_np(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    def hz_to_mel(f):
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-12) / min_log_hz) / logstep, f / f_sp)

    def mel_to_hz(m):
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)

    m_pts = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fftfreqs = np.linspace(0, sr / 2.0, n_fft // 2 + 1)
    n_bins = n_fft // 2 + 1
    w = np.zeros((n_bins, n_mels), dtype=np.float32)
    for m in range(n_mels):
        fl, fc, fr = m_pts[m], m_pts[m + 1], m_pts[m + 2]
        enorm = 2.0 / (fr - fl) if fr > fl else 0.0
        lower = (fftfreqs - fl) / max(fc - fl, 1e-12)
        upper = (fr - fftfreqs) / max(fr - fc, 1e-12)
        w[:, m] = np.maximum(0.0, np.minimum(lower, upper)) * enorm
    return w


def _load_audioset_labels(csv_path: str) -> List[str]:
    labels = [""] * 527
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx = int(row["index"])
            if 0 <= idx < 527:
                labels[idx] = row["display_name"]
    return labels


def _export_panns_mobilenetv2_onnx(pth_path: str, onnx_path: str) -> None:
    """One-time PyTorch -> ONNX exporter for PANNs MobileNetV2 (never imported at inference time)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _InvertedResidual(nn.Module):
        def __init__(self, inp: int, oup: int, stride: int, expand_ratio: int):
            super().__init__()
            self.use_res_connect = (stride == 1 and inp == oup)
            hidden_dim = round(inp * expand_ratio)
            if expand_ratio == 1:
                self.conv = nn.Sequential(
                    nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, groups=hidden_dim, bias=False),
                    nn.AvgPool2d(stride) if stride > 1 else nn.Identity(),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True),
                    nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(oup),
                )
            else:
                self.conv = nn.Sequential(
                    nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True),
                    nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, groups=hidden_dim, bias=False),
                    nn.AvgPool2d(stride) if stride > 1 else nn.Identity(),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True),
                    nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(oup),
                )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.use_res_connect:
                return x + self.conv(x)
            return self.conv(x)

    class _MobileNetV2LogMelONNX(nn.Module):
        def __init__(self, classes_num: int = 527):
            super().__init__()
            self.bn0 = nn.BatchNorm2d(64)
            settings = [
                (1, 16, 1, 1),
                (6, 24, 2, 2),
                (6, 32, 3, 2),
                (6, 64, 4, 2),
                (6, 96, 3, 2),
                (6, 160, 3, 1),
                (6, 320, 1, 1),
            ]
            in_ch = 32
            features: List[nn.Module] = [
                nn.Sequential(
                    nn.Conv2d(1, in_ch, 3, 1, 1, bias=False),
                    nn.AvgPool2d(2),
                    nn.BatchNorm2d(in_ch),
                    nn.ReLU6(inplace=True),
                )
            ]
            for t, c_out, n, s in settings:
                for i in range(n):
                    features.append(_InvertedResidual(in_ch, c_out, s if i == 0 else 1, t))
                    in_ch = c_out
            features.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, 1280, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(1280),
                    nn.ReLU6(inplace=True),
                )
            )
            self.features = nn.Sequential(*features)
            self.fc1 = nn.Linear(1280, 1024, bias=True)
            self.fc_audioset = nn.Linear(1024, classes_num, bias=True)

        def forward(self, logmel: torch.Tensor) -> torch.Tensor:
            # Input: [B, 1, T, 64]
            x = logmel.transpose(1, 3)
            x = self.bn0(x)
            x = x.transpose(1, 3)
            x = self.features(x)
            x = torch.mean(x, dim=3)
            x1 = torch.amax(x, dim=2)
            x2 = torch.mean(x, dim=2)
            x = F.relu(self.fc1(x1 + x2))
            return torch.sigmoid(self.fc_audioset(x))

    ckpt = torch.load(pth_path, map_location="cpu", weights_only=True)
    raw_sd = ckpt.get("model", ckpt)
    backbone_sd = {
        k: v
        for k, v in raw_sd.items()
        if not k.startswith("spectrogram_extractor.") and not k.startswith("logmel_extractor.")
    }
    model = _MobileNetV2LogMelONNX(classes_num=527)
    model.load_state_dict(backbone_sd, strict=True)
    model.eval()

    dummy = torch.zeros((1, 1, 201, 64), dtype=torch.float32)
    tmp_onnx = f"{onnx_path}.tmp"
    torch.onnx.export(
        model,
        dummy,
        tmp_onnx,
        input_names=["logmel"],
        output_names=["probs"],
        dynamic_axes={"logmel": {0: "batch", 2: "time"}, "probs": {0: "batch"}},
        opset_version=14,
        dynamo=False,
    )
    os.replace(tmp_onnx, onnx_path)


def _sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_verified(url: str, dest_path: str, expected_sha256: str, max_bytes: int = MAX_PANNS_DOWNLOAD_BYTES) -> None:
    """Downloads HTTPS asset into temp file with size cap and mandatory SHA-256 verification."""
    import urllib.request
    if not url.startswith("https://"):
        raise ValueError(f"Refusing insecure non-HTTPS download URL: {url}")
    tmp_path = f"{dest_path}.{os.getpid()}.tmp"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "vidstd/1.0"})
        total = 0
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise RuntimeError(f"Download from '{url}' exceeded safety size limit ({max_bytes} bytes).")
                out.write(chunk)
        actual = _sha256_file(tmp_path)
        if actual.lower() != expected_sha256.lower():
            raise RuntimeError(
                f"SHA-256 verification failed for '{os.path.basename(dest_path)}': "
                f"expected {expected_sha256}, got {actual}"
            )
        os.replace(tmp_path, dest_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def ensure_panns_assets(weights_dir: Optional[str] = None, quiet: bool = False) -> Tuple[str, str]:
    """Ensure `panns_mobilenetv2.onnx` and `class_labels_indices.csv` exist locally with SHA-256 verification."""
    root = weights_dir or get_weights_root()
    panns_dir = os.path.join(root, "panns_mobilenetv2")
    os.makedirs(panns_dir, exist_ok=True)
    onnx_path = os.path.join(panns_dir, "panns_mobilenetv2.onnx")
    csv_path = os.path.join(panns_dir, "class_labels_indices.csv")
    pth_path = os.path.join(panns_dir, "MobileNetV2_mAP=0.383.pth")

    if not os.path.exists(csv_path):
        if not quiet:
            print("[*] Downloading & verifying AudioSet 527-class labels for PANNs...", flush=True)
        _download_verified(AUDIOSET_CSV_URL, csv_path, AUDIOSET_CSV_SHA256, max_bytes=1024 * 1024)

    if not os.path.exists(onnx_path):
        if not os.path.exists(pth_path):
            if not quiet:
                print("[*] Downloading & verifying PANNs MobileNetV2 audio weights (~20 MB)...", flush=True)
            _download_verified(PANNS_WEIGHTS_URL, pth_path, PANNS_PTH_SHA256, max_bytes=MAX_PANNS_DOWNLOAD_BYTES)
        elif _sha256_file(pth_path).lower() != PANNS_PTH_SHA256.lower():
            raise RuntimeError(f"Existing PANNs checkpoint '{pth_path}' failed SHA-256 check.")

        if not quiet:
            print("[*] Exporting PANNs MobileNetV2 to ONNX (one-time cache)...", flush=True)
        _export_panns_mobilenetv2_onnx(pth_path, onnx_path)

    return onnx_path, csv_path


class PANNsAudioAnalyzer:
    """Singleton ONNXRuntime audio event tagger using PANNs MobileNetV2."""

    def __init__(self, weights_dir: Optional[str] = None):
        import onnxruntime as ort
        from .config import create_ort_session

        onnx_path, csv_path = ensure_panns_assets(weights_dir=weights_dir, quiet=False)
        self.labels = _load_audioset_labels(csv_path)
        sess_opts = ort.SessionOptions()
        sess_opts.inter_op_num_threads = 1
        sess_opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
        sess_opts.log_severity_level = 3
        self.session = create_ort_session(onnx_path, sess_options=sess_opts)
        self.input_name = self.session.get_inputs()[0].name
        self._label_to_group: Dict[str, str] = {}
        for grp, names in _AUDIO_SEMANTIC_GROUPS.items():
            for nm in names:
                self._label_to_group[nm] = grp

    def predict_batch_logmel(self, logmel_batch: np.ndarray) -> np.ndarray:
        """Run batched ONNX inference on `[B, 1, T, 64]` float32 log-mel spectrograms -> `[B, 527]`."""
        arr = np.ascontiguousarray(logmel_batch, dtype=np.float32)
        return self.session.run(None, {self.input_name: arr})[0]

    def decode_window_tags(
        self,
        probs: np.ndarray,
        rms: float = 1.0,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """Convert `[527]` probability vector into filtered human-clear semantic groups and top tags."""
        if rms < 1e-4:
            return {
                "is_silent": True,
                "tags": [],
                "groups": {},
                "summary": "Silence / Quiet",
            }

        top_indices = np.argsort(probs)[::-1][:20]
        selected_tags: List[Tuple[str, float]] = []
        group_scores: Dict[str, float] = {}

        for idx in top_indices:
            p = float(probs[idx])
            lbl = self.labels[idx]
            if not lbl or lbl in _SUPPRESSED_GENERIC_TAGS:
                continue
            grp = self._label_to_group.get(lbl)

            # Calibrated per-category thresholds to avoid noisy false positives
            min_p = 0.28 if grp in ("speech", "music") else (0.16 if grp else 0.30)
            if p < min_p:
                continue

            selected_tags.append((lbl, round(p, 2)))
            if grp:
                group_scores[grp] = max(group_scores.get(grp, 0.0), round(p, 2))
            if len(selected_tags) >= top_k and len(group_scores) >= 2:
                break

        selected_tags = selected_tags[:top_k]
        if not selected_tags:
            summary = "Ambient background audio"
        else:
            summary = ", ".join(f"{name} ({score:.2f})" for name, score in selected_tags)

        return {
            "is_silent": False,
            "tags": selected_tags,
            "groups": group_scores,
            "summary": summary,
        }


_ANALYZER_INSTANCE: Optional[PANNsAudioAnalyzer] = None


def get_panns_analyzer(weights_dir: Optional[str] = None) -> PANNsAudioAnalyzer:
    global _ANALYZER_INSTANCE
    if _ANALYZER_INSTANCE is None:
        _ANALYZER_INSTANCE = PANNsAudioAnalyzer(weights_dir=weights_dir)
    return _ANALYZER_INSTANCE


def analyze_audio_track(
    video_path: str,
    window_sec: float = 2.0,
    hop_sec: float = 1.0,
) -> Dict[str, Any]:
    """
    Pre-analyze the audio track ONCE in O(1) streaming RAM via `ffmpeg` + Rust Log-Mel + `PANNs MobileNetV2 ONNX`.
    Returns sliding-window predictions plus `peak_times` (timestamps of strong foreground
    audio peaks so the video loop can also inspect the visual frame at those exact moments).
    """
    mel_fps = float(PANNS_SAMPLE_RATE) / float(PANNS_HOP_SIZE)
    win_mel = max(64, int(round(window_sec * mel_fps)))
    win_samples = max(PANNS_N_FFT, int(round(window_sec * PANNS_SAMPLE_RATE)))
    fg_peak_groups = {"explosion", "gunfire", "crash", "fire", "siren", "helicopter", "scream_shout", "crowd_sports"}

    analyzer: Optional[PANNsAudioAnalyzer] = None
    decoded_windows: List[Dict[str, Any]] = []
    peak_times: List[float] = []
    total_audio_sec = 0.0
    next_win_t = 0.0
    had_any_audio = False

    for chunk_start_sec, chunk_pcm in iter_audio_pcm_chunks_ffmpeg(
        video_path,
        sample_rate=PANNS_SAMPLE_RATE,
        chunk_sec=20.0,
        overlap_sec=max(window_sec, 2.0),
    ):
        if len(chunk_pcm) < PANNS_N_FFT:
            continue
        had_any_audio = True
        chunk_dur = len(chunk_pcm) / float(PANNS_SAMPLE_RATE)
        chunk_end_sec = chunk_start_sec + chunk_dur
        total_audio_sec = max(total_audio_sec, chunk_end_sec)

        if analyzer is None:
            analyzer = get_panns_analyzer()

        chunk_mel = compute_log_mel_spectrogram(chunk_pcm, sample_rate=PANNS_SAMPLE_RATE)
        chunk_mel_frames = chunk_mel.shape[0]

        win_starts_sec: List[float] = []
        win_rms: List[float] = []
        win_mels: List[np.ndarray] = []

        while next_win_t + window_sec <= chunk_end_sec + 1e-6 or (not decoded_windows and not win_starts_sec and chunk_dur < window_sec):
            local_t0 = max(0.0, next_win_t - chunk_start_sec)
            s0 = int(round(local_t0 * PANNS_SAMPLE_RATE))
            s1 = min(len(chunk_pcm), s0 + win_samples)
            if s0 >= len(chunk_pcm):
                break
            seg_pcm = chunk_pcm[s0:s1]
            rms_val = float(np.sqrt(np.mean(seg_pcm * seg_pcm))) if len(seg_pcm) > 0 else 0.0

            m0 = int(round(local_t0 * mel_fps))
            m1 = min(chunk_mel_frames, m0 + win_mel)
            mel_slice = chunk_mel[m0:m1]
            if mel_slice.shape[0] == 0:
                break
            if mel_slice.shape[0] < win_mel:
                mel_slice = np.pad(mel_slice, ((0, win_mel - mel_slice.shape[0]), (0, 0)), mode="edge")

            win_starts_sec.append(next_win_t)
            win_rms.append(rms_val)
            win_mels.append(mel_slice)
            next_win_t += hop_sec
            if chunk_dur < window_sec:
                break

        if not win_mels:
            continue

        batch_mels = np.stack(win_mels, axis=0)[:, None, :, :].astype(np.float32, copy=False)
        all_probs = []
        for start in range(0, len(win_mels), 32):
            all_probs.append(analyzer.predict_batch_logmel(batch_mels[start:start + 32]))
        probs_mat = np.concatenate(all_probs, axis=0)

        for wi in range(len(win_starts_sec)):
            dec = analyzer.decode_window_tags(probs_mat[wi], rms=win_rms[wi], top_k=3)
            st_s = round(win_starts_sec[wi], 2)
            en_s = round(min(total_audio_sec, win_starts_sec[wi] + window_sec), 2)
            mid_s = round((st_s + en_s) / 2.0, 2)
            dec["start_sec"] = st_s
            dec["end_sec"] = en_s
            dec["mid_sec"] = mid_s
            decoded_windows.append(dec)
            if not dec["is_silent"]:
                if any(dec["groups"].get(g, 0.0) >= 0.28 for g in fg_peak_groups):
                    peak_times.append(mid_s)

    if not had_any_audio or not decoded_windows:
        return {"has_audio": False, "decoded_windows": [], "peak_times": [], "duration_sec": 0.0}

    return {
        "has_audio": True,
        "duration_sec": round(total_audio_sec, 2),
        "decoded_windows": decoded_windows,
        "peak_times": peak_times,
    }


def aggregate_audio_for_scenes(
    audio_track: Dict[str, Any],
    scenes: List[Any],
    fps: float,
) -> Dict[str, Any]:
    """Align pre-computed PANNs windows cleanly to visual scenes using window midpoints."""
    if not audio_track.get("has_audio"):
        return {"has_audio": False, "scene_audio": {}, "audio_events": [], "duration_sec": 0.0}

    decoded_windows = audio_track["decoded_windows"]
    total_audio_sec = audio_track["duration_sec"]

    # 1. Aggregate audio evidence per visual scene using window midpoints to prevent edge leaks
    scene_audio: Dict[int, Dict[str, Any]] = {}
    for sc in scenes:
        sc_num = getattr(sc, "scene_num", None) or sc["scene_num"]
        st = getattr(sc, "start_time_sec", None)
        if st is None:
            st = sc["start_time_sec"]
        et = getattr(sc, "end_time_sec", None)
        if et is None:
            et = sc["end_time_sec"]
        eff_et = max(et, st + 0.5)

        matched = [
            w for w in decoded_windows
            if (st - 0.15) <= w.get("mid_sec", (w["start_sec"] + w["end_sec"]) / 2.0) <= (eff_et + 0.15)
        ]
        if not matched:
            matched = [
                w for w in decoded_windows
                if w["end_sec"] > st and w["start_sec"] < eff_et
            ]
        if not matched:
            continue

        if all(w["is_silent"] for w in matched):
            scene_audio[sc_num] = {
                "is_silent": True,
                "groups": {},
                "tags": [],
                "summary": "Quiet / Silence",
                "peak_event": None,
            }
            continue

        agg_groups: Dict[str, float] = {}
        tag_best: Dict[str, float] = {}
        peak_event: Optional[Tuple[float, str, float]] = None
        for w in matched:
            for grp, gsc in w["groups"].items():
                agg_groups[grp] = max(agg_groups.get(grp, 0.0), gsc)
            for tag_name, tsc in w["tags"]:
                tag_best[tag_name] = max(tag_best.get(tag_name, 0.0), tsc)
                if tag_name not in ("Speech", "Music", "Vehicle") and (
                    peak_event is None or tsc > peak_event[2]
                ):
                    mid_t = w.get("mid_sec", (w["start_sec"] + w["end_sec"]) / 2.0)
                    clamped_t = round(max(st, min(eff_et, mid_t)), 2)
                    peak_event = (clamped_t, tag_name, tsc)

        top_tags = sorted(tag_best.items(), key=lambda x: x[1], reverse=True)[:3]
        summary = ", ".join(f"{t} ({s:.2f})" for t, s in top_tags) if top_tags else "Ambient background audio"
        scene_audio[sc_num] = {
            "is_silent": False,
            "groups": agg_groups,
            "tags": top_tags,
            "summary": summary,
            "peak_event": peak_event,
        }

    # 2. Merge sliding windows into clean `AUD_EVT` timeline spans
    audio_events: List[Dict[str, Any]] = []
    curr_evt: Optional[Dict[str, Any]] = None

    def _dominant_key(w: Dict[str, Any]) -> Tuple[str, ...]:
        if w["is_silent"]:
            return ("SILENT",)
        if w["groups"]:
            # Priority-sorted top 2 semantic groups
            return tuple(sorted(k for k, _ in sorted(w["groups"].items(), key=lambda kv: kv[1], reverse=True)[:2]))
        if w["tags"]:
            return (w["tags"][0][0],)
        return ("AMBIENT",)

    for w in decoded_windows:
        key = _dominant_key(w)
        if key in (("SILENT",), ("AMBIENT",)):
            if curr_evt is not None:
                audio_events.append(curr_evt)
                curr_evt = None
            continue

        if curr_evt is not None and curr_evt["_key"] == key and w["start_sec"] <= curr_evt["end_time_sec"] + 0.5:
            curr_evt["end_time_sec"] = max(curr_evt["end_time_sec"], w["end_sec"])
            for t, s in w["tags"]:
                curr_evt["_tag_scores"][t] = max(curr_evt["_tag_scores"].get(t, 0.0), s)
        else:
            if curr_evt is not None:
                audio_events.append(curr_evt)
            curr_evt = {
                "_key": key,
                "start_time_sec": w["start_sec"],
                "end_time_sec": w["end_sec"],
                "dominant": "+".join(key),
                "_tag_scores": {t: s for t, s in w["tags"]},
            }

    if curr_evt is not None:
        audio_events.append(curr_evt)

    final_events: List[Dict[str, Any]] = []
    for idx, ev in enumerate(audio_events, 1):
        sf = int(round(ev["start_time_sec"] * fps))
        ef = int(round(ev["end_time_sec"] * fps))
        sorted_tags = sorted(ev["_tag_scores"].items(), key=lambda x: x[1], reverse=True)[:3]
        final_events.append({
            "audio_id": f"AUD:{idx:03d}",
            "start_frame": sf,
            "end_frame": max(sf, ef),
            "start_time_sec": round(ev["start_time_sec"], 2),
            "end_time_sec": round(ev["end_time_sec"], 2),
            "dominant": ev["dominant"],
            "tags_str": ", ".join(f"{t} ({s:.2f})" for t, s in sorted_tags),
        })

    return {
        "has_audio": True,
        "duration_sec": round(total_audio_sec, 2),
        "scene_audio": scene_audio,
        "audio_events": final_events,
    }


def analyze_video_audio_timeline(
    video_path: str,
    scenes: List[Any],
    fps: float,
    window_sec: float = 2.0,
    hop_sec: float = 1.0,
) -> Dict[str, Any]:
    """Convenience wrapper extracting audio track and aligning events to `scenes`."""
    track = analyze_audio_track(video_path, window_sec=window_sec, hop_sec=hop_sec)
    return aggregate_audio_for_scenes(track, scenes, fps=fps)


_BLANK_OR_DIGITAL_ENVS = (
    "clean studio backdrop",
    "digital software or game HUD",
    "printed document or title screen",
    "chart, presentation, or diagram",
)

# Indoor room guesses that CLIP sometimes emits on close-up metal, haze, or dark debris
_INDOOR_ROOM_ENVS = (
    "hospital, clinic, or laboratory",
    "classroom or lecture hall",
    "office, desk, or meeting room",
    "living room or home interior",
    "kitchen or dining area",
    "hallway, lobby, or staircase",
)

_STRONG_NON_INDOOR_GROUPS = (
    "explosion",
    "gunfire",
    "helicopter",
    "aircraft",
    "crash",
    "siren",
    "nature_weather",
    "traffic_street",
)

_NON_INDOOR_SUBJECT_HINTS = (
    "airplane",
    "helicopter",
    "rotorcraft",
    "spacecraft",
    "car",
    "truck",
    "bus",
    "train",
    "boat",
    "ship",
    "tank",
    "heavy machinery",
)

# Domain-agnostic environment grounding when CLIP mistakes an obscured real scene for blank/UI
_OUTDOOR_AUDIO_ENV_HINTS: Dict[str, str] = {
    "explosion": "active hazard or explosive scene",
    "gunfire": "active combat or firing environment",
    "siren": "emergency or urban street scene",
    "crash": "impact or collision scene",
    "fire": "fire-lit or smoky environment",
    "helicopter": "outdoor airspace or landing zone",
    "aircraft": "airfield or open sky setting",
    "traffic_street": "roadway or urban street environment",
    "nature_weather": "outdoor natural weather setting",
    "crowd_sports": "public venue or crowded gathering",
}

# Coarse-to-fine subject clarification using unmistakable acoustic emitters
_ACOUSTIC_SUBJECT_CLARIFIERS: Tuple[Tuple[str, float, Tuple[str, ...], str, Optional[str]], ...] = (
    ("helicopter", 0.18, ("futuristic spacecraft", "1 airplane", "airplane or jet", "airplane"), "helicopter or rotorcraft (audio-confirmed)", None),
    ("aircraft", 0.22, ("futuristic spacecraft",), "aircraft (audio-confirmed)", "helicopter"),
    ("music", 0.40, ("person speaking or presenting",), "musician or performer (audio-confirmed)", None),
)


def _classify_audio_mode(groups: Dict[str, float]) -> str:
    """Summarize active AudioSet groups into a clean, domain-neutral acoustic scene label."""
    if any(groups.get(k, 0.0) >= 0.20 for k in ("explosion", "gunfire", "siren", "crash", "scream_shout")):
        return "Action/Hazard"
    if groups.get("helicopter", 0.0) >= 0.18 or groups.get("aircraft", 0.0) >= 0.22:
        return "Aviation"
    if groups.get("crowd_sports", 0.0) >= 0.25:
        return "Crowd/Event"
    if groups.get("traffic_street", 0.0) >= 0.25:
        return "Traffic/Vehicle"
    if groups.get("nature_weather", 0.0) >= 0.25:
        return "Nature/Weather"
    if groups.get("animal", 0.0) >= 0.28:
        return "Animal Sounds"
    if groups.get("work_home", 0.0) >= 0.25:
        return "Indoor/Activity"
    sp = groups.get("speech", 0.0)
    mu = groups.get("music", 0.0)
    if sp >= 0.30 and mu >= 0.35:
        return "Music & Dialogue"
    if mu >= 0.35:
        return "Music/Score"
    if sp >= 0.30:
        return "Dialogue/Speech"
    return "Ambient"


def fuse_visual_and_audio_scene(
    visual_context: str,
    audio_info: Optional[Dict[str, Any]],
) -> str:
    """
    Domain-agnostic cross-modal Audio + Visual fusion engine for Non-Vision LLMs.

    Works uniformly across Dialogue/Podcasts, Software/Coding tutorials, Music/Concerts,
    Nature/Weather, Street/Traffic, Sports/Crowds, Animals, Aviation, and Action/Hazard:
      1. Resolves visual category ambiguity via `_ACOUSTIC_SUBJECT_CLARIFIERS`.
      2. Fixes false blank-studio/HUD/concert CLIP guesses when strong real-world acoustics disagree
         (while preserving studio/screen contexts during Speech/Typing/Music).
      3. Appends a compact `[Audio (<Mode>): <tags>]` anchor for downstream LLM reasoning.
    """
    if not audio_info:
        return visual_context

    if audio_info.get("is_silent"):
        if "[Audio" not in visual_context:
            return f"{visual_context} [Audio: Quiet / Silence]"
        return visual_context

    groups: Dict[str, float] = audio_info.get("groups", {})
    summary: str = audio_info.get("summary", "")
    ctx = visual_context

    # 1. General subject clarification by acoustic confirmation
    for grp_key, min_sc, targets, replacement, exclude_if in _ACOUSTIC_SUBJECT_CLARIFIERS:
        if groups.get(grp_key, 0.0) >= min_sc and (not exclude_if or exclude_if not in groups):
            for tok in targets:
                if tok in ctx:
                    ctx = ctx.replace(tok, replacement)
                    break

    # 2. Cross-modal environment coherence check
    # 2a. Fix blank/UI hallucinations on outdoor acoustics
    best_outdoor_grp = max(
        ((g, groups.get(g, 0.0)) for g in _OUTDOOR_AUDIO_ENV_HINTS),
        key=lambda kv: kv[1],
    )
    has_screen_or_studio_audio = groups.get("work_home", 0.0) >= 0.22
    if best_outdoor_grp[1] >= 0.20 and not has_screen_or_studio_audio:
        env_hint = _OUTDOOR_AUDIO_ENV_HINTS[best_outdoor_grp[0]]
        for blank_env in _BLANK_OR_DIGITAL_ENVS:
            if blank_env in ctx:
                ctx = ctx.replace(blank_env, env_hint)

    # 2b. Fix false indoor-room hallucinations (e.g. hospital/office/classroom) under strong non-indoor acoustics
    best_strong_grp = max(
        ((g, groups.get(g, 0.0)) for g in _STRONG_NON_INDOOR_GROUPS),
        key=lambda kv: kv[1],
    )
    has_indoor_activity_audio = groups.get("work_home", 0.0) >= 0.18
    has_non_indoor_subject = any(tok in ctx for tok in _NON_INDOOR_SUBJECT_HINTS)
    indoor_override_thr = 0.22 if has_non_indoor_subject else 0.30
    if best_strong_grp[1] >= indoor_override_thr and not has_indoor_activity_audio:
        env_hint = _OUTDOOR_AUDIO_ENV_HINTS[best_strong_grp[0]]
        replaced_indoor = False
        for indoor_env in _INDOOR_ROOM_ENVS:
            if indoor_env in ctx:
                ctx = ctx.replace(indoor_env, env_hint)
                replaced_indoor = True
        if replaced_indoor and "indoor artificial lighting" in ctx:
            ctx = ctx.replace("indoor artificial lighting", "dynamic scene lighting")

    # 3. Concert stage check: keep concert/stage ONLY if Music or Crowd acoustics agree
    if "stage, concert, or theater" in ctx:
        if groups.get("music", 0.0) < 0.20 and groups.get("crowd_sports", 0.0) < 0.20 and groups:
            ctx = ctx.replace("stage, concert, or theater", "dramatically lit environment")

    # 4. Cross-modal severity check: flag crash/explosion visual guesses if sound lacks impact/hazard audio
    acoustic_hazard = any(
        groups.get(k, 0.0) >= 0.16
        for k in ("explosion", "gunfire", "crash", "fire", "siren", "helicopter", "aircraft")
    )
    if not acoustic_hazard:
        for crash_tag in ("(aircraft crashing or burning)", "(crash or burning wreckage)", "(explosion or fiery blast)"):
            if crash_tag in ctx:
                inner = crash_tag[1:-1]
                ctx = ctx.replace(crash_tag, f"({inner} [visual-only; no crash/explosion audio])")

    if summary and "[Audio" not in ctx:
        mode = _classify_audio_mode(groups)
        ctx = f"{ctx} [Audio ({mode}): {summary}]"
    return ctx
