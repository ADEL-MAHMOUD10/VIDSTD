//! High-speed Rayon-parallel STFT + Slaney Log-Mel Spectrogram engine for audio tagging.
//!
//! Bit-compatible with PANNs `torchlibrosa.Spectrogram` + `LogmelFilterBank`:
//! - Periodic Hann window (`n_fft = 1024`, `hop = 320`, `sr = 32000`)
//! - Center reflection padding (`pad = n_fft / 2`)
//! - Slaney Mel filterbank (`n_mels = 64`, `fmin = 50.0`, `fmax = 14000.0`)
//! - `log10` power-to-dB (`ref = 1.0`, `amin = 1e-10`, `top_db = None`)

use rayon::prelude::*;
use rustfft::{num_complex::Complex, FftPlanner};
use std::f64::consts::PI;

fn hz_to_mel_slaney(freq_hz: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if freq_hz >= min_log_hz {
        min_log_mel + (freq_hz / min_log_hz).ln() / logstep
    } else {
        freq_hz / f_sp
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        f_sp * mel
    }
}

/// Build Slaney-normalized Mel filterbank `[n_bins, n_mels]` matching `librosa.filters.mel(..., htk=False, norm='slaney')`.
pub fn build_slaney_mel_w(
    sample_rate: usize,
    n_fft: usize,
    n_mels: usize,
    fmin: f64,
    fmax: f64,
) -> Vec<f32> {
    let n_bins = n_fft / 2 + 1;
    let mel_min = hz_to_mel_slaney(fmin);
    let mel_max = hz_to_mel_slaney(fmax);

    let mut mel_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let m = mel_min + (mel_max - mel_min) * (i as f64) / ((n_mels + 1) as f64);
        mel_pts.push(mel_to_hz_slaney(m));
    }

    let mut fftfreqs = Vec::with_capacity(n_bins);
    for k in 0..n_bins {
        fftfreqs.push((k as f64) * (sample_rate as f64) / (n_fft as f64));
    }

    let mut mel_w = vec![0.0f32; n_bins * n_mels];
    for m in 0..n_mels {
        let f_left = mel_pts[m];
        let f_center = mel_pts[m + 1];
        let f_right = mel_pts[m + 2];
        let enorm = if f_right > f_left {
            2.0 / (f_right - f_left)
        } else {
            0.0
        };
        let d_left = (f_center - f_left).max(1e-12);
        let d_right = (f_right - f_center).max(1e-12);

        for k in 0..n_bins {
            let fk = fftfreqs[k];
            let lower = (fk - f_left) / d_left;
            let upper = (f_right - fk) / d_right;
            let w = lower.min(upper).max(0.0) * enorm;
            mel_w[k * n_mels + m] = w as f32;
        }
    }
    mel_w
}

#[inline]
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = (len - 1) as isize;
    let mut i = idx;
    while i < 0 || i >= len as isize {
        if i < 0 {
            i = -i;
        }
        if i >= len as isize {
            i = 2 * period - i;
        }
    }
    i as usize
}

/// Compute PANNs-compatible Log-Mel Spectrogram of shape `(num_frames, n_mels)`.
pub fn compute_log_mel(
    pcm: &[f32],
    mel_w_override: Option<&[f32]>,
    sample_rate: usize,
    n_fft: usize,
    hop_size: usize,
    n_mels: usize,
    fmin: f64,
    fmax: f64,
) -> Result<(Vec<f32>, usize), String> {
    if pcm.is_empty() {
        return Err("Empty audio buffer".to_string());
    }
    if n_fft == 0 || hop_size == 0 || n_mels == 0 {
        return Err("Invalid STFT/Mel parameters".to_string());
    }

    let n_bins = n_fft / 2 + 1;
    let built_mel_w;
    let mel_w: &[f32] = match mel_w_override {
        Some(w) => {
            if w.len() != n_bins * n_mels {
                return Err(format!(
                    "mel_w length mismatch: expected {}x{}={}, got {}",
                    n_bins,
                    n_mels,
                    n_bins * n_mels,
                    w.len()
                ));
            }
            w
        }
        None => {
            built_mel_w = build_slaney_mel_w(sample_rate, n_fft, n_mels, fmin, fmax);
            &built_mel_w
        }
    };

    let pad = n_fft / 2;
    let padded_len = pcm.len() + 2 * pad;
    let num_frames = if padded_len >= n_fft {
        1 + (padded_len - n_fft) / hop_size
    } else {
        0
    };
    if num_frames == 0 {
        return Err("Audio shorter than FFT window".to_string());
    }

    // Periodic Hann window matching torchlibrosa
    let window: Vec<f32> = (0..n_fft)
        .map(|n| (0.5 * (1.0 - (2.0 * PI * (n as f64) / (n_fft as f64)).cos())) as f32)
        .collect();

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n_fft);

    let mut out = vec![0.0f32; num_frames * n_mels];
    let log10_scale = 10.0f32;
    let amin = 1e-10f32;

    out.par_chunks_exact_mut(n_mels)
        .enumerate()
        .for_each(|(frame_idx, mel_row)| {
            let start = (frame_idx * hop_size) as isize - (pad as isize);
            let mut buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];
            for n in 0..n_fft {
                let s_idx = reflect_index(start + (n as isize), pcm.len());
                buf[n].re = pcm[s_idx] * window[n];
            }
            fft.process(&mut buf);

            let mut power = vec![0.0f32; n_bins];
            for k in 0..n_bins {
                let c = buf[k];
                power[k] = c.re * c.re + c.im * c.im;
            }

            // Matrix-vector multiply: power[n_bins] @ mel_w[n_bins, n_mels]
            // Iterate k outside so mel_row[m] stays cache-hot in SIMD registers.
            let mut acc = vec![0.0f32; n_mels];
            for k in 0..n_bins {
                let pk = power[k];
                if pk == 0.0 {
                    continue;
                }
                let w_row = &mel_w[k * n_mels..(k + 1) * n_mels];
                for m in 0..n_mels {
                    acc[m] += pk * w_row[m];
                }
            }

            for m in 0..n_mels {
                mel_row[m] = log10_scale * acc[m].max(amin).log10();
            }
        });

    Ok((out, num_frames))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_log_mel_shape_and_finiteness() {
        // 1 second 440Hz sine @ 32kHz
        let sr = 32000;
        let pcm: Vec<f32> = (0..sr)
            .map(|i| (2.0 * PI * 440.0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        let (mel, frames) =
            compute_log_mel(&pcm, None, sr, 1024, 320, 64, 50.0, 14000.0).expect("mel ok");
        assert_eq!(frames, 1 + sr / 320); // 101 frames
        assert_eq!(mel.len(), frames * 64);
        assert!(mel.iter().all(|v| v.is_finite()));
        // 440Hz bin must be strongly higher than ultrasonic bins
        let mid_row = &mel[50 * 64..51 * 64];
        let max_val = mid_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_val = mid_row.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(max_val - min_val > 20.0);
    }
}
