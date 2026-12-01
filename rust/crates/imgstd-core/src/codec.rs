//! Fused SIMD-friendly image and video residual codecs for IMGSTD & VIDSTD.
//!
//! Preserves 100% bit-exact parity with Python's `encoder.py`, `decoder.py`,
//! and `video_codec.py`, including bounded Zstd decompression (bomb defense)
//! and SHA-256 verification.

use crate::b85::{b85_decode, b85_encode};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

pub const MAX_WIDTH: usize = 16384;
pub const MAX_HEIGHT: usize = 16384;
pub const MAX_PIXELS: usize = 64_000_000;

/// Compute lowercase hex SHA-256 of arbitrary bytes.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

/// Validate image dimensions against compression-bomb limits.
pub fn validate_dims(w: usize, h: usize, c: usize) -> Result<usize, String> {
    if w == 0 || w > MAX_WIDTH || h == 0 || h > MAX_HEIGHT {
        return Err(format!(
            "Image dimensions {}x{} exceed safety limits ({}x{})",
            w, h, MAX_WIDTH, MAX_HEIGHT
        ));
    }
    if c != 1 && c != 3 && c != 4 {
        return Err(format!("Unsupported channel count C={} (expected 1, 3, or 4)", c));
    }
    let pixels = w
        .checked_mul(h)
        .ok_or_else(|| "Pixel count overflow".to_string())?;
    if pixels > MAX_PIXELS {
        return Err(format!(
            "Total pixel count {} exceeds safety limit {}",
            pixels, MAX_PIXELS
        ));
    }
    Ok(pixels)
}

/// Bounded Zstd decompression that fails cleanly if compressed payload tries to
/// expand beyond `expected_len` bytes (compression-bomb defense).
pub fn zstd_decompress_exact(compressed: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let decoded = zstd::bulk::decompress(compressed, expected_len)
        .map_err(|e| format!("Zstd decompression failed (or exceeded {} bytes): {}", expected_len, e))?;
    if decoded.len() != expected_len {
        return Err(format!(
            "Zstd decompressed length mismatch: expected {}, got {}",
            expected_len,
            decoded.len()
        ));
    }
    Ok(decoded)
}

/// Fused V02/V03/V04 forward residual encoder for IMGSTD frames.
///
/// Steps fused in one row-parallel pass without intermediate full-frame clones:
///   1. Lookup `base = lut[label_map[y, x]]`
///   2. `residual = pixel.wrapping_sub(base)`
///   3. If `c == 3`: decorrelate `YCoCg-R` as `[G, R - G, B - G]`
///   4. Horizontal spatial delta per row (`x > 0: dec[x] - dec[x - 1]`)
///   5. Zstd compress (`level`) + Base85 encode `label_map` and `delta`
///   6. Return `(label_z85, res_z85, sha256_hex)`
pub fn encode_v02_payloads(
    pixels: &[u8],
    label_map: &[u8],
    lut: &[u8],
    w: usize,
    h: usize,
    c: usize,
    zstd_level: i32,
) -> Result<(String, String, String), String> {
    let n_pixels = validate_dims(w, h, c)?;
    let expected_px_bytes = n_pixels * c;
    if pixels.len() != expected_px_bytes {
        return Err(format!(
            "pixels len mismatch: expected {}, got {}",
            expected_px_bytes,
            pixels.len()
        ));
    }
    if label_map.len() != n_pixels {
        return Err(format!(
            "label_map len mismatch: expected {}, got {}",
            n_pixels,
            label_map.len()
        ));
    }
    if lut.is_empty() || lut.len() % c != 0 {
        return Err(format!("Invalid LUT byte length {} for {} channels", lut.len(), c));
    }
    let lut_entries = lut.len() / c;
    if let Some(&bad_lbl) = label_map.iter().find(|&&lbl| (lbl as usize) >= lut_entries) {
        return Err(format!(
            "Label ID {} exceeds LUT size {}",
            bad_lbl, lut_entries
        ));
    }

    let row_bytes = w * c;
    let mut delta = vec![0u8; expected_px_bytes];

    delta
        .par_chunks_exact_mut(row_bytes)
        .enumerate()
        .for_each(|(y, delta_row)| {
            let px_row = &pixels[y * row_bytes..(y + 1) * row_bytes];
            let lbl_row = &label_map[y * w..(y + 1) * w];

            if c == 3 {
                let mut prev0 = 0u8;
                let mut prev1 = 0u8;
                let mut prev2 = 0u8;
                for x in 0..w {
                    let li = (lbl_row[x] as usize) * 3;
                    let off = x * 3;
                    let r0 = px_row[off].wrapping_sub(lut[li]);
                    let r1 = px_row[off + 1].wrapping_sub(lut[li + 1]);
                    let r2 = px_row[off + 2].wrapping_sub(lut[li + 2]);

                    // encoder.py channel order: [G, R - G, B - G]
                    let d0 = r1;
                    let d1 = r0.wrapping_sub(r1);
                    let d2 = r2.wrapping_sub(r1);

                    if x == 0 {
                        delta_row[0] = d0;
                        delta_row[1] = d1;
                        delta_row[2] = d2;
                    } else {
                        delta_row[off] = d0.wrapping_sub(prev0);
                        delta_row[off + 1] = d1.wrapping_sub(prev1);
                        delta_row[off + 2] = d2.wrapping_sub(prev2);
                    }
                    prev0 = d0;
                    prev1 = d1;
                    prev2 = d2;
                }
            } else {
                let mut prev = [0u8; 4];
                for x in 0..w {
                    let li = (lbl_row[x] as usize) * c;
                    let off = x * c;
                    for k in 0..c {
                        let d = px_row[off + k].wrapping_sub(lut[li + k]);
                        delta_row[off + k] = if x == 0 { d } else { d.wrapping_sub(prev[k]) };
                        prev[k] = d;
                    }
                }
            }
        });

    let level = zstd_level.clamp(1, 22);
    let ((lbl_zst, res_zst), digest) = rayon::join(
        || {
            rayon::join(
                || zstd::bulk::compress(label_map, level),
                || zstd::bulk::compress(&delta, level),
            )
        },
        || sha256_hex(pixels),
    );

    let lbl_zst = lbl_zst.map_err(|e| format!("Zstd label_map compress failed: {}", e))?;
    let res_zst = res_zst.map_err(|e| format!("Zstd delta compress failed: {}", e))?;

    let (lbl_b85, res_b85) = rayon::join(|| b85_encode(&lbl_zst), || b85_encode(&res_zst));
    Ok((lbl_b85, res_b85, digest))
}

/// Fused V02/V03/V04 decoder + SHA-256 verification for IMGSTD frames.
pub fn decode_v02_reconstruct(
    label_b85: &[u8],
    res_b85: &[u8],
    lut: &[u8],
    w: usize,
    h: usize,
    c: usize,
    encoding: &str,
) -> Result<(Vec<u8>, String), String> {
    let n_pixels = validate_dims(w, h, c)?;
    let expected_px_bytes = n_pixels * c;

    if lut.is_empty() || lut.len() % c != 0 {
        return Err(format!("Invalid LUT byte length {} for {} channels", lut.len(), c));
    }
    let lut_entries = lut.len() / c;

    let (lbl_zst_res, res_zst_res) =
        rayon::join(|| b85_decode(label_b85), || b85_decode(res_b85));
    let lbl_zst = lbl_zst_res?;
    let res_zst = res_zst_res?;

    let (label_map_res, res_raw_res) = rayon::join(
        || zstd_decompress_exact(&lbl_zst, n_pixels),
        || {
            if encoding == "NONE" || res_zst.is_empty() {
                Ok(vec![0u8; expected_px_bytes])
            } else {
                zstd_decompress_exact(&res_zst, expected_px_bytes)
            }
        },
    );
    let label_map = label_map_res?;
    let delta = res_raw_res?;

    if let Some(&bad_lbl) = label_map.iter().find(|&&lbl| (lbl as usize) >= lut_entries) {
        return Err(format!(
            "Corrupt label ID {} in LABEL_MAP exceeds COLOR_LUT len {}",
            bad_lbl, lut_entries
        ));
    }

    let use_ycocg_hdelta = encoding == "ZSTD+YCOCG_HDELTA+BASE85";
    let row_bytes = w * c;
    let mut out = vec![0u8; expected_px_bytes];

    out.par_chunks_exact_mut(row_bytes)
        .enumerate()
        .for_each(|(y, out_row)| {
            let d_row = &delta[y * row_bytes..(y + 1) * row_bytes];
            let lbl_row = &label_map[y * w..(y + 1) * w];

            if use_ycocg_hdelta {
                if c == 3 {
                    let mut acc0 = 0u8;
                    let mut acc1 = 0u8;
                    let mut acc2 = 0u8;
                    for x in 0..w {
                        let off = x * 3;
                        acc0 = acc0.wrapping_add(d_row[off]);
                        acc1 = acc1.wrapping_add(d_row[off + 1]);
                        acc2 = acc2.wrapping_add(d_row[off + 2]);

                        // Reverse YCoCg-R: [G, Co, Cg] -> [R=G+Co, G, B=G+Cg]
                        let res_g = acc0;
                        let res_r = res_g.wrapping_add(acc1);
                        let res_b = res_g.wrapping_add(acc2);

                        let li = (lbl_row[x] as usize) * 3;
                        out_row[off] = lut[li].wrapping_add(res_r);
                        out_row[off + 1] = lut[li + 1].wrapping_add(res_g);
                        out_row[off + 2] = lut[li + 2].wrapping_add(res_b);
                    }
                } else {
                    let mut acc = [0u8; 4];
                    for x in 0..w {
                        let off = x * c;
                        let li = (lbl_row[x] as usize) * c;
                        for k in 0..c {
                            acc[k] = acc[k].wrapping_add(d_row[off + k]);
                            out_row[off + k] = lut[li + k].wrapping_add(acc[k]);
                        }
                    }
                }
            } else {
                for x in 0..w {
                    let off = x * c;
                    let li = (lbl_row[x] as usize) * c;
                    for k in 0..c {
                        out_row[off + k] = lut[li + k].wrapping_add(d_row[off + k]);
                    }
                }
            }
        });

    let digest = sha256_hex(&out);
    Ok((out, digest))
}

/// Fused VIDSTD P-frame forward encoder.
///
/// NOTE: Per `video_codec.py`, P-frame temporal residual uses channel order
/// `[Co = R - G, G, Cg = B - G]` with NO horizontal delta.
pub fn encode_pframe_delta(
    curr: &[u8],
    prev: &[u8],
    w: usize,
    h: usize,
    c: usize,
    zstd_level: i32,
) -> Result<(String, String), String> {
    let n_pixels = validate_dims(w, h, c)?;
    let expected = n_pixels * c;
    if curr.len() != expected || prev.len() != expected {
        return Err(format!(
            "Frame size mismatch: expected {}, got curr={}, prev={}",
            expected,
            curr.len(),
            prev.len()
        ));
    }

    let mut pred = vec![0u8; expected];
    let row_bytes = w * c;

    pred.par_chunks_exact_mut(row_bytes)
        .enumerate()
        .for_each(|(y, out_row)| {
            let base = y * row_bytes;
            let c_row = &curr[base..base + row_bytes];
            let p_row = &prev[base..base + row_bytes];
            if c == 3 {
                for i in (0..row_bytes).step_by(3) {
                    let d0 = c_row[i].wrapping_sub(p_row[i]);
                    let d1 = c_row[i + 1].wrapping_sub(p_row[i + 1]);
                    let d2 = c_row[i + 2].wrapping_sub(p_row[i + 2]);
                    out_row[i] = d0.wrapping_sub(d1);
                    out_row[i + 1] = d1;
                    out_row[i + 2] = d2.wrapping_sub(d1);
                }
            } else {
                for i in 0..row_bytes {
                    out_row[i] = c_row[i].wrapping_sub(p_row[i]);
                }
            }
        });

    let level = zstd_level.clamp(1, 22);
    let (zst_res, digest) = rayon::join(
        || zstd::bulk::compress(&pred, level),
        || sha256_hex(curr),
    );
    let zst = zst_res.map_err(|e| format!("Zstd P-frame compress failed: {}", e))?;
    Ok((b85_encode(&zst), digest))
}

/// Fused VIDSTD P-frame decoder.
///
/// Reverses `curr = prev + reverse_ycocg([Co, G, Cg])`.
pub fn decode_pframe_delta(
    delta_b85: &[u8],
    prev: &[u8],
    w: usize,
    h: usize,
    c: usize,
) -> Result<Vec<u8>, String> {
    let n_pixels = validate_dims(w, h, c)?;
    let expected = n_pixels * c;
    if prev.len() != expected {
        return Err(format!(
            "prev frame size mismatch: expected {}, got {}",
            expected,
            prev.len()
        ));
    }

    let compressed = b85_decode(delta_b85)?;
    let delta = zstd_decompress_exact(&compressed, expected)?;
    let mut curr = vec![0u8; expected];
    let row_bytes = w * c;

    curr.par_chunks_exact_mut(row_bytes)
        .enumerate()
        .for_each(|(y, out_row)| {
            let base = y * row_bytes;
            let p_row = &prev[base..base + row_bytes];
            let d_row = &delta[base..base + row_bytes];
            if c == 3 {
                for i in (0..row_bytes).step_by(3) {
                    let g = d_row[i + 1];
                    let r = d_row[i].wrapping_add(g);
                    let b = d_row[i + 2].wrapping_add(g);
                    out_row[i] = p_row[i].wrapping_add(r);
                    out_row[i + 1] = p_row[i + 1].wrapping_add(g);
                    out_row[i + 2] = p_row[i + 2].wrapping_add(b);
                }
            } else {
                for i in 0..row_bytes {
                    out_row[i] = p_row[i].wrapping_add(d_row[i]);
                }
            }
        });

    Ok(curr)
}

/// Evaluate 64x64 nearest-sampled MAD and exact frame equality without full-frame diffs.
pub fn eval_scene_mad_and_eq(
    curr: &[u8],
    prev: &[u8],
    w: usize,
    h: usize,
    c: usize,
) -> Result<(f64, bool), String> {
    let n_pixels = validate_dims(w, h, c)?;
    let expected = n_pixels * c;
    if curr.len() != expected || prev.len() != expected {
        return Err("Frame length mismatch in eval_scene_mad_and_eq".to_string());
    }

    const SAMPLE_SZ: usize = 64;
    let mut sum_abs: u64 = 0;
    for sy in 0..SAMPLE_SZ {
        let y = (sy * h) / SAMPLE_SZ;
        for sx in 0..SAMPLE_SZ {
            let x = (sx * w) / SAMPLE_SZ;
            let off = (y * w + x) * c;
            for k in 0..c {
                sum_abs += curr[off + k].abs_diff(prev[off + k]) as u64;
            }
        }
    }
    let mad = (sum_abs as f64) / ((SAMPLE_SZ * SAMPLE_SZ * c) as f64);
    let exact_eq = if mad == 0.0 { curr == prev } else { false };
    Ok((mad, exact_eq))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_v02_roundtrip_bit_exact() {
        let w = 64;
        let h = 48;
        let c = 3;
        let mut pixels = vec![0u8; w * h * c];
        let mut labels = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                labels[idx] = ((x / 16 + y / 16) % 4) as u8;
                pixels[idx * 3] = ((x * 3 + y * 5) % 256) as u8;
                pixels[idx * 3 + 1] = ((x * 7 + y * 2) % 256) as u8;
                pixels[idx * 3 + 2] = ((x * 11 + y) % 256) as u8;
            }
        }
        let lut = vec![
            10, 20, 30, // 0
            80, 90, 100, // 1
            150, 140, 130, // 2
            220, 210, 200, // 3
        ];

        let (lbl_b85, res_b85, digest) =
            encode_v02_payloads(&pixels, &labels, &lut, w, h, c, 1).expect("encode ok");
        let (decoded, dec_digest) = decode_v02_reconstruct(
            lbl_b85.as_bytes(),
            res_b85.as_bytes(),
            &lut,
            w,
            h,
            c,
            "ZSTD+YCOCG_HDELTA+BASE85",
        )
        .expect("decode ok");

        assert_eq!(digest, dec_digest);
        assert_eq!(decoded, pixels);
    }

    #[test]
    fn test_pframe_roundtrip_bit_exact() {
        let w = 32;
        let h = 24;
        let c = 3;
        let prev: Vec<u8> = (0..(w * h * c)).map(|i| ((i * 13) % 256) as u8).collect();
        let curr: Vec<u8> = (0..(w * h * c)).map(|i| ((i * 17 + 5) % 256) as u8).collect();
        let (b85, digest) = encode_pframe_delta(&curr, &prev, w, h, c, 1).expect("pframe encode");
        assert_eq!(digest, sha256_hex(&curr));
        let dec = decode_pframe_delta(b85.as_bytes(), &prev, w, h, c).expect("pframe decode");
        assert_eq!(dec, curr);
    }

    #[test]
    fn test_bomb_defense_rejects_oversized_zstd() {
        let big = vec![0u8; 65536];
        let zst = zstd::bulk::compress(&big, 1).unwrap();
        let err = zstd_decompress_exact(&zst, 1024).unwrap_err();
        assert!(err.contains("failed") || err.contains("mismatch"));
    }
}
