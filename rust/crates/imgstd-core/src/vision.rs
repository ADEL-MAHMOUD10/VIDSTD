//! High-speed vision & segmentation post-processing helpers for IMGSTD.
//!
//! Includes Rayon-parallelized YOLO-seg mask decoding (matrix-dot + threshold
//! + unpadded nearest-neighbor upsampling into original image coordinates)
//! without allocating K giant intermediate float buffers.

use rayon::prelude::*;

/// Decode K instance masks directly from YOLO11-seg / YOLOv8-seg prototype tensors
/// into packed `(K, h_orig, w_orig)` `u8` binary masks (0/1).
///
/// Arguments:
/// - `coeffs`: row-major `[k, m_dim]` (`f32`)
/// - `proto`: row-major `[m_dim, ph, pw]` (`f32`), e.g. `[32, 160, 160]`
/// - `boxes_proto`: row-major `[k, 4]` (`i32`) `[bx1, by1, bx2, by2]` in `proto` coords
/// - `mx1`, `my1`, `mx2`, `my2`: unpadded content box inside `proto` `[0..pw, 0..ph]`
/// - `w_orig`, `h_orig`: target canvas dimensions
///
/// Output: flat `Vec<u8>` of length `k * h_orig * w_orig` (values `0` or `1`).
pub fn decode_yolo_masks(
    coeffs: &[f32],
    proto: &[f32],
    boxes_proto: &[i32],
    k_count: usize,
    m_dim: usize,
    ph: usize,
    pw: usize,
    mx1: usize,
    my1: usize,
    mx2: usize,
    my2: usize,
    w_orig: usize,
    h_orig: usize,
) -> Result<Vec<u8>, String> {
    if k_count == 0 {
        return Ok(Vec::new());
    }
    if coeffs.len() != k_count * m_dim {
        return Err("coeffs length mismatch".to_string());
    }
    if proto.len() != m_dim * ph * pw {
        return Err("proto length mismatch".to_string());
    }
    if boxes_proto.len() != k_count * 4 {
        return Err("boxes_proto length mismatch".to_string());
    }
    if w_orig == 0 || h_orig == 0 || mx2 <= mx1 || my2 <= my1 || mx2 > pw || my2 > ph {
        return Err("Invalid geometry parameters for decode_yolo_masks".to_string());
    }

    let plane_size = w_orig * h_orig;
    let mut out_masks = vec![0u8; k_count * plane_size];

    let proto_area = ph * pw;
    let mw = mx2 - mx1;
    let mh = my2 - my1;

    // Transpose proto `[m_dim, ph*pw]` -> `[ph*pw, m_dim]` once for sequential SIMD FMA.
    let mut proto_hwm = vec![0.0f32; proto_area * m_dim];
    for c in 0..m_dim {
        let src_plane = &proto[c * proto_area..(c + 1) * proto_area];
        for p in 0..proto_area {
            proto_hwm[p * m_dim + c] = src_plane[p];
        }
    }

    out_masks
        .par_chunks_exact_mut(plane_size)
        .enumerate()
        .for_each(|(ki, mask_out)| {
            let coef = &coeffs[ki * m_dim..(ki + 1) * m_dim];
            let bx = &boxes_proto[ki * 4..(ki + 1) * 4];

            let bx1 = (bx[0].max(0) as usize).min(pw);
            let by1 = (bx[1].max(0) as usize).min(ph);
            let bx2 = (bx[2].max(0) as usize).min(pw);
            let by2 = (bx[3].max(0) as usize).min(ph);

            if bx2 <= bx1 || by2 <= by1 {
                return;
            }

            // Compute thresholded binary values on proto only inside intersection of
            // [bx1..bx2, by1..by2] and [mx1..mx2, my1..my2], skipping exp() completely
            // because `sigmoid(dot) > 0.5  <=>  dot > 0.0`.
            let ix1 = bx1.max(mx1);
            let iy1 = by1.max(my1);
            let ix2 = bx2.min(mx2);
            let iy2 = by2.min(my2);

            if ix2 <= ix1 || iy2 <= iy1 {
                return;
            }

            let mut content_bin = vec![0u8; mh * mw];
            for py in iy1..iy2 {
                let cy = py - my1;
                for px in ix1..ix2 {
                    let cx = px - mx1;
                    let vec_p = &proto_hwm[(py * pw + px) * m_dim..(py * pw + px + 1) * m_dim];
                    let mut dot = 0.0f32;
                    for m in 0..m_dim {
                        dot += coef[m] * vec_p[m];
                    }
                    if dot > 0.0 {
                        content_bin[cy * mw + cx] = 1;
                    }
                }
            }

            // Nearest-neighbor resize content_bin[mh, mw] -> mask_out[h_orig, w_orig]
            for oy in 0..h_orig {
                let cy = ((oy * mh) / h_orig).min(mh - 1);
                let src_row = &content_bin[cy * mw..(cy + 1) * mw];
                let dst_row = &mut mask_out[oy * w_orig..(oy + 1) * w_orig];
                for ox in 0..w_orig {
                    let cx = ((ox * mw) / w_orig).min(mw - 1);
                    dst_row[ox] = src_row[cx];
                }
            }
        });

    Ok(out_masks)
}
