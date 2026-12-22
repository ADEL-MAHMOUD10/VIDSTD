//! PyO3 native extension `_imgstd_rs` exposing SIMD/Rayon-accelerated Rust kernels
//! to Python (`imgstd_project`), releasing the GIL during all compute-heavy paths.

use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::borrow::Cow;

fn contiguous_u8_3<'a>(arr: &'a PyReadonlyArray3<'_, u8>) -> Cow<'a, [u8]> {
    if let Ok(slice) = arr.as_slice() {
        Cow::Borrowed(slice)
    } else {
        Cow::Owned(arr.as_array().iter().copied().collect())
    }
}

fn contiguous_u8_2<'a>(arr: &'a PyReadonlyArray2<'_, u8>) -> Cow<'a, [u8]> {
    if let Ok(slice) = arr.as_slice() {
        Cow::Borrowed(slice)
    } else {
        Cow::Owned(arr.as_array().iter().copied().collect())
    }
}

fn contiguous_f32_2<'a>(arr: &'a PyReadonlyArray2<'_, f32>) -> Cow<'a, [f32]> {
    if let Ok(slice) = arr.as_slice() {
        Cow::Borrowed(slice)
    } else {
        Cow::Owned(arr.as_array().iter().copied().collect())
    }
}

fn contiguous_f32_3<'a>(arr: &'a PyReadonlyArray3<'_, f32>) -> Cow<'a, [f32]> {
    if let Ok(slice) = arr.as_slice() {
        Cow::Borrowed(slice)
    } else {
        Cow::Owned(arr.as_array().iter().copied().collect())
    }
}

/// Encode raw bytes (or bytearray / memoryview / buffer) to an RFC-1924 Base85 string.
#[pyfunction]
fn b85encode_rs(py: Python<'_>, raw: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(slice) = raw.extract::<&[u8]>() {
        return Ok(py.allow_threads(|| imgstd_core::b85::b85_encode(slice)));
    }
    if let Ok(tb) = raw.call_method0("tobytes") {
        if let Ok(slice) = tb.extract::<&[u8]>() {
            return Ok(py.allow_threads(|| imgstd_core::b85::b85_encode(slice)));
        }
    }
    Err(PyValueError::new_err(
        "Expected a bytes-like object (bytes, bytearray, memoryview)",
    ))
}

/// Decode an RFC-1924 Base85 string (or ASCII bytes-like object) back to bytes.
#[pyfunction]
fn b85decode_rs<'py>(py: Python<'py>, s: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
    let owned: Vec<u8>;
    let input: &[u8] = if let Ok(text) = s.extract::<&str>() {
        text.as_bytes()
    } else if let Ok(slice) = s.extract::<&[u8]>() {
        slice
    } else if let Ok(tb) = s.call_method0("tobytes") {
        if let Ok(slice) = tb.extract::<&[u8]>() {
            owned = slice.to_vec();
            &owned
        } else {
            return Err(PyValueError::new_err(
                "Expected str or bytes-like object for b85decode",
            ));
        }
    } else {
        return Err(PyValueError::new_err(
            "Expected str or bytes-like object for b85decode",
        ));
    };

    let decoded = py
        .allow_threads(|| imgstd_core::b85::b85_decode(input))
        .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &decoded))
}

/// Fused single-pass IMGSTD V02/V03/V04 forward residual + Zstd + Base85 + SHA-256.
#[pyfunction]
#[pyo3(signature = (pixels, label_map, lut, zstd_level=1))]
fn encode_v02_payloads_rs(
    py: Python<'_>,
    pixels: PyReadonlyArray3<'_, u8>,
    label_map: PyReadonlyArray2<'_, u8>,
    lut: PyReadonlyArray2<'_, u8>,
    zstd_level: i32,
) -> PyResult<(String, String, String)> {
    let shape = pixels.shape();
    if shape.len() != 3 {
        return Err(PyValueError::new_err("pixels must be 3D (H, W, C)"));
    }
    let (h, w, c) = (shape[0], shape[1], shape[2]);
    let lshape = label_map.shape();
    if lshape != [h, w] {
        return Err(PyValueError::new_err(format!(
            "label_map shape {:?} does not match ({}, {})",
            lshape, h, w
        )));
    }
    let px_bytes = contiguous_u8_3(&pixels);
    let lbl_bytes = contiguous_u8_2(&label_map);
    let lut_bytes = contiguous_u8_2(&lut);

    py.allow_threads(|| {
        imgstd_core::codec::encode_v02_payloads(
            &px_bytes,
            &lbl_bytes,
            &lut_bytes,
            w,
            h,
            c,
            zstd_level,
        )
    })
    .map_err(PyValueError::new_err)
}

/// Fused IMGSTD V02/V03/V04 bounded decoder + inverse YCoCg-R + SHA-256 verification.
#[pyfunction]
#[pyo3(signature = (label_b85, res_b85, lut, w, h, c, encoding="ZSTD+YCOCG_HDELTA+BASE85"))]
fn decode_v02_reconstruct_rs<'py>(
    py: Python<'py>,
    label_b85: &str,
    res_b85: &str,
    lut: PyReadonlyArray2<'py, u8>,
    w: usize,
    h: usize,
    c: usize,
    encoding: &str,
) -> PyResult<(Bound<'py, PyArray3<u8>>, String)> {
    let lut_bytes = contiguous_u8_2(&lut);
    let (pixels, digest) = py
        .allow_threads(|| {
            imgstd_core::codec::decode_v02_reconstruct(
                label_b85.as_bytes(),
                res_b85.as_bytes(),
                &lut_bytes,
                w,
                h,
                c,
                encoding,
            )
        })
        .map_err(PyValueError::new_err)?;

    let arr1 = PyArray1::from_vec(py, pixels);
    let arr3 = arr1
        .reshape([h, w, c])
        .map_err(|e| PyValueError::new_err(format!("Failed reshaping decoded pixels: {}", e)))?;
    Ok((arr3, digest))
}

/// Fused VIDSTD P-frame temporal residual + `[Co, G, Cg]` + Zstd + Base85 + SHA-256.
#[pyfunction]
#[pyo3(signature = (curr, prev, zstd_level=1))]
fn encode_pframe_delta_rs(
    py: Python<'_>,
    curr: PyReadonlyArray3<'_, u8>,
    prev: PyReadonlyArray3<'_, u8>,
    zstd_level: i32,
) -> PyResult<(String, String)> {
    let shape = curr.shape();
    if shape.len() != 3 || prev.shape() != shape {
        return Err(PyValueError::new_err("curr and prev must have matching 3D shapes"));
    }
    let (h, w, c) = (shape[0], shape[1], shape[2]);
    let curr_b = contiguous_u8_3(&curr);
    let prev_b = contiguous_u8_3(&prev);

    py.allow_threads(|| {
        imgstd_core::codec::encode_pframe_delta(&curr_b, &prev_b, w, h, c, zstd_level)
    })
    .map_err(PyValueError::new_err)
}

/// Fused VIDSTD P-frame decoder: Base85 + bounded Zstd + inverse `[Co, G, Cg]` + `prev`.
#[pyfunction]
fn decode_pframe_delta_rs<'py>(
    py: Python<'py>,
    delta_b85: &str,
    prev: PyReadonlyArray3<'py, u8>,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let shape = prev.shape();
    if shape.len() != 3 {
        return Err(PyValueError::new_err("prev must be 3D (H, W, C)"));
    }
    let (h, w, c) = (shape[0], shape[1], shape[2]);
    let prev_b = contiguous_u8_3(&prev);

    let out = py
        .allow_threads(|| {
            imgstd_core::codec::decode_pframe_delta(delta_b85.as_bytes(), &prev_b, w, h, c)
        })
        .map_err(PyValueError::new_err)?;

    let arr1 = PyArray1::from_vec(py, out);
    arr1.reshape([h, w, c])
        .map_err(|e| PyValueError::new_err(format!("Failed reshaping P-frame output: {}", e)))
}

/// Fast 64x64 sampled MAD + exact equality check for SceneCutDetector.
#[pyfunction]
fn eval_scene_mad_and_eq_rs(
    py: Python<'_>,
    curr: PyReadonlyArray3<'_, u8>,
    prev: PyReadonlyArray3<'_, u8>,
) -> PyResult<(f64, bool)> {
    let shape = curr.shape();
    if shape.len() != 3 || prev.shape() != shape {
        return Err(PyValueError::new_err("curr and prev must have matching 3D shapes"));
    }
    let (h, w, c) = (shape[0], shape[1], shape[2]);
    let curr_b = contiguous_u8_3(&curr);
    let prev_b = contiguous_u8_3(&prev);

    py.allow_threads(|| imgstd_core::codec::eval_scene_mad_and_eq(&curr_b, &prev_b, w, h, c))
        .map_err(PyValueError::new_err)
}

/// Rayon-parallel YOLO11-seg / YOLOv8-seg prototype mask decoding -> `(K, h_orig, w_orig)` `uint8`.
#[pyfunction]
fn decode_yolo_masks_rs<'py>(
    py: Python<'py>,
    coeffs: PyReadonlyArray2<'py, f32>,
    proto: PyReadonlyArray3<'py, f32>,
    boxes_proto: PyReadonlyArray2<'py, i32>,
    mx1: usize,
    my1: usize,
    mx2: usize,
    my2: usize,
    w_orig: usize,
    h_orig: usize,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let cshape = coeffs.shape();
    let pshape = proto.shape();
    let bshape = boxes_proto.shape();
    if cshape.len() != 2 || pshape.len() != 3 || bshape.len() != 2 {
        return Err(PyValueError::new_err("Invalid tensor dimensions for decode_yolo_masks_rs"));
    }
    let (k_count, m_dim) = (cshape[0], cshape[1]);
    let (pm, ph, pw) = (pshape[0], pshape[1], pshape[2]);
    if pm != m_dim || bshape[0] != k_count || bshape[1] != 4 {
        return Err(PyValueError::new_err("Mismatched shapes in decode_yolo_masks_rs"));
    }

    let coeffs_s = contiguous_f32_2(&coeffs);
    let proto_s = contiguous_f32_3(&proto);
    let boxes_s: Vec<i32> = boxes_proto.as_array().iter().copied().collect();

    let masks = py
        .allow_threads(|| {
            imgstd_core::vision::decode_yolo_masks(
                &coeffs_s,
                &proto_s,
                &boxes_s,
                k_count,
                m_dim,
                ph,
                pw,
                mx1,
                my1,
                mx2,
                my2,
                w_orig,
                h_orig,
            )
        })
        .map_err(PyValueError::new_err)?;

    let arr1 = PyArray1::from_vec(py, masks);
    arr1.reshape([k_count, h_orig, w_orig])
        .map_err(|e| PyValueError::new_err(format!("Failed reshaping masks: {}", e)))
}

/// Rayon-parallel STFT + Slaney Log-Mel Spectrogram returning `(T, n_mels)` `float32`.
#[pyfunction]
#[pyo3(signature = (pcm, mel_w=None, sample_rate=32000, n_fft=1024, hop_size=320, n_mels=64, fmin=50.0, fmax=14000.0))]
fn compute_log_mel_rs<'py>(
    py: Python<'py>,
    pcm: PyReadonlyArray1<'py, f32>,
    mel_w: Option<PyReadonlyArray2<'py, f32>>,
    sample_rate: usize,
    n_fft: usize,
    hop_size: usize,
    n_mels: usize,
    fmin: f64,
    fmax: f64,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let pcm_slice: Cow<'_, [f32]> = if let Ok(s) = pcm.as_slice() {
        Cow::Borrowed(s)
    } else {
        Cow::Owned(pcm.as_array().iter().copied().collect())
    };
    let mel_w_owned: Option<Vec<f32>> = mel_w.map(|m| m.as_array().iter().copied().collect());

    let (mel_flat, num_frames) = py
        .allow_threads(|| {
            imgstd_core::audio::compute_log_mel(
                &pcm_slice,
                mel_w_owned.as_deref(),
                sample_rate,
                n_fft,
                hop_size,
                n_mels,
                fmin,
                fmax,
            )
        })
        .map_err(PyValueError::new_err)?;

    let arr1 = PyArray1::from_vec(py, mel_flat);
    arr1.reshape([num_frames, n_mels])
        .map_err(|e| PyValueError::new_err(format!("Failed reshaping log-mel output: {}", e)))
}

#[pymodule]
fn _imgstd_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(b85encode_rs, m)?)?;
    m.add_function(wrap_pyfunction!(b85decode_rs, m)?)?;
    m.add_function(wrap_pyfunction!(encode_v02_payloads_rs, m)?)?;
    m.add_function(wrap_pyfunction!(decode_v02_reconstruct_rs, m)?)?;
    m.add_function(wrap_pyfunction!(encode_pframe_delta_rs, m)?)?;
    m.add_function(wrap_pyfunction!(decode_pframe_delta_rs, m)?)?;
    m.add_function(wrap_pyfunction!(eval_scene_mad_and_eq_rs, m)?)?;
    m.add_function(wrap_pyfunction!(decode_yolo_masks_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_log_mel_rs, m)?)?;
    Ok(())
}
