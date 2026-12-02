//! Sub-millisecond O(1) Zero-Vision file/stream inspector for IMGSTD & VIDSTD.
//!
//! Reads `[HDR]` + seeks directly to `[SEM]` / `[TXT]` for `.imgstd`, or
//! `[VID_HDR]` + `[TIMELINE_INDEX]` for `.vidstd`, never loading or decoding
//! multi-megabyte `[RES]` / `[GOP_STREAM]` pixel blocks during inspection.

use crate::codec::decode_v02_reconstruct;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::time::Instant;

pub const MAX_HDR_READ: usize = 32 * 1024;
pub const MAX_INSPECT_SEM_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_INSPECT_TXT_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_TIMELINE_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, Serialize)]
pub struct BoundingBox {
    pub x: i64,
    pub y: i64,
    pub width: i64,
    pub height: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct InspectedText {
    pub text_id: String,
    pub confidence: f64,
    pub bounding_box: BoundingBox,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct InspectedRegion {
    pub region_id: String,
    pub kind: String,
    pub class_id: String,
    pub class_name: String,
    pub category: String,
    pub confidence: f64,
    pub bounding_box: BoundingBox,
    pub dominant_color_rgb: [u8; 3],
    pub coverage_percentage: f64,
    pub role: String,
    pub is_reflection: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_structure: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attributes: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_b85: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImgstdInspectResult {
    pub protocol: String,
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub bit_depth: usize,
    pub color_space: String,
    pub predictor: String,
    pub integrity_sha256: String,
    pub scene_description: String,
    pub region_count: usize,
    pub object_count: usize,
    pub structure_count: usize,
    pub background_count: usize,
    pub text_count: usize,
    pub regions: Vec<InspectedRegion>,
    pub texts: Vec<InspectedText>,
    pub inspection_time_ms: f64,
    pub labelmap_offset: Option<u64>,
    pub labelmap_len: Option<u64>,
    pub txt_offset: Option<u64>,
    pub txt_len: Option<u64>,
    pub res_offset: Option<u64>,
    pub res_len: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct VidstdScene {
    pub scene_id: String,
    pub frames: String,
    pub time: String,
    pub context: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct VidstdTrack {
    pub track_id: String,
    pub kind: String,
    #[serde(rename = "class")]
    pub class_id: String,
    pub confidence: f64,
    pub first_frame: String,
    pub last_frame: String,
    pub time: String,
    pub frames: String,
    pub motion: String,
    pub path: String,
    pub coverage: String,
    pub dominant_rgb: Vec<u8>,
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inside_of: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct VidstdTextEvent {
    pub text_track_id: String,
    pub text: String,
    pub confidence: f64,
    pub first_frame: String,
    pub last_frame: String,
    pub time: String,
    pub frames: String,
    #[serde(rename = "box")]
    pub bbox: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct VidstdCamMotion {
    pub motion_id: String,
    #[serde(rename = "type")]
    pub motion_type: String,
    pub time: String,
    pub frames: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct VidstdAudioEvent {
    pub audio_id: String,
    pub frames: String,
    pub time: String,
    pub dominant: String,
    pub tags: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct VidstdInspectResult {
    pub protocol: String,
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub fps: f64,
    pub total_frames: usize,
    pub duration_seconds: f64,
    pub gop_size: usize,
    pub total_gops: usize,
    pub scene_count: usize,
    pub stream_sha256: String,
    pub mode: String,
    pub inspection_time_ms: f64,
    pub scenes: Vec<VidstdScene>,
    pub tracked_objects: Vec<VidstdTrack>,
    pub text_events: Vec<VidstdTextEvent>,
    pub camera_motion_events: Vec<VidstdCamMotion>,
    pub audio_events: Vec<VidstdAudioEvent>,
}

/// Unescape escaped string literals used in `[SEM]`, `[TXT]`, and `[TIMELINE_INDEX]`.
pub fn unescape_field(raw: &str) -> String {
    let mut s = raw.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        s = &s[1..s.len() - 1];
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('|') => out.push('|'),
                Some('"') => out.push('"'),
                Some('n') => out.push('\n'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// Split a delimited record line on unescaped `|` outside double quotes.
pub fn split_unescaped_pipes(line: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut buf = String::with_capacity(line.len());
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            buf.push(ch);
            if let Some(nxt) = chars.next() {
                buf.push(nxt);
            }
        } else if ch == '"' {
            in_quotes = !in_quotes;
            buf.push(ch);
        } else if ch == '|' && !in_quotes {
            parts.push(std::mem::take(&mut buf));
        } else {
            buf.push(ch);
        }
    }
    parts.push(buf);
    parts
}

fn read_range_from_file(file: &mut File, offset: u64, len: usize) -> Result<String, String> {
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("Seek failed at offset {}: {}", offset, e))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)
        .map_err(|e| format!("Failed reading {} bytes at offset {}: {}", len, offset, e))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn parse_kv_block(block: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in block.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('[') {
            continue;
        }
        // VIDSTD header puts multiple `K:V|K2:V2` pairs per line, whereas IMGSTD uses `K:V` per line.
        for seg in trimmed.split('|') {
            if let Some((k, v)) = seg.split_once(':') {
                map.insert(k.trim().to_string(), v.trim().to_string());
            }
        }
    }
    map
}

fn find_tag_line(haystack: &str, tag: &str) -> Option<(usize, usize)> {
    let mut offset = 0usize;
    for line in haystack.split('\n') {
        let line_len = line.len();
        if line.trim_end_matches('\r') == tag {
            return Some((offset, offset + line_len));
        }
        offset += line_len + 1;
    }
    None
}

fn extract_tag_block<'a>(text: &'a str, open_tag: &str, close_tag: &str) -> Option<&'a str> {
    if let Some((_, open_end)) = find_tag_line(text, open_tag) {
        let rest = &text[open_end..];
        if let Some((close_start, _)) = find_tag_line(rest, close_tag) {
            return Some(&rest[..close_start]);
        }
    }
    let start_pos = text.find(open_tag)?;
    let body_start = start_pos + open_tag.len();
    let end_pos = text[body_start..].find(close_tag)?;
    Some(&text[body_start..body_start + end_pos])
}

/// Inspect an `.imgstd` file in sub-millisecond O(1) seek time.
pub fn inspect_imgstd_file(path: &str) -> Result<ImgstdInspectResult, String> {
    let t0 = Instant::now();
    let mut file = File::open(path).map_err(|e| format!("Cannot open '{}': {}", path, e))?;
    let mut head_buf = vec![0u8; MAX_HDR_READ];
    let n = {
        let mut reader = BufReader::new(&mut file);
        reader
            .read(&mut head_buf)
            .map_err(|e| format!("Failed reading header: {}", e))?
    };
    let head = String::from_utf8_lossy(&head_buf[..n]);
    let first_line = head.lines().next().unwrap_or("").trim().to_string();
    if !first_line.starts_with("IMGSTD::") {
        return Err(format!("Not a valid IMGSTD file (magic='{}')", first_line));
    }

    let hdr_body = extract_tag_block(&head, "[HDR]", "[/HDR]")
        .ok_or_else(|| "Missing [HDR]...[/HDR] block".to_string())?;
    let hdr = parse_kv_block(hdr_body);

    let w: usize = hdr
        .get("W")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| "Missing header W".to_string())?;
    let h: usize = hdr
        .get("H")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| "Missing header H".to_string())?;
    let c: usize = hdr.get("C").and_then(|s| s.parse().ok()).unwrap_or(3);
    let b: usize = hdr.get("B").and_then(|s| s.parse().ok()).unwrap_or(8);
    let pred = hdr
        .get("PRED")
        .cloned()
        .unwrap_or_else(|| "ZSTD+YCOCG_HDELTA+BASE85".to_string());
    let sha256 = hdr.get("SHA256").cloned().unwrap_or_default();

    let sem_off: Option<u64> = hdr.get("SEM_OFFSET").and_then(|s| s.parse().ok());
    let sem_len: Option<usize> = hdr.get("SEM_LEN").and_then(|s| s.parse().ok());
    let txt_off: Option<u64> = hdr.get("TXT_OFFSET").and_then(|s| s.parse().ok());
    let txt_len: Option<usize> = hdr.get("TXT_LEN").and_then(|s| s.parse().ok());
    let lbl_off: Option<u64> = hdr.get("LABELMAP_OFFSET").and_then(|s| s.parse().ok());
    let lbl_len: Option<u64> = hdr.get("LABELMAP_LEN").and_then(|s| s.parse().ok());
    let res_off: Option<u64> = hdr.get("RES_OFFSET").and_then(|s| s.parse().ok());
    let res_len: Option<u64> = hdr.get("RES_LEN").and_then(|s| s.parse().ok());

    let sem_block = match (sem_off, sem_len) {
        (Some(off), Some(len)) if len > 0 => {
            if len > MAX_INSPECT_SEM_BYTES {
                return Err(format!(
                    "SEM_LEN ({} bytes) exceeds safety cap {}",
                    len, MAX_INSPECT_SEM_BYTES
                ));
            }
            read_range_from_file(&mut file, off, len)?
        }
        _ => String::new(),
    };

    let txt_block = match (txt_off, txt_len) {
        (Some(off), Some(len)) if len > 0 => {
            if len > MAX_INSPECT_TXT_BYTES {
                return Err(format!(
                    "TXT_LEN ({} bytes) exceeds safety cap {}",
                    len, MAX_INSPECT_TXT_BYTES
                ));
            }
            read_range_from_file(&mut file, off, len)?
        }
        _ => String::new(),
    };

    let total_canvas_pixels = (w * h).max(1) as f64;
    let mut scene_desc = String::new();
    let mut regions = Vec::new();
    let mut texts = Vec::new();

    for line in sem_block.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("SCENE_DESC:") {
            scene_desc = unescape_field(trimmed.trim_start_matches("SCENE_DESC:"));
        } else if trimmed.starts_with("REG:") {
            let parts = split_unescaped_pipes(trimmed);
            let mut fmap: HashMap<String, String> = HashMap::new();
            for p in parts {
                if let Some((k, v)) = p.split_once(':') {
                    fmap.insert(k.trim().to_string(), v.trim().to_string());
                }
            }
            let reg_id = fmap.get("REG").cloned().unwrap_or_else(|| "000".to_string());
            let cls_id = fmap.get("CLS").cloned().unwrap_or_else(|| "0000".to_string());
            let kind = fmap.get("KIND").cloned().unwrap_or_else(|| {
                if cls_id.starts_with("09") || cls_id == "0000" {
                    "BG".to_string()
                } else if cls_id.starts_with("01") {
                    "STRUCT".to_string()
                } else {
                    "OBJ".to_string()
                }
            });
            let conf_val: f64 = fmap.get("CONF").and_then(|s| s.parse().ok()).unwrap_or(1.0);
            let box_vals: Vec<i64> = fmap
                .get("BOX")
                .map(|s| s.split(',').filter_map(|n| n.trim().parse().ok()).collect())
                .unwrap_or_else(|| vec![0, 0, 0, 0]);
            let (bx, by, bw, bh) = (
                *box_vals.first().unwrap_or(&0),
                *box_vals.get(1).unwrap_or(&0),
                *box_vals.get(2).unwrap_or(&0),
                *box_vals.get(3).unwrap_or(&0),
            );
            let rgb_vals: Vec<u8> = fmap
                .get("RGB")
                .map(|s| s.split(',').filter_map(|n| n.trim().parse().ok()).collect())
                .unwrap_or_else(|| vec![0, 0, 0]);
            let rgb = [
                *rgb_vals.first().unwrap_or(&0),
                *rgb_vals.get(1).unwrap_or(&0),
                *rgb_vals.get(2).unwrap_or(&0),
            ];
            let coverage_pct = fmap
                .get("COV")
                .and_then(|s| s.trim_end_matches('%').parse::<f64>().ok())
                .unwrap_or_else(|| ((bw * bh) as f64 / total_canvas_pixels * 100.0 * 100.0).round() / 100.0);

            let role = if kind == "BG" {
                "BACKGROUND".to_string()
            } else if coverage_pct >= 5.0 {
                "PRIMARY".to_string()
            } else if coverage_pct >= 1.5 {
                "SECONDARY".to_string()
            } else {
                "MINOR_DETAIL".to_string()
            };

            let parent_structure = fmap.get("REFL").cloned();
            let is_reflection = parent_structure.is_some();
            let class_name = fmap
                .get("NAME")
                .map(|s| unescape_field(s))
                .unwrap_or_else(|| "Unknown".to_string());
            let category = fmap
                .get("CAT")
                .map(|s| unescape_field(s))
                .unwrap_or_else(|| "General".to_string());
            let attributes = fmap.get("ATTR").map(|s| unescape_field(s));
            let embedding_b85 = fmap.get("EMB").cloned();

            regions.push(InspectedRegion {
                region_id: reg_id,
                kind,
                class_id: cls_id,
                class_name,
                category,
                confidence: conf_val,
                bounding_box: BoundingBox {
                    x: bx,
                    y: by,
                    width: bw,
                    height: bh,
                },
                dominant_color_rgb: rgb,
                coverage_percentage: coverage_pct,
                role,
                is_reflection,
                parent_structure,
                attributes,
                embedding_b85,
            });
        }
    }

    for line in txt_block.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("TXT:") {
            let parts = split_unescaped_pipes(trimmed);
            let mut tmap: HashMap<String, String> = HashMap::new();
            for p in parts {
                if let Some((k, v)) = p.split_once(':') {
                    tmap.insert(k.trim().to_string(), v.trim().to_string());
                }
            }
            let text_id = tmap.get("TXT").cloned().unwrap_or_else(|| "001".to_string());
            let conf: f64 = tmap.get("CONF").and_then(|s| s.parse().ok()).unwrap_or(1.0);
            let box_vals: Vec<i64> = tmap
                .get("BOX")
                .map(|s| s.split(',').filter_map(|n| n.trim().parse().ok()).collect())
                .unwrap_or_else(|| vec![0, 0, 0, 0]);
            let text_str = tmap.get("STR").map(|s| unescape_field(s)).unwrap_or_default();
            texts.push(InspectedText {
                text_id,
                confidence: conf,
                bounding_box: BoundingBox {
                    x: *box_vals.first().unwrap_or(&0),
                    y: *box_vals.get(1).unwrap_or(&0),
                    width: *box_vals.get(2).unwrap_or(&0),
                    height: *box_vals.get(3).unwrap_or(&0),
                },
                text: text_str,
            });
        }
    }

    let object_count = regions.iter().filter(|r| r.kind == "OBJ").count();
    let structure_count = regions.iter().filter(|r| r.kind == "STRUCT").count();
    let background_count = regions.iter().filter(|r| r.kind == "BG").count();
    let color_space = match c {
        4 => "RGBA",
        3 => "RGB",
        _ => "Grayscale",
    }
    .to_string();

    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;

    Ok(ImgstdInspectResult {
        protocol: first_line,
        width: w,
        height: h,
        channels: c,
        bit_depth: b,
        color_space,
        predictor: pred,
        integrity_sha256: sha256,
        scene_description: scene_desc,
        region_count: regions.len(),
        object_count,
        structure_count,
        background_count,
        text_count: texts.len(),
        regions,
        texts,
        inspection_time_ms: elapsed_ms,
        labelmap_offset: lbl_off,
        labelmap_len: lbl_len,
        txt_offset: txt_off,
        txt_len: txt_len.map(|v| v as u64),
        res_offset: res_off,
        res_len: res_len,
    })
}

/// Inspect a `.vidstd` file in sub-millisecond O(1) seek time.
pub fn inspect_vidstd_file(path: &str) -> Result<VidstdInspectResult, String> {
    let t0 = Instant::now();
    let mut file = File::open(path).map_err(|e| format!("Cannot open '{}': {}", path, e))?;
    let mut head_buf = vec![0u8; MAX_HDR_READ];
    let n = {
        let mut reader = BufReader::new(&mut file);
        reader
            .read(&mut head_buf)
            .map_err(|e| format!("Failed reading VIDSTD header: {}", e))?
    };
    let head = String::from_utf8_lossy(&head_buf[..n]);
    let first_line = head.lines().next().unwrap_or("").trim().to_string();
    if !first_line.starts_with("VIDSTD::") {
        return Err(format!("Not a valid VIDSTD file (magic='{}')", first_line));
    }

    let hdr_body = extract_tag_block(&head, "[VID_HDR]", "[/VID_HDR]")
        .ok_or_else(|| "Missing [VID_HDR]...[/VID_HDR] block".to_string())?;
    let hdr = parse_kv_block(hdr_body);

    let timeline_off: u64 = hdr
        .get("TIMELINE_OFFSET")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| "Missing TIMELINE_OFFSET".to_string())?;
    let timeline_len: usize = hdr
        .get("TIMELINE_LEN")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| "Missing TIMELINE_LEN".to_string())?;

    if timeline_len > MAX_TIMELINE_BYTES {
        return Err(format!(
            "TIMELINE_LEN ({} bytes) exceeds safety limit {}",
            timeline_len, MAX_TIMELINE_BYTES
        ));
    }

    let timeline_str = read_range_from_file(&mut file, timeline_off, timeline_len)?;

    let mut scenes = Vec::new();
    let mut tracked_objects = Vec::new();
    let mut text_events = Vec::new();
    let mut camera_motion_events = Vec::new();
    let mut audio_events = Vec::new();

    for line in timeline_str.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("SCENE:") {
            let parts = split_unescaped_pipes(trimmed);
            let mut m = HashMap::new();
            for p in parts {
                if let Some((k, v)) = p.split_once(':') {
                    m.insert(k.trim().to_string(), v.trim().to_string());
                }
            }
            scenes.push(VidstdScene {
                scene_id: m.get("SCENE").cloned().unwrap_or_else(|| "001".to_string()),
                frames: m.get("FRAMES").cloned().unwrap_or_default(),
                time: m.get("TIME").cloned().unwrap_or_default(),
                context: unescape_field(m.get("CONTEXT").map(|s| s.as_str()).unwrap_or("")),
            });
        } else if trimmed.starts_with("CAM_MOTION:") || trimmed.starts_with("CAM:") {
            let parts = split_unescaped_pipes(trimmed);
            let mut m = HashMap::new();
            for p in &parts {
                if let Some((k, v)) = p.split_once(':') {
                    m.insert(k.trim().to_string(), v.trim().to_string());
                }
            }
            let motion_id = parts
                .first()
                .map(|s| s.trim_start_matches("CAM_MOTION:").trim().to_string())
                .unwrap_or_default();
            camera_motion_events.push(VidstdCamMotion {
                motion_id,
                motion_type: m.get("TYPE").cloned().unwrap_or_else(|| "Static".to_string()),
                time: m.get("TIME").cloned().unwrap_or_default(),
                frames: m.get("FRAMES").cloned().unwrap_or_default(),
            });
        } else if trimmed.starts_with("AUD_EVT:") {
            let parts = split_unescaped_pipes(trimmed);
            let mut m = HashMap::new();
            for p in &parts {
                if let Some((k, v)) = p.split_once(':') {
                    m.insert(k.trim().to_string(), v.trim().to_string());
                }
            }
            let audio_id = parts
                .first()
                .map(|s| s.trim_start_matches("AUD_EVT:").trim().to_string())
                .unwrap_or_default();
            audio_events.push(VidstdAudioEvent {
                audio_id,
                frames: m.get("FRAMES").cloned().unwrap_or_default(),
                time: m.get("TIME").cloned().unwrap_or_default(),
                dominant: m.get("DOMINANT").cloned().unwrap_or_default(),
                tags: unescape_field(m.get("TAGS").map(|s| s.as_str()).unwrap_or("")),
            });
        } else if trimmed.starts_with("TRK:") {
            let parts = split_unescaped_pipes(trimmed);
            let mut m = HashMap::new();
            for p in &parts {
                if let Some((k, v)) = p.split_once(':') {
                    m.insert(k.trim().to_string(), v.trim().to_string());
                }
            }
            let dominant_rgb = m
                .get("RGB")
                .map(|s| s.split(',').filter_map(|n| n.trim().parse().ok()).collect())
                .unwrap_or_else(|| vec![0, 0, 0]);
            tracked_objects.push(VidstdTrack {
                track_id: parts.first().cloned().unwrap_or_default(),
                kind: m.get("KIND").cloned().unwrap_or_else(|| "OBJ".to_string()),
                class_id: m.get("CLS").cloned().unwrap_or_default(),
                confidence: m.get("CONF").and_then(|s| s.parse().ok()).unwrap_or(1.0),
                first_frame: m.get("FIRST_F").cloned().unwrap_or_default(),
                last_frame: m.get("LAST_F").cloned().unwrap_or_default(),
                time: m.get("TIME").cloned().unwrap_or_default(),
                frames: m.get("FRAMES").cloned().unwrap_or_default(),
                motion: m.get("MOTION").cloned().unwrap_or_default(),
                path: m.get("PATH").cloned().unwrap_or_default(),
                coverage: m.get("COV").cloned().unwrap_or_default(),
                dominant_rgb,
                role: m.get("ROLE").cloned().unwrap_or_else(|| "SECONDARY".to_string()),
                inside_of: m.get("INSIDE_OF").cloned(),
                action: m.get("ACTION").cloned(),
            });
        } else if trimmed.starts_with("TXT_TRK:") {
            let parts = split_unescaped_pipes(trimmed);
            let mut m = HashMap::new();
            for p in &parts {
                if let Some((k, v)) = p.split_once(':') {
                    m.insert(k.trim().to_string(), v.trim().to_string());
                }
            }
            text_events.push(VidstdTextEvent {
                text_track_id: parts.first().cloned().unwrap_or_default(),
                text: unescape_field(m.get("STR").map(|s| s.as_str()).unwrap_or("")),
                confidence: m.get("CONF").and_then(|s| s.parse().ok()).unwrap_or(1.0),
                first_frame: m.get("FIRST_F").cloned().unwrap_or_default(),
                last_frame: m.get("LAST_F").cloned().unwrap_or_default(),
                time: m.get("TIME").cloned().unwrap_or_default(),
                frames: m.get("FRAMES").cloned().unwrap_or_default(),
                bbox: m.get("BOX").cloned().unwrap_or_default(),
            });
        }
    }

    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;

    Ok(VidstdInspectResult {
        protocol: first_line,
        width: hdr.get("W").and_then(|s| s.parse().ok()).unwrap_or(0),
        height: hdr.get("H").and_then(|s| s.parse().ok()).unwrap_or(0),
        channels: hdr.get("C").and_then(|s| s.parse().ok()).unwrap_or(3),
        fps: hdr.get("FPS").and_then(|s| s.parse().ok()).unwrap_or(0.0),
        total_frames: hdr.get("TOTAL_FRAMES").and_then(|s| s.parse().ok()).unwrap_or(0),
        duration_seconds: hdr
            .get("DURATION")
            .and_then(|s| s.trim_end_matches('s').parse().ok())
            .unwrap_or(0.0),
        gop_size: hdr.get("GOP_SIZE").and_then(|s| s.parse().ok()).unwrap_or(0),
        total_gops: hdr.get("TOTAL_GOPS").and_then(|s| s.parse().ok()).unwrap_or(0),
        scene_count: hdr
            .get("SCENE_COUNT")
            .and_then(|s| s.parse().ok())
            .unwrap_or(scenes.len()),
        stream_sha256: hdr.get("STREAM_SHA256").cloned().unwrap_or_default(),
        mode: hdr.get("MODE").cloned().unwrap_or_else(|| "LOSSLESS".to_string()),
        inspection_time_ms: elapsed_ms,
        scenes,
        tracked_objects,
        text_events,
        camera_motion_events,
        audio_events,
    })
}

/// Full lossless native decode of an `.imgstd` file (V02/V03/V04) to RGB/RGBA/Gray pixels.
/// Returns `(pixels, width, height, channels, expected_sha, decoded_sha)`.
pub fn decode_imgstd_file(path: &str) -> Result<(Vec<u8>, usize, usize, usize, String, String), String> {
    let raw_bytes = std::fs::read(path).map_err(|e| format!("Cannot read '{}': {}", path, e))?;
    let text = String::from_utf8(raw_bytes)
        .map_err(|e| format!("Invalid UTF-8 in IMGSTD file: {}", e))?;

    let first_line = text.lines().next().unwrap_or("").trim();
    if first_line.starts_with("IMGSTD::V01") {
        return Err("IMGSTD::V01 legacy streams are not supported by vidstd-fast decode; use `vidstd decode`".to_string());
    }

    let hdr_body = extract_tag_block(&text, "[HDR]", "[/HDR]")
        .ok_or_else(|| "Missing [HDR] block".to_string())?;
    let hdr = parse_kv_block(hdr_body);

    let w: usize = hdr
        .get("W")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| "Missing W".to_string())?;
    let h: usize = hdr
        .get("H")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| "Missing H".to_string())?;
    let c: usize = hdr.get("C").and_then(|s| s.parse().ok()).unwrap_or(3);
    let pred = hdr
        .get("PRED")
        .cloned()
        .unwrap_or_else(|| "ZSTD+YCOCG_HDELTA+BASE85".to_string());
    let expected_sha = hdr.get("SHA256").cloned().unwrap_or_default();

    if expected_sha == "SEMANTIC_REF" || pred.contains("SEMANTIC_REF") {
        return Err("Cannot decode pixels from a SEMANTIC_REF stream (contains no pixel residuals; use `inspect` instead)".to_string());
    }

    let encoding = if pred.contains("YCOCG_HDELTA") {
        "ZSTD+YCOCG_HDELTA+BASE85"
    } else if pred.contains("NONE") {
        "NONE"
    } else {
        "ZSTD+BASE85"
    };

    let sem_body = extract_tag_block(&text, "[SEM]", "[/SEM]")
        .ok_or_else(|| "Missing [SEM] block".to_string())?;
    let res_body = extract_tag_block(&text, "[RES]", "[/RES]")
        .or_else(|| {
            // [RES]\n<payload> to EOF or [/RES]
            text.find("[RES]").map(|idx| text[idx + 5..].trim())
        })
        .ok_or_else(|| "Missing [RES] block".to_string())?;

    let mut label_b85 = String::new();
    let mut lut_map: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    let mut explicit_lut = None;

    for line in sem_body.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("LABEL_MAP_Z85:") {
            label_b85 = rest.trim().to_string();
        } else if let Some(rest) = trimmed.strip_prefix("COLOR_LUT:") {
            // Format: id:r,g,b|id2:r,g,b
            let mut entries: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
            for item in rest.split('|') {
                if let Some((id_s, rgb_s)) = item.split_once(':') {
                    if let Ok(idx) = id_s.trim().parse::<usize>() {
                        if idx > 255 {
                            return Err(format!("Out-of-range label_id {} in COLOR_LUT", idx));
                        }
                        let cols: Vec<u8> = rgb_s
                            .split(',')
                            .filter_map(|x| x.trim().parse().ok())
                            .collect();
                        if !cols.is_empty() {
                            entries.insert(idx, cols);
                        }
                    }
                }
            }
            if !entries.is_empty() {
                explicit_lut = Some(entries);
            }
        } else if trimmed.starts_with("REG:") {
            let parts = split_unescaped_pipes(trimmed);
            let mut fmap: HashMap<String, String> = HashMap::new();
            for p in parts {
                if let Some((k, v)) = p.split_once(':') {
                    fmap.insert(k.trim().to_string(), v.trim().to_string());
                }
            }
            if let (Some(rid_s), Some(rgb_s)) = (fmap.get("REG"), fmap.get("RGB")) {
                if let Ok(rid) = rid_s.parse::<usize>() {
                    if rid > 255 {
                        return Err(format!("Out-of-range label_id {} in REG", rid));
                    }
                    let cols: Vec<u8> = rgb_s
                        .split(',')
                        .filter_map(|x| x.trim().parse().ok())
                        .collect();
                    if !cols.is_empty() {
                        // Label IDs in label_map correspond to region IDs (or 0-based depending on encoder;
                        // handled cleanly below).
                        lut_map.insert(rid, cols);
                    }
                }
            }
        }
    }

    let source_lut = explicit_lut.unwrap_or(lut_map);
    let max_idx = source_lut.keys().copied().max().unwrap_or(0);
    let mut lut_flat = vec![0u8; (max_idx + 1).max(256) * c];
    for (idx, cols) in source_lut {
        let copy_len = cols.len().min(c);
        lut_flat[idx * c..idx * c + copy_len].copy_from_slice(&cols[..copy_len]);
    }

    // Strip any whitespace/newlines from [RES] payload
    let res_clean: String = res_body.lines().map(str::trim).collect();
    let (pixels, decoded_sha) = decode_v02_reconstruct(
        label_b85.as_bytes(),
        res_clean.as_bytes(),
        &lut_flat,
        w,
        h,
        c,
        encoding,
    )?;

    Ok((pixels, w, h, c, expected_sha, decoded_sha))
}

/// Format an `ImgstdInspectResult` into LLM-friendly Markdown.
pub fn format_imgstd_llm(res: &ImgstdInspectResult) -> String {
    let mut out = String::new();
    out.push_str("# NON-VISION AI GROUND TRUTH IMAGE REFERENCE\n");
    out.push_str(&format!(
        "**Resolution**: {}x{} ({}) | **Protocol**: `{}`\n",
        res.width, res.height, res.color_space, res.protocol
    ));
    out.push_str(&format!("**Integrity**: SHA-256 `{}`\n", res.integrity_sha256));
    if !res.scene_description.is_empty() {
        out.push_str(&format!("\n## Scene Context\n{}\n", res.scene_description));
    }

    let objs: Vec<&InspectedRegion> = res
        .regions
        .iter()
        .filter(|r| r.kind == "OBJ" || r.kind == "STRUCT")
        .collect();
    if !objs.is_empty() {
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for r in &objs {
            let base = r.class_name.split('(').next().unwrap_or(&r.class_name).trim();
            *counts.entry(base.to_string()).or_insert(0) += 1;
        }
        let summary: Vec<String> = counts.iter().map(|(k, v)| format!("{}: {}", k, v)).collect();
        out.push_str(&format!(
            "\n## Detected Entities & Structures ({} total — {})\n",
            objs.len(),
            summary.join(", ")
        ));
        for r in objs {
            let attr = r
                .attributes
                .as_ref()
                .map(|a| format!(" — {}", a))
                .unwrap_or_default();
            let refl = if r.is_reflection {
                format!(
                    " (Reflected inside {})",
                    r.parent_structure.as_deref().unwrap_or("")
                )
            } else {
                String::new()
            };
            out.push_str(&format!(
                "- **{}** [{}]: box `({},{},{},{})`, cov `{:.2}%`{}{}\n",
                r.class_name,
                r.role,
                r.bounding_box.x,
                r.bounding_box.y,
                r.bounding_box.width,
                r.bounding_box.height,
                r.coverage_percentage,
                attr,
                refl
            ));
        }
    }

    if !res.texts.is_empty() {
        out.push_str("\n## Visible Typography & Signage (OCR)\n");
        for t in &res.texts {
            out.push_str(&format!("- \"{}\" (conf: {:.2})\n", t.text, t.confidence));
        }
    }
    out
}

/// Format a `VidstdInspectResult` into LLM-friendly Markdown.
pub fn format_vidstd_llm(res: &VidstdInspectResult) -> String {
    let mut out = String::new();
    out.push_str("# NON-VISION AI GROUND TRUTH VIDEO REFERENCE\n");
    out.push_str(&format!(
        "**Resolution**: {}x{} ({:.1} FPS, {} frames, {:.2}s) | **Protocol**: `{}` | **Mode**: `{}`\n",
        res.width, res.height, res.fps, res.total_frames, res.duration_seconds, res.protocol, res.mode
    ));
    out.push_str(&format!(
        "**Stream Integrity**: SHA-256 `{}` | **Scenes**: {}\n",
        res.stream_sha256, res.scene_count
    ));
    out.push_str("\n## Scenes & Visual Timeline\n");
    for sc in &res.scenes {
        out.push_str(&format!(
            "- **Scene {}** ({}): {}\n",
            sc.scene_id, sc.time, sc.context
        ));
    }
    out.push_str("\n## Tracked Physical Entities & Kinematics\n");
    for trk in &res.tracked_objects {
        let refl = trk
            .inside_of
            .as_ref()
            .map(|p| format!(" (Reflected inside {})", p))
            .unwrap_or_default();
        out.push_str(&format!(
            "- **{}** [{}]: active {}, trajectory: `{}`{}\n",
            trk.class_id, trk.role, trk.time, trk.path, refl
        ));
    }
    if !res.text_events.is_empty() {
        out.push_str("\n## Visible Signage & Typography (OCR)\n");
        for tx in &res.text_events {
            out.push_str(&format!("- Text: \"{}\" (Time: {})\n", tx.text, tx.time));
        }
    }
    if !res.camera_motion_events.is_empty() {
        out.push_str("\n## Camera Ego-Motion\n");
        for cam in &res.camera_motion_events {
            out.push_str(&format!(
                "- {} ({}, frames {}, time {})\n",
                cam.motion_type, cam.motion_id, cam.frames, cam.time
            ));
        }
    }
    if !res.audio_events.is_empty() {
        out.push_str("\n## Audio Events & Soundscape (PANNs MobileNetV2)\n");
        for aud in &res.audio_events {
            out.push_str(&format!(
                "- **{}** ({} | {}): {}\n",
                aud.audio_id, aud.time, aud.dominant, aud.tags
            ));
        }
    }
    out
}

/// Silence unused rayon import if inspector doesn't invoke par_iter directly.
#[allow(dead_code)]
fn _touch_rayon() {
    let _ = rayon::current_num_threads();
}
