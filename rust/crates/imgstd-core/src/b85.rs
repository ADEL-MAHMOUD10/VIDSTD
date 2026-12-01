//! RFC-1924 Base85 encoder and decoder bit-compatible with Python's `base64.b85encode` / `b85decode`.

const B85_ALPHABET: &[u8; 85] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~";

const fn build_decode_table() -> [u8; 256] {
    let mut table = [0xFFu8; 256];
    let mut i = 0;
    while i < 85 {
        table[B85_ALPHABET[i] as usize] = i as u8;
        i += 1;
    }
    table
}

const B85_DECODE: [u8; 256] = build_decode_table();

/// Encode raw bytes to an RFC-1924 Base85 ASCII string, matching Python `base64.b85encode`.
pub fn b85_encode(raw: &[u8]) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let rem = raw.len() % 4;
    let padding = if rem == 0 { 0 } else { 4 - rem };
    let full_chunks = raw.len() / 4;
    let out_len = full_chunks * 5 + if padding > 0 { 5 - padding } else { 0 };

    let mut out = Vec::with_capacity(out_len);

    for chunk in raw.chunks_exact(4) {
        let mut word = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let mut digits = [0u8; 5];
        for d in (0..5).rev() {
            digits[d] = B85_ALPHABET[(word % 85) as usize];
            word /= 85;
        }
        out.extend_from_slice(&digits);
    }

    if rem > 0 {
        let tail = &raw[full_chunks * 4..];
        let mut padded = [0u8; 4];
        padded[..rem].copy_from_slice(tail);
        let mut word = u32::from_be_bytes(padded);
        let mut digits = [0u8; 5];
        for d in (0..5).rev() {
            digits[d] = B85_ALPHABET[(word % 85) as usize];
            word /= 85;
        }
        out.extend_from_slice(&digits[..5 - padding]);
    }

    // SAFETY: Every byte written comes from B85_ALPHABET, which is pure ASCII.
    unsafe { String::from_utf8_unchecked(out) }
}

/// Decode an RFC-1924 Base85 string (or ASCII bytes) matching Python `base64.b85decode`.
pub fn b85_decode(input: &[u8]) -> Result<Vec<u8>, String> {
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let rem = input.len() % 5;
    if rem == 1 {
        return Err(format!(
            "Invalid Base85 length {}: cannot have remainder 1 mod 5",
            input.len()
        ));
    }
    let padding = if rem == 0 { 0 } else { 5 - rem };
    let full_chunks = input.len() / 5;
    let out_len = full_chunks * 4 + if padding > 0 { 4 - padding } else { 0 };
    let mut out = Vec::with_capacity(out_len);

    for (chunk_idx, chunk) in input.chunks_exact(5).enumerate() {
        let mut acc: u64 = 0;
        for (pos, &b) in chunk.iter().enumerate() {
            let val = B85_DECODE[b as usize];
            if val == 0xFF {
                return Err(format!(
                    "Invalid Base85 byte 0x{:02x} at position {}",
                    b,
                    chunk_idx * 5 + pos
                ));
            }
            acc = acc * 85 + (val as u64);
        }
        if acc > u32::MAX as u64 {
            return Err(format!(
                "Base85 chunk overflow (> u32::MAX) at chunk {}",
                chunk_idx
            ));
        }
        out.extend_from_slice(&(acc as u32).to_be_bytes());
    }

    if rem > 0 {
        let tail = &input[full_chunks * 5..];
        let mut acc: u64 = 0;
        for (pos, &b) in tail.iter().enumerate() {
            let val = B85_DECODE[b as usize];
            if val == 0xFF {
                return Err(format!(
                    "Invalid Base85 byte 0x{:02x} at position {}",
                    b,
                    full_chunks * 5 + pos
                ));
            }
            acc = acc * 85 + (val as u64);
        }
        for _ in 0..padding {
            // Pad with highest alphabet digit (84 = '~'), matching Python base64.b85decode
            acc = acc * 85 + 84;
        }
        if acc > u32::MAX as u64 {
            return Err("Base85 final chunk overflow (> u32::MAX)".to_string());
        }
        let bytes = (acc as u32).to_be_bytes();
        out.extend_from_slice(&bytes[..4 - padding]);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_b85_vectors_match_python() {
        // Known vectors verified against Python base64.b85encode
        assert_eq!(b85_encode(b""), "");
        assert_eq!(b85_encode(b"a"), "VE");
        assert_eq!(b85_encode(b"ab"), "VPX");
        assert_eq!(b85_encode(b"abc"), "VPaz");
        assert_eq!(b85_encode(b"abcd"), "VPa!s");
        assert_eq!(b85_encode(b"\x00\x00\x00\x00"), "00000");
        assert_eq!(b85_encode(b"\xff\xff\xff\xff"), "|NsC0");

        for sample in [
            b"".as_slice(),
            b"a",
            b"ab",
            b"abc",
            b"abcd",
            b"Hello, Rust + IMGSTD!",
            b"\x00\xff\x01\xfe\x7f\x80",
        ] {
            let enc = b85_encode(sample);
            let dec = b85_decode(enc.as_bytes()).expect("decode should succeed");
            assert_eq!(dec, sample);
        }
    }

    #[test]
    fn test_b85_rejects_invalid() {
        assert!(b85_decode(b"A").is_err());
        assert!(b85_decode(b"[\"abc").is_err());
        assert!(b85_decode(b"~~~~~").is_err()); // > u32::MAX
    }
}
