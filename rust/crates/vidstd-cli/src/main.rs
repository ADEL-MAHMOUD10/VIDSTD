//! `vidstd-fast` — Zero-Python native Rust CLI for instant (< 5 ms) IMGSTD & VIDSTD
//! semantic inspection, cryptographic SHA-256 verification, and lossless PNG decoding.

use clap::{Parser, Subcommand};
use imgstd_core::inspector::{
    decode_imgstd_file, format_imgstd_llm, format_vidstd_llm, inspect_imgstd_file,
    inspect_vidstd_file,
};
use std::fs::File;
use std::io::BufWriter;
use std::process;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "vidstd-fast",
    version = "1.0.0",
    about = "Ultra-fast zero-Python Rust CLI for IMGSTD & VIDSTD inspect, decode, and verify"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect an .imgstd file in O(1) seek time without decoding pixels
    Inspect {
        /// Path to .imgstd file
        file: String,
        /// Emit full structured JSON
        #[arg(long)]
        json: bool,
        /// Emit compact Non-Vision AI Ground Truth Markdown
        #[arg(long)]
        llm: bool,
    },
    /// Inspect a .vidstd video stream in O(1) seek time without decoding frames
    VidInspect {
        /// Path to .vidstd file
        file: String,
        /// Emit full structured JSON
        #[arg(long)]
        json: bool,
        /// Emit compact Non-Vision AI Ground Truth Markdown
        #[arg(long)]
        llm: bool,
    },
    /// Losslessly decode an .imgstd file to PNG with SHA-256 verification
    Decode {
        /// Path to .imgstd file
        file: String,
        /// Output PNG path
        #[arg(short, long, default_value = "restored.png")]
        output: String,
    },
    /// Cryptographically verify bit-exact integrity of an .imgstd file without writing PNG
    Verify {
        /// Path to .imgstd file
        file: String,
    },
}

fn write_png(path: &str, pixels: &[u8], w: usize, h: usize, c: usize) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("Cannot create '{}': {}", path, e))?;
    let writer = BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, w as u32, h as u32);
    let color = match c {
        1 => png::ColorType::Grayscale,
        3 => png::ColorType::Rgb,
        4 => png::ColorType::Rgba,
        _ => return Err(format!("Unsupported channel count {} for PNG", c)),
    };
    encoder.set_color(color);
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder
        .write_header()
        .map_err(|e| format!("PNG header error: {}", e))?;
    png_writer
        .write_image_data(pixels)
        .map_err(|e| format!("PNG write error: {}", e))?;
    Ok(())
}

fn main() {
    let cli = Cli::parse();
    let t_total = Instant::now();

    match cli.command {
        Commands::Inspect { file, json, llm } => match inspect_imgstd_file(&file) {
            Ok(res) => {
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&res).unwrap_or_else(|_| "{}".to_string())
                    );
                } else if llm {
                    print!("{}", format_imgstd_llm(&res));
                } else {
                    println!("[*] Inspecting IMGSTD (Rust native): {}", file);
                    println!("[+] Inspection finished in {:.3} ms", res.inspection_time_ms);
                    println!("    - Protocol:         {}", res.protocol);
                    println!(
                        "    - Canvas:           {}x{} ({})",
                        res.width, res.height, res.color_space
                    );
                    println!("    - SHA-256:          {}", res.integrity_sha256);
                    println!("    - Visible Texts:    {}", res.text_count);
                    println!("    - Structures:       {}", res.structure_count);
                    println!("    - Physical Objects: {}", res.object_count);
                    println!("    - Background Zones: {}", res.background_count);
                    if !res.scene_description.is_empty() {
                        println!("\n--- Scene Context ---\n  {}", res.scene_description);
                    }
                }
            }
            Err(e) => {
                eprintln!("[!] Error inspecting '{}': {}", file, e);
                process::exit(1);
            }
        },

        Commands::VidInspect { file, json, llm } => match inspect_vidstd_file(&file) {
            Ok(res) => {
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&res).unwrap_or_else(|_| "{}".to_string())
                    );
                } else if llm {
                    print!("{}", format_vidstd_llm(&res));
                } else {
                    println!("[*] Inspecting VIDSTD (Rust native): {}", file);
                    println!("[+] Inspection finished in {:.3} ms", res.inspection_time_ms);
                    println!("    - Protocol:       {}", res.protocol);
                    println!(
                        "    - Resolution:     {}x{} ({} channels)",
                        res.width, res.height, res.channels
                    );
                    println!(
                        "    - Duration:       {:.2}s ({} frames @ {:.1} FPS)",
                        res.duration_seconds, res.total_frames, res.fps
                    );
                    println!(
                        "    - GOP Structure:  {} GOPs (GOP Size: {}) | Mode: {}",
                        res.total_gops, res.gop_size, res.mode
                    );
                    println!("    - Stream SHA-256: {}", res.stream_sha256);
                    println!("    - Scenes:         {}", res.scenes.len());
                    println!("    - Tracked Objs:   {}", res.tracked_objects.len());
                    println!("    - Text Events:    {}", res.text_events.len());
                    println!("    - Audio Events:   {}", res.audio_events.len());
                }
            }
            Err(e) => {
                eprintln!("[!] Error inspecting VIDSTD '{}': {}", file, e);
                process::exit(1);
            }
        },

        Commands::Decode { file, output } => match decode_imgstd_file(&file) {
            Ok((pixels, w, h, c, expected_sha, decoded_sha)) => {
                let verified = !expected_sha.is_empty() && expected_sha == decoded_sha;
                if !expected_sha.is_empty() && !verified {
                    eprintln!(
                        "[!] SHA-256 mismatch! Expected {}, got {}",
                        expected_sha, decoded_sha
                    );
                    process::exit(2);
                }
                if let Err(e) = write_png(&output, &pixels, w, h, c) {
                    eprintln!("[!] {}", e);
                    process::exit(1);
                }
                let elapsed = t_total.elapsed().as_secs_f64() * 1000.0;
                println!("[+] Decoded {} ({}x{}x{}) -> {} in {:.2} ms", file, w, h, c, output, elapsed);
                println!("    - SHA-256 Verified: {} ({})", verified, decoded_sha);
            }
            Err(e) => {
                eprintln!("[!] Decode failed: {}", e);
                process::exit(1);
            }
        },

        Commands::Verify { file } => match decode_imgstd_file(&file) {
            Ok((_pixels, w, h, c, expected_sha, decoded_sha)) => {
                let verified = !expected_sha.is_empty() && expected_sha == decoded_sha;
                let elapsed = t_total.elapsed().as_secs_f64() * 1000.0;
                if verified {
                    println!(
                        "[+] VERIFIED OK: {} ({}x{}x{}) SHA-256={} in {:.2} ms",
                        file, w, h, c, decoded_sha, elapsed
                    );
                } else {
                    eprintln!(
                        "[!] VERIFICATION FAILED: expected {}, got {}",
                        expected_sha, decoded_sha
                    );
                    process::exit(2);
                }
            }
            Err(e) => {
                eprintln!("[!] Verification error: {}", e);
                process::exit(1);
            }
        },
    }
}
