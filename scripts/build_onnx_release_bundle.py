"""
Build & Package Pre-Exported Pure-ONNX Weights Bundle for GitHub Releases.

Collects (and optionally exports if PyTorch/Ultralytics/OpenCLIP are installed)
all ONNX + NPZ + metadata assets needed for Zero-PyTorch runtime & CLI setup,
writes SHA-256 manifests (`onnx_manifest.json` and `SHA256SUMS.txt`), and packs
a GitHub-Release-ready archive (`vidstd-onnx-weights-bundle.zip`).
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import zipfile
from typing import Dict, List, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from imgstd_project.core.config import get_weights_root  # noqa: E402
from imgstd_project.core.extractor import (  # noqa: E402
    _STRUCTURAL_WORLD_CLASSES,
    YoloWorldSemanticExtractor,
    get_hybrid_yolo_world_ort,
    get_yolo_model,
)


def compute_sha256(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_onnx_assets(weights_dir: str, export_missing: bool = True) -> List[Tuple[str, str]]:
    """Returns list of (relative_archive_path, absolute_local_path) for Pure-ONNX assets."""
    if export_missing:
        # Ensure YOLO11n-seg ONNX exists in weights_dir
        get_yolo_model("yolo11n-seg.pt")
        # Ensure YOLO-World hybrid ONNX exists for primary open-vocab & structural vocabs
        get_hybrid_yolo_world_ort(YoloWorldSemanticExtractor.HYBRID_OPEN_CLASSES, "yolov8s-worldv2.pt")
        get_hybrid_yolo_world_ort(_STRUCTURAL_WORLD_CLASSES, "yolov8s-worldv2.pt")

    hybrid_sig = hashlib.sha256("\n".join(YoloWorldSemanticExtractor.HYBRID_OPEN_CLASSES).encode("utf-8")).hexdigest()[:16]
    struct_sig = hashlib.sha256("\n".join(_STRUCTURAL_WORLD_CLASSES).encode("utf-8")).hexdigest()[:16]

    desired_rel_paths = [
        "yolo11n-seg.onnx",
        f"yolov8s-worldv2_hybrid_{hybrid_sig}.onnx",
        f"yolov8s-worldv2_hybrid_{struct_sig}.onnx",
        os.path.join("MobileCLIP2-S0", "visual_model.onnx"),
        os.path.join("MobileCLIP2-S0", "prompt_bank_v1.npz"),
        os.path.join("MobileCLIP2-S0", "visual_meta.json"),
        os.path.join("panns_mobilenetv2", "panns_mobilenetv2.onnx"),
        os.path.join("panns_mobilenetv2", "class_labels_indices.csv"),
    ]

    found: List[Tuple[str, str]] = []
    for rel in desired_rel_paths:
        abs_p = os.path.join(weights_dir, rel)
        if os.path.isfile(abs_p):
            found.append((rel.replace("\\", "/"), abs_p))
        else:
            print(f"[!] Missing optional asset (skipped): {rel}", file=sys.stderr)
    return found


def build_bundle(
    weights_dir: str,
    out_dir: str,
    release_tag: str = "v1.0.0",
    export_missing: bool = True,
    sync_repo_manifest: bool = True,
) -> Dict[str, object]:
    os.makedirs(out_dir, exist_ok=True)
    assets = collect_onnx_assets(weights_dir, export_missing=export_missing)
    if not assets:
        raise RuntimeError(f"No ONNX assets found in '{weights_dir}'.")

    files_manifest: Dict[str, Dict[str, object]] = {}
    sha_lines: List[str] = []

    zip_path = os.path.join(out_dir, "vidstd-onnx-weights-bundle.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel_path, abs_path in assets:
            digest = compute_sha256(abs_path)
            size_bytes = os.path.getsize(abs_path)
            files_manifest[rel_path] = {
                "sha256": digest,
                "size_bytes": size_bytes,
            }
            sha_lines.append(f"{digest}  {rel_path}")
            zf.write(abs_path, arcname=rel_path)

        manifest_obj = {
            "schema": "imgstd-onnx-manifest-v1",
            "release_tag": release_tag,
            "archive": os.path.basename(zip_path),
            "files": files_manifest,
        }
        zf.writestr("onnx_manifest.json", json.dumps(manifest_obj, indent=2, sort_keys=True) + "\n")

    archive_sha256 = compute_sha256(zip_path)
    manifest_obj = {
        "schema": "imgstd-onnx-manifest-v1",
        "release_tag": release_tag,
        "archive": os.path.basename(zip_path),
        "archive_sha256": archive_sha256,
        "archive_size_bytes": os.path.getsize(zip_path),
        "files": files_manifest,
    }

    manifest_out = os.path.join(out_dir, "onnx_manifest.json")
    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(manifest_obj, f, indent=2, sort_keys=True)
        f.write("\n")

    sums_out = os.path.join(out_dir, "SHA256SUMS.txt")
    with open(sums_out, "w", encoding="utf-8") as f:
        f.write(f"{archive_sha256}  {os.path.basename(zip_path)}\n")
        for line in sha_lines:
            f.write(line + "\n")

    if sync_repo_manifest:
        repo_manifest = os.path.join(REPO_ROOT, "imgstd_project", "spec", "onnx_manifest.json")
        shutil.copy2(manifest_out, repo_manifest)
        print(f"[+] Synced pinned SHA-256 manifest -> {repo_manifest}")

    print(f"[+] Built ONNX release bundle: {zip_path} ({manifest_obj['archive_size_bytes'] / (1024 * 1024):.2f} MB)")
    print(f"[+] Archive SHA-256: {archive_sha256}")
    print(f"[+] Files included ({len(files_manifest)}):")
    for rel, meta in files_manifest.items():
        print(f"    - {rel:<52} {meta['sha256'][:16]}... ({meta['size_bytes']} B)")
    return manifest_obj


def main():
    parser = argparse.ArgumentParser(description="Build & SHA-256 sign Pure-ONNX release bundle for VIDSTD")
    parser.add_argument("--weights-dir", default=get_weights_root(), help="Source weights directory")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "dist", "onnx_release"), help="Output release folder")
    parser.add_argument("--tag", default="v1.0.0", help="Release tag recorded in manifest")
    parser.add_argument("--no-export", action="store_true", help="Do not invoke torch/ultralytics to export missing ONNX files")
    parser.add_argument("--no-sync", action="store_true", help="Do not update imgstd_project/spec/onnx_manifest.json")
    args = parser.parse_args()

    build_bundle(
        weights_dir=args.weights_dir,
        out_dir=args.out_dir,
        release_tag=args.tag,
        export_missing=not args.no_export,
        sync_repo_manifest=not args.no_sync,
    )


if __name__ == "__main__":
    main()
