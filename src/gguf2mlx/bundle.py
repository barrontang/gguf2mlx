"""Packaging and SHA-256 verification for ``.mlx`` model bundles."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

_MAX_MANIFEST_BYTES = 16 * 1024 * 1024


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_safe_bundle_path(path: str) -> bool:
    if "\\" in path:
        return False
    pure = PurePosixPath(path)
    if pure.is_absolute():
        return False
    if str(pure) != path:
        return False
    if any(part in {".", ".."} for part in pure.parts):
        return False
    return len(pure.parts) > 0


def package_mlx_directory(model_dir: str, output_bundle: str | None = None) -> bool:
    """Package an MLX model directory into a .mlx bundle with manifest hashes."""
    model_path = Path(model_dir)
    if not model_path.exists() or not model_path.is_dir():
        print(f"❌ MLX model directory not found: {model_dir}")
        return False

    bundle_path = Path(output_bundle) if output_bundle else model_path.with_suffix(".mlx")
    if bundle_path.suffix != ".mlx":
        bundle_path = bundle_path.with_suffix(".mlx")

    if bundle_path.exists():
        print(f"❌ Output bundle already exists: {bundle_path}")
        return False

    resolved_model_path = model_path.resolve()
    files: list[Path] = []
    for candidate in sorted(model_path.rglob("*")):
        if candidate.is_symlink():
            print(f"❌ Refusing to package symlink inside model directory: {candidate}")
            return False
        if candidate.is_file():
            if not candidate.resolve().is_relative_to(resolved_model_path):
                print(f"❌ File escapes model directory: {candidate}")
                return False
            files.append(candidate)
    if not files:
        print(f"❌ MLX model directory is empty: {model_path}")
        return False

    manifest_files: list[dict[str, Any]] = []
    for file_path in files:
        rel_path = file_path.relative_to(model_path).as_posix()
        manifest_files.append(
            {
                "path": rel_path,
                "size": file_path.stat().st_size,
                "sha256": _sha256_file(file_path),
            }
        )

    manifest = {
        "format": "gguf2mlx.mlx_bundle.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_model_dir": model_path.name,
        "file_count": len(manifest_files),
        "files": manifest_files,
    }

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{bundle_path.name}.", suffix=".tmp", dir=bundle_path.parent
    )
    os.close(fd)
    tmp_bundle = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_bundle, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for entry in manifest_files:
                zf.write(model_path / entry["path"], arcname=entry["path"])
            zf.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        tmp_bundle.replace(bundle_path)
    finally:
        tmp_bundle.unlink(missing_ok=True)

    bundle_sha = _sha256_file(bundle_path)
    sha_path = bundle_path.with_suffix(bundle_path.suffix + ".sha256")
    sha_path.write_text(f"{bundle_sha}  {bundle_path.name}\n", encoding="utf-8")

    print(f"✅ Packed MLX bundle: {bundle_path}")
    print(f"  ✓ Manifest: {manifest['file_count']} files with SHA-256 hashes")
    print(f"  ✓ Bundle SHA-256: {bundle_sha}")
    print(f"  ✓ Sidecar hash file: {sha_path}")
    verified = verify_mlx_bundle(str(bundle_path))
    if not verified:
        bundle_path.unlink(missing_ok=True)
        sha_path.unlink(missing_ok=True)
        print("❌ Verification failed; removed generated bundle artifacts")
        return False
    return True


def verify_mlx_bundle(bundle_path: str) -> bool:
    """Verify a .mlx bundle against its embedded manifest and optional sidecar SHA."""
    path = Path(bundle_path)
    if not path.exists() or not path.is_file():
        print(f"❌ Bundle not found: {bundle_path}")
        return False

    try:
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
            raw_names = [info.filename for info in infos]
            names = set(raw_names)
            if len(raw_names) != len(names):
                print("❌ Archive contains duplicate member names")
                return False
            if "manifest.json" not in names:
                print("❌ Missing manifest.json in bundle")
                return False

            manifest_info = zf.getinfo("manifest.json")
            if manifest_info.file_size > _MAX_MANIFEST_BYTES:
                print(f"❌ manifest.json exceeds size limit ({manifest_info.file_size} bytes)")
                return False
            with zf.open(manifest_info) as mf:
                manifest_raw = mf.read(_MAX_MANIFEST_BYTES + 1)
            if len(manifest_raw) > _MAX_MANIFEST_BYTES:
                print("❌ manifest.json expanded past size limit")
                return False
            manifest = json.loads(manifest_raw.decode("utf-8"))
            if not isinstance(manifest, dict):
                print("❌ Invalid manifest format: manifest.json must be an object")
                return False
            expected_files = manifest.get("files", [])
            if not isinstance(expected_files, list):
                print("❌ Invalid manifest format: files must be a list")
                return False

            manifest_paths = set()
            for entry in expected_files:
                if not isinstance(entry, dict):
                    print("❌ Invalid manifest entry: each file entry must be an object")
                    return False
                rel_path = entry.get("path")
                if not isinstance(rel_path, str):
                    print("❌ Invalid manifest entry: path must be a string")
                    return False
                if not _is_safe_bundle_path(rel_path):
                    print(f"❌ Invalid manifest entry path: {rel_path}")
                    return False
                if rel_path in manifest_paths:
                    print(f"❌ Duplicate manifest entry path: {rel_path}")
                    return False
                manifest_paths.add(rel_path)

            zip_entries = {name for name in names if not name.endswith("/")}
            if len(zip_entries) != len(names):
                print("❌ Archive contains directory entries; only files are allowed")
                return False
            for name in zip_entries:
                if name == "manifest.json":
                    continue
                if not _is_safe_bundle_path(name):
                    print(f"❌ Invalid archive member path: {name}")
                    return False

            allowed_entries = set(manifest_paths)
            allowed_entries.add("manifest.json")
            if zip_entries != allowed_entries:
                missing = sorted(allowed_entries - zip_entries)
                extra = sorted(zip_entries - allowed_entries)
                if missing:
                    print(f"❌ Missing files in bundle: {missing}")
                if extra:
                    print(f"❌ Extra files in bundle not in manifest: {extra}")
                return False

            for entry in expected_files:
                rel_path = entry.get("path")
                expected_sha = entry.get("sha256")
                expected_size = entry.get("size")
                if not rel_path:
                    print("❌ Invalid manifest entry: missing path")
                    return False
                if not isinstance(expected_sha, str) or not re.fullmatch(
                    r"[0-9a-f]{64}", expected_sha
                ):
                    print(f"❌ Invalid manifest entry sha256 for {rel_path}: {expected_sha}")
                    return False
                if (
                    not isinstance(expected_size, int)
                    or isinstance(expected_size, bool)
                    or expected_size < 0
                ):
                    print(f"❌ Invalid manifest entry size for {rel_path}: {expected_size}")
                    return False
                hasher = hashlib.sha256()
                actual_size = 0
                with zf.open(rel_path) as f:
                    while True:
                        chunk = f.read(1024 * 1024)
                        if not chunk:
                            break
                        actual_size += len(chunk)
                        if actual_size > expected_size:
                            print(
                                f"❌ Size mismatch for {rel_path}: "
                                f"exceeded expected {expected_size} bytes"
                            )
                            return False
                        hasher.update(chunk)
                actual_sha = hasher.hexdigest()
                if actual_size != expected_size:
                    print(
                        f"❌ Size mismatch for {rel_path}: "
                        f"expected {expected_size}, got {actual_size}"
                    )
                    return False
                if actual_sha != expected_sha:
                    print(f"❌ SHA-256 mismatch for {rel_path}")
                    print(f"   expected: {expected_sha}")
                    print(f"   actual:   {actual_sha}")
                    return False
    except (OSError, zipfile.BadZipFile, json.JSONDecodeError, TypeError, ValueError) as error:
        print(f"❌ Bundle verification failed: {error}")
        return False

    sidecar_path = path.with_suffix(path.suffix + ".sha256")
    if sidecar_path.exists():
        try:
            line = sidecar_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as error:
            print(f"❌ Could not read sidecar hash file {sidecar_path}: {error}")
            return False
        match = re.fullmatch(r"([0-9a-f]{64})(?:\s{2}.+)?", line)
        if not match:
            print(f"❌ Invalid sidecar hash format: {sidecar_path}")
            return False
        expected_bundle_sha = match.group(1)
        actual_bundle_sha = _sha256_file(path)
        if expected_bundle_sha != actual_bundle_sha:
            print("❌ Bundle SHA-256 mismatch against sidecar file")
            print(f"   expected: {expected_bundle_sha}")
            print(f"   actual:   {actual_bundle_sha}")
            return False

    print(f"✅ Bundle verification passed: {path}")
    return True
