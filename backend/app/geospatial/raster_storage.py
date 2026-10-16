"""Secure Raster Storage Manager for GeoTIFF and Scientific Raster Products.

Preserves original satellite GeoTIFF/TIFF files completely unchanged as the immutable
source of truth for scientific analysis. Segregates analysis data from visualization proxies.

Directory layout:
    storage/
      originals/   <- Untouched, byte-exact GeoTIFF/TIFF files keyed by file_id
      previews/    <- Derived PNG/JPG display proxies strictly for frontend visualization
      metadata/    <- Serialized geospatial metadata JSON files
"""
import os
import re
import uuid
import hashlib
import json
import logging
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

logger = logging.getLogger("satquery.geospatial.storage")

BASE_STORAGE_DIR = os.getenv("SATQUERY_STORAGE_DIR", "storage")
ORIGINALS_DIR = os.path.join(BASE_STORAGE_DIR, "originals")
PREVIEWS_DIR = os.path.join(BASE_STORAGE_DIR, "previews")
METADATA_DIR = os.path.join(BASE_STORAGE_DIR, "metadata")

ALLOWED_EXTENSIONS = {".tif", ".tiff"}
MAX_UPLOAD_SIZE_BYTES = 200 * 1024 * 1024  # 200 MB maximum upload size


def init_storage_dirs() -> None:
    """Ensure all storage directories exist."""
    os.makedirs(ORIGINALS_DIR, exist_ok=True)
    os.makedirs(PREVIEWS_DIR, exist_ok=True)
    os.makedirs(METADATA_DIR, exist_ok=True)


def sanitize_filename(filename: str) -> str:
    """Sanitize client-provided filename to prevent path traversal and shell injection."""
    clean = os.path.basename(filename)
    # Strip any characters outside alphanumerics, hyphens, underscores, dots
    clean = re.sub(r"[^a-zA-Z0-9._-]", "_", clean)
    return clean or "uploaded_raster.tif"


class RasterStorage:
    """Manages secure storage, retrieval, and integrity verification of GeoTIFF files."""

    @staticmethod
    def is_valid_extension(filename: str) -> bool:
        """Verify filename has an authorized TIFF extension."""
        ext = Path(filename).suffix.lower()
        return ext in ALLOWED_EXTENSIONS

    @staticmethod
    def save_original(file_bytes: bytes, original_filename: str) -> Tuple[str, str, str]:
        """Save the uploaded original raster bytes completely untouched.
        
        Args:
            file_bytes: Raw binary content of the uploaded TIFF
            original_filename: Client-provided filename
            
        Returns:
            Tuple of (file_id, stored_path, sha256_hash)
            
        Raises:
            ValueError: If file size exceeds limit or extension is invalid
        """
        init_storage_dirs()

        if len(file_bytes) > MAX_UPLOAD_SIZE_BYTES:
            raise ValueError(f"File size exceeds maximum allowed upload limit of {MAX_UPLOAD_SIZE_BYTES // (1024*1024)} MB.")

        if not RasterStorage.is_valid_extension(original_filename):
            raise ValueError(f"Unsupported file format for '{original_filename}'. Only .tif and .tiff files are accepted.")

        file_id = f"tif_{uuid.uuid4().hex[:12]}"
        safe_name = sanitize_filename(original_filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            ext = ".tif"

        stored_filename = f"{file_id}{ext}"
        target_path = os.path.join(ORIGINALS_DIR, stored_filename)

        sha256 = hashlib.sha256(file_bytes).hexdigest()

        # Write original bytes atomically
        temp_path = f"{target_path}.tmp"
        try:
            with open(temp_path, "wb") as f:
                f.write(file_bytes)
            os.replace(temp_path, target_path)
        except Exception as e:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise IOError(f"Failed to persist original TIFF: {e}") from e

        logger.info("Saved original raster: file_id=%s, path=%s, size=%d bytes, sha256=%s",
                    file_id, target_path, len(file_bytes), sha256)

        return file_id, target_path, sha256

    @staticmethod
    def get_original_path(file_id: str) -> Optional[str]:
        """Retrieve filesystem path to original unmutated TIFF by file_id."""
        for ext in ALLOWED_EXTENSIONS:
            candidate = os.path.join(ORIGINALS_DIR, f"{file_id}{ext}")
            if os.path.isfile(candidate):
                return candidate
        return None

    @staticmethod
    def get_preview_path(file_id: str) -> str:
        """Get standard filesystem path for a preview PNG."""
        init_storage_dirs()
        return os.path.join(PREVIEWS_DIR, f"{file_id}.png")

    @staticmethod
    def save_metadata(file_id: str, metadata_dict: Dict[str, Any]) -> str:
        """Persist extracted raster metadata as JSON."""
        init_storage_dirs()
        target_path = os.path.join(METADATA_DIR, f"{file_id}.json")
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(metadata_dict, f, indent=2)
        return target_path

    @staticmethod
    def get_metadata(file_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve persisted raster metadata as dict."""
        meta_path = os.path.join(METADATA_DIR, f"{file_id}.json")
        if os.path.isfile(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    @staticmethod
    def verify_integrity(file_id: str, expected_sha256: str) -> bool:
        """Verify that the stored original TIFF has not been modified or overwritten."""
        path = RasterStorage.get_original_path(file_id)
        if not path or not os.path.isfile(path):
            return False
        with open(path, "rb") as f:
            current_sha = hashlib.sha256(f.read()).hexdigest()
        return current_sha == expected_sha256

    @staticmethod
    def cleanup(file_id: str) -> None:
        """Clean up all artifacts associated with a file_id if validation fails."""
        orig_path = RasterStorage.get_original_path(file_id)
        if orig_path and os.path.exists(orig_path):
            try:
                os.remove(orig_path)
            except OSError:
                pass

        prev_path = RasterStorage.get_preview_path(file_id)
        if os.path.exists(prev_path):
            try:
                os.remove(prev_path)
            except OSError:
                pass

        meta_path = os.path.join(METADATA_DIR, f"{file_id}.json")
        if os.path.exists(meta_path):
            try:
                os.remove(meta_path)
            except OSError:
                pass
