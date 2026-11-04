"""Input-file validation before any request is sent to the local VLM."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
MIME_TYPES = {"PNG": "image/png", "JPEG": "image/jpeg"}


class VLMInputError(ValueError):
    """The supplied photo is missing, unsupported, empty, or not decodable."""


def read_supported_image(photo_path: str | Path) -> tuple[bytes, str]:
    """Read and fully decode a PNG or JPEG, returning its bytes and actual MIME type."""
    path = Path(photo_path)
    if not path.is_file():
        raise VLMInputError(f"Image file does not exist or is not a regular file: {path}")
    suffix = path.suffix.casefold()
    expected_format = SUPPORTED_EXTENSIONS.get(suffix)
    if expected_format is None:
        raise VLMInputError(
            f"Unsupported image format '{suffix or '(no extension)'}'; supported formats are PNG and JPEG"
        )
    try:
        image_bytes = path.read_bytes()
    except OSError as exc:
        raise VLMInputError(f"Unable to read image file: {path}") from exc
    if not image_bytes:
        raise VLMInputError(f"Image file is empty: {path}")

    try:
        with Image.open(BytesIO(image_bytes)) as image:
            actual_format = image.format
            if actual_format not in MIME_TYPES:
                raise VLMInputError(
                    f"Unsupported image content '{actual_format or 'unknown'}'; supported formats are PNG and JPEG"
                )
            if actual_format != expected_format:
                raise VLMInputError(
                    f"Image extension '{suffix}' does not match its {actual_format} content"
                )
            if image.width < 1 or image.height < 1:
                raise VLMInputError(f"Image dimensions are invalid: {path}")
            image.verify()
        # verify() checks the container structure; load() separately checks that all pixels decode.
        with Image.open(BytesIO(image_bytes)) as image:
            image.load()
    except VLMInputError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError, ValueError) as exc:
        raise VLMInputError(f"Image file is invalid or damaged: {path}") from exc

    return image_bytes, MIME_TYPES[actual_format]
