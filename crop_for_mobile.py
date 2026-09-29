"""Center-crop generated photos to a configurable mobile-camera aspect ratio.

The generated images contain a centered card, so a centered crop removes excess
scene area without changing the card's position.  The input tree is never
modified; state/background/preset directories are mirrored under the output
directory.

Typical usage::

    python3 crop_for_mobile.py \
        --input-dir compressed_final_photos \
        --output-dir compressed_final_photos_mobile

The default target is 4:3 in landscape and 3:4 in portrait, matching the
native camera framing used by many phones.  Use ``--landscape-ratio`` to try a
different framing such as ``16:9``; the portrait ratio is derived from it.
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageOps


LOGGER = logging.getLogger(__name__)
SUPPORTED_IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".webp"}
DEFAULT_INPUT_DIR = Path("compressed_final_photos")
DEFAULT_OUTPUT_DIR = Path("compressed_final_photos_mobile")
DEFAULT_LANDSCAPE_RATIO = 4 / 3
DEFAULT_JPEG_QUALITY = 92


@dataclass
class CropSummary:
    """Results from a crop run."""

    processed: list[Path] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)
    failures: dict[Path, str] = field(default_factory=dict)


def _find_images(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def parse_ratio(value: str) -> float:
    """Parse a positive ratio such as ``4:3`` or ``1.3333``."""
    text = value.strip()
    try:
        if ":" in text:
            numerator_text, denominator_text = text.split(":", 1)
            numerator = float(numerator_text)
            denominator = float(denominator_text)
            ratio = numerator / denominator
        else:
            ratio = float(text)
    except (ValueError, ZeroDivisionError) as error:
        raise argparse.ArgumentTypeError(
            f"Invalid aspect ratio {value!r}; use WIDTH:HEIGHT or a positive number"
        ) from error
    if ratio <= 0:
        raise argparse.ArgumentTypeError("Aspect ratio must be greater than zero")
    return ratio


def target_ratio_for_size(size: tuple[int, int], landscape_ratio: float) -> float:
    """Return the target width/height ratio for the image's orientation."""
    width, height = size
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {size}")
    return landscape_ratio if width >= height else 1.0 / landscape_ratio


def centered_crop_box(
    size: tuple[int, int],
    target_ratio: float,
) -> tuple[int, int, int, int]:
    """Return a centered crop box that exactly matches ``target_ratio``."""
    width, height = size
    if target_ratio <= 0:
        raise ValueError("target_ratio must be greater than zero")
    source_ratio = width / height
    if source_ratio > target_ratio:
        # Too wide: retain all rows and remove equal-width side margins.
        crop_width = max(1, min(width, round(height * target_ratio)))
        left = (width - crop_width) // 2
        return left, 0, left + crop_width, height

    # Too tall (or already exact): retain all columns and remove equal-height
    # top/bottom margins.  The exact-ratio case returns the original box.
    crop_height = max(1, min(height, round(width / target_ratio)))
    top = (height - crop_height) // 2
    return 0, top, width, top + crop_height


def edge_crop_box(
    size: tuple[int, int],
    edge_crop_percent: float,
) -> tuple[int, int, int, int]:
    """Return a symmetric box after removing a percentage from every edge."""
    width, height = size
    if not 0 <= edge_crop_percent < 50:
        raise ValueError("edge_crop_percent must be at least 0 and less than 50")
    horizontal_margin = round(width * edge_crop_percent / 100.0)
    vertical_margin = round(height * edge_crop_percent / 100.0)
    if horizontal_margin * 2 >= width or vertical_margin * 2 >= height:
        raise ValueError(
            f"edge_crop_percent leaves no image area for dimensions {size}"
        )
    return (
        horizontal_margin,
        vertical_margin,
        width - horizontal_margin,
        height - vertical_margin,
    )


def crop_image(
    source: Image.Image,
    *,
    landscape_ratio: float = DEFAULT_LANDSCAPE_RATIO,
    edge_crop_percent: float = 0.0,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Normalize orientation and center-crop one image.

    ``edge_crop_percent`` is removed from each of the four sides first.  A
    second centered crop then enforces the requested portrait/landscape ratio.
    The returned box is expressed in the normalized source image's coordinates.
    """
    normalized = ImageOps.exif_transpose(source)
    edge_box = edge_crop_box(normalized.size, edge_crop_percent)
    edge_cropped = normalized.crop(edge_box)
    target_ratio = target_ratio_for_size(edge_cropped.size, landscape_ratio)
    aspect_box = centered_crop_box(edge_cropped.size, target_ratio)
    combined_box = (
        edge_box[0] + aspect_box[0],
        edge_box[1] + aspect_box[1],
        edge_box[0] + aspect_box[2],
        edge_box[1] + aspect_box[3],
    )
    return edge_cropped.crop(aspect_box), combined_box


def _write_jpeg_atomic(
    image: Image.Image,
    output_path: Path,
    *,
    quality: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Writing beside the destination and replacing it avoids leaving a partial
    # image if the process is interrupted.
    with tempfile.NamedTemporaryFile(
        mode="wb",
        suffix=".jpg",
        prefix=f".{output_path.stem}.",
        dir=output_path.parent,
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        image.convert("RGB").save(
            temporary_path,
            format="JPEG",
            quality=quality,
            optimize=True,
        )
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def crop_images(
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    landscape_ratio: float = DEFAULT_LANDSCAPE_RATIO,
    quality: int = DEFAULT_JPEG_QUALITY,
    edge_crop_percent: float = 0.0,
    overwrite: bool = False,
) -> CropSummary:
    """Crop all supported images and mirror their relative paths.

    Processing continues after an individual image failure.  Existing output
    files are skipped unless ``overwrite`` is true.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    if not input_path.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_path}")
    input_resolved = input_path.resolve()
    output_resolved = output_path.resolve()
    if output_resolved == input_resolved or input_resolved in output_resolved.parents:
        raise ValueError(
            "output_dir must be different from and outside input_dir; "
            "this prevents re-cropping generated outputs"
        )
    if landscape_ratio <= 0:
        raise ValueError("landscape_ratio must be greater than zero")
    if not 0 <= edge_crop_percent < 50:
        raise ValueError("edge_crop_percent must be at least 0 and less than 50")
    if not 1 <= quality <= 100:
        raise ValueError("quality must be between 1 and 100")

    image_paths = _find_images(input_path)
    summary = CropSummary()
    LOGGER.info(
        "Found %d image(s) under %s; target=%s landscape / %s portrait; "
        "edge_crop=%s%%; quality=%d; output=%s",
        len(image_paths),
        input_path,
        f"{landscape_ratio:.6g}:1",
        f"1:{landscape_ratio:.6g}",
        f"{edge_crop_percent:.6g}",
        quality,
        output_path,
    )

    for image_path in image_paths:
        relative_path = image_path.relative_to(input_path)
        destination = (output_path / relative_path).with_suffix(".jpg")
        if destination.exists() and not overwrite:
            LOGGER.info("Skipping %s because %s exists", image_path, destination)
            summary.skipped.append(destination)
            continue

        try:
            with Image.open(image_path) as source:
                cropped, box = crop_image(
                    source,
                    landscape_ratio=landscape_ratio,
                    edge_crop_percent=edge_crop_percent,
                )
                _write_jpeg_atomic(cropped, destination, quality=quality)
                original_width, original_height = source.size
            crop_width = box[2] - box[0]
            crop_height = box[3] - box[1]
            retained = crop_width * crop_height / (original_width * original_height)
            LOGGER.info(
                "Cropped %s: %dx%d -> %dx%d (retained %.1f%%) -> %s",
                image_path,
                original_width,
                original_height,
                crop_width,
                crop_height,
                retained * 100,
                destination,
            )
            summary.processed.append(destination)
        except (OSError, ValueError) as error:
            summary.failures[image_path] = str(error)
            LOGGER.error("Failed to crop %s: %s", image_path, error)

    return summary


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Center-crop generated photos to a mobile-camera aspect ratio."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Generated image root (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Cropped image root (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--landscape-ratio",
        type=parse_ratio,
        default=DEFAULT_LANDSCAPE_RATIO,
        help="Landscape WIDTH:HEIGHT; portrait uses its reciprocal (default: 4:3)",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=DEFAULT_JPEG_QUALITY,
        help=f"Output JPEG quality from 1 to 100 (default: {DEFAULT_JPEG_QUALITY})",
    )
    parser.add_argument(
        "--edge-crop-percent",
        type=float,
        default=0.0,
        help=(
            "Remove this percentage from each of the four edges before enforcing "
            "the aspect ratio (default: 0)"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing cropped outputs",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _build_argument_parser().parse_args(argv)
    summary = crop_images(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        landscape_ratio=args.landscape_ratio,
        quality=args.quality,
        edge_crop_percent=args.edge_crop_percent,
        overwrite=args.overwrite,
    )
    LOGGER.info(
        "Processed %d, skipped %d, failed %d",
        len(summary.processed),
        len(summary.skipped),
        len(summary.failures),
    )
    return 1 if summary.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
