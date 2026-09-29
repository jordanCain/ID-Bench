from __future__ import annotations

import io
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageOps


LOGGER = logging.getLogger(__name__)
SUPPORTED_IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
MEBIBYTE = 1024 * 1024


CornerOffset = tuple[float, float]
CornerOffsets = tuple[CornerOffset, CornerOffset, CornerOffset, CornerOffset]


@dataclass(frozen=True)
class TransformPreset:
    """A deterministic clockwise-positive rotation and perspective transform."""

    name: str
    rotation_angle: float = 0.0
    apply_perspective_to_scene: bool = False
    corner_offsets: CornerOffsets = (
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
    )

    def validate(self) -> None:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", self.name):
            raise ValueError(
                "Transform preset names must contain only lowercase letters, "
                "numbers, underscores, and hyphens"
            )
        if not math.isfinite(self.rotation_angle):
            raise ValueError(f"Rotation for preset {self.name!r} must be finite")
        if len(self.corner_offsets) != 4:
            raise ValueError(f"Preset {self.name!r} must define four corner offsets")

        base_corners = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
        destination: list[tuple[float, float]] = []
        for base, offset in zip(base_corners, self.corner_offsets, strict=True):
            if len(offset) != 2 or not all(math.isfinite(value) for value in offset):
                raise ValueError(f"Preset {self.name!r} has an invalid corner offset")
            point = (base[0] + offset[0], base[1] + offset[1])
            if not 0.0 <= point[0] <= 1.0 or not 0.0 <= point[1] <= 1.0:
                raise ValueError(
                    f"Preset {self.name!r} moves a corner outside the card bounds"
                )
            destination.append(point)

        cross_products = []
        for index in range(4):
            first = destination[index]
            second = destination[(index + 1) % 4]
            third = destination[(index + 2) % 4]
            cross_products.append(
                (second[0] - first[0]) * (third[1] - second[1])
                - (second[1] - first[1]) * (third[0] - second[0])
            )
        if any(value <= 0 for value in cross_products):
            raise ValueError(
                f"Preset {self.name!r} must produce a non-self-intersecting convex card"
            )


DEFAULT_TRANSFORM_PRESETS = (
    TransformPreset("flat"),
    TransformPreset("rotate_ccw", rotation_angle=-12.0),
    TransformPreset("rotate_cw", rotation_angle=12.0),
    TransformPreset(
        "tilt_left",
        apply_perspective_to_scene=True,
        corner_offsets=((0.0, 0.06), (0.0, 0.0), (0.0, 0.0), (0.0, -0.06)),
    ),
    TransformPreset(
        "tilt_top",
        apply_perspective_to_scene=True,
        corner_offsets=((0.06, 0.0), (-0.06, 0.0), (0.0, 0.0), (0.0, 0.0)),
    ),
)


@dataclass(frozen=True)
class BackgroundRenderOverride:
    """Optional scene-specific overrides keyed by normalized background name."""

    brightness_reduction_percent: float | None = None
    card_long_edge_ratio: float | None = None
    background_blur_radius: float | None = None
    background_color_cast_strength: float | None = None
    scene_light_gradient_strength: float | None = None
    soft_shadow_opacity: float | None = None
    soft_shadow_blur_ratio: float | None = None
    soft_shadow_offset_ratio: tuple[float, float] | None = None
    contact_shadow_opacity: float | None = None
    contact_shadow_blur_ratio: float | None = None
    contact_shadow_offset_ratio: tuple[float, float] | None = None


@dataclass(frozen=True)
class ForegroundRenderOverride:
    """Optional state/set-specific foreground preparation settings.

    Crop values are normalized fractions of the source image dimensions and
    are ordered ``(left, top, right, bottom)``.  Using fractions keeps a crop
    stable when a state set is supplied at a different source resolution.
    """

    crop_ratios: tuple[float, float, float, float] | None = None
    blur_radius: float | None = None


WOOD_RENDER_OVERRIDE = BackgroundRenderOverride(
    card_long_edge_ratio=0.55,
    background_color_cast_strength=0.35,
    soft_shadow_opacity=0.20,
    soft_shadow_blur_ratio=0.004,
    soft_shadow_offset_ratio=(-0.003, 0.004),
    contact_shadow_opacity=0.28,
    contact_shadow_blur_ratio=0.0008,
    contact_shadow_offset_ratio=(-0.0006, 0.001),
)

DEFAULT_BACKGROUND_OVERRIDES = (
    (
        "counter",
        BackgroundRenderOverride(
            brightness_reduction_percent=22.0,
            card_long_edge_ratio=0.58,
            background_color_cast_strength=0.10,
            scene_light_gradient_strength=0.03,
            soft_shadow_opacity=0.14,
            soft_shadow_blur_ratio=0.004,
            soft_shadow_offset_ratio=(0.002, 0.003),
            contact_shadow_opacity=0.26,
            contact_shadow_blur_ratio=0.0008,
            contact_shadow_offset_ratio=(0.0004, 0.0008),
        ),
    ),
    (
        "floor",
        BackgroundRenderOverride(
            brightness_reduction_percent=25.0,
            card_long_edge_ratio=0.58,
            background_blur_radius=0.4,
            background_color_cast_strength=0.18,
            scene_light_gradient_strength=0.03,
            soft_shadow_opacity=0.12,
            soft_shadow_blur_ratio=0.0035,
            soft_shadow_offset_ratio=(0.0015, 0.0025),
            contact_shadow_opacity=0.30,
            contact_shadow_blur_ratio=0.0008,
            contact_shadow_offset_ratio=(0.0003, 0.0007),
        ),
    ),
    (
        "marblecounter",
        BackgroundRenderOverride(
            brightness_reduction_percent=12.0,
            background_color_cast_strength=0.12,
            scene_light_gradient_strength=0.05,
            soft_shadow_opacity=0.14,
            soft_shadow_blur_ratio=0.005,
            soft_shadow_offset_ratio=(0.003, 0.004),
            contact_shadow_opacity=0.30,
            contact_shadow_blur_ratio=0.0007,
            contact_shadow_offset_ratio=(0.0005, 0.001),
        ),
    ),
    (
        "redfabric",
        BackgroundRenderOverride(
            # The saturated fabric makes the global 35% card darkening read as
            # a pasted-on grey layer. Keep the card closer to the exposure of
            # the scene and let a restrained red ambient cast tie it in.
            brightness_reduction_percent=18.0,
            background_blur_radius=1.4,
            background_color_cast_strength=0.40,
            # A card lying on fabric has a close, mostly contact shadow rather
            # than the broad floating shadow used by the generic preset.
            soft_shadow_opacity=0.16,
            soft_shadow_blur_ratio=0.0035,
            soft_shadow_offset_ratio=(0.001, 0.002),
            contact_shadow_opacity=0.24,
            contact_shadow_blur_ratio=0.0008,
            contact_shadow_offset_ratio=(0.0003, 0.0007),
        ),
    ),
    ("woodtable", WOOD_RENDER_OVERRIDE),
    ("woodslab", WOOD_RENDER_OVERRIDE),
)


# The North Carolina cards include a visible matte around the card itself;
# this is the historical crop used by the pipeline.  Most of the other state
# assets are already edge-to-edge cards, so only their 1–3 px border is
# removed.  Utah is the exception: its source export includes a larger white
# matte.  These are normalized so the settings remain correct if a source set
# is re-exported at another resolution.
DEFAULT_FOREGROUND_OVERRIDES = (
    (
        "arizona",
        ForegroundRenderOverride(
            crop_ratios=(0.002, 0.003, 0.002, 0.003),
            blur_radius=0.8,
        ),
    ),
    (
        "california",
        ForegroundRenderOverride(
            crop_ratios=(0.002, 0.003, 0.002, 0.003),
            blur_radius=1.0,
        ),
    ),
    (
        "nevada",
        ForegroundRenderOverride(
            crop_ratios=(0.002, 0.003, 0.002, 0.003),
            blur_radius=0.65,
        ),
    ),
    (
        "north_carolina",
        ForegroundRenderOverride(
            crop_ratios=(15 / 1140, 22 / 750, 15 / 1140, 22 / 750),
            blur_radius=1.5,
        ),
    ),
    (
        "pennsylvania",
        ForegroundRenderOverride(
            crop_ratios=(0.002, 0.003, 0.002, 0.003),
            blur_radius=1.3,
        ),
    ),
    (
        "south_dakota",
        ForegroundRenderOverride(
            crop_ratios=(0.002, 0.003, 0.002, 0.003),
            blur_radius=1.1,
        ),
    ),
    (
        "utah",
        ForegroundRenderOverride(
            crop_ratios=(0.029, 0.030, 0.029, 0.030),
            blur_radius=1.2,
        ),
    ),
    (
        "washington_dc",
        ForegroundRenderOverride(
            crop_ratios=(0.002, 0.003, 0.002, 0.003),
            blur_radius=0.9,
        ),
    ),
    (
        "west_virginia",
        ForegroundRenderOverride(
            crop_ratios=(0.002, 0.003, 0.002, 0.003),
            blur_radius=1.3,
        ),
    ),
    (
        "wisconsin",
        ForegroundRenderOverride(
            crop_ratios=(0.002, 0.003, 0.002, 0.003),
            blur_radius=1.3,
        ),
    ),
)


@dataclass(frozen=True)
class SyntheticDatasetConfig:
    """Settings for generating every foreground/background/preset combination."""

    background_dir: Path
    foreground_dir: Path
    output_root: Path
    presets: tuple[TransformPreset, ...] = DEFAULT_TRANSFORM_PRESETS
    background_max_long_edge: int = 2560
    card_long_edge_ratio: float = 0.65
    center: tuple[float, float] = (0.5, 0.5)
    crop_x: int = 15
    crop_y: int = 22
    corner_radius: int = 50
    brightness_reduction_percent: float = 35.0
    foreground_overrides: tuple[tuple[str, ForegroundRenderOverride], ...] = (
        DEFAULT_FOREGROUND_OVERRIDES
    )
    background_overrides: tuple[tuple[str, BackgroundRenderOverride], ...] = (
        DEFAULT_BACKGROUND_OVERRIDES
    )
    blur_radius: float = 1.5
    background_color_cast_strength: float = 0.0
    scene_light_gradient_strength: float = 0.0
    soft_shadow_opacity: float = 0.28
    soft_shadow_blur_ratio: float = 0.007
    soft_shadow_offset_ratio: tuple[float, float] = (0.003, 0.004)
    contact_shadow_opacity: float = 0.18
    contact_shadow_blur_ratio: float = 0.0015
    contact_shadow_offset_ratio: tuple[float, float] = (0.0005, 0.001)
    target_size_mb: float = 1.0

    def validate(self) -> None:
        if not self.background_dir.is_dir():
            raise NotADirectoryError(
                f"Background directory not found: {self.background_dir}"
            )
        if not self.foreground_dir.is_dir():
            raise NotADirectoryError(
                f"Foreground directory not found: {self.foreground_dir}"
            )
        if self.background_max_long_edge <= 0:
            raise ValueError("background_max_long_edge must be greater than zero")
        if not 0 < self.card_long_edge_ratio <= 1:
            raise ValueError("card_long_edge_ratio must be greater than 0 and at most 1")
        if len(self.center) != 2 or not all(0 <= value <= 1 for value in self.center):
            raise ValueError("center coordinates must be between 0 and 1")
        if self.crop_x < 0 or self.crop_y < 0:
            raise ValueError("crop values cannot be negative")
        if self.corner_radius < 0:
            raise ValueError("corner_radius cannot be negative")
        if not 0 <= self.brightness_reduction_percent <= 100:
            raise ValueError("brightness_reduction_percent must be between 0 and 100")
        foreground_override_names: set[str] = set()
        for set_slug, override in self.foreground_overrides:
            if not re.fullmatch(r"[a-z0-9][a-z0-9_]*", set_slug):
                raise ValueError(
                    "Foreground override names must be normalized set slugs"
                )
            if set_slug in foreground_override_names:
                raise ValueError(
                    f"Duplicate rendering override for foreground set: {set_slug}"
                )
            if override.crop_ratios is not None:
                if len(override.crop_ratios) != 4 or not all(
                    math.isfinite(value) and value >= 0
                    for value in override.crop_ratios
                ):
                    raise ValueError(
                        f"Crop ratios for {set_slug!r} must contain four finite non-negative values"
                    )
                left, top, right, bottom = override.crop_ratios
                if left + right >= 1 or top + bottom >= 1:
                    raise ValueError(
                        f"Crop ratios for {set_slug!r} remove the entire source dimension"
                    )
            if override.blur_radius is not None and override.blur_radius < 0:
                raise ValueError(
                    f"Blur radius for foreground set {set_slug!r} cannot be negative"
                )
            foreground_override_names.add(set_slug)
        override_names: set[str] = set()
        for background_slug, override in self.background_overrides:
            if not re.fullmatch(r"[a-z0-9][a-z0-9_]*", background_slug):
                raise ValueError(
                    "Background override names must be normalized background slugs"
                )
            if background_slug in override_names:
                raise ValueError(
                    f"Duplicate rendering override for background: {background_slug}"
                )
            if (
                override.brightness_reduction_percent is not None
                and not 0 <= override.brightness_reduction_percent <= 100
            ):
                raise ValueError(
                    f"Brightness reduction for {background_slug!r} must be between 0 and 100"
                )
            if (
                override.card_long_edge_ratio is not None
                and not 0 < override.card_long_edge_ratio <= 1
            ):
                raise ValueError(
                    f"Card size ratio for {background_slug!r} must be greater than 0 and at most 1"
                )
            if (
                override.background_blur_radius is not None
                and override.background_blur_radius < 0
            ):
                raise ValueError(
                    f"Background blur for {background_slug!r} cannot be negative"
                )
            if (
                override.background_color_cast_strength is not None
                and not 0 <= override.background_color_cast_strength <= 1
            ):
                raise ValueError(
                    f"Color cast strength for {background_slug!r} must be between 0 and 1"
                )
            if (
                override.scene_light_gradient_strength is not None
                and not 0 <= override.scene_light_gradient_strength <= 1
            ):
                raise ValueError(
                    f"Scene light gradient for {background_slug!r} must be between 0 and 1"
                )
            for name, opacity in (
                ("soft shadow", override.soft_shadow_opacity),
                ("contact shadow", override.contact_shadow_opacity),
            ):
                if opacity is not None and not 0 <= opacity <= 1:
                    raise ValueError(
                        f"{name.title()} opacity for {background_slug!r} must be between 0 and 1"
                    )
            for name, radius in (
                ("soft shadow", override.soft_shadow_blur_ratio),
                ("contact shadow", override.contact_shadow_blur_ratio),
            ):
                if radius is not None and radius < 0:
                    raise ValueError(
                        f"{name.title()} blur ratio for {background_slug!r} cannot be negative"
                    )
            for name, offset in (
                ("soft shadow", override.soft_shadow_offset_ratio),
                ("contact shadow", override.contact_shadow_offset_ratio),
            ):
                if offset is not None and (
                    len(offset) != 2
                    or not all(math.isfinite(value) for value in offset)
                ):
                    raise ValueError(
                        f"{name.title()} offset for {background_slug!r} must contain two finite values"
                    )
            override_names.add(background_slug)
        if self.blur_radius < 0:
            raise ValueError("blur_radius cannot be negative")
        if not 0 <= self.background_color_cast_strength <= 1:
            raise ValueError("background_color_cast_strength must be between 0 and 1")
        if not 0 <= self.scene_light_gradient_strength <= 1:
            raise ValueError("scene_light_gradient_strength must be between 0 and 1")
        for name, opacity in (
            ("soft_shadow_opacity", self.soft_shadow_opacity),
            ("contact_shadow_opacity", self.contact_shadow_opacity),
        ):
            if not 0 <= opacity <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        for name, radius in (
            ("soft_shadow_blur_ratio", self.soft_shadow_blur_ratio),
            ("contact_shadow_blur_ratio", self.contact_shadow_blur_ratio),
        ):
            if radius < 0:
                raise ValueError(f"{name} cannot be negative")
        for name, offset in (
            ("soft_shadow_offset_ratio", self.soft_shadow_offset_ratio),
            ("contact_shadow_offset_ratio", self.contact_shadow_offset_ratio),
        ):
            if len(offset) != 2 or not all(math.isfinite(value) for value in offset):
                raise ValueError(f"{name} must contain two finite values")
        if self.target_size_mb <= 0:
            raise ValueError("target_size_mb must be greater than zero")
        if not self.presets:
            raise ValueError("At least one transform preset is required")

        preset_names: set[str] = set()
        for preset in self.presets:
            preset.validate()
            if preset.name.casefold() in preset_names:
                raise ValueError(f"Duplicate transform preset name: {preset.name}")
            preset_names.add(preset.name.casefold())

    def render_override_for(self, background_slug: str) -> BackgroundRenderOverride:
        return dict(self.background_overrides).get(
            background_slug,
            BackgroundRenderOverride(),
        )

    def brightness_reduction_for(self, background_slug: str) -> float:
        override = self.render_override_for(background_slug)
        return (
            override.brightness_reduction_percent
            if override.brightness_reduction_percent is not None
            else self.brightness_reduction_percent
        )

    def foreground_override_for(
        self,
        foreground_set_slug: str | None,
    ) -> ForegroundRenderOverride:
        if foreground_set_slug is None:
            return ForegroundRenderOverride()
        return dict(self.foreground_overrides).get(
            foreground_set_slug,
            ForegroundRenderOverride(),
        )


@dataclass(frozen=True)
class VariantKey:
    """Identifies one background/preset/foreground generation job."""

    background_path: Path
    preset_name: str
    foreground_path: Path


@dataclass(frozen=True)
class OverlayConfig:
    """Settings for compositing and compressing a directory of images."""

    background_path: Path
    foreground_dir: Path
    modified_output_dir: Path
    compressed_output_dir: Path
    position: tuple[int, int]
    rotation_angle: float
    scale_factor: float
    crop_x: int
    crop_y: int
    corner_radius: int
    brightness_reduction_percent: float
    blur_radius: float
    target_size_mb: float

    def validate(self) -> None:
        if not self.background_path.is_file():
            raise FileNotFoundError(f"Background image not found: {self.background_path}")
        if not self.foreground_dir.is_dir():
            raise NotADirectoryError(
                f"Foreground directory not found: {self.foreground_dir}"
            )
        if self.scale_factor <= 0:
            raise ValueError("scale_factor must be greater than zero")
        if self.crop_x < 0 or self.crop_y < 0:
            raise ValueError("crop values cannot be negative")
        if self.corner_radius < 0:
            raise ValueError("corner_radius cannot be negative")
        if not 0 <= self.brightness_reduction_percent <= 100:
            raise ValueError("brightness_reduction_percent must be between 0 and 100")
        if self.blur_radius < 0:
            raise ValueError("blur_radius cannot be negative")
        if self.target_size_mb <= 0:
            raise ValueError("target_size_mb must be greater than zero")


def _encode_jpeg(image: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True)
    return buffer.getvalue()


def compress_image_data(
    source: Image.Image,
    output_path: Path,
    target_size_mb: float,
) -> int:
    """Write an in-memory image as a size-limited JPEG."""
    if target_size_mb <= 0:
        raise ValueError("target_size_mb must be greater than zero")

    target_bytes = int(target_size_mb * MEBIBYTE)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = source.convert("RGB")

    # Try quality reduction first. If that is insufficient, reduce dimensions
    # while retaining the original aspect ratio.
    while True:
        for quality in range(95, 4, -5):
            encoded = _encode_jpeg(image, quality)
            if len(encoded) <= target_bytes:
                output_path.write_bytes(encoded)
                LOGGER.info(
                    "Compressed %s to %.2f MiB at quality %d",
                    output_path.name,
                    len(encoded) / MEBIBYTE,
                    quality,
                )
                return len(encoded)

        width, height = image.size
        resized_size = (max(1, int(width * 0.85)), max(1, int(height * 0.85)))
        if resized_size == image.size:
            break
        image = image.resize(resized_size, Image.Resampling.LANCZOS)

    raise ValueError(
        f"Could not compress {output_path.name} below {target_size_mb} MiB"
    )


def compress_image(
    input_path: Path,
    output_path: Path,
    target_size_mb: float,
) -> int:
    """Write a JPEG at or below the requested size and return its byte count."""
    if target_size_mb <= 0:
        raise ValueError("target_size_mb must be greater than zero")

    with Image.open(input_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    return compress_image_data(image, output_path, target_size_mb)


def _load_rgba(path: Path) -> Image.Image:
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGBA")


def _transform_foreground(image: Image.Image, config: OverlayConfig) -> Image.Image:
    if config.brightness_reduction_percent:
        factor = 1.0 - (config.brightness_reduction_percent / 100.0)
        image = ImageEnhance.Brightness(image).enhance(factor)

    if config.blur_radius:
        image = image.filter(ImageFilter.GaussianBlur(radius=config.blur_radius))

    if config.crop_x or config.crop_y:
        width, height = image.size
        crop_box = (
            config.crop_x,
            config.crop_y,
            width - config.crop_x,
            height - config.crop_y,
        )
        if crop_box[0] >= crop_box[2] or crop_box[1] >= crop_box[3]:
            raise ValueError(
                f"Crop ({config.crop_x}, {config.crop_y}) is too large for "
                f"an image sized {width}x{height}"
            )
        image = image.crop(crop_box)

    width, height = image.size
    scaled_size = (
        max(1, round(width * config.scale_factor)),
        max(1, round(height * config.scale_factor)),
    )
    image = image.resize(scaled_size, Image.Resampling.LANCZOS)

    if config.corner_radius:
        corner_mask = Image.new("L", image.size, 0)
        draw = ImageDraw.Draw(corner_mask)
        draw.rounded_rectangle(
            (0, 0, image.width - 1, image.height - 1),
            radius=config.corner_radius,
            fill=255,
        )
        combined_alpha = ImageChops.multiply(image.getchannel("A"), corner_mask)
        image.putalpha(combined_alpha)

    return image.rotate(
        config.rotation_angle,
        resample=Image.Resampling.BICUBIC,
        expand=True,
    )


def _save_modified_image(image: Image.Image, output_path: Path) -> None:
    if output_path.suffix.lower() in {".jpg", ".jpeg"}:
        image = image.convert("RGB")
    image.save(output_path)


def _find_images(directory: Path, *, recursive: bool = False) -> list[Path]:
    paths = directory.rglob("*") if recursive else directory.iterdir()
    return sorted(
        path
        for path in paths
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def _foreground_set_slug(path: Path, foreground_dir: Path) -> str | None:
    """Return the optional state/set slug for a foreground path."""
    relative_parent = path.parent.relative_to(foreground_dir)
    if not relative_parent.parts:
        return None
    slug = re.sub(r"[^a-z0-9]+", "_", relative_parent.parts[0].casefold()).strip(
        "_"
    )
    if not slug:
        raise ValueError(
            f"Foreground set directory has no usable name: {relative_parent.parts[0]}"
        )
    return slug


def _check_output_collisions(
    image_paths: list[Path],
    foreground_dir: Path | None = None,
) -> None:
    stems: dict[tuple[str | None, str], Path] = {}
    for image_path in image_paths:
        normalized_stem = image_path.stem.casefold()
        set_slug = (
            _foreground_set_slug(image_path, foreground_dir)
            if foreground_dir is not None
            else None
        )
        collision_key = (set_slug, normalized_stem)
        if collision_key in stems:
            raise ValueError(
                "Multiple input files would produce the same compressed filename: "
                f"{stems[collision_key].name} and {image_path.name}"
            )
        stems[collision_key] = image_path


def _background_slug(path: Path) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", path.stem.casefold()).strip("_")
    if not slug:
        raise ValueError(f"Background filename has no usable characters: {path.name}")
    return slug


def _background_slugs(background_paths: list[Path]) -> dict[Path, str]:
    paths_by_slug: dict[str, Path] = {}
    slugs: dict[Path, str] = {}
    for background_path in background_paths:
        slug = _background_slug(background_path)
        if slug in paths_by_slug:
            raise ValueError(
                "Multiple background files would produce the same output directory: "
                f"{paths_by_slug[slug].name} and {background_path.name}"
            )
        paths_by_slug[slug] = background_path
        slugs[background_path] = slug
    return slugs


def _resize_background(image: Image.Image, max_long_edge: int) -> Image.Image:
    long_edge = max(image.size)
    if long_edge <= max_long_edge:
        return image
    scale = max_long_edge / long_edge
    return image.resize(
        (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale)),
        ),
        Image.Resampling.LANCZOS,
    )


def _prepare_dataset_foreground(
    image: Image.Image,
    background_size: tuple[int, int],
    config: SyntheticDatasetConfig,
    brightness_reduction_percent: float,
    card_long_edge_ratio: float,
    foreground_set_slug: str | None = None,
) -> Image.Image:
    foreground_override = config.foreground_override_for(foreground_set_slug)

    if brightness_reduction_percent:
        factor = 1.0 - (brightness_reduction_percent / 100.0)
        image = ImageEnhance.Brightness(image).enhance(factor)

    blur_radius = (
        foreground_override.blur_radius
        if foreground_override.blur_radius is not None
        else config.blur_radius
    )
    if blur_radius:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    if foreground_override.crop_ratios is not None:
        width, height = image.size
        left_ratio, top_ratio, right_ratio, bottom_ratio = (
            foreground_override.crop_ratios
        )
        crop_box = (
            round(width * left_ratio),
            round(height * top_ratio),
            width - round(width * right_ratio),
            height - round(height * bottom_ratio),
        )
        crop_description = (
            f"ratios {foreground_override.crop_ratios} for set "
            f"{foreground_set_slug!r}"
        )
    elif config.crop_x or config.crop_y:
        width, height = image.size
        crop_box = (
            config.crop_x,
            config.crop_y,
            width - config.crop_x,
            height - config.crop_y,
        )
        crop_description = f"({config.crop_x}, {config.crop_y})"
    else:
        crop_box = None
        crop_description = "none"

    if crop_box is not None:
        if crop_box[0] >= crop_box[2] or crop_box[1] >= crop_box[3]:
            raise ValueError(
                f"Crop {crop_description} is too large for "
                f"an image sized {width}x{height}"
            )
        image = image.crop(crop_box)

    target_long_edge = max(
        1,
        round(min(background_size) * card_long_edge_ratio),
    )
    scale_factor = target_long_edge / max(image.size)
    scaled_size = (
        max(1, round(image.width * scale_factor)),
        max(1, round(image.height * scale_factor)),
    )
    image = image.resize(scaled_size, Image.Resampling.LANCZOS)

    if config.corner_radius:
        corner_mask = Image.new("L", image.size, 0)
        draw = ImageDraw.Draw(corner_mask)
        draw.rounded_rectangle(
            (0, 0, image.width - 1, image.height - 1),
            radius=config.corner_radius,
            fill=255,
        )
        image.putalpha(ImageChops.multiply(image.getchannel("A"), corner_mask))

    return image


def _destination_quad(
    size: tuple[int, int],
    preset: TransformPreset,
) -> tuple[tuple[float, float], ...]:
    max_x = float(max(0, size[0] - 1))
    max_y = float(max(0, size[1] - 1))
    base_corners = ((0.0, 0.0), (max_x, 0.0), (max_x, max_y), (0.0, max_y))
    return tuple(
        (
            base[0] + offset[0] * max_x,
            base[1] + offset[1] * max_y,
        )
        for base, offset in zip(base_corners, preset.corner_offsets, strict=True)
    )


def _solve_linear_system(
    coefficients: list[list[float]],
    constants: list[float],
) -> tuple[float, ...]:
    """Solve a small square system with partial-pivot Gaussian elimination."""
    size = len(constants)
    augmented = [row[:] + [constant] for row, constant in zip(coefficients, constants)]

    for column in range(size):
        pivot_row = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot_row][column]) < 1e-12:
            raise ValueError("Perspective transform is singular")
        augmented[column], augmented[pivot_row] = (
            augmented[pivot_row],
            augmented[column],
        )

        pivot = augmented[column][column]
        augmented[column] = [value / pivot for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    current - factor * pivot_value
                    for current, pivot_value in zip(
                        augmented[row], augmented[column], strict=True
                    )
                ]

    return tuple(augmented[row][-1] for row in range(size))


def _perspective_coefficients(
    destination: tuple[tuple[float, float], ...],
    source: tuple[tuple[float, float], ...],
) -> tuple[float, ...]:
    """Return Pillow coefficients mapping output coordinates back to source."""
    equations: list[list[float]] = []
    constants: list[float] = []
    for (x, y), (u, v) in zip(destination, source, strict=True):
        equations.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        constants.append(u)
        equations.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        constants.append(v)
    return _solve_linear_system(equations, constants)


def _transform_for_preset(
    image: Image.Image,
    preset: TransformPreset,
) -> Image.Image:
    source = _destination_quad(image.size, TransformPreset("flat"))
    destination = _destination_quad(image.size, preset)
    if destination != source and not preset.apply_perspective_to_scene:
        coefficients = _perspective_coefficients(destination, source)
        image = image.transform(
            image.size,
            Image.Transform.PERSPECTIVE,
            coefficients,
            resample=Image.Resampling.BICUBIC,
            fillcolor=(0, 0, 0, 0),
        )

    if preset.rotation_angle:
        image = image.rotate(
            -preset.rotation_angle,
            resample=Image.Resampling.BICUBIC,
            expand=True,
        )

    alpha_bounds = image.getchannel("A").getbbox()
    if alpha_bounds is None:
        raise ValueError(f"Preset {preset.name!r} produced an empty card")
    return image.crop(alpha_bounds)


def _transform_scene_for_preset(
    image: Image.Image,
    preset: TransformPreset,
) -> Image.Image:
    if not preset.apply_perspective_to_scene:
        return image

    output_corners = _destination_quad(image.size, TransformPreset("flat"))
    source_quad = _destination_quad(image.size, preset)
    coefficients = _perspective_coefficients(output_corners, source_quad)
    return image.transform(
        image.size,
        Image.Transform.PERSPECTIVE,
        coefficients,
        resample=Image.Resampling.BICUBIC,
    )


def _scene_source_point(
    size: tuple[int, int],
    preset: TransformPreset,
    normalized_output_point: tuple[float, float],
) -> tuple[float, float]:
    if not preset.apply_perspective_to_scene:
        return (
            size[0] * normalized_output_point[0],
            size[1] * normalized_output_point[1],
        )

    output_corners = _destination_quad(size, TransformPreset("flat"))
    source_quad = _destination_quad(size, preset)
    a, b, c, d, e, f, g, h = _perspective_coefficients(
        output_corners,
        source_quad,
    )
    x = size[0] * normalized_output_point[0]
    y = size[1] * normalized_output_point[1]
    denominator = g * x + h * y + 1.0
    return (
        (a * x + b * y + c) / denominator,
        (d * x + e * y + f) / denominator,
    )


def _fit_within(
    image: Image.Image,
    bounds: tuple[int, int],
) -> Image.Image:
    scale = min(1.0, bounds[0] / image.width, bounds[1] / image.height)
    if scale == 1.0:
        return image
    return image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )


def _apply_background_color_cast(
    foreground: Image.Image,
    background: Image.Image,
    position: tuple[int, int],
    strength: float,
) -> Image.Image:
    if not strength:
        return foreground

    sample_box = (
        position[0],
        position[1],
        position[0] + foreground.width,
        position[1] + foreground.height,
    )
    sampled = background.resize(
        (1, 1),
        Image.Resampling.BOX,
        box=sample_box,
    ).getpixel((0, 0))[:3]
    channel_mean = max(1.0, sum(sampled) / 3.0)
    gains = [
        1.0 + strength * (min(1.15, max(0.85, value / channel_mean)) - 1.0)
        for value in sampled
    ]

    alpha = foreground.getchannel("A")
    channels = foreground.convert("RGB").split()
    adjusted_channels = tuple(
        channel.point(
            lambda value, gain=gain: min(255, max(0, round(value * gain)))
        )
        for channel, gain in zip(channels, gains, strict=True)
    )
    adjusted = Image.merge("RGB", adjusted_channels).convert("RGBA")
    adjusted.putalpha(alpha)
    return adjusted


def _shadow_layer(
    alpha: Image.Image,
    position: tuple[int, int],
    opacity: float,
    blur_radius: float,
    offset: tuple[int, int],
) -> tuple[Image.Image, tuple[int, int]]:
    padding = math.ceil(blur_radius * 3)
    left = min(0, offset[0]) - padding
    top = min(0, offset[1]) - padding
    right = max(alpha.width, offset[0] + alpha.width) + padding
    bottom = max(alpha.height, offset[1] + alpha.height) + padding
    mask = Image.new("L", (right - left, bottom - top), 0)
    mask.paste(alpha, (offset[0] - left, offset[1] - top))
    if blur_radius:
        mask = mask.filter(ImageFilter.GaussianBlur(blur_radius))
    if opacity < 1:
        mask = mask.point(lambda value: round(value * opacity))
    layer = Image.new("RGBA", mask.size, (0, 0, 0, 0))
    layer.putalpha(mask)
    return layer, (position[0] + left, position[1] + top)


def _apply_scene_light_gradient(
    image: Image.Image,
    strength: float,
) -> Image.Image:
    """Apply deterministic top-left lighting to the complete composited scene."""
    if not strength:
        return image

    width, height = image.size
    horizontal = Image.new("L", (width, 1))
    horizontal.putdata(
        [round(255 * (1 - x / max(1, width - 1))) for x in range(width)]
    )
    horizontal = horizontal.resize(image.size, Image.Resampling.BILINEAR)
    vertical = Image.new("L", (1, height))
    vertical.putdata(
        [round(255 * (1 - y / max(1, height - 1))) for y in range(height)]
    )
    vertical = vertical.resize(image.size, Image.Resampling.BILINEAR)
    blend_mask = ImageChops.add(horizontal, vertical, scale=2.0)

    rgb = image.convert("RGB")
    darker = ImageEnhance.Brightness(rgb).enhance(1.0 - strength)
    lighter = ImageEnhance.Brightness(rgb).enhance(1.0 + strength)
    lit = Image.composite(lighter, darker, blend_mask).convert("RGBA")
    if "A" in image.getbands():
        lit.putalpha(image.getchannel("A"))
    return lit


def _compose_dataset_variant(
    background: Image.Image,
    foreground: Image.Image,
    preset: TransformPreset,
    center: tuple[float, float],
    *,
    background_color_cast_strength: float = 0.0,
    scene_light_gradient_strength: float = 0.0,
    soft_shadow_opacity: float = 0.0,
    soft_shadow_blur_ratio: float = 0.0,
    soft_shadow_offset_ratio: tuple[float, float] = (0.0, 0.0),
    contact_shadow_opacity: float = 0.0,
    contact_shadow_blur_ratio: float = 0.0,
    contact_shadow_offset_ratio: tuple[float, float] = (0.0, 0.0),
) -> Image.Image:
    transformed = _fit_within(
        _transform_for_preset(foreground, preset),
        background.size,
    )
    source_center = _scene_source_point(background.size, preset, center)
    requested_x = round(source_center[0] - transformed.width / 2)
    requested_y = round(source_center[1] - transformed.height / 2)
    position = (
        min(max(0, requested_x), background.width - transformed.width),
        min(max(0, requested_y), background.height - transformed.height),
    )
    transformed = _apply_background_color_cast(
        transformed,
        background,
        position,
        background_color_cast_strength,
    )

    composite = background.copy()
    long_edge = max(transformed.size)
    for opacity, blur_ratio, offset_ratio in (
        (
            soft_shadow_opacity,
            soft_shadow_blur_ratio,
            soft_shadow_offset_ratio,
        ),
        (
            contact_shadow_opacity,
            contact_shadow_blur_ratio,
            contact_shadow_offset_ratio,
        ),
    ):
        if not opacity:
            continue
        offset = (
            round(long_edge * offset_ratio[0]),
            round(long_edge * offset_ratio[1]),
        )
        shadow, shadow_position = _shadow_layer(
            transformed.getchannel("A"),
            position,
            opacity,
            long_edge * blur_ratio,
            offset,
        )
        composite.alpha_composite(shadow, dest=shadow_position)

    composite.alpha_composite(transformed, dest=position)
    composite = _apply_scene_light_gradient(
        composite,
        scene_light_gradient_strength,
    )
    return _transform_scene_for_preset(composite, preset)


def generate_synthetic_dataset(
    config: SyntheticDatasetConfig,
) -> tuple[list[Path], dict[VariantKey, str]]:
    """Generate every foreground/background/preset combination."""
    config.validate()
    foreground_paths = _find_images(config.foreground_dir, recursive=True)
    background_paths = _find_images(config.background_dir)
    _check_output_collisions(foreground_paths, config.foreground_dir)
    foreground_set_slugs = {
        path: _foreground_set_slug(path, config.foreground_dir)
        for path in foreground_paths
    }
    background_slugs = _background_slugs(background_paths)

    outputs: list[Path] = []
    failures: dict[VariantKey, str] = {}
    for background_path in background_paths:
        background_slug = background_slugs[background_path]
        render_override = config.render_override_for(background_slug)
        try:
            background = _resize_background(
                _load_rgba(background_path),
                config.background_max_long_edge,
            )
            if render_override.background_blur_radius:
                background = background.filter(
                    ImageFilter.GaussianBlur(render_override.background_blur_radius)
                )
        except (OSError, ValueError) as error:
            for foreground_path in foreground_paths:
                for preset in config.presets:
                    failures[
                        VariantKey(background_path, preset.name, foreground_path)
                    ] = str(error)
            LOGGER.error("Failed to load background %s: %s", background_path.name, error)
            continue

        for foreground_path in foreground_paths:
            try:
                foreground_set_slug = foreground_set_slugs[foreground_path]
                foreground = _prepare_dataset_foreground(
                    _load_rgba(foreground_path),
                    background.size,
                    config,
                    config.brightness_reduction_for(background_slug),
                    (
                        render_override.card_long_edge_ratio
                        if render_override.card_long_edge_ratio is not None
                        else config.card_long_edge_ratio
                    ),
                    foreground_set_slug,
                )
            except (OSError, ValueError) as error:
                for preset in config.presets:
                    failures[
                        VariantKey(background_path, preset.name, foreground_path)
                    ] = str(error)
                LOGGER.error("Failed to prepare %s: %s", foreground_path.name, error)
                continue

            for preset in config.presets:
                variant = VariantKey(background_path, preset.name, foreground_path)
                output_path = config.output_root
                if foreground_set_slug is not None:
                    output_path /= foreground_set_slug
                output_path /= background_slug
                output_path /= preset.name
                output_path /= f"{foreground_path.stem}.jpg"
                try:
                    composite = _compose_dataset_variant(
                        background,
                        foreground,
                        preset,
                        config.center,
                        background_color_cast_strength=(
                            render_override.background_color_cast_strength
                            if render_override.background_color_cast_strength is not None
                            else config.background_color_cast_strength
                        ),
                        scene_light_gradient_strength=(
                            render_override.scene_light_gradient_strength
                            if render_override.scene_light_gradient_strength is not None
                            else config.scene_light_gradient_strength
                        ),
                        soft_shadow_opacity=(
                            render_override.soft_shadow_opacity
                            if render_override.soft_shadow_opacity is not None
                            else config.soft_shadow_opacity
                        ),
                        soft_shadow_blur_ratio=(
                            render_override.soft_shadow_blur_ratio
                            if render_override.soft_shadow_blur_ratio is not None
                            else config.soft_shadow_blur_ratio
                        ),
                        soft_shadow_offset_ratio=(
                            render_override.soft_shadow_offset_ratio
                            if render_override.soft_shadow_offset_ratio is not None
                            else config.soft_shadow_offset_ratio
                        ),
                        contact_shadow_opacity=(
                            render_override.contact_shadow_opacity
                            if render_override.contact_shadow_opacity is not None
                            else config.contact_shadow_opacity
                        ),
                        contact_shadow_blur_ratio=(
                            render_override.contact_shadow_blur_ratio
                            if render_override.contact_shadow_blur_ratio is not None
                            else config.contact_shadow_blur_ratio
                        ),
                        contact_shadow_offset_ratio=(
                            render_override.contact_shadow_offset_ratio
                            if render_override.contact_shadow_offset_ratio is not None
                            else config.contact_shadow_offset_ratio
                        ),
                    )
                    compress_image_data(
                        composite,
                        output_path,
                        config.target_size_mb,
                    )
                except (OSError, ValueError) as error:
                    failures[variant] = str(error)
                    LOGGER.error(
                        "Failed to generate %s / %s / %s: %s",
                        background_path.name,
                        preset.name,
                        foreground_path.name,
                        error,
                    )
                    continue

                outputs.append(output_path)

    return outputs, failures


def batch_process_and_overlay(config: OverlayConfig) -> tuple[list[Path], dict[Path, str]]:
    """Process all supported images, returning outputs and per-file failures."""
    config.validate()
    config.modified_output_dir.mkdir(parents=True, exist_ok=True)
    config.compressed_output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = _find_images(config.foreground_dir)
    _check_output_collisions(image_paths)
    background = _load_rgba(config.background_path)

    outputs: list[Path] = []
    failures: dict[Path, str] = {}
    for foreground_path in image_paths:
        modified_path = config.modified_output_dir / foreground_path.name
        compressed_path = config.compressed_output_dir / f"{foreground_path.stem}.jpg"

        try:
            foreground = _load_rgba(foreground_path)
            foreground = _transform_foreground(foreground, config)

            composite = background.copy()
            composite.alpha_composite(foreground, dest=config.position)
            _save_modified_image(composite, modified_path)
            compress_image(modified_path, compressed_path, config.target_size_mb)
        except (OSError, ValueError) as error:
            failures[foreground_path] = str(error)
            LOGGER.error("Failed to process %s: %s", foreground_path.name, error)
            continue

        outputs.append(compressed_path)
        LOGGER.info("Created %s and %s", modified_path, compressed_path)

    return outputs, failures


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config = SyntheticDatasetConfig(
        background_dir=Path("sample_backgrounds"),
        foreground_dir=Path("samples/photos"),
        output_root=Path("compressed_final_photos"),
        presets=DEFAULT_TRANSFORM_PRESETS,
        card_long_edge_ratio=0.65,
        center=(0.5, 0.5),
        crop_x=15,
        crop_y=22,
        corner_radius=50,
        brightness_reduction_percent=35,
        blur_radius=1.5,
        background_color_cast_strength=0.0,
        soft_shadow_opacity=0.28,
        soft_shadow_blur_ratio=0.007,
        soft_shadow_offset_ratio=(0.003, 0.004),
        contact_shadow_opacity=0.18,
        contact_shadow_blur_ratio=0.0015,
        contact_shadow_offset_ratio=(0.0005, 0.001),
        target_size_mb=1.0,
    )

    outputs, failures = generate_synthetic_dataset(config)
    LOGGER.info("Created %d compressed image(s)", len(outputs))
    if failures:
        LOGGER.error("%d variant(s) failed", len(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
