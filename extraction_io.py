"""Shared paths and JSON records for the Ollama and OCR extractors."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".webp"}

OUTPUT_SCHEMA: dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string"},
        "address": {"type": "string"},
        "birthday": {"type": "string"},
        "gender": {"type": "string"},
        "ethnicity": {"type": "string"},
        "class": {"type": "string"},
        "issue_date": {"type": "string"},
        "expire_date": {"type": "string"},
        "height": {"type": "string"},
        "weight": {"type": "string"},
        "eye_color": {"type": "string"},
        "hair_color": {"type": "string"},
        "is_donor": {"type": "boolean"},
        "is_veteran": {"type": "boolean"},
        "license_number": {"type": "string"},
    },
    "required": [
        "name",
        "address",
        "birthday",
        "gender",
        "ethnicity",
        "class",
        "issue_date",
        "expire_date",
        "height",
        "weight",
        "eye_color",
        "hair_color",
        "is_donor",
        "is_veteran",
        "license_number",
    ],
}

@dataclass
class ExtractionSummary:
    processed: list[Path] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)
    failures: dict[Path, str] = field(default_factory=dict)


def _find_images(directory: Path, *, recursive: bool = False) -> list[Path]:
    paths = directory.rglob("*") if recursive else directory.iterdir()
    return sorted(
        path
        for path in paths
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def _normalized_selection(
    values: Sequence[str] | None,
    label: str,
) -> set[str] | None:
    if values is None:
        return None
    selection = {
        value.casefold().strip().replace("-", "_").replace(" ", "_")
        for value in values
        if value.strip()
    }
    if not selection:
        raise ValueError(f"At least one {label} filter value is required")
    return selection


def _matches_filters(
    image_path: Path,
    input_dir: Path,
    *,
    states: set[str] | None,
    backgrounds: set[str] | None,
    presets: set[str] | None,
) -> bool:
    """Match state/background/preset components of a generated image path."""
    relative_parts = image_path.relative_to(input_dir).parts
    # State-scoped paths are state/background/preset/file. Older state-less
    # paths are background/preset/file and cannot match a state filter.
    if len(relative_parts) >= 4:
        state, background, preset = relative_parts[-4:-1]
    elif len(relative_parts) == 3:
        state = None
        background, preset = relative_parts[-3:-1]
    else:
        return states is None and backgrounds is None and presets is None

    normalized_state = state.casefold() if state is not None else None
    normalized_background = background.casefold()
    normalized_preset = preset.casefold()
    return (
        (states is None or normalized_state in states)
        and (backgrounds is None or normalized_background in backgrounds)
        and (presets is None or normalized_preset in presets)
    )


def _check_output_collisions(
    image_paths: list[Path],
    input_dir: Path | None = None,
) -> None:
    output_paths: dict[str, Path] = {}
    for image_path in image_paths:
        if input_dir is None:
            output_name = f"{image_path.stem}.json"
        else:
            output_name = image_path.relative_to(input_dir).with_suffix(".json").as_posix()
        normalized_output_path = output_name.casefold()
        if normalized_output_path in output_paths:
            raise ValueError(
                "Multiple input files would produce the same JSON output path: "
                f"{output_paths[normalized_output_path]} and {image_path}"
            )
        output_paths[normalized_output_path] = image_path


def _validate_record(record: Any) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError("Model response must be a JSON object")

    properties = OUTPUT_SCHEMA["properties"]
    required_fields = OUTPUT_SCHEMA["required"]
    missing = [field_name for field_name in required_fields if field_name not in record]
    unexpected = [field_name for field_name in record if field_name not in properties]
    if missing:
        raise ValueError(f"Model response is missing fields: {', '.join(missing)}")
    if unexpected:
        raise ValueError(f"Model response has unexpected fields: {', '.join(unexpected)}")

    for field_name, value in record.items():
        expected_type = properties[field_name]["type"]
        is_valid = (
            isinstance(value, str)
            if expected_type == "string"
            else type(value) is bool
        )
        if not is_valid:
            raise ValueError(
                f"Field {field_name!r} must be a {expected_type}, "
                f"not {type(value).__name__}"
            )
    return record


def _write_json(path: Path, record: dict[str, Any], *, replace: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".extraction-", suffix=".tmp")
    temporary_path = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump(record, output, indent=2, ensure_ascii=False)
            output.write("\n")
        if replace:
            temporary_path.replace(path)
        else:
            os.link(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
