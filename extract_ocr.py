"""Run Tesseract on ID Bench images and write records for the evaluator."""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import re
import shutil
import statistics
import subprocess
import time
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from importlib.util import find_spec
import os
from pathlib import Path

from extraction_io import (
    OUTPUT_SCHEMA,
    ExtractionSummary,
    _check_output_collisions,
    _find_images,
    _matches_filters,
    _normalized_selection,
    _validate_record,
    _write_json,
)


LOGGER = logging.getLogger(__name__)
PARSER_VERSION = 3
LAYOUT_METHODS = ("line-otsu", "line-gray", "line-clean", "line-binary", "line-dark")

LABELS = re.compile(
    r"(?<![\w/-])(?:"
    r"(?P<license_number>DL\.?\s*(?:NO\.?|NUMBER|#)|LIC(?:ENSE)?\.?\s*(?:NO\.?|NUMBER|#)|4D)"
    r"|(?P<birthday>DATE\s+OF\s+BIRTH|DOB|3\s+DOB)"
    r"|(?P<issue_date>ISSUE\s+DATE|ISSUED|ISS|4A)"
    r"|(?P<expire_date>EXPIRATION\s+DATE|EXPIR(?:ES|Y)|EXP|4B)"
    r"|(?P<given_name>FIRST\s+NAME|GIVEN\s+NAMES?|FN|^2(?=\s+[^\W\d_]))"
    r"|(?P<family_name>LAST\s+NAME|SURNAME|FAMILY\s+NAME|LN|^1(?=\s+[^\W\d_]))"
    r"|(?P<middle_name>MIDDLE\s+NAME)"
    r"|(?P<name>FULL\s+NAME|NAME)"
    r"|(?P<address>MAILING\s+ADDRESS|ADDRESS|ADDR|^8(?=\s+\d))"
    r"|(?P<gender>SEX|GENDER)"
    r"|(?P<ethnicity>ETHNICITY|RACE)"
    r"|(?P<class>CLASS|CLS)"
    r"|(?P<height>HEIGHT|HGT|HT)"
    r"|(?P<weight>WEIGHT|WGT|WT)"
    r"|(?P<eye_color>EYE\s+COLOU?R|EYE\s+CLR|EYES?)"
    r"|(?P<hair_color>HAIR\s+COLOU?R|HAIR)"
    r"|(?P<is_donor>ORGAN\s+DONOR|DONOR)"
    r"|(?P<is_veteran>VETERAN)"
    r"|(?P<other>REST(?:RICTIONS?)?|END(?:ORSEMENTS?)?|DD)"
    r")(?![\w/-])",
    re.IGNORECASE,
)
DATE_FIELDS = {"birthday", "issue_date", "expire_date"}
NAME_FIELDS = {"name", "given_name", "middle_name", "family_name"}
COLOR_CODES = {
    "BLACK": "BLK", "BLUE": "BLU", "BROWN": "BRO", "BLOND": "BLN", "BLONDE": "BLN",
    "GRAY": "GRY", "GREY": "GRY", "GREEN": "GRN", "HAZEL": "HAZ", "RED": "RED",
    "WHITE": "WHI", "BALD": "BAL", "SANDY": "SDY",
}
POSTAL_LINE = re.compile(r"[A-Z]{2}[ ,]+\d{5}(?:-\d{4})?$", re.IGNORECASE)


@dataclass(frozen=True)
class Line:
    text: str
    left: int
    top: int
    right: int
    bottom: int

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def center_y(self) -> float:
        return (self.top + self.bottom) / 2


def _read_lines(tsv: str) -> list[Line]:
    reader = csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)
    line_key = ("page_num", "block_num", "par_num", "line_num")
    required = {*line_key, "level", "left", "top", "width", "height", "text"}
    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
        raise ValueError("Tesseract output is missing the TSV word columns")

    word_groups = defaultdict(list)
    for row in reader:
        if row["level"] != "5":
            continue
        if any(row[column] is None for column in required) or None in row:
            raise ValueError("Tesseract emitted an incomplete or malformed TSV word row")
        word = row["text"].strip()
        if word:
            left, top, width, height = (int(row[key]) for key in ("left", "top", "width", "height"))
            word_groups[tuple(row[key] for key in line_key)].append(
                Line(word, left, top, left + width, top + height)
            )

    lines = []
    for words in word_groups.values():
        words.sort(key=lambda word: word.left)
        lines.append(_join_line(words))

    # Sparse-text mode can put a label and its value in different OCR blocks.
    rows: list[Line] = []
    for line in sorted(lines, key=lambda line: (line.center_y, line.left)):
        for index in range(len(rows) - 1, -1, -1):
            neighbor = rows[index]
            if abs(neighbor.center_y - line.center_y) > min(neighbor.height, line.height) / 2:
                continue
            if line.left >= neighbor.right or neighbor.left >= line.right:
                rows[index] = _join_line(sorted((neighbor, line), key=lambda item: item.left))
                break
        else:
            rows.append(line)
    return sorted(rows, key=lambda row: (row.center_y, row.left))


def _join_line(parts: list[Line]) -> Line:
    return Line(
        " ".join(part.text for part in parts),
        min(part.left for part in parts),
        min(part.top for part in parts),
        max(part.right for part in parts),
        max(part.bottom for part in parts),
    )


def _parse_value(field: str, value: str) -> str:
    value = value.strip(" .:#|")
    upper = value.upper()
    if field in DATE_FIELDS:
        match = re.match(r"(\d{1,2})[./-](\d{1,2})[./-](\d{4})(?!\d)", value)
        if match:
            month, day, year = map(int, match.groups())
            try:
                date(year, month, day)
            except ValueError:
                return ""
            return f"{month:02d}/{day:02d}/{year:04d}"
        return ""
    if field in NAME_FIELDS:
        return value if re.fullmatch(r"[^\W\d_]+(?:[ ,.'’\-]+[^\W\d_]+)*", value) else ""
    if field == "gender":
        return {"M": "M", "F": "F", "X": "X", "MALE": "M", "FEMALE": "F"}.get(upper, "")
    if field == "class":
        return upper if re.fullmatch(r"[A-Z]\d?", upper) else ""
    if field == "height":
        match = re.fullmatch(r"(\d)\s*(?:['′’-]|FT\.?)\s*[- ]?\s*(\d{1,2})(?:\s*(?:[\x22'″]+|IN\.?))?", upper)
        if match and int(match[2]) < 12:
            return f"{match[1]}'-{int(match[2]):02d}''"
        return ""
    if field == "weight":
        match = re.fullmatch(r"(\d{2,3})\s*(LB(?:S)?|KG)?", upper)
        if match:
            return f"{match[1]} {'KG' if match[2] == 'KG' else 'LB'}"
        return ""
    if field in {"eye_color", "hair_color"}:
        return COLOR_CODES.get(upper, upper if re.fullmatch(r"[A-Z]{3}", upper) else "")
    if field == "license_number":
        if re.fullmatch(r"[A-Z0-9][A-Z0-9 -]{3,19}", upper) and any(c.isdigit() for c in upper):
            return value
        return ""
    return value


def _following_text(lines: list[Line], index: int) -> str:
    if index + 1 >= len(lines):
        return ""
    current, following = lines[index : index + 2]
    close_y = following.center_y - current.center_y <= 2.5 * max(current.height, following.height)
    close_x = abs(following.left - current.left) <= 3 * current.height
    if close_x and close_y and not LABELS.search(following.text):
        return following.text
    return ""


def record_from_tsv(tsv: str) -> dict[str, str | bool]:
    lines = _read_lines(tsv)
    candidates: dict[str, set[str]] = defaultdict(set)
    for index, line in enumerate(lines):
        matches = list(LABELS.finditer(line.text))
        for position, match in enumerate(matches):
            field = match.lastgroup
            if field == "other":
                continue
            end = matches[position + 1].start() if position + 1 < len(matches) else len(line.text)
            value = line.text[match.end() : end].strip(" .:#|")
            value_line = index
            if not value and len(matches) == 1 and match.start() == 0:
                value = _following_text(lines, index)
                if value:
                    value_line += 1
            if field == "address" and value and not POSTAL_LINE.search(value):
                city = _following_text(lines, value_line)
                if POSTAL_LINE.search(city):
                    value = f"{value}, {city}"
            if field in {"is_donor", "is_veteran"}:
                if value.upper() in {"", "YES", "Y", "TRUE"}:
                    candidates[field].add("yes")
                continue
            value = _parse_value(field, value)
            if value:
                candidates[field].add(value)

    # Multiple different values for a field are ambiguous.
    values = {field: next(iter(options)) for field, options in candidates.items() if len(options) == 1}
    if "name" not in candidates and "given_name" in values and "family_name" in values:
        values["name"] = " ".join(
            values[field] for field in ("given_name", "middle_name", "family_name") if field in values
        )
    return {
        field: field in values if schema["type"] == "boolean" else values.get(field, "")
        for field, schema in OUTPUT_SCHEMA["properties"].items()
    }


REGION_FIELDS = {
    "birthday": "list_3", "gender": "list_15", "class": "list_9", "issue_date": "list_4a",
    "expire_date": "list_4b", "height": "list_16", "weight": "list_17", "eye_color": "list_18",
    "hair_color": "list_19", "license_number": "list_4d",
}
FIELD_BY_REGION = {label: field for field, label in REGION_FIELDS.items()}
FIELD_BY_REGION.update(dict.fromkeys(("list_1", "list_2"), "name"))
FIELD_BY_REGION.update(dict.fromkeys(("list_8f", "list_8s", "list_8fs", "list_8s1"), "address"))


def _format_license(text: str, pattern: str) -> str:
    characters = re.sub(r"[^A-Z0-9]", "", text.upper())
    slots = [char for char in pattern if char in {"#", "@"}]
    if len(characters) != len(slots) or not characters:
        return re.sub(r"\s+", "", text)
    numeric = str.maketrans("OQDILSZB", "00011528")
    alphabetic = str.maketrans("012568", "OIZSGB")
    formatted = []
    index = 0
    for char in pattern:
        if char in {"#", "@"}:
            candidate = characters[index].translate(numeric if char == "#" else alphabetic)
            if (char == "#" and not candidate.isdigit()) or (char == "@" and not candidate.isalpha()):
                return re.sub(r"\s+", "", text)
            formatted.append(candidate)
            index += 1
        else:
            formatted.append(char)
    return "".join(formatted)


def record_from_regions(regions: dict[str, str], *, license_pattern: str = "") -> dict[str, str | bool]:
    values = {}
    for field, label in REGION_FIELDS.items():
        value = regions.get(label, "").strip(" .:#|")
        if field in DATE_FIELDS:
            date_text = value.upper().translate(str.maketrans("OIL", "011"))
            digits = re.sub(r"\D", "", date_text)
            if len(digits) == 8:
                value = f"{digits[:2]}/{digits[2:4]}/{digits[4:]}"
        elif field == "license_number":
            value = _format_license(value, license_pattern)
        elif field == "weight":
            # Small lowercase L is commonly recognized as I or 1.
            value = re.sub(r"(?<=\d)\s*[I1|\\']\s*B\b[.'’\x22!]*$", " LB", value.upper())
        elif field == "height":
            numeric_height = value.upper().translate(str.maketrans("OIL", "011"))
            mark = re.fullmatch(
                r"""[ ']*([4-7])\s*[°'"′.\-]+\s*(\d(?:\s*\d)?)\s*["'″\s.,*!]*""", numeric_height,
            )
            if mark:
                value = f"{mark[1]}'-{mark[2].replace(' ', '')}''"
        elif field == "gender":
            letters = set(re.findall(r"[MFX]", value.upper()))
            if len(value) <= 3 and len(letters) == 1:
                value = next(iter(letters))
        elif field == "class":
            value = re.sub(r"^([A-Z])[ ]*\1$", r"\1", value.upper())
        values[field] = _parse_value(field, value)
    values["name"] = " ".join(
        value for name in ("list_2", "list_1")
        if (value := _parse_value("name", regions.get(name, "")))
    )
    values["address"] = " ".join(
        regions[name].strip(" .:#|") for name in ("list_8f", "list_8s", "list_8fs", "list_8s1") if name in regions
    )
    return {
        field: False if schema["type"] == "boolean" else values.get(field, "")
        for field, schema in OUTPUT_SCHEMA["properties"].items()
    }


def select_region_values(
    primary: dict[str, tuple[str, float]],
    secondary: dict[str, tuple[str, float]],
    *,
    license_pattern: str = "",
) -> dict[str, str]:
    chosen = {}
    for label in primary.keys() | secondary.keys():
        field = FIELD_BY_REGION[label]
        alternatives = []
        for index, observations in enumerate((primary, secondary)):
            if label not in observations:
                continue
            value, confidence = observations[label]
            record = record_from_regions({label: value}, license_pattern=license_pattern)
            if record[field]:
                prior = 13 if field in {"license_number", "height"} else -12
                alternatives.append((confidence + prior * index, value))
        if alternatives:
            chosen[label] = max(alternatives)[1]
    return chosen


def _read_card_list(path: Path) -> set[str]:
    cards = {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    if not cards or any(
        len(parts := card.split("/")) != 2 or any(part in {"", ".", ".."} for part in parts)
        for card in cards
    ):
        raise ValueError("The card list must contain one state/source-stem per line")
    return cards


def _prepare_image(path: Path) -> bytes:
    from PIL import Image, ImageFilter, ImageOps

    with Image.open(path) as source:
        gray = ImageOps.grayscale(ImageOps.exif_transpose(source))
    preview = gray.copy()
    preview.thumbnail((384, 384))

    def center(image, width_fraction, height_fraction):
        width, height = image.size
        left = int(width * (1 - width_fraction) / 2)
        top = int(height * (1 - height_fraction) / 2)
        return image.crop((left, top, width - left, height - top))

    def horizontal_alignment(angle: int) -> float:
        rotated = preview.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
        edges = center(rotated, 0.76, 0.50).filter(ImageFilter.FIND_EDGES)
        interior = edges.crop((2, 2, edges.width - 2, edges.height - 2))
        pixels = interior.tobytes()
        width = interior.width
        rows = [sum(pixels[index : index + width]) for index in range(0, len(pixels), width)]
        return statistics.pvariance(rows)

    angle = 0
    if min(preview.size) >= 24:
        # Prefer smaller rotations when the scanline scores tie.
        angle = max(range(-24, 25, 2), key=lambda value: (horizontal_alignment(value), -abs(value)))
    rotated = gray.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
    prepared = ImageOps.autocontrast(center(rotated, 0.84, 0.58))
    buffer = io.BytesIO()
    prepared.save(buffer, format="PNG")
    return buffer.getvalue()


def prepare_ocr_image(path: Path, method: str) -> bytes:
    if method == "center":
        return _prepare_image(path)
    if method in {"rectified", "rectified-enhanced"}:
        from ocr_preprocess import rectify_card

        prepared = rectify_card(path, enhance=method == "rectified-enhanced")
        return prepared if prepared is not None else _prepare_image(path)
    raise ValueError(f"Unknown OCR image preparation: {method}")


def _configure_output(output_dir: Path, settings: dict) -> None:
    manifest = output_dir / ".ocr-run"
    if not manifest.exists():
        if any(output_dir.rglob("*.json")) and not manifest.exists():
            raise ValueError(f"{output_dir} already contains JSON results. Choose a new output directory.")
        try:
            _write_json(manifest, settings, replace=False)
        except FileExistsError:
            # A concurrent invocation may have initialized this output directory.
            pass
    if json.loads(manifest.read_text(encoding="utf-8")) != settings:
        raise ValueError(f"OCR settings differ from {manifest}. Choose a new output directory.")


def tessdata_settings(directory: Path | None, languages: str) -> tuple[list[str], dict[str, str]]:
    if directory is None:
        return [], {}
    directory = directory.resolve()
    digests = {
        language: sha256((directory / f"{language}.traineddata").read_bytes()).hexdigest()
        for language in languages.split("+")
    }
    return ["--tessdata-dir", str(directory)], digests


def run_ocr(args: argparse.Namespace) -> ExtractionSummary:
    input_dir = args.input_dir.resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("--timeout must be a positive finite number")
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if (args.center_deskew or args.layout_model) and find_spec("PIL") is None:
        raise ValueError("Image preprocessing requires Pillow")
    model = None
    model_digest = None
    if args.layout_model:
        if find_spec("cv2") is None:
            raise ValueError("--layout-model requires opencv-python-headless")
        from ocr_layout import LayoutModel, REGISTRATION_VERSION, render_regions, sheet_observations

        model_digest = sha256(args.layout_model.read_bytes()).hexdigest()
        model = LayoutModel(args.layout_model)

    states = _normalized_selection(args.states, "state")
    backgrounds = _normalized_selection(args.backgrounds, "background")
    presets = _normalized_selection(args.presets, "preset")
    images = _find_images(input_dir, recursive=True)
    if args.card_list:
        cards = _read_card_list(args.card_list)
        card_images = [
            (f"{path.relative_to(input_dir).parts[0]}/{path.stem}", path)
            for path in images if len(path.relative_to(input_dir).parts) == 4
        ]
        if missing := cards - {card for card, _ in card_images}:
            raise ValueError(f"Card list entries not found under the image root: {', '.join(sorted(missing))}")
        images = [path for card, path in card_images if card in cards]
    images = [
        path for path in images
        if _matches_filters(path, input_dir, states=states, backgrounds=backgrounds, presets=presets)
    ]
    if not images:
        raise ValueError(f"No images matched under {input_dir}")
    _check_output_collisions(images, input_dir)

    tesseract = shutil.which(args.tesseract)
    if tesseract is None:
        raise FileNotFoundError(f"Tesseract executable not found: {args.tesseract}")
    version = subprocess.run(
        [tesseract, "--version"], capture_output=True, text=True, check=True, timeout=args.timeout
    ).stdout.splitlines()
    if not version:
        raise ValueError("Tesseract returned no version information")
    data_flags, traineddata = tessdata_settings(args.tessdata_dir, args.language)
    _configure_output(args.output_dir, {
        "input_root": str(input_dir), "engine_version": version[0], "parser_version": PARSER_VERSION,
        "language": args.language, "psm": args.psm, "center_deskew": args.center_deskew,
        "timeout_seconds": args.timeout, "layout_model_sha256": model_digest,
        "traineddata_sha256": traineddata,
        "layout_psm": args.layout_psm if model else None,
        "layout_registration_version": REGISTRATION_VERSION if model else None,
        "layout_primary": args.layout_primary if model else None,
        "layout_secondary": args.layout_secondary if model else None,
    })
    LOGGER.info(
        "%s, language=%s, psm=%s, center_deskew=%s, %d images",
        version[0], args.language, args.psm, args.center_deskew, len(images),
    )

    def recognize(source: str, prepared: bytes | None, psm: int) -> str:
        completed = subprocess.run(
            [
                tesseract, source, "stdout", *data_flags, "-l", args.language, "--psm", str(psm),
                "-c", "tessedit_create_tsv=1",
            ],
            input=prepared, capture_output=True, check=True, timeout=args.timeout,
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        )
        return completed.stdout.decode("utf-8")

    def process(image: Path) -> tuple[Path, float | None, str | None]:
        relative = image.relative_to(input_dir)
        result = (args.output_dir / relative).with_suffix(".json")
        start = time.perf_counter()
        try:
            if result.exists():
                _validate_record(json.loads(result.read_text(encoding="utf-8")))
                return result, None, None
            registered = model.register(image) if model else None
            if registered is not None:
                layout, aligned = registered
                primary = recognize("stdin", render_regions(layout, aligned, args.layout_primary), args.layout_psm)
                observations = sheet_observations(primary, layout, pages=True)
                if args.layout_secondary == "none":
                    regions = {label: text for label, (text, _) in observations.items()}
                else:
                    second = recognize("stdin", render_regions(layout, aligned, args.layout_secondary), args.layout_psm)
                    secondary = sheet_observations(second, layout, pages=True)
                    regions = select_region_values(observations, secondary, license_pattern=layout.license_pattern)
                record = record_from_regions(regions, license_pattern=layout.license_pattern)
            else:
                prepared = _prepare_image(image) if args.center_deskew or model else None
                tsv = recognize("stdin" if prepared is not None else str(image), prepared, args.psm)
                record = record_from_tsv(tsv)
            _write_json(result, _validate_record(record))
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            detail = str(error)
            if isinstance(error, subprocess.CalledProcessError) and error.stderr:
                detail = error.stderr.decode("utf-8", errors="replace").strip()
            LOGGER.error("%s: %s", relative, detail)
            return image, None, detail
        elapsed = time.perf_counter() - start
        LOGGER.info("%s (%.2fs)", relative, elapsed)
        return result, elapsed, None

    summary = ExtractionSummary()
    durations = []
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for path, elapsed, error in pool.map(process, images):
            if error is not None:
                summary.failures[path] = error
            elif elapsed is None:
                summary.skipped.append(path)
            else:
                durations.append(elapsed)
                summary.processed.append(path)
    if durations:
        p95 = sorted(durations)[math.ceil(0.95 * len(durations)) - 1]
        LOGGER.info("Per-image runtime p50 %.2fs, p95 %.2fs", statistics.median(durations), p95)
        LOGGER.info("Elapsed %.1fs across %d workers", time.perf_counter() - start, args.workers)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tesseract", default="tesseract", help="Tesseract executable name or path")
    parser.add_argument("--language", default="eng", help="Tesseract language data (default: eng)")
    parser.add_argument("--tessdata-dir", type=Path, help="Use a pinned directory of Tesseract language models")
    parser.add_argument("--psm", type=int, default=11, help="Page segmentation mode (default: 11, sparse text)")
    parser.add_argument("--layout-model", type=Path, help="Use a development-trained layout model when it matches")
    parser.add_argument("--layout-psm", type=int, default=7, help="Page segmentation for extracted regions (default: 7)")
    parser.add_argument("--layout-primary", choices=LAYOUT_METHODS, default="line-otsu")
    parser.add_argument("--layout-secondary", choices=(*LAYOUT_METHODS, "none"), default="line-gray")
    parser.add_argument("--workers", type=int, default=1, help="Simultaneous image requests (default: 1)")
    parser.add_argument(
        "--center-deskew", action="store_true",
        help="Deskew and center-crop mobile-framed images before OCR (requires Pillow)",
    )
    parser.add_argument("--timeout", type=float, default=30, help="Seconds allowed per image (default: 30)")
    parser.add_argument("--state", dest="states", action="append", help="Filter by state; repeatable")
    parser.add_argument("--background", dest="backgrounds", action="append", help="Filter by background; repeatable")
    parser.add_argument("--preset", dest="presets", action="append", help="Filter by preset; repeatable")
    parser.add_argument("--card-list", type=Path, help="Text file with one state/source-stem per line")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        summary = run_ocr(args)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        LOGGER.error("%s", error)
        return 1
    LOGGER.info("Processed %d, skipped %d, failed %d", len(summary.processed), len(summary.skipped), len(summary.failures))
    return 1 if summary.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
