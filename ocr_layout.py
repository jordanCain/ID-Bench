"""Register a photograph to a learned card layout using static visual features."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import json
from pathlib import Path
from threading import local

import cv2
import numpy as np

from ocr_registration import RegistrationReference, refine_perspective


cv2.setNumThreads(1)
ROW_HEIGHT = 94
SHEET_WIDTH = 1200
REGISTRATION_VERSION = 4


@dataclass(frozen=True)
class Layout:
    name: str
    size: tuple[int, int]
    regions: dict[str, list[int]]
    license_pattern: str = ""


@dataclass(frozen=True)
class LayoutSheet:
    layout: Layout
    png: bytes


def _sift(*, photograph: bool = False):
    return cv2.SIFT_create(
        nfeatures=3200 if photograph else 1900,
        contrastThreshold=0.009 if photograph else 0.013,
    )


class LayoutModel:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as model:
            self.points = model["points"]
            self.descriptors = model["descriptors"]
            self.layout_index = model["layout_index"]
            self.layouts = [
                Layout(layout["name"], tuple(layout["size"]), layout["regions"], layout.get("license_pattern", ""))
                for layout in json.loads(model["metadata"].item())
            ]
            self.registration_references = {
                index: RegistrationReference(model[f"detail_{index}"], model[f"mask_{index}"])
                for index in range(len(self.layouts))
                if f"detail_{index}" in model
            }
        self._local = local()

    def _matcher(self):
        if not hasattr(self._local, "matcher"):
            matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 48})
            matcher.add([self.descriptors])
            matcher.train()
            self._local.matcher = matcher
            self._local.detector = _sift(photograph=True)
        return self._local.matcher, self._local.detector

    def register(self, path: Path) -> tuple[Layout, np.ndarray] | None:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode image: {path}")
        height, width = image.shape[:2]
        scale = min(1.0, 1400 / max(height, width))
        reduced = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        preview = cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY)
        mask = np.zeros_like(preview)
        h, w = preview.shape
        mask[round(h * 0.11) : round(h * 0.89), round(w * 0.06) : round(w * 0.94)] = 255
        matcher, detector = self._matcher()
        features, descriptors = detector.detectAndCompute(preview, mask)
        if descriptors is None or len(descriptors) < 12:
            return None

        by_layout: list[dict[int, cv2.DMatch]] = [{} for _ in self.layouts]
        for first, second in matcher.knnMatch(descriptors, k=2):
            if first.distance >= second.distance * 0.82:
                continue
            matches = by_layout[self.layout_index[first.trainIdx]]
            previous = matches.get(first.trainIdx)
            if previous is None or previous.distance > first.distance:
                matches[first.trainIdx] = first

        winner = None
        best_count = 0
        for index in sorted(range(len(by_layout)), key=lambda i: -len(by_layout[i])):
            matches = list(by_layout[index].values())
            if len(matches) < max(10, best_count):
                break
            layout = self.layouts[index]
            reference = np.float32([self.points[match.trainIdx] for match in matches])
            observed = np.float32([features[match.queryIdx].pt for match in matches])
            transform, mask = cv2.findHomography(reference, observed, cv2.RANSAC, 3.0)
            if transform is None or mask is None:
                continue
            inliers = mask.ravel().astype(bool)
            count = int(inliers.sum())
            if count < 10 or count <= best_count or count / len(matches) < 0.30:
                continue
            card_width, card_height = layout.size
            coverage = cv2.contourArea(cv2.convexHull(reference[inliers])) / (card_width * card_height)
            similarity_anchors = None
            if coverage < 0.06:
                # A dense cluster can identify the layout and initialize the
                # alignment. Static detail can then constrain the outer fields.
                affine, affine_mask = cv2.estimateAffinePartial2D(
                    reference, observed, method=cv2.RANSAC, ransacReprojThreshold=3.5,
                )
                if affine is None or affine_mask is None or coverage < 0.020:
                    continue
                count = int(affine_mask.sum())
                if count < 24 or count <= best_count or count / len(matches) < 0.4:
                    continue
                transform = np.vstack([affine, [0, 0, 1]])
                trusted = affine_mask.ravel().astype(bool)
                similarity_anchors = reference[trusted], observed[trusted]
            corners = np.float32([[0, 0], [card_width, 0], [card_width, card_height], [0, card_height]])
            projected = cv2.perspectiveTransform(corners[None], transform)[0]
            if not cv2.isContourConvex(projected):
                continue
            photo_area = preview.shape[0] * preview.shape[1]
            center_offset = np.linalg.norm(projected.mean(axis=0) / [w, h] - 0.5)
            if center_offset > 0.20 or not 0.10 < cv2.contourArea(projected) / photo_area < 1.15:
                continue
            best_count = count
            winner = index, layout, transform, similarity_anchors

        if winner is None:
            return None
        index, layout, transform, similarity_anchors = winner
        to_full_photo = np.diag([width / preview.shape[1], height / preview.shape[0], 1.0])
        transform = to_full_photo @ transform
        if similarity_anchors is not None and index in self.registration_references:
            reference, observed = similarity_anchors
            transform = refine_perspective(
                cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), transform, layout.size,
                self.registration_references[index], reference, observed * np.diag(to_full_photo)[:2],
            )
        aligned = cv2.warpPerspective(
            image, transform, layout.size,
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
        )
        return layout, aligned

    def sheet(self, path: Path, *, method: str = "sheet-gray") -> LayoutSheet | None:
        matched = self.register(path)
        if matched is None:
            return None
        layout, aligned = matched
        return LayoutSheet(layout, render_regions(layout, aligned, method))


def render_regions(layout: Layout, aligned: np.ndarray, method: str) -> bytes:
    if method.startswith("line-"):
        return _field_pages(layout, aligned, method)
    if method not in {"sheet-enhanced", "sheet-gray"}:
        raise ValueError(f"Unknown layout OCR preparation: {method}")
    aligned = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    canvas = np.full((ROW_HEIGHT * len(layout.regions), SHEET_WIDTH), 255, dtype=np.uint8)
    for index, (left, top, right, bottom) in enumerate(layout.regions.values()):
        region = aligned[top:bottom, left:right]
        if method == "sheet-enhanced":
            region = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(6, 3)).apply(region)
        scale = min(53 / region.shape[0], (SHEET_WIDTH - 40) / region.shape[1])
        interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        region = cv2.resize(region, None, fx=scale, fy=scale, interpolation=interpolation)
        y = index * ROW_HEIGHT + (ROW_HEIGHT - region.shape[0]) // 2
        canvas[y : y + region.shape[0], 20 : 20 + region.shape[1]] = region
    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise ValueError("Could not encode field regions")
    return encoded.tobytes()


def _field_pages(layout: Layout, aligned: np.ndarray, method: str) -> bytes:
    from PIL import Image

    pages = []
    for left, top, right, bottom in layout.regions.values():
        color = aligned[top:bottom, left:right]
        region = np.min(color, axis=2) if method != "line-gray" else cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        region = cv2.resize(
            region, (max(1, round(region.shape[1] * 64 / region.shape[0])), 64),
            interpolation=cv2.INTER_CUBIC,
        )
        if method == "line-otsu":
            background = cv2.morphologyEx(region, cv2.MORPH_CLOSE, np.ones((19, 25), dtype=np.uint8))
            contrast = cv2.subtract(background, region)
            _, region = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        elif method in {"line-binary", "line-clean"}:
            region = cv2.adaptiveThreshold(
                region, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 39, 12,
            )
        else:
            region = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(6, 3)).apply(region)
            low, high = np.percentile(region, [1, 93])
            if high - low > 12:
                region = np.uint8(np.clip((region.astype(np.float32) - low) * 255 / (high - low), 0, 255))
        if method in {"line-clean", "line-otsu"}:
            _, components, stats, _ = cv2.connectedComponentsWithStats(255 - region)
            small = stats[:, cv2.CC_STAT_AREA] < 18
            small[0] = False
            region[small[components]] = 255
        region = cv2.copyMakeBorder(region, 20, 20, 25, 25, cv2.BORDER_CONSTANT, value=255)
        pages.append(Image.fromarray(region))
    buffer = io.BytesIO()
    pages[0].save(buffer, format="TIFF", save_all=True, append_images=pages[1:], compression="tiff_lzw")
    return buffer.getvalue()


def sheet_values(tsv: str, layout: Layout, *, pages: bool = False) -> dict[str, str]:
    return {field: text for field, (text, _) in sheet_observations(tsv, layout, pages=pages).items()}


def sheet_observations(tsv: str, layout: Layout, *, pages: bool = False) -> dict[str, tuple[str, float]]:
    regions = list(layout.regions)
    words: list[list[tuple[int, str, float]]] = [[] for _ in regions]
    reader = csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)
    required = {"level", "top", "height", "left", "text", "conf"}
    if pages:
        required.add("page_num")
    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
        raise ValueError("Tesseract output is missing the TSV word columns")
    for row in reader:
        if row["level"] != "5" or not row["text"].strip():
            continue
        index = int(row["page_num"]) - 1 if pages else (int(row["top"]) + int(row["height"]) // 2) // ROW_HEIGHT
        if 0 <= index < len(words):
            words[index].append((int(row["left"]), row["text"].strip(), float(row["conf"])))
    return {
        region: (
            " ".join(word for _, word, _ in sorted(tokens)),
            sum(confidence * len(word) for _, word, confidence in tokens) / sum(len(word) for _, word, _ in tokens),
        )
        for region, tokens in zip(regions, words, strict=True)
        if tokens
    }
