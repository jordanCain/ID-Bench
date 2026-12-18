"""Locate the card in a photograph using only image geometry."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from math import ceil, cos, floor, sin
from pathlib import Path

import cv2
import numpy as np


cv2.setNumThreads(1)
CARD_ASPECT = 1.586
CARD_CROP_MARGIN = 0.05
LINE_CROP_MARGIN = 0.09


@dataclass(frozen=True)
class CardCrop:
    png: bytes
    box: tuple[int, int, int, int]
    source_size: tuple[int, int]
    method: str = "grayscale-contour"


def _ordered_corners(points: np.ndarray) -> np.ndarray:
    # Image top/bottom groups stay distinct within the capture angles we support.
    top, bottom = np.split(points[np.argsort(points[:, 1])], 2)
    top = top[np.argsort(top[:, 0])]
    bottom = bottom[np.argsort(bottom[:, 0])]
    return np.array([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)


def _card_outline(pixels: np.ndarray, *, gaps: tuple[int, ...] = (3, 7)) -> np.ndarray | None:
    height, width = pixels.shape[:2]
    middle = np.array([width, height]) / 2
    blurred = cv2.GaussianBlur(pixels, (5, 5), 0)
    best = None
    best_score = float("-inf")
    for low, high in ((12, 36), (30, 90), (55, 145)):
        edges = cv2.Canny(blurred, low, high)
        for gap in gaps:
            closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8))
            contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour) / (width * height)
                if not 0.14 < area < 0.72:
                    continue
                perimeter = cv2.arcLength(contour, True)
                for tolerance in (0.012, 0.022, 0.035):
                    outline = cv2.approxPolyDP(contour, perimeter * tolerance, True)
                    if len(outline) != 4 or not cv2.isContourConvex(outline):
                        continue
                    quad = _ordered_corners(outline[:, 0, :])
                    if np.any(quad < 4) or np.any(quad >= [width - 4, height - 4]):
                        continue
                    offset = np.linalg.norm((quad.mean(axis=0) - middle) / [width, height])
                    if offset > 0.17:
                        continue
                    sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
                    aspect = (sides[0] + sides[2]) / (sides[1] + sides[3])
                    if not 1.22 < aspect < 2.18:
                        continue
                    opposing_shape = abs(np.log(sides[0] / sides[2])) + abs(np.log(sides[1] / sides[3]))
                    if opposing_shape > 0.60:
                        continue
                    fit = cv2.contourArea(contour) / cv2.contourArea(quad)
                    # Prefer a centered card-shaped contour. Larger centered
                    # contours beat similar rectangles printed inside the card.
                    score = 1.4 * area - 4.0 * offset - abs(np.log(aspect / CARD_ASPECT))
                    score -= 0.35 * opposing_shape + 1.5 * abs(1.0 - fit)
                    if score > best_score:
                        best, best_score = quad, score
    return best


def _color_edges(blurred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return edges and normals using the strongest color channel at each pixel."""
    edges = cv2.Canny(blurred, 12, 36)
    dx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
    strongest = (dx**2 + dy**2).argmax(axis=2, keepdims=True)
    gradients = np.stack((
        np.take_along_axis(dx, strongest, axis=2)[..., 0],
        np.take_along_axis(dy, strongest, axis=2)[..., 0],
    ), axis=-1)
    gradients /= np.maximum(np.linalg.norm(gradients, axis=2, keepdims=True), 1)
    return edges, gradients


def _side_support(quads: np.ndarray, edges: np.ndarray, gradients: np.ndarray) -> np.ndarray:
    """Measure aligned edge coverage along each candidate border."""
    sides = np.roll(quads, -1, axis=1) - quads
    normal = np.stack((-sides[..., 1], sides[..., 0]), axis=-1)
    normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1)
    along = np.linspace(0.10, 0.90, 44, dtype=np.float32)
    across = np.arange(-4, 5, dtype=np.float32)
    samples = quads[:, :, None, None, :] + sides[:, :, None, None, :] * along[None, None, :, None, None]
    samples = samples + normal[:, :, None, None, :] * across[None, None, None, :, None]
    x = np.clip(np.rint(samples[..., 0]).astype(np.intp), 0, edges.shape[1] - 1)
    y = np.clip(np.rint(samples[..., 1]).astype(np.intp), 0, edges.shape[0] - 1)
    alignment = np.abs((gradients[y, x] * normal[:, :, None, None, :]).sum(axis=-1))
    return ((edges[y, x] != 0) & (alignment >= 0.80)).any(axis=3).mean(axis=2)


def _line_groups(edges: np.ndarray) -> list[list[tuple[float, float, float]]] | None:
    height, width = edges.shape
    lines = cv2.HoughLines(edges, 1, np.pi / 180, max(42, round(0.13 * min(width, height))))
    if lines is None:
        return None
    groups = defaultdict(list)
    positions = defaultdict(list)
    for rho, theta in lines[:350, 0]:
        a, b = cos(theta), sin(theta)
        horizontal = abs(b) > abs(a)
        dominant, other = (b, a) if horizontal else (a, b)
        if abs(dominant) < 0.86:
            continue
        length, cross_length = (height, width) if horizontal else (width, height)
        position = (rho - other * cross_length / 2) / dominant
        offset = position / length - 0.5
        if not 0.07 < abs(offset) < 0.49:
            continue
        key = horizontal, offset > 0
        slope = other / dominant
        if len(groups[key]) < 8 and all(
            abs(position - existing) > 5 or abs(slope - previous_slope) > 0.06
            for existing, previous_slope in positions[key]
        ):
            groups[key].append((a / dominant, b / dominant, rho / dominant))
            positions[key].append((position, slope))
    # Order lines clockwise so intersections start at the top-left corner.
    sides = [groups[key] for key in ((True, False), (False, True), (True, True), (False, False))]
    return sides if all(sides) else None


def _line_candidates(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    groups = _line_groups(edges)
    if groups is None:
        return None
    lines = np.asarray(list(product(*groups)), dtype=np.float32)
    previous = np.roll(lines, 1, axis=1)
    a, b, c = lines.transpose(2, 0, 1)
    d, e, f = previous.transpose(2, 0, 1)
    # Adjacent lines are in different orientation groups and cannot be parallel.
    determinant = a * e - b * d
    quads = np.stack(((c * e - b * f) / determinant, (a * f - c * d) / determinant), axis=2)

    height, width = edges.shape
    sides = np.maximum(np.linalg.norm(np.roll(quads, -1, axis=1) - quads, axis=2), 1)
    aspect = (sides[:, 0] + sides[:, 2]) / (sides[:, 1] + sides[:, 3])
    opposing = np.abs(np.log(sides[:, :2] / sides[:, 2:])).sum(axis=1)
    offset = np.linalg.norm(quads.mean(axis=1) / (width, height) - 0.5, axis=1)
    x, y = quads.transpose(2, 0, 1)
    area = np.sum(x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1), axis=1) / (2 * width * height)
    inside = ((quads >= 4) & (quads < (width - 4, height - 4))).all(axis=(1, 2))
    aspect_error = np.abs(np.log(aspect / CARD_ASPECT))
    valid = inside & (area > 0.12) & (area < 0.72) & (opposing < 0.60) & (offset < 0.17)
    valid &= (aspect > 1.22) & (aspect < 2.18)
    shape = 1.4 * area - 4 * offset - aspect_error - 0.35 * opposing
    eligible = np.flatnonzero(valid)
    ranked = eligible[np.argsort(shape[eligible])[-96:]]
    return (quads[ranked], shape[ranked], aspect_error[ranked]) if len(ranked) else None


def _line_outline(edges: np.ndarray, gradients: np.ndarray) -> np.ndarray | None:
    candidates = _line_candidates(edges)
    if candidates is None:
        return None
    quads, shape, aspect_error = candidates
    support = _side_support(quads, edges, gradients)
    weakest, average = support.min(axis=1), support.mean(axis=1)
    valid = (weakest >= 0.76) & (average >= 0.87)
    if not valid.any():
        return None
    quads = quads[valid]
    scores = 2 * weakest[valid] + average[valid] + 0.35 * shape[valid]
    winner = np.argmax(scores)
    # A printed rule can look like a border. Fall back when the strongest candidate
    # has unusual proportions, even if weaker candidates are closer to the card ratio.
    if aspect_error[valid][winner] >= 0.125:
        return None
    best = quads[winner]
    rivals = quads[scores >= scores[winner] - 0.07]
    # Near-tied candidates with different boundaries are unsafe to trim.
    distances = np.linalg.norm(rivals - best, axis=2).max(axis=1)
    if np.any(distances > 0.06 * min(edges.shape)):
        return None
    return best


def _read_photo(path: Path) -> np.ndarray:
    pixels = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if pixels is None:
        raise ValueError(f"Could not decode image: {path}")
    return pixels


def _card_preview(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = pixels.shape[:2]
    ratio = min(1.0, 650 / max(height, width))
    preview_size = max(1, round(width * ratio)), max(1, round(height * ratio))
    preview = cv2.resize(pixels, preview_size, interpolation=cv2.INTER_AREA)
    scale = np.float32((width / preview_size[0], height / preview_size[1]))
    return preview, scale


def _find_card_corners(pixels: np.ndarray) -> np.ndarray | None:
    preview, scale = _card_preview(pixels)
    corners = _card_outline(cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY))
    return corners * scale if corners is not None else None


def _find_card_corners_v1(pixels: np.ndarray) -> tuple[np.ndarray | None, str, float]:
    preview, scale = _card_preview(pixels)
    blurred = cv2.GaussianBlur(preview, (5, 5), 0)
    edges, gradients = _color_edges(blurred)
    contour = _card_outline(preview, gaps=(11, 15))
    if contour is not None:
        support = _side_support(contour[None, ...], edges, gradients)[0]
        if support.min() >= 0.38 and support.mean() >= 0.68:
            return contour * scale, "color-contour", CARD_CROP_MARGIN
    # A luminance outline can stay continuous where color edges fragment.
    grayscale = _card_outline(cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY))
    if grayscale is not None:
        return grayscale * scale, "grayscale-contour", CARD_CROP_MARGIN
    if contour is not None:
        return contour * scale, "color-contour", CARD_CROP_MARGIN
    lines = _line_outline(edges, gradients)
    if lines is not None:
        return lines * scale, "border-lines", LINE_CROP_MARGIN
    return None, "", CARD_CROP_MARGIN


def crop_card(path: Path, *, use_v1: bool = False) -> CardCrop | None:
    """Encode a padded bounding crop of the card in the photo's orientation."""
    try:
        pixels = _read_photo(path)
        if use_v1:
            corners, method, margin = _find_card_corners_v1(pixels)
        else:
            corners, method, margin = _find_card_corners(pixels), "grayscale-contour", CARD_CROP_MARGIN
        if corners is None:
            return None
        height, width = pixels.shape[:2]
        left, top = corners.min(axis=0)
        right, bottom = corners.max(axis=0)
        margin_x = (right - left) * margin
        margin_y = (bottom - top) * margin
        box = (
            max(0, floor(left - margin_x)),
            max(0, floor(top - margin_y)),
            min(width, ceil(right + margin_x) + 1),
            min(height, ceil(bottom + margin_y) + 1),
        )
        if box == (0, 0, width, height):
            return None
        left, top, right, bottom = box
        ok, encoded = cv2.imencode(".png", pixels[top:bottom, left:right])
        if not ok:
            raise ValueError(f"Could not encode card crop: {path}")
    except cv2.error as error:
        raise ValueError(f"Could not crop image: {path}") from error
    return CardCrop(encoded.tobytes(), box, (width, height), method)


def rectify_card(path: Path, *, enhance: bool = False) -> bytes | None:
    pixels = _read_photo(path)
    corners = _find_card_corners(pixels)
    if corners is None:
        return None
    # Include a small margin around rounded corners and imperfect boundaries.
    middle = corners.mean(axis=0)
    corners = middle + (corners - middle) * 1.025
    out_width = 1500
    out_height = round(out_width / CARD_ASPECT)
    output = np.float32([[0, 0], [out_width - 1, 0], [out_width - 1, out_height - 1], [0, out_height - 1]])
    matrix = cv2.getPerspectiveTransform(corners, output)
    card = cv2.warpPerspective(
        pixels, matrix, (out_width, out_height), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    if enhance:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(12, 8)).apply(gray)
    bordered = cv2.copyMakeBorder(gray, 28, 28, 28, 28, cv2.BORDER_CONSTANT, value=255)
    ok, encoded = cv2.imencode(".png", bordered)
    if not ok:
        raise ValueError(f"Could not encode rectified card: {path}")
    return encoded.tobytes()
