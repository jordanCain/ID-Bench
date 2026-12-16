"""Locate the card in a photograph using only image geometry."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path

import cv2
import numpy as np


cv2.setNumThreads(1)
CARD_ASPECT = 1.586
CARD_CROP_MARGIN = 0.05


@dataclass(frozen=True)
class CardCrop:
    png: bytes
    box: tuple[int, int, int, int]
    source_size: tuple[int, int]


def _ordered_corners(points: np.ndarray) -> np.ndarray:
    # Image top/bottom groups stay distinct within the capture angles we support.
    top, bottom = np.split(points[np.argsort(points[:, 1])], 2)
    top = top[np.argsort(top[:, 0])]
    bottom = bottom[np.argsort(bottom[:, 0])]
    return np.array([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)


def _card_outline(gray: np.ndarray) -> np.ndarray | None:
    height, width = gray.shape
    middle = np.array([width, height]) / 2
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    best = None
    best_score = float("-inf")
    for low, high in ((12, 36), (30, 90), (55, 145)):
        edges = cv2.Canny(blurred, low, high)
        for gap in (3, 7):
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


def _read_photo(path: Path) -> np.ndarray:
    pixels = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if pixels is None:
        raise ValueError(f"Could not decode image: {path}")
    return pixels


def _find_card_corners(pixels: np.ndarray) -> np.ndarray | None:
    height, width = pixels.shape[:2]
    ratio = min(1.0, 650 / max(height, width))
    preview_size = max(1, round(width * ratio)), max(1, round(height * ratio))
    preview = cv2.resize(pixels, preview_size, interpolation=cv2.INTER_AREA)
    corners = _card_outline(cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY))
    if corners is not None:
        corners *= np.array([width / preview.shape[1], height / preview.shape[0]], dtype=np.float32)
    return corners


def crop_card(path: Path) -> CardCrop | None:
    """Encode a padded bounding crop of the card in the photo's orientation."""
    try:
        pixels = _read_photo(path)
        corners = _find_card_corners(pixels)
        if corners is None:
            return None
        height, width = pixels.shape[:2]
        left, top = corners.min(axis=0)
        right, bottom = corners.max(axis=0)
        margin_x = (right - left) * CARD_CROP_MARGIN
        margin_y = (bottom - top) * CARD_CROP_MARGIN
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
    return CardCrop(encoded.tobytes(), box, (width, height))
