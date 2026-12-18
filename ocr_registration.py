"""Refine a feature-based card alignment using stable image detail."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RegistrationReference:
    detail: np.ndarray
    mask: np.ndarray


def image_detail(gray: np.ndarray, sigma: float = 2.5) -> np.ndarray:
    return cv2.absdiff(gray, cv2.GaussianBlur(gray, (0, 0), sigma))


def _correlation(fixed: np.ndarray, moving: np.ndarray, mask: np.ndarray) -> float:
    first = fixed[mask].astype(np.float32)
    second = moving[mask].astype(np.float32)
    first -= first.mean()
    second -= second.mean()
    scale = np.linalg.norm(first) * np.linalg.norm(second)
    return float(np.dot(first, second) / scale) if scale > 0 else 0.0


def _optimize(
    fixed: np.ndarray,
    moving: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray | None:
    try:
        _, correction = cv2.findTransformECC(
            fixed, moving, np.eye(3, dtype=np.float32),
            cv2.MOTION_HOMOGRAPHY,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 55, 1e-5),
            mask, 5,
        )
    except cv2.error:
        return None
    return correction if np.isfinite(correction).all() else None


def _project(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.float32(points)[None], transform)[0]


def _aligned_detail(
    photo: np.ndarray,
    transform: np.ndarray,
    layout_size: tuple[int, int],
    shape: tuple[int, int],
    sigma: float = 2.5,
) -> np.ndarray:
    height, width = shape
    to_layout = np.diag([layout_size[0] / width, layout_size[1] / height, 1.0])
    aligned = cv2.warpPerspective(
        photo, transform @ to_layout, (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
    )
    return image_detail(aligned, sigma)


def _search_perspective(
    photo: np.ndarray,
    layout_size: tuple[int, int],
    template: RegistrationReference,
    reference: np.ndarray,
    observed: np.ndarray,
) -> np.ndarray:
    """Search perspective parameters while retaining the measured feature positions."""
    width, height = layout_size
    center = reference.mean(axis=0)
    normalize = np.array([
        [1 / width, 0, -center[0] / width],
        [0, 1 / height, -center[1] / height],
        [0, 0, 1],
    ])
    points = np.column_stack(((reference - center) / layout_size, np.ones(len(reference))))
    inverse = np.linalg.pinv(points)
    coefficients = inverse @ observed
    x_effect = inverse @ (observed * points[:, :1])
    y_effect = inverse @ (observed * points[:, 1:2])
    coarse_size = (272, round(template.detail.shape[0] * 272 / template.detail.shape[1]))
    fixed = cv2.resize(template.detail, coarse_size, interpolation=cv2.INTER_AREA)
    valid = cv2.resize(template.mask, coarse_size, interpolation=cv2.INTER_NEAREST).astype(bool)

    def search(horizontal, vertical):
        top = (coefficients + horizontal * x_effect + vertical * y_effect).T
        return np.vstack([top, [horizontal, vertical, 1]]) @ normalize

    def score(candidate):
        moving = _aligned_detail(photo, candidate, layout_size, fixed.shape, sigma=1.1)
        return _correlation(fixed, moving, valid)

    candidates = []
    for horizontal in np.arange(-0.36, 0.37, 0.12):
        for vertical in np.arange(-0.36, 0.37, 0.12):
            candidate = search(horizontal, vertical)
            candidates.append((score(candidate), horizontal, vertical))
    seeds = candidates.copy()
    # Refine the search around the strongest coarse hypotheses. The final
    # transform is optimized continuously from the photo.
    for _, x, y in sorted(candidates, reverse=True)[:2]:
        for dx in (-0.045, 0.0, 0.045):
            for dy in (-0.045, 0.0, 0.045):
                if dx != 0 or dy != 0:
                    seeds.append((score(search(x + dx, y + dy)), x + dx, y + dy))
    _, horizontal, vertical = max(seeds)
    return search(horizontal, vertical)


def _preserves_anchors(
    candidate: np.ndarray,
    initial: np.ndarray,
    reference: np.ndarray,
    observed: np.ndarray,
    size: tuple[int, int],
) -> bool:
    width, height = size
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    before, after = _project(corners, initial), _project(corners, candidate)
    depth = corners @ candidate[2, :2] + candidate[2, 2]
    if not (depth > 0).all() or not cv2.isContourConvex(after):
        return False
    if cv2.contourArea(after, oriented=True) * cv2.contourArea(before, oriented=True) <= 0:
        return False
    diagonal = np.linalg.norm(before[2] - before[0])
    if np.linalg.norm(after - before, axis=1).max() > 0.35 * diagonal:
        return False

    prior_error = np.linalg.norm(_project(reference, initial) - observed, axis=1)
    new_error = np.linalg.norm(_project(reference, candidate) - observed, axis=1)
    pixel_scale = max(1.0, float(diagonal) / 920.0)
    return (
        np.median(new_error) <= max(2.5 * pixel_scale, np.median(prior_error) + 1.6 * pixel_scale)
        and np.percentile(new_error, 90) <= max(4.5 * pixel_scale, np.percentile(prior_error, 90) + 1.8 * pixel_scale)
    )


def refine_perspective(
    photo: np.ndarray,
    initial: np.ndarray,
    layout_size: tuple[int, int],
    template: RegistrationReference,
    reference_points: np.ndarray,
    observed_points: np.ndarray,
) -> np.ndarray:
    """Return a perspective refinement only when static detail supports it."""
    height, width = template.detail.shape
    to_layout = np.diag([layout_size[0] / width, layout_size[1] / height, 1.0])
    valid = template.mask.astype(bool)
    if np.count_nonzero(valid) < 100:
        return initial
    moving = _aligned_detail(photo, initial, layout_size, template.detail.shape)
    baseline = _correlation(template.detail, moving, valid)
    if baseline >= 0.78:
        return initial

    from_layout = np.linalg.inv(to_layout)
    seed = _search_perspective(photo, layout_size, template, reference_points, observed_points)
    best_transform, best_score = initial, max(0.51, baseline + 0.04)
    for starting in (seed, initial):
        start_detail = _aligned_detail(photo, starting, layout_size, template.detail.shape)
        correction = _optimize(template.detail, start_detail, template.mask)
        candidates = [starting]
        if correction is not None:
            candidates.append(starting @ to_layout @ correction @ from_layout)
        for candidate in candidates:
            if not _preserves_anchors(candidate, initial, reference_points, observed_points, layout_size):
                continue
            detail = _aligned_detail(photo, candidate, layout_size, template.detail.shape)
            score = _correlation(template.detail, detail, valid)
            if score > best_score:
                best_transform, best_score = candidate, score
        if best_score >= 0.79 and best_transform is not initial:
            break
    return best_transform
