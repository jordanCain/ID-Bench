"""Build a local OCR layout model from the fixed development originals and boxes."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_extractions import FIELD_CODES, STATES
from extract_ocr import _read_card_list
from ocr_layout import _sift
from ocr_registration import image_detail


LAYOUT_WIDTH = 1440


def _annotation_boxes(annotation):
    return {
        name: tuple(data["bbox"])
        for name, data in annotation.items()
        if isinstance(data, dict) and isinstance(data.get("bbox"), list) and len(data["bbox"]) == 4
    }


def _region(name, boxes, width, height, scale):
    coordinates = np.array([sample[name] for sample in boxes if name in sample])
    x1, y1 = coordinates[:, :2].min(axis=0)
    x2, y2 = coordinates[:, 2:].max(axis=0)
    if name in {"list_1", "list_2", "list_8f", "list_8s", "list_8fs", "list_8s1"}:
        # Accommodate longer names and street lines while retaining the baseline.
        x2 += round((x2 - x1) * 0.38)
    else:
        x2 += max(2, round((x2 - x1) * 0.09))
    margin_x = max(2, round(width * 0.003))
    margin_y = max(1, round(height * 0.003))
    return [
        max(0, round((x1 - margin_x) * scale)),
        max(0, round((y1 - margin_y) * scale)),
        min(round(width * scale), round(x2 * scale)),
        min(round(height * scale), round((y2 + margin_y) * scale)),
    ]


def _static_features(first, second, masks):
    detector = _sift()
    first_points, first_features = detector.detectAndCompute(first, masks[0])
    second_points, second_features = detector.detectAndCompute(second, masks[1])
    if first_features is None or second_features is None:
        raise ValueError("Both references must have static image features")
    matches = cv2.BFMatcher().knnMatch(first_features, second_features, k=2)
    keep = [
        a.queryIdx for a, b in matches if a.distance < 0.79 * b.distance
        and np.linalg.norm(np.subtract(first_points[a.queryIdx].pt, second_points[a.trainIdx].pt)) < 5
    ]
    return np.float32([first_points[index].pt for index in keep]), first_features[keep]


def _license_pattern(cards):
    styles = {
        "".join("#" if char.isdigit() else "@" if char.isalpha() else char for char in value.strip())
        for card in cards if (value := card.get("list_4d", {}).get("value"))
    }
    return next(iter(styles)) if len(styles) == 1 else ""


def _registration_reference(references, masks):
    width = 640
    height = round(references[0].shape[0] * width / references[0].shape[1])
    size = width, height
    first, second = [cv2.resize(image, size, interpolation=cv2.INTER_AREA) for image in references]
    mask = cv2.bitwise_and(*(cv2.resize(image, size, interpolation=cv2.INTER_NEAREST) for image in masks))
    border_x, border_y = round(width * 0.047), round(height * 0.06)
    interior = np.zeros_like(mask)
    interior[border_y:-border_y, border_x:-border_x] = 255
    mask &= interior
    different = cv2.GaussianBlur(cv2.absdiff(first, second), (9, 9), 0) > 11
    excluded = cv2.dilate(different.astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
    mask &= ~excluded
    detail = image_detail(first)
    detail[mask == 0] = 0
    return detail, mask


def build(cards: Path, photos: Path, annotations: Path, output: Path) -> None:
    states = defaultdict(list)
    for card in sorted(_read_card_list(cards)):
        state, stem = card.split("/")
        states[state].append(stem)

    all_points, all_features, indexes, layouts = [], [], [], []
    registration_references = {}
    for state, stems in sorted(states.items()):
        if len(stems) != 2:
            raise ValueError(f"Expected two development originals for {state}")
        code = STATES[state]
        path = annotations / code / "meta/detailed_with_fraud_info" / f"{code}_original_annotation.json"
        labels = json.loads(path.read_text())
        examples = [labels[stem + ".png"] for stem in stems]
        boxes = [_annotation_boxes(example) for example in examples]
        images = [cv2.imread(str(photos / state / (stem + ".png")), cv2.IMREAD_GRAYSCALE) for stem in stems]
        if any(image is None for image in images) or images[0].shape != images[1].shape:
            raise ValueError(f"Development originals must share the same layout size for {state}")
        height, width = images[0].shape
        scale = LAYOUT_WIDTH / width
        size = LAYOUT_WIDTH, round(height * scale)
        references, masks = [], []
        for image, sample in zip(images, boxes, strict=True):
            mask = np.full(image.shape, 255, dtype=np.uint8)
            for x1, y1, x2, y2 in sample.values():
                cv2.rectangle(mask, (x1 - 7, y1 - 7), (x2 + 7, y2 + 7), 0, -1)
            references.append(cv2.resize(image, size, interpolation=cv2.INTER_CUBIC))
            masks.append(cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST))
        points, features = _static_features(*references, masks)
        if len(points) < 30:
            raise ValueError(f"Too few static features for {state}: {len(points)}")
        regions = {
            name: _region(name, boxes, width, height, scale)
            for codes in (*FIELD_CODES.values(), ("list_8s1",))
            for name in codes if any(name in sample for sample in boxes)
        }
        detail, mask = _registration_reference(references, masks)
        registration_references[f"detail_{len(layouts)}"] = detail
        registration_references[f"mask_{len(layouts)}"] = mask
        indexes.extend([len(layouts)] * len(points))
        all_points.append(points)
        all_features.append(features)
        layouts.append({"name": state, "size": size, "regions": regions, "license_pattern": _license_pattern(examples)})
        print(f"{state}: {len(points)} stable features, {len(regions)} field regions", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as target:
        np.savez_compressed(
            target, points=np.concatenate(all_points), descriptors=np.concatenate(all_features),
            layout_index=np.array(indexes), metadata=json.dumps(layouts),
            **registration_references,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=Path, default=Path("benchmark_ocr_dev.txt"))
    parser.add_argument("--photos", type=Path, default=Path("samples/photos"))
    parser.add_argument("--annotations-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.cards, args.photos, args.annotations_root, args.output)


if __name__ == "__main__":
    main()
