"""Cache and evaluate OCR experiments on the fixed ID Bench development cards."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import evaluate_extractions as evaluator
import extract_ocr as ocr


def development_images(args, cards):
    if args.originals:
        return [(card + ".png", args.originals / (card + ".png")) for card in sorted(cards)]
    per_card = {card: [] for card in sorted(cards)}
    for path in sorted(args.images.glob("*/*/*/*.jpg")):
        state, background, preset, filename = path.relative_to(args.images).parts
        card = f"{state}/{path.stem}"
        if card in per_card:
            per_card[card].append((f"{state}/{background}/{preset}/{filename}", path))
    if any(len(images) != 30 for images in per_card.values()):
        raise ValueError("Expected 30 mobile variants per development card")
    if not args.quick:
        return [image for images in per_card.values() for image in images]
    sample = []
    for index, images in enumerate(per_card.values()):
        presets = sorted({path.parent.name for _, path in images})
        for offset, preset in enumerate(presets):
            group = [(key, path) for key, path in images if path.parent.name == preset]
            sample.append(group[(index + offset) % len(group)])
    return sample


def expected_fields(cards, keys_root, annotations_root):
    annotations = {}
    expected = {}
    for card in sorted(cards):
        state, stem = card.split("/")
        code = evaluator.STATES[state]
        if state not in annotations:
            path = annotations_root / code / "meta/detailed_with_fraud_info" / f"{code}_original_annotation.json"
            annotations[state] = json.loads(path.read_text())
        key = json.loads((keys_root / (card + ".json")).read_text())
        eligible, _ = evaluator.resolve_visibility(annotations[state][stem + ".png"], state, stem)
        expected[card] = {field: key[field] for field in eligible}
    return expected


def cached_tsv(path, cache, engine, method, psm, data_flags):
    if cache.is_file():
        return gzip.decompress(cache.read_bytes()).decode("utf-8"), None
    start = time.perf_counter()
    prepared = ocr.prepare_ocr_image(path, method) if method != "raw" else None
    source = "stdin" if prepared is not None else str(path.resolve())
    process = subprocess.run(
        [
            engine, source, "stdout", *data_flags, "-l", "eng", "--psm", str(psm),
            "-c", "tessedit_create_tsv=1",
        ],
        input=prepared, capture_output=True, check=True, timeout=30,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_bytes(gzip.compress(process.stdout, mtime=0))
    temporary.replace(cache)
    return process.stdout.decode("utf-8"), time.perf_counter() - start


def cached_layout(path, cache, engine, model, method, psm, data_flags):
    if cache.is_file():
        layout, _, tsv = gzip.decompress(cache.read_bytes()).decode("utf-8").partition("\n")
        return layout, tsv, None
    start = time.perf_counter()
    sheet = model.sheet(path, method=method)
    layout = sheet.layout.name if sheet is not None else ""
    tsv = ""
    if sheet is not None:
        process = subprocess.run(
            [
                engine, "stdin", "stdout", *data_flags, "-l", "eng", "--psm", psm,
                "-c", "tessedit_create_tsv=1",
            ],
            input=sheet.png, capture_output=True, check=True, timeout=30,
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        )
        tsv = process.stdout.decode("utf-8")
        if not tsv.startswith("level\t"):
            raise ValueError(f"Tesseract did not return TSV for {path}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_bytes(gzip.compress(f"{layout}\n{tsv}".encode(), mtime=0))
    temporary.replace(cache)
    return layout, tsv, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("docs/compressed_final_photos_mobile"))
    parser.add_argument("--originals", type=Path)
    parser.add_argument("--cards", type=Path, default=Path("benchmark_ocr_dev.txt"))
    parser.add_argument("--annotations-root", type=Path, required=True)
    parser.add_argument("--keys-root", type=Path, default=Path("samples/answer_keys"))
    parser.add_argument("--cache", type=Path, default=Path("reports/ocr-tuning/cache"))
    parser.add_argument("--tesseract", default="tesseract")
    parser.add_argument("--tessdata-dir", type=Path)
    parser.add_argument("--profile", action="append", required=True, help="Input method and PSM, e.g. center:3")
    parser.add_argument("--secondary-profile", help="A second layout OCR profile to merge by word confidence")
    parser.add_argument("--quick", action="store_true", help="Five balanced mobile variants per development card")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--replay", action="store_true", help="Fail on a cache miss")
    parser.add_argument("--layout-model", type=Path, help="Development-trained OCR layout model")
    args = parser.parse_args()
    cards = ocr._read_card_list(args.cards)
    expected = expected_fields(cards, args.keys_root, args.annotations_root)
    images = development_images(args, cards)
    engine = shutil.which(args.tesseract)
    if engine is None:
        parser.error(f"Tesseract executable not found: {args.tesseract}")
    version = subprocess.check_output([engine, "--version"], text=True).splitlines()[0]
    engine_tag = sha256(version.encode()).hexdigest()[:12]
    data_flags, traineddata = ocr.tessdata_settings(args.tessdata_dir, "eng")
    if traineddata:
        engine_tag += "-" + traineddata["eng"][:12] + "-tsv"
    model = None
    if args.layout_model:
        from ocr_layout import LayoutModel, REGISTRATION_VERSION, sheet_observations

        model = LayoutModel(args.layout_model)
        layouts = {layout.name: layout for layout in model.layouts}
        model_tag = sha256(args.layout_model.read_bytes()).hexdigest()[:12] + f"-r{REGISTRATION_VERSION}"
    print(f"{len(images)} development images, {len(cards)} source cards, {version}", flush=True)

    for profile in args.profile:
        method, psm = profile.split(":")

        def get_layout(relative, path, variant, segmentation):
            if model is None:
                raise ValueError("Layout profiles require --layout-model")
            cache = args.cache / engine_tag / f"{model_tag}-{variant}-{segmentation}" / (relative + ".tsv.gz")
            if args.replay and not cache.is_file():
                raise FileNotFoundError(f"Missing TSV cache: {cache}")
            prep = {"layout": "sheet-gray", "layout-enhanced": "sheet-enhanced"}.get(variant, variant)
            return cached_layout(path, cache, engine, model, prep, segmentation, data_flags)

        def get_text(relative, path, variant, segmentation):
            cache = args.cache / engine_tag / f"{variant}-{segmentation}" / (relative + ".tsv.gz")
            if args.replay and not cache.is_file():
                raise FileNotFoundError(f"Missing TSV cache: {cache}")
            return cached_tsv(path, cache, engine, variant, segmentation, data_flags)

        def score(item):
            relative, path = item
            layout_run = method.startswith(("layout", "line-"))
            state = relative.split("/")[0]
            key = expected[f"{state}/{path.stem}"]
            layout = ""
            if layout_run:
                layout, tsv, elapsed = get_layout(relative, path, method, psm)
                if layout:
                    observations = sheet_observations(tsv, layouts[layout], pages=method.startswith("line-"))
                    regions = {label: text for label, (text, _) in observations.items()}
                    if args.secondary_profile:
                        other_method, other_psm = args.secondary_profile.split(":")
                        other_layout, other_tsv, other_elapsed = get_layout(relative, path, other_method, other_psm)
                        elapsed = elapsed if elapsed is not None else other_elapsed
                        if other_layout == layout:
                            other = sheet_observations(other_tsv, layouts[layout], pages=other_method.startswith("line-"))
                            regions = ocr.select_region_values(observations, other, license_pattern=layouts[layout].license_pattern)
                    record = ocr.record_from_regions(
                        regions, license_pattern=layouts[layout].license_pattern,
                    )
                else:
                    tsv, _ = get_text(relative, path, "center", "11")
                    record = ocr.record_from_tsv(tsv)
            else:
                tsv, elapsed = get_text(relative, path, method, psm)
                record = ocr.record_from_tsv(tsv)
            return (
                Counter(field for field, value in key.items() if evaluator.compare(field, value, record[field])),
                Counter(key.keys()),
                elapsed,
                layout == state,
            )

        correct, eligible = Counter(), Counter()
        perfect, processed, cache_misses, matched = 0, 0, 0, 0
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for successes, fields, elapsed, found_layout in pool.map(score, images):
                processed += 1
                cache_misses += elapsed is not None
                correct.update(successes)
                eligible.update(fields)
                perfect += successes == fields
                matched += found_layout
                if processed % 100 == 0 and processed != len(images) and cache_misses:
                    print(f"{profile}: {processed}/{len(images)}", flush=True)
        found, total = correct.total(), eligible.total()
        breakdown = " ".join(f"{field}={correct[field]}/{total}" for field, total in eligible.items())
        label = f"{profile} + {args.secondary_profile}" if args.secondary_profile else profile
        print(f"{label}: {found}/{total} = {100*found/total:.2f}%, {perfect}/{processed} perfect, "
              f"{cache_misses} OCR calls in {time.perf_counter()-start:.1f}s", flush=True)
        print(f"  {breakdown}", flush=True)
        if method.startswith(("layout", "line-")):
            print(f"  Correct layout {matched}/{processed}", flush=True)


if __name__ == "__main__":
    main()
