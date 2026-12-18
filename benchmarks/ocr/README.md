# Reproduce the Tesseract benchmark

The OCR pipeline learns field windows, license-number formats, and static visual features from 20 development cards across ten layouts. At inference it identifies the layout, aligns the card, and uses two Tesseract passes per field. The perspective-refined revision uses additional static image detail to align photos when the initial landmarks cluster in one part of the card.

## Splits and published scores

- The [development split](../../benchmark_ocr_dev.txt) contains two cards per layout and all 600 mobile variants. Layout construction uses the original images and their IDNet annotations.
- The [evaluation split](holdout-cards.txt) contains the remaining 80 source cards and all 2,400 mobile variants. Both revisions used the same scoring rule 1.0 and reviewed answer keys.
- The original evaluation was held out. Its results informed the later perspective refinement, and the refined score is a retrospective rerun. A [separate diagnostic validation](validation-manifest.json) used 384 images from 16 additional cards, including stronger tilts. Field accuracy on those diagnostic images rose from 67.85% to 92.19%.

| Revision | Field accuracy | Weighted accuracy | Perfect records |
| --- | ---: | ---: | ---: |
| Original held-out evaluation, registration v3 | 24,848 / 26,880 (92.44%) | 42,478 / 46,080 (92.18%) | 1,404 / 2,400 (58.50%) |
| Perspective-refined rerun, registration v4 | 25,618 / 26,880 (95.31%) | 43,676 / 46,080 (94.78%) | 1,485 / 2,400 (61.88%) |

## Rebuild the exact artifacts

Run the commands from the repository root. Use the [IDNet benchmark setup](../../README.md#reproduce-the-idnet-benchmark) to prepare `samples/photos`, `samples/idnet`, and the rendered images. The scored mobile images used `crop_for_mobile.py` with `--edge-crop-percent 5` and the default 4:3 camera framing. Scoring also requires the local reviewed answer keys in `samples/answer_keys`.

The verified artifact rebuild used Python 3.14.8, OpenCV 5.1.0, NumPy 2.5.5, and Pillow 13.0.0. Both scored runs used Tesseract 5.5.5 with the [pinned upstream English model](https://github.com/tesseract-ocr/tessdata_best/blob/9ddc24e750eec0994223a9edc3fcb434a2244f3b/eng.traineddata).

```bash
python3 -m pip install opencv-python-headless==5.1.0.95 numpy==2.5.5 Pillow==13.0.0
mkdir -p reports/ocr-artifacts/{registration-v3,registration-v4,tessdata-best}
curl --fail --location \
  https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/9ddc24e750eec0994223a9edc3fcb434a2244f3b/eng.traineddata \
  --output reports/ocr-artifacts/tessdata-best/eng.traineddata

python3 -m util.build_ocr_layouts \
  --cards benchmark_ocr_dev.txt \
  --annotations-root samples/idnet \
  --output reports/ocr-artifacts/registration-v4/layout.npz

python3 - <<'PY'
import numpy as np

root = 'reports/ocr-artifacts'
# Registration v3 uses the shared feature and field arrays.
with np.load(f'{root}/registration-v4/layout.npz', allow_pickle=False) as model:
    keys = ('points', 'descriptors', 'layout_index', 'metadata')
    np.savez_compressed(
        f'{root}/registration-v3/layout.npz', **{key: model[key] for key in keys},
    )
PY

shasum -a 256 -c benchmarks/ocr/artifacts.sha256
shasum -a 256 -c benchmarks/ocr/sources.sha256
```

The ignored `reports/ocr-artifacts/` directory is the local archive for both layout models and the English language file. The SHA-256 manifests identify the exact scored artifacts and sources. Keep images, annotations, answer keys, per-image extractions, and evaluator reports in local storage.

## Run and score both revisions

Stage the evaluation split so extraction and scoring discover the same 2,400 files. Set `ocr_images` to the mobile image directory produced on your machine.

```bash
ocr_images=compressed_final_photos_mobile
python3 - "$ocr_images" <<'PY'
import sys
from pathlib import Path

source = Path(sys.argv[1]).resolve(strict=True)
target = Path('reports/ocr-reproduction/holdout-images')
cards = Path('benchmarks/ocr/holdout-cards.txt').read_text().splitlines()
for card in cards:
    state, stem = card.split('/')
    photos = sorted((source / state).glob(f'*/*/{stem}.jpg'))
    if len(photos) != 30:
        raise SystemExit(f'Expected 30 mobile variants for {card}, found {len(photos)}')
    for photo in photos:
        link = target / photo.relative_to(source)
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(photo)
        elif link.resolve() != photo.resolve():
            raise SystemExit(f'Conflicting staged image {link}')
if len(list(target.rglob('*.jpg'))) != 2400:
    raise SystemExit('Expected exactly 2,400 staged evaluation images')
PY

mkdir -p reports/ocr-reproduction/frozen-source
cp extract_ocr.py extraction_io.py benchmarks/ocr/frozen/ocr_layout.py \
  reports/ocr-reproduction/frozen-source/

for registration in v3 v4; do
  ocr_runner=extract_ocr.py
  if [ "$registration" = v3 ]; then
    ocr_runner=reports/ocr-reproduction/frozen-source/extract_ocr.py
  fi
  output="reports/ocr-reproduction/registration-$registration"
  python3 "$ocr_runner" \
    --input-dir reports/ocr-reproduction/holdout-images \
    --output-dir "$output/results" \
    --layout-model "reports/ocr-artifacts/registration-$registration/layout.npz" \
    --tessdata-dir reports/ocr-artifacts/tessdata-best \
    --language eng --psm 11 --layout-psm 7 \
    --layout-primary line-otsu --layout-secondary line-gray \
    --timeout 30 --workers 10 || exit 1
  python3 evaluate_extractions.py \
    --images reports/ocr-reproduction/holdout-images \
    --results "$output/results" \
    --keys-root samples/answer_keys --annotations-root samples/idnet \
    --report "$output/accuracy.html" \
    --label "Tesseract registration $registration" || exit 1
done
```

The runner writes the engine version, model hashes, and preprocessing settings to `.ocr-run` in each results directory. Each revision resumes from its own compatible results directory.
