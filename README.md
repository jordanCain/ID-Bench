# ID image extraction experiments

This project creates realistic images of sample ID cards, sends those images to an Ollama model for structured text extraction, and can compare the extracted fields with local answer keys.

Explore aggregate results, accuracy breakdowns, and a sample input on the [ID Bench site](https://jordancain.github.io/ID-Bench/).

GitHub Pages publishes the site automatically from `docs/` on `main`.

## Requirements

- Python 3.10 or newer
- Pillow to generate and crop test images
- The Ollama and HTTPX Python packages and a reachable Ollama server for extraction
- Local synthetic card images for generation, plus local answer keys and annotations for scoring

Create and activate a virtual environment from the repository root, then install Pillow.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install Pillow
```

Run `source .venv/bin/activate` again when you open a new terminal for this repository.

Git tracks the six background photos under `sample_backgrounds/` and one [metadata-free synthetic benchmark composite](docs/synthetic-id-example.webp) for the site. Keep dataset archives, source ID images, annotations, answer keys, other generated benchmark images, and reports in the local paths listed in [`.gitignore`](.gitignore).

## 1. Get and prepare the source images

### Reproduce the IDNet benchmark

The benchmark uses 100 original synthetic card images from the 2024 IDNet release. [IDNet paper](https://arxiv.org/abs/2408.01690)

1. Download the state ZIPs from the IDNet release on Zenodo. For a small trial, start with `AZ.zip` and select a few PNGs. The archives are several gigabytes each.

   | Archives | Source |
   | --- | --- |
   | `AZ.zip`, `WI.zip` | [Zenodo part 4](https://zenodo.org/records/13852757) |
   | `CA.zip` | [Zenodo part 1](https://zenodo.org/records/13854897) |
   | `DC.zip`, `UT.zip` | [Zenodo part 8](https://zenodo.org/records/13852274) |
   | `NC.zip`, `NV.zip` | [Zenodo part 6](https://zenodo.org/records/13855175) |
   | `PA.zip` | [Zenodo part 5](https://zenodo.org/records/13855052) |
   | `SD.zip` | [Zenodo part 3](https://zenodo.org/records/13852734) |
   | `WV.zip` | [Zenodo part 7](https://zenodo.org/records/13854938) |

2. Save the ZIPs under `samples/downloads/`. Extract the original PNGs from each archive's `positive/` folder under `samples/idnet/<CODE>/positive/`. For example, Arizona should end up at `samples/idnet/AZ/positive/`. If you plan to score results, keep the matching `meta/detailed_with_fraud_info/<CODE>_original_annotation.json` under the same state directory.
3. From the repository root, run the command below to copy the exact subset into the folders the generator reads. [`benchmark_sources.txt`](benchmark_sources.txt) lists the destination state, IDNet archive code, and source filename for each card. For a small trial, manually copy a few PNGs from `samples/idnet/AZ/positive/` to `samples/photos/arizona/`.

   ```bash
   (
     set -e
     idnet_root=samples/idnet
     while read -r state code filename; do
       mkdir -p "samples/photos/$state"
       cp "$idnet_root/$code/positive/$filename" "samples/photos/$state/$filename"
     done < benchmark_sources.txt
   )
   ```

### Use MIDV-2020 for a separate test set

Use the university's access form, accept the dataset terms, and follow the SFTP instructions from the maintainers. Use the flat mock document templates, and copy your chosen files into a clean `samples/photos/<document_type>/` folder for each document type. The same generator can render those templates on the repository backgrounds. The optional scoring step below expects IDNet's state and annotation layout. [Official MIDV-2020 access page](https://l3i-share.univ-lr.fr/MIDV2020/midv2020.html)

## 2. Generate composite test images

Run the generator from the repository root.

```bash
python3 overlap.py
```

The script prepares each card, places it on each background, and writes `compressed_final_photos/<state-or-document-type>/<background>/<preset>/<source-stem>.jpg`. It applies state- and background-specific image adjustments as configured in `overlap.py`.

The default presets are `flat`, `rotate_ccw`, `rotate_cw`, `tilt_left`, and `tilt_top`. They provide unrotated, rotated, and perspective-skewed views. The 100 cards, six backgrounds, and five presets produce 3,000 JPEGs, with a target of approximately 1 MB per image. Start with a fresh local workspace for an exact rebuild, since the generator processes every card under `samples/photos/` and can leave output from earlier runs in place.

## 3. Make mobile-framed images (optional)

To create centered camera-style crops of the composites, run:

```bash
python3 crop_for_mobile.py \
  --input-dir compressed_final_photos \
  --output-dir compressed_final_photos_mobile
```

The default crop is 4:3 for landscape images and 3:4 for portrait images. The state, background, and preset folder structure is preserved. Existing output files are skipped; add `--overwrite` to replace them.

## 4. Extract fields with Ollama

With the virtual environment active, install the Python client and its HTTP dependency with `python -m pip install ollama httpx`.

Start Ollama and run `ollama pull gemma4:12b` if you haven't downloaded the example model. The script connects to `http://127.0.0.1:11434` by default. Set `OLLAMA_HOST` for a different server or pass `--ollama-host` to override it for one run.

For example, process the mobile-framed images:

```bash
python3 extractText.py \
  --input-dir compressed_final_photos_mobile \
  --output-dir output_json_mobile \
  --model gemma4:12b \
  --workers 1 \
  --num-ctx 4096
```

The script sends each image to Ollama and requests a JSON object with 15 fields: name, address, birthday, gender, ethnicity, class, issue date, expiration date, height, weight, eye color, hair color, donor status, veteran status, and license number. Text fields should be empty when not visible; donor and veteran fields are booleans.

Each result is saved as JSON under the same relative path as its source image, with a `.json` extension. Existing result files are skipped, so a run can resume after interruption. Use a new output directory when you want to keep separate runs. You can narrow a run with repeatable filters, for example:

```bash
python3 extractText.py \
  --input-dir compressed_final_photos_mobile \
  --output-dir output_json_mobile_arizona_counter \
  --model gemma4:12b \
  --state arizona \
  --background counter \
  --preset flat
```

The worker count, timeout, retry count, model, and thinking options can also be set on the command line. Start with one worker and increase it only after checking how the Ollama host handles concurrent requests.

### Crop each card before model extraction

Install `opencv-python-headless` and enable `--crop-card` to detect the card outline, extract a padded rectangle in the photo's original orientation, and send that crop directly to the model. If the runner finds no usable outline, it sends the original photo. Logs include the crop outcome, preprocessing time, and model request time.

```bash
python3 -m pip install opencv-python-headless

python3 extractText.py \
  --input-dir compressed_final_photos_mobile \
  --output-dir output_json_mobile_card_crop \
  --model gemma4:12b \
  --crop-card
```

Use a separate output directory for each input mode so resumed runs use the same preprocessing. The evaluator can score both runs against the same original image directory.

## 5. Evaluate an extraction run (optional)

`evaluate_extractions.py` compares a result folder with local answer keys and the original IDNet annotations. Supply one reviewed JSON answer key per card at `samples/answer_keys/<state>/<source-stem>.json`, using the field names and types from [`OUTPUT_SCHEMA`](extractText.py). Keep the original filename stem so the evaluator can match each result to its source PNG and key.

```bash
python3 evaluate_extractions.py \
  --images compressed_final_photos_mobile \
  --results output_json_mobile \
  --keys-root samples/answer_keys \
  --annotations-root samples/idnet \
  --report reports/extraction_accuracy.html \
  --label 'Mobile extraction run'
```

If you extracted the dataset elsewhere, point `--annotations-root` at the directory containing the state-code folders. The report includes field, whole-record, and weighted accuracy, extraction coverage, and data-quality issues. See [`evaluate_extractions.py`](evaluate_extractions.py) for the field visibility rules and scoring weights. Git ignores reports and extraction outputs.

## 6. Compare extraction runs

To generate a paired report for two result folders using the same images, answer keys, annotations, and scoring rules, run:

```bash
python3 util/compare_extraction_runs.py \
  --images compressed_final_photos_mobile \
  --e2b-results output_json_mobile_e2b_mlx \
  --twelveb-results output_json_mobile_mlx_workers2_ctx4096 \
  --keys-root samples/answer_keys \
  --annotations-root samples/idnet \
  --report reports/gemma4/comparisons/e2b_vs_12b.html \
  --e2b-label 'Gemma 4 E2B MLX' \
  --twelveb-label 'Gemma 4 12B MLX'
```

The comparison report summarizes paired field, whole-record, and weighted accuracy, field wins, and results by state, background, and preset. It also lets you inspect both extracted values for each photo.

To compare the E4B, E2B, and 12B runs together, use:

```bash
python3 util/compare_three_extraction_runs.py \
  --images compressed_final_photos_mobile \
  --e4b-results output_json_mobile_e4b_mlx \
  --e2b-results output_json_mobile_gemma4_e2b_mlx_2026-09-30 \
  --twelveb-results output_json_mobile_mlx_workers2_ctx4096 \
  --keys-root samples/answer_keys \
  --annotations-root samples/idnet \
  --report reports/gemma4/comparisons/e4b_e2b_12b.html \
  --e4b-label 'Gemma 4 E4B MLX' \
  --e2b-label 'Gemma 4 E2B MLX' \
  --twelveb-label 'Gemma 4 12B MLX'
```

The three-run report uses one shared set of images, answer keys, annotations, and scoring rules. It compares each run's coverage, field and weighted accuracy, perfect records, pairwise field wins, and results by state, background, and preset. It also supports photo-level inspection across all three runs.

## Project files

- `overlap.py` — creates composite images from card photos and backgrounds.
- `crop_for_mobile.py` — center-crops composites for mobile camera framing.
- `extractText.py` — sends images to Ollama and saves structured JSON results.
- `evaluate_extractions.py` — compares results with answer keys and writes an HTML report.
- `util/compare_extraction_runs.py` — compares two result folders on the same images and scoring inputs.
- `util/compare_three_extraction_runs.py` — compares the E4B, E2B, and 12B result folders in one report.
- `extraction_run_logs/summaries/` — notes summarizing prior extraction runs.
- `tests/` — automated tests for image generation, cropping, extraction, and evaluation.

The scripts print progress and per-image failures in the terminal. Keep card photos, answer keys, generated composites, extraction JSON, and reports in local storage; do not commit identity data to the repository.
