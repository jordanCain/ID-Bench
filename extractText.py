from __future__ import annotations

import argparse
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import ollama
import httpx

from extraction_io import (
    OUTPUT_SCHEMA,
    SUPPORTED_IMAGE_EXTENSIONS as SUPPORTED_IMAGE_EXTENSIONS,
    ExtractionSummary,
    _check_output_collisions,
    _find_images,
    _matches_filters,
    _normalized_selection,
    _validate_record,
    _write_json,
)


LOGGER = logging.getLogger(__name__)
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_INPUT_DIR = Path("compressed_final_photos")
DEFAULT_OUTPUT_DIR = Path("output_json_no_thinking")
DEFAULT_MODEL_NAME = "gemma4:12b"
DEFAULT_KEEP_ALIVE = "30m"
DEFAULT_REQUEST_TIMEOUT = 30.0
DEFAULT_REQUEST_RETRIES = 1

DEFAULT_PROMPT = (
    "Extract the requested fields from this image. Use an empty string for text "
    "that is not visible, and false for boolean fields that are not indicated."
)


def _response_content(response: Any) -> str:
    if isinstance(response, Mapping):
        message = response.get("message")
        if isinstance(message, Mapping) and isinstance(message.get("content"), str):
            return message["content"]
    else:
        message = getattr(response, "message", None)
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content
    raise ValueError("Ollama returned a response without text content")


def _response_value(response: Any, name: str) -> Any:
    """Read an Ollama response field from either a model or plain mapping."""
    if isinstance(response, Mapping):
        return response.get(name)
    return getattr(response, name, None)


def _message_value(response: Any, name: str) -> Any:
    message = _response_value(response, "message")
    if isinstance(message, Mapping):
        return message.get(name)
    return getattr(message, name, None)


def _duration_seconds(value: Any) -> float | None:
    if isinstance(value, (int, float)) and value >= 0:
        return value / 1_000_000_000
    return None


def _log_response_metrics(
    image_path: Path,
    response: Any,
    wall_seconds: float,
    input_bytes: int | None = None,
) -> None:
    """Log Ollama timing/token metrics without assuming a specific response type."""
    total = _duration_seconds(_response_value(response, "total_duration"))
    load = _duration_seconds(_response_value(response, "load_duration"))
    prompt = _duration_seconds(_response_value(response, "prompt_eval_duration"))
    evaluation = _duration_seconds(_response_value(response, "eval_duration"))
    prompt_tokens = _response_value(response, "prompt_eval_count")
    output_tokens = _response_value(response, "eval_count")
    thinking = _message_value(response, "thinking")

    output_rate = None
    if isinstance(output_tokens, (int, float)) and evaluation and evaluation > 0:
        output_rate = output_tokens / evaluation

    LOGGER.info(
        "Ollama metrics for %s: wall=%.2fs api_total=%s load=%s "
        "prompt=%s (%s tokens) eval=%s (%s tokens%s)%s input_bytes=%d",
        image_path,
        wall_seconds,
        f"{total:.2f}s" if total is not None else "n/a",
        f"{load:.2f}s" if load is not None else "n/a",
        f"{prompt:.2f}s" if prompt is not None else "n/a",
        prompt_tokens if prompt_tokens is not None else "n/a",
        f"{evaluation:.2f}s" if evaluation is not None else "n/a",
        output_tokens if output_tokens is not None else "n/a",
        f", {output_rate:.2f} tok/s" if output_rate is not None else "",
        f", thinking_chars={len(thinking)}" if isinstance(thinking, str) and thinking else "",
        input_bytes if input_bytes is not None else image_path.stat().st_size,
    )
    if isinstance(thinking, str) and thinking:
        LOGGER.info(
            "Thinking trace for %s [BEGIN]\n%s\nThinking trace for %s [END]",
            image_path,
            thinking,
            image_path,
        )


def _configure_image_input(output_dir: Path, *, crop_version: str | None) -> None:
    manifest = output_dir / ".image-input"
    settings = {"mode": "original"}
    if crop_version == "v0":
        # The published v0 runs used this marker before the cropper was named v0.
        settings = {"mode": "card-crop-v1"}
    elif crop_version == "v1":
        settings = {"mode": "card-crop", "version": "v1"}
    if not manifest.exists():
        if crop_version and any(output_dir.rglob("*.json")) and not manifest.exists():
            raise ValueError("Use a new output directory when enabling card cropping.")
        try:
            _write_json(manifest, settings, replace=False)
        except FileExistsError:
            pass  # Another extraction may have initialized the directory.
    if json.loads(manifest.read_text(encoding="utf-8")) != settings:
        raise ValueError("This output directory uses a different image input mode. Choose a new directory.")


def extract_text_from_images(
    input_dir: str | Path,
    output_dir: str | Path,
    prompt: str = DEFAULT_PROMPT,
    model_name: str = DEFAULT_MODEL_NAME,
    chat_client: Callable[..., Any] | None = None,
    recursive: bool = True,
    ollama_host: str | None = None,
    think: bool | str | None = False,
    keep_alive: str | float | None = DEFAULT_KEEP_ALIVE,
    num_predict: int | None = None,
    num_ctx: int | None = None,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    request_retries: int = DEFAULT_REQUEST_RETRIES,
    states: Sequence[str] | None = None,
    backgrounds: Sequence[str] | None = None,
    presets: Sequence[str] | None = None,
    workers: int = 1,
    crop_card: bool = False,
    crop_version: str | None = None,
) -> ExtractionSummary:
    """Extract records while mirroring the input directory structure.

    A nested input such as ``state/background/preset/card.jpg`` is written to
    ``output_dir/state/background/preset/card.json``.  Directly contained
    images continue to produce flat JSON files for compatibility. When no
    ``chat_client`` is supplied, a client is created for ``ollama_host``;
    ``None`` delegates to the Ollama client's ``OLLAMA_HOST`` environment
    variable (and its default local endpoint). ``think=False`` is the default
    for extraction because only the structured record is retained. Filters
    select components of generated paths and may contain multiple values.
    ``num_ctx`` overrides the Ollama context window per request. ``request_timeout``
    controls the Ollama HTTP timeout in seconds, and ``request_retries`` controls
    how many times a timed-out request is retried. ``workers`` controls concurrent
    image requests; one is the conservative default and higher values should be
    benchmarked against the Ollama host. Use ``crop_version`` to select ``v0``
    or ``v1`` cropping before each request. ``crop_card=True`` selects v0
    when no version is supplied.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    if not input_path.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_path}")
    if num_predict is not None and num_predict <= 0:
        raise ValueError("num_predict must be greater than zero")
    if num_ctx is not None and num_ctx <= 0:
        raise ValueError("num_ctx must be greater than zero")
    if request_timeout <= 0:
        raise ValueError("request_timeout must be greater than zero")
    if request_retries < 0:
        raise ValueError("request_retries must be zero or greater")
    if workers <= 0:
        raise ValueError("workers must be greater than zero")
    if crop_version not in (None, "v0", "v1"):
        raise ValueError("Crop version must be v0 or v1.")
    crop_version = crop_version or ("v0" if crop_card else None)
    prepare_crop = None
    if crop_version:
        try:
            from ocr_preprocess import crop_card as prepare_crop
        except ImportError as error:
            raise ValueError("Install opencv-python-headless to use card cropping.") from error
        if crop_version == "v1":
            prepare_crop = partial(prepare_crop, use_v1=True)
    _configure_image_input(output_path, crop_version=crop_version)

    selected_states = _normalized_selection(states, "state")
    selected_backgrounds = _normalized_selection(backgrounds, "background")
    selected_presets = _normalized_selection(presets, "preset")
    discovered_paths = _find_images(input_path, recursive=recursive)
    image_paths = [
        path
        for path in discovered_paths
        if _matches_filters(
            path,
            input_path,
            states=selected_states,
            backgrounds=selected_backgrounds,
            presets=selected_presets,
        )
    ]
    _check_output_collisions(image_paths, input_path)
    summary = ExtractionSummary()
    LOGGER.info(
        "Found %d image(s) under %s (discovered=%d, recursive=%s); model=%s; "
        "think=%s; keep_alive=%s; num_predict=%s; num_ctx=%s; workers=%d; "
        "request_timeout=%.1fs; request_retries=%d; "
        "output=%s; filters="
        "state=%s background=%s preset=%s",
        len(image_paths),
        input_path,
        len(discovered_paths),
        recursive,
        model_name,
        think,
        keep_alive,
        num_predict if num_predict is not None else "default",
        num_ctx if num_ctx is not None else "default",
        workers,
        request_timeout,
        request_retries,
        output_path,
        sorted(selected_states) if selected_states is not None else "all",
        sorted(selected_backgrounds)
        if selected_backgrounds is not None
        else "all",
        sorted(selected_presets) if selected_presets is not None else "all",
    )
    if chat_client is None:
        ollama_client = ollama.Client(
            host=ollama_host,
            timeout=request_timeout,
        )
        chat_client = ollama_client.chat
        LOGGER.info(
            "Using Ollama endpoint %s",
            ollama_host or os.getenv("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST,
        )

    pending_jobs: list[tuple[Path, Path]] = []
    for image_path in image_paths:
        relative_path = image_path.relative_to(input_path)
        json_path = (output_path / relative_path).with_suffix(".json")
        if json_path.exists():
            LOGGER.info("Skipping %s because %s exists", image_path, json_path)
            summary.skipped.append(json_path)
            continue
        pending_jobs.append((image_path, json_path))

    progress_started = time.perf_counter()
    progress_lock = threading.Lock()
    completed_jobs = 0
    successful_jobs = 0

    def record_completion(image_path: Path, *, success: bool) -> None:
        """Log running throughput after each completed request."""
        nonlocal completed_jobs, successful_jobs
        with progress_lock:
            completed_jobs += 1
            if success:
                successful_jobs += 1
            failed_jobs = completed_jobs - successful_jobs
            elapsed = time.perf_counter() - progress_started
            images_per_minute = (
                completed_jobs / elapsed * 60.0 if elapsed > 0 else 0.0
            )
            LOGGER.info(
                "Progress: %d/%d images completed (success=%d failed=%d; "
                "elapsed=%.1fs; %.2f images/min): %s",
                completed_jobs,
                len(pending_jobs),
                successful_jobs,
                failed_jobs,
                elapsed,
                images_per_minute,
                image_path,
            )

    def process_one(job: tuple[Path, Path]) -> tuple[Path, str | None]:
        image_path, json_path = job
        LOGGER.info("Processing %s", image_path)
        started = time.perf_counter()
        try:
            request_image: str | bytes = str(image_path)
            input_bytes = None
            if prepare_crop is not None:
                crop_started = time.perf_counter()
                try:
                    crop = prepare_crop(image_path)
                except (OSError, ValueError) as error:
                    crop = None
                    reason = str(error)
                else:
                    reason = "no usable card outline"
                crop_seconds = time.perf_counter() - crop_started
                if crop is None:
                    LOGGER.info(
                        "Card crop for %s: original in %.3fs (%s)", image_path, crop_seconds, reason,
                    )
                else:
                    request_image = crop.png
                    input_bytes = len(crop.png)
                    LOGGER.info(
                        "Card crop for %s: applied in %.3fs (box=%s source_size=%s) method=%s",
                        image_path, crop_seconds, crop.box, crop.source_size, crop.method,
                    )

            request_kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [request_image],
                    }
                ],
                "format": OUTPUT_SCHEMA,
            }
            if think is not None:
                request_kwargs["think"] = think
            if keep_alive is not None:
                request_kwargs["keep_alive"] = keep_alive
            request_options: dict[str, int] = {}
            if num_predict is not None:
                request_options["num_predict"] = num_predict
            if num_ctx is not None:
                request_options["num_ctx"] = num_ctx
            if request_options:
                request_kwargs["options"] = request_options

            response = None
            model_started = time.perf_counter()
            for attempt in range(request_retries + 1):
                try:
                    response = chat_client(
                        **request_kwargs,
                    )
                    break
                except (httpx.TimeoutException, TimeoutError) as error:
                    if attempt >= request_retries:
                        raise TimeoutError(
                            f"Ollama request timed out after {request_timeout:.1f}s"
                        ) from error
                    LOGGER.warning(
                        "Ollama request timed out for %s after %.1fs; "
                        "retrying (%d/%d)",
                        image_path,
                        request_timeout,
                        attempt + 1,
                        request_retries,
                    )
            wall_seconds = time.perf_counter() - model_started
            _log_response_metrics(image_path, response, wall_seconds, input_bytes)
            record = _validate_record(json.loads(_response_content(response)))
            _write_json(json_path, record)
        except (
            ConnectionError,
            KeyError,
            OSError,
            TypeError,
            ValueError,
            httpx.TimeoutException,
            TimeoutError,
            ollama.RequestError,
            ollama.ResponseError,
        ) as error:
            LOGGER.error(
                "Failed to process %s after %.2fs: %s",
                image_path,
                time.perf_counter() - started,
                error,
            )
            record_completion(image_path, success=False)
            return image_path, str(error)

        LOGGER.info("Created %s", json_path)
        record_completion(image_path, success=True)
        return json_path, None

    if workers == 1 or len(pending_jobs) <= 1:
        job_results = [process_one(job) for job in pending_jobs]
    else:
        with ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="extract",
        ) as executor:
            # map preserves input order while the requests execute concurrently.
            job_results = list(executor.map(process_one, pending_jobs))

    for (image_path, _), (result_path, error) in zip(
        pending_jobs,
        job_results,
        strict=True,
    ):
        if error is None:
            summary.processed.append(result_path)
        else:
            summary.failures[image_path] = error

    if pending_jobs:
        elapsed = time.perf_counter() - progress_started
        images_per_minute = (
            len(pending_jobs) / elapsed * 60.0 if elapsed > 0 else 0.0
        )
        LOGGER.info(
            "Extraction throughput: %d images completed in %.1fs (%.2f images/min; "
            "%d succeeded, %d failed)",
            len(pending_jobs),
            elapsed,
            images_per_minute,
            len(summary.processed),
            len(summary.failures),
        )

    return summary


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract structured records from generated images with Ollama."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Generated image root (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"JSON output root (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--model",
        dest="model_name",
        default=DEFAULT_MODEL_NAME,
        help=f"Ollama model name (default: {DEFAULT_MODEL_NAME})",
    )
    cropping = parser.add_mutually_exclusive_group()
    cropping.add_argument(
        "--crop-card",
        dest="crop_version",
        action="store_const",
        const="v0",
        help="Use the v0 grayscale contour crop before sending each image to Ollama",
    )
    cropping.add_argument(
        "--crop-card-v1",
        dest="crop_version",
        action="store_const",
        const="v1",
        help="Use the v1 color contour and border line crop before sending each image to Ollama",
    )
    parser.add_argument(
        "--ollama-host",
        default=os.getenv("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST,
        help=f"Ollama server URL (default: {DEFAULT_OLLAMA_HOST}, or set OLLAMA_HOST)",
    )
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument(
        "--think",
        dest="think",
        action="store_true",
        help="Enable model thinking (disabled by default)",
    )
    thinking.add_argument(
        "--no-think",
        dest="think",
        action="store_false",
        help="Disable model thinking",
    )
    parser.set_defaults(think=False)
    parser.add_argument(
        "--keep-alive",
        default=DEFAULT_KEEP_ALIVE,
        help=f"Keep the model loaded between requests (default: {DEFAULT_KEEP_ALIVE})",
    )
    parser.add_argument(
        "--num-predict",
        type=int,
        default=None,
        help="Optional maximum number of generated tokens per image",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=None,
        help="Optional per-request context window size (for example: 4096)",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT,
        help=(
            "Ollama request timeout in seconds (default: "
            f"{DEFAULT_REQUEST_TIMEOUT:g})"
        ),
    )
    parser.add_argument(
        "--request-retries",
        type=int,
        default=DEFAULT_REQUEST_RETRIES,
        help=(
            "Number of retries after a request timeout (default: "
            f"{DEFAULT_REQUEST_RETRIES})"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Concurrent image requests (default: 1; benchmark against the "
            "Ollama host before increasing)"
        ),
    )
    parser.add_argument(
        "--state",
        dest="states",
        action="append",
        help="Only process this state/set; repeat to select multiple states",
    )
    parser.add_argument(
        "--background",
        dest="backgrounds",
        action="append",
        help="Only process this background; repeat for multiple backgrounds",
    )
    parser.add_argument(
        "--preset",
        dest="presets",
        action="append",
        help="Only process this preset; repeat for multiple presets",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _build_argument_parser().parse_args(argv)
    summary = extract_text_from_images(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        ollama_host=args.ollama_host,
        think=args.think,
        keep_alive=args.keep_alive,
        num_predict=args.num_predict,
        num_ctx=args.num_ctx,
        request_timeout=args.request_timeout,
        request_retries=args.request_retries,
        workers=args.workers,
        states=args.states,
        backgrounds=args.backgrounds,
        presets=args.presets,
        crop_version=args.crop_version,
    )
    LOGGER.info(
        "Processed %d, skipped %d, failed %d",
        len(summary.processed),
        len(summary.skipped),
        len(summary.failures),
    )
    return 1 if summary.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
