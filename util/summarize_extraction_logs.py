#!/usr/bin/env python3
"""Stream root-level extraction logs into a compact Markdown run report."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "EXTRACTION_RUN_LOGS.md"

PATTERNS = {
    "header": re.compile(r"^INFO: Found (\d+) image\(s\) under (.*?); (.*)$"),
    "progress": re.compile(r"^INFO: Progress: (\d+)/(\d+) images completed \(success=(\d+) failed=(\d+); elapsed=([\d.]+)s; ([\d.]+) images/min\): (.*)$"),
    "processed": re.compile(r"^INFO: Processed (\d+), skipped (\d+), failed (\d+)$"),
    "throughput": re.compile(r"^INFO: Extraction throughput: (\d+) images completed in ([\d.]+)s \(([\d.]+) images/min; (\d+) succeeded, (\d+) failed\)$"),
    "metric": re.compile(r"^INFO: Ollama metrics for (.*?): wall=([\d.]+)s api_total=([\d.]+)s load=([\d.]+)s prompt=([\d.]+)s \((\d+) tokens\) eval=([\d.]+)s \((\d+) tokens, ([\d.]+) tok/s\) input_bytes=(\d+)$"),
    "failed": re.compile(r"^ERROR: Failed to process .*? after [\d.]+s: (.*)$"),
    "warning_retry": re.compile(r"^WARNING: (.*?); retrying \((\d+/\d+)\)$"),
    "request": re.compile(r'^INFO: HTTP Request: POST .* "HTTP/\d(?:\.\d)? (\d{3}) '),
}


def avg(values):
    return statistics.mean(values) if values else None


def fmt(value, digits=2):
    return "n/a" if value is None else f"{value:.{digits}f}"


def scan(path):
    data = {
        "path": path,
        "lines": 0,
        "header": None,
        "header_count": 0,
        "endpoint": None,
        "summary": None,
        "throughput": None,
        "progress_count": 0,
        "progress_by_total": defaultdict(lambda: {"count": 0, "max": 0, "last": None}),
        "last_progress": None,
        "created": 0,
        "skipped": 0,
        "processing": 0,
        "errors": Counter(),
        "warnings": Counter(),
        "retry_paths": set(),
        "http": Counter(),
        "wall": [],
        "tok_s": [],
        "input_bytes": [],
        "last_line": "",
        "first_processing": None,
        "last_processing": None,
    }
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line = line.rstrip("\r\n")
            data["lines"] += 1
            data["last_line"] = line
            if data["header"] is None:
                match = PATTERNS["header"].match(line)
                if match:
                    data["header"] = match.groups()
            if PATTERNS["header"].match(line):
                data["header_count"] += 1
            if line.startswith("INFO: Using Ollama endpoint "):
                data["endpoint"] = line.partition("endpoint ")[2]
            if line.startswith("INFO: Processing "):
                image = line.partition("Processing ")[2]
                data["processing"] += 1
                data["first_processing"] = data["first_processing"] or image
                data["last_processing"] = image
            if line.startswith("INFO: Created "):
                data["created"] += 1
            if line.startswith("INFO: Skipping "):
                data["skipped"] += 1
            match = PATTERNS["processed"].match(line)
            if match:
                data["summary"] = tuple(map(int, match.groups()))
            match = PATTERNS["throughput"].match(line)
            if match:
                data["throughput"] = match.groups()
            match = PATTERNS["progress"].match(line)
            if match:
                done, total, success, failed, elapsed, rate, image = match.groups()
                event = {"done": int(done), "total": int(total), "success": int(success),
                         "failed": int(failed), "elapsed": float(elapsed), "rate": float(rate), "image": image}
                bucket = data["progress_by_total"][int(total)]
                bucket["count"] += 1
                bucket["max"] = max(bucket["max"], int(done))
                bucket["last"] = event
                data["last_progress"] = event
                data["progress_count"] += 1
            match = PATTERNS["metric"].match(line)
            if match:
                fields = match.groups()
                data["wall"].append(float(fields[1]))
                data["tok_s"].append(float(fields[8]))
                data["input_bytes"].append(int(fields[9]))
            match = PATTERNS["failed"].match(line)
            if match:
                data["errors"][match.group(1)] += 1
            match = PATTERNS["warning_retry"].match(line)
            if match:
                warning = match.group(1)
                data["warnings"]["Ollama request timeout; retry scheduled"] += 1
                path_match = re.search(r" for (.*?) after [\d.]+s$", warning)
                if path_match:
                    data["retry_paths"].add(path_match.group(1))
            match = PATTERNS["request"].search(line)
            if match:
                data["http"][match.group(1)] += 1
    data["progress_by_total"] = dict(sorted(data["progress_by_total"].items()))
    return data


def assessment(d):
    if d["summary"]:
        done, skipped, failed = d["summary"]
        label = "Terminal summary present"
        if d["errors"]:
            label += "; request/task errors also recorded"
        return label
    if d["throughput"]:
        return "Throughput summary present; no final processed counters"
    if d["last_line"].startswith("INFO: Processing "):
        return "Partial capture; ends as an image starts processing"
    return "No terminal completion summary found"


def render(d):
    name = d["path"].name
    header = d["header"]
    lines = [f"### `{name}`", ""]
    if header:
        discovered, root, config = header
        lines += [f"- **Discovery:** {discovered} image(s) selected beneath `{root}`.", f"- **Run configuration:** {config}."]
    else:
        lines += ["- **Run configuration:** no standard run header was parsed."]
    lines += [f"- **Capture:** {d['lines']:,} log lines; {d['header_count']} run header(s); modified {datetime.fromtimestamp(d['path'].stat().st_mtime).astimezone().strftime('%Y-%m-%d %H:%M %Z')}.",
              f"- **Completion assessment:** {assessment(d)}.",
              f"- **Event counts:** {d['processing']:,} processing-start records; {d['created']:,} output-created records; {d['skipped']:,} skip records; {d['progress_count']:,} progress records."]
    if d["summary"]:
        done, skipped, failed = d["summary"]
        lines.append(f"- **Final counters:** {done:,} processed, {skipped:,} skipped, {failed:,} failed.")
    if d["throughput"]:
        images, seconds, rate, succeeded, failed = d["throughput"]
        lines.append(f"- **Throughput summary:** {images} images in {float(seconds):.1f}s ({rate} images/min); {succeeded} succeeded, {failed} failed.")
    if d["progress_by_total"]:
        series = []
        for total, bucket in d["progress_by_total"].items():
            event = bucket["last"]
            series.append(f"{bucket['count']:,} updates with denominator {total:,} (highest {bucket['max']:,}; last {event['done']:,}/{total:,}, {event['rate']:.2f} images/min)")
        lines.append("- **Progress series:** " + "; ".join(series) + ".")
    if d["wall"]:
        lines.append(f"- **Per-image metrics:** {len(d['wall']):,} metric records; wall time mean {fmt(avg(d['wall']))}s (min {min(d['wall']):.2f}s, max {max(d['wall']):.2f}s); mean decode rate {fmt(avg(d['tok_s']))} tokens/s; mean input size {fmt(avg(d['input_bytes']), 0)} bytes.")
    if d["http"]:
        lines.append("- **HTTP responses:** " + ", ".join(f"{code}: {count:,}" for code, count in sorted(d["http"].items())) + ".")
    if d["errors"]:
        lines.append("- **Errors:** " + "; ".join(f"{count}× {message}" for message, count in d["errors"].most_common()) + ".")
    if d["warnings"]:
        lines.append("- **Retry warnings:** " + "; ".join(f"{count}× {message}" for message, count in d["warnings"].most_common()) + (f" across {len(d['retry_paths'])} distinct image paths." if d["retry_paths"] else "."))
    if d["first_processing"]:
        lines.append(f"- **First processing path:** `{d['first_processing']}`.")
    if d["last_processing"]:
        lines.append(f"- **Last processing-start path:** `{d['last_processing']}`.")
    if d["last_line"]:
        lines.append(f"- **Last log record:** `{d['last_line']}`.")
    lines.append("")
    return lines


def main():
    logs = sorted(ROOT.glob("*.log"))
    runs = [scan(path) for path in logs]
    report = [
        "# Extraction Run Log Summary", "",
        f"Generated from {len(runs)} root-level `.log` files by streaming parsers in `summarize_extraction_logs.py`. The source logs are summarized as structured records and are not copied into this report. Generated {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')}.", "",
        "## Run overview", "",
        "| Log | Selected images | Configuration highlights | Created records | Skips | Errors | Completion |",
        "|---|---:|---|---:|---:|---:|---|"]
    for d in runs:
        header = d["header"]
        selected = header[0] if header else "?"
        config = header[2] if header else "(header not parsed)"
        config = config.replace("|", "\\|")
        done = f"{d['summary'][0]} processed; {d['summary'][1]} skipped; {d['summary'][2]} failed" if d["summary"] else "partial/no final counters"
        report.append(f"| `{d['path'].name}` | {selected} | {config} | {d['created']} | {d['skipped']} | {sum(d['errors'].values())} | {done} |")
    report += ["", "## Cross-run findings", "",
        "- The logs cover baseline Gemma 4 12B, MLX and mobile MLX inputs, one- and two-worker modes, 4096-token context settings, plus timeout/retry and filtered Arizona/counter runs.",
        "- Read completion from each log's own terminal counters. A partial capture can still have many successful output records; it does not establish that the dataset run completed.",
        "- Compare progress denominators cautiously: resumed runs can skip existing JSON outputs, which changes the number of remaining images between captures.",
        "- Request-level errors and retries are reported separately from terminal task counters, because a retried request may eventually produce an output.",
        "- Both single-worker 4096-context logs name `output_json_mobile_mlx_workers2_ctx4096` as their output directory; that name is also used by the two-worker filtered 4096-context run. Attribute outputs using the run configuration and log timeline, not the directory name alone.",
        "", "## Per-run details", ""]
    for d in runs:
        report.extend(render(d))
    OUTPUT.write_text("\n".join(report), encoding="utf-8")
    print(f"Summarized {len(runs)} log files into {OUTPUT.name} ({OUTPUT.stat().st_size:,} bytes).")

if __name__ == "__main__":
    main()
