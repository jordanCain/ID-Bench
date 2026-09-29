# Extraction Run Log Summary

Generated from 9 root-level `.log` files by streaming parsers in `summarize_extraction_logs.py`. The source logs are summarized as structured records and are not copied into this report. Generated 2026-09-29 10:45 EDT.

## Run overview

| Log | Selected images | Configuration highlights | Created records | Skips | Errors | Completion |
|---|---:|---|---:|---:|---:|---|
| `extraction.log` | 3020 | model=gemma4:12b; output=output_json | 42 | 28 | 0 | partial/no final counters |
| `extraction_mlx.log` | 50 | model=gemma4:12b-mlx; think=False; keep_alive=30m; num_predict=default; output=output_json_no_thinking_mlx; filters=state=['arizona'] background=['counter'] preset=all | 50 | 0 | 20 | 50 processed; 0 skipped; 0 failed |
| `extraction_mobile_mlx.log` | 3020 | model=gemma4:12b-mlx; think=False; keep_alive=30m; num_predict=default; output=output_json_no_thinking_mobile_mlx; filters=state=all background=all preset=all | 166 | 0 | 0 | partial/no final counters |
| `extraction_mobile_mlx_workers1_ctx4096.log` | 3020 | model=gemma4:12b-mlx; think=False; keep_alive=30m; num_predict=default; num_ctx=4096; workers=1; output=output_json_mobile_mlx_workers2_ctx4096; filters=state=all background=all preset=all | 2565 | 7753 | 1 | partial/no final counters |
| `extraction_mobile_mlx_workers1_ctx4096_timeout30.log` | 3020 | model=gemma4:12b-mlx; think=False; keep_alive=30m; num_predict=default; num_ctx=4096; workers=1; request_timeout=30.0s; request_retries=1; output=output_json_mobile_mlx_workers2_ctx4096; filters=state=all background=all preset=all | 405 | 5613 | 22 | 22 processed; 2998 skipped; 0 failed |
| `extraction_mobile_mlx_workers2-run2.log` | 3020 | model=gemma4:12b-mlx; think=False; keep_alive=30m; num_predict=default; workers=2; output=output_json_mobile_mlx_workers2; filters=state=all background=all preset=all | 31 | 33 | 0 | partial/no final counters |
| `extraction_mobile_mlx_workers2-run3.log` | 3020 | model=gemma4:12b-mlx; think=False; keep_alive=30m; num_predict=default; workers=2; output=output_json_mobile_mlx_workers2; filters=state=all background=all preset=all | 32 | 139 | 0 | partial/no final counters |
| `extraction_mobile_mlx_workers2.log` | 3020 | model=gemma4:12b-mlx; think=False; keep_alive=30m; num_predict=default; workers=2; output=output_json_mobile_mlx_workers2; filters=state=all background=all preset=all | 32 | 0 | 0 | partial/no final counters |
| `extraction_mobile_mlx_workers2_ctx4096.log` | 50 | model=gemma4:12b-mlx; think=False; keep_alive=30m; num_predict=default; num_ctx=4096; workers=2; output=output_json_mobile_mlx_workers2_ctx4096; filters=state=['arizona'] background=['counter'] preset=all | 50 | 0 | 0 | 50 processed; 0 skipped; 0 failed |

## Cross-run findings

- The logs cover baseline Gemma 4 12B, MLX and mobile MLX inputs, one- and two-worker modes, 4096-token context settings, plus timeout/retry and filtered Arizona/counter runs.
- Read completion from each log's own terminal counters. A partial capture can still have many successful output records; it does not establish that the dataset run completed.
- Compare progress denominators cautiously: resumed runs can skip existing JSON outputs, which changes the number of remaining images between captures.
- Request-level errors and retries are reported separately from terminal task counters, because a retried request may eventually produce an output.
- Both single-worker 4096-context logs name `output_json_mobile_mlx_workers2_ctx4096` as their output directory; that name is also used by the two-worker filtered 4096-context run. Attribute outputs using the run configuration and log timeline, not the directory name alone.

## Per-run details

### `extraction.log`

- **Discovery:** 3020 image(s) selected beneath `compressed_final_photos (recursive=True)`.
- **Run configuration:** model=gemma4:12b; output=output_json.
- **Capture:** 4,368 log lines; 1 run header(s); modified 2026-09-28 19:55 EDT.
- **Completion assessment:** Partial capture; ends as an image starts processing.
- **Event counts:** 43 processing-start records; 42 output-created records; 28 skip records; 0 progress records.
- **HTTP responses:** 200: 42.
- **First processing path:** `compressed_final_photos/arizona/counter/rotate_cw/generated.photos_v3_0128840.jpg`.
- **Last processing-start path:** `compressed_final_photos/arizona/floor/rotate_cw/generated.photos_v3_0013748_0248697_0821130.jpg`.
- **Last log record:** `INFO: Processing compressed_final_photos/arizona/floor/rotate_cw/generated.photos_v3_0013748_0248697_0821130.jpg`.

### `extraction_mlx.log`

- **Discovery:** 50 image(s) selected beneath `compressed_final_photos (discovered=3020, recursive=True)`.
- **Run configuration:** model=gemma4:12b-mlx; think=False; keep_alive=30m; num_predict=default; output=output_json_no_thinking_mlx; filters=state=['arizona'] background=['counter'] preset=all.
- **Capture:** 266 log lines; 2 run header(s); modified 2026-09-28 20:17 EDT.
- **Completion assessment:** Terminal summary present; request/task errors also recorded.
- **Event counts:** 71 processing-start records; 50 output-created records; 0 skip records; 0 progress records.
- **Final counters:** 50 processed, 0 skipped, 0 failed.
- **Per-image metrics:** 50 metric records; wall time mean 9.42s (min 9.02s, max 13.26s); mean decode rate 41.62 tokens/s; mean input size 985936 bytes.
- **HTTP responses:** 200: 50, 404: 20.
- **Errors:** 20× model 'gemma4:12b-mlx' not found (status code: 404).
- **First processing path:** `compressed_final_photos/arizona/counter/flat/generated.photos_v3_0013748_0248697_0821130.jpg`.
- **Last processing-start path:** `compressed_final_photos/arizona/counter/tilt_top/generated.photos_v3_0150091.jpg`.
- **Last log record:** `INFO: Processed 50, skipped 0, failed 0`.

### `extraction_mobile_mlx.log`

- **Discovery:** 3020 image(s) selected beneath `compressed_final_photos_mobile (discovered=3020, recursive=True)`.
- **Run configuration:** model=gemma4:12b-mlx; think=False; keep_alive=30m; num_predict=default; output=output_json_no_thinking_mobile_mlx; filters=state=all background=all preset=all.
- **Capture:** 667 log lines; 1 run header(s); modified 2026-09-28 21:03 EDT.
- **Completion assessment:** Partial capture; ends as an image starts processing.
- **Event counts:** 167 processing-start records; 166 output-created records; 0 skip records; 0 progress records.
- **Per-image metrics:** 166 metric records; wall time mean 9.24s (min 8.81s, max 9.82s); mean decode rate 41.56 tokens/s; mean input size 574597 bytes.
- **HTTP responses:** 200: 166.
- **First processing path:** `compressed_final_photos_mobile/arizona/counter/flat/generated.photos_v3_0013748_0248697_0821130.jpg`.
- **Last processing-start path:** `compressed_final_photos_mobile/arizona/redfabric/rotate_ccw/generated.photos_v3_0108166_0995943_0018246.jpg`.
- **Last log record:** `INFO: Processing compressed_final_photos_mobile/arizona/redfabric/rotate_ccw/generated.photos_v3_0108166_0995943_0018246.jpg`.

### `extraction_mobile_mlx_workers1_ctx4096.log`

- **Discovery:** 3020 image(s) selected beneath `compressed_final_photos_mobile (discovered=3020, recursive=True)`.
- **Run configuration:** model=gemma4:12b-mlx; think=False; keep_alive=30m; num_predict=default; num_ctx=4096; workers=1; output=output_json_mobile_mlx_workers2_ctx4096; filters=state=all background=all preset=all.
- **Capture:** 20,596 log lines; 4 run header(s); modified 2026-09-29 06:38 EDT.
- **Completion assessment:** Partial capture; ends as an image starts processing.
- **Event counts:** 2,571 processing-start records; 2,565 output-created records; 7,753 skip records; 2,566 progress records.
- **Progress series:** 41 updates with denominator 446 (highest 41; last 41/446, 6.68 images/min); 9 updates with denominator 455 (highest 9; last 9/455, 6.44 images/min); 1 updates with denominator 456 (highest 1; last 1/456, 3.78 images/min); 2,515 updates with denominator 2,970 (highest 2,515; last 2,515/2,970, 5.30 images/min).
- **Per-image metrics:** 2,566 metric records; wall time mean 11.41s (min 8.57s, max 5241.78s); mean decode rate 41.92 tokens/s; mean input size 734902 bytes.
- **HTTP responses:** 200: 2,566.
- **Errors:** 1× Unterminated string starting at: line 1 column 10 (char 9).
- **First processing path:** `compressed_final_photos_mobile/arizona/floor/flat/generated.photos_v3_0013748_0248697_0821130.jpg`.
- **Last processing-start path:** `compressed_final_photos_mobile/west_virginia/redfabric/tilt_top/generated.photos_v3_0773564.jpg`.
- **Last log record:** `INFO: Processing compressed_final_photos_mobile/west_virginia/redfabric/tilt_top/generated.photos_v3_0773564.jpg`.

### `extraction_mobile_mlx_workers1_ctx4096_timeout30.log`

- **Discovery:** 3020 image(s) selected beneath `compressed_final_photos_mobile (discovered=3020, recursive=True)`.
- **Run configuration:** model=gemma4:12b-mlx; think=False; keep_alive=30m; num_predict=default; num_ctx=4096; workers=1; request_timeout=30.0s; request_retries=1; output=output_json_mobile_mlx_workers2_ctx4096; filters=state=all background=all preset=all.
- **Capture:** 7,736 log lines; 2 run header(s); modified 2026-09-29 10:08 EDT.
- **Completion assessment:** Terminal summary present; request/task errors also recorded.
- **Event counts:** 427 processing-start records; 405 output-created records; 5,613 skip records; 427 progress records.
- **Final counters:** 22 processed, 2,998 skipped, 0 failed.
- **Throughput summary:** 22 images in 207.6s (6.36 images/min); 22 succeeded, 0 failed.
- **Progress series:** 22 updates with denominator 22 (highest 22; last 22/22, 6.36 images/min); 405 updates with denominator 405 (highest 405; last 405/405, 4.83 images/min).
- **Per-image metrics:** 405 metric records; wall time mean 9.68s (min 5.06s, max 40.06s); mean decode rate 40.33 tokens/s; mean input size 822742 bytes.
- **HTTP responses:** 200: 405.
- **Errors:** 22× Ollama request timed out after 30.0s.
- **Retry warnings:** 24× Ollama request timeout; retry scheduled across 24 distinct image paths.
- **First processing path:** `compressed_final_photos_mobile/west_virginia/redfabric/tilt_top/generated.photos_v3_0180509.jpg`.
- **Last processing-start path:** `compressed_final_photos_mobile/wisconsin/woodtable/tilt_top/generated.photos_v3_0401120_0267995_0068932.jpg`.
- **Last log record:** `INFO: Processed 22, skipped 2998, failed 0`.

### `extraction_mobile_mlx_workers2-run2.log`

- **Discovery:** 3020 image(s) selected beneath `compressed_final_photos_mobile (discovered=3020, recursive=True)`.
- **Run configuration:** model=gemma4:12b-mlx; think=False; keep_alive=30m; num_predict=default; workers=2; output=output_json_mobile_mlx_workers2; filters=state=all background=all preset=all.
- **Capture:** 192 log lines; 1 run header(s); modified 2026-09-28 21:13 EDT.
- **Completion assessment:** Partial capture; ends as an image starts processing.
- **Event counts:** 33 processing-start records; 31 output-created records; 33 skip records; 31 progress records.
- **Progress series:** 31 updates with denominator 2,987 (highest 31; last 31/2,987, 6.66 images/min).
- **Per-image metrics:** 31 metric records; wall time mean 17.73s (min 11.39s, max 20.34s); mean decode rate 42.12 tokens/s; mean input size 674634 bytes.
- **HTTP responses:** 200: 31.
- **First processing path:** `compressed_final_photos_mobile/arizona/counter/tilt_left/generated.photos_v3_0061185.jpg`.
- **Last processing-start path:** `compressed_final_photos_mobile/arizona/floor/rotate_ccw/generated.photos_v3_0092633.jpg`.
- **Last log record:** `INFO: Processing compressed_final_photos_mobile/arizona/floor/rotate_ccw/generated.photos_v3_0092633.jpg`.

### `extraction_mobile_mlx_workers2-run3.log`

- **Discovery:** 3020 image(s) selected beneath `compressed_final_photos_mobile (discovered=3020, recursive=True)`.
- **Run configuration:** model=gemma4:12b-mlx; think=False; keep_alive=30m; num_predict=default; workers=2; output=output_json_mobile_mlx_workers2; filters=state=all background=all preset=all.
- **Capture:** 307 log lines; 2 run header(s); modified 2026-09-28 21:20 EDT.
- **Completion assessment:** Partial capture; ends as an image starts processing.
- **Event counts:** 36 processing-start records; 32 output-created records; 139 skip records; 32 progress records.
- **Progress series:** 23 updates with denominator 2,946 (highest 23; last 23/2,946, 6.63 images/min); 9 updates with denominator 2,955 (highest 9; last 9/2,955, 6.59 images/min).
- **Per-image metrics:** 32 metric records; wall time mean 17.57s (min 10.95s, max 20.75s); mean decode rate 42.53 tokens/s; mean input size 691714 bytes.
- **HTTP responses:** 200: 32.
- **First processing path:** `compressed_final_photos_mobile/arizona/floor/rotate_ccw/generated.photos_v3_0092633.jpg`.
- **Last processing-start path:** `compressed_final_photos_mobile/arizona/floor/tilt_top/generated.photos_v3_0128840.jpg`.
- **Last log record:** `INFO: Processing compressed_final_photos_mobile/arizona/floor/tilt_top/generated.photos_v3_0128840.jpg`.

### `extraction_mobile_mlx_workers2.log`

- **Discovery:** 3020 image(s) selected beneath `compressed_final_photos_mobile (discovered=3020, recursive=True)`.
- **Run configuration:** model=gemma4:12b-mlx; think=False; keep_alive=30m; num_predict=default; workers=2; output=output_json_mobile_mlx_workers2; filters=state=all background=all preset=all.
- **Capture:** 164 log lines; 1 run header(s); modified 2026-09-28 21:08 EDT.
- **Completion assessment:** Partial capture; ends as an image starts processing.
- **Event counts:** 34 processing-start records; 32 output-created records; 0 skip records; 32 progress records.
- **Progress series:** 32 updates with denominator 3,020 (highest 32; last 32/3,020, 6.70 images/min).
- **Per-image metrics:** 32 metric records; wall time mean 17.64s (min 9.46s, max 18.52s); mean decode rate 41.97 tokens/s; mean input size 663554 bytes.
- **HTTP responses:** 200: 32.
- **First processing path:** `compressed_final_photos_mobile/arizona/counter/flat/generated.photos_v3_0013748_0248697_0821130.jpg`.
- **Last processing-start path:** `compressed_final_photos_mobile/arizona/counter/tilt_left/generated.photos_v3_0061185.jpg`.
- **Last log record:** `INFO: Processing compressed_final_photos_mobile/arizona/counter/tilt_left/generated.photos_v3_0061185.jpg`.

### `extraction_mobile_mlx_workers2_ctx4096.log`

- **Discovery:** 50 image(s) selected beneath `compressed_final_photos_mobile (discovered=3020, recursive=True)`.
- **Run configuration:** model=gemma4:12b-mlx; think=False; keep_alive=30m; num_predict=default; num_ctx=4096; workers=2; output=output_json_mobile_mlx_workers2_ctx4096; filters=state=['arizona'] background=['counter'] preset=all.
- **Capture:** 254 log lines; 1 run header(s); modified 2026-09-28 21:28 EDT.
- **Completion assessment:** Terminal summary present.
- **Event counts:** 50 processing-start records; 50 output-created records; 0 skip records; 50 progress records.
- **Final counters:** 50 processed, 0 skipped, 0 failed.
- **Throughput summary:** 50 images in 449.3s (6.68 images/min); 50 succeeded, 0 failed.
- **Progress series:** 50 updates with denominator 50 (highest 50; last 50/50, 6.68 images/min).
- **Per-image metrics:** 50 metric records; wall time mean 17.80s (min 9.54s, max 18.50s); mean decode rate 41.90 tokens/s; mean input size 663076 bytes.
- **HTTP responses:** 200: 50.
- **First processing path:** `compressed_final_photos_mobile/arizona/counter/flat/generated.photos_v3_0013748_0248697_0821130.jpg`.
- **Last processing-start path:** `compressed_final_photos_mobile/arizona/counter/tilt_top/generated.photos_v3_0150091.jpg`.
- **Last log record:** `INFO: Processed 50, skipped 0, failed 0`.
