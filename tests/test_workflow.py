import json
import os
import threading
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageChops, ImageDraw

import extractText
import overlap


class OverlayWorkflowTests(unittest.TestCase):
    def test_creates_modified_and_size_limited_jpeg_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            foreground_dir = root / "input"
            foreground_dir.mkdir()

            background_path = root / "background.png"
            Image.new("RGBA", (100, 100), (10, 20, 30, 255)).save(background_path)

            foreground_path = foreground_dir / "card.png"
            foreground = Image.new("RGBA", (20, 10), (0, 0, 0, 0))
            ImageDraw.Draw(foreground).rectangle((2, 2, 17, 7), fill=(200, 0, 0, 255))
            foreground.save(foreground_path)

            config = overlap.OverlayConfig(
                background_path=background_path,
                foreground_dir=foreground_dir,
                modified_output_dir=root / "modified",
                compressed_output_dir=root / "compressed",
                position=(10, 10),
                rotation_angle=0,
                scale_factor=1,
                crop_x=0,
                crop_y=0,
                corner_radius=3,
                brightness_reduction_percent=0,
                blur_radius=0,
                target_size_mb=0.05,
            )

            outputs, failures = overlap.batch_process_and_overlay(config)

            self.assertEqual(failures, {})
            self.assertEqual(outputs, [root / "compressed/card.jpg"])
            self.assertLessEqual(outputs[0].stat().st_size, int(0.05 * overlap.MEBIBYTE))

            modified_path = root / "modified/card.png"
            with Image.open(modified_path) as modified:
                self.assertEqual(modified.size, (100, 100))
                self.assertEqual(modified.getpixel((10, 10)), (10, 20, 30, 255))
                self.assertEqual(modified.getpixel((15, 15)), (200, 0, 0, 255))

            with Image.open(outputs[0]) as compressed:
                self.assertEqual(compressed.format, "JPEG")
                self.assertEqual(compressed.size, (100, 100))


class SyntheticDatasetWorkflowTests(unittest.TestCase):
    def _config(
        self,
        root: Path,
        *,
        presets: tuple[overlap.TransformPreset, ...] = overlap.DEFAULT_TRANSFORM_PRESETS,
        card_long_edge_ratio: float = 0.65,
    ) -> overlap.SyntheticDatasetConfig:
        return overlap.SyntheticDatasetConfig(
            background_dir=root / "backgrounds",
            foreground_dir=root / "foregrounds",
            output_root=root / "outputs",
            presets=presets,
            card_long_edge_ratio=card_long_edge_ratio,
            crop_x=0,
            crop_y=0,
            corner_radius=2,
            brightness_reduction_percent=0,
            blur_radius=0,
            target_size_mb=0.05,
        )

    def test_generates_full_matrix_in_separate_set_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            backgrounds = root / "backgrounds"
            foregrounds = root / "foregrounds"
            backgrounds.mkdir()
            foregrounds.mkdir()

            Image.new("RGB", (160, 120), "white").save(
                backgrounds / "Desk One.png"
            )
            Image.new("RGB", (100, 150), "gray").save(
                backgrounds / "Portrait.jpg"
            )
            for name, color in (("first.png", "red"), ("second.png", "blue")):
                card = Image.new("RGB", (60, 40), color)
                ImageDraw.Draw(card).rectangle((5, 5, 20, 15), fill="green")
                card.save(foregrounds / name)

            config = self._config(root)
            outputs, failures = overlap.generate_synthetic_dataset(config)

            self.assertEqual(failures, {})
            self.assertEqual(len(outputs), 20)
            expected_directories = {
                root / "outputs" / background / preset.name
                for background in ("desk_one", "portrait")
                for preset in overlap.DEFAULT_TRANSFORM_PRESETS
            }
            self.assertEqual({path.parent for path in outputs}, expected_directories)
            self.assertEqual({path.name for path in outputs}, {"first.jpg", "second.jpg"})
            self.assertTrue(
                all(
                    path.stat().st_size <= int(config.target_size_mb * overlap.MEBIBYTE)
                    for path in outputs
                )
            )
            self.assertFalse(
                any(
                    path.suffix.lower() in {".png", ".json"}
                    for path in config.output_root.rglob("*")
                    if path.is_file()
                )
            )

            first_run = {path.relative_to(root): path.read_bytes() for path in outputs}
            repeated_outputs, repeated_failures = overlap.generate_synthetic_dataset(
                config
            )
            self.assertEqual(repeated_failures, {})
            self.assertEqual(repeated_outputs, outputs)
            self.assertEqual(
                {path.relative_to(root): path.read_bytes() for path in repeated_outputs},
                first_run,
            )

    def test_presets_have_distinct_centered_geometry(self) -> None:
        self.assertEqual(
            [preset.name for preset in overlap.DEFAULT_TRANSFORM_PRESETS],
            ["flat", "rotate_ccw", "rotate_cw", "tilt_left", "tilt_top"],
        )
        foreground = Image.new("RGBA", (100, 60), (200, 20, 20, 255))
        draw = ImageDraw.Draw(foreground)
        draw.rectangle((0, 0, 20, 10), fill=(0, 200, 0, 255))
        draw.rectangle((70, 35, 99, 59), fill=(0, 0, 200, 255))
        background = Image.new("RGBA", (300, 220), "white")

        signatures = set()
        for preset in overlap.DEFAULT_TRANSFORM_PRESETS:
            transformed = overlap._transform_for_preset(foreground, preset)
            self.assertLessEqual(transformed.width, background.width)
            self.assertLessEqual(transformed.height, background.height)

            composite = overlap._compose_dataset_variant(
                background,
                foreground,
                preset,
                (0.5, 0.5),
            )
            signatures.add(composite.tobytes())
            difference = ImageChops.difference(
                composite.convert("RGB"), background.convert("RGB")
            ).getbbox()
            self.assertIsNotNone(difference)
            assert difference is not None
            center_x = (difference[0] + difference[2]) / 2
            center_y = (difference[1] + difference[3]) / 2
            self.assertAlmostEqual(center_x, background.width / 2, delta=2)
            self.assertAlmostEqual(center_y, background.height / 2, delta=2)

        self.assertEqual(len(signatures), 5)
        tilt_left = next(
            preset
            for preset in overlap.DEFAULT_TRANSFORM_PRESETS
            if preset.name == "tilt_left"
        )
        destination = overlap._destination_quad((100, 60), tilt_left)
        self.assertAlmostEqual(destination[0][0], 0)
        self.assertAlmostEqual(destination[0][1], 0.06 * 59)
        self.assertAlmostEqual(destination[3][1], 0.94 * 59)
        self.assertEqual(
            overlap._transform_for_preset(foreground, tilt_left).tobytes(),
            overlap._transform_for_preset(
                foreground, overlap.TransformPreset("flat")
            ).tobytes(),
        )

    def test_realism_pass_adds_deterministic_shadow_and_scene_color_cast(self) -> None:
        foreground = Image.new("RGBA", (100, 60), (150, 150, 150, 255))
        background = Image.new("RGBA", (300, 220), (180, 100, 60, 255))
        preset = overlap.TransformPreset("flat")
        settings = {
            "background_color_cast_strength": 0.35,
            "scene_light_gradient_strength": 0.05,
            "soft_shadow_opacity": 0.28,
            "soft_shadow_blur_ratio": 0.06,
            "soft_shadow_offset_ratio": (0.05, 0.06),
            "contact_shadow_opacity": 0.18,
            "contact_shadow_blur_ratio": 0.01,
            "contact_shadow_offset_ratio": (0.01, 0.02),
        }

        composite = overlap._compose_dataset_variant(
            background,
            foreground,
            preset,
            (0.5, 0.5),
            **settings,
        )
        repeated = overlap._compose_dataset_variant(
            background,
            foreground,
            preset,
            (0.5, 0.5),
            **settings,
        )

        self.assertEqual(composite.tobytes(), repeated.tobytes())
        card_center = composite.getpixel((150, 110))
        self.assertGreater(card_center[0], card_center[2])
        shadow_pixel = composite.getpixel((203, 143))
        self.assertLess(shadow_pixel[0], background.getpixel((203, 143))[0])
        self.assertGreater(
            sum(composite.getpixel((10, 10))[:3]),
            sum(composite.getpixel((290, 210))[:3]),
        )

    def test_normalizes_background_exif_orientation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            backgrounds = root / "backgrounds"
            foregrounds = root / "foregrounds"
            backgrounds.mkdir()
            foregrounds.mkdir()

            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (120, 80), "white").save(
                backgrounds / "rotated.jpg",
                exif=exif,
            )
            Image.new("RGB", (60, 40), "red").save(foregrounds / "card.png")

            config = self._config(root, presets=(overlap.TransformPreset("flat"),))
            outputs, failures = overlap.generate_synthetic_dataset(config)

            self.assertEqual(failures, {})
            with Image.open(outputs[0]) as output:
                self.assertEqual(output.size, (80, 120))

    def test_discovers_nested_state_sets_and_keeps_same_stems_separate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            backgrounds = root / "backgrounds"
            foregrounds = root / "foregrounds"
            backgrounds.mkdir()
            (foregrounds / "north_carolina").mkdir(parents=True)
            (foregrounds / "washington").mkdir()
            Image.new("RGB", (160, 120), "white").save(backgrounds / "desk.png")
            for state, color in (("north_carolina", "red"), ("washington", "blue")):
                Image.new("RGB", (60, 40), color).save(
                    foregrounds / state / "same_stem.png"
                )

            config = self._config(
                root,
                presets=(overlap.DEFAULT_TRANSFORM_PRESETS[0],),
            )
            outputs, failures = overlap.generate_synthetic_dataset(config)

            self.assertEqual(failures, {})
            self.assertEqual(
                {path.relative_to(config.output_root) for path in outputs},
                {
                    Path("north_carolina/desk/flat/same_stem.jpg"),
                    Path("washington/desk/flat/same_stem.jpg"),
                },
            )

    def test_uses_state_specific_normalized_foreground_crops(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "backgrounds").mkdir()
            (root / "foregrounds").mkdir()
            config = self._config(root)
            source = Image.new("RGBA", (1000, 600), "white")

            north_carolina = overlap._prepare_dataset_foreground(
                source,
                (2000, 2000),
                config,
                brightness_reduction_percent=0,
                card_long_edge_ratio=0.5,
                foreground_set_slug="north_carolina",
            )
            arizona = overlap._prepare_dataset_foreground(
                source,
                (2000, 2000),
                config,
                brightness_reduction_percent=0,
                card_long_edge_ratio=0.5,
                foreground_set_slug="arizona",
            )
            utah = overlap._prepare_dataset_foreground(
                source,
                (2000, 2000),
                config,
                brightness_reduction_percent=0,
                card_long_edge_ratio=0.5,
                foreground_set_slug="utah",
            )

            self.assertEqual(north_carolina.size, (1000, 579))
            self.assertEqual(arizona.size, (1000, 598))
            self.assertEqual(utah.size, (1000, 599))

    def test_rejects_input_and_configuration_collisions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            backgrounds = root / "backgrounds"
            foregrounds = root / "foregrounds"
            backgrounds.mkdir()
            foregrounds.mkdir()
            Image.new("RGB", (80, 60), "white").save(backgrounds / "A B.png")
            Image.new("RGB", (80, 60), "white").save(backgrounds / "a-b.jpg")
            Image.new("RGB", (30, 20), "red").save(foregrounds / "card.png")

            with self.assertRaisesRegex(ValueError, "same output directory"):
                overlap.generate_synthetic_dataset(self._config(root))

            (backgrounds / "a-b.jpg").unlink()
            Image.new("RGB", (30, 20), "blue").save(foregrounds / "CARD.jpg")
            with self.assertRaisesRegex(ValueError, "same compressed filename"):
                overlap.generate_synthetic_dataset(self._config(root))

            (foregrounds / "CARD.jpg").unlink()
            with self.assertRaisesRegex(ValueError, "card_long_edge_ratio"):
                overlap.generate_synthetic_dataset(
                    self._config(root, card_long_edge_ratio=0)
                )

    def test_uses_background_specific_brightness_override(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "backgrounds").mkdir()
            (root / "foregrounds").mkdir()
            config = overlap.SyntheticDatasetConfig(
                background_dir=root / "backgrounds",
                foreground_dir=root / "foregrounds",
                output_root=root / "outputs",
            )

            config.validate()
            self.assertEqual(config.target_size_mb, 1.0)
            counter_override = config.render_override_for("counter")
            self.assertEqual(counter_override.brightness_reduction_percent, 22)
            self.assertEqual(counter_override.card_long_edge_ratio, 0.58)
            self.assertEqual(counter_override.background_color_cast_strength, 0.10)
            self.assertGreater(
                counter_override.contact_shadow_opacity,
                counter_override.soft_shadow_opacity,
            )
            floor_override = config.render_override_for("floor")
            self.assertEqual(floor_override.brightness_reduction_percent, 25)
            self.assertEqual(floor_override.card_long_edge_ratio, 0.58)
            self.assertEqual(floor_override.background_blur_radius, 0.4)
            self.assertEqual(floor_override.background_color_cast_strength, 0.18)
            self.assertEqual(config.brightness_reduction_for("marblecounter"), 12)
            marble_override = config.render_override_for("marblecounter")
            self.assertEqual(marble_override.background_color_cast_strength, 0.12)
            self.assertEqual(marble_override.scene_light_gradient_strength, 0.05)
            self.assertGreater(
                marble_override.contact_shadow_opacity,
                marble_override.soft_shadow_opacity,
            )
            self.assertEqual(config.brightness_reduction_for("woodtable"), 35)
            wood_override = config.render_override_for("woodtable")
            self.assertEqual(wood_override.card_long_edge_ratio, 0.55)
            self.assertEqual(wood_override.background_color_cast_strength, 0.35)
            self.assertLess(wood_override.soft_shadow_offset_ratio[0], 0)
            red_override = config.render_override_for("redfabric")
            self.assertEqual(red_override.brightness_reduction_percent, 18)
            self.assertEqual(red_override.background_blur_radius, 1.4)
            self.assertEqual(red_override.background_color_cast_strength, 0.40)
            self.assertLess(
                red_override.soft_shadow_blur_ratio,
                config.soft_shadow_blur_ratio,
            )
            self.assertGreater(
                red_override.contact_shadow_opacity,
                red_override.soft_shadow_opacity,
            )
            self.assertEqual(
                config.foreground_override_for("north_carolina").blur_radius,
                1.5,
            )
            self.assertEqual(
                config.foreground_override_for("nevada").blur_radius,
                0.65,
            )
            self.assertEqual(
                config.foreground_override_for("arizona").blur_radius,
                0.8,
            )
            self.assertIsNone(config.foreground_override_for("new_state").blur_radius)

            resized = overlap._resize_background(
                Image.new("RGBA", (4000, 2000), "white"),
                config.background_max_long_edge,
            )
            self.assertEqual(resized.size, (2560, 1280))

    def test_reports_bad_foreground_for_each_variant_and_continues(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            backgrounds = root / "backgrounds"
            foregrounds = root / "foregrounds"
            backgrounds.mkdir()
            foregrounds.mkdir()
            Image.new("RGB", (120, 80), "white").save(backgrounds / "desk.png")
            Image.new("RGB", (60, 40), "red").save(foregrounds / "valid.png")
            (foregrounds / "broken.jpg").write_text("not an image", encoding="utf-8")
            presets = overlap.DEFAULT_TRANSFORM_PRESETS[:2]

            outputs, failures = overlap.generate_synthetic_dataset(
                self._config(root, presets=presets)
            )

            self.assertEqual(len(outputs), 2)
            self.assertEqual(len(failures), 2)
            self.assertEqual(
                {variant.foreground_path.name for variant in failures},
                {"broken.jpg"},
            )
            self.assertEqual(
                {variant.preset_name for variant in failures},
                {"flat", "rotate_ccw"},
            )


class ExtractionWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.record = {
            field_name: False if details["type"] == "boolean" else "value"
            for field_name, details in extractText.OUTPUT_SCHEMA["properties"].items()
        }

    def test_writes_validated_model_record_as_json(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            Image.new("RGB", (10, 10), "white").save(input_dir / "card.jpg")

            calls = []

            def fake_chat(**kwargs):
                calls.append(kwargs)
                return {"message": {"content": json.dumps(self.record)}}

            summary = extractText.extract_text_from_images(
                input_dir,
                output_dir,
                chat_client=fake_chat,
            )

            output_path = output_dir / "card.json"
            self.assertEqual(summary.processed, [output_path])
            self.assertEqual(summary.failures, {})
            self.assertEqual(json.loads(output_path.read_text()), self.record)
            self.assertEqual(calls[0]["format"], extractText.OUTPUT_SCHEMA)

            skipped = extractText.extract_text_from_images(
                input_dir,
                output_dir,
                chat_client=lambda **kwargs: self.fail("Existing output was reprocessed"),
            )
            self.assertEqual(skipped.skipped, [output_path])

    def test_mirrors_nested_generated_image_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "compressed_final_photos"
            output_dir = root / "output_json"
            for state in ("north_carolina", "washington"):
                image_dir = input_dir / state / "counter" / "flat"
                image_dir.mkdir(parents=True)
                Image.new("RGB", (10, 10), "white").save(image_dir / "card.jpg")

            calls = []

            def fake_chat(**kwargs):
                calls.append(kwargs)
                return {"message": {"content": json.dumps(self.record)}}

            summary = extractText.extract_text_from_images(
                input_dir,
                output_dir,
                chat_client=fake_chat,
            )

            expected = [
                output_dir / state / "counter" / "flat" / "card.json"
                for state in ("north_carolina", "washington")
            ]
            self.assertEqual(summary.processed, expected)
            self.assertEqual(summary.failures, {})
            self.assertEqual(len(calls), 2)
            self.assertTrue(all(path.exists() for path in expected))
            self.assertTrue(all(call["think"] is False for call in calls))
            self.assertTrue(all(call["keep_alive"] == "30m" for call in calls))

    def test_parallel_workers_process_concurrently_and_keep_summary_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
                Image.new("RGB", (10, 10), "white").save(input_dir / name)

            lock = threading.Lock()
            active = 0
            max_active = 0

            def fake_chat(**kwargs):
                nonlocal active, max_active
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                time.sleep(0.03)
                with lock:
                    active -= 1
                return {"message": {"content": json.dumps(self.record)}}

            summary = extractText.extract_text_from_images(
                input_dir,
                output_dir,
                chat_client=fake_chat,
                workers=2,
            )

            self.assertEqual(
                summary.processed,
                [output_dir / f"{name}.json" for name in ("a", "b", "c", "d")],
            )
            self.assertEqual(summary.failures, {})
            self.assertGreaterEqual(max_active, 2)

    def test_rejects_nonpositive_workers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "input"
            input_dir.mkdir()
            with self.assertRaisesRegex(ValueError, "workers"):
                extractText.extract_text_from_images(
                    input_dir,
                    root / "output",
                    chat_client=lambda **kwargs: None,
                    workers=0,
                )

    def test_passes_per_request_context_option(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            Image.new("RGB", (10, 10), "white").save(input_dir / "card.jpg")
            calls = []

            def fake_chat(**kwargs):
                calls.append(kwargs)
                return {"message": {"content": json.dumps(self.record)}}

            summary = extractText.extract_text_from_images(
                input_dir,
                output_dir,
                chat_client=fake_chat,
                num_predict=200,
                num_ctx=4096,
            )

            self.assertEqual(summary.failures, {})
            self.assertEqual(
                calls[0]["options"],
                {"num_predict": 200, "num_ctx": 4096},
            )

    def test_rejects_nonpositive_context(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "input"
            input_dir.mkdir()
            with self.assertRaisesRegex(ValueError, "num_ctx"):
                extractText.extract_text_from_images(
                    input_dir,
                    root / "output",
                    chat_client=lambda **kwargs: None,
                    num_ctx=0,
                )

    def test_retries_a_timed_out_request_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            image_path = input_dir / "card.jpg"
            Image.new("RGB", (10, 10), "white").save(image_path)
            calls = 0

            def flaky_chat(**kwargs):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise TimeoutError("simulated timeout")
                return {"message": {"content": json.dumps(self.record)}}

            summary = extractText.extract_text_from_images(
                input_dir,
                output_dir,
                chat_client=flaky_chat,
                request_timeout=30,
                request_retries=1,
            )

            self.assertEqual(calls, 2)
            self.assertEqual(summary.failures, {})
            self.assertEqual(summary.processed, [output_dir / "card.json"])

    def test_card_crop_payload_is_reused_after_a_timeout(self) -> None:
        try:
            from ocr_preprocess import CardCrop
        except ImportError:
            self.skipTest("OpenCV is required for card cropping")
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images = root / "images"
            images.mkdir()
            image_path = images / "card.jpg"
            Image.new("RGB", (10, 10), "white").save(image_path)
            crop = CardCrop(b"encoded crop", (1, 1, 9, 9), (10, 10))
            response = {"message": {"content": json.dumps(self.record)}}
            with patch("ocr_preprocess.crop_card", return_value=crop) as prepare:
                payloads = []

                def flaky_chat(**kwargs):
                    payloads.append(kwargs["messages"][0]["images"][0])
                    if len(payloads) == 1:
                        raise TimeoutError("simulated timeout")
                    return response

                summary = extractText.extract_text_from_images(
                    images, root / "cropped", chat_client=flaky_chat, crop_card=True,
                )
                prepare.assert_called_once_with(image_path)
            self.assertEqual(payloads, [crop.png, crop.png])
            self.assertEqual(summary.processed, [root / "cropped/card.json"])
            with self.assertRaisesRegex(ValueError, "different image input mode"):
                extractText.extract_text_from_images(images, root / "cropped", chat_client=flaky_chat)
            with self.assertRaisesRegex(ValueError, "different image input mode"):
                extractText.extract_text_from_images(
                    images, root / "cropped", chat_client=flaky_chat, crop_version="v1",
                )

    def test_card_crop_uses_original_photo_when_no_outline_is_found(self) -> None:
        try:
            import ocr_preprocess
        except ImportError:
            self.skipTest("OpenCV is required for card cropping")
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images = root / "images"
            images.mkdir()
            image_path = images / "card.png"
            Image.new("RGB", (200, 160), "white").save(image_path)

            def fake_chat(**kwargs):
                self.assertEqual(kwargs["messages"][0]["images"], [str(image_path)])
                return {"message": {"content": json.dumps(self.record)}}

            for version in ("v0", "v1"):
                with self.subTest(version=version):
                    output = root / version
                    with self.assertLogs(extractText.LOGGER, level="INFO") as captured:
                        summary = extractText.extract_text_from_images(
                            images, output, chat_client=fake_chat, crop_version=version,
                        )
                    self.assertEqual(summary.processed, [output / "card.json"])
                    self.assertTrue(any("no usable card outline" in line for line in captured.output))

    def test_card_crop_preserves_pixels_and_angle(self) -> None:
        from io import BytesIO
        from PIL import ImageDraw

        try:
            from ocr_preprocess import crop_card
        except ImportError:
            self.skipTest("OpenCV is required for card cropping")
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "card.png"
            photo = Image.new("RGB", (500, 400), "#314155")
            corners = [(90, 135), (380, 85), (410, 255), (120, 305)]
            ImageDraw.Draw(photo).polygon(corners, fill="#efe8d5")
            photo.save(image_path)

            crop = crop_card(image_path)
            self.assertIsNotNone(crop)
            left, top, right, bottom = crop.box
            self.assertTrue(all(left <= x < right and top <= y < bottom for x, y in corners))
            self.assertLess((right - left) * (bottom - top), photo.width * photo.height)
            with Image.open(BytesIO(crop.png)) as encoded:
                self.assertEqual(encoded.tobytes(), photo.crop(crop.box).tobytes())

    def test_v1_cli_crops_an_equal_luminance_color_boundary(self) -> None:
        from io import BytesIO
        from PIL import ImageDraw

        try:
            from ocr_preprocess import crop_card
        except ImportError:
            self.skipTest("OpenCV is required for card cropping")
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images = root / "images"
            images.mkdir()
            source = images / "card.png"
            photo = Image.new("RGB", (600, 480), (0, 0, 255))
            ImageDraw.Draw(photo).rectangle((99, 112, 500, 367), fill=(97, 0, 0))
            photo.save(source)
            self.assertIsNone(crop_card(source))

            def fake_chat(**kwargs):
                payload, = kwargs["messages"][0]["images"]
                with Image.open(BytesIO(payload)) as encoded:
                    self.assertLess(encoded.width, photo.width)
                    self.assertLess(encoded.height, photo.height)
                    self.assertEqual(encoded.getpixel((encoded.width // 2, encoded.height // 2)), (97, 0, 0))
                return {"message": {"content": json.dumps(self.record)}}

            args = ["--input-dir", str(images), "--output-dir", str(root / "results"), "--crop-card-v1"]
            with patch("extractText.ollama.Client") as client:
                client.return_value.chat.side_effect = fake_chat
                with self.assertLogs(extractText.LOGGER, level="INFO") as captured:
                    self.assertEqual(extractText.main(args), 0)
                    self.assertEqual(extractText.main(args), 0)
                client.return_value.chat.assert_called_once()
            self.assertTrue(any("method=color-contour" in line for line in captured.output))

    def test_v1_uses_broken_border_lines_only_at_plausible_card_proportions(self) -> None:
        from PIL import ImageDraw

        try:
            from ocr_preprocess import crop_card
        except ImportError:
            self.skipTest("OpenCV is required for card cropping")
        with tempfile.TemporaryDirectory() as temporary_directory:
            source = Path(temporary_directory) / "card.png"
            for bottom_edge, expected in ((367, True), (312, False)):
                with self.subTest(bottom_edge=bottom_edge):
                    photo = Image.new("RGB", (600, 480), "#747474")
                    draw = ImageDraw.Draw(photo)
                    for y in (112, bottom_edge):
                        draw.line(((99, y), (284, y)), fill="white", width=2)
                        draw.line(((302, y), (500, y)), fill="white", width=2)
                    middle = (112 + bottom_edge) // 2
                    for x in (99, 500):
                        draw.line(((x, 112), (x, middle - 9)), fill="white", width=2)
                        draw.line(((x, middle + 9), (x, bottom_edge)), fill="white", width=2)
                    photo.save(source)

                    crop = crop_card(source, use_v1=True)
                    if expected:
                        self.assertIsNotNone(crop)
                        self.assertEqual(crop.method, "border-lines")
                        left, top, right, bottom = crop.box
                        self.assertTrue(left <= 99 < 500 < right and top <= 112 < bottom_edge < bottom)
                    else:
                        self.assertIsNone(crop)

    def test_records_timeout_after_retry_is_exhausted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            image_path = input_dir / "card.jpg"
            Image.new("RGB", (10, 10), "white").save(image_path)
            calls = 0

            def stuck_chat(**kwargs):
                nonlocal calls
                calls += 1
                raise TimeoutError("simulated timeout")

            summary = extractText.extract_text_from_images(
                input_dir,
                output_dir,
                chat_client=stuck_chat,
                request_timeout=30,
                request_retries=1,
            )

            self.assertEqual(calls, 2)
            self.assertEqual(
                summary.failures,
                {image_path: "Ollama request timed out after 30.0s"},
            )
            self.assertFalse((output_dir / "card.json").exists())

    def test_rejects_invalid_timeout_and_retry_settings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "input"
            input_dir.mkdir()
            for kwargs, message in (
                ({"request_timeout": 0}, "request_timeout"),
                ({"request_retries": -1}, "request_retries"),
            ):
                with self.subTest(**kwargs), self.assertRaisesRegex(
                    ValueError, message
                ):
                    extractText.extract_text_from_images(
                        input_dir,
                        root / "output",
                        chat_client=lambda **call_kwargs: None,
                        **kwargs,
                    )

    def test_logs_running_images_per_minute(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            for name in ("a.jpg", "b.jpg"):
                Image.new("RGB", (10, 10), "white").save(input_dir / name)

            def fake_chat(**kwargs):
                return {"message": {"content": json.dumps(self.record)}}

            with self.assertLogs(extractText.LOGGER, level="INFO") as captured:
                summary = extractText.extract_text_from_images(
                    input_dir,
                    output_dir,
                    chat_client=fake_chat,
                )

            self.assertEqual(len(summary.processed), 2)
            log_output = "\n".join(captured.output)
            self.assertIn("Progress: 1/2 images completed", log_output)
            self.assertIn("images/min", log_output)
            self.assertIn("Extraction throughput: 2 images completed", log_output)

    def test_filters_state_background_and_preset(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "compressed_final_photos"
            output_dir = root / "output_json_no_thinking"
            selected_paths = [
                input_dir / "arizona" / "counter" / "flat" / "selected.jpg",
                input_dir / "arizona" / "floor" / "flat" / "other_background.jpg",
                input_dir / "utah" / "counter" / "flat" / "other_state.jpg",
            ]
            for image_path in selected_paths:
                image_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (10, 10), "white").save(image_path)

            def fake_chat(**kwargs):
                return {"message": {"content": json.dumps(self.record)}}

            summary = extractText.extract_text_from_images(
                input_dir,
                output_dir,
                chat_client=fake_chat,
                states=["arizona"],
                backgrounds=["counter"],
                presets=["flat"],
            )

            self.assertEqual(
                summary.processed,
                [output_dir / "arizona/counter/flat/selected.json"],
            )

    def test_cli_ollama_host_defaults_and_overrides(self) -> None:
        cases = (
            ({}, [], "http://127.0.0.1:11434"),
            ({"OLLAMA_HOST": ""}, [], "http://127.0.0.1:11434"),
            ({"OLLAMA_HOST": "http://ollama.example:11434"}, [], "http://ollama.example:11434"),
            (
                {"OLLAMA_HOST": "http://ollama.example:11434"},
                ["--ollama-host", "http://other.example:11434"],
                "http://other.example:11434",
            ),
        )
        for environment, arguments, expected_host in cases:
            with (
                self.subTest(environment=environment, arguments=arguments),
                patch.dict(os.environ, environment, clear=True),
                patch("extractText.logging.basicConfig"),
                patch(
                    "extractText.extract_text_from_images",
                    return_value=extractText.ExtractionSummary(),
                ) as extract,
            ):
                self.assertEqual(extractText.main(arguments), 0)
                self.assertEqual(extract.call_args.kwargs["ollama_host"], expected_host)

    def test_uses_explicit_remote_ollama_host(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            Image.new("RGB", (10, 10), "white").save(input_dir / "card.jpg")

            with patch("extractText.ollama.Client") as client_factory:
                client_factory.return_value.chat.return_value = {
                    "message": {"content": json.dumps(self.record)}
                }
                summary = extractText.extract_text_from_images(
                    input_dir,
                    output_dir,
                    ollama_host="http://ollama.example:11434",
                )

            self.assertEqual(summary.failures, {})
            client_factory.assert_called_once_with(
                host="http://ollama.example:11434",
                timeout=extractText.DEFAULT_REQUEST_TIMEOUT,
            )
            self.assertTrue((output_dir / "card.json").exists())

    def test_rejects_invalid_model_output_without_creating_a_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            image_path = input_dir / "card.jpg"
            Image.new("RGB", (10, 10), "white").save(image_path)

            summary = extractText.extract_text_from_images(
                input_dir,
                output_dir,
                chat_client=lambda **kwargs: {
                    "message": {"content": '{"name": "incomplete"}'}
                },
            )

            self.assertIn(image_path, summary.failures)
            self.assertFalse((output_dir / "card.json").exists())

    def test_reports_connection_failures_without_creating_a_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            image_path = input_dir / "card.jpg"
            Image.new("RGB", (10, 10), "white").save(image_path)

            def unavailable_client(**kwargs):
                raise ConnectionError("Ollama is unavailable")

            summary = extractText.extract_text_from_images(
                input_dir,
                output_dir,
                chat_client=unavailable_client,
            )

            self.assertEqual(
                summary.failures,
                {image_path: "Ollama is unavailable"},
            )
            self.assertFalse((output_dir / "card.json").exists())


if __name__ == "__main__":
    unittest.main()
