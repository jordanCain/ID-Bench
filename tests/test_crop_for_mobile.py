import tempfile
import unittest
from pathlib import Path

from PIL import Image, ExifTags

import crop_for_mobile


class MobileCropTests(unittest.TestCase):
    def test_centered_crop_uses_landscape_or_portrait_four_three(self) -> None:
        self.assertEqual(
            crop_for_mobile.centered_crop_box((2560, 1707), 4 / 3),
            (142, 0, 2418, 1707),
        )
        self.assertEqual(
            crop_for_mobile.centered_crop_box((1707, 2560), 3 / 4),
            (0, 142, 1707, 2418),
        )
        self.assertEqual(
            crop_for_mobile.centered_crop_box((1920, 2560), 3 / 4),
            (0, 0, 1920, 2560),
        )
        self.assertEqual(
            crop_for_mobile.edge_crop_box((1920, 2560), 5),
            (96, 128, 1824, 2432),
        )

        cropped, box = crop_for_mobile.crop_image(
            Image.new("RGB", (1920, 2560), "white"),
            edge_crop_percent=5,
        )
        self.assertEqual(cropped.size, (1728, 2304))
        self.assertEqual(box, (96, 128, 1824, 2432))

    def test_crop_image_normalizes_exif_orientation(self) -> None:
        # A 4x3 source with EXIF orientation 6 displays as 3x4.  The crop
        # should use the displayed portrait dimensions, not the raw pixels.
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "rotated.jpg"
            image = Image.new("RGB", (4, 3), "red")
            exif = image.getexif()
            orientation_tag = next(
                tag for tag, name in ExifTags.TAGS.items() if name == "Orientation"
            )
            exif[orientation_tag] = 6
            image.save(path, exif=exif)

            with Image.open(path) as source:
                cropped, box = crop_for_mobile.crop_image(source)

            self.assertEqual(cropped.size, (3, 4))
            self.assertEqual(box, (0, 0, 3, 4))

    def test_mirrors_tree_and_continues_after_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "source"
            output = root / "output"
            (source / "arizona" / "counter" / "flat").mkdir(parents=True)
            Image.new("RGB", (160, 100), "white").save(
                source / "arizona" / "counter" / "flat" / "card.jpg"
            )
            (source / "arizona" / "counter" / "flat" / "broken.jpg").write_bytes(
                b"not an image"
            )

            summary = crop_for_mobile.crop_images(source, output)

            destination = (
                output / "arizona" / "counter" / "flat" / "card.jpg"
            )
            self.assertEqual(summary.processed, [destination])
            self.assertEqual(len(summary.failures), 1)
            with Image.open(destination) as cropped:
                self.assertEqual(cropped.size, (133, 100))
                self.assertEqual(cropped.format, "JPEG")

            repeated = crop_for_mobile.crop_images(source, output)
            self.assertEqual(repeated.skipped, [destination])
            self.assertEqual(len(repeated.failures), 1)

    def test_rejects_output_inside_input_tree(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            source = Path(temporary_directory) / "source"
            source.mkdir()
            with self.assertRaises(ValueError):
                crop_for_mobile.crop_images(source, source / "cropped")


if __name__ == "__main__":
    unittest.main()
