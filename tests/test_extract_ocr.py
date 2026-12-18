import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evaluate_extractions as evaluator
import extract_ocr


def tsv(*lines: tuple[int, int, str]) -> str:
    rows = ["level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"]
    for block, (left, top, text) in enumerate(lines, start=1):
        for word_number, word in enumerate(text.split(), start=1):
            width = len(word) * 5
            rows.append(f"5\t1\t{block}\t1\t1\t{word_number}\t{left}\t{top}\t{width}\t14\t95\t{word}")
            left += width + 5
    return "\n".join(rows)


class OcrParserTests(unittest.TestCase):
    def test_layout_normalizes_field_specific_ocr_confusions(self):
        record = extract_ocr.record_from_regions({
            "list_2": "RILEY", "list_1": "MERCER",
            "list_8f": "12 Example Ave", "list_8s1": "City, PA 19104",
            "list_3": "O4/O8/I986", "list_4d": "12134567",
            "list_16": "5°-O8\"", "list_17": "140 IB.",
        }, license_pattern="## ### ###")
        self.assertEqual(record["name"], "RILEY MERCER")
        self.assertEqual(record["address"], "12 Example Ave City, PA 19104")
        self.assertEqual(record["birthday"], "04/08/1986")
        self.assertEqual(record["license_number"], "12 134 567")
        self.assertEqual(record["height"], "5'-08''")
        self.assertEqual(record["weight"], "140 LB")

    def test_second_pass_can_recover_a_height_without_replacing_other_valid_fields(self):
        selected = extract_ocr.select_region_values(
            {"list_16": ("unreadable", 98), "list_3": ("04/08/1986", 85)},
            {"list_16": ("5°-08\"", 72), "list_3": ("04/09/1986", 90)},
        )
        record = extract_ocr.record_from_regions(selected)
        self.assertEqual(record["height"], "5'-08''")
        self.assertEqual(record["birthday"], "04/08/1986")

    def test_separate_blocks_labels_on_same_line_and_multiline_address(self):
        record = extract_ocr.record_from_tsv(tsv(
            (12, 20, "1 Mercer"),
            (12, 42, "2 Riley"),
            (12, 63, "DOB"),
            (41, 64, "4/8/1986 ISS 7/20/2022"),
            (12, 84, "8 12 Example Ave"),
            (20, 103, "City, MI 48104"),
            (12, 125, "HGT 5'-8\" WGT 140 lbs EYE CLR Blue"),
            (12, 146, "4D AB00123"),
        ))
        self.assertEqual(record["name"], "Riley Mercer")
        self.assertEqual(record["address"], "12 Example Ave, City, MI 48104")
        self.assertEqual(record["birthday"], "04/08/1986")
        self.assertEqual(record["issue_date"], "07/20/2022")
        self.assertEqual(record["height"], "5'-08''")
        self.assertEqual(record["weight"], "140 LB")
        self.assertEqual(record["eye_color"], "BLU")
        self.assertEqual(record["license_number"], "AB00123")
        self.assertEqual(record["expire_date"], "")
        self.assertIs(record["is_donor"], False)

    def test_blank_ocr_is_a_valid_record_and_conflicting_values_are_blank(self):
        empty = extract_ocr.record_from_tsv(tsv())
        self.assertEqual(evaluator.validate_record(empty, Path("ocr.json")), (empty, None))
        self.assertEqual(empty["name"], "")
        record = extract_ocr.record_from_tsv(tsv((0, 0, "DOB 4/8/1986"), (0, 20, "DOB 4/9/1986")))
        self.assertEqual(record["birthday"], "")
        with self.assertRaisesRegex(ValueError, "TSV word columns"):
            extract_ocr.record_from_tsv("not TSV")


class OcrRunnerTests(unittest.TestCase):
    def test_card_filter_resume_and_same_evaluator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_dir = root / "images"
            output_dir = root / "ocr"
            relative = Path("arizona/desk/flat/card.jpg")
            (input_dir / relative).parent.mkdir(parents=True)
            (input_dir / relative).write_bytes(b"image placeholder")
            (input_dir / relative.with_name("other.jpg")).write_bytes(b"image placeholder")
            cards = root / "cards.txt"
            cards.write_text("arizona/card\n", encoding="utf-8")
            arguments = [
                "--input-dir", str(input_dir), "--output-dir", str(output_dir), "--card-list", str(cards)
            ]
            version = subprocess.CompletedProcess([], 0, "tesseract test\n", "")
            text = subprocess.CompletedProcess([], 0, tsv((0, 0, "DOB 4/8/1986")).encode(), b"")
            with patch("extract_ocr.shutil.which", return_value="/mock/tesseract"):
                with patch("extract_ocr.subprocess.run", side_effect=[version, text, version, version]) as run:
                    self.assertEqual(extract_ocr.main(arguments), 0)
                    self.assertEqual(extract_ocr.main(arguments), 0)
                    self.assertEqual(extract_ocr.main([*arguments, "--psm", "3"]), 1)
                    self.assertEqual(run.call_count, 4)
                    self.assertEqual(run.call_args_list[1].args[0], [
                        "/mock/tesseract", str((input_dir / relative).resolve()),
                        "stdout", "-l", "eng", "--psm", "11", "-c", "tessedit_create_tsv=1",
                    ])

            result = output_dir / relative.with_suffix(".json")
            self.assertEqual(sorted(output_dir.rglob("*.json")), [result])
            keys = root / "keys"
            (keys / "arizona").mkdir(parents=True)
            key = extract_ocr.record_from_tsv(tsv())
            key["birthday"] = "04/08/1986"
            (keys / "arizona/card.json").write_text(json.dumps(key), encoding="utf-8")
            annotation_root = root / "annotations"
            annotation = annotation_root / "AZ/meta/detailed_with_fraud_info/AZ_original_annotation.json"
            annotation.parent.mkdir(parents=True)
            annotation.write_text('{"card.png": {"list_3": {}}}', encoding="utf-8")
            cases, unexpected, _ = evaluator.discover(input_dir, output_dir, keys, annotation_root, root / "report.html")
            totals = evaluator.totals(cases)
            self.assertEqual((totals["fieldsCorrect"], totals["fieldsTotal"]), (1, 1))
            self.assertEqual(unexpected, [])

    def test_engine_failure_leaves_no_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_dir = root / "images"
            input_dir.mkdir()
            (input_dir / "card.jpg").touch()
            output_dir = root / "ocr"
            version = subprocess.CompletedProcess([], 0, "tesseract test\n", "")
            error = subprocess.CalledProcessError(1, ["tesseract"], stderr=b"recognition failed")
            with patch("extract_ocr.shutil.which", return_value="/mock/tesseract"):
                with patch("extract_ocr.subprocess.run", side_effect=[version, error]):
                    self.assertEqual(extract_ocr.main([
                        "--input-dir", str(input_dir), "--output-dir", str(output_dir)
                    ]), 1)
            self.assertFalse(list(output_dir.rglob("*.json")))


if __name__ == "__main__":
    unittest.main()
