import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import evaluate_extractions as ev


def record(**changes):
    value = {field: "x" for field in ev.SCHEMA}
    value.update(is_donor=False, is_veteran=False, **changes)
    return value


class CompareTests(unittest.TestCase):
    def test_text_normalization(self):
        self.assertTrue(ev.compare("name", "Jane   Doe", " jane\nDOE "))
        self.assertTrue(ev.compare("address", "123 Main St., Apt #2", "123 Main St Apt 2"))
        self.assertTrue(ev.compare("name", "Jane_Doe", "Jane Doe"))
        self.assertFalse(ev.compare("name", "Jane-Doe", "JaneDoe"))
        self.assertFalse(ev.compare("name", "Jane Doe", "Doe Jane"))
        self.assertFalse(ev.compare("name", "Jane Doe", "Jame Doe"))

    def test_height_notation_and_invalid_values(self):
        for value in ["6'-11''", '6\'-11"', "6 ft 11 in", "6 feet 11 inches"]:
            self.assertEqual(ev.parse_height(value), 83)
            self.assertTrue(ev.compare("height", "6'-11''", value))
        self.assertFalse(ev.compare("height", "6'-11''", "6'-10''"))
        self.assertIsNone(ev.parse_height("six feet eleven"))
        self.assertFalse(ev.compare("height", "6'-11''", "6 ft 12 in"))

    def test_reviewed_visibility_overrides_can_apply_by_state_or_card(self):
        original = ev.VISIBILITY_OVERRIDES
        try:
            ev.VISIBILITY_OVERRIDES = {
                ("north_carolina", "*"): {"weight": (True, "Card review: weight printed on this state design")},
                ("north_carolina", "one-card"): {"weight": (False, "Card review: this card omits weight")},
            }
            annotation = {"list_1": {"value": "DOE"}}
            eligible, excluded = ev.resolve_visibility(annotation, "north_carolina", "other-card")
            self.assertIn("weight", eligible)
            eligible, excluded = ev.resolve_visibility(annotation, "north_carolina", "one-card")
            self.assertNotIn("weight", eligible)
            self.assertEqual(excluded["weight"], "Card review: this card omits weight")
        finally:
            ev.VISIBILITY_OVERRIDES = original


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.images, self.results = self.root / "images", self.root / "results"
        self.keys, self.ann = self.root / "keys", self.root / "IDs"
        for directory in (self.images, self.results, self.keys, self.ann):
            directory.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    def annotation_file(self, state, stem_to_codes):
        code = ev.STATES[state]
        data = {f"{stem}.png": {code: {"value": "x"} for code in codes} for stem, codes in stem_to_codes.items()}
        self.put(self.ann / code / "meta/detailed_with_fraud_info" / f"{code}_original_annotation.json", data)

    def image(self, state, stem, background="desk", preset="flat"):
        path = self.images / state / background / preset / f"{stem}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not-a-real-jpeg")
        return path

    def test_state_and_stem_key_join_and_visibility(self):
        stem = "same"
        for state, value, codes in [("north_carolina", "NC value", ["list_1", "list_2", "list_16"]),
                                    ("nevada", "NV value", ["list_1", "list_2"])]:
            self.image(state, stem)
            self.put(self.keys / state / f"{stem}.json", record(name=value))
            self.put(self.results / state / "desk/flat" / f"{stem}.json", record(name=value))
            self.annotation_file(state, {stem: codes})
        cases, _, count = ev.discover(self.images, self.results, self.keys, self.ann, self.root / "report.html")
        by_state = {c["state"]: c for c in cases}
        self.assertEqual(count, 2)
        self.assertEqual(by_state["north_carolina"]["fields"][0]["expected"], "NC value")
        self.assertEqual(by_state["nevada"]["fields"][0]["expected"], "NV value")
        self.assertNotIn("weight", [f["field"] for f in by_state["north_carolina"]["fields"] if f["status"] != "excluded"])
        self.assertNotIn("class", [f["field"] for f in by_state["nevada"]["fields"] if f["status"] != "excluded"])

    def test_missing_invalid_out_of_sample_and_unexpected(self):
        self.image("north_carolina", "missing")
        self.image("north_carolina", "invalid")
        self.image("north_carolina", "outside")
        codes = ["list_1", "list_2"]
        self.annotation_file("north_carolina", {"missing": codes, "invalid": codes})
        self.put(self.keys / "north_carolina/missing.json", record(name="N"))
        self.put(self.keys / "north_carolina/invalid.json", record(name="N"))
        self.put(self.results / "north_carolina/desk/flat/invalid.json", {"wrong": 1})
        self.put(self.results / "north_carolina/desk/flat/orphan.json", record())
        cases, unexpected, _ = ev.discover(self.images, self.results, self.keys, self.ann, self.root / "report.html")
        by_id = {c["stem"]: c for c in cases}
        self.assertEqual(by_id["missing"]["extractionStatus"], "missing")
        self.assertEqual(by_id["missing"]["fields"][0]["status"], "incorrect")
        self.assertEqual(by_id["invalid"]["extractionStatus"], "invalid")
        self.assertEqual(by_id["invalid"]["fields"][0]["status"], "incorrect")
        self.assertFalse(by_id["outside"]["hasKey"])
        self.assertEqual(unexpected, ["north_carolina/desk/flat/orphan.json"])
        metrics = ev.totals(cases)
        self.assertEqual((metrics["keyed"], metrics["missing"], metrics["invalid"]), (2, 1, 1))
        self.assertEqual(metrics["fieldsTotal"], 2)

    def test_excluded_fields_do_not_enter_denominators_and_metrics_sum(self):
        cases = [{"hasKey": True, "hasAnnotation": True, "eligibleCount": 3,
                  "extractionStatus": "valid", "fields": [
                      {"field": "name", "weight": 3, "status": "correct"},
                      {"field": "height", "weight": 3, "status": "incorrect"},
                      {"field": "gender", "weight": 1, "status": "correct"},
                      {"field": "weight", "weight": 1, "status": "excluded"},
                  ]}]
        result = ev.totals(cases)
        self.assertEqual((result["fieldsCorrect"], result["fieldsTotal"]), (2, 3))
        self.assertEqual((result["weightedCorrect"], result["weightedTotal"]), (4, 7))
        self.assertEqual((result["recordsCorrect"], result["recordsTotal"]), (0, 1))

    def test_ethnicity_and_boolean_schema_fields_are_never_scored(self):
        self.assertNotIn("ethnicity", ev.FIELD_WEIGHTS)
        self.assertNotIn("is_donor", ev.FIELD_WEIGHTS)
        self.assertNotIn("is_veteran", ev.FIELD_WEIGHTS)
        case = {"hasKey": True, "hasAnnotation": True, "eligibleCount": 1,
                "extractionStatus": "valid", "fields": [
                    {"field": "name", "weight": 3, "status": "correct"},
                    {"field": "ethnicity", "weight": 0, "status": "excluded"},
                    {"field": "is_donor", "weight": 0, "status": "excluded"},
                    {"field": "is_veteran", "weight": 0, "status": "excluded"},
                ]}
        result = ev.totals([case])
        self.assertEqual((result["fieldsCorrect"], result["fieldsTotal"]), (1, 1))
        self.assertEqual((result["weightedCorrect"], result["weightedTotal"]), (3, 3))

    def test_html_embeds_data_and_report_relative_image_path(self):
        image = self.image("north_carolina", "tiny")
        self.put(self.keys / "north_carolina/tiny.json", record())
        self.annotation_file("north_carolina", {"tiny": ["list_1", "list_2"]})
        self.put(self.results / "north_carolina/desk/flat/tiny.json", record())
        report = self.root / "reports/accuracy.html"
        args = Namespace(report=report, label="test", images=self.images, results=self.results,
                         keys_root=self.keys, annotations_root=self.ann)
        cases, unexpected, count = ev.discover(self.images, self.results, self.keys, self.ann, report)
        ev.render_html(cases, unexpected, count, args)
        page = report.read_text(encoding="utf-8")
        self.assertIn("type=\"application/json\"", page)
        self.assertIn("../images/north_carolina/desk/flat/tiny.jpg", page)
        self.assertIn("Composite image shown to the model", page)


if __name__ == "__main__":
    unittest.main()
