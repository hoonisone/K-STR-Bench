import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from kstrbench.eval.__main__ import require_complete_test


class CompleteTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / "GIST_Signboard"
        self.split = self.dataset / "labels" / "test.txt"
        self.split.parent.mkdir(parents=True)
        self.split.write_text("images/a.jpg\t가\nimages/b.jpg\t나\n", encoding="utf-8")
        self.labels = {"a": "가", "b": "나", "other": "다"}
        tags = ["KSTR_is_" + t for t in (
            "artistic", "curve", "salient", "incomplete", "multi_oriented", "low_visibility"
        )]
        with (self.dataset / "text.v1.0.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["text_id", "label", *tags])
            for key, value in self.labels.items():
                w.writerow([key, value, *["FALSE"] * len(tags)])

    def rows(self, *ids):
        return [{"text_id": key, "infer": ""} for key in ids]

    def check(self, *ids):
        return require_complete_test(self.rows(*ids), self.labels, self.split)

    def test_complete_including_empty_inference(self):
        self.assertEqual(self.check("b", " a "), {"a": "가", "b": "나"})

    def test_wrong_id_same_count(self):
        with self.assertRaisesRegex(ValueError, "missing=1, outside_split=1"):
            self.check("a", "other")

    def test_duplicate_same_count(self):
        with self.assertRaisesRegex(ValueError, "duplicate_ids=1"):
            self.check("a", "a")

    def test_missing(self):
        with self.assertRaisesRegex(ValueError, "missing=1"):
            self.check("a")

    def test_blank_id(self):
        with self.assertRaisesRegex(ValueError, "blank_ids=1"):
            self.check("a", " ")

    def test_truncated_prediction_row(self):
        with self.assertRaisesRegex(ValueError, "missing_infer_fields=1"):
            require_complete_test(
                [{"text_id": "a", "infer": ""}, {"text_id": "b", "infer": None}],
                self.labels,
                self.split,
            )

    def test_invalid_split(self):
        for contents in ("", "a.jpg\t가\na.jpg\t가\n", "\t가\n", "a.jpg\n"):
            with self.subTest(contents=contents):
                self.split.write_text(contents, encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.check("a", "b")

    def test_missing_label(self):
        del self.labels["b"]
        with self.assertRaisesRegex(ValueError, "absent from label CSV"):
            self.check("a", "b")

    def run_eval(self, prediction, *flags, dataset="GIST_Signboard"):
        return subprocess.run(
            [sys.executable, "-m", "kstrbench.eval", "--dataset", dataset,
             "--pred", str(prediction), *flags],
            env={**os.environ, "DATASET_DIR": str(self.root)},
            capture_output=True, text=True, encoding="utf-8",
        )

    def test_strict_cli_all_formats(self):
        files = {
            "csv": ("text_id,infer\na,가\nb,\n", []),
            "txt": ("folder\\a.jpg\t가\nfolder/b.jpg\t\n", []),
            "jsonl": ("\n".join(json.dumps({"path": path, "pred": pred})
                                 for path, pred in (("a.jpg", "가"), ("b.jpg", ""))),
                      ["--path-key", "path", "--infer-key", "pred"]),
        }
        for suffix, (content, flags) in files.items():
            with self.subTest(suffix=suffix):
                prediction = self.root / f"{suffix}.{suffix}"
                prediction.write_text(content, encoding="utf-8")
                result = self.run_eval(prediction, "--require-complete-test", *flags)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("unmatched dataset : 0", result.stdout)
                self.assertIn("accuracy          : 0.500000", result.stdout)

    def test_strict_failure_preserves_existing_output(self):
        prediction = self.root / "bad.csv"
        prediction.write_text("text_id,infer\na,가\nother,다\n", encoding="utf-8")
        output = prediction.with_suffix(".eval.csv")
        output.write_text("sentinel", encoding="utf-8")
        result = self.run_eval(prediction, "--require-complete-test")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("outside_split=1", result.stderr)
        self.assertEqual(output.read_text(encoding="utf-8"), "sentinel")

    def test_legacy_partial_unchanged(self):
        prediction = self.root / "partial.csv"
        prediction.write_text("text_id,infer\na,가\n", encoding="utf-8")
        result = self.run_eval(prediction)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("unmatched dataset : 2", result.stdout)
        self.assertIn("accuracy          : 1.000000", result.stdout)

    def test_missing_split_fails_clearly(self):
        self.split.unlink()
        prediction = self.root / "full.csv"
        prediction.write_text("text_id,infer\na,가\nb,나\n", encoding="utf-8")
        result = self.run_eval(prediction, "--require-complete-test")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("test.txt", result.stderr)
        self.assertFalse(prediction.with_suffix(".eval.csv").exists())


if __name__ == "__main__":
    unittest.main()
