"""CPU-only regression tests for the batch label join and score steps."""
import csv
import tempfile
import unittest
from pathlib import Path

from kstrbench.eval.steps.join_label_into_infer_csv import execute as join_labels
from kstrbench.eval.steps.score_infer_csv import execute as score
from kstrbench.eval.__main__ import score_rows
from kstrbench.step import Pipeline
from kstrbench.eval.steps.join_label_into_infer_csv import JoinLabelIntoInferCsvStep
from kstrbench.eval.steps.score_infer_csv import ScoreInferCsvStep
from kstrbench.eval.steps.summarize_infer_scores import read_scored_rows, summarize


class JoinLabelRegressionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.labels = self.root / "labels.csv"
        self.infer = self.root / "infer.csv"
        self.output = self.root / "joined.csv"
        self.write(self.labels, ["text_id", "label"], [
            ["known", "가"], ["empty_label", ""], ["wildcard", "가□"],
            ["None", "나"],
        ])

    @staticmethod
    def write(path, fields, rows):
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            writer.writerows(rows)

    def join(self, out=None):
        return join_labels(self.labels, self.infer, out or self.output)

    def test_unknown_blank_prediction_cannot_receive_perfect_score(self):
        self.write(self.infer, ["text_id", "infer"], [["known", "나"], ["unknown", ""]])
        with self.assertRaisesRegex(ValueError, "Unmatched text_id 'unknown'.*row 2"):
            self.join()
        self.assertFalse(self.output.exists())
        # The documented one-file CLI is already correct: unmatched rows are excluded.
        rows = [{"text_id": "known", "infer": "나"}, {"text_id": "unknown", "infer": ""}]
        _, matched, _, accuracy, _, _ = score_rows(["text_id", "infer"], rows, {"known": "가"})
        self.assertEqual((matched, accuracy), (1, 0.0))
        self.assertEqual(rows[1]["is_match"], "")

    def test_batch_pipeline_stops_before_scoring_and_preserves_in_place_file(self):
        self.write(self.infer, ["text_id", "infer", "label"], [
            ["known", "나", "stale"], ["unknown", "", "stale"]
        ])
        original = self.infer.read_bytes()
        pipeline = Pipeline(steps=[
            JoinLabelIntoInferCsvStep(label_csv_path=str(self.labels), infer_csv_path=str(self.infer),
                                     output_csv_path=str(self.infer)),
            ScoreInferCsvStep(csv_path=str(self.infer)),
        ])
        with self.assertRaisesRegex(ValueError, "Unmatched text_id 'unknown'"):
            pipeline.run()
        self.assertEqual(self.infer.read_bytes(), original)

    def test_existing_output_not_overwritten_on_invalid_join(self):
        self.write(self.infer, ["text_id", "infer"], [["unknown", "incorrect"]])
        self.output.write_bytes(b"existing output")
        with self.assertRaisesRegex(ValueError, "Unmatched text_id 'unknown'"):
            self.join()
        self.assertEqual(self.output.read_bytes(), b"existing output")

    def test_empty_label_is_distinct_from_missing_id(self):
        self.write(self.infer, ["text_id", "infer", "label"], [
            ["known", "나", "incorrect stale label"],
            ["empty_label", "", "incorrect stale label"],
            ["wildcard", "가", "incorrect stale label"],
            [" None ", "나", "incorrect stale label"],
        ])
        receipt = self.join()
        self.assertEqual(receipt["matched"], 4)
        self.assertEqual(receipt["unmatched"], 0)
        result = score(self.output)
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["jaso_1_ned"], 0.875)
        scored = read_scored_rows(self.output, "text_id", "is_match", "jaso_1_ned", "utf-8-sig")
        self.assertEqual(summarize(scored), (4, 0.75, 0.875))

    def test_missing_and_blank_id_rejected_even_if_literal_none_is_valid(self):
        for bad in ("", "   "):
            with self.subTest(bad=bad):
                self.write(self.infer, ["text_id", "infer"], [[bad, ""]])
                with self.assertRaisesRegex(ValueError, "Unmatched text_id ''"):
                    self.join()
        # CSV row missing the trailing ID field has a None value from DictReader.
        self.write(self.infer, ["infer", "text_id"], [["가"]])
        with self.assertRaisesRegex(ValueError, "Unmatched text_id ''"):
            self.join()
        self.assertFalse(self.output.exists())

    def test_header_only_input_remains_valid(self):
        self.write(self.infer, ["text_id", "infer"], [])
        receipt = self.join()
        self.assertEqual((receipt["matched"], receipt["unmatched"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
