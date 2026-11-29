import unittest

import pandas as pd

from src.comparison import compare_means
from src.evaluation import RUN, paired_macro_f1, score_predictions
from src.windows import evaluation_target, fixed_count_windows


class AnalysisTests(unittest.TestCase):
    def test_fixed_count_keeps_remainder_and_empty_stream(self):
        self.assertEqual(list(fixed_count_windows(5, 2)), [slice(0, 2), slice(2, 4), slice(4, 5)])
        self.assertEqual(list(fixed_count_windows(0, 2)), [])
        with self.assertRaises(ValueError):
            list(fixed_count_windows(2, 0))

    def test_voting_before_mapping_and_temporal_tie(self):
        mapping = {"desk": "Work", "chores": "Work", "kitchen": "Cook"}
        self.assertEqual(evaluation_target(["kitchen", "desk", "chores"], mapping), "Cook")
        self.assertEqual(evaluation_target([None, "chores", "kitchen"], mapping), "Work")
        self.assertIsNone(evaluation_target([None, None], mapping))

    def test_new_native_labels_require_explicit_mapping(self):
        with self.assertRaises(ValueError):
            evaluation_target(["unmapped"], {})

    @staticmethod
    def segment_rows():
        return pd.DataFrame([
            ["X", "Y", "a", 1, "w1", "Cook", "Cook"],
            ["X", "Y", "a", 1, "w2", "Cook", "Sleep"],
            ["X", "Y", "a", 1, "w3", "Sleep", "Sleep"],
        ], columns=[*RUN, "segment_id", "reference", "prediction"])

    def test_fixed_eight_class_denominator(self):
        scores, detail = score_predictions(self.segment_rows())
        self.assertAlmostEqual(scores.iloc[0].accuracy, 2 / 3)
        self.assertAlmostEqual(scores.iloc[0].macro_f1, (2 / 3 + 2 / 3) / 8)
        self.assertAlmostEqual(scores.iloc[0].weighted_f1, 2 / 3)
        self.assertEqual(detail.set_index("label").at["Cook", "support"], 2)
        self.assertEqual(len(detail), 8)

    def test_imbalanced_predictions_distinguish_three_metrics(self):
        rows = self.segment_rows().iloc[[0, 0, 0, 0]].copy()
        rows["segment_id"] = range(4)
        rows["reference"] = ["Cook", "Cook", "Cook", "Sleep"]
        scores, _ = score_predictions(rows)
        self.assertAlmostEqual(scores.iloc[0].accuracy, 3 / 4)
        self.assertAlmostEqual(scores.iloc[0].weighted_f1, 9 / 14)
        self.assertAlmostEqual(scores.iloc[0].macro_f1, 3 / 28)

    def test_duplicate_segment_and_out_of_scope_label(self):
        rows = self.segment_rows()
        with self.assertRaises(ValueError):
            score_predictions(pd.concat([rows, rows.iloc[[0]]]))
        with self.assertRaises(ValueError):
            score_predictions(rows.assign(reference="unknown"))

    def test_method_comparison_requires_matching_seeds(self):
        rows = self.segment_rows()
        scores, _ = score_predictions(pd.concat([rows, rows.iloc[:1].assign(method="b")]))
        result = paired_macro_f1(scores, "a", "b")
        self.assertAlmostEqual(result.iloc[0].difference, 1/8 - 1/6)
        with self.assertRaises(ValueError):
            paired_macro_f1(pd.concat([scores, scores.iloc[:1].assign(seed=2)]), "a", "b")

    def test_comparison_joins_by_role_not_row_order(self):
        rows = pd.DataFrame([
            ["X", "Y", "test", "comparison", .4, .5, .3],
            ["X", "Y", "base", "fixed", .2, .7, .3],
        ], columns=["source", "target", "method", "role", "macro_f1", "accuracy", "weighted_f1"])
        self.assertEqual(compare_means(rows)["difference"].tolist(), [.2, -.2, 0.])
        with self.assertRaises(ValueError):
            compare_means(rows.iloc[:1])
