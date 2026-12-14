"""Metric definitions, validation and reproducibility of the demo evaluation."""

import json
import math
import unittest

from benchmarks.foundry_eval import CORPUS, LABELS, evaluate, metrics


class EvaluationTests(unittest.TestCase):
    def test_duplicate_and_cutoff(self):
        scores = metrics(["noise", "noise", "b", "a"], {"a": 2, "b": 1}, 2)
        self.assertEqual(scores["recall"], 0.5)
        self.assertEqual(scores["mrr"], 0.5)
        discount = 1 / math.log2(3)
        self.assertAlmostEqual(scores["ndcg"], discount / (3 + discount))

    def test_empty_and_perfect(self):
        self.assertEqual(set(metrics([], {"a": 1}, 3).values()), {0})
        self.assertEqual(set(metrics(["a", "b"], {"a": 2, "b": 1}, 3).values()), {1})

    def test_invalid_labels(self):
        for labels in ({}, {"a": True}, {"a": 0}, {"a": 4}):
            with self.assertRaises(ValueError):
                metrics(["a"], labels, 2)
        with self.assertRaises(ValueError):
            evaluate(CORPUS, {"question": {"missing.md:7": 1}})
        with self.assertRaises(ValueError):
            metrics(["a"], {"a": 1}, 0)

    def test_external_rankings(self):
        labels = {"129": {"pricing.md:5": 2}}
        for external in ({}, {"129": ["missing"]}, {"129": ["faq.md:3"] * 2}):
            with self.assertRaises(ValueError):
                evaluate(CORPUS, labels, 1, external)
        row = evaluate(CORPUS, labels, 1, {"129": ["faq.md:3"]})["details"]["129"]
        self.assertEqual(row["fixed"]["recall"], 0)
        self.assertEqual(row["adaptive"]["recall"], 1)

    def test_recorded_runs(self):
        labels = json.loads(LABELS.read_text(encoding="utf-8"))
        path = LABELS.with_name("foundry_eval_results.json")
        recorded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual([r["k"] for r in recorded], [1, 3, 5, 10])
        for summary in recorded:
            report = evaluate(CORPUS, labels, summary["k"])
            report.pop("details")
            self.assertEqual(report, summary)
