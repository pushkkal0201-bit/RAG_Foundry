import unittest

from benchmarks.foundry_beir_hybrid import compare


class ExternalHybridTests(unittest.TestCase):
    def setUp(self):
        self.docs = {key: {"text": text, "metadata": {"id": key}}
                     for key, text in [("a", "ticket123"), ("b", "banana"), ("c", "orange")]}
        self.queries = {"q": "ticket123"}
        self.labels = {"q": {"a": 1}}
        self.ranking = {"q": ["b", "a", "c"]}

    def test_all_methods_and_cutoffs(self):
        first, second = compare(self.docs, self.queries, self.labels, self.ranking, (1, 2))
        self.assertEqual(first["means"]["bm25"]["recall"], 1)
        self.assertEqual(first["means"]["vector"]["recall"], 0)
        self.assertEqual(first["means"]["fixed"]["recall"], 0)
        self.assertEqual(first["means"]["adaptive"]["recall"], 1)
        self.assertEqual(second["means"]["vector"]["mrr"], 0.5)
        self.assertEqual(second["means"]["adaptive"]["recall"], 1)

    def test_invalid_rankings_fail_closed(self):
        for ranking in ({}, {"q": ["a"]}, {"q": ["a", "a"]}, {"q": ["a", "unknown"]}):
            with self.subTest(ranking=ranking), self.assertRaises(ValueError):
                compare(self.docs, self.queries, self.labels, ranking, (2,))
