import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.foundry_beir import evaluate


class BeirTests(unittest.TestCase):
    def test_local_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "qrels").mkdir()
            (root / "corpus.jsonl").write_text("\n".join(json.dumps(x) for x in [
                {"_id": "a", "title": "alpha", "text": "ticket"},
                {"_id": "b", "text": "banana"}]), encoding="utf-8")
            (root / "queries.jsonl").write_text(json.dumps({"_id": "q", "text": "alpha"}), encoding="utf-8")
            qrels = root / "qrels/test.tsv"
            qrels.write_text("query-id\tcorpus-id\tscore\nq\ta\t1\n", encoding="utf-8")
            result = evaluate(root, k=1)
            self.assertEqual(result["means"], {"recall": 1, "mrr": 1, "ndcg": 1})
            self.assertEqual(len(result["sha256"]), 3)
            qrels.write_text("query-id\tcorpus-id\tscore\nq\tunknown\t1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate(root)
