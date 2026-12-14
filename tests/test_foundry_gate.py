import json
import unittest
from copy import deepcopy

import httpx

from benchmarks.foundry_gate import BASELINE, compare


class GateTests(unittest.TestCase):
    def setUp(self):
        self.base = json.loads(BASELINE.read_text())[1]
        self.new = deepcopy(self.base)

    def test_drop_and_tolerance(self):
        def respond(request):
            self.assertEqual(request.url.path, "/v1/regression")
            data = json.loads(request.content)
            self.assertEqual(set(data), {"baseline", "candidate", "tolerance"})
            delta = data["candidate"] - data["baseline"]
            return httpx.Response(200, json={"passed": delta >= -data["tolerance"], "delta": delta})

        self.new["means"]["adaptive"]["recall"] -= .01
        with httpx.Client(base_url="http://test", transport=httpx.MockTransport(respond)) as c:
            self.assertFalse(compare(c, self.base, self.new, "adaptive", 0)["passed"])
            self.assertTrue(compare(c, self.base, self.new, "adaptive", .02)["passed"])

    def test_bad_service(self):
        for status, body in [(503, {}), (200, {"passed": "true"}), (200, {"passed": True, "delta": 1})]:
            transport = httpx.MockTransport(lambda req, code=status, data=body: httpx.Response(code, json=data))
            with httpx.Client(base_url="http://test", transport=transport) as c, self.assertRaises(
                (httpx.HTTPError, ValueError)
            ):
                compare(c, self.base, self.new, "adaptive", 0)

    def test_mismatch(self):
        self.new["k"] = 10
        with self.assertRaises(ValueError):
            compare(None, self.base, self.new, "adaptive", 0)
