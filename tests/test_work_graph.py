"""Cross-path contract tests for the end-to-end Planner."""

import unittest
import ifsim as s

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
B = s.DEVICES["b200"]


def run(m=M, **options):
    return s.predict(m, **dict(dict(prompt=16, output=4, device=B, exact_decode=True), **options))


class PolicyReceipt(unittest.TestCase):
    def test_provenance_and_required(self):
        plain = run()
        off = run(integrated=False)
        self.assertEqual(plain, off)
        self.assertEqual(plain.pricing["source"], "omitted")
        self.assertEqual(off.pricing["source"], "explicit")
        self.assertEqual(run(integrated={}), run(integrated=True))
        r = run(integrated=dict(required=["buffering", "transactions"]))
        self.assertIn("network", r.pricing["unused"])
        self.assertIn("decode", r.pricing["workers"][0]["phases"])
        with self.assertRaisesRegex(ValueError, "network"):
            run(integrated=dict(required=["network"]))
        with self.assertRaisesRegex(ValueError, "invalid integrated"):
            run(integrated=dict(misspelled=True))
        self.assertEqual(run(), plain)

    def test_nested_workers(self):
        r = run(pd=dict(prefill_device="h100", request_count=2), integrated=dict(host=True))
        self.assertEqual(r.pricing["clock"], "client")
        self.assertEqual({w["device"]["gib"] for w in r.pricing["workers"]}, {80, 180})
        self.assertNotIn("elastic", r.pricing["applied"])

    def test_case_required(self):
        log = []
        rows = s.search(M, 1, batches=[1], prompt=16, output=3, device=B,
                        certify=dict(plans=[{}], log=log, required=["buffering"],
                                     cases={"no_buffer": {"integrated": {"buffering": False}}}))
        self.assertFalse(rows)
        receipt = log[0]["pricing"]
        self.assertEqual(receipt["base"]["source"], "certify.default")
        self.assertEqual(receipt["no_buffer"]["missing"], ["buffering"])
        self.assertEqual(receipt["no_buffer"]["source"], "case")
