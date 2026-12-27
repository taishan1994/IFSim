import unittest
import ifsim as s

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)


def layers(d=512):
    return [
        dict(attention="gqa", ffn="dense", geometry=dict(intermediate=d))
        for _ in range(2)
    ]


class Theory(unittest.TestCase):
    """Independent examples for the v2 theory contracts."""

    def test_v2_0_1(self):
        from ifsim.validation.analysis import analyze
        from dataclasses import replace

        for tied in [True, False]:
            m = replace(M, tied=tied)
            for tp in (1, 2):
                r = analyze(
                    m, s.Plan(tp=tp), experiment={"architecture": {"layers": layers()}}
                )
                self.assertEqual(r["parameters"]["total"], 606848 - 65536 * tied)
                self.assertEqual(r["kv_bytes_per_position"], 256 / tp)
                self.assertEqual(len(r["layers"]), 2)
        spec = layers()
        spec[0] = dict(
            attention="gdn",
            geometry=dict(
                key_heads=2, value_heads=2, key_dim=16, value_dim=16, conv_kernel=4
            ),
            ffn="moe",
            experts=dict(experts=4, top=2, expert_dim=128),
        )
        a = analyze(M, experiment={"architecture": {"layers": spec}})
        self.assertEqual(
            a["parameters"]["total"], sum(a["resident_parameters_by_stage"])
        )
        self.assertEqual(a["kv_bytes_per_position"], 128)
