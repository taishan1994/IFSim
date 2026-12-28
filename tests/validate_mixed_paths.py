"""Optional uneven-load regression: 120 cases, with explicit rejection reasons."""

from dataclasses import replace
from itertools import product
import unittest

import ifsim as s
from test_context_composition import MLA, DSA

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
B = s.DEVICES["b200"]
TRAFFIC = dict(
    qps=1000,
    duration_ms=5,
    arrivals="regular",
    warmup_ms=0,
    min_samples=1,
    seeds=[1, 2],
    trace=True,
)
ROUTES = ("continuous", "pipeline", "stream", "pd", "open")
FEATURES = (
    "plain",
    "moe",
    "cuda",
    "split",
    "client",
    "async",
    "spec",
    "input",
    "cold",
    "vision",
    "mla",
    "dsa",
)


def workload(engine, pool, feature):
    p = s.Plan(batch=3, pp=pool)
    m = M

    cfg = {}
    req = [s.Request("a", 16, 5), s.Request("b", 8, 4), s.Request("c", 48, 2, 0.005)]
    exp = {}
    kw = dict(requests=req, prefill_chunk_size=8)
    if engine == "pipeline":
        exp.update(pipeline=dict(microbatch_size=1))
    if engine == "stream":
        exp.update(pipeline=dict(microbatch_size=1, streaming=True))
    if engine == "pd":
        kw.update(pd=dict(prefill_device="b200", prefill_plan=p))
    if engine == "open":
        kw = dict(traffic=TRAFFIC)
    if feature == "moe":
        m = replace(M, experts=8, top=2, expert_dim=256)
        p = replace(p, ep=2)
        kw.update(moe=dict(chunks=2))
    if feature == "cuda":
        kw.update(
            cuda=dict(
                cuda_graph=True,
                graph_pool="private",
                launch_us=2,
                capture_us=5,
                graph_extra_bytes=8192,
            )
        )
    if feature == "split":
        kw.update(attention_backend="split_kv", block=4, kv_splits=2)
    if feature == "client":
        cfg.update(host=dict(stream_tokens=2, detokenize_us=50, max_pending_tokens=4))
    if feature == "async":
        cfg.update(
            timeline=dict(microbatch_size=1),
            tensors=True,
            arena=dict(mode="simultaneous"),
        )
    if feature == "spec":
        exp.update(speculation=dict(k=2, acceptance=0.8, seed=4))
    if feature == "cold":
        cfg.update(transactions=dict(state="cold", l2_bytes=2**20))
    if feature == "input":
        cfg.update(host=dict(schedule_us=5, sample_us=30, feedback="sync", top_k=4))
    if feature == "vision":
        exp.update(
            multimodal=dict(
                vision=dict(height=32, width=32, patch=8, merge=2, hidden=32, layers=2)
            )
        )
    if feature in ("mla", "dsa"):
        m = MLA if feature == "mla" else DSA
        cfg.update(access=True, operators=True)
        kw.update(attention_backend="paged", block=4)

    return (
        m,
        dict(
            device=B,
            prompt=16,
            output=4,
            exact_decode=True,
            plan=p,
            experiment=exp or None,
            **kw,
        ),
        cfg,
    )


class MixedContract(unittest.TestCase):
    def test_matrix(self):
        good = bad = 0
        for engine, pool, feature in product(ROUTES, (1, 2), FEATURES):
            with self.subTest(engine=engine, pool=pool, feature=feature):
                m, kw, cfg = workload(engine, pool, feature)
                if (
                    pool > 1
                    and feature in ("mla", "dsa")
                    or engine == "open"
                    and feature == "vision"
                ):
                    expected = (
                        "PP exceeds layers"
                        if feature != "vision"
                        else "streaming supports architecture"
                    )
                    for policy in (cfg, dict(cfg, contract=True)):
                        with self.assertRaisesRegex(ValueError, expected):
                            s.predict(m, integrated=policy, **kw)
                    bad += 1
                    continue
                base = s.predict(m, integrated=cfg, **kw)
                x = s.predict(m, integrated=dict(cfg, contract=True), **kw)
                self.assertEqual(x.metrics["contract"]["external_commits"], 0)
                self.assertEqual(x.metrics["contract"]["status"], "checked")
                for field in (
                    "ttft_ms",
                    "tpot_ms",
                    "peak_bytes",
                    "output_tps",
                    "elapsed_ms",
                ):
                    self.assertEqual(
                        getattr(base, field, None), getattr(x, field, None)
                    )
                for a, b in zip(base.requests, x.requests, strict=True):
                    self.assertEqual(a["id"], b["id"])
                    self.assertEqual(a.get("token_ms"), b.get("token_ms"))
                good += 1
        self.assertEqual((good, bad), (108, 12))


if __name__ == "__main__":
    unittest.main()
