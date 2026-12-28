"""Evidence from committed batches, never from speculative quotes."""
from collections import Counter


def collect(result, ext, execution):
    rows = []
    ledger = ext.get("event_ledger", {})
    timeline = getattr(result, "timeline", ()) or ()
    for scope, submission in ledger.get("submissions", {}).items():
        index = int(scope.split("/")[1])
        batch = timeline[index] if scope.startswith("batch/") and index < len(timeline) else {}
        lanes = batch.get("lanes", ())
        ids = batch.get("ids") or [x["id"] for x in lanes]
        phase = batch.get("kind") or ("decode" if (all(x["decode"] for x in lanes) if lanes else index) else "prefill")
        tags = dict(scope=scope, requests=list(ids), phase=phase, seed=batch.get("seed"),
                    worker=batch.get("worker", batch.get("replica", 0)))
        counters = Counter()
        for event in submission["events"]:
            counters[event.get("kind","kernel"), event.get("stage")] += event["ms"]
        for (kind,stage),ms in counters.items():
            if ms:
                rows.append(dict(tags, capability=kind, stage=stage, work=ms, unit="ms",
                                 charged=ledger.get("mode")=="charge"))
        stats = batch.get("integrated") or {}
        for key, field in dict(fusion="fusions", transactions="transaction_bytes",
                               operators="operator_kernels", access="access_kernels",
                               network="wire_bytes", buffering="pipeline_kernels",
                               joint="joint_launches", paths="path_bytes").items():
            if stats.get(field):
                rows.append(dict(tags,capability=key,work=stats[field],unit=field,charged=True))
    for event in ext.get("inputs",{}).get("events",()):
        for field, work in (("vision",event["image_count"]),("lora",sum(event["adapter_rows"].values())),
                            ("inputs",event["ms"])):
            if work:
                rows.append(dict(capability=field,worker=event["worker"],requests=event["ids"],
                                 work=work,charged=True))
    return rows


def missing(report, rules):
    for rule in rules:
        match = dict(rule)
        level = match.pop("level","charged")
        name = match["capability"]
        if level not in ("charged","observed","checked"):
            raise ValueError("evidence level")
        rid = match.pop("request", None)
        if not any((rid is None or rid in row.get("requests",())) and
                   (level=="observed" or row["charged"]) and
                   (level!="checked" or "contract" in report["applied"]) and
                   all(row.get(k)==v for k,v in match.items()) for row in report["evidence"]):
            yield name+"@"+level
