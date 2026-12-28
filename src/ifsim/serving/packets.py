"""Per-stream output credits. A complete packet frees credits on delivery."""
from collections import defaultdict
from dataclasses import replace
from heapq import heappop, heappush


def trim(request, produced):
    return replace(request, output=produced,
                   generated_ids=request.generated_ids[:produced] if request.generated_ids else None)


class Buffer:
    def __init__(self,cfg):
        self.cfg = cfg
        self.pool = [0.] * cfg.output_workers
        self.wire = 0.
        self.post = defaultdict(float)
        self.count = defaultdict(int)
        self.delivered = defaultdict(list)
        self.wait = defaultdict(float)
        self.expired = set()

    def emit(self, key, now, final):
        self.count[key] += 1
        start = max(now, self.post[key], heappop(self.pool))
        end = self.post[key] = start + self.cfg.output_ms
        heappush(self.pool,end)
        size = self.count[key] - len(self.delivered[key])
        if final or size >= self.cfg.stream_tokens:
            self.wire = max(self.wire,end) + size*self.cfg.wire
            self.delivered[key].extend([self.wire+self.cfg.outbound_ms]*size)

    def ready(self, key):
        limit = self.cfg.max_pending_tokens
        if limit and self.count[key] >= limit:
            return self.delivered[key][self.count[key]-limit]
        return 0.

    def submit(self, job, now, emitted, origin):
        key = job.request.id
        deadline = self.cfg.cancel_after_ms
        if deadline and now > origin + deadline:
            self.expired.add(key)
            if len(job.times) < job.request.output:
                job.request = trim(job.request,len(job.times))
        final = len(job.times) == job.request.output
        for i in range(emitted):
            self.emit(key, now, final and i+1==emitted)
        if not final:
            self.wait[key] += max(0.,self.ready(key)-now)

    def populate(self, rows, times):
        for key, ts in times.items():
            if self.count[key] != len(ts) or len(self.delivered[key]) != len(ts):
                raise ValueError("missing output credit or packet")
            rows[key].update(token_ms=self.delivered[key], backpressure_ms=self.wait[key],
                             cancelled=key in self.expired, device_token_ms=ts)


def fixed(cfg, times, rows):
    """A synchronized static batch cannot advance past its slowest credit."""
    buf = Buffer(cfg)
    delay = 0.
    ordered = sorted((t,key,i) for key,ts in times.items() for i,t in enumerate(ts))
    for t,key,i in ordered:
        ts = times[key]
        wait = max(0., buf.ready(key)-ts[i-1]) if i else 0.
        if i:
            # Earlier streams of this batch may already have paid this wait.
            wait = max(0.,buf.ready(key) - (ts[i-1] + delay - rows[key].get("delay",0)))
        delay += wait
        rows[key]["delay"] = delay
        ts[i] = t + delay
        buf.wait[key] += wait
        buf.emit(key,ts[i],i+1==len(ts))
        if cfg.cancel_after_ms and ts[i] > cfg.cancel_after_ms:
            buf.expired.add(key)
    buf.populate(rows,times)
    for row in rows.values():
        row.pop("delay",None)
    return buf
