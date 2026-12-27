"""Local shape inference and Work generation share a single argument binding."""

from dataclasses import dataclass
from inspect import signature
from . import kernels
from ..hardware.core import Work, dimensions, positive


def projection(tokens, k, n, width, active=1):
    dimensions(tokens=tokens, k=k, n=n)
    positive(width=width)
    return Work(2 * tokens * k * n, width * k * n * active + 2 * tokens * (k + n))


@dataclass(frozen=True)
class Operator:
    build: object
    shape: object

    def infer(self, *args, **kwargs):
        call = signature(self.build).bind(*args, **kwargs)
        call.apply_defaults()
        if "rows" in call.arguments and self.build is kernels.grouped_gemm:
            call.arguments["rows"] = tuple(call.arguments["rows"])
        work = self.build(*call.args, **call.kwargs)
        return self.shape(call.arguments), work

    def estimate(self, resources, *args, precision="bf16", **kwargs):
        output, work = self.infer(*args, **kwargs)
        shape = ()
        if self.build in (kernels.gemm, projection):
            a = signature(self.build).bind(*args, **kwargs)
            a.apply_defaults()
            shape = (
                output[0],
                a.arguments["k"],
                output[1],
                1,
                a.arguments.get("active", 1),
            )
        return output, resources.estimate(work, precision, shape=shape)


REGISTRY = {}


def register(name, build, shape):
    if not name or name in REGISTRY or not callable(build) or not callable(shape):
        raise ValueError("expected unique operator and callable work/shape functions")
    REGISTRY[name] = Operator(build, shape)


def axes(*names):
    return lambda a: tuple(a[n] for n in names)


register("projection", projection, axes("tokens", "n"))
register("gemm", kernels.gemm, axes("m", "n"))
register("bmm", kernels.bmm, axes("batch", "m", "n"))
register("grouped_gemm", kernels.grouped_gemm, lambda a: (sum(a["rows"]), a["n"]))
register(
    "attention",
    kernels.attention,
    lambda a: (
        a["batch"],
        1 if a["phase"] == "decode" else a["seq"],
        a["heads"],
        a["dim"],
    ),
)
for name, shape in {
    "rmsnorm": ("rows", "cols"),
    "gated_rmsnorm": ("rows", "cols"),
    "l2norm": ("rows", "cols"),
    "softmax": ("rows", "cols"),
    "embedding": ("tokens", "hidden"),
    "topk": ("rows", "k"),
    "rope": ("tokens", "heads", "dim"),
    "activation": ("elements",),
    "silu_and_mul": ("elements",),
    "sigmoid_and_mul": ("elements",),
    "elementwise": ("elements",),
    "reduction": ("rows",),
    "gdn_gate": ("tokens", "heads"),
    "causal_conv1d": ("batch", "seq", "channels"),
    "chunk_gated_delta_rule": ("batch", "seq", "heads", "value"),
    "recurrent_gated_delta_rule": ("batch", "heads", "value"),
}.items():
    register(name, getattr(kernels, name), axes(*shape))
