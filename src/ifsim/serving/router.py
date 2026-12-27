"""Preserve scenario precedence and forward only the public call arguments."""
def route(options):
    if options.get("traffic") is not None:
        return "traffic"
    if options.get("agent") is not None:
        return "agent"
    if options.get("pd") is not None or options.get("prefix_cache") is not None:
        return "pd"
    if options.get("requests") is not None:
        return "continuous"
    return "static"


def replay(options):
    from .stochastic import simulate as agent
    from .pd import run_pd
    from .traffic import simulate as traffic
    kind=route(options)
    scenarios={"traffic":traffic,"agent":agent,"pd":run_pd}
    if kind not in scenarios:
        raise ValueError("static and continuous requests require compiled model costs")
    args=dict(options)
    if kind!="traffic":
        args.pop("traffic",None)
    return scenarios[kind](**args)
